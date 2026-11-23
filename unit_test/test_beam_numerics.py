# SPDX-License-Identifier: Apache-2.0
"""Tests for Beam's MNNVL all-reduce ops.

Ported from ``vllm/tests/models/test_beam_numerics.py``:

* ``test_allreduce_boundary_handles_batch_changes_and_graph_replay``
* ``test_moe_finalize_allreduce_preserves_local_rounding_and_replay``

The mcoplib entry points (``op/vllm/beam/allreduce_norm.cu``) take all
arguments positionally::

    beam_allreduce(input, output, buffer_ptrs, flags, multicast_ptr,
                   world, rank)

    beam_allreduce_norm(input, residual, post_weight, next_weight, hidden,
                        normalized, buffer_ptrs, flags, multicast_ptr,
                        local_ptr, world, rank, post_eps, next_eps, x_scale,
                        r_scale, post_norm, next_norm, scaled, one_shot,
                        small_batch, experts, expert_weights, permutation,
                        routed_scale)

``input`` is this rank's BF16 ``[tokens, hidden]`` shard. Every rank sums the
shards in FP32 (rank order, one rounding) and then runs the fused epilogue::

    x = bf16(sum over ranks of input)                  # single rounding
    if post_norm: x = rms_norm(x, post_weight, post_eps)
    if scaled:    x = bf16(x * x_scale); r = bf16(residual * r_scale)
    hidden = bf16(x + r)
    if next_norm: normalized = rms_norm(hidden, next_weight, next_eps)

``hidden``/``normalized`` are caller-allocated ``[tokens, hidden]`` BF16
buffers; ``beam_allreduce`` writes the plain reduction to ``output`` instead.
With ``experts`` set, each rank first builds its local MoE row from
``experts``/``expert_weights``/``permutation`` (``-1`` rows contribute
nothing), rounds to BF16, scales by ``routed_scale`` and only then reduces.

Two layers:

* **Host contract** (one GPU, no kernel launch): every validation branch in
  the entry point plus the zero-token no-op. These run today.
* **Numerics** (``world`` processes): the ported official assertions,
  including CUDA-graph replay after mutating the inputs and reuse of one
  workspace across batch sizes. They need an MNNVL Lamport workspace --
  per-rank buffers bound to one multicast object
  (``mcMulticastCreate``/``mcMulticastBindAddr``) plus IPC-exchanged peer
  pointers. mcoplib does not expose that allocation to Python (the same
  limitation ``test_mnnvl_multimem_reduce_scatter.py`` documents), so those
  tests skip until ``mcoplib.beam_workspace`` provides
  ``BeamAllReduceWorkspace``. ``_workspace_provider`` documents the exact
  duck-typed interface and buffer sizing the kernels assume.

Run::

    pytest unit_test/test_beam_numerics.py -k contract -v
    CUDA_VISIBLE_DEVICES=0,1 pytest unit_test/test_beam_numerics.py -k \\
        allreduce -s
"""

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Same scales as the upstream test: an FP32 post-norm weight and a scale pair
# that neither overflows nor underflows BF16.
SCALES = (0.125, 0.9682458365518543)
EPS = 1e-6
MAX_TOKENS = 1024
JOIN_TIMEOUT_S = 1800  # a broken Lamport handshake spins instead of failing

# (world_size, hidden) pairs the official test sweeps. hidden % 8 == 0 and
# hidden / 8 <= 1024 are the kernel's one-CTA-per-row limits.
WORLD_HIDDEN = [(2, 1024), (2, 8192), (4, 5120), (8, 5120)]
WORLD_HIDDEN_IDS = [f"ws{w}-h{h}" for w, h in WORLD_HIDDEN]


# ---------------------------------------------------------------------------
# References (FP32 math, matching the kernel's rounding points)
# ---------------------------------------------------------------------------
def _torch_rms_norm(x, weight, eps):
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * weight.float()
    return y.to(x.dtype)


def _torch_boundary(
    partial,
    residual,
    post_weight,
    post_eps,
    next_weight,
    next_eps,
    scales,
    post_norm=True,
):
    """Post-norm -> scaled residual add -> optional next norm.

    ``scales=None`` mirrors ``scaled=False`` (the kernel then adds x and r
    without the two BF16 multiplications).
    """
    x = partial
    if post_norm:
        x = _torch_rms_norm(x, post_weight, post_eps)
    if scales is not None:
        x = x * scales[0]
        r = residual.to(x.dtype) * scales[1]
    else:
        r = residual.to(x.dtype)
    hidden = x + r
    normalized = (
        _torch_rms_norm(hidden, next_weight, next_eps) if next_eps is not None else None
    )
    return hidden, normalized


def _dist_all_reduce_bf16(x):
    """FP32 all-reduce of the BF16 shards, rounded once (the kernel contract)."""
    if x.numel() == 0:
        return x
    reduced = x.float().cpu()
    dist.all_reduce(reduced)  # gloo group, in place
    return reduced.to(x.device).bfloat16()


def _moe_local_reference(experts, expert_weights, permutation, routed_scale):
    """Per-rank MoE row before the collective: sum, BF16, then routed scale."""
    num_tokens, top_k = permutation.shape
    hidden = experts.shape[1]
    local = torch.zeros(num_tokens, hidden, device=experts.device)
    for expert in range(top_k):
        rows = permutation[:, expert].long()
        values = experts[rows.clamp_min(0)].float()
        values = torch.where(rows[:, None] >= 0, values, 0.0)
        local = local + values * expert_weights[:, expert, None].float()
    return (local.bfloat16().float() * routed_scale).bfloat16()


def _assert_boundary_close(actual, expected, *, relative_tolerance=1e-4):
    for value, reference in zip(actual, expected):
        if reference is None:
            assert value is None
            continue
        bf16 = reference.dtype == torch.bfloat16
        torch.testing.assert_close(
            value,
            reference,
            rtol=0.016 if bf16 else 2e-5,
            atol=0.016 if bf16 else 2e-6,
        )
        # Allow isolated BF16 rounding differences, but catch a dropped rank or
        # an omitted cast between the fused stages.
        if reference.numel():
            error = (value.float() - reference.float()).norm()
            assert error <= reference.float().norm() * (
                relative_tolerance if bf16 else 2e-6
            )


def _assert_bf16_close(actual, expected, *, relative_tolerance=1e-4):
    _assert_boundary_close(
        (actual,), (expected,), relative_tolerance=relative_tolerance
    )


# ---------------------------------------------------------------------------
# Op lookup
# ---------------------------------------------------------------------------
def _beam_ops():
    import mcoplib._C  # noqa: F401  Registers torch.ops._C.
    if not hasattr(torch.ops._C, "beam_allreduce"):
        pytest.skip("Beam kernels not built (VLLM_ENABLE_BEAM_KERNELS=OFF)")
    return torch.ops._C.beam_allreduce, torch.ops._C.beam_allreduce_norm


def _flags():
    """Flag storage the kernel reinterprets as uint32: two uint4 headers,
    bytes_to_clear[0..3] and the arrival counter."""
    return torch.zeros(16, dtype=torch.int32, device="cuda")


def _buffers(tokens, hidden):
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    hidden_buf = torch.empty_like(x)
    normalized = torch.empty_like(x)
    return x, out, hidden_buf, normalized


# ---------------------------------------------------------------------------
# Host contract: validation happens before any kernel launch, so one GPU and
# dummy workspace pointers are enough. A launched kernel would spin forever
# instead of failing, which is why every case below trips a check.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ops_registered():
    allreduce, norm = _beam_ops()
    assert callable(allreduce)
    assert callable(norm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32], ids=("fp16", "fp32")
)
def test_allreduce_rejects_non_bf16(dtype):
    allreduce, _ = _beam_ops()
    x = torch.randn(4, 128, dtype=dtype, device="cuda")
    with pytest.raises(RuntimeError, match="BF16 input"):
        allreduce(x, torch.empty_like(x), 0, _flags(), 0, 2, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_allreduce_rejects_bad_shard_layout():
    allreduce, _ = _beam_ops()
    flags = _flags()

    # 1-D input.
    x = torch.randn(128, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="contiguous"):
        allreduce(x, torch.empty_like(x), 0, flags, 0, 2, 0)

    # Non-contiguous column slice.
    wide = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
    shard = wide[:, :128]
    assert not shard.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        allreduce(shard, torch.empty_like(shard), 0, flags, 0, 2, 0)

    # hidden must be a multiple of the 8-element vector width.
    x = torch.randn(4, 132, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match=r"8k"):
        allreduce(x, torch.empty_like(x), 0, flags, 0, 2, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("world", [1, 3, 16])
def test_allreduce_rejects_bad_world(world):
    allreduce, _ = _beam_ops()
    x = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="TP2/4/8"):
        allreduce(x, torch.empty_like(x), 0, _flags(), 0, world, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_norm_rejects_bad_input():
    _, norm = _beam_ops()
    flags = _flags()

    x = torch.randn(4, 128, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="BF16 input"):
        norm(x, x, None, None, torch.empty_like(x), None, 0, flags, 0, 0, 2, 0,
             EPS, EPS, 1.0, 1.0, False, False, False, True, False, None, None,
             None, 1.0)

    noncontig = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")[:, :128]
    with pytest.raises(RuntimeError, match="contiguous"):
        norm(noncontig, noncontig, None, None, torch.empty_like(noncontig), None,
             0, flags, 0, 0, 2, 0, EPS, EPS, 1.0, 1.0, False, False, False,
             True, False, None, None, None, 1.0)

    with pytest.raises(RuntimeError, match="TP2/4/8"):
        x = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
        norm(x, x, None, None, torch.empty_like(x), None, 0, flags, 0, 0, 5, 0,
             EPS, EPS, 1.0, 1.0, False, False, False, True, False, None, None,
             None, 1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_norm_rejects_unsupported_geometry():
    """hidden / 8 must fit one CTA, otherwise adjustGridConfig asks for >1 load."""
    _, norm = _beam_ops()
    x = torch.randn(4, 16384, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="loads"):
        norm(x, x, None, None, torch.empty_like(x), None, 0, _flags(), 0, 0, 2,
             0, EPS, EPS, 1.0, 1.0, False, False, False, True, False, None,
             None, None, 1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_norm_rejects_small_batch_on_the_two_shot_path():
    """small_batch is only meaningful for the one-shot kernel."""
    _, norm = _beam_ops()
    x = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="small_batch"):
        norm(x, x, None, None, torch.empty_like(x), None, 0, _flags(), 0, 0, 2,
             0, EPS, EPS, 1.0, 1.0, False, False, False, False, True, None,
             None, None, 1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_norm_rejects_experts_without_routing_metadata():
    """The MoE finalize needs weights and a permutation alongside experts."""
    _, norm = _beam_ops()
    tokens, hidden = 4, 128
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    experts = torch.randn(tokens * 8, hidden, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="expert_weights"):
        norm(x, x, None, None, torch.empty_like(x), None, 0, _flags(), 0, 0, 2,
             0, EPS, EPS, 1.0, 1.0, False, False, False, True, False, experts,
             None, None, 1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_tokens_is_a_noop():
    """M=0 returns before the launch and must not write any buffer."""
    allreduce, norm = _beam_ops()
    flags = _flags()

    x = torch.empty(0, 128, dtype=torch.bfloat16, device="cuda")
    sentinel = torch.full((1, 128), 3.0, dtype=torch.bfloat16, device="cuda")
    allreduce(x, sentinel[:0], 0, flags, 0, 2, 0)
    norm(x, x, None, None, sentinel[:0], sentinel[:0], 0, flags, 0, 0, 2, 0,
         EPS, EPS, 1.0, 1.0, False, True, True, True, False, None, None, None,
         1.0)
    torch.testing.assert_close(sentinel, torch.full_like(sentinel, 3.0))


# ---------------------------------------------------------------------------
# Numerics: multi-process, needs a multicast-bound Lamport workspace
# ---------------------------------------------------------------------------
def _workspace_provider():
    """Return the MNNVL workspace class, or skip.

    Required duck-typed interface (mirrors ``flashinfer.comm.mnnvl``
    ``AllReduceWorkspace``)::

        cls(group, hidden_size, max_tokens)
        .flags                      -> CUDA int32/uint32 tensor, >= 9 words
        .buffer_ptrs()              -> int: device array of `world` pointers
        .multicast_ptr()            -> int: multicast VA of the workspace
        .local_ptr()                -> int: this rank's own Lamport buffer
        .small_batch_max_tokens     -> int
        .separate_norm_min_tokens   -> int | None

    Buffer sizing the kernels assume (see ``mnnvl_lamport.cuh``), per rank:

    * three Lamport buffers, each ``bytes_per_buffer`` bytes, initialised to
      the FP32 ``-0.0`` sentinel (``0x80000000`` per word);
    * two-shot (``one_shot=False``): stage 0 scatter holds
      ``round_up(tokens, world) * hidden * 2`` bytes, stage 1 broadcast holds
      ``tokens * hidden * 2`` bytes, so ``bytes_per_buffer`` is twice the
      larger of the two;
    * one-shot (``one_shot=True``): a single stage of
      ``tokens * hidden * world * 2`` bytes;
    * the whole region is bound 1:1 into one multicast object at identical
      offsets on every rank, so the rank that writes ``multicast_ptr`` lands
      in every peer's own buffer;
    * ``flags`` = {current=0, dirty, bytes_per_buffer, num_stages,
      bytes_to_clear[0..3], counter=0}.
    """
    try:
        from mcoplib.beam_workspace import BeamAllReduceWorkspace
    except ImportError as exc:  # pragma: no cover - environment dependent
        pytest.skip(
            "MNNVL multicast workspace unavailable (mcoplib does not expose "
            f"mcMulticastCreate/mcMulticastBindAddr to Python): {exc}"
        )
    return BeamAllReduceWorkspace


def _make_workspace(group, hidden, max_tokens, provider):
    return provider(group, hidden, max_tokens)


def _allreduce_args(ws, world, rank):
    return dict(
        buffer_ptrs=ws.buffer_ptrs(),
        flags=ws.flags,
        multicast_ptr=ws.multicast_ptr(),
        world=world,
        rank=rank,
    )


def _norm_args(ws, world, rank):
    args = _allreduce_args(ws, world, rank)
    args["local_ptr"] = ws.local_ptr()
    return args


def _free_port():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init_dist(rank, world_size, port):
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    return dist.new_group(backend="gloo")


def _call_norm(op, x, residual, post_weight, next_weight, hidden_buf,
               normalized, *, post_norm, next_norm, scaled, one_shot,
               small_batch, eps, args, experts=None, expert_weights=None,
               permutation=None, routed_scale=1.0):
    op(
        x,
        residual,
        post_weight if post_norm else None,
        next_weight if next_norm else None,
        hidden_buf,
        normalized if next_norm else None,
        post_eps=eps,
        next_eps=eps if next_norm else 0.0,
        x_scale=SCALES[0],
        r_scale=SCALES[1],
        post_norm=post_norm,
        next_norm=next_norm,
        scaled=scaled,
        one_shot=one_shot,
        small_batch=small_batch,
        experts=experts,
        expert_weights=expert_weights,
        permutation=permutation,
        routed_scale=routed_scale,
        **args,
    )
    return hidden_buf, (normalized if next_norm else None)


# (tokens, post_norm, next_norm, scaled, one_shot, small_batch): every
# epilogue switch at a small batch, then the token sweep on the full mode.
NORM_CASES = [
    (0, True, True, True, False, False),
    (512, True, True, True, False, False),
    (1, True, False, True, False, False),
    (7, False, True, True, False, False),
    (7, True, True, False, False, False),
    (7, True, True, True, True, False),
    (7, True, True, True, True, True),
    (513, True, True, True, False, False),
    (513, True, True, True, True, True),
]


def _allreduce_worker(rank, world_size, port, hidden, provider):
    import mcoplib._C  # noqa: F401

    group = _init_dist(rank, world_size, port)
    ws = _make_workspace(group, hidden, MAX_TOKENS, provider)
    args = _allreduce_args(ws, world_size, rank)
    op = torch.ops._C.beam_allreduce

    x = torch.empty(MAX_TOKENS, hidden, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    for tokens in (0, 1, 7, 513, MAX_TOKENS):
        x.normal_()
        # A payload of -0.0 collides with the Lamport sentinel; the kernel must
        # sanitize it instead of spinning on its own data.
        x[:, ::7] = -0.0
        op(x[:tokens], out[:tokens], **args)
        torch.cuda.synchronize()
        _assert_bf16_close(out[:tokens], _dist_all_reduce_bf16(x[:tokens]))

        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op(x[:tokens], out[:tokens], **args)
        for _ in range(2):
            x.mul_(0.5)
            graph.replay()
            _assert_bf16_close(out[:tokens], _dist_all_reduce_bf16(x[:tokens]))
        graph.reset()
        dist.barrier()

    dist.barrier()
    dist.destroy_process_group()
    sys.stdout.flush()
    os._exit(0)


def _norm_worker(rank, world_size, port, hidden, provider):
    import mcoplib._C  # noqa: F401

    group = _init_dist(rank, world_size, port)
    ws = _make_workspace(group, hidden, MAX_TOKENS, provider)
    args = _norm_args(ws, world_size, rank)
    op = torch.ops._C.beam_allreduce_norm

    torch.manual_seed(42)
    post_weight = torch.randn(hidden, dtype=torch.bfloat16, device="cuda")
    next_weight = torch.randn(hidden, dtype=torch.bfloat16, device="cuda")

    x = torch.empty(MAX_TOKENS, hidden, dtype=torch.bfloat16, device="cuda")
    residual = torch.empty_like(x)
    hidden_buf = torch.empty_like(x)
    normalized = torch.empty_like(x)

    for tokens, post_norm, next_norm, scaled, one_shot, small_batch in NORM_CASES:
        residual.normal_()
        torch.manual_seed(1000 + rank + tokens)
        x.normal_()
        x[:, ::7] = -0.0

        def run():
            return _call_norm(
                op,
                x[:tokens],
                residual[:tokens],
                post_weight,
                next_weight,
                hidden_buf[:tokens],
                normalized[:tokens],
                post_norm=post_norm,
                next_norm=next_norm,
                scaled=scaled,
                one_shot=one_shot,
                small_batch=small_batch,
                eps=EPS,
                args=args,
            )

        def check(actual):
            reduced = _dist_all_reduce_bf16(x[:tokens])
            expected = _torch_boundary(
                reduced,
                residual[:tokens],
                post_weight,
                EPS,
                next_weight,
                EPS if next_norm else None,
                SCALES if scaled else None,
                post_norm=post_norm,
            )
            _assert_boundary_close(actual, expected)

        check(run())
        torch.cuda.synchronize()

        # The Lamport flag rotation must survive capture: replay with new data.
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for _ in range(2):
            x.mul_(0.5)
            residual.mul_(0.5)
            graph.replay()
            check(captured)
        graph.reset()
        dist.barrier()

    dist.barrier()
    dist.destroy_process_group()
    sys.stdout.flush()
    os._exit(0)


def _moe_worker(rank, world_size, port, hidden, provider):
    import mcoplib._C  # noqa: F401

    group = _init_dist(rank, world_size, port)
    ws = _make_workspace(group, hidden, MAX_TOKENS, provider)
    args = _norm_args(ws, world_size, rank)
    op = torch.ops._C.beam_allreduce_norm
    top_k = 8

    torch.manual_seed(42)
    post_weight = torch.randn(hidden, dtype=torch.bfloat16, device="cuda")
    next_weight = torch.randn(hidden, dtype=torch.bfloat16, device="cuda")

    for iteration, tokens in enumerate((1, 127, 513)):
        residual = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
        experts = torch.randn(tokens * top_k, hidden, dtype=torch.bfloat16,
                              device="cuda")
        weights = torch.rand(tokens, top_k, device="cuda") / top_k
        if iteration % 2:
            weights = weights.bfloat16()  # both expert-weight dtypes
        permutation = torch.randperm(tokens * top_k, device="cuda",
                                     dtype=torch.int32).view(tokens, top_k)
        permutation[::3, -1] = -1  # empty routes
        routed_scale = 2.5 if iteration % 2 else 1.0
        next_norm = iteration % 2 == 0
        x = torch.zeros(tokens, hidden, dtype=torch.bfloat16, device="cuda")
        hidden_buf = torch.empty_like(residual)
        normalized = torch.empty_like(residual)

        def run(x=x):
            return _call_norm(
                op,
                x,
                residual,
                post_weight,
                next_weight,
                hidden_buf,
                normalized,
                post_norm=True,
                next_norm=next_norm,
                scaled=True,
                one_shot=False,
                small_batch=False,
                eps=EPS,
                args=args,
                experts=experts,
                expert_weights=weights,
                permutation=permutation,
                routed_scale=routed_scale,
            )

        def check(actual, experts=experts):
            local = _moe_local_reference(
                experts, weights, permutation, routed_scale
            )
            reduced = _dist_all_reduce_bf16(local)
            expected = _torch_boundary(
                reduced,
                residual,
                post_weight,
                EPS,
                next_weight,
                EPS if next_norm else None,
                SCALES,
            )
            _assert_boundary_close(actual, expected)

        check(run())
        torch.cuda.synchronize()

        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for _ in range(2):
            experts.mul_(0.5)
            graph.replay()
            check(captured)
        graph.reset()
        dist.barrier()

    dist.barrier()
    dist.destroy_process_group()
    sys.stdout.flush()
    os._exit(0)


def _spawn(fn, args, nprocs):
    """Spawn one process per rank; a Lamport spin must fail, not hang."""
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=fn, args=(i,) + tuple(args), daemon=False)
        for i in range(nprocs)
    ]
    for proc in procs:
        proc.start()
    failed = None
    for proc in procs:
        proc.join(JOIN_TIMEOUT_S)
        if proc.exitcode != 0 and failed is None:
            failed = proc.exitcode
    alive = [i for i, proc in enumerate(procs) if proc.is_alive()]
    if alive:
        for i in alive:
            print(
                f"[rank {i}] still running after {JOIN_TIMEOUT_S}s -- Lamport "
                "spin deadlock? terminating",
                file=sys.stderr,
            )
            procs[i].terminate()
            procs[i].join(10)
        pytest.fail(f"ranks {alive} timed out (Lamport spin deadlock?)")
    if failed is not None:
        pytest.fail(f"a worker rank failed with exit code {failed}")


def _skip_unless_runnable(world_size):
    if not torch.cuda.is_available():
        pytest.skip("CUDA (MACA) required")
    if torch.cuda.device_count() < world_size:
        pytest.skip(
            f"requires {world_size} GPUs, have {torch.cuda.device_count()}"
        )
    _beam_ops()  # skips when VLLM_ENABLE_BEAM_KERNELS=OFF
    return _workspace_provider()


@pytest.mark.parametrize("world_size,hidden", WORLD_HIDDEN, ids=WORLD_HIDDEN_IDS)
def test_allreduce_matches_dist_all_reduce(world_size, hidden):
    """Every token count, including -0.0 payloads and graph replay."""
    provider = _skip_unless_runnable(world_size)
    _spawn(
        _allreduce_worker,
        (world_size, _free_port(), hidden, provider),
        nprocs=world_size,
    )


@pytest.mark.parametrize("world_size,hidden", WORLD_HIDDEN, ids=WORLD_HIDDEN_IDS)
def test_allreduce_norm_boundary(world_size, hidden):
    """One-shot / two-shot x post-norm / next-norm / scaled, with replay."""
    provider = _skip_unless_runnable(world_size)
    _spawn(
        _norm_worker,
        (world_size, _free_port(), hidden, provider),
        nprocs=world_size,
    )


@pytest.mark.parametrize("world_size", [2, 4], ids=("ws2", "ws4"))
def test_moe_finalize_allreduce(world_size):
    """Local MoE rounding (both weight dtypes) then reduce, with replay."""
    provider = _skip_unless_runnable(world_size)
    _spawn(
        _moe_worker,
        (world_size, _free_port(), 5120, provider),
        nprocs=world_size,
    )
