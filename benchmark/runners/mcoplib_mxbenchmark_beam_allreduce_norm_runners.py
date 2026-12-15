# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.beam_allreduce_norm.

Op signature (all positional, see op/vllm/beam/allreduce_norm.cu)::

    beam_allreduce_norm(input, residual, post_weight, next_weight, hidden,
                        normalized, buffer_ptrs, flags, multicast_ptr,
                        local_ptr, world, rank, post_eps, next_eps,
                        x_scale, r_scale, post_norm, next_norm, scaled,
                        one_shot, small_batch, experts, expert_weights,
                        permutation, routed_scale)

In deployment this is one process per TP rank on its own GPU.  ``mcast_ptr`` is
a multicast VA that maps 1:1 onto every rank's own Lamport buffer, so a store
through it lands in every peer's workspace.  There is no multi-rank harness
here, so the benchmark runs the kernel in **mirror mode** on a single GPU:

  * every entry of ``buffer_ptrs``, ``multicast_ptr`` and ``local_ptr`` point
    at one Lamport region, so this rank's stores are the ones it later polls
    (two-shot additionally parks the peer ranks' scatter destinations outside
    that region -- see ``_make_workspace``);
  * the peer slots are pre-filled with ``+0.0`` -- *not* the Lamport ``-0.0``
    sentinel -- so the kernel's peer poll (``waitOneshotRemoteRanks`` /
    ``reduceLamportRanksChunked``) sees valid data immediately and the sum
    reduces to this rank's own shard;
  * the flag word block is restored before every launch.  Word 0/2/3 hold the
    current buffer, ``bytes_per_buffer`` and ``num_stages``, word 8 the CTA
    arrival counter the kernel spins on, and ``bytes_to_clear`` must stay 0 --
    the kernel refills a dirty buffer with the ``-0.0`` sentinel, which would
    turn the pre-filled peer slots back into "not yet arrived" and deadlock the
    next launch.

Consequences for the numbers and for the accuracy check:

  * the latency is one rank's share of the collective (that is what a TP rank
    pays), not a world_size-times-larger problem;
  * the reduced row equals this rank's shard, so the reference epilogue is
    applied to ``input`` directly instead of to a sum of ``world`` shards;
  * two-shot (``one_shot=False``) only reduces/broadcasts the tokens owned by
    this rank (``token % world == rank``); the other rows are not part of the
    contract, so verification compares the owned rows only.

Requires the Beam kernels (``VLLM_ENABLE_BEAM_KERNELS=ON``) and ``hidden % 8
== 0`` with ``hidden / 8 <= 1024`` (one CTA per row, ``loads == 1``).
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C  # noqa: F401  registers torch.ops._C
except ImportError:
    pass

# Same constants as unit_test/test_beam_numerics.py: an FP32 post-norm weight
# and a scale pair that neither overflows nor underflows BF16.
SCALES = (0.125, 0.9682458365518543)
EPS = 1e-6
LAMPORT_BUFFERS = 3  # mnnvl_lamport.cuh: LamportBufferLayout::sNumLamportBuffers


def _rms_norm_bf16(x, weight, eps):
    """FP32 math with the kernel's rounding points (one BF16 cast at the end)."""
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _epilogue_bf16(value, residual, post_weight, next_weight, post_eps,
                   next_eps, scales, post_norm, next_norm):
    """Reference for one rank: post-norm -> scaled residual add -> next norm.

    ``scales=None`` mirrors ``scaled=False`` (no BF16 multiplications).
    ``value`` is the already reduced (this rank's) row.
    """
    x = _rms_norm_bf16(value, post_weight, post_eps) if post_norm else value
    if scales is not None:
        x = (x.float() * scales[0]).to(x.dtype)
        r = (residual.float() * scales[1]).to(x.dtype)
    else:
        r = residual
    hidden = (x.float() + r.float()).to(x.dtype)
    normalized = (
        _rms_norm_bf16(hidden, next_weight, next_eps) if next_norm else None
    )
    return hidden, normalized


def _make_workspace(tokens, hidden, world, one_shot, device):
    """Single-GPU mirror-mode MNNVL Lamport workspace.

    Layout (mnnvl_lamport.cuh): three buffers of ``bytes_per_buffer`` bytes,
    each split into ``num_stages`` stages.

      * one-shot: one stage of ``tokens * hidden * world * 2`` bytes (every
        rank writes its own slot of the packed ``[token][rank][hidden]`` row);
      * two-shot: two stages -- scatter ``round_up(tokens, world) * hidden * 2``
        and broadcast ``tokens * hidden * 2`` -- so ``bytes_per_buffer`` is
        twice the larger one.

    The region is zeroed, i.e. ``+0.0``: that is a legal payload but *not* the
    ``-0.0`` sentinel the kernel polls for, which is what stands in for the
    peers that do not exist in mirror mode.
    """
    if one_shot:
        num_stages = 1
        bytes_per_buffer = tokens * hidden * world * 2
        # One packed [token][rank][hidden] row: this rank writes its own slot
        # and reads every slot back, so all pointers may alias.
        ptr_offsets = [0] * world
        extra_bytes = 0
    else:
        num_stages = 2
        # Scatter layout is [token / world][rank][hidden], so a stage holds
        # round_up(tokens, world) rows of hidden elements.
        scatter = ((tokens + world - 1) // world) * world * hidden * 2
        broadcast = tokens * hidden * 2
        bytes_per_buffer = 2 * max(scatter, broadcast)
        # The scatter stage writes token t into rank (t % world)'s buffer.  If
        # every pointer aliased, a peer-owned token would land exactly in the
        # slot the local reduce polls for that peer -- mirror mode has no real
        # peer to supply it, so the reduce would sum that token instead (and
        # race with it).  Only rank 0's slots are read back, so park the other
        # ranks' scatter destinations after the three Lamport buffers.
        lane_bytes = scatter
        ptr_offsets = [0] + [
            LAMPORT_BUFFERS * bytes_per_buffer + (r - 1) * lane_bytes
            for r in range(1, world)
        ]
        extra_bytes = (world - 1) * lane_bytes

    total_bytes = LAMPORT_BUFFERS * bytes_per_buffer + extra_bytes
    buf = torch.zeros(max(total_bytes // 4, 1), dtype=torch.int32, device=device)
    # flags[0..3] = {current, dirty, bytes_per_buffer, num_stages},
    # flags[4..7] = bytes_to_clear (stays 0 in mirror mode), flags[8] = counter.
    flags = torch.zeros(16, dtype=torch.int32, device=device)
    flags_init = torch.tensor(
        [0, 0, bytes_per_buffer, num_stages, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        dtype=torch.int32, device=device)
    ptrs = torch.tensor([buf.data_ptr() + off for off in ptr_offsets],
                        dtype=torch.int64, device=device)
    return buf, flags, flags_init, ptrs


class Beam_allreduce_norm_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.hidden_size = config.get("hidden_size", 4096)
        self.world = config.get("world", 2)
        self.one_shot = config.get("one_shot", True)
        self.small_batch = config.get("small_batch", False)
        self.post_norm = config.get("post_norm", True)
        self.next_norm = config.get("next_norm", True)
        self.scaled = config.get("scaled", True)
        self.post_eps = config.get("post_eps", EPS)
        self.next_eps = config.get("next_eps", EPS)
        self.x_scale = config.get("x_scale", SCALES[0])
        self.r_scale = config.get("r_scale", SCALES[1])
        self.seed = config.get("seed", 42)
        # The op takes raw pointers, so the workspace tensors must outlive the
        # launcher closures that captured them.
        self._keepalive = []

        if self.dtype != torch.bfloat16:
            raise ValueError("beam_allreduce_norm only supports bfloat16")
        if self.world not in (2, 4, 8):
            raise ValueError(f"world must be one of 2/4/8, got {self.world}")
        if self.hidden_size % 8 or self.hidden_size // 8 > 1024:
            raise ValueError(
                "hidden_size must be a multiple of 8 with hidden/8 <= 1024 "
                f"(one CTA per row), got {self.hidden_size}")
        if self.small_batch and not self.one_shot:
            raise ValueError("small_batch is only available on the one-shot path")

    def define_metrics(self, state):
        tokens, dim = self.num_tokens, self.hidden_size
        es = 2  # bfloat16
        if not self.one_shot:
            mode = "two_shot"
        elif self.small_batch:
            mode = "one_shot/small_batch"
        else:
            mode = "one_shot"
        # Everything that identifies a case must live in the three fixed
        # columns (Op / dtype / Shape): the unified baseline CSV has a frozen
        # schema and get_row_key() matches on exactly those fields, so a custom
        # add_summary() column would both grow the CSV and make every epilogue
        # variant collide into one row.
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape", f"({tokens} {dim}) world={self.world} {mode} "
                     f"post_norm={self.post_norm} next_norm={self.next_norm} "
                     f"scaled={self.scaled}")

        row = tokens * dim
        weights = 2 * dim if (self.post_norm or self.next_norm) else 0
        # Lamport traffic: this rank writes its own slot and reads every rank's
        # slot back (the reduce is one packed load per rank).
        ws_write = row if self.one_shot else row + row // self.world
        ws_read = row * self.world if self.one_shot else row + row

        reads = row * 2 + weights + ws_read          # shard + residual + ws
        writes = row + ws_write                      # hidden (+ epsilon) + ws
        if self.next_norm:
            writes += row                            # normalized
        if not self.one_shot:
            reads += row                             # broadcast stage read-back
        state.add_element_count(reads + writes)
        state.add_global_memory_reads(reads * es)
        state.add_global_memory_writes(writes * es)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        x = torch.randn(self.num_tokens, self.hidden_size,
                        dtype=torch.bfloat16, device=dev)
        residual = torch.randn_like(x)
        post_weight = (torch.randn(self.hidden_size, dtype=torch.bfloat16,
                                   device=dev) if self.post_norm else None)
        next_weight = (torch.randn(self.hidden_size, dtype=torch.bfloat16,
                                   device=dev) if self.next_norm else None)
        hidden_buf = torch.empty_like(x)
        normalized = torch.empty_like(x) if self.next_norm else None
        buf, flags, flags_init, ptrs = _make_workspace(
            self.num_tokens, self.hidden_size, self.world, self.one_shot, dev)
        self._flags = flags
        self._flags_init = flags_init
        self._keepalive.append((buf, ptrs))
        args = (
            x, residual, post_weight, next_weight, hidden_buf, normalized,
            ptrs.data_ptr(), flags, buf.data_ptr(), buf.data_ptr(),
            self.world, 0,
            self.post_eps, self.next_eps if self.next_norm else 0.0,
            self.x_scale, self.r_scale,
            self.post_norm, self.next_norm, self.scaled,
            self.one_shot, self.small_batch,
            None, None, None, 1.0,
        )
        return args, hidden_buf, normalized, x, residual, post_weight, next_weight

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            args, *_ = self._prepare(f"cuda:{dev_id}", self.seed)
        return self.make_launcher(
            dev_id, torch.ops._C.beam_allreduce_norm, *args)

    def make_launcher(self, dev_id, op_func, *args):
        # The Lamport flag block carries the buffer index, the buffer geometry
        # and the CTA arrival counter, all of which the kernel advances. Mirror
        # mode additionally relies on bytes_to_clear staying 0 so the pre-filled
        # peer slots are never re-sentinel-ed, so restore the block every call.
        flags, flags_init = self._flags, self._flags_init

        def launcher(launch):
            stream = self.as_torch_stream(launch.get_stream(), dev_id)
            with torch.cuda.stream(stream):
                flags.copy_(flags_init)
                op_func(*args)
        return launcher

    def run_verification(self, dev_id):
        """Compare against the mirror-mode reference (this rank's shard only)."""
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        self.num_tokens = min(self.num_tokens, 128)  # keep the check cheap
        try:
            (args, hidden_buf, normalized, x, residual, post_weight,
             next_weight) = self._prepare(dev, self.seed)
            self._flags.copy_(self._flags_init)
            torch.ops._C.beam_allreduce_norm(*args)
            torch.cuda.synchronize(dev)

            exp_hidden, exp_norm = _epilogue_bf16(
                x, residual, post_weight, next_weight, self.post_eps,
                self.next_eps,
                (self.x_scale, self.r_scale) if self.scaled else None,
                self.post_norm, self.next_norm)

            # Two-shot only reduces the tokens this rank owns.
            owned = slice(None) if self.one_shot else slice(0, None, self.world)
            passed, diff = self.check_diff(hidden_buf[owned], exp_hidden[owned],
                                           threshold=0.999)
            if self.next_norm:
                ok_norm, diff_norm = self.check_diff(
                    normalized[owned], exp_norm[owned], threshold=0.999)
                passed = passed and ok_norm
                diff = max(diff, diff_norm)
            return passed, diff
        finally:
            self.num_tokens = saved
