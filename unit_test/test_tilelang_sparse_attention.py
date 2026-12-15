"""Accuracy, dispatch, and resource tests for TileLang sparse attention.

Run the default decode-focused suite on a GPU machine with::

    pytest -q -s unit_test/test_tilelang_sparse_attention.py

Run the larger prefill smoke case explicitly with::

    pytest -q -s -m full unit_test/test_tilelang_sparse_attention.py

The tests intentionally use a small KV cache and padded sparse indices.  They
exercise H4/H8/H16/H32/H64 with D512/TopK2112 without depending on large
external dumps or allocating the production-size KV cache.
"""

from __future__ import annotations

import math
import os
import statistics

import pytest
import torch


pytest.importorskip("tilelang")

from mcoplib import tilelang_sparse_attention as sparse_attention


NUM_HEADS = 64
HEAD_DIM = 512
TOPK = 2112
KV_LEN = 4096
SM_SCALE = 0.0625
COSINE_THRESHOLD = 0.99999

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="TileLang sparse attention requires a GPU"
)


def _make_inputs(
    q_len: int,
    pattern: str,
    valid_count: int,
    num_heads: int = NUM_HEADS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 1 <= valid_count <= TOPK:
        raise ValueError("valid_count must be in [1, TOPK]")

    device = torch.device("cuda")
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)

    q = torch.randn(
        (q_len, num_heads, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    kv = torch.empty(
        (KV_LEN, 1, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    kv.normal_(mean=0.0, std=0.02)

    base = (torch.arange(valid_count, dtype=torch.int64) * 631) % KV_LEN
    if pattern == "shared":
        valid_indices = base.unsqueeze(0).expand(q_len, valid_count)
    elif pattern == "disjoint":
        offsets = torch.arange(q_len, dtype=torch.int64).unsqueeze(1) * 1049
        valid_indices = (base.unsqueeze(0) + offsets) % KV_LEN
    else:
        raise ValueError(f"unsupported pattern: {pattern}")

    indices = torch.full((q_len, TOPK), -1, dtype=torch.int32)
    indices[:, :valid_count] = valid_indices.to(torch.int32)
    return q, kv, indices.unsqueeze(1).to(device)


def _reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """CPU FP64 reference that computes only valid sparse entries."""

    q_cpu = q.cpu().double()
    kv_cpu = kv.cpu().double()
    indices_cpu = indices[:, 0, :].cpu().long()
    output = torch.empty_like(q_cpu)

    for token in range(q_cpu.shape[0]):
        token_indices = indices_cpu[token]
        token_indices = token_indices[token_indices >= 0]
        selected_kv = kv_cpu[token_indices, 0, :]
        scores = torch.matmul(q_cpu[token], selected_kv.transpose(0, 1))
        probabilities = torch.softmax(scores * SM_SCALE, dim=-1)
        output[token] = torch.matmul(probabilities, selected_kv)
    return output


def _normalize_output(output: torch.Tensor) -> torch.Tensor:
    if output.ndim == 4 and output.shape[0] == 1:
        return output.squeeze(0)
    return output


def _cosine_metrics(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> tuple[float, float]:
    actual = actual.cpu().double()
    expected = expected.cpu().double()
    global_cosine = torch.nn.functional.cosine_similarity(
        actual.reshape(1, -1), expected.reshape(1, -1), dim=1
    ).item()
    row_cosines = torch.nn.functional.cosine_similarity(
        actual.reshape(-1, actual.shape[-1]), expected.reshape(-1, expected.shape[-1]), dim=1
    )
    return global_cosine, row_cosines.min().item()


def _benchmark_us(call, warmup: int, samples: int) -> dict[str, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            call()
        torch.cuda.synchronize()

        timings = []
        for _ in range(samples):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            call()
            end.record()
            end.synchronize()
            timings.append(float(start.elapsed_time(end)) * 1000.0)

    ordered = sorted(timings)
    p90_index = min(len(ordered) - 1, int(0.9 * len(ordered)))
    return {
        "mean_us": statistics.fmean(timings),
        "p50_us": statistics.median(timings),
        "p90_us": ordered[p90_index],
        "min_us": min(timings),
        "max_us": max(timings),
    }


def _assert_optional_latency_limit(stats: dict[str, float], env_name: str) -> None:
    configured = os.getenv(env_name)
    if configured is not None:
        assert stats["p50_us"] <= float(configured), (
            f"p50 {stats['p50_us']:.3f} us exceeds {env_name}={configured} us"
        )


@requires_gpu
@pytest.mark.parametrize("num_heads", (64, 32, 16, 8, 4))
@pytest.mark.parametrize(
    ("q_len", "pattern"),
    ((1, "shared"), (6, "shared"), (6, "disjoint")),
)
def test_public_decode_matches_fp64_reference(
    q_len: int, pattern: str, num_heads: int
) -> None:
    q, kv, indices = _make_inputs(q_len, pattern, valid_count=64, num_heads=num_heads)

    with torch.inference_mode():
        actual = sparse_attention.tilelang_sparse_fwd(
            q, kv, indices, SM_SCALE, d_v=HEAD_DIM, return_lse=False
        )
        torch.cuda.synchronize()
        expected = _reference(q, kv, indices)

    actual = _normalize_output(actual)
    global_cosine, row_min_cosine = _cosine_metrics(actual, expected)

    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    assert global_cosine >= COSINE_THRESHOLD
    assert row_min_cosine >= COSINE_THRESHOLD
    assert torch.allclose(actual.cpu().double(), expected, atol=0.05, rtol=0.05)


def _assert_matches_reference(actual, q, kv, indices):
    torch.cuda.synchronize()
    assert actual.shape == (1, *q.shape)
    assert actual.dtype == q.dtype
    actual = actual.squeeze(0)
    expected = _reference(q, kv, indices)
    global_cosine, row_min_cosine = _cosine_metrics(actual, expected)
    assert torch.isfinite(actual).all()
    assert global_cosine >= COSINE_THRESHOLD, global_cosine
    assert row_min_cosine >= COSINE_THRESHOLD, row_min_cosine
    assert torch.allclose(actual.cpu().double(), expected, atol=0.05, rtol=0.05)


@requires_gpu
@pytest.mark.parametrize("num_heads", (64, 32, 16, 8, 4))
@pytest.mark.parametrize("q_len", (1, 129))
def test_multiple_nonempty_splits(num_heads, q_len):
    q, kv, indices = _make_inputs(q_len, "disjoint", 8, num_heads)
    values = indices[:, :, :8].clone()
    indices.fill_(-1)
    # Both sides of decode/prefill split boundaries, with empty groups between.
    slots = [0, 191, 192, 193, 1055, 1056, 1057, 2111]
    indices[:, :, slots] = values
    # Prefill also includes queries whose entire first split is empty.
    if q_len > 1:
        indices[1::2, :, :1056] = -1
    with torch.inference_mode():
        actual = sparse_attention.tilelang_sparse_fwd(q, kv, indices, SM_SCALE)
    _assert_matches_reference(actual, q, kv, indices)


@requires_gpu
@pytest.mark.parametrize("num_heads", (64, 32, 16, 8, 4))
def test_full_topk_matches_reference(num_heads):
    q, kv, indices = _make_inputs(1, "shared", TOPK, num_heads)
    # Increase score variation so split merging must use nonuniform weights.
    q.mul_(16)
    with torch.inference_mode():
        actual = sparse_attention.tilelang_sparse_fwd(q, kv, indices, SM_SCALE)
    _assert_matches_reference(actual, q, kv, indices)


@requires_gpu
@pytest.mark.parametrize("num_heads", (64, 32, 16, 8, 4))
def test_public_topk_fallback_matches_reference(num_heads, monkeypatch):
    q, kv, indices = _make_inputs(6, "disjoint", 193, num_heads)
    indices = indices[:, :, :2048].contiguous()
    calls = []
    original = sparse_attention.sparse_attention_fwd_kernel_v1

    def fallback(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(sparse_attention, "sparse_attention_fwd_kernel_v1", fallback)
    with torch.inference_mode():
        actual = sparse_attention.tilelang_sparse_fwd(q, kv, indices, SM_SCALE)
    assert len(calls) == 1
    _assert_matches_reference(actual, q, kv, indices)


@requires_gpu
@pytest.mark.parametrize(("num_heads", "dim"), ((4, 256), (12, 512), (96, 512)))
@pytest.mark.parametrize("q_len", (1, 129))
def test_public_shape_fallback_matches_reference(num_heads, dim, q_len, monkeypatch):
    q, kv, indices = _make_inputs(q_len, "disjoint", 8, num_heads)
    q, kv = q[:, :, :dim].contiguous(), kv[:, :, :dim].contiguous()
    calls = []
    original = sparse_attention.sparse_attention_fwd_kernel_v1

    def fallback(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(sparse_attention, "sparse_attention_fwd_kernel_v1", fallback)
    with torch.inference_mode():
        actual = sparse_attention.tilelang_sparse_fwd(q, kv, indices, SM_SCALE, d_v=dim)
    assert len(calls) == 1
    _assert_matches_reference(actual, q, kv, indices)


@requires_gpu
@pytest.mark.parametrize("num_heads", (16, 8, 4))
@pytest.mark.parametrize("num_stages", (1, 2))
def test_direct_splitkv_factory_small_heads(num_heads, num_stages):
    if num_stages == 2 and sparse_attention._select_splitkv_num_stages()[0] < 2:
        pytest.skip("device does not support the stage2 schedule")
    q, kv, indices = _make_inputs(2, "disjoint", 193, num_heads)
    kernel = sparse_attention.sparse_attention_fwd_kernel_v1_splitkv(
        num_heads, HEAD_DIM, 0, TOPK, sm_scale=SM_SCALE, num_stages=num_stages
    )
    assert isinstance(kernel, sparse_attention._SparseAttentionV1SplitKV)
    lse = torch.empty((1, 2, num_heads), device=q.device)
    with torch.inference_mode():
        actual = kernel(q.unsqueeze(0), kv.unsqueeze(0), indices.unsqueeze(0), lse)
    _assert_matches_reference(actual, q, kv, indices)


@requires_gpu
@pytest.mark.parametrize("num_heads", (64, 16, 8, 4))
def test_lse_fallback_matches_reference(num_heads):
    q, kv, indices = _make_inputs(2, "disjoint", 193, num_heads)
    with torch.inference_mode():
        actual, lse = sparse_attention.tilelang_sparse_fwd(
            q, kv, indices, SM_SCALE, return_lse=True
        )
    _assert_matches_reference(actual, q, kv, indices)
    expected_lse = []
    for token in range(q.shape[0]):
        selected = indices[token, 0].cpu().long()
        selected = selected[selected >= 0]
        scores = q[token].cpu().double() @ kv.cpu().double()[selected, 0].T
        expected_lse.append(torch.logsumexp(scores * SM_SCALE, dim=-1) / math.log(2))
    expected_lse = torch.stack(expected_lse).unsqueeze(0)
    assert lse.shape == expected_lse.shape
    assert lse.dtype == torch.float32
    assert torch.allclose(lse.cpu().double(), expected_lse, atol=1e-4, rtol=1e-4)


@requires_gpu
@pytest.mark.parametrize("num_heads", (64, 4))
@pytest.mark.parametrize("return_lse", (False, True))
def test_all_padding_returns_zero(num_heads, return_lse):
    q, kv, indices = _make_inputs(2, "disjoint", 1, num_heads)
    indices.fill_(-1)
    result = sparse_attention.tilelang_sparse_fwd(
        q, kv, indices, SM_SCALE, return_lse=return_lse
    )
    actual = result[0] if return_lse else result
    assert actual.shape == (1, *q.shape)
    assert torch.count_nonzero(actual).item() == 0
    if return_lse:
        assert torch.isneginf(result[1]).all()


@pytest.mark.parametrize("overrides", (
    {"topk": 2048},
    {"num_heads": 12},
    {"dim": 256},
    {"return_lse": True},
    {"heads_per_block": 8},
    {"combine_heads_per_block": 3},
    {"split_kv": 5},
    {"threads": 256},
))
def test_unsupported_splitkv_schedule_uses_v1(overrides, monkeypatch):
    calls = []
    sentinel = object()

    def fallback(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    def unexpected_partial(*args, **kwargs):
        pytest.fail("unsupported schedule attempted to compile Split-KV")

    monkeypatch.setattr(sparse_attention, "sparse_attention_fwd_kernel_v1", fallback)
    monkeypatch.setattr(sparse_attention, "sparse_mla_fwd_decode_partial", unexpected_partial)
    monkeypatch.setattr(sparse_attention, "_sparse_compile_device", lambda: 0)
    args = dict(num_heads=4, dim=512, tail_dim=0, topk=TOPK,
                sm_scale=SM_SCALE, num_stages=1)
    args.update(overrides)
    assert sparse_attention.sparse_attention_fwd_kernel_v1_splitkv(**args).kernel is sentinel
    assert len(calls) == 1
    assert calls[0][0] == (args["num_heads"], args["dim"], args["tail_dim"], args["topk"])
    assert calls[0][1]["sm_scale"] == SM_SCALE
    assert calls[0][1]["return_lse"] == args.get("return_lse", False)


@requires_gpu
def test_pipeline_stage_matches_device_shared_memory() -> None:
    selected_stages, reported_limit = (
        sparse_attention._select_splitkv_num_stages()
    )
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    expected_limit = int(properties.shared_memory_per_block)
    expected_stages = (
        2
        if expected_limit
        >= sparse_attention._SPLITKV_STAGE2_SHARED_MEMORY_BYTES
        else 1
    )

    assert reported_limit == expected_limit
    assert selected_stages == expected_stages


def test_public_entry_dispatches_decode_and_prefill(monkeypatch) -> None:
    calls: list[str] = []

    def fake_factory(mode: str):
        def factory(num_heads, dim, tail_dim, topk, **kwargs):
            del num_heads, dim, tail_dim, topk, kwargs
            calls.append(mode)

            def kernel(q, kv, indices, lse):
                del kv, indices, lse
                return torch.zeros_like(q)

            return kernel

        return factory

    monkeypatch.setattr(sparse_attention, "_is_hip", False)
    monkeypatch.setattr(sparse_attention, "_can_use_sparse_kernels", lambda *args: True)
    monkeypatch.setattr(
        sparse_attention,
        "sparse_attention_fwd_kernel_v1_splitkv_decode",
        fake_factory("decode"),
    )
    monkeypatch.setattr(
        sparse_attention,
        "sparse_attention_fwd_kernel_v1_splitkv_prefill",
        fake_factory("prefill"),
    )

    for q_len, expected_mode in ((128, "decode"), (129, "prefill")):
        q = torch.empty((q_len, NUM_HEADS, HEAD_DIM), dtype=torch.bfloat16)
        kv = torch.empty((1, 1, HEAD_DIM), dtype=torch.bfloat16)
        indices = torch.zeros((q_len, 1, TOPK), dtype=torch.int32)
        output = sparse_attention.tilelang_sparse_fwd(
            q, kv, indices, SM_SCALE, d_v=HEAD_DIM, return_lse=False
        )
        assert output.shape == (1, q_len, NUM_HEADS, HEAD_DIM)
        assert calls[-1] == expected_mode


@requires_gpu
@pytest.mark.full
@pytest.mark.parametrize("pattern", ("shared", "disjoint"))
def test_public_decode_performance(pattern: str) -> None:
    q, kv, indices = _make_inputs(6, pattern, valid_count=TOPK)

    def call():
        return sparse_attention.tilelang_sparse_fwd(
            q, kv, indices, SM_SCALE, d_v=HEAD_DIM, return_lse=False
        )

    stats = _benchmark_us(call, warmup=20, samples=30)
    print(f"decode q_len=6 pattern={pattern}: {stats}")
    assert stats["min_us"] > 0.0
    _assert_optional_latency_limit(stats, "SPARSE_ATTN_DECODE_MAX_US")


@requires_gpu
@pytest.mark.full
def test_public_prefill_q1024_smoke() -> None:
    q, kv, indices = _make_inputs(1024, "disjoint", valid_count=8)

    with torch.inference_mode():
        output = sparse_attention.tilelang_sparse_fwd(
            q, kv, indices, SM_SCALE, d_v=HEAD_DIM, return_lse=False
        )
        torch.cuda.synchronize()

    output = _normalize_output(output)
    assert output.shape == q.shape
    assert torch.isfinite(output).all()


@requires_gpu
@pytest.mark.full
def test_public_prefill_q1024_performance() -> None:
    q, kv, indices = _make_inputs(1024, "disjoint", valid_count=TOPK)

    def call():
        return sparse_attention.tilelang_sparse_fwd(
            q, kv, indices, SM_SCALE, d_v=HEAD_DIM, return_lse=False
        )

    stats = _benchmark_us(call, warmup=5, samples=10)
    print(f"prefill q_len=1024 pattern=disjoint: {stats}")
    assert stats["min_us"] > 0.0
    _assert_optional_latency_limit(stats, "SPARSE_ATTN_PREFILL_MAX_US")


# General fallback tests use an independent, unchunked CPU FP64 reference.
def _general_reference(q, kv, indices, d_v, scale):
    q, kv, indices = q.cpu().double(), kv.cpu().double(), indices.cpu().long()
    output = torch.zeros((*q.shape[:-1], d_v), dtype=torch.float64)
    lse = torch.full(q.shape[:-1], -torch.inf, dtype=torch.float64)
    per_group = q.shape[1] // kv.shape[1]
    for token in range(q.shape[0]):
        for group in range(kv.shape[1]):
            ids = indices[token, group]
            values = kv[ids[ids >= 0], group]
            if not len(values):
                continue
            heads = slice(group * per_group, (group + 1) * per_group)
            scores = (q[token, heads] @ values.T) * scale
            output[token, heads] = torch.softmax(scores, -1) @ values[:, :d_v]
            lse[token, heads] = torch.logsumexp(scores, -1) / math.log(2)
    return output.unsqueeze(0), lse.unsqueeze(0)


def _general_inputs(seq, heads, dim, topk, groups=1, dtype=torch.bfloat16):
    torch.manual_seed(37)
    q = torch.randn((seq, heads, dim), device="cuda", dtype=dtype) * 2
    kv = torch.randn((513, groups, dim), device="cuda", dtype=dtype) * .2
    indices = torch.randint(0, 513, (seq, groups, topk), device="cuda", dtype=torch.int32)
    if seq:
        indices[0].fill_(-1)
    if seq > 1:
        # Empty first tile with valid later tiles exercises online rescaling.
        indices[1, :, :min(256, topk // 2)] = -2
    return q, kv, indices


def _assert_general(result, q, kv, indices, d_v, scale):
    expected, expected_lse = _general_reference(q, kv, indices, d_v, scale)
    actual, lse = result
    assert actual.shape == expected.shape and actual.dtype == q.dtype
    assert lse.dtype == torch.float32
    torch.testing.assert_close(actual.cpu().double(), expected, atol=2e-3, rtol=8e-3)
    torch.testing.assert_close(lse.cpu().double(), expected_lse, atol=2e-4, rtol=2e-5)


@requires_gpu
@pytest.mark.parametrize(("seq", "heads", "dim", "d_v", "topk", "groups"), [
    (12, 1, 512, 512, 2112, 1), (24, 2, 512, 512, 2112, 1),
    (48, 3, 512, 512, 2112, 1), (96, 5, 512, 512, 2112, 1),
    (2, 48, 512, 512, 2112, 1), (2, 80, 512, 512, 2112, 1),
    (17, 6, 79, 64, 257, 2), (2, 12, 80, 64, 64, 1),
    (2, 4, 79, 64, 64, 1), (2, 4, 512, 512, 2113, 1),
    (2, 4, 512, 512, 1, 1), (2, 4, 512, 512, 33, 1),
    (2, 4, 512, 512, 0, 1), (0, 4, 512, 512, 2112, 1),
    (2, 7, 1, 1, 64, 1), (2, 4, 17, 16, 64, 1),
    (2, 4, 16, 16, 64, 1),
])
def test_general_shapes(seq, heads, dim, d_v, topk, groups):
    q, kv, indices = _general_inputs(seq, heads, dim, topk, groups)
    result = sparse_attention.tilelang_sparse_fwd(q, kv, indices, .125, d_v, True)
    _assert_general(result, q, kv, indices, d_v, .125)


@requires_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("scale", [0., -.125, .125])
def test_general_strides_dtype_and_scale(dtype, scale):
    q, kv, indices = _general_inputs(3, 6, 158, 514, 2, dtype)
    q, kv, indices = q[..., ::2], kv[..., ::2], indices[..., ::2].long()
    result = sparse_attention.tilelang_sparse_fwd(q, kv, indices, scale, 64, True)
    _assert_general(result, q, kv, indices, 64, scale)


@requires_gpu
@pytest.mark.parametrize("failed_factory", ["partial", "combine", "v1"])
@pytest.mark.parametrize("native_compiler", [False, True])
def test_compile_failure_falls_back_once(failed_factory, native_compiler, monkeypatch):
    calls = []
    def unsupported(*args, **kwargs):
        calls.append(True)
        if native_compiler:
            raise RuntimeError("Compilation error: unsupported test target")
        raise sparse_attention.tilelang.tvm.error.InternalError("unsupported test lowering")
    if failed_factory == "partial":
        monkeypatch.setattr(sparse_attention, "sparse_mla_fwd_decode_partial", unsupported)
    elif failed_factory == "combine":
        monkeypatch.setattr(sparse_attention, "sparse_mla_fwd_decode_partial", lambda *a, **kw: object())
        monkeypatch.setattr(sparse_attention, "sparse_mla_fwd_decode_combine", unsupported)
    # Force final generic path after an optimized compilation failure.
    def unsupported_v1(*args, **kwargs):
        if failed_factory == "v1":
            calls.append(True)
        if native_compiler:
            raise RuntimeError("Compilation Failed! unsupported test v1")
        raise NotImplementedError("unsupported test v1")
    monkeypatch.setattr(sparse_attention, "sparse_attention_fwd_kernel_v1", unsupported_v1)
    q, kv, indices = _general_inputs(2, 4, 512, 2112)
    for _ in range(2):
        kernel = sparse_attention.sparse_attention_fwd_kernel_v1_splitkv(
            4, 512, 0, 2112, sm_scale=.125, return_lse=failed_factory == "v1"
        )
        assert kernel.kernel is None
        lse = torch.empty((1, 2, 4), device=q.device)
        actual = kernel(q[None], kv[None], indices[None], lse)
        expected, expected_lse = _general_reference(q, kv, indices, 512, .125)
        torch.testing.assert_close(actual.cpu().double(), expected, atol=2e-3, rtol=8e-3)
        if failed_factory == "v1":
            torch.testing.assert_close(lse.cpu().double(), expected_lse, atol=2e-4, rtol=2e-5)
    assert len(calls) == 1


@requires_gpu
@pytest.mark.parametrize("kind", ["v1", "partial", "combine"])
def test_launch_resource_fallback_is_remembered(kind):
    calls = []
    def unsupported(*args):
        calls.append(True)
        raise RuntimeError("CUDA error: too many resources requested for launch")
    config = (4, 512, 0, 257, 1, .125, False)
    if kind == "v1":
        kernel = sparse_attention._SparseAttentionFallback(unsupported, config)
    else:
        partial = unsupported if kind == "partial" else lambda *a: (None, None)
        kernel = sparse_attention._SparseAttentionV1SplitKV(partial, unsupported, config)
    q, kv, indices = _general_inputs(2, 4, 512, 257)
    expected, _ = _general_reference(q, kv, indices, 512, .125)
    lse = torch.empty((1, 2, 4), device=q.device)
    for _ in range(2):
        actual = kernel(q[None], kv[None], indices[None], lse)
        torch.testing.assert_close(actual.cpu().double(), expected, atol=2e-3, rtol=8e-3)
    assert len(calls) == 1


@requires_gpu
def test_splitkv_batched_generic_fallback():
    q, kv, indices = _general_inputs(2, 4, 512, 2112)
    kernel = sparse_attention.sparse_attention_fwd_kernel_v1_splitkv(4, 512, 0, 2112, sm_scale=.125)
    actual = kernel(q[None].repeat(2, 1, 1, 1), kv[None].repeat(2, 1, 1, 1),
                    indices[None].repeat(2, 1, 1, 1), torch.empty((2, 2, 4), device=q.device))
    expected, _ = _general_reference(q, kv, indices, 512, .125)
    torch.testing.assert_close(actual.cpu().double(), expected.repeat(2, 1, 1, 1), atol=2e-3, rtol=8e-3)


@pytest.mark.parametrize("message", ["CUDA out of memory", "an illegal memory access was encountered", "unrelated bug"])
def test_unrelated_errors_are_not_swallowed(message, monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError(message)
    with pytest.raises(RuntimeError, match=message):
        sparse_attention._compile_sparse_candidate(failing, 0, (), ())
    monkeypatch.setattr(sparse_attention, "_can_use_sparse_kernels", lambda *a: True)
    q = torch.empty((1, 1, 4, 512))
    config = (4, 512, 0, 64, 1, .125, False)
    for kernel in (sparse_attention._SparseAttentionFallback(failing, config),
                   sparse_attention._SparseAttentionV1SplitKV(failing, failing, config)):
        with pytest.raises(RuntimeError, match=message):
            kernel(q, None, None, None)


@requires_gpu
def test_direct_noncausal_uses_given_indices():
    q, kv, indices = _general_inputs(2, 4, 512, 2112)
    kernel = sparse_attention.sparse_attention_fwd_kernel_v1_splitkv(
        4, 512, 0, 2112, sm_scale=None, is_causal=False, return_lse=True
    )
    assert kernel.kernel is None
    lse = torch.empty((1, 2, 4), device=q.device)
    actual = kernel(q[None], kv[None], indices[None], lse)
    _assert_general((actual, lse), q, kv, indices, 512, 512 ** -.5)


@pytest.mark.parametrize("requested", [147456, 65536])
def test_maca_invalid_value_only_falls_back_for_shared_memory_overflow(requested, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(shared_memory_per_block=131072))
    error = sparse_attention.tilelang.tvm.error.InternalError(
        f"MACALaunch Error: mcErrorInvalidValue\n grid=(1,33,1), block=(256,1,1) dyn_smem_bytes={requested}"
    )
    assert sparse_attention._is_sparse_launch_resource_error(error) == (requested > 131072)


@pytest.mark.parametrize("heads", [4, 8, 16, 32, 64])
@pytest.mark.parametrize(("mode", "seq"), [("decode", 1), ("decode", 6), ("prefill", 129)])
def test_tuned_schedule_scope(heads, mode, seq, monkeypatch):
    monkeypatch.setattr(sparse_attention, "_select_splitkv_num_stages", lambda: (2, 131072))
    monkeypatch.setattr(sparse_attention, "_supports_tuned_splitkv_schedule", lambda _: True)
    monkeypatch.setattr(sparse_attention, "_sparse_compile_device", lambda: 0)
    schedule, _ = sparse_attention._select_splitkv_schedule(heads, 512, 0, 2112, mode, seq)
    if heads <= 16:
        assert schedule["num_stages"] == 1
        assert schedule["split_kv"] == (2 if mode == "prefill" else 33 if seq == 1 else 22)
        assert schedule["combine_heads_per_block"] == (heads if mode == "prefill" else 1)
    elif mode == "decode" and seq == 1:
        assert schedule == dict(num_stages=2, split_kv=22 if heads == 32 else 11,
                                combine_heads_per_block=1)
    else:
        assert schedule == dict(num_stages=2, split_kv=11 if mode == "decode" else 2,
                                combine_heads_per_block=16)


def test_devices_outside_tuned_profile_keep_existing_schedule(monkeypatch):
    monkeypatch.setattr(sparse_attention, "_select_splitkv_num_stages", lambda: (2, 131072))
    monkeypatch.setattr(sparse_attention, "_supports_tuned_splitkv_schedule", lambda _: False)
    monkeypatch.setattr(sparse_attention, "_sparse_compile_device", lambda: 0)
    schedule, _ = sparse_attention._select_splitkv_schedule(4, 512, 0, 2112, "decode", 1)
    assert schedule == dict(num_stages=2, split_kv=11, combine_heads_per_block=4)


@pytest.mark.parametrize("ap_count", [28, 32, 64])
@pytest.mark.parametrize("heads", [4, 8, 16, 32, 64])
def test_tuned_schedule_ignores_device_name_and_ap_count(ap_count, heads, monkeypatch):
    from types import SimpleNamespace

    class Properties(SimpleNamespace):
        @property
        def name(self):
            pytest.fail("schedule selection must not inspect the product name")

    properties = Properties(warp_size=64, max_threads_per_block=1024,
                            shared_memory_per_block=131072,
                            multi_processor_count=ap_count)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(sparse_attention, "_sparse_compile_device", lambda: 0)
    sparse_attention._supports_tuned_splitkv_schedule.cache_clear()
    try:
        schedule, limit = sparse_attention._select_splitkv_schedule(
            heads, 512, 0, 2112, "decode", 1)
        assert limit == 131072
        assert schedule == dict(
            num_stages=1 if heads <= 16 else 2,
            split_kv=33 if heads <= 16 else 22 if heads == 32 else 11,
            combine_heads_per_block=1,
        )
    finally:
        sparse_attention._supports_tuned_splitkv_schedule.cache_clear()


@pytest.mark.parametrize(("warp_size", "threads", "shared_memory", "expected_stages"), [
    (32, 1024, 131072, 2),
    (64, 128, 131072, 2),
    (64, 1024, 98304, 2),
    (64, 1024, 65536, 1),
])
def test_unmatched_block_properties_keep_default_schedule(
        warp_size, threads, shared_memory, expected_stages, monkeypatch):
    from types import SimpleNamespace
    properties = SimpleNamespace(warp_size=warp_size, max_threads_per_block=threads,
                                 shared_memory_per_block=shared_memory)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(sparse_attention, "_sparse_compile_device", lambda: 0)
    sparse_attention._supports_tuned_splitkv_schedule.cache_clear()
    try:
        schedule, _ = sparse_attention._select_splitkv_schedule(4, 512, 0, 2112, "decode", 1)
        assert schedule == dict(num_stages=expected_stages, split_kv=11,
                                combine_heads_per_block=4)
    finally:
        sparse_attention._supports_tuned_splitkv_schedule.cache_clear()


@pytest.mark.parametrize("unavailable", ["no_device", "missing_attribute", "query_failure"])
def test_unknown_device_capabilities_do_not_enable_tuned_schedule(unavailable, monkeypatch):
    from types import SimpleNamespace
    def properties(_):
        if unavailable == "query_failure":
            raise RuntimeError("device properties unavailable")
        return SimpleNamespace(shared_memory_per_block=131072)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    sparse_attention._supports_tuned_splitkv_schedule.cache_clear()
    try:
        device = None if unavailable == "no_device" else 0
        assert not sparse_attention._supports_tuned_splitkv_schedule(device)
    finally:
        sparse_attention._supports_tuned_splitkv_schedule.cache_clear()
