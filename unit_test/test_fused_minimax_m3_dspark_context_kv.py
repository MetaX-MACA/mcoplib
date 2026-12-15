# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1 DSpark context-KV op.

Adapted from vLLM's tests/kernels/test_minimax_m3_dspark_draft.py, with the
flashinfer/vLLM helper dependencies replaced by a self-contained PyTorch
reference:
  - Gemma RMSNorm (fp32 math, bf16 rounding) on each layer's K;
  - partial NeoX RoPE on the leading ``rotary_dim`` dims;
  - K/V cache insert through the already-validated reshape_and_cache_flash op.

The op under test is ``torch.ops._C.fused_minimax_m3_dspark_context_kv``.

The parametrized sweep covers ~1500 combinations of cache dtype, token count,
KV head count, layer count, rotary dim, padding amount and seed.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401 - registers torch.ops._C.*

HEAD_DIM = 128
BLOCK_SIZE = 16
EPS = 1e-6

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA/MACA device"
)

_HAS_OP = hasattr(torch.ops._C, "fused_minimax_m3_dspark_context_kv")


def _require_op():
    if not _HAS_OP:
        pytest.skip("fused_minimax_m3_dspark_context_kv is not registered")


def _make_cos_sin_cache(max_pos, rotary_dim, dtype, device):
    inv_freq = 1.0 / (
        5_000_000.0
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
            / rotary_dim
        )
    )
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)


def _make_slots(num_ctx, num_blocks, device, num_pad):
    """Unique valid slots with ``num_pad`` padding (-1) entries."""
    num_slots = num_blocks * BLOCK_SIZE
    assert num_ctx <= num_slots
    slots = torch.randperm(num_slots, device=device)[:num_ctx].to(torch.int64)
    num_pad = min(num_pad, num_ctx)
    if num_pad > 0:
        slots[:num_pad] = -1
    return slots


def _gemma_rmsnorm(x, weight, eps):
    """x, weight: bf16. fp32 math, bf16 result (matches the kernel)."""
    xf = x.float()
    rr = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rr * (1.0 + weight.float())).to(torch.bfloat16)


def _partial_neox_rope(x, cos_sin, positions, rotary_dim):
    """x: [N, ..., HEAD_DIM] bf16; partial NeoX RoPE on dims [0, rotary_dim)."""
    if rotary_dim == 0:
        return x
    half = rotary_dim // 2
    out = x.clone()
    c = cos_sin[positions, :half].float()  # [N, half]
    s = cos_sin[positions, half:rotary_dim].float()
    # Broadcast over the head dimension(s): [N, nkv, half].
    c = c.view(c.shape[0], *([1] * (x.dim() - 2)), half)
    s = s.view(s.shape[0], *([1] * (x.dim() - 2)), half)
    x1 = x[..., :half].float()
    x2 = x[..., half:rotary_dim].float()
    out[..., :half] = (x1 * c - x2 * s).to(torch.bfloat16)
    out[..., half:rotary_dim] = (x2 * c + x1 * s).to(torch.bfloat16)
    return out


def _build_layers(kv_cache_dtype, L, nkv, num_blocks, device, unit_scale):
    """Layer caches are views of one buffer; returns (buf, offsets, scales)."""
    dtype = torch.uint8 if kv_cache_dtype == "fp8" else torch.bfloat16
    buf = torch.zeros(L, num_blocks, nkv, BLOCK_SIZE, 2 * HEAD_DIM,
                      dtype=dtype, device=device)
    cache_offsets = (
        torch.arange(L, dtype=torch.int64, device=device)
        * (num_blocks * nkv * BLOCK_SIZE * 2 * HEAD_DIM)
    )
    if kv_cache_dtype == "fp8" and not unit_scale:
        g = torch.Generator(device="cpu").manual_seed(0)
        scales = torch.rand(2 * L, generator=g).to(device) * 1.5 + 0.25
    else:
        scales = torch.ones(2 * L, device=device, dtype=torch.float32)
    scale_offsets = torch.cat(
        [
            torch.arange(L, dtype=torch.int64, device=device),
            torch.arange(L, 2 * L, dtype=torch.int64, device=device),
        ]
    )
    return buf, cache_offsets, scales, scale_offsets


def _assert_bf16_close(got, exp, label):
    diff = (got.view(torch.int16).int() - exp.view(torch.int16).int()).abs()
    max_ulp = int(diff.max())
    numel = diff.numel()
    num_outliers = int((diff > 2).sum())
    # The kernel uses rsqrtf (approximate) while the reference uses
    # torch.rsqrt, so a normed K value sitting exactly on a bf16 rounding
    # boundary may round to a neighbouring bf16.  A partial-NeoX RoPE that
    # cancels two ~1.0 terms down to ~0.05 then amplifies that single-bf16-ulp
    # difference to a few ulp of the tiny result.  Observed rate is ~4e-7, so
    # allow a small absolute number of such elements (at most 1e-5 of the
    # tensor, floor 2) and cap the ULP distance.
    allowed = max(2, int(1e-5 * numel))
    assert max_ulp <= 8, (
        f"{label}: bf16 cache differs by {max_ulp} ulp "
        f"in {num_outliers} elements"
    )
    assert num_outliers <= allowed, (
        f"{label}: {num_outliers} elements differ by >2 ulp "
        f"(allowed {allowed} of {numel})"
    )


def _assert_fp8_close(got, exp, label):
    equal = got == exp
    frac = equal.float().mean().item()
    assert frac >= 0.999, f"{label}: fp8 cache matches only {frac:.4%} of bytes"
    bad = ~equal
    if bad.any():
        byte_diff = (got[bad].int() - exp[bad].int()).abs()
        g = got[bad].view(torch.float8_e4m3fn).float()
        e = exp[bad].view(torch.float8_e4m3fn).float()
        ok = (byte_diff <= 1) | ((g == 0) & (e == 0))
        assert bool(ok.all()), (
            f"{label}: fp8 cache differs by more than 1 step in "
            f"{int((~ok).sum())} bytes"
        )


def _run_case(kv_cache_dtype, num_ctx, nkv, L, rotary_dim=64, unit_scale=False,
              pad_mode=1, seed=0):
    _require_op()
    torch.manual_seed(seed)
    device = "cuda"
    num_blocks = (num_ctx * 2 + BLOCK_SIZE - 1) // BLOCK_SIZE + 1
    num_pad = {0: 0, 1: max(1, num_ctx // 4), 2: num_ctx // 2}[pad_mode]

    all_kv = torch.randn(num_ctx, L, 2, nkv, HEAD_DIM, dtype=torch.bfloat16,
                         device=device)
    k_norm_w = torch.randn(L, HEAD_DIM, dtype=torch.bfloat16,
                           device=device) * 0.2
    positions = torch.randint(0, 2048, (num_ctx,), dtype=torch.int64,
                              device=device)
    cos_sin = _make_cos_sin_cache(2048, rotary_dim, torch.bfloat16, device)
    slots = _make_slots(num_ctx, num_blocks, device, num_pad)

    got, cache_offsets, scales, scale_offsets = _build_layers(
        kv_cache_dtype, L, nkv, num_blocks, device, unit_scale)
    ref, _, _, _ = _build_layers(kv_cache_dtype, L, nkv, num_blocks, device,
                                 unit_scale)

    torch.ops._C.fused_minimax_m3_dspark_context_kv(
        all_kv, k_norm_w, cos_sin, positions, slots,
        got[0], cache_offsets, scales, scale_offsets,
        rotary_dim, EPS, kv_cache_dtype,
    )

    # Reference: run the unfused Gemma-norm + RoPE + cache-insert per layer.
    for layer in range(L):
        k = _gemma_rmsnorm(all_kv[:, layer, 0], k_norm_w[layer], EPS)
        k = _partial_neox_rope(k, cos_sin, positions, rotary_dim)
        v = all_kv[:, layer, 1].contiguous()
        kc, vc = ref[layer].transpose(1, 2).split(HEAD_DIM, dim=-1)
        k_scale = scales[layer]
        v_scale = scales[L + layer]
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            k, v, kc, vc, slots, kv_cache_dtype, k_scale, v_scale)

    torch.cuda.synchronize()
    for layer in range(L):
        # K lives at [..., :HEAD_DIM], V at [..., HEAD_DIM:].
        gk, ek = got[layer][..., :HEAD_DIM], ref[layer][..., :HEAD_DIM]
        gv, ev = got[layer][..., HEAD_DIM:], ref[layer][..., HEAD_DIM:]
        if kv_cache_dtype == "fp8":
            _assert_fp8_close(gk, ek, f"layer {layer} K")
            _assert_fp8_close(gv, ev, f"layer {layer} V")
        else:
            _assert_bf16_close(gk, ek, f"layer {layer} K")
            assert torch.equal(gv, ev), f"layer {layer} V changed"


# ---------------------------------------------------------------------------
# Bulk sweep: ~1440 combinations
# ---------------------------------------------------------------------------
DTYPES = ["auto", "fp8"]
CTX = [1, 3, 7, 16, 33, 64, 129, 300]
NKV = [1, 2, 4]
LAYERS = [1, 2, 3, 5, 8]
ROTARY = [16, 32, 64]
SEEDS = [0, 1]

BULK_CASES = [
    (dtype, n, nkv, L, rotary, seed)
    for dtype in DTYPES
    for n in CTX
    for nkv in NKV
    for L in LAYERS
    for rotary in ROTARY
    for seed in SEEDS
]


@pytest.mark.parametrize("kv_cache_dtype,num_ctx,nkv,L,rotary_dim,seed",
                         BULK_CASES)
def test_dspark_context_kv(kv_cache_dtype, num_ctx, nkv, L, rotary_dim, seed):
    _run_case(kv_cache_dtype, num_ctx, nkv, L, rotary_dim=rotary_dim,
              seed=seed)


# ---------------------------------------------------------------------------
# Padding amount / unit-scale variants on a smaller grid
# ---------------------------------------------------------------------------
PAD_CASES = [
    (dtype, n, L, pad_mode, seed)
    for dtype in DTYPES
    for n in [1, 7, 33, 129]
    for L in [1, 3]
    for pad_mode in [0, 1, 2]
    for seed in [0, 1]
]


@pytest.mark.parametrize("kv_cache_dtype,num_ctx,L,pad_mode,seed", PAD_CASES)
def test_dspark_context_kv_padding_amounts(kv_cache_dtype, num_ctx, L,
                                           pad_mode, seed):
    _run_case(kv_cache_dtype, num_ctx, 2, L, pad_mode=pad_mode, seed=seed)


UNIT_SCALE_CASES = [
    (n, L, rotary)
    for n in [7, 64, 300]
    for L in [1, 5]
    for rotary in ROTARY
]


@pytest.mark.parametrize("num_ctx,L,rotary_dim", UNIT_SCALE_CASES)
def test_dspark_context_kv_fp8_unit_scale(num_ctx, L, rotary_dim):
    _run_case("fp8", num_ctx, nkv=2, L=L, rotary_dim=rotary_dim,
              unit_scale=True)


# ---------------------------------------------------------------------------
# Explicit allocation / padding behaviour
# ---------------------------------------------------------------------------
def test_dspark_context_kv_skips_padded_slots():
    """Slots < 0 must not be written; assert that all slots stay zero."""
    _require_op()
    torch.manual_seed(1)
    device = "cuda"
    num_ctx, nkv, L = 16, 2, 3
    num_blocks = 8
    all_kv = torch.randn(num_ctx, L, 2, nkv, HEAD_DIM,
                         dtype=torch.bfloat16, device=device)
    k_norm_w = torch.randn(L, HEAD_DIM, dtype=torch.bfloat16,
                           device=device) * 0.2
    positions = torch.randint(0, 64, (num_ctx,), dtype=torch.int64,
                              device=device)
    cos_sin = _make_cos_sin_cache(64, 64, torch.bfloat16, device)
    slots = torch.full((num_ctx,), -1, dtype=torch.int64, device=device)

    buf, cache_offsets, scales, scale_offsets = _build_layers(
        "auto", L, nkv, num_blocks, device, False)
    torch.ops._C.fused_minimax_m3_dspark_context_kv(
        all_kv, k_norm_w, cos_sin, positions, slots, buf[0], cache_offsets,
        scales, scale_offsets, 64, EPS, "auto")
    torch.cuda.synchronize()
    assert bool((buf == 0).all().item())
