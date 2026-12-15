# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.per_token_group_fp8_quant_packed.

Op:
  per_token_group_fp8_quant_packed(input, output_q, output_s_packed,
                                   group_size, eps, fp8_min, fp8_max)
  input [M, K] bf16/fp16 -> output_q [M, K] fp8-e4m3,
  output_s_packed int32 [M, ceil(K/gs/4)] UE8M0-packed scales,
  column-major strides [1, tma_aligned_mn].

Coverage: 10+ cases including MN/K padding boundaries.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

FP8_CANDIDATES = [torch.float8_e4m3fn, torch.float8_e4m3fnuz]
FP8_MAX = 448.0


def _op():
    return torch.ops._C.per_token_group_fp8_quant_packed


def _detect_fp8(device):
    """The build's fp8 dtype. is_fp8_ocp() is hardcoded true in
    quantization/w8a8/fp8/common.cuh and the non-ROCm dispatch table
    (dispatch_utils.h) only registers Float8_e4m3fn, so e4m3fn is the
    only fp8 dtype this backend supports. No probing needed."""
    return torch.float8_e4m3fn


def _unpack_ue8m0(packed_int32):
    """Unpack 4 UE8M0 exponents from one int32."""
    u = packed_int32.to(torch.int64) & 0xFFFFFFFF
    return [(u >> (8 * i)) & 0xFF for i in range(4)]


# (M, K, group_size) - includes padding boundaries from the kernel contract
CASES = [
    (1, 4096, 128),
    (4, 4096, 128),
    (128, 4096, 128),
    (1024, 4096, 128),
    (4096, 4096, 128),
    (1, 7168, 128),      # DeepSeek hidden
    (127, 7168, 128),    # MN padding (127 -> 128)
    (128, 7168, 128),
    (1024, 7168, 128),
    (1, 640, 128),       # K padding (5 groups -> pad to 8)
    (3, 640, 128),       # both paddings
    (64, 14336, 128),    # Llama-70B FFN
    (1, 32, 32),         # group 32
    (7, 160, 32),        # group 32 with padding
]


@pytest.mark.parametrize("M,K,gs", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_per_token_group_fp8_quant_packed(M, K, gs):
    device = "cuda"
    quant_dtype = _detect_fp8(device)
    torch.manual_seed(42 + M + K)
    x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 8

    groups_per_row = K // gs
    k_num_packed = (groups_per_row + 3) // 4
    tma_aligned_mn = ((M + 3) // 4) * 4

    out_q = torch.empty(M, K, dtype=quant_dtype, device=device)
    out_s_packed = torch.empty_strided(
        (M, k_num_packed), (1, tma_aligned_mn),
        dtype=torch.int32, device=device)

    _op()(x, out_q, out_s_packed, gs, 1e-10, -FP8_MAX, FP8_MAX)
    torch.cuda.synchronize(device)

    # reference: per-group absmax fp8 quant with UE8M0 (pow2-rounded) scales
    G = groups_per_row
    xg = x.float().view(M, G, gs)
    amax = xg.abs().amax(dim=-1).clamp(min=1e-10)
    scale = amax / FP8_MAX
    ue8m0_scale = torch.exp2(torch.ceil(torch.log2(scale.clamp(min=1e-30))))
    inv = 1.0 / ue8m0_scale
    ref_q = (xg * inv[:, :, None]).clamp(
        -FP8_MAX, FP8_MAX).to(quant_dtype).view(M, K)

    # dequantized cosine similarity
    deq = out_q.float() * ue8m0_scale.repeat_interleave(gs, dim=-1)
    ref_deq = x.float()
    cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0), ref_deq.flatten().unsqueeze(0)).item()
    assert cos >= 0.99, f"cos={cos}"

    # packed scale sanity: valid UE8M0 exponents.
    # The kernel packs exp_byte = IEEE biased exp + (mantissa != 0), i.e.
    # 127 + ceil(log2(scale)) with scale = amax/448 ~ 0.07 for randn*8
    # input, so legal bytes span [1, 254]. K-padded group slots (beyond
    # groups_per_row) are deliberately zeroed by the kernel.
    packed = out_s_packed.detach().clone()
    for m in range(min(M, 4)):
        for kp in range(k_num_packed):
            exps = _unpack_ue8m0(packed[m, kp])
            for gi, e in enumerate(exps):
                g = kp * 4 + gi
                if g < groups_per_row:
                    assert 1 <= e <= 254, f"bad exponent {e}"
                else:
                    assert e == 0, f"padded slot not zeroed: {e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_per_token_group_fp8_quant_packed_poisoned_scales():
    """Poisoned scale buffer must be zeroed in padded regions."""
    device = "cuda"
    quant_dtype = _detect_fp8(device)
    M, K, gs = 3, 640, 128  # both MN and K padding
    torch.manual_seed(9)
    x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 8
    groups_per_row = K // gs
    k_num_packed = (groups_per_row + 3) // 4
    tma_aligned_mn = ((M + 3) // 4) * 4
    out_q = torch.empty(M, K, dtype=quant_dtype, device=device)
    # 0xDEADBEEF as int32 two's complement (torch.full rejects the
    # unsigned value with an overflow error). Allocate the full padded
    # buffer first -- as_strided with strides (1, tma_aligned_mn) needs
    # M + (k_num_packed-1)*tma_aligned_mn elements of storage.
    poison = -559038737
    out_s_packed = torch.full(
        (M + (k_num_packed - 1) * tma_aligned_mn, ), poison,
        dtype=torch.int32,
        device=device).as_strided((M, k_num_packed), (1, tma_aligned_mn))
    _op()(x, out_q, out_s_packed, gs, 1e-10, -FP8_MAX, FP8_MAX)
    torch.cuda.synchronize(device)
    # padded group slots (beyond groups_per_row) must be zero
    for m in range(M):
        for kp in range(k_num_packed):
            exps = _unpack_ue8m0(out_s_packed[m, kp])
            for gi, e in enumerate(exps):
                g = kp * 4 + gi
                if g >= groups_per_row:
                    assert e == 0, f"padded slot not zeroed: {e}"
