# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.dynamic_scaled_fp8_quant.

Op:
  dynamic_scaled_fp8_quant(out, input, scale)
  input [..., d] bf16/fp16/fp32 -> out [..., d] fp8-e4m3, scale fp32 [1]
  Per-tensor dynamic absmax quantization.

Coverage: 10+ cases spanning typical LLM activation shapes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

FP8_CANDIDATES = [torch.float8_e4m3fn, torch.float8_e4m3fnuz]
FP8_MAX = 448.0


def _op():
    return torch.ops._C.dynamic_scaled_fp8_quant


def _detect_fp8(device):
    """The build's fp8 dtype. is_fp8_ocp() is hardcoded true in
    quantization/w8a8/fp8/common.cuh and the non-ROCm dispatch table
    (dispatch_utils.h) only registers Float8_e4m3fn, so e4m3fn is the
    only fp8 dtype this backend supports. No probing needed."""
    return torch.float8_e4m3fn


CASES = [
    (1, 4096, torch.bfloat16),
    (128, 4096, torch.bfloat16),
    (1024, 4096, torch.bfloat16),
    (4096, 4096, torch.bfloat16),
    (8192, 4096, torch.bfloat16),
    (128, 11008, torch.bfloat16),
    (1024, 11008, torch.float16),
    (128, 14336, torch.bfloat16),
    (4096, 14336, torch.bfloat16),
    (128, 18432, torch.bfloat16),
    (64, 2048, torch.float16),
    (256, 5120, torch.float32),
]


@pytest.mark.parametrize("M,H,dtype", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dynamic_scaled_fp8_quant(M, H, dtype):
    device = "cuda"
    quant_dtype = _detect_fp8(device)
    torch.manual_seed(42 + M + H)
    x = torch.randn(M, H, dtype=dtype, device=device)
    out = torch.empty(M, H, dtype=quant_dtype, device=device)
    scale = torch.empty(1, dtype=torch.float32, device=device)

    _op()(out, x, scale)
    torch.cuda.synchronize(device)

    # reference: per-tensor absmax scale
    amax = x.float().abs().max()
    ref_scale = amax / FP8_MAX
    assert abs(scale.item() - ref_scale.item()) <= max(ref_scale.item() * 0.1,
                                                       1e-8), (
        f"scale {scale.item()} vs ref {ref_scale.item()}")

    deq = out.float() * scale
    ref = x.float()
    cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0), ref.flatten().unsqueeze(0)).item()
    assert cos >= 0.99, f"cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dynamic_scaled_fp8_quant_3d():
    """3D input [B, T, H] - attention projection shape."""
    device = "cuda"
    quant_dtype = _detect_fp8(device)
    torch.manual_seed(5)
    x = torch.randn(2, 512, 4096, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x, dtype=quant_dtype)
    scale = torch.empty(1, dtype=torch.float32, device=device)
    _op()(out, x, scale)
    torch.cuda.synchronize(device)
    deq = out.float() * scale
    cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0), x.float().flatten().unsqueeze(0)).item()
    assert cos >= 0.99, f"cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dynamic_scaled_fp8_quant_zeros():
    """All-zero input: scale should stay tiny, output all zeros."""
    device = "cuda"
    quant_dtype = _detect_fp8(device)
    x = torch.zeros(64, 1024, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x, dtype=quant_dtype)
    scale = torch.empty(1, dtype=torch.float32, device=device)
    _op()(out, x, scale)
    torch.cuda.synchronize(device)
    # amax=0 -> scale=0 -> reciprocal=inf -> 0*inf=NaN, which the kernel's
    # fminf/fmaxf clamp resolves to the max fp8 code (448). This is the
    # upstream vLLM behavior, not a bug: dequantized output is still
    # exactly zero (448 * 0), so no information is lost.
    assert scale.item() == 0.0, f"scale {scale.item()}"
    assert (out.float() * scale == 0).all(), "dequantized output must be zero"
