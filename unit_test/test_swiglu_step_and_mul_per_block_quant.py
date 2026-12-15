# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.swiglu_step_and_mul_per_block_quant.

Op:
  swiglu_step_and_mul_per_block_quant(out, input, limit, scales, group_size,
                                      scale_ub=None, is_scale_transposed=False,
                                      alpha=1.0, beta=0.0)
  input [M, 2H] bf16/fp16 -> out [M, H] fp8/int8/bf16, scales fp32

Coverage: 10+ cases spanning typical LLM FFN shapes with clamping limits.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

FP8_CANDIDATES = [torch.float8_e4m3fn, torch.float8_e4m3fnuz]
MIN_SCALE_FP8 = 1.0 / (448.0 * 512.0)
MIN_SCALE_INT8 = torch.finfo(torch.float32).eps


def _op():
    return torch.ops._C.swiglu_step_and_mul_per_block_quant


def _detect_fp8(device):
    """The build's fp8 dtype. is_fp8_ocp() is hardcoded true in
    quantization/w8a8/fp8/common.cuh and the non-ROCm dispatch table
    (dispatch_utils.h) only registers Float8_e4m3fn, so e4m3fn is the
    only fp8 dtype this backend supports. No probing needed."""
    return torch.float8_e4m3fn


def _reference(input, limit, group_size, quant_dtype, alpha=1.0, beta=0.0):
    M, H2 = input.shape
    H = H2 // 2
    qmax = {torch.int8: 127.0}.get(quant_dtype, 448.0)
    min_scale = (MIN_SCALE_INT8 if quant_dtype == torch.int8
                 else MIN_SCALE_FP8)
    gate = input[:, :H].float()
    up = input[:, H:].float()
    act = gate * torch.sigmoid(alpha * gate)
    g = torch.minimum(act, torch.tensor(limit, device=input.device))
    u = torch.clamp(up, -limit, limit) + beta
    a = g * u
    G = (H + group_size - 1) // group_size
    pad = G * group_size - H
    a_pad = torch.nn.functional.pad(a, (0, pad)) if pad else a
    ag = a_pad.view(M, G, group_size)
    amax = ag.abs().amax(dim=2).clamp(min=min_scale)
    scale = (amax / qmax).clamp(min=min_scale)
    x = ag / scale[:, :, None]
    if quant_dtype == torch.int8:
        # Match the kernel: __float2int_rn (round-to-nearest-even), clamp to
        # [-127, 127]. The old (x+0.5).floor() reference diverges on exact
        # .5 ties, which do occur across 256x4096 bf16 elements.
        q = torch.round(x).clamp(-127, 127).to(torch.int8)
    elif quant_dtype == torch.bfloat16:
        q = x.clamp(-1.0, 1.0).to(torch.bfloat16)
    else:
        q = x.clamp(-qmax, qmax).to(quant_dtype)
    return q.view(M, -1)[:, :H].contiguous(), a, scale


CASES = [
    (1, 4096, 128, 7.0, torch.bfloat16),
    (128, 4096, 128, 7.0, torch.bfloat16),
    (1024, 4096, 128, 7.0, torch.bfloat16),
    (4096, 4096, 128, 7.0, torch.bfloat16),
    (128, 11008, 128, 7.0, torch.bfloat16),
    (1024, 11008, 128, 7.0, torch.float16),
    (128, 14336, 128, 7.0, torch.bfloat16),
    (4096, 14336, 128, 7.0, torch.bfloat16),
    (128, 9472, 128, 7.0, torch.bfloat16),
    (1024, 18432, 128, 7.0, torch.bfloat16),
    (64, 2048, 64, 7.0, torch.bfloat16),
    (512, 5120, 64, 7.0, torch.float16),
]


@pytest.mark.parametrize("M,H,gs,limit,dtype", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_swiglu_step_and_mul_per_block_quant_fp8(M, H, gs, limit, dtype):
    device = "cuda"
    quant_dtype = _detect_fp8(device)
    torch.manual_seed(42 + M + H)
    x = torch.randn(M, 2 * H, dtype=dtype, device=device)
    out = torch.empty(M, H, dtype=quant_dtype, device=device)
    scales = torch.empty(M, (H + gs - 1) // gs, dtype=torch.float32,
                         device=device)
    _op()(out, x, limit, scales, gs, None, False, 1.0, 0.0)
    torch.cuda.synchronize(device)
    ref_q, ref_a, ref_scale = _reference(x, limit, gs, quant_dtype)
    deq = out.float() * scales.repeat_interleave(gs, dim=-1)
    cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0), ref_a.flatten().unsqueeze(0)).item()
    assert cos >= 0.99, f"cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_swiglu_step_and_mul_per_block_quant_int8():
    device = "cuda"
    M, H, gs, limit = 256, 4096, 128, 7.0
    torch.manual_seed(7)
    x = torch.randn(M, 2 * H, dtype=torch.bfloat16, device=device)
    out = torch.empty(M, H, dtype=torch.int8, device=device)
    scales = torch.empty(M, H // gs, dtype=torch.float32, device=device)
    _op()(out, x, limit, scales, gs, None, False, 1.0, 0.0)
    torch.cuda.synchronize(device)
    ref_q, ref_a, ref_scale = _reference(x, limit, gs, torch.int8)
    assert torch.equal(out, ref_q), "int8 codes mismatch"
    assert torch.allclose(scales, ref_scale, rtol=1e-5, atol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_swiglu_step_and_mul_per_block_quant_bf16_out():
    device = "cuda"
    M, H, gs, limit = 128, 2048, 128, 7.0
    torch.manual_seed(11)
    x = torch.randn(M, 2 * H, dtype=torch.bfloat16, device=device)
    out = torch.empty(M, H, dtype=torch.bfloat16, device=device)
    scales = torch.empty(M, H // gs, dtype=torch.float32, device=device)
    _op()(out, x, limit, scales, gs, None, False, 1.0, 0.0)
    torch.cuda.synchronize(device)
    ref_q, ref_a, ref_scale = _reference(x, limit, gs, torch.bfloat16)
    deq = out.float() * scales.repeat_interleave(gs, dim=-1)
    cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0), ref_a.flatten().unsqueeze(0)).item()
    assert cos >= 0.999, f"cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_swiglu_step_and_mul_per_block_quant_invalid_limit():
    device = "cuda"
    x = torch.randn(4, 256, dtype=torch.bfloat16, device=device)
    out = torch.empty(4, 128, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty(4, 1, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        _op()(out, x, -1.0, scales, 128, None, False, 1.0, 0.0)
