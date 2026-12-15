# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.per_token_group_quant_int8.

Op:
  per_token_group_quant_int8(input, output_q, output_s, group_size, eps,
                             int8_min, int8_max)
  input [M, K] bf16/fp16 -> output_q [M, K] int8, output_s fp32 [M, G]

Coverage: 10+ cases spanning typical LLM activation shapes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

INT8_MAX = 127.0
INT8_MIN = -128.0


def _op():
    return torch.ops._C.per_token_group_quant_int8


def _reference(x, group_size, eps):
    M, K = x.shape
    G = K // group_size
    xg = x.float().view(M, G, group_size)
    amax = xg.abs().amax(dim=-1).clamp(min=eps)
    scale = amax / INT8_MAX
    # Match the register-based kernel: it computes a FAST reciprocal
    # (__builtin_mxc_rcpf, not IEEE-exact) and multiplies instead of
    # dividing. The source comment states this may differ from the exact
    # division by 1ulp, which can shift a code by 1 at integer boundaries.
    inv = 1.0 / scale
    q = xg * inv[:, :, None]
    q = q.clamp(INT8_MIN, INT8_MAX).to(torch.int8)  # truncates toward zero
    return q.view(M, K), scale


CASES = [
    (1, 4096, 128, torch.bfloat16),
    (128, 4096, 128, torch.bfloat16),
    (1024, 4096, 128, torch.bfloat16),
    (4096, 4096, 128, torch.bfloat16),
    (128, 11008, 128, torch.bfloat16),
    (1024, 11008, 128, torch.float16),
    (128, 14336, 128, torch.bfloat16),
    (4096, 14336, 128, torch.bfloat16),
    (128, 18432, 128, torch.bfloat16),
    (1024, 7168, 128, torch.bfloat16),
    (64, 2048, 64, torch.bfloat16),
    (512, 5120, 64, torch.float16),
]


@pytest.mark.parametrize("M,K,gs,dtype", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_per_token_group_quant_int8(M, K, gs, dtype):
    device = "cuda"
    torch.manual_seed(42 + M + K)
    x = torch.randn(M, K, dtype=dtype, device=device) * 8
    out_q = torch.empty(M, K, dtype=torch.int8, device=device)
    out_s = torch.empty(M, K // gs, dtype=torch.float32, device=device)

    _op()(x, out_q, out_s, gs, 1e-10, INT8_MIN, INT8_MAX)
    torch.cuda.synchronize(device)

    ref_q, ref_scale = _reference(x, gs, 1e-10)

    # The register kernel uses a fast reciprocal (__builtin_mxc_rcpf) +
    # multiply instead of exact division; the source comment allows 1ulp
    # divergence, which can shift a code by 1 at integer boundaries.
    diff = (out_q.int() - ref_q.int()).abs()
    assert (diff <= 1).all(), (
        f"int8 codes differ by more than 1: max diff {diff.max().item()}")
    # Dequantized cosine similarity must be near-perfect.
    deq = out_q.float() * ref_scale.repeat_interleave(gs, dim=-1)
    ref_deq = x.float()
    cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0), ref_deq.flatten().unsqueeze(0)).item()
    assert cos >= 0.9999, f"dequant cos={cos}"
    assert torch.allclose(out_s, ref_scale, rtol=1e-5, atol=1e-8), (
        "scale mismatch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_per_token_group_quant_int8_zeros():
    device = "cuda"
    x = torch.zeros(64, 1024, dtype=torch.bfloat16, device=device)
    out_q = torch.empty(64, 1024, dtype=torch.int8, device=device)
    out_s = torch.empty(64, 8, dtype=torch.float32, device=device)
    _op()(x, out_q, out_s, 128, 1e-10, INT8_MIN, INT8_MAX)
    torch.cuda.synchronize(device)
    assert (out_q == 0).all()
    assert (out_s > 0).all(), "scale must be positive even for zero input"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_per_token_group_quant_int8_extreme_values():
    device = "cuda"
    x = torch.randn(32, 1024, dtype=torch.bfloat16, device=device) * 1000
    out_q = torch.empty(32, 1024, dtype=torch.int8, device=device)
    out_s = torch.empty(32, 8, dtype=torch.float32, device=device)
    _op()(x, out_q, out_s, 128, 1e-10, INT8_MIN, INT8_MAX)
    torch.cuda.synchronize(device)
    ref_q, ref_scale = _reference(x, 128, 1e-10)
    diff = (out_q.int() - ref_q.int()).abs()
    assert (diff <= 1).all(), (
        f"int8 codes differ by more than 1: max diff {diff.max().item()}")
    assert torch.isfinite(out_s).all()
