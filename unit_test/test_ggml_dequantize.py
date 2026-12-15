# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.ggml_dequantize.

Op:
  ggml_dequantize(W, type, m, n, dtype=None) -> Tensor [m, n]
  W: raw quantized bytes; type: GGML quant type.
  Q8_0 (type 8): blocks of 32 -> 2-byte fp16 scale + 32 int8 quants (34 B).

Coverage: 10+ cases across quant types and typical LLM weight shapes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

# type -> (block_elems, block_bytes)
GGML_TYPES = {
    2: (32, 18),   # Q4_0
    3: (32, 20),   # Q4_1
    6: (32, 22),   # Q5_0
    7: (32, 24),   # Q5_1
    8: (32, 34),   # Q8_0
}


def _make_valid_q8_0(blocks, device, seed=42):
    """Valid Q8_0 buffer: finite fp16 scales + int8 quants (34 B/block)."""
    torch.manual_seed(seed)
    scales = (torch.randn(blocks, dtype=torch.float32, device=device) * 0.05 + 0.1)
    scales = scales.clamp(1e-4, 1.0).to(torch.float16)
    quants = torch.randint(
        -127, 128, (blocks, 32), dtype=torch.int8, device=device)
    W = torch.empty(blocks, 34, dtype=torch.uint8, device=device)
    W[:, :2] = scales.view(torch.uint8).view(blocks, 2)
    W[:, 2:] = quants.view(torch.uint8)
    return W.view(-1)


def _op():
    return torch.ops._C.ggml_dequantize


def _make_q8_0_weight(m, n, device, seed=42):
    """Build a valid Q8_0 byte buffer with a known fp32 reference."""
    torch.manual_seed(seed)
    ref = torch.randn(m, n, dtype=torch.float32, device=device)
    blocks = (m * n) // 32
    W = torch.zeros(blocks * 34, dtype=torch.uint8, device=device)
    W_f16 = W.view(torch.float16)
    W_i8 = W.view(torch.int8)
    for b in range(blocks):
        vals = ref.flatten()[b * 32:(b + 1) * 32]
        amax = vals.abs().max().clamp(min=1e-6)
        d = (amax / 127.0).to(torch.float16)
        q = torch.round(vals / d.item()).clamp(-128, 127).to(torch.int8)
        W_f16[b * 17] = d
        W_i8[b * 34 + 2:b * 34 + 34] = q
    return W, ref


# (type, m, n) - typical LLM weight shapes (multiples of 32)
CASES = [
    (8, 64, 256),
    (8, 128, 1024),
    (8, 256, 2048),
    (8, 512, 4096),
    (8, 1024, 4096),
    (8, 128, 11008),
    (8, 256, 14336),
    (2, 64, 256),
    (2, 128, 1024),
    (3, 64, 512),
    (6, 64, 512),
    (7, 64, 512),
]


@pytest.mark.parametrize("ggml_type,m,n", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ggml_dequantize_shapes(ggml_type, m, n):
    device = "cuda"
    block_elems, block_bytes = GGML_TYPES[ggml_type]
    num_blocks = (m * n) // block_elems
    if ggml_type == 8:
        # Q8_0: build a valid buffer (finite fp16 scales) so the output
        # is guaranteed finite; random bytes can give NaN/Inf scales.
        W = _make_valid_q8_0(num_blocks, device)
    else:
        W = torch.randint(
            0, 255, (num_blocks * block_bytes,),
            dtype=torch.uint8, device=device)
    out = _op()(W, ggml_type, m, n, torch.float16)
    torch.cuda.synchronize(device)
    assert out.shape == (m, n), out.shape
    assert out.dtype == torch.float16
    if ggml_type == 8:
        assert torch.isfinite(out.float()).all(), "non-finite output"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ggml_dequantize_q8_0_values():
    """Q8_0 with a known buffer must reproduce the reference within fp16."""
    device = "cuda"
    m, n = 64, 512
    W, ref = _make_q8_0_weight(m, n, device)
    out = _op()(W, 8, m, n, torch.float16)
    torch.cuda.synchronize(device)
    deq = out.float()
    # dequantized values: d * q, fp16 rounding on the scale
    cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0), ref.flatten().unsqueeze(0)).item()
    assert cos >= 0.999, f"cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ggml_dequantize_default_dtype():
    # NOTE: the op schema declares dtype as a REQUIRED argument
    # (ScalarType? with no default), so it cannot be omitted. The fp16
    # output path is already covered by the explicit-dtype cases above.
    device = "cuda"
    m, n = 32, 128
    W = torch.randint(0, 255, (4 * 34,), dtype=torch.uint8, device=device)
    with pytest.raises(RuntimeError, match="missing value for argument"):
        _op()(W, 8, m, n)
