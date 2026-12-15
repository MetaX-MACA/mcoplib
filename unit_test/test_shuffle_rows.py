# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._moe_C.shuffle_rows.

shuffle_rows:
  shuffle_rows(input_tensor, dst2src_map, output_tensor)
  output[r] = input[dst2src_map[r]] (zeros when map[r] < 0 or >= num_src_rows)
  H must be divisible by 128 / elem_size / 8 (= 8 for bf16/fp16).

Coverage: 10+ cases spanning typical MoE permute shapes.
"""

import pytest
import torch

import mcoplib._moe_C  # noqa: F401


def _op():
    return torch.ops._moe_C.shuffle_rows


CASES = [
    (128, 128, 2048, torch.bfloat16),
    (1024, 1024, 2048, torch.bfloat16),
    (4096, 4096, 2048, torch.bfloat16),
    (128, 512, 4096, torch.bfloat16),
    (1024, 4096, 4096, torch.bfloat16),
    (4096, 8192, 4096, torch.bfloat16),
    (128, 1024, 7168, torch.bfloat16),
    (1024, 2048, 7168, torch.float16),
    (256, 512, 14336, torch.bfloat16),
    (512, 1024, 5120, torch.float16),
    (8192, 8192, 2048, torch.bfloat16),
]


@pytest.mark.parametrize("src,dst,H,dtype", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shuffle_rows(src, dst, H, dtype):
    device = "cuda"
    torch.manual_seed(42 + src + dst)
    x = torch.randn(src, H, dtype=dtype, device=device)
    dst2src = torch.randint(0, src, (dst,), dtype=torch.int32, device=device)
    out = torch.empty(dst, H, dtype=dtype, device=device)

    _op()(x, dst2src, out)
    torch.cuda.synchronize(device)

    ref = x[dst2src.to(torch.int64)]
    assert out.shape == (dst, H)
    assert torch.equal(out, ref), "shuffled rows mismatch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shuffle_rows_negative_map():
    """Negative map entries must produce zero rows."""
    device = "cuda"
    x = torch.randn(64, 1024, dtype=torch.bfloat16, device=device)
    dst2src = torch.tensor(
        [0, 1, -1, 63, -5, 2], dtype=torch.int32, device=device)
    out = torch.empty(6, 1024, dtype=torch.bfloat16, device=device)
    _op()(x, dst2src, out)
    torch.cuda.synchronize(device)
    assert torch.equal(out[0], x[0])
    assert torch.equal(out[1], x[1])
    assert (out[2] == 0).all(), "negative map row must be zero"
    assert torch.equal(out[3], x[63])
    assert (out[4] == 0).all()
    assert torch.equal(out[5], x[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shuffle_rows_out_of_range_map():
    device = "cuda"
    x = torch.randn(16, 1024, dtype=torch.bfloat16, device=device)
    dst2src = torch.tensor([0, 100], dtype=torch.int32, device=device)
    out = torch.empty(2, 1024, dtype=torch.bfloat16, device=device)
    _op()(x, dst2src, out)
    torch.cuda.synchronize(device)
    assert torch.equal(out[0], x[0])
    assert (out[1] == 0).all(), "out-of-range map row must be zero"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shuffle_rows_identity():
    device = "cuda"
    x = torch.randn(128, 2048, dtype=torch.float16, device=device)
    dst2src = torch.arange(128, dtype=torch.int32, device=device)
    out = torch.empty_like(x)
    _op()(x, dst2src, out)
    assert torch.equal(out, x)
