# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.permute_cols.

Op:
  permute_cols(A, perm) -> Tensor
  A [M, K] fp16/bf16 (K % 8 == 0), perm int32 [K] -> out [M, K] = A[..., perm]

Coverage: 10+ cases spanning typical LLM weight shapes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401


def _op():
    return torch.ops._C.permute_cols


CASES = [
    (1, 1024, torch.float16),
    (128, 1024, torch.float16),
    (1024, 1024, torch.float16),
    (4096, 1024, torch.float16),
    (128, 4096, torch.float16),
    (1024, 4096, torch.float16),
    (4096, 4096, torch.float16),
    (128, 11008, torch.float16),
    (1024, 11008, torch.bfloat16),
    (128, 14336, torch.bfloat16),
    (4096, 14336, torch.bfloat16),
    (256, 5120, torch.bfloat16),
]


@pytest.mark.parametrize("M,K,dtype", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_permute_cols(M, K, dtype):
    device = "cuda"
    torch.manual_seed(42 + M + K)
    A = torch.randn(M, K, dtype=dtype, device=device)
    perm = torch.randperm(K, dtype=torch.int32, device=device)

    out = _op()(A, perm)
    torch.cuda.synchronize(device)

    ref = A[:, perm.to(torch.int64)]
    assert out.shape == A.shape
    assert out.dtype == A.dtype
    assert torch.equal(out, ref), "permuted columns mismatch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_permute_cols_identity():
    device = "cuda"
    A = torch.randn(64, 2048, dtype=torch.float16, device=device)
    perm = torch.arange(2048, dtype=torch.int32, device=device)
    out = _op()(A, perm)
    assert torch.equal(out, A)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_permute_cols_reversed():
    device = "cuda"
    A = torch.randn(64, 2048, dtype=torch.bfloat16, device=device)
    perm = torch.arange(2047, -1, -1, dtype=torch.int32, device=device)
    out = _op()(A, perm)
    assert torch.equal(out, torch.flip(A, dims=[1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_permute_cols_invalid_alignment():
    device = "cuda"
    A = torch.randn(8, 100, dtype=torch.float16, device=device)  # K % 8 != 0
    perm = torch.randperm(100, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError):
        _op()(A, perm)
