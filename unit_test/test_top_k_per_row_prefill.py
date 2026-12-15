# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.top_k_per_row_prefill.

Op:
  top_k_per_row_prefill(logits, rowStarts, rowEnds, indices,
                        numRows, stride0, stride1, topK)
  logits [numRows, L] fp32; ragged rows [rowStarts[i], rowEnds[i]);
  output indices are RELATIVE to rowStarts[i]; short rows padded with -1.

Coverage: 10+ cases spanning DeepSeek-V4 indexer prefill shapes
(context 2K..256K, top_k 512/1024) plus edge patterns.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401


def _op():
    return torch.ops._C.top_k_per_row_prefill


def _check_exact_topk(logits, indices, row_starts, row_ends, top_k):
    for row in range(logits.size(0)):
        start = int(row_starts[row].item())
        end = min(int(row_ends[row].item()), logits.size(1))
        k_i = min(top_k, end - start)
        assert k_i > 0, f"row {row}: invalid row range [{start},{end})"
        expected = torch.topk(
            logits[row, start:end], k_i, largest=True, sorted=True).values
        actual_idx = indices[row, :k_i].to(torch.int64)
        # indices are relative to row_starts
        assert torch.all(actual_idx >= 0).item(), f"row {row}: negative idx"
        assert torch.all(actual_idx < (end - start)).item(), (
            f"row {row}: idx out of range")
        actual = logits[row, start:end].gather(0, actual_idx)
        actual = torch.sort(actual, descending=True).values
        assert torch.equal(actual, expected), (
            f"row {row}: topk mismatch actual={actual.tolist()[:5]} "
            f"expected={expected.tolist()[:5]}")
        if k_i < top_k:
            assert indices[row, k_i:].min().item() == -1, (
                f"row {row}: tail not -1 padded")


# (rows, L, top_k) - DeepSeek-V4 indexer prefill sweep
CASES = [
    (1, 2048, 512),
    (2, 4096, 512),
    (4, 4096, 512),
    (8, 8192, 512),
    (16, 8192, 512),
    (32, 16384, 512),
    (64, 32768, 512),
    (128, 65536, 512),
    (16, 32768, 1024),
    (64, 65536, 1024),
    (32, 131072, 512),
    (8, 262144, 1024),
]


@pytest.mark.parametrize("rows,L,K", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_top_k_per_row_prefill_full_rows(rows, L, K):
    device = "cuda"
    g = torch.Generator(device=device).manual_seed(42 + rows + L // 1024)
    logits = torch.randn(rows, L, generator=g, dtype=torch.float32,
                         device=device)
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    ends = torch.full((rows,), L, dtype=torch.int32, device=device)
    indices = torch.empty(rows, K, dtype=torch.int32, device=device)

    _op()(logits, starts, ends, indices, rows,
          logits.stride(0), logits.stride(1), K)
    torch.cuda.synchronize(device)
    _check_exact_topk(logits, indices, starts, ends, K)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_top_k_per_row_prefill_ragged():
    """Ragged rows with varying [start, end) windows."""
    device = "cuda"
    rows, L, K = 8, 8192, 64
    g = torch.Generator(device=device).manual_seed(7)
    logits = torch.randn(rows, L, generator=g, dtype=torch.float32,
                         device=device)
    starts = torch.tensor([0, 100, 0, 512, 256, 0, 1024, 2048],
                          dtype=torch.int32, device=device)
    ends = torch.tensor([8192, 8000, 4096, 8192, 2048, 1024, 8192, 4096],
                        dtype=torch.int32, device=device)
    indices = torch.empty(rows, K, dtype=torch.int32, device=device)

    _op()(logits, starts, ends, indices, rows,
          logits.stride(0), logits.stride(1), K)
    torch.cuda.synchronize(device)
    _check_exact_topk(logits, indices, starts, ends, K)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_top_k_per_row_prefill_short_rows():
    """Rows shorter than top_k get [0..row_len) then -1 padding."""
    device = "cuda"
    rows, L, K = 4, 1024, 512
    logits = torch.randn(rows, L, dtype=torch.float32, device=device)
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    ends = torch.tensor([10, 100, 511, 512], dtype=torch.int32,
                        device=device)
    indices = torch.empty(rows, K, dtype=torch.int32, device=device)

    _op()(logits, starts, ends, indices, rows,
          logits.stride(0), logits.stride(1), K)
    torch.cuda.synchronize(device)
    _check_exact_topk(logits, indices, starts, ends, K)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_top_k_per_row_prefill_ties():
    """Tie values: any index among bit-equal values is valid."""
    device = "cuda"
    rows, L, K = 2, 4096, 512
    logits = torch.randn(rows, L, dtype=torch.float32, device=device) * 0.1
    logits[:, :1024] = 1.0  # cut falls inside the equal block
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    ends = torch.full((rows,), L, dtype=torch.int32, device=device)
    indices = torch.empty(rows, K, dtype=torch.int32, device=device)

    _op()(logits, starts, ends, indices, rows,
          logits.stride(0), logits.stride(1), K)
    torch.cuda.synchronize(device)
    _check_exact_topk(logits, indices, starts, ends, K)
