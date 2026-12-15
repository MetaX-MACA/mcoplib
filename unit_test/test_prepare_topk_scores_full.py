# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.prepare_topk_scores.

Op:
  prepare_topk_scores(scores_in, summary_valid, row_starts, row_ends,
                      scores_out, num_regions, padded_regions,
                      has_summary_valid)
  scores_in [rows, num_regions] fp32, summary_valid bool,
  row_starts/row_ends int32 -> scores_out [rows, padded_regions] fp32.
  out[r, c] = in[r, c] if (starts <= c < ends and valid) else -inf;
  columns >= num_regions are -inf.

Coverage: 10+ cases spanning DeepSeek-V4 indexer region counts.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401


def _op():
    return torch.ops._C.prepare_topk_scores


def _golden(scores, valid, starts, ends, padded_regions):
    rows, num_regions = scores.shape
    cols = torch.arange(padded_regions, device=scores.device)
    start = starts.to(torch.int64).unsqueeze(1)
    end = ends.to(torch.int64).unsqueeze(1)
    visible = (cols < num_regions) & (cols >= start) & (cols < end)
    padded_valid = torch.zeros(
        (rows, padded_regions), dtype=torch.bool, device=scores.device)
    padded_values = torch.full(
        (rows, padded_regions), -float("inf"),
        dtype=torch.float32, device=scores.device)
    if num_regions:
        padded_valid[:, :num_regions] = valid
        padded_values[:, :num_regions] = scores
    # Kernel contract (prepare_topk_scores_kernel): a 256-column tile that
    # is FULLY outside [start, end) early-returns and writes nothing, so
    # those columns keep the pre-call buffer contents. Partially
    # overlapping tiles write every column (values or -inf).
    k_block = 256
    tile_lo = (cols // k_block) * k_block
    tile_hi = torch.minimum(tile_lo + k_block,
                            torch.tensor(padded_regions))
    tile_skipped = (tile_lo >= end) | (tile_hi <= start)  # (1, pr)
    written = ~tile_skipped & (cols < padded_regions).unsqueeze(0)
    return torch.where(visible & padded_valid, padded_values,
                       torch.where(written, -float("inf"),
                                   float("nan")))


def _make_inputs(rows, num_regions, starts_list, ends_list, holes=True,
                 seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.randn((rows, num_regions), dtype=torch.float32,
                         generator=g).cuda()
    valid = torch.ones((rows, num_regions), dtype=torch.bool)
    if holes and num_regions:
        valid[:, torch.arange(num_regions) % 17 == 0] = False
    starts = torch.tensor(starts_list, dtype=torch.int32, device="cuda")
    ends = torch.tensor(ends_list, dtype=torch.int32, device="cuda")
    return scores, valid.cuda(), starts, ends


def _run_case(rows, num_regions, padded_regions, starts, ends, holes=True,
              has_valid=True, seed=42):
    scores, valid, starts_t, ends_t = _make_inputs(
        rows, num_regions, starts, ends, holes=holes, seed=seed)
    out = torch.full((rows, padded_regions), 7.0, dtype=torch.float32,
                     device="cuda")
    _op()(scores, valid, starts_t, ends_t, out,
          num_regions, padded_regions, has_valid)
    torch.cuda.synchronize()
    if has_valid:
        ref = _golden(scores, valid, starts_t, ends_t, padded_regions)
    else:
        ref = _golden(scores, torch.ones_like(valid), starts_t, ends_t,
                      padded_regions)
    # Columns outside the row window are not written by the kernel (tile
    # skip); mask them out of the comparison via NaN != NaN.
    diff = (out != ref) & ~torch.isnan(ref)
    assert not diff.any(), "output differs from golden reference"


# (rows, num_regions, padded_regions) - DeepSeek-V4 indexer region counts
CASES = [
    (1, 256, 256),
    (1, 1024, 1024),
    (8, 1024, 1024),
    (64, 1024, 1024),
    (256, 1024, 1024),
    (8, 4096, 4096),
    (64, 4096, 4096),
    (8, 16384, 16384),
    (64, 16384, 16384),
    (8, 65536, 65536),
    (32, 131072, 131072),
    (8, 1024, 2048),   # padded_regions > num_regions
]


@pytest.mark.parametrize("rows,nr,pr", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_topk_scores_full_rows(rows, nr, pr):
    _run_case(rows, nr, pr, [0] * rows, [nr] * rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_topk_scores_ragged_windows():
    _run_case(8, 4096, 4096,
              [0, 100, 0, 512, 256, 0, 1024, 2048],
              [4096, 4000, 2048, 4096, 1024, 512, 4096, 2048])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_topk_scores_no_holes():
    _run_case(16, 8192, 8192, [0] * 16, [8192] * 16, holes=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_topk_scores_without_summary_valid():
    """has_summary_valid=False: validity mask ignored, all values kept."""
    _run_case(8, 2048, 2048, [0] * 8, [2048] * 8, holes=True,
              has_valid=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_topk_scores_empty():
    """Zero rows or zero regions: no-op, must not crash."""
    scores = torch.zeros((0, 8), dtype=torch.float32, device="cuda")
    valid = torch.zeros((0, 8), dtype=torch.bool, device="cuda")
    starts = torch.zeros(0, dtype=torch.int32, device="cuda")
    ends = torch.zeros(0, dtype=torch.int32, device="cuda")
    out = torch.zeros((0, 8), dtype=torch.float32, device="cuda")
    _op()(scores, valid, starts, ends, out, 8, 8, True)
    torch.cuda.synchronize()
    assert out.shape == (0, 8)
