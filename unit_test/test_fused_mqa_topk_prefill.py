# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numeric tests for ``torch.ops._C.fused_mqa_topk_prefill``.

Adapted from vLLM's tests/kernels/attention/test_fused_mqa_topk.py, with the
dense DeepGEMM path replaced by an exact FP32 PyTorch reference:

    score[row, key] = scales[key] * sum_h weights[row, h]
                                   * relu(q[row, h, :] @ k[key, :])

The op returns the top-k key indices *relative to each row's* ``start``,
unordered, padded with -1 when fewer than k keys are visible.

The MACA build uses an exact (logits-materializing) fallback; the NVIDIA build
uses the persistent SM100 kernel. Both must match this reference.

The parametrized sweep covers ~1300 (rows, keys, top-k, seed, start/length
window) combinations; every supported top-k (512/1024/2048) is exercised.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401 - registers torch.ops._C.*

NUM_HEADS = 32
HEAD_DIM = 128
BLOCK_ROWS = 8
SLOTS_PER_CTA = 2
CANDIDATES_PER_ROW = 16384
RETAINED_PER_ROW = 4096
SUPPORTED_TOPKS = (512, 1024, 2048)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="requires a CUDA/MACA device")


def _e4m3_table(device):
    codes = torch.arange(256, dtype=torch.int32, device=device)
    exponent = (codes >> 3) & 0xF
    mantissa = (codes & 0x7).to(torch.float32)
    value = torch.where(
        exponent == 0,
        mantissa * 2.0**-9,
        (1.0 + mantissa / 8.0) * torch.pow(2.0, exponent.to(torch.float32) - 7.0),
    )
    value = torch.where((codes & 0x80) != 0, -value, value)
    value[(codes & 0x7F) == 0x7F] = float("nan")
    return value


def _require_op():
    if not hasattr(torch.ops._C, "fused_mqa_topk_prefill"):
        pytest.skip("fused_mqa_topk_prefill is not registered on this platform")


def _workspaces(device, rows):
    blocks = -(-rows // BLOCK_ROWS)
    slot_rows = BLOCK_ROWS * SLOTS_PER_CTA * max(1, min(blocks, 1))
    empty = lambda *shape, dtype: torch.empty(shape, dtype=dtype, device=device)
    return [
        torch.zeros(2, dtype=torch.int32, device=device),
        empty(slot_rows, CANDIDATES_PER_ROW, dtype=torch.uint16),
        empty(slot_rows, CANDIDATES_PER_ROW, dtype=torch.int32),
        empty(slot_rows, RETAINED_PER_ROW, dtype=torch.float32),
        empty(slot_rows, RETAINED_PER_ROW, dtype=torch.int32),
        empty(blocks * BLOCK_ROWS, dtype=torch.int32),
        empty(blocks, dtype=torch.int32),
    ]


@torch.inference_mode()
def _run_case(rows, keys, topk, starts, lens, seed=0):
    _require_op()
    torch.manual_seed(seed)
    device = "cuda"
    table = _e4m3_table(device)

    starts = [min(max(0, s), keys) for s in starts]
    ends = [min(max(0, s + ln), keys) for s, ln in zip(starts, lens)]

    q = torch.randn(rows, NUM_HEADS, HEAD_DIM, device=device).to(
        torch.float8_e4m3fn)
    k = torch.randn(keys, HEAD_DIM, device=device).to(torch.float8_e4m3fn)
    scales = torch.rand(keys, device=device) * 0.5 + 0.5
    weights = torch.randn(rows, NUM_HEADS, device=device) / NUM_HEADS
    starts_t = torch.tensor(starts, dtype=torch.int32, device=device)
    ends_t = torch.tensor(ends, dtype=torch.int32, device=device)
    out = torch.full((rows, topk), -2, dtype=torch.int32, device=device)

    # Exact fp32 reference logits.
    qf = table[q.view(torch.uint8).long()]
    kf = table[k.view(torch.uint8).long()]
    logits = torch.einsum("rhd,kd->rhk", qf, kf)
    logits = torch.relu(logits)
    logits = torch.einsum("rh,rhk->rk", weights, logits) * scales[None, :]
    col = torch.arange(keys, device=device)[None, :]
    visible = (col >= starts_t[:, None]) & (col < ends_t[:, None])
    logits = logits.masked_fill(~visible, -torch.inf)

    torch.ops._C.fused_mqa_topk_prefill(
        q, k, scales, weights, starts_t, ends_t, out,
        *_workspaces(device, rows))
    torch.cuda.synchronize()

    for r in range(rows):
        n = max(0, ends[r] - starts[r])
        expected_valid = min(n, topk)
        row = out[r].tolist()
        valid = [v for v in row if v >= 0]
        assert len(valid) == expected_valid, (
            f"row {r}: {len(valid)} valid indices, expected {expected_valid}")
        # Indices are relative to each row's start.
        assert all(0 <= v < n for v in valid), "index outside the visible range"
        assert len(set(valid)) == len(valid), "duplicate indices"
        assert all(v == -1 for v in row if v < 0), "-1 padding expected"
        if n == 0:
            continue
        ref_scores = torch.topk(logits[r], min(topk, n)).values
        chose = logits[r].gather(
            0, torch.tensor(valid, device=device, dtype=torch.long)
            + starts[r])
        torch.testing.assert_close(
            chose.sort(descending=True).values, ref_scores,
            rtol=2e-4, atol=1e-3)


# ---------------------------------------------------------------------------
# Start/length windows per row
# ---------------------------------------------------------------------------
def _windows(rows, keys):
    """Four (starts, lens) patterns per shape, covering edges and mid windows."""
    full = ([0] * rows, [keys] * rows)
    empty = ([0] * rows, [0] * rows)
    ramp = ([0] * rows,
            [max(1, (i + 1) * keys // (rows + 2)) for i in range(rows)])
    start = keys // 3 if keys >= 3 else 0
    window = ([start] * rows, [max(1, keys // 3) if keys >= 3 else keys] * rows)
    return [full, empty, ramp, window]


ROW_COUNTS = [1, 2, 3, 4, 5, 7, 8]
KEY_COUNTS = [1, 2, 7, 40, 64, 127, 512, 2048]
SEEDS = [0, 1]

CASES = []
for rows in ROW_COUNTS:
    for keys in KEY_COUNTS:
        for topk in SUPPORTED_TOPKS:
            for seed in SEEDS:
                for starts, lens in _windows(rows, keys):
                    CASES.append((rows, keys, topk, tuple(starts),
                                  tuple(lens), seed))


@pytest.mark.parametrize("rows,keys,topk,starts,lens,seed", CASES)
@torch.inference_mode()
def test_fused_mqa_topk_prefill_matches_reference(rows, keys, topk, starts,
                                                  lens, seed):
    _run_case(rows, keys, topk, list(starts), list(lens), seed)


# ---------------------------------------------------------------------------
# A few literal cases kept from the original test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("topk", SUPPORTED_TOPKS)
@pytest.mark.parametrize("lens", [
    [7, 0, 3],
    [512, 300, 64],
    [1024, 700, 129],
])
def test_fused_mqa_topk_prefill_original_cases(topk, lens):
    keys = max(lens) if max(lens) > 0 else 1
    keys = max(keys, 64)
    _run_case(len(lens), keys, topk, [0] * len(lens), lens)


@torch.inference_mode()
def test_fused_mqa_topk_prefill_all_visible_fit():
    """Fewer visible keys than top-k: keep them all, pad with -1."""
    _run_case(2, 40, 512, [0, 0], [40, 17])


@torch.inference_mode()
def test_fused_mqa_topk_prefill_schema():
    _require_op()
    schema = str(torch.ops._C.fused_mqa_topk_prefill.default._schema)
    for name in ("q", "k", "scales", "weights", "starts", "ends", "out",
                 "counter", "values", "indices", "retained",
                 "retained_indices", "counts", "defer"):
        assert name in schema
