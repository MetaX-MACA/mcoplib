# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numeric tests for ``torch.ops._moe_C.muse_spark_routing``.

Adapted from vLLM's tests/kernels/moe/test_muse_spark_router.py. The op has a
fixed contract: 256 experts per row and top-k = 8.

Reference routing formula (the kernel uses a Triton-equivalent exp2/div
sequence, so weights are compared with a small rtol):

    g   = sigmoid(logits * multiplier)
    ids = topk(g + bias, 8)
    w   = gather(g, ids)
    w   = w / (sum(w) + division_eps) * route_scale

The parametrized sweep covers ~1800 combinations of row count, random seed,
(multiplier, route_scale, division_eps), logit/bias scale and topk_ids dtype.
"""

import pytest
import torch

import mcoplib._moe_C  # noqa: F401 - registers torch.ops._moe_C.*

NUM_EXPERTS = 256
TOP_K = 8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="requires a CUDA/MACA device")


def _require_op():
    if not hasattr(torch.ops._moe_C, "muse_spark_routing"):
        pytest.skip("muse_spark_routing is not registered on this platform")


def _check(logits, bias, multiplier, route_scale, division_eps, w, ids):
    """Tie-agnostic comparison.

    Ties at the top-k boundary may pick any of the equal-key experts (the
    kernel breaks ties by lowest expert id, torch.topk does not have to), so
    validate (a) the selected key values match the exact top-k values and
    (b) the weights follow the kernel formula for the ids it actually chose.
    """
    g = torch.sigmoid(logits.float() * multiplier)
    key = g + bias.float()
    got_ids = ids.long()
    got_keys = key.gather(1, got_ids)
    ref_keys = torch.topk(key, TOP_K, dim=-1).values
    torch.testing.assert_close(got_keys.sort(dim=1).values,
                               ref_keys.sort(dim=1).values,
                               rtol=1e-4, atol=1e-5)
    sel = g.gather(1, got_ids)
    denom = sel.sum(dim=-1, keepdim=True) + division_eps
    torch.testing.assert_close(w, sel / denom * route_scale,
                               rtol=2e-4, atol=1e-5)


def _run(logits, bias, multiplier=1.0, route_scale=1.0, division_eps=0.0,
         is_padding=None, ids_dtype=torch.int32):
    _require_op()
    device = logits.device
    num_rows = logits.shape[0]
    topk_weights = torch.empty(num_rows, TOP_K, dtype=torch.float32,
                               device=device)
    topk_ids = torch.empty(num_rows, TOP_K, dtype=ids_dtype, device=device)
    torch.ops._moe_C.muse_spark_routing(
        topk_weights, topk_ids, logits, bias, float(multiplier),
        float(route_scale), float(division_eps), is_padding)
    return topk_weights, topk_ids


# ---------------------------------------------------------------------------
# Parametrized sweep
# ---------------------------------------------------------------------------
ROW_COUNTS = [1, 2, 3, 5, 7, 8, 16, 17, 31, 64, 65, 127, 128, 129, 255, 256,
              257, 511, 1024, 2049]
SEEDS = [0, 1, 2]
PARAM_SETS = [
    (1.0, 1.0, 0.0),
    (0.5, 2.0, 1e-5),
    (2.0, 0.75, 0.0),
    (1.7, 1.3, 1e-3),
    (0.25, 4.0, 1e-6),
]
LOGIT_SCALES = [0.5, 1.0]
BIAS_SCALES = [0.0, 0.1, 1.0]

CASES = [
    (rows, seed, params, logit_scale, bias_scale)
    for rows in ROW_COUNTS
    for seed in SEEDS
    for params in PARAM_SETS
    for logit_scale in LOGIT_SCALES
    for bias_scale in BIAS_SCALES
]


@pytest.mark.parametrize("rows,seed,params,logit_scale,bias_scale", CASES)
@torch.inference_mode()
def test_muse_spark_routing_matches_reference(rows, seed, params, logit_scale,
                                              bias_scale):
    _require_op()
    device = "cuda"
    torch.manual_seed(seed)
    logits = (torch.randn(rows, NUM_EXPERTS, dtype=torch.float32,
                          device=device) * logit_scale)
    bias = (torch.randn(NUM_EXPERTS, dtype=torch.float32, device=device)
            * bias_scale)
    multiplier, route_scale, division_eps = params
    w, ids = _run(logits, bias, multiplier, route_scale, division_eps)
    _check(logits, bias, multiplier, route_scale, division_eps, w, ids)


# ---------------------------------------------------------------------------
# topk_ids dtype coverage (int64 keeps 64-bit stores correct on every row)
# ---------------------------------------------------------------------------
DTYPE_CASES = [
    (rows, seed, ids_dtype)
    for rows in [1, 7, 64, 129, 1024, 2049]
    for seed in [0, 1, 2]
    for ids_dtype in [torch.int32, torch.int64]
]


@pytest.mark.parametrize("rows,seed,ids_dtype", DTYPE_CASES)
@torch.inference_mode()
def test_muse_spark_routing_topk_ids_dtype(rows, seed, ids_dtype):
    _require_op()
    device = "cuda"
    torch.manual_seed(seed)
    logits = torch.randn(rows, NUM_EXPERTS, dtype=torch.float32,
                         device=device)
    bias = torch.randn(NUM_EXPERTS, dtype=torch.float32, device=device) * 0.1
    w, ids = _run(logits, bias, ids_dtype=ids_dtype)
    assert ids.dtype == ids_dtype
    _check(logits, bias, 1.0, 1.0, 0.0, w, ids)


# ---------------------------------------------------------------------------
# is_padding: padded rows must emit weights 0 / ids -1, other rows unchanged
# ---------------------------------------------------------------------------
PAD_CASES = [
    (rows, seed, num_pad)
    for rows in [2, 7, 16, 33, 64, 129, 256]
    for seed in [0, 1, 2]
    for num_pad in [1, 2, 5, rows // 2]
]


@pytest.mark.parametrize("rows,seed,num_pad", PAD_CASES)
@torch.inference_mode()
def test_muse_spark_routing_padding_rows(rows, seed, num_pad):
    _require_op()
    device = "cuda"
    torch.manual_seed(seed)
    logits = torch.randn(rows, NUM_EXPERTS, dtype=torch.float32,
                         device=device)
    bias = torch.randn(NUM_EXPERTS, dtype=torch.float32, device=device) * 0.1
    pad = torch.zeros(rows, dtype=torch.bool, device=device)
    pad[torch.randperm(rows, device=device)[:num_pad]] = True

    w0, i0 = _run(logits, bias)
    w1, i1 = _run(logits, bias, is_padding=pad)
    keep = ~pad
    assert torch.equal(w0[keep], w1[keep])
    assert torch.equal(i0[keep], i1[keep])
    assert torch.equal(w1[pad], torch.zeros_like(w1[pad]))
    assert torch.equal(i1[pad], torch.full_like(i1[pad], -1))


# ---------------------------------------------------------------------------
# Layout: 16B-aligned row strides >= 256 experts
# ---------------------------------------------------------------------------
STRIDE_CASES = [
    (rows, pad_cols, seed)
    for rows in [1, 5, 17, 129]
    for pad_cols in [8, 32, 256]
    for seed in [0, 1, 2]
]


@pytest.mark.parametrize("rows,pad_cols,seed", STRIDE_CASES)
@torch.inference_mode()
def test_muse_spark_routing_padded_logits_stride(rows, pad_cols, seed):
    """The op accepts 16B-aligned row strides >= 256 experts."""
    _require_op()
    device = "cuda"
    torch.manual_seed(seed)
    base = torch.randn(rows, NUM_EXPERTS + pad_cols, dtype=torch.float32,
                       device=device)
    logits = base[:, :NUM_EXPERTS]
    assert logits.stride(0) == NUM_EXPERTS + pad_cols
    bias = torch.zeros(NUM_EXPERTS, dtype=torch.float32, device=device)
    w, ids = _run(logits, bias)
    _check(logits, bias, 1.0, 1.0, 0.0, w, ids)


# ---------------------------------------------------------------------------
# Schema / contract
# ---------------------------------------------------------------------------
@torch.inference_mode()
def test_muse_spark_routing_output_dtypes():
    _require_op()
    device = "cuda"
    logits = torch.randn(4, NUM_EXPERTS, dtype=torch.float32, device=device)
    bias = torch.zeros(NUM_EXPERTS, dtype=torch.float32, device=device)
    w, ids = _run(logits, bias)
    assert w.dtype == torch.float32
    assert ids.dtype == torch.int32
