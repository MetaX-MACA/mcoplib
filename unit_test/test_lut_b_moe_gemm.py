# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numeric tests for ``torch.ops._moe_C.lut_b_moe_gemm``.

Adapted from vLLM's tests/kernels/moe/test_lut_b_moe.py. The test builds the
Rubin (SM107) LUT-B tile image in Python (mirroring
``lut_b_to_sm107_tiles``) together with the dequantized weight reference, and
compares the op output against an exact fp32 grouped-MoE GEMM:

    C[sid, n] = topk_weight[sid] * sum_k A[sid / top_k, k] * W[expert, n, k]

A is MXFP8 (E4M3 + one UE8M0 scale per 32 K). W is decoded from 3-bit indices
into per-(8 channels, K64) E4M3 codebooks times a UE8M0 block scale.

MACA uses a scalar fallback with the same layout; NVIDIA uses the SM107
tensor-core kernel. Both are checked against the same reference.

The parametrized sweep covers ~1900 routing shapes (number of sorted rows,
top_k, experts per block, output dtype, topk_weights mode) plus multi-tile
(N, K in {128, 256}) shapes.
"""

import functools

import pytest
import torch

import mcoplib._C  # noqa: F401 (for the shared stable library)
import mcoplib._moe_C  # noqa: F401 - registers torch.ops._moe_C.*

BLOCK = 128
TILE_BYTES = 6144 + 512 + 512  # index bytes + B scales + codebooks

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="requires a CUDA/MACA device")


def _require_op():
    if not hasattr(torch.ops._moe_C, "lut_b_moe_gemm"):
        pytest.skip("lut_b_moe_gemm is not registered on this platform")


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


@functools.lru_cache(maxsize=None)
def _build_weights(num_experts, N, K, seed):
    """Random LUT-B representation plus its SM107 tile image and reference W.

    Returns CPU tensors ``(weights_ref[E, N, K], tiles[E, N/128, K/128,
    TILE_BYTES])``. Cached because the tile-assembly loops are pure Python;
    callers move the result to the device.
    """
    ntiles, ktiles = N // BLOCK, K // BLOCK
    g = torch.Generator(device="cpu").manual_seed(seed)
    book = torch.randint(0, 126, (num_experts, ntiles, ktiles, 16, 2, 8),
                         generator=g, dtype=torch.uint8)
    expo = torch.randint(118, 124, (num_experts, ntiles, ktiles, 16, 2),
                         generator=g, dtype=torch.uint8)
    idxs = torch.randint(0, 8, (num_experts, ntiles, ktiles, BLOCK, BLOCK),
                         generator=g, dtype=torch.uint8)

    table = _e4m3_table("cpu")
    g_idx = torch.arange(BLOCK) // 8
    h_idx = torch.arange(BLOCK) // 64

    weights = torch.empty(num_experts, N, K, dtype=torch.float32)
    tiles = torch.zeros(num_experts, ntiles, ktiles, TILE_BYTES,
                        dtype=torch.uint8)

    for e in range(num_experts):
        for nt in range(ntiles):
            for kt in range(ktiles):
                idx = idxs[e, nt, kt]
                bk = book[e, nt, kt]
                ex = expo[e, nt, kt]
                # W[e, nt*128 + n, kt*128 + k]
                codes = bk[g_idx[:, None], h_idx[None, :], idx.long()]
                exponents = ex[g_idx[:, None], h_idx[None, :]]
                weights[e, nt * BLOCK:(nt + 1) * BLOCK,
                        kt * BLOCK:(kt + 1) * BLOCK] = (
                    table[codes.long()] *
                    torch.exp2(exponents.float() - 127.0))

                tile = tiles[e, nt, kt]
                for n in range(BLOCK):
                    group, row = n // 8, n % 8
                    for half in (0, 1):
                        for kg in range(8):
                            word = 0
                            for i in range(8):
                                k = half * 64 + kg * 8 + i
                                word |= int(idx[n, k]) << (3 * i)
                            for b in range(3):
                                byte = (word >> (8 * b)) & 0xFF
                                orig = half * 24 + kg * 3 + b
                                bb, cc = orig // 16, orig % 16
                                tile[((group * 3 + bb) * 8 + row) * 16 + cc] = byte
                for q in range(4):
                    for lane in range(32):
                        for col in range(4):
                            n = col * 32 + lane
                            group, half = n // 8, q // 2
                            tile[6144 + (lane * 4 + col) * 4 + q] = ex[group, half]
                for group in range(16):
                    for half in (0, 1):
                        for code in range(8):
                            tile[6144 + 512 + group * 16 + half * 8 + code] = \
                                bk[group, half, code]
    return weights, tiles


def _weights_on_device(num_experts, N, K, seed, device):
    weights, tiles = _build_weights(num_experts, N, K, seed)
    # Metax's H2D copy can return a non-contiguous layout for the 4-D tile
    # image; the op requires a contiguous b tensor.
    return weights.to(device), tiles.to(device).contiguous()


def _run_case(out_dtype, num_sid, top_k, num_experts, seed=0, N=BLOCK,
              K=BLOCK, expert_mode="cycle", weights_mode="random"):
    """Run one routing shape against the exact fp32 reference."""
    _require_op()
    torch.manual_seed(seed)
    device = "cuda"

    weights_ref, b = _weights_on_device(num_experts, N, K, seed, device)

    num_blocks = (num_sid + BLOCK - 1) // BLOCK
    if expert_mode == "neg":
        expert_ids = torch.full((num_blocks,), -1, dtype=torch.int32,
                                device=device)
    else:
        base = (num_sid * 7 + top_k * 3 + seed) % num_experts
        expert_ids = torch.tensor(
            [(base + blk) % num_experts for blk in range(num_blocks)],
            dtype=torch.int32, device=device)

    sorted_token_ids = torch.full((num_blocks * BLOCK,), num_sid,
                                  dtype=torch.int32, device=device)
    sorted_token_ids[:num_sid] = torch.arange(num_sid, device=device)
    num_tokens_post_padded = torch.tensor([num_blocks * BLOCK],
                                          dtype=torch.int32, device=device)

    num_a_rows = (num_sid + top_k - 1) // top_k
    a = torch.randn(num_a_rows, K, device=device).to(torch.float8_e4m3fn)
    a_scales = torch.randint(116, 122, (num_a_rows, K // 32), device=device,
                             dtype=torch.uint8)

    if weights_mode == "none":
        topk_weights = None
    elif weights_mode == "ones":
        topk_weights = torch.ones(num_sid, device=device)
    else:
        topk_weights = torch.rand(num_sid, device=device) * 0.5 + 0.75

    c = torch.empty(num_sid, N, dtype=out_dtype, device=device)

    torch.ops._moe_C.lut_b_moe_gemm(
        a, a_scales, b, c, topk_weights, sorted_token_ids, expert_ids,
        num_tokens_post_padded, top_k)
    torch.cuda.synchronize()

    table = _e4m3_table(device)
    a_f = table[a.view(torch.uint8).long()] * torch.exp2(
        a_scales.float().repeat_interleave(32, dim=1) - 127.0)
    expected = torch.zeros(num_sid, N, device=device)
    arow = torch.arange(num_sid, device=device) // top_k
    for blk in range(num_blocks):
        lo, hi = blk * BLOCK, min((blk + 1) * BLOCK, num_sid)
        if lo >= hi:
            continue
        expert = int(expert_ids[blk])
        if expert < 0:
            continue
        proj = a_f[arow[lo:hi]] @ weights_ref[expert].T
        if topk_weights is not None:
            proj = proj * topk_weights[lo:hi, None]
        expected[lo:hi] = proj

    torch.testing.assert_close(c.float(), expected, rtol=2e-2, atol=5e-2)


# ---------------------------------------------------------------------------
# Bulk sweep: single 128x128 tile, ~1900 routing shapes
# ---------------------------------------------------------------------------
NUM_SIDS = [1, 2, 3, 5, 7, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 200,
            255, 256]
TOP_KS = [1, 2, 4]
EXPERTS = [1, 2, 4]
OUT_DTYPES = [torch.bfloat16, torch.float16]
WEIGHT_MODES = ["none", "ones", "random"]
SEEDS = [0, 1]

BULK_CASES = [
    (out_dtype, num_sid, top_k, num_experts, seed, weights_mode)
    for num_experts in EXPERTS
    for seed in SEEDS
    for out_dtype in OUT_DTYPES
    for num_sid in NUM_SIDS
    for top_k in TOP_KS
    for weights_mode in WEIGHT_MODES
]


@pytest.mark.parametrize(
    "out_dtype,num_sid,top_k,num_experts,seed,weights_mode", BULK_CASES)
def test_lut_b_moe_gemm_matches_reference(out_dtype, num_sid, top_k,
                                          num_experts, seed, weights_mode):
    _run_case(out_dtype, num_sid, top_k, num_experts, seed=seed,
              weights_mode=weights_mode)


# ---------------------------------------------------------------------------
# expert_ids == -1 zero-fill path
# ---------------------------------------------------------------------------
NEG_CASES = [
    (out_dtype, num_sid, top_k, num_experts, seed)
    for num_experts in [1, 2, 4]
    for seed in [0, 1]
    for out_dtype in OUT_DTYPES
    for num_sid in [1, 5, 64, 128, 200]
    for top_k in TOP_KS
]


@pytest.mark.parametrize("out_dtype,num_sid,top_k,num_experts,seed", NEG_CASES)
def test_lut_b_moe_gemm_negative_expert_zero_fill(out_dtype, num_sid, top_k,
                                                  num_experts, seed):
    _run_case(out_dtype, num_sid, top_k, num_experts, seed=seed,
              expert_mode="neg", weights_mode="random")


# ---------------------------------------------------------------------------
# Multi-tile shapes: N and/or K of 256 exercise the n_tile / k_tile indexing
# ---------------------------------------------------------------------------
TILE_CASES = [
    (out_dtype, num_sid, top_k, num_experts, N, K)
    for (N, K), num_experts in [
        ((256, 128), 1),
        ((128, 256), 1),
        ((256, 256), 1),
        ((256, 256), 2),
    ]
    for out_dtype in OUT_DTYPES
    for num_sid in [1, 17, 128, 200]
    for top_k in [1, 2]
]


@pytest.mark.parametrize("out_dtype,num_sid,top_k,num_experts,N,K", TILE_CASES)
def test_lut_b_moe_gemm_tile_shapes(out_dtype, num_sid, top_k, num_experts,
                                    N, K):
    _run_case(out_dtype, num_sid, top_k, num_experts, seed=0, N=N, K=K,
              weights_mode="random")


# ---------------------------------------------------------------------------
# Schema / argument validation
# ---------------------------------------------------------------------------
def test_lut_b_moe_gemm_schema():
    _require_op()
    schema = str(torch.ops._moe_C.lut_b_moe_gemm.default._schema)
    for name in ("a", "a_scales", "b", "c", "topk_weights",
                 "sorted_token_ids", "expert_ids",
                 "num_tokens_post_padded", "top_k"):
        assert name in schema, f"{name} missing from schema: {schema}"


def test_lut_b_moe_gemm_rejects_bad_dtypes():
    _require_op()
    device = "cuda"
    a = torch.zeros(4, BLOCK, dtype=torch.float32, device=device)
    a_scales = torch.ones(4, BLOCK // 32, dtype=torch.uint8, device=device)
    b = torch.zeros(1, 1, 1, TILE_BYTES, dtype=torch.uint8, device=device)
    c = torch.zeros(4, BLOCK, dtype=torch.float32, device=device)
    sorted_token_ids = torch.zeros(4, dtype=torch.int32, device=device)
    expert_ids = torch.zeros(1, dtype=torch.int32, device=device)
    num_tokens_post_padded = torch.zeros(1, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError):
        torch.ops._moe_C.lut_b_moe_gemm(
            a, a_scales, b, c, None, sorted_token_ids, expert_ids,
            num_tokens_post_padded, 1)
