# SPDX-License-Identifier: Apache-2.0
# Optimized triton implementation of vLLM's ``pack_dcp_topk_candidates``
# (DCP sparse-indexer merge for DeepSeek Sparse Attention, decode context
# parallel). Drop-in replacement for
# vllm/model_executor/kernels/attention/dsa/dcp_indexer_triton.py (vLLM 0.30.0).
#
# Semantics (bit-compatible with the reference kernel): for every candidate
# (row, col), col < topk:
#     local_idx = topk_indices[row, col]            # int32, -1 marks padding
#     valid     = local_idx >= 0
#     safe      = max(local_idx, 0)
#     score_col = min(safe + row_start(row), num_cols - 1)
#     score     = valid ? float(logits[row, score_col]) : -inf
#     global_id = valid ? (safe // ci) * (ws * ci) + rank * ci + safe % ci : -1
#     packed[row, col, 0] = score                   # fp32
#     packed[row, col, 1] = float(global_id)        # fp32
#
# Optimizations targeting Metax C600U (MACA, triton 3.6.0):
#   1. one fully coalesced interleaved store for the pair-contiguous packed
#      layout [R, K, 2] (the reference issues two stride-2 fp32 stores per
#      candidate, which cannot vectorize);
#   2. row-window gather: when one tile covers the whole row (no varlen
#      row_starts, num_cols and topk both <= BLOCK), the logits row is loaded
#      contiguously once and the scores are picked with tl.gather. This turns
#      the scattered global gather (MACA's weakest path) into a pure stream
#      read plus a register-level shuffle -- +19% on dense shapes;
#   3. masks elided when topk % BLOCK == 0 (production topk in {512,1024,2048});
#   4. tile-major grid: the tiles of one row are adjacent in the launch order,
#      so their gathers share the same logits row's L2 lines;
#   5. stride arguments keep triton's default specialization (unit strides
#      fold away; divisibility hints enable vectorization). The reference
#      disables specialization to bound recompiles;
#   6. launch config scaled so the row window stays ~128B/thread (MACA caps
#      private memory at 4KB/thread; bigger tiles spill and trap).
# A general-stride fallback store path keeps the kernel correct for arbitrary
# packed layouts, and the scattered-gather path remains for varlen rows and
# rows wider than the tile.

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_dcp_topk_candidates_kernel(
    logits_ptr,
    topk_indices_ptr,
    packed_ptr,
    row_starts_ptr,
    logits_stride0,
    logits_stride1,
    topk_stride0,
    topk_stride1,
    packed_stride0,
    packed_stride1,
    packed_stride2,
    num_cols,
    DCP_RANK: tl.constexpr,
    DCP_WORLD_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    HAS_ROW_STARTS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_K: tl.constexpr,            # TOPK % BLOCK == 0 -> no tail masking
    PACKED_PAIR_CONTIG: tl.constexpr,  # packed.stride == (., 2, 1)
    ROW_FITS: tl.constexpr,          # one tile covers the row: window gather
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)

    # candidate local positions; -1 marks padding (coalesced, vectorizable)
    idx_ptrs = topk_indices_ptr + row * topk_stride0 + cols * topk_stride1
    if EVEN_K:
        local_idx = tl.load(idx_ptrs)
    else:
        local_idx = tl.load(idx_ptrs, mask=cols < TOPK, other=-1)

    valid = local_idx >= 0
    safe_idx = tl.maximum(local_idx, 0)

    if ROW_FITS:
        # one tile covers every column: stream the row in contiguously and
        # pick the candidates with a register-level gather. Only reachable
        # when row_start == 0 (no varlen), so the source row is logits[row].
        rcols = tl.arange(0, BLOCK)
        row_vals = tl.load(
            logits_ptr + row * logits_stride0 + rcols * logits_stride1,
            mask=rcols < num_cols,
            other=0.0,
        )
        gidx = tl.minimum(safe_idx, tl.maximum(num_cols - 1, 0))
        score = tl.gather(row_vals, gidx, 0)
    else:
        # row's segment start inside the (optionally varlen-packed) buffer
        if HAS_ROW_STARTS:
            row_start = tl.load(row_starts_ptr + row)
        else:
            row_start = 0
        score_col = safe_idx + row_start
        score_col = tl.minimum(score_col, tl.maximum(num_cols - 1, 0))
        # scattered gather of the candidate score
        score_ptrs = (logits_ptr + row * logits_stride0
                      + score_col * logits_stride1)
        if EVEN_K:
            score = tl.load(score_ptrs, mask=valid, other=0.0)
        else:
            score = tl.load(score_ptrs, mask=(cols < TOPK) & valid, other=0.0)
    score = tl.where(valid, score.to(tl.float32), float("-inf"))

    # local position -> global token id under the DCP shard/interleave layout
    global_id = (
        (safe_idx // CP_INTERLEAVE) * (DCP_WORLD_SIZE * CP_INTERLEAVE)
        + DCP_RANK * CP_INTERLEAVE
        + safe_idx % CP_INTERLEAVE
    )
    global_id = tl.where(valid, global_id, -1).to(tl.float32)

    if PACKED_PAIR_CONTIG:
        # packed[row, col, :] pairs are contiguous fp32x2: emit one fully
        # coalesced store of the interleaved (score, global_id) vector.
        out = tl.interleave(score, global_id)
        out_offs = tile * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
        if EVEN_K:
            tl.store(packed_ptr + row * packed_stride0 + out_offs, out)
        else:
            # mask on the absolute row offset: the last tile's tail lanes
            # (cols >= TOPK) must not spill into the next row's head
            tl.store(
                packed_ptr + row * packed_stride0 + out_offs,
                out,
                mask=out_offs < 2 * TOPK,
            )
    else:
        out_ptrs = packed_ptr + row * packed_stride0 + cols * packed_stride1
        if EVEN_K:
            tl.store(out_ptrs, score)
            tl.store(out_ptrs + packed_stride2, global_id)
        else:
            tail = cols < TOPK
            tl.store(out_ptrs, score, mask=tail)
            tl.store(out_ptrs + packed_stride2, global_id, mask=tail)


def _default_config(num_rows: int, num_cols: int, topk: int,
                    has_row_starts: bool) -> tuple[int, int]:
    """(BLOCK, num_warps) for a shape.

    Row-window gather path: one tile covering the whole row streams the logits
    contiguously and gathers in registers. The launch is scaled so the window
    stays ~128B/thread (MACA caps private memory at 4KB/thread; fatter tiles
    spill and trap). Small grids get extra warps for occupancy.
    """
    if not has_row_starts and num_cols <= 8192 and topk <= 8192:
        block = 256
        while block < num_cols or block < topk:
            block *= 2
        warps = max(1, block // 1024)
        if num_rows < 4096:
            warps = max(warps, 4)
        return block, warps
    # scattered-gather fallback: 8 candidates per thread at 8 warps
    if topk % 2048 == 0:
        return 2048, 8
    if topk % 1024 == 0:
        return 1024, 8
    if topk % 512 == 0:
        return 512, 8
    return 256, 8


def pack_dcp_topk_candidates(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    packed: torch.Tensor,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None,
    *,
    block_size: int | None = None,
    num_warps: int | None = None,
) -> None:
    """Pack this DCP rank's local top-K candidates for the global merge.

    ``logits`` is this rank's score matrix ``[num_rows, num_cols]`` (fp32 in
    production; any float/int8 dtype works), ``topk_indices`` the per-row local
    top-K positions (int32, -1 padding), and ``packed`` the ``[R, K, 2]`` fp32
    output of interleaved (score, global_id) pairs.
    """
    num_rows, topk = topk_indices.shape
    if num_rows == 0 or topk == 0:
        return
    if block_size is None or num_warps is None:
        dblock, dwarps = _default_config(
            num_rows, logits.shape[1], topk, row_starts is not None)
        block_size = dblock if block_size is None else block_size
        num_warps = dwarps if num_warps is None else num_warps

    # unused dummy pointer keeps the kernel signature uniform (as in vLLM)
    row_starts_arg = topk_indices if row_starts is None else row_starts
    grid = (triton.cdiv(topk, block_size), num_rows)
    _pack_dcp_topk_candidates_kernel[grid](
        logits,
        topk_indices,
        packed,
        row_starts_arg,
        logits.stride(0),
        logits.stride(1),
        topk_indices.stride(0),
        topk_indices.stride(1),
        packed.stride(0),
        packed.stride(1),
        packed.stride(2),
        logits.shape[1],
        DCP_RANK=dcp_rank,
        DCP_WORLD_SIZE=dcp_world_size,
        CP_INTERLEAVE=cp_interleave,
        HAS_ROW_STARTS=row_starts is not None,
        TOPK=topk,
        BLOCK=block_size,
        EVEN_K=(topk % block_size == 0),
        PACKED_PAIR_CONTIG=(packed.stride(2) == 1 and packed.stride(1) == 2),
        ROW_FITS=(row_starts is None
                  and logits.shape[1] <= block_size
                  and topk <= block_size),
        num_warps=num_warps,
    )
