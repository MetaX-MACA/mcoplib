# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness of the fused globalize + align + sort decode metadata kernel.

MACA port of vLLM's
``tests/kernels/moe/test_fused_globalize_align_block_size.py``.

The fused op replaces the DeepEP-v2 INDEXED cudagraph-decode chain
(``_globalize_recv_topk_idx`` + ``moe_align_block_size`` + ``count_and_sort``).
It is checked against that exact reference chain over a grid of shapes / EP
ranks / fill distributions.

Unlike the vLLM wrapper, ``torch.ops._moe_C.fused_globalize_align_block_size``
globalizes ``topk_idx`` in place, writes all outputs into caller-provided
buffers and returns nothing.
"""

import pytest
import torch

import mcoplib._moe_C


def _has_fused_op() -> bool:
    return hasattr(torch.ops._moe_C, "fused_globalize_align_block_size")


pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires an accelerator"
    ),
    pytest.mark.skipif(
        not _has_fused_op(),
        reason="fused_globalize_align_block_size is unavailable",
    ),
]


def _make_case(n, topk, ep_size, local_e, block_size, seed, frac_recv, rank, fill):
    torch.manual_seed(seed)
    device = "cuda"
    global_num_experts = local_e * ep_size
    rank_idx = {"first": 0, "mid": ep_size // 2, "last": ep_size - 1}[rank]
    rank_expert_offset = rank_idx * local_e

    if fill == "all_nonlocal":
        local_idx = torch.full((n, topk), -1, device=device, dtype=torch.int64)
    elif fill == "single":
        local_idx = torch.zeros((n, topk), device=device, dtype=torch.int64)
    elif fill == "all_local":
        local_idx = torch.randint(
            0, local_e, (n, topk), device=device, dtype=torch.int64
        )
    else:
        local_idx = torch.randint(
            -1, local_e, (n, topk), device=device, dtype=torch.int64
        )

    num_recv = max(0, min(n, int(round(n * frac_recv))))
    if num_recv < n:
        local_idx[num_recv:] = torch.randint(
            -1, local_e, (n - num_recv, topk), device=device, dtype=torch.int64
        )
    psum = torch.zeros(4, device=device, dtype=torch.int32)
    psum[-1] = num_recv
    return local_idx, psum, rank_expert_offset, global_num_experts


def _expert_map(global_num_experts, rank_expert_offset, local_num_experts, device):
    expert_map = torch.full(
        (global_num_experts,), -1, device=device, dtype=torch.int32
    )
    rng = torch.arange(local_num_experts, device=device, dtype=torch.int32)
    expert_map[rank_expert_offset : rank_expert_offset + local_num_experts] = rng
    return expert_map


def _globalize_recv_topk_idx(local_idx, psum, rank_expert_offset, global_num_experts):
    """PyTorch port of the DeepEP-v2 globalize step (the fused op's phase 3)."""
    num_recv = int(psum[-1].item())
    global_idx = local_idx + rank_expert_offset
    row = torch.arange(local_idx.shape[0], device=local_idx.device).unsqueeze(1)
    valid = (local_idx >= 0) & (global_idx < global_num_experts) & (row < num_recv)
    return torch.where(valid, global_idx, torch.full_like(local_idx, -1))


def _align_buffer_shape(numel, num_experts, block_size):
    """Same sizing as vLLM's moe_align_block_size wrapper."""
    max_num_tokens_padded = numel + num_experts * (block_size - 1)
    if numel < num_experts:
        max_num_tokens_padded = min(numel * block_size, max_num_tokens_padded)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    return max_num_tokens_padded, max_num_m_blocks


def _ref_moe_align_block_size(
    topk_ids, block_size, num_experts, expert_map, scatter_idx=None
):
    max_num_tokens_padded, max_num_m_blocks = _align_buffer_shape(
        topk_ids.numel(), num_experts, block_size
    )
    device = topk_ids.device
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=device
    )
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=device)
    torch.ops._moe_C.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        expert_map,
        scatter_idx,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


def _fused_globalize_align_block_size(
    local_idx, psum, reo, gne, local_e, block_size, return_scatter_idx=False
):
    """Thin wrapper over the in-place mcoplib op, mirroring the vLLM Python API."""
    numel = local_idx.numel()
    device = local_idx.device
    max_num_tokens_padded, max_num_m_blocks = _align_buffer_shape(
        numel, local_e, block_size
    )
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=device
    )
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=device)
    scatter_idx = (
        torch.empty((numel, 1), dtype=torch.int32, device=device)
        if return_scatter_idx
        else None
    )

    torch.ops._moe_C.fused_globalize_align_block_size(
        local_idx,
        psum,
        reo,
        gne,
        local_e,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        scatter_idx,
    )

    outputs = (local_idx, sorted_ids, expert_ids, num_tokens_post_pad)
    return (*outputs, scatter_idx) if scatter_idx is not None else outputs


def _group_by_expert(sorted_ids, expert_ids, block_size, valid_len, total):
    groups: dict[int, list[int]] = {}
    for b in range(valid_len // block_size):
        eid = int(expert_ids[b].item())
        blk = sorted_ids[b * block_size : (b + 1) * block_size]
        groups.setdefault(eid, []).extend(blk[blk < total].tolist())
    return groups


def _assert_matches_reference(local_idx, psum, reo, gne, local_e, block_size):
    ref_global = _globalize_recv_topk_idx(local_idx.clone(), psum, reo, gne)
    ref_sorted, ref_expert_ids, ref_num = _ref_moe_align_block_size(
        ref_global,
        block_size,
        gne,
        _expert_map(gne, reo, local_e, local_idx.device),
    )

    fused_global, fused_sorted, fused_expert_ids, fused_num = (
        _fused_globalize_align_block_size(
            local_idx.clone(), psum, reo, gne, local_e, block_size
        )
    )

    total = local_idx.numel()
    assert torch.equal(fused_global, ref_global)
    assert torch.equal(fused_num, ref_num)

    valid = int(fused_num.item())
    nb = valid // block_size
    assert torch.equal(fused_expert_ids[:nb], ref_expert_ids[:nb])
    assert bool((fused_expert_ids[nb:] == -1).all())
    assert bool((fused_sorted[valid:] == total).all())

    ref_groups = _group_by_expert(
        ref_sorted, ref_expert_ids, block_size, int(ref_num.item()), total
    )
    fused_groups = _group_by_expert(
        fused_sorted, fused_expert_ids, block_size, valid, total
    )
    assert set(ref_groups) == set(fused_groups)
    for eid in ref_groups:
        assert sorted(ref_groups[eid]) == sorted(fused_groups[eid])


@pytest.mark.parametrize("n", [1, 7, 64, 257])
# topk=16 with local_num_experts=28 is the Kimi K3 decode config. topk=6 and
# block_size=16, 128 are outside the old template dispatch table: they guard
# against a regression to fixed (topk, block_size) specialization.
@pytest.mark.parametrize("topk", [1, 6, 8, 16])
@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
@pytest.mark.parametrize("local_e", [28, 32])
@pytest.mark.parametrize("rank", ["first", "mid", "last"])
@pytest.mark.parametrize("fill", ["rand", "all_local", "all_nonlocal", "single"])
def test_fused_matches_reference(n, topk, block_size, local_e, rank, fill):
    ep_size = 4
    local_idx, psum, reo, gne = _make_case(
        n,
        topk,
        ep_size,
        local_e,
        block_size,
        seed=n * 131 + topk,
        frac_recv=0.75,
        rank=rank,
        fill=fill,
    )
    _assert_matches_reference(local_idx, psum, reo, gne, local_e, block_size)


@pytest.mark.parametrize("n", [7, 257])
def test_fused_scatter_idx_matches_reference(n):
    """The optional scatter output masks invalid and padded routes."""
    local_e = 28
    local_idx, psum, reo, gne = _make_case(
        n, 16, 4, local_e, 64, seed=n, frac_recv=0.75, rank="mid", fill="rand"
    )
    ref_global = _globalize_recv_topk_idx(local_idx.clone(), psum, reo, gne)
    ref_scatter = torch.empty(
        (local_idx.numel(), 1), dtype=torch.int32, device=local_idx.device
    )
    _ref_moe_align_block_size(
        ref_global,
        64,
        gne,
        _expert_map(gne, reo, local_e, local_idx.device),
        scatter_idx=ref_scatter,
    )

    fused_global, *_, fused_scatter = _fused_globalize_align_block_size(
        local_idx.clone(), psum, reo, gne, local_e, 64, return_scatter_idx=True
    )
    assert torch.equal(fused_global, ref_global)
    assert torch.equal(fused_scatter, ref_scatter)


# These have effective_work 1504 (single block) and 6068 (cooperative).
@pytest.mark.parametrize("n", [1, 64])
def test_fused_cuda_graph_replay(n):
    """Both launch paths remain capturable and consume replay-time inputs."""
    topk = 16
    local_e = 28
    block_size = 64
    ep_size = 4

    local_idx, psum, reo, gne = _make_case(
        n,
        topk,
        ep_size,
        local_e,
        block_size,
        seed=n,
        frac_recv=0.75,
        rank="mid",
        fill="rand",
    )
    graph_idx = torch.empty_like(local_idx)
    graph_psum = torch.empty_like(psum)

    # Initialize lazy accelerator state before capture.
    _fused_globalize_align_block_size(
        local_idx.clone(), psum, reo, gne, local_e, block_size
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_idx.copy_(local_idx)
        graph_psum.copy_(psum)
        graph_outputs = _fused_globalize_align_block_size(
            graph_idx, graph_psum, reo, gne, local_e, block_size
        )

    for frac_recv in (0.75, 0.5):
        psum[-1] = int(round(n * frac_recv))
        ref_idx = _globalize_recv_topk_idx(local_idx.clone(), psum, reo, gne)
        ref_sorted, ref_expert_ids, ref_num = _ref_moe_align_block_size(
            ref_idx,
            block_size,
            gne,
            _expert_map(gne, reo, local_e, local_idx.device),
        )

        graph.replay()
        torch.cuda.synchronize()
        fused_idx, fused_sorted, fused_expert_ids, fused_num = graph_outputs

        assert torch.equal(fused_idx, ref_idx)
        assert torch.equal(fused_num, ref_num)
        valid = int(fused_num.item())
        num_blocks = valid // block_size
        assert torch.equal(
            fused_expert_ids[:num_blocks], ref_expert_ids[:num_blocks]
        )
        fused_groups = _group_by_expert(
            fused_sorted, fused_expert_ids, block_size, valid, n * topk
        )
        ref_groups = _group_by_expert(
            ref_sorted,
            ref_expert_ids,
            block_size,
            int(ref_num.item()),
            n * topk,
        )
        assert set(fused_groups) == set(ref_groups)
        for eid in ref_groups:
            assert sorted(fused_groups[eid]) == sorted(ref_groups[eid])


def test_fused_rejects_ids_beyond_local_range():
    """``val >= local_num_experts`` is invalid even when ``val + reo`` would
    fall inside ``[0, global_num_experts)`` (only reachable when reo == 0)."""
    ep_size, local_e, block_size, topk, n = 4, 8, 16, 4, 16
    gne = local_e * ep_size
    reo = 0
    torch.manual_seed(0)
    local_idx = torch.randint(
        -1, local_e + 4, (n, topk), device="cuda", dtype=torch.int64
    )
    # Guarantee that in-range-of-gne but out-of-local posts exist.
    local_idx[0, 0] = local_e + 1
    local_idx[0, 1] = local_e + 3
    # The tail of the batch is not received: those routes must be masked too.
    local_idx[n // 2 :] = torch.randint(
        -1, local_e, (n - n // 2, topk), device="cuda", dtype=torch.int64
    )
    assert bool(((local_idx >= local_e) & (local_idx < gne)).any())
    psum = torch.zeros(4, device="cuda", dtype=torch.int32)
    psum[-1] = n // 2

    ref_global = _globalize_recv_topk_idx(local_idx.clone(), psum, reo, gne)
    ref_global = torch.where(
        local_idx < local_e, ref_global, torch.full_like(ref_global, -1)
    )
    ref_sorted, ref_expert_ids, ref_num = _ref_moe_align_block_size(
        ref_global, block_size, gne, _expert_map(gne, reo, local_e, "cuda")
    )

    fused_global, fused_sorted, fused_expert_ids, fused_num = (
        _fused_globalize_align_block_size(
            local_idx.clone(), psum, reo, gne, local_e, block_size
        )
    )
    assert torch.equal(fused_global, ref_global)
    assert torch.equal(fused_num, ref_num)

    total = n * topk
    valid = int(fused_num.item())
    nb = valid // block_size
    assert torch.equal(fused_expert_ids[:nb], ref_expert_ids[:nb])
    fused_groups = _group_by_expert(
        fused_sorted, fused_expert_ids, block_size, valid, total
    )
    ref_groups = _group_by_expert(
        ref_sorted, ref_expert_ids, block_size, int(ref_num.item()), total
    )
    assert set(fused_groups) == set(ref_groups)
    for eid in ref_groups:
        assert sorted(fused_groups[eid]) == sorted(ref_groups[eid])
