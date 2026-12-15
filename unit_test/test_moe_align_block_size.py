
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the MOE align block size function.

Run `pytest tests/kernels/moe/test_moe_align_block_size.py`.
"""

import pytest
import torch

import mcoplib._moe_C
from vllm import _custom_ops as ops
from vllm.triton_utils import triton
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import set_random_seed

NUM_TOKENS = [1, 3, 33, 256, 341, 1024, 2256, 4096, 16384, 65536]
NUM_EXPERTS = [16, 32, 64, 96, 128, 160, 256, 257, 384]
TOP_KS = [1, 2, 4, 6, 8, 16, 32]
BLOCK_SIZES = [16, 32, 64, 128]
set_random_seed(0)


def _group_tokens_by_expert(
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: int,
    valid_length: int,
    total_tokens: int,
) -> dict:
    num_blocks = valid_length // block_size
    expert_tokens: dict[int, list[int]] = {}

    for block_idx in range(num_blocks):
        expert_id = expert_ids[block_idx].item()
        block_start = block_idx * block_size
        block_end = min(block_start + block_size, valid_length)

        block_tokens = sorted_ids[block_start:block_end]
        valid_tokens = block_tokens[block_tokens < total_tokens]

        if expert_id not in expert_tokens:
            expert_tokens[expert_id] = []
        expert_tokens[expert_id].extend(valid_tokens.tolist())

    return expert_tokens


def _verify_expert_level_sorting(
    actual_sorted_ids: torch.Tensor,
    golden_sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: int,
    valid_length: int,
    total_tokens: int,
):
    """
    Verify expert-level sorting. Token order within an expert may vary.
    """
    golden_expert_tokens = _group_tokens_by_expert(
        golden_sorted_ids, expert_ids, block_size, valid_length, total_tokens
    )
    actual_expert_tokens = _group_tokens_by_expert(
        actual_sorted_ids, expert_ids, block_size, valid_length, total_tokens
    )

    assert set(golden_expert_tokens.keys()) == set(actual_expert_tokens.keys()), (
        f"Expert IDs mismatch: golden={set(golden_expert_tokens.keys())}, "
        f"actual={set(actual_expert_tokens.keys())}"
    )

    for expert_id in golden_expert_tokens:
        golden_tokens = torch.tensor(
            golden_expert_tokens[expert_id], device=actual_sorted_ids.device
        )
        actual_tokens = torch.tensor(
            actual_expert_tokens[expert_id], device=actual_sorted_ids.device
        )
        assert torch.equal(
            torch.sort(golden_tokens)[0], torch.sort(actual_tokens)[0]
        ), (
            f"Expert {expert_id} token mismatch: "
            f"golden={golden_expert_tokens[expert_id]}, "
            f"actual={actual_expert_tokens[expert_id]}"
        )


def _check_scatter_idx(scatter_idx: torch.Tensor, topk_ids: torch.Tensor):
    """Check the scatter_idx interface requirements."""
    assert scatter_idx.dtype == torch.int32
    assert scatter_idx.device == topk_ids.device
    assert scatter_idx.is_contiguous()
    assert scatter_idx.numel() == topk_ids.numel()


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
    scatter_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Align tokens by expert and pad each expert's token count to block_size.

    scatter_idx is an optional int32 tensor with the same number of elements
    as topk_ids. Its exact contents depend on the CUDA kernel's scatter
    indexing semantics.
    """
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)

    if pad_sorted_ids:
        max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)

    if topk_ids.numel() < num_experts:
        max_num_tokens_padded = min(
            topk_ids.numel() * block_size, max_num_tokens_padded
        )

    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty(
        (1,), dtype=torch.int32, device=topk_ids.device
    )

    if scatter_idx is not None:
        _check_scatter_idx(scatter_idx, topk_ids)

    torch.ops._moe_C.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        expert_map if ignore_invalid_experts else None,
        scatter_idx,
    )

    if expert_map is not None and not ignore_invalid_experts:
        expert_ids = expert_map[expert_ids]

    return sorted_ids, expert_ids, num_tokens_post_pad


def batched_moe_align_block_size(
    max_tokens_per_batch: int,
    block_size: int,
    expert_num_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Prepare sorted token IDs, expert IDs, and the padded token count for
    batched MoE.
    """
    B = expert_num_tokens.size(0)
    device = expert_num_tokens.device

    max_num_tokens_padded = B * round_up(max_tokens_per_batch, block_size)
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=device
    )
    assert max_num_tokens_padded % block_size == 0

    max_num_m_blocks = max_num_tokens_padded // block_size
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=device)

    torch.ops._moe_C.batched_moe_align_block_size(
        max_tokens_per_batch,
        block_size,
        expert_num_tokens,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
    )

    return sorted_ids, expert_ids, num_tokens_post_pad


def torch_moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Golden PyTorch implementation of moe_align_block_size."""
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)

    if pad_sorted_ids:
        max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)

    if topk_ids.numel() < num_experts:
        max_num_tokens_padded = topk_ids.numel() * block_size

    flattened_token_indices = torch.arange(
        topk_ids.numel(), device=topk_ids.device, dtype=torch.int32
    )
    flattened_expert_ids = topk_ids.flatten()
    sorted_expert_ids, sort_indices = torch.sort(
        flattened_expert_ids, stable=True
    )
    sorted_token_indices = flattened_token_indices[sort_indices]

    expert_token_counts = torch.zeros(
        num_experts, dtype=torch.int64, device=topk_ids.device
    )
    for expert_id in range(num_experts):
        mask = sorted_expert_ids == expert_id
        expert_token_counts[expert_id] = mask.sum()

    expert_padded_counts = torch.zeros(
        num_experts, dtype=torch.int64, device=topk_ids.device
    )
    for expert_id in range(num_experts):
        original_count = expert_token_counts[expert_id]
        if expert_map is not None and expert_map[expert_id] == -1:
            continue
        if original_count > 0:
            expert_padded_counts[expert_id] = (
                (original_count + block_size - 1) // block_size
            ) * block_size

    sorted_token_ids = torch.full(
        (max_num_tokens_padded,),
        topk_ids.numel(),
        dtype=torch.int32,
        device=topk_ids.device,
    )
    max_num_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    expert_ids = torch.full(
        (max_num_blocks,), -1, dtype=torch.int32, device=topk_ids.device
    )

    current_pos = 0
    current_block = 0

    for expert_id in range(num_experts):
        if expert_map is not None and expert_map[expert_id] == -1:
            continue

        expert_mask = sorted_expert_ids == expert_id
        expert_tokens = sorted_token_indices[expert_mask]
        num_expert_tokens = expert_tokens.shape[0]

        if num_expert_tokens > 0:
            sorted_token_ids[
                current_pos : current_pos + num_expert_tokens
            ] = expert_tokens

            expert_blocks_needed = (
                expert_padded_counts[expert_id] // block_size
            )

            expert_id_new = expert_id
            if expert_map is not None:
                expert_id_new = expert_map[expert_id]

            expert_ids[
                current_block : current_block + expert_blocks_needed
            ] = expert_id_new

            current_pos += expert_padded_counts[expert_id]
            current_block += expert_blocks_needed

    total_padded_tokens = expert_padded_counts.sum()
    num_tokens_post_pad = torch.tensor(
        [total_padded_tokens], dtype=torch.int32, device=topk_ids.device
    )

    return sorted_token_ids, expert_ids, num_tokens_post_pad


@pytest.mark.parametrize("m", NUM_TOKENS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("pad_sorted_ids", [False, True])
def test_moe_align_block_size(
    m: int,
    topk: int,
    num_experts: int,
    block_size: int,
    pad_sorted_ids: bool,
):
    if topk > num_experts:
        pytest.skip("topk must not exceed num_experts")
    """Test moe_align_block_size without expert mapping."""
    # One vectorized argsample per row: same distribution as
    # torch.randperm(num_experts)[:topk] per token, but O(1) launches.
    topk_ids = torch.argsort(torch.rand(m, num_experts, device="cuda"), dim=1)[
        :, :topk
    ].to(torch.int32)

    scatter_idx = torch.full(
        (topk_ids.numel(),),
        -1,
        dtype=torch.int32,
        device=topk_ids.device,
    )

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_size,
        num_experts=num_experts,
        pad_sorted_ids=pad_sorted_ids,
        scatter_idx=scatter_idx,
    )

    _check_scatter_idx(scatter_idx, topk_ids)

    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
            pad_sorted_ids=pad_sorted_ids,
        )
    )

    torch.testing.assert_close(
        actual_num_tokens, golden_num_tokens, atol=0, rtol=0
    )
    torch.testing.assert_close(
        actual_expert_ids, golden_expert_ids, atol=0, rtol=0
    )

    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )

    total_tokens = m * topk
    assert actual_num_tokens.item() % block_size == 0, (
        "num_tokens_post_pad should be divisible by block_size"
    )
    assert actual_num_tokens.item() >= total_tokens, (
        "num_tokens_post_pad should be at least total_tokens"
    )

    valid_tokens = actual_sorted_ids[actual_sorted_ids < total_tokens]
    assert len(valid_tokens) == total_tokens, (
        f"Should have exactly {total_tokens} valid tokens, "
        f"got {len(valid_tokens)}"
    )

    actual_num_blocks = cdiv(int(actual_num_tokens.item()), block_size)
    assert (actual_expert_ids[:actual_num_blocks] >= 0).all() and (
        actual_expert_ids[:actual_num_blocks] < num_experts
    ).all(), "expert_ids should contain valid expert indices"


@pytest.mark.parametrize("m", [16, 32, 2048])
@pytest.mark.parametrize("topk", [2, 4])
@pytest.mark.parametrize("num_experts", [8, 64])
@pytest.mark.parametrize("block_size", [64])
def test_moe_align_block_size_with_expert_map(
    m: int,
    topk: int,
    num_experts: int,
    block_size: int,
):
    """Test moe_align_block_size with expert mapping (EP scenario)."""
    topk_ids = torch.zeros((m, topk), device="cuda", dtype=torch.int32)
    for i in range(m):
        experts = torch.randperm(num_experts, device="cuda")[:topk]
        topk_ids[i] = experts

    expert_map = torch.full(
        (num_experts,), -1, device="cuda", dtype=torch.int32
    )
    local_experts = list(range(0, num_experts, 2))
    for i, expert_id in enumerate(local_experts):
        expert_map[expert_id] = i

    scatter_idx = torch.full(
        (topk_ids.numel(),),
        -1,
        dtype=torch.int32,
        device=topk_ids.device,
    )

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_size,
        num_experts=num_experts,
        expert_map=expert_map,
        ignore_invalid_experts=True,
        scatter_idx=scatter_idx,
    )

    _check_scatter_idx(scatter_idx, topk_ids)

    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
            expert_map=expert_map,
        )
    )

    torch.testing.assert_close(
        actual_num_tokens, golden_num_tokens, atol=0, rtol=0
    )
    torch.testing.assert_close(
        actual_expert_ids, golden_expert_ids, atol=0, rtol=0
    )

    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )


def test_moe_align_block_size_deterministic():
    m, topk, num_experts, block_size = 128, 2, 32, 64

    torch.manual_seed(42)
    topk_ids = torch.randint(
        0, num_experts, (m, topk), device="cuda", dtype=torch.int32
    )

    results = []
    for _ in range(5):
        scatter_idx = torch.full(
            (topk_ids.numel(),),
            -1,
            dtype=torch.int32,
            device=topk_ids.device,
        )

        sorted_ids, expert_ids, num_tokens = moe_align_block_size(
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
            scatter_idx=scatter_idx,
        )

        _check_scatter_idx(scatter_idx, topk_ids)

        results.append(
            (
                sorted_ids.clone(),
                expert_ids.clone(),
                num_tokens.clone(),
                scatter_idx.clone(),
            )
        )

    for i in range(1, len(results)):
        assert torch.equal(results[0][0], results[i][0]), (
            "sorted_ids should be deterministic"
        )
        assert torch.equal(results[0][1], results[i][1]), (
            "expert_ids should be deterministic"
        )
        assert torch.equal(results[0][2], results[i][2]), (
            "num_tokens should be deterministic"
        )
        assert torch.equal(results[0][3], results[i][3]), (
            "scatter_idx should be deterministic"
        )


@pytest.mark.parametrize("max_tokens_per_batch", [13, 16, 512])
@pytest.mark.parametrize("num_experts", [8, 16, 32, 64])
@pytest.mark.parametrize("block_size", [8, 16, 32, 64])
@pytest.mark.parametrize("simulate_empty_batches", [False, True])
def test_batched_moe_align_block_size(
    max_tokens_per_batch: int,
    num_experts: int,
    block_size: int,
    simulate_empty_batches: bool,
):
    def ref_outputs(
        expert_num_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        E = expert_num_tokens.size(0)

        Msum = round_up(max_tokens_per_batch, block_size) * E
        ref_sorted_ids = torch.empty((Msum,), dtype=torch.int32)
        ref_expert_ids = torch.empty(
            (Msum // block_size,), dtype=torch.int32
        )
        ref_num_tokens_post_pad = torch.empty((1,), dtype=torch.int32)

        sentinel = E * max_tokens_per_batch
        ref_sorted_ids.fill_(sentinel)
        ref_expert_ids.fill_(-1)

        i = 0
        for expert_id, expert_nt in enumerate(expert_num_tokens):
            token_offset = expert_id * max_tokens_per_batch
            for j in range(expert_nt):
                ref_sorted_ids[i] = token_offset + j
                i += 1
            i = round_up(i, block_size)

        ref_num_tokens_post_pad[0] = i

        nt_ceil_sum = 0
        for expert_id, expert_nt in enumerate(expert_num_tokens):
            expert_ids_offset = nt_ceil_sum // block_size
            ceil_expert_nt = round_up(int(expert_nt.item()), block_size)
            num_blocks = ceil_expert_nt // block_size
            for x in range(num_blocks):
                ref_expert_ids[expert_ids_offset + x] = expert_id
            nt_ceil_sum += ceil_expert_nt

        return (
            ref_sorted_ids.to("cuda"),
            ref_expert_ids.to("cuda"),
            ref_num_tokens_post_pad.to("cuda"),
        )

    expert_num_tokens = torch.randint(
        low=0,
        high=max_tokens_per_batch,
        size=(num_experts,),
        device="cpu",
        dtype=torch.int32,
    )

    if simulate_empty_batches:
        zero_batches = torch.randperm(num_experts)[: num_experts // 2]
        expert_num_tokens[zero_batches] = 0

    ref_sorted_ids, ref_expert_ids, ref_num_tokens_post_pad = ref_outputs(
        expert_num_tokens
    )

    sorted_ids, expert_ids, num_tokens_post_pad = (
        batched_moe_align_block_size(
            max_tokens_per_batch,
            block_size,
            expert_num_tokens.to("cuda"),
        )
    )

    assert ref_sorted_ids.size() == sorted_ids.size(), (
        f"{ref_sorted_ids.size()} vs {sorted_ids.size()}"
    )
    assert ref_expert_ids.size() == expert_ids.size(), (
        f"{ref_expert_ids.size()} vs {expert_ids.size()}"
    )
    assert ref_num_tokens_post_pad.size() == num_tokens_post_pad.size(), (
        f"{ref_num_tokens_post_pad.size()} vs {num_tokens_post_pad.size()}"
    )

    torch.testing.assert_close(ref_sorted_ids, sorted_ids, atol=0, rtol=0)
    torch.testing.assert_close(ref_expert_ids, expert_ids, atol=0, rtol=0)
    torch.testing.assert_close(
        ref_num_tokens_post_pad, num_tokens_post_pad, atol=0, rtol=0
    )


# ---------------------------------------------------------------------------
# MC3-16154 regression tests: invalid expert ids must be skipped by every
# alignment kernel. With VLLM_MOE_SKIP_PADDING the routing kernels can emit
# padding rows whose expert id equals num_experts, and other routing paths
# mark dropped tokens with -1. moe_align_block_size must treat both families
# as invalid and never let them reach the per-expert counting/sorting state.
# ---------------------------------------------------------------------------


def _inject_invalid_expert_ids(
    topk_ids: torch.Tensor, num_experts: int, invalid_kind: str
) -> tuple[int, int]:
    """Deterministically overwrite part of topk_ids with invalid ids.

    Returns the number of negative ids and the number of ids >= num_experts
    that were injected, so tests can assert exact valid-token accounting.
    """
    flat = topk_ids.view(-1)
    idx = torch.nonzero(
        torch.arange(flat.numel(), device=flat.device) % 8 == 0
    ).flatten()
    if invalid_kind == "negative":
        flat[idx] = -1
    elif invalid_kind == "overflow":
        flat[idx] = num_experts
    else:  # mixed
        flat[idx[0::3]] = -1
        flat[idx[1::3]] = num_experts
        flat[idx[2::3]] = num_experts + 1
    n_neg = int((flat < 0).sum().item())
    n_ovf = int((flat >= num_experts).sum().item())
    return n_neg, n_ovf


@pytest.mark.parametrize("m", [16, 256, 2256])
@pytest.mark.parametrize("topk", [2, 8])
@pytest.mark.parametrize("block_size", [32, 128])
@pytest.mark.parametrize("num_experts", [128, 256])
@pytest.mark.parametrize("invalid_kind", ["negative", "overflow", "mixed"])
def test_moe_align_block_size_with_invalid_expert_ids(
    m: int, topk: int, block_size: int, num_experts: int, invalid_kind: str
):
    """Invalid expert ids must be skipped, including the 128-expert fast path.

    num_experts=128 dispatches to moe_align_block_size_opt_128_expert_kernel,
    whose counting and sorting loops historically only rejected
    expert_id >= num_experts; a negative id therefore indexed
    shared_counts[0][-1] / cumsum[-1] out of bounds and leaked the invalid
    token into sorted_token_ids (MC3-16154). num_experts=256 exercises the
    generic path, which already rejects negative ids via get_local_expert_id,
    and serves as the in-suite control group.
    """
    torch.manual_seed(0)
    topk_ids = torch.randint(
        0, num_experts, (m, topk), device="cuda", dtype=torch.int32
    )
    n_neg, n_ovf = _inject_invalid_expert_ids(topk_ids, num_experts, invalid_kind)
    assert n_neg + n_ovf > 0
    num_valid = m * topk - n_neg - n_ovf

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = torch_moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )

    # Invalid ids must not participate in counting: the padded totals and the
    # used prefix of expert_ids have to match the golden reference exactly.
    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)
    actual_num_blocks = cdiv(int(actual_num_tokens.item()), block_size)
    torch.testing.assert_close(
        actual_expert_ids[:actual_num_blocks],
        golden_expert_ids[:actual_num_blocks],
        atol=0,
        rtol=0,
    )
    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )

    # Exactly the tokens whose expert id is valid may appear in sorted_ids:
    # an invalid id that leaks into the sorted region either evicts a valid
    # token or injects an extra one, and both cases are caught here.
    valid_mask = (topk_ids.view(-1) >= 0) & (topk_ids.view(-1) < num_experts)
    expected_tokens = torch.nonzero(valid_mask).flatten().to(torch.int32)
    placed_tokens = actual_sorted_ids[actual_sorted_ids < m * topk]
    got_tokens = torch.unique(placed_tokens)
    assert got_tokens.numel() == len(placed_tokens), (
        "duplicate token indices in sorted_ids"
    )
    assert torch.equal(got_tokens, expected_tokens), (
        f"sorted_ids must contain exactly the {num_valid} tokens with valid "
        f"expert ids (kind={invalid_kind}, m={m}, topk={topk}, "
        f"num_experts={num_experts}, block_size={block_size})"
    )


@pytest.mark.parametrize("m", [16, 2048])
@pytest.mark.parametrize("invalid_kind", ["negative", "mixed"])
def test_moe_align_block_size_with_expert_map_and_invalid_ids(
    m: int, invalid_kind: str
):
    """Negative raw ids must be dropped before the expert_map lookup.

    With ignore_invalid_experts=True the raw expert id is mapped through
    expert_map after the range check; a negative raw id used to read
    expert_map[-1] out of bounds before the post-map -1 test (MC3-16154).
    """
    torch.manual_seed(0)
    num_experts = 128
    topk = 4
    block_size = 64
    topk_ids = torch.randint(
        0, num_experts, (m, topk), device="cuda", dtype=torch.int32
    )
    n_neg, n_ovf = _inject_invalid_expert_ids(topk_ids, num_experts, invalid_kind)
    assert n_neg + n_ovf > 0

    expert_map = torch.full((num_experts,), -1, device="cuda", dtype=torch.int32)
    for i, expert_id in enumerate(range(0, num_experts, 2)):
        expert_map[expert_id] = i

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_size,
        num_experts=num_experts,
        expert_map=expert_map,
        ignore_invalid_experts=True,
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = torch_moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_size,
        num_experts=num_experts,
        expert_map=expert_map,
    )

    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)
    actual_num_blocks = cdiv(int(actual_num_tokens.item()), block_size)
    torch.testing.assert_close(
        actual_expert_ids[:actual_num_blocks],
        golden_expert_ids[:actual_num_blocks],
        atol=0,
        rtol=0,
    )
    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )


@pytest.mark.parametrize("pad_sorted_ids", [False, True])
@pytest.mark.parametrize("use_expert_map", [False, True])
@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
@pytest.mark.parametrize("topk", [2, 8])
@pytest.mark.parametrize("m", [16, 512, 2048])
def test_moe_align_block_size_128_experts(
    m: int,
    topk: int,
    block_size: int,
    use_expert_map: bool,
    pad_sorted_ids: bool,
):
    """Cover the num_experts == 128 dedicated kernel path.

    num_experts == 128 dispatches to
    moe_align_block_size_opt_128_expert_kernel while
    numel <= MCOP_ALIGN_E128_MAX (16384 by default); the parametrization
    stays under that cap (max numel = 2048 * 8). Larger inputs fall back
    to the generic/wide paths (covered by test_moe_align_block_size and
    test_moe_align_block_size_wide_path).

    Note: this path fills the invalid tail of expert_ids with 0 while the
    generic path (and the golden reference) fill it with -1. The tail is
    never consumed by the MoE GEMM (it only iterates
    num_tokens_post_pad / block_size tiles), so only the valid prefix of
    expert_ids is compared against golden and the tail is checked to hold a
    well-defined padding marker.
    """
    num_experts = 128
    topk_ids = torch.zeros((m, topk), device="cuda", dtype=torch.int32)
    for i in range(m):
        experts = torch.randperm(num_experts, device="cuda")[:topk]
        topk_ids[i] = experts

    expert_map = None
    if use_expert_map:
        expert_map = torch.full((num_experts,), -1, device="cuda", dtype=torch.int32)
        for i, expert_id in enumerate(range(0, num_experts, 2)):
            expert_map[expert_id] = i

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_size,
        num_experts=num_experts,
        expert_map=expert_map,
        pad_sorted_ids=pad_sorted_ids,
        ignore_invalid_experts=use_expert_map,
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
            expert_map=expert_map,
            pad_sorted_ids=pad_sorted_ids,
        )
    )

    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)

    # Only the valid prefix is comparable: the 128-expert path pads the tail
    # of expert_ids with 0 instead of -1.
    num_valid_blocks = int(actual_num_tokens.item()) // block_size
    torch.testing.assert_close(
        actual_expert_ids[:num_valid_blocks],
        golden_expert_ids[:num_valid_blocks],
        atol=0,
        rtol=0,
    )
    tail = actual_expert_ids[num_valid_blocks:]
    if tail.numel() > 0:
        assert bool(((tail == 0) | (tail == -1)).all()), (
            "invalid tail of expert_ids must hold a padding marker (0 or -1)"
        )

    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )

    assert actual_num_tokens.item() % block_size == 0
    if use_expert_map:
        # Even global experts are local (expert_map != -1), odd ones dropped.
        num_valid_entries = int((topk_ids % 2 == 0).sum())
    else:
        num_valid_entries = m * topk
    valid_tokens = actual_sorted_ids[actual_sorted_ids < m * topk]
    assert len(valid_tokens) == num_valid_entries, (
        f"Should have exactly {num_valid_entries} valid tokens, got {len(valid_tokens)}"
    )
    assert (actual_expert_ids[:num_valid_blocks] < num_experts).all()


@pytest.mark.parametrize("num_experts", [32, 64])
@pytest.mark.parametrize("m,topk", [(341, 3), (512, 2)])
def test_moe_align_block_size_small_batch_dispatch_boundary(
    num_experts: int, m: int, topk: int
):
    """Cross the small-batch dispatch boundary at numel == 1024.

    numel = m * topk = 1023 takes the single-block small-batch kernel,
    numel = 1024 fails `topk_ids.numel() < 1024` and takes the generic
    two-kernel path. Both must match the golden reference on either side.
    """
    assert m * topk in (1023, 1024)
    block_size = 64

    topk_ids = torch.zeros((m, topk), device="cuda", dtype=torch.int32)
    for i in range(m):
        experts = torch.randperm(num_experts, device="cuda")[:topk]
        topk_ids[i] = experts.to(torch.int32)

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
        )
    )

    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)
    torch.testing.assert_close(actual_expert_ids, golden_expert_ids, atol=0, rtol=0)
    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )
    assert actual_num_tokens.item() % block_size == 0
    valid_tokens = actual_sorted_ids[actual_sorted_ids < m * topk]
    assert len(valid_tokens) == m * topk


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_experts", [32, 256])
def test_moe_align_block_size_dtype(dtype: torch.dtype, num_experts: int):
    """Integral topk_ids dtypes other than int32 must behave identically.

    num_experts=32 (numel < 1024) covers the small-batch kernel, 256 covers
    the generic two-kernel path.
    """
    m, topk, block_size = 64, 4, 64
    topk_ids = torch.zeros((m, topk), device="cuda", dtype=dtype)
    for i in range(m):
        experts = torch.randperm(num_experts, device="cuda")[:topk]
        topk_ids[i] = experts.to(dtype)

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
        )
    )

    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)
    torch.testing.assert_close(actual_expert_ids, golden_expert_ids, atol=0, rtol=0)
    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )


@pytest.mark.parametrize("block_size", [32, 64])
@pytest.mark.parametrize("num_experts", [32, 256])
def test_moe_align_block_size_drops_invalid_experts(
    num_experts: int, block_size: int
):
    """Out-of-range and negative expert ids are dropped everywhere.

    get_local_expert_id() returns -1 for ids outside [0, num_experts), so
    those entries must not be counted, sorted, or reflected in
    num_tokens_post_pad. num_experts=32 exercises the small-batch kernel,
    256 the generic path.
    """
    m, topk = 64, 4
    topk_ids = torch.randint(
        0, num_experts, (m, topk), device="cuda", dtype=torch.int32
    )
    flat = topk_ids.view(-1)
    flat[0] = num_experts  # just out of range
    flat[1] = num_experts + 7  # far out of range
    flat[2] = -1  # negative
    num_valid = int(((topk_ids >= 0) & (topk_ids < num_experts)).sum())
    assert num_valid < m * topk

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
        )
    )

    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)
    torch.testing.assert_close(actual_expert_ids, golden_expert_ids, atol=0, rtol=0)
    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )

    assert actual_num_tokens.item() % block_size == 0
    assert actual_num_tokens.item() >= num_valid
    valid_tokens = actual_sorted_ids[actual_sorted_ids < m * topk]
    assert len(valid_tokens) == num_valid, (
        f"Invalid expert ids must be dropped: expected {num_valid} "
        f"valid tokens, got {len(valid_tokens)}"
    )


@pytest.mark.parametrize("num_experts", [32, 256])
def test_moe_align_block_size_all_experts_invalid(num_experts: int):
    """Degenerate case: every topk id invalid -> zero tiles, no valid tokens."""
    m, topk, block_size = 16, 2, 64
    topk_ids = torch.full((m, topk), -1, device="cuda", dtype=torch.int32)

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )

    assert actual_num_tokens.item() == 0
    assert bool((actual_expert_ids == -1).all())
    assert bool((actual_sorted_ids == m * topk).all())


@pytest.mark.parametrize("block_size", [64])
@pytest.mark.parametrize("num_experts", [128, 256])
@pytest.mark.parametrize("m,topk", [(8192, 32), (16384, 16)])
def test_moe_align_block_size_wide_path(
    num_experts: int, m: int, topk: int, block_size: int
):
    """numel > MCOP_ALIGN_WIDE_MIN (65536 default) takes the wide path:
    multi-block count+fill kernel, single-block scan kernel, then the
    scatter kernel. num_experts=128 here exceeds the E128_MAX cap and also
    lands on this path. The scatter kernel fills the expert_ids tail with
    -1, so full arrays are comparable against golden.
    """
    assert m * topk > 65536
    topk_ids = torch.zeros((m, topk), device="cuda", dtype=torch.int32)
    for i in range(m):
        experts = torch.randperm(num_experts, device="cuda")[:topk]
        topk_ids[i] = experts

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
        )
    )

    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)
    torch.testing.assert_close(actual_expert_ids, golden_expert_ids, atol=0, rtol=0)
    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )
    valid_tokens = actual_sorted_ids[actual_sorted_ids < m * topk]
    assert len(valid_tokens) == m * topk


@pytest.mark.parametrize("block_size", [64])
@pytest.mark.parametrize("num_experts", [960, 992])
@pytest.mark.parametrize("m,topk", [(8192, 32), (16384, 8)])
def test_moe_align_block_size_wide_expert_cap(
    num_experts: int, m: int, topk: int, block_size: int
):
    """numel > 65536 with num_experts near the operator's domain cap: the
    entry check rejects padded_num_experts >= 1024 (so E <= 992), and the
    wide path's single-block scan still covers one thread per expert at
    that width. These cases take the wide path and must match golden."""
    assert m * topk > 65536
    topk_ids = torch.zeros((m, topk), device="cuda", dtype=torch.int32)
    for i in range(m):
        experts = torch.randperm(num_experts, device="cuda")[:topk]
        topk_ids[i] = experts

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
        )
    )

    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)
    torch.testing.assert_close(actual_expert_ids, golden_expert_ids, atol=0, rtol=0)
    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )


@pytest.mark.parametrize("num_experts", [993, 1024, 2048])
def test_moe_align_block_size_expert_cap_rejects(num_experts: int):
    """padded_num_experts >= 1024 is outside the operator's input domain
    and must be rejected at the entry check."""
    topk_ids = torch.zeros((1024, 8), device="cuda", dtype=torch.int32)
    topk_ids.random_(0, num_experts)
    with pytest.raises(RuntimeError, match="padded_num_experts"):
        moe_align_block_size(
            topk_ids=topk_ids, block_size=64, num_experts=num_experts
        )


@pytest.mark.parametrize("num_experts", [72, 96, 120])
@pytest.mark.parametrize("m,topk", [(16, 2), (100, 8)])
@pytest.mark.parametrize("block_size", [64])
def test_moe_align_block_size_small_batch_probe_window(
    num_experts: int, m: int, topk: int, block_size: int
):
    """E in (64, 127] with numel < 1024: the dispatch probes the device's
    shared-memory budget (the small-batch counting table costs
    4*(E+1)^2 bytes) and takes the small-batch kernel when it fits, the
    generic path otherwise. Both match golden exactly on any device, so
    this test is path-agnostic by construction."""
    assert m * topk < 1024
    topk_ids = torch.zeros((m, topk), device="cuda", dtype=torch.int32)
    for i in range(m):
        experts = torch.randperm(num_experts, device="cuda")[:topk]
        topk_ids[i] = experts.to(torch.int32)

    actual_sorted_ids, actual_expert_ids, actual_num_tokens = moe_align_block_size(
        topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
    )
    golden_sorted_ids, golden_expert_ids, golden_num_tokens = (
        torch_moe_align_block_size(
            topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
        )
    )

    torch.testing.assert_close(actual_num_tokens, golden_num_tokens, atol=0, rtol=0)
    torch.testing.assert_close(actual_expert_ids, golden_expert_ids, atol=0, rtol=0)
    _verify_expert_level_sorting(
        actual_sorted_ids,
        golden_sorted_ids,
        actual_expert_ids,
        block_size,
        actual_num_tokens.item(),
        m * topk,
    )
    valid_tokens = actual_sorted_ids[actual_sorted_ids < m * topk]
    assert len(valid_tokens) == m * topk


@pytest.mark.parametrize("num_experts", [128, 256])
def test_moe_align_block_size_metadata_deterministic(num_experts: int):
    """Expert-level metadata must be reproducible on every dispatch path.

    The intra-segment order of sorted_token_ids depends on atomic ordering
    and may differ between runs, but num_tokens_post_pad, expert_ids and
    the expert-level grouping of sorted_token_ids must not. num_experts=128
    covers the dedicated 128-expert kernel, 256 the generic two-kernel path
    (the small-batch path is already covered by
    test_moe_align_block_size_deterministic).
    """
    m, topk, block_size = 256, 2, 64
    torch.manual_seed(42)
    topk_ids = torch.randint(
        0, num_experts, (m, topk), device="cuda", dtype=torch.int32
    )

    results = []
    for _ in range(5):
        sorted_ids, expert_ids, num_tokens = moe_align_block_size(
            topk_ids=topk_ids, block_size=block_size, num_experts=num_experts
        )
        results.append((sorted_ids.clone(), expert_ids.clone(), num_tokens.clone()))

    for i in range(1, len(results)):
        assert torch.equal(results[0][2], results[i][2]), (
            "num_tokens should be deterministic"
        )
        assert torch.equal(results[0][1], results[i][1]), (
            "expert_ids should be deterministic"
        )
        _verify_expert_level_sorting(
            results[i][0],
            results[0][0],
            results[0][1],
            block_size,
            results[0][2].item(),
            m * topk,
        )


# ---------------------------------------------------------------------------
# Direct-run report: per-shape precision and bandwidth over the full grid
# (python test_moe_align_block_size.py [out.csv]). The pytest cases above
# stay the correctness gate; this main() adds a one-command receipt.
# ---------------------------------------------------------------------------
_NUM_TOKENS = [1, 3, 33, 256, 341, 1024, 2256, 4096, 16384, 65536, 131072]
_TOP_KS = [1, 2, 4, 6, 8, 16, 32]
_NUM_EXPERTS = [16, 32, 64, 96, 128, 160, 256, 257, 384]
_BLOCK_SIZES = [16, 32, 64, 128]
_PADS = [0, 1]


def _bench_dispatch_path(numel, num_experts):
    if numel < 1024 and num_experts <= 64:
        return "small"
    if num_experts == 128 and numel <= 16384:
        return "e128"
    if numel > 65536:
        return "wide"
    return "generic"


def _run_report(out_csv, combos=None):
    import time

    op = torch.ops._moe_C.moe_align_block_size
    if combos is None:
        combos = [(m, k, E, bs, p) for m in _NUM_TOKENS for k in _TOP_KS
                  for E in _NUM_EXPERTS for bs in _BLOCK_SIZES
                  for p in _PADS if k <= E]
    rows = []
    t0 = time.time()
    for i, (m, k, E, bs, p) in enumerate(combos):
        numel = m * k
        topk_ids = torch.argsort(torch.rand(m, E, device="cuda"), dim=1)[
            :, :k].to(torch.int32)

        # precision via the golden reference (same standard as the tests)
        actual = moe_align_block_size(
            topk_ids=topk_ids, block_size=bs, num_experts=E,
            pad_sorted_ids=bool(p))
        golden = torch_moe_align_block_size(
            topk_ids=topk_ids, block_size=bs, num_experts=E,
            pad_sorted_ids=bool(p))
        prec = 1.0
        try:
            torch.testing.assert_close(actual[2], golden[2], atol=0, rtol=0)
            torch.testing.assert_close(actual[1], golden[1], atol=0, rtol=0)
            _verify_expert_level_sorting(
                actual[0], golden[0], actual[1], bs,
                actual[2].item(), numel)
        except AssertionError:
            prec = 0.0

        # bandwidth: raw op on preallocated buffers, event-timed burst
        mp = numel + E * (bs - 1)
        if p:
            mp = (mp + bs - 1) // bs * bs
        if numel < E:
            mp = min(numel * bs, mp)
        s = torch.empty(mp, dtype=torch.int32, device="cuda")
        ei = torch.empty((mp + bs - 1) // bs, dtype=torch.int32,
                         device="cuda")
        n = torch.empty(1, dtype=torch.int32, device="cuda")
        for _ in range(5):
            op(topk_ids, E, bs, s, ei, n, None)
        torch.cuda.synchronize()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True)
        st.record()
        for _ in range(100):
            op(topk_ids, E, bs, s, ei, n, None)
        en.record()
        torch.cuda.synchronize()
        us = st.elapsed_time(en) * 1e3 / 100
        mb = (2 * numel * 4 + mp * 4 + numel * 4 + 2 * (mp // bs) * 4
              + 2 * (E + 1) * 4) / 1e6

        tag = m if m < 1024 else f"{m // 1024}k"
        case = f"t{tag}_k{k}_e{E}_bs{bs}_p{p}"
        rows.append((case, _bench_dispatch_path(numel, E),
                     f"{prec:.6f}", f"{us:.2f}", f"{mb / us * 1e3:.2f}"))
        print(f"[{i + 1}/{len(combos)}] {case:<30} {rows[-1][1]:<8} "
              f"prec={rows[-1][2]} us={rows[-1][3]:>8} "
              f"GBps={rows[-1][4]:>7}", flush=True)

    if out_csv:
        import csv
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "path", "precision", "us", "GBps"])
            w.writerows(rows)
    bad = [r for r in rows if float(r[2]) < 1.0]
    print(f"\n{len(rows)} shapes in {time.time() - t0:.0f}s, "
          f"precision < 1: {len(bad)}")
    for r in bad[:10]:
        print(f"  FAIL {r[0]}")
    for path in ("small", "e128", "wide", "generic"):
        v = sorted(float(r[4]) for r in rows if r[1] == path)
        if v:
            print(f"{path:<8} n={len(v):>4}  GB/s p10={v[len(v) // 10]:>6.0f}"
                  f"  median={v[len(v) // 2]:>6.0f}  max={v[-1]:>6.0f}")
    if bad:
        raise SystemExit(1)


# 全网格:      python test_moe_align_block_size.py [out.csv]
# 单个 shape:  python test_moe_align_block_size.py <m> <k> <E> <bs> <p>
#              例: python test_moe_align_block_size.py 65536 8 256 64 0
if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if args and args[0].isdigit():
        m, k, E, bs, p = (int(x) for x in args[:5])
        _run_report(None, combos=[(m, k, E, bs, p)])
    else:
        _run_report(args[0] if args else None)


# ============================================================
# vLLM 0.34: topk_ids must be contiguous. The host check must fire
# before any launch.
# ============================================================
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moe_align_block_size_rejects_non_contiguous_topk_ids():
    device = "cuda"
    num_tokens, num_experts, block_size = 4, 32, 8
    base = torch.zeros(num_tokens, num_experts * 2, dtype=torch.int32,
                       device=device)
    topk_ids = base[:, ::2]  # row stride 2 * num_experts
    assert not topk_ids.is_contiguous()
    sorted_token_ids = torch.empty(num_tokens * 4, dtype=torch.int32,
                                   device=device)
    expert_ids = torch.empty(num_tokens * 4 // block_size, dtype=torch.int32,
                             device=device)
    num_tokens_post_pad = torch.empty(1, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="contiguous"):
        torch.ops._moe_C.moe_align_block_size(
            topk_ids, num_experts, block_size, sorted_token_ids, expert_ids,
            num_tokens_post_pad, None, None)
