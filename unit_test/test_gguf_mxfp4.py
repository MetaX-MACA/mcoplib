import pytest
import torch

import mcoplib._C  # noqa: F401 - registers torch.ops._C GGUF operators

GGML_TYPE_MXFP4 = 39
QK_MXFP4 = 32
MOE_BLOCK_SIZE_MXFP4 = 16
KVALUES_MXFP4 = torch.tensor(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=torch.float32,
)


def e8m0_to_fp32_cpu(e_u8: torch.Tensor) -> torch.Tensor:
    e_i32 = e_u8.to(torch.int32)
    bits = torch.where(
        e_i32 == 0,
        torch.full_like(e_i32, 0x00400000),
        e_i32 << 23,
    )
    return bits.view(torch.float32)


def pack_mxfp4_blocks(rows: int, cols: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    assert cols % QK_MXFP4 == 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    nblk = cols // QK_MXFP4
    e = torch.randint(120, 132, (rows, nblk, 1), generator=g, dtype=torch.uint8)
    lo = torch.randint(0, 16, (rows, nblk, 16), generator=g, dtype=torch.uint8)
    hi = torch.randint(0, 16, (rows, nblk, 16), generator=g, dtype=torch.uint8)
    qs = lo | (hi << 4)
    raw = torch.cat([e, qs], dim=-1).contiguous().view(rows, nblk * 17)

    d = e8m0_to_fp32_cpu(e.squeeze(-1)) * 0.5
    vals_lo = KVALUES_MXFP4[lo.to(torch.long)] * d.unsqueeze(-1)
    vals_hi = KVALUES_MXFP4[hi.to(torch.long)] * d.unsqueeze(-1)
    ref = torch.cat([vals_lo, vals_hi], dim=-1).reshape(rows, cols)
    return raw, ref


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(19, 64), (64, 3072), (65, 3104)])
def test_ggml_dequantize_mxfp4(dtype: torch.dtype, shape: tuple[int, int]) -> None:
    rows, cols = shape
    w_raw, w_ref = pack_mxfp4_blocks(rows, cols, seed=42)
    w_dev = w_raw.cuda()
    got = torch.ops._C.ggml_dequantize(w_dev, GGML_TYPE_MXFP4, rows, cols, dtype)
    torch.testing.assert_close(got.cpu(), w_ref.to(dtype), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 5, 16, 33])
@pytest.mark.parametrize("cols", [1024, 3072, 3104])
def test_ggml_mul_mat_mxfp4(dtype: torch.dtype, batch: int, cols: int) -> None:
    rows = 131
    w_raw, w_ref = pack_mxfp4_blocks(rows, cols, seed=7)
    g = torch.Generator(device="cpu").manual_seed(11 + batch)
    x = (torch.randn((batch, cols), generator=g, dtype=torch.float32) * 0.25).to(dtype)

    w_dev = w_raw.cuda()
    x_dev = x.cuda()
    ref = (x.to(torch.float32) @ w_ref.t()).to(dtype)

    if batch <= 8:
        got_vec = torch.ops._C.ggml_mul_mat_vec_a8(w_dev, x_dev, GGML_TYPE_MXFP4, rows)
        torch.testing.assert_close(got_vec.cpu(), ref, rtol=2e-2, atol=5e-2)

    got_mat = torch.ops._C.ggml_mul_mat_a8(w_dev, x_dev, GGML_TYPE_MXFP4, rows)
    torch.testing.assert_close(got_mat.cpu(), ref, rtol=2e-2, atol=5e-2)


def test_ggml_moe_vec_mxfp4() -> None:
    assert torch.ops._C.ggml_moe_get_block_size(GGML_TYPE_MXFP4) == MOE_BLOCK_SIZE_MXFP4
    num_experts, rows, cols, tokens, top_k = 4, 128, 3104, 9, 2
    experts_raw, experts_ref = zip(
        *(pack_mxfp4_blocks(rows, cols, seed=100 + e) for e in range(num_experts))
    )
    w_dev = torch.stack(list(experts_raw), dim=0).cuda()
    g = torch.Generator(device="cpu").manual_seed(29)
    x = (torch.randn((tokens, cols), generator=g, dtype=torch.float32) * 0.2).to(torch.float16)

    topk_ids = torch.tensor(
        [[0, 2], [1, 3], [2, 0], [3, 1], [0, 1], [2, 3], [1, 0], [3, 2], [0, -1]],
        dtype=torch.int32,
        device="cuda",
    )
    got_vec = torch.ops._C.ggml_moe_a8_vec(
        x.cuda(), w_dev, topk_ids.view(-1), top_k, GGML_TYPE_MXFP4, rows, tokens
    ).cpu()

    flat_ids = topk_ids.cpu().view(-1).tolist()
    for slot, eid in enumerate(flat_ids):
        if eid < 0:
            assert torch.count_nonzero(got_vec[slot]).item() == 0
            continue
        ref = (x[slot // top_k].to(torch.float32) @ experts_ref[eid].t()).to(torch.float16)
        torch.testing.assert_close(got_vec[slot], ref, rtol=2e-2, atol=5e-2)


def test_ggml_moe_mma_mxfp4() -> None:
    num_experts, rows, cols, tokens, top_k = 3, 128, 3104, 6, 2
    experts_raw, experts_ref = zip(
        *(pack_mxfp4_blocks(rows, cols, seed=200 + e) for e in range(num_experts))
    )
    w_dev = torch.stack(list(experts_raw), dim=0).cuda()
    g = torch.Generator(device="cpu").manual_seed(41)
    x = (torch.randn((tokens, cols), generator=g, dtype=torch.float32) * 0.2).to(torch.float16)

    # Expert 0 gets slots [0, 3, 8], Expert 1 gets [1, 4, 6, 10], Expert 2 gets [2, 5, 7, 9, 11]
    pad = tokens * top_k
    sorted_slots = [
        0, 3, 8] + [pad] * 13 + [
        1, 4, 6, 10] + [pad] * 12 + [
        2, 5, 7, 9, 11] + [pad] * 11
    expert_ids = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    sorted_token_ids = torch.tensor(sorted_slots, dtype=torch.int32, device="cuda")
    num_post_padded = torch.tensor([len(sorted_slots)], dtype=torch.int32, device="cuda")

    got = torch.ops._C.ggml_moe_a8(
        x.cuda(), w_dev, sorted_token_ids, expert_ids, num_post_padded,
        GGML_TYPE_MXFP4, rows, top_k, tokens,
    ).cpu()

    slot_to_expert = {0: 0, 3: 0, 8: 0, 1: 1, 4: 1, 6: 1, 10: 1, 2: 2, 5: 2, 7: 2, 9: 2, 11: 2}
    for slot, eid in slot_to_expert.items():
        ref = (x[slot // top_k].to(torch.float32) @ experts_ref[eid].t()).to(torch.float16)
        torch.testing.assert_close(got[slot], ref, rtol=2e-2, atol=5e-2)


if __name__ == "__main__":
    test_ggml_dequantize_mxfp4(torch.float16, (65, 3104))
    test_ggml_mul_mat_mxfp4(torch.float16, 1, 3104)
    test_ggml_mul_mat_mxfp4(torch.float16, 33, 3104)
    test_ggml_mul_mat_mxfp4(torch.bfloat16, 33, 3072)
    test_ggml_moe_vec_mxfp4()
    test_ggml_moe_mma_mxfp4()
    print("All GGUF MXFP4 tests passed.")
