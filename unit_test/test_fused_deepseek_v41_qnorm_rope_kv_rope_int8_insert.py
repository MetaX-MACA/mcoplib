# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert.

Op:
  fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert(
      q_in, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
      q_head_padded, eps, cache_block_size, apply_q_norm=True) -> Tensor
  q_in [N, H, 512] bf16 -> q_out [N, q_head_padded, 512] (per-head RMSNorm +
  GPT-J-style RoPE on the last 64 dims); kv [N, 512] bf16 quantized to int8
  (32 dims/group, 512 codes + 16 fp32 scales = 576 B/token) into k_cache.
  q_head_padded in {8, 16, 32, 64, 128}.

Coverage: 10+ cases spanning DeepSeek-V4.1 MLA shapes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

HEAD_DIM = 512
ROPE_DIM = 64
CACHE_TOKEN_BYTES = 576  # 512 int8 codes + 16 fp32 group scales


def _op():
    return torch.ops._C.fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert


def make_cos_sin_cache(max_pos, rope_dim, dtype, device):
    base = 10000.0
    inv_freq = 1.0 / (base ** (
        torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).contiguous()


def apply_rope_gptj_last_k(x, positions, cos_sin_cache):
    rope_dim = cos_sin_cache.shape[-1]
    half = rope_dim // 2
    head_dim = x.shape[-1]
    nope_dim = head_dim - rope_dim

    cs = cos_sin_cache[positions.to(torch.int64)].float()
    cos = cs[..., :half]
    sin = cs[..., half:]
    while cos.dim() < x.dim():
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)

    rope = x[..., nope_dim:].float()
    shape = rope.shape
    rope = rope.reshape(*shape[:-1], half, 2)
    even = rope[..., 0]
    odd = rope[..., 1]
    new_even = even * cos - odd * sin
    new_odd = even * sin + odd * cos
    rope_rotated = torch.stack((new_even, new_odd), dim=-1).reshape(shape)

    out = x.clone().float()
    out[..., nope_dim:] = rope_rotated
    return out.to(x.dtype)


def rmsnorm_no_weight(x, eps):
    xf = x.float()
    variance = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(variance + eps)


# (N, H, padded_heads) - DeepSeek-V4.1 MLA shapes
CASES = [
    (1, 16, 32),
    (16, 16, 32),
    (128, 16, 32),
    (1024, 16, 32),
    (4096, 16, 32),
    (8192, 16, 32),
    (128, 8, 8),
    (128, 32, 64),
    (1024, 64, 64),
    (128, 64, 128),
    (128, 16, 16),
]


@pytest.mark.parametrize("N,H,ph", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert(N, H, ph):
    device = "cuda"
    dtype = torch.bfloat16
    eps = 1e-6
    bs = 16
    max_pos = max(4096, N + 16)
    num_blocks = max(1, (N + bs - 1) // bs)

    torch.manual_seed(42 + N + H)
    q = torch.randn(N, H, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(N, HEAD_DIM, dtype=dtype, device=device)
    positions = torch.arange(N, dtype=torch.int64, device=device)
    cos_sin = make_cos_sin_cache(
        max_pos, ROPE_DIM, torch.float32, device)
    k_cache = torch.full(
        (num_blocks, bs * CACHE_TOKEN_BYTES), 0x7F,
        dtype=torch.int8, device=device)
    slot_mapping = torch.arange(N, dtype=torch.int64, device=device)

    q_ref = rmsnorm_no_weight(q.clone(), eps)
    q_ref = apply_rope_gptj_last_k(q_ref, positions, cos_sin).to(dtype)

    q_out = _op()(q, kv, k_cache, slot_mapping, positions, cos_sin,
                  ph, eps, bs, True)
    torch.cuda.synchronize(device)

    assert q_out.shape == (N, ph, HEAD_DIM), q_out.shape
    assert q_out.dtype == dtype

    valid = q_out[:, :H]
    cos = torch.nn.functional.cosine_similarity(
        valid.float().flatten().unsqueeze(0),
        q_ref.float().flatten().unsqueeze(0)).item()
    assert cos >= 0.999, f"q cos={cos}"

    # padded heads must be zero
    pad = q_out[:, H:ph]
    if pad.numel() > 0:
        assert pad.abs().max().item() == 0.0, "padded heads not zero"

    # int8 cache layout (from processDeepseekV4SlotInt8G32):
    #   per block: [cache_block_size tokens x 512 int8 codes]
    #              [cache_block_size tokens x 64 B fp32 scales]
    # i.e. the scale region sits at the END of each block, not interleaved
    # per token. Work in raw bytes: block b spans [b*bs*576, (b+1)*bs*576).
    raw = k_cache.view(-1)
    codes = torch.empty(N, HEAD_DIM, dtype=torch.int8, device=device)
    scales = torch.empty(N, 16, dtype=torch.float32, device=device)
    for t in range(N):
        blk, off = t // bs, t % bs
        base = blk * bs * CACHE_TOKEN_BYTES
        codes[t] = raw[base + off * HEAD_DIM:
                       base + (off + 1) * HEAD_DIM].view(torch.int8)
        scales[t] = raw[base + bs * HEAD_DIM + off * 64:
                        base + bs * HEAD_DIM + (off + 1) * 64].view(
                            torch.float32)
    deq = codes.float() * scales.repeat_interleave(32, dim=-1)
    # NOTE: the KV branch does NOT apply RMSNorm (kernel: "if (!isKV &&
    # APPLY_Q_NORM)") -- only RoPE on the last 64 dims.
    kv_ref = apply_rope_gptj_last_k(kv.clone(), positions, cos_sin).to(dtype)
    kv_cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0),
        kv_ref.float().flatten().unsqueeze(0)).item()
    assert kv_cos >= 0.99, f"kv dequant cos={kv_cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_deepseek_v41_insert_invalid_padded_heads():
    """q_head_padded outside compiled instantiations must raise."""
    device = "cuda"
    q = torch.randn(2, 4, HEAD_DIM, dtype=torch.bfloat16, device=device)
    kv = torch.randn(2, HEAD_DIM, dtype=torch.bfloat16, device=device)
    positions = torch.arange(2, dtype=torch.int64, device=device)
    cos_sin = make_cos_sin_cache(64, ROPE_DIM, torch.float32, device)
    k_cache = torch.full((1, 16 * CACHE_TOKEN_BYTES), 0x7F,
                         dtype=torch.int8, device=device)
    slot_mapping = torch.arange(2, dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError):
        _op()(q, kv, k_cache, slot_mapping, positions, cos_sin,
              24, 1e-6, 16, True)  # 24 not in {8,16,32,64,128}
