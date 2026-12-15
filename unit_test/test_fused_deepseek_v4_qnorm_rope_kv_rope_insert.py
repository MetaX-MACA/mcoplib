# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_insert.

Op:
  fused_deepseek_v4_qnorm_rope_kv_rope_insert(
      q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
      eps, cache_block_size)
  q [N, H, 512] bf16 in-place (per-head RMSNorm + GPT-J-style RoPE on the
  last 64 dims), kv [N, 512] bf16 read-only, k_cache bf16
  [num_blocks, block_stride_elements].

Coverage: 10+ cases spanning DeepSeek-V4 MLA shapes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

HEAD_DIM = 512
ROPE_DIM = 64


def _op():
    return torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_insert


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


# (N, H, block_size) - DeepSeek-V4 MLA shapes; head_dim fixed at 512
CASES = [
    (1, 16, 16),
    (16, 16, 16),
    (128, 16, 16),
    (1024, 16, 16),
    (4096, 16, 16),
    (8192, 16, 16),
    (128, 32, 16),
    (1024, 32, 16),
    (128, 64, 16),
    (1024, 64, 16),
    (128, 128, 16),
]


@pytest.mark.parametrize("N,H,bs", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_deepseek_v4_qnorm_rope_kv_rope_insert(N, H, bs):
    device = "cuda"
    dtype = torch.bfloat16
    eps = 1e-6
    max_pos = max(4096, N + 16)
    num_blocks = max(1, (N + bs - 1) // bs)

    torch.manual_seed(42 + N + H)
    q = torch.randn(N, H, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(N, HEAD_DIM, dtype=dtype, device=device)
    positions = torch.arange(N, dtype=torch.int64, device=device)
    cos_sin = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)
    k_cache = torch.zeros(num_blocks, bs * HEAD_DIM, dtype=dtype, device=device)
    slot_mapping = torch.arange(N, dtype=torch.int64, device=device)

    q_ref = rmsnorm_no_weight(q.clone(), eps)
    q_ref = apply_rope_gptj_last_k(q_ref, positions, cos_sin).to(dtype)

    _op()(q, kv, k_cache, slot_mapping, positions, cos_sin, eps, bs)
    torch.cuda.synchronize(device)

    cos = torch.nn.functional.cosine_similarity(
        q.float().flatten().unsqueeze(0),
        q_ref.float().flatten().unsqueeze(0)).item()
    assert cos >= 0.999, f"q cos={cos}"

    # kv cache: rotated kv written at slot positions
    kv_ref = rmsnorm_no_weight(kv.clone(), eps)
    kv_ref = apply_rope_gptj_last_k(kv_ref, positions, cos_sin).to(dtype)
    flat_cache = k_cache.view(-1, HEAD_DIM)
    cache_cos = torch.nn.functional.cosine_similarity(
        flat_cache[:N].float().flatten().unsqueeze(0),
        kv_ref.float().flatten().unsqueeze(0)).item()
    assert cache_cos >= 0.999, f"cache cos={cache_cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_deepseek_v4_insert_padded_slot():
    """slot_mapping = -1 (padded token) must be skipped in the cache."""
    device = "cuda"
    dtype = torch.bfloat16
    N, H, bs = 8, 4, 16
    eps = 1e-6
    q = torch.randn(N, H, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(N, HEAD_DIM, dtype=dtype, device=device)
    positions = torch.arange(N, dtype=torch.int64, device=device)
    cos_sin = make_cos_sin_cache(64, ROPE_DIM, torch.float32, device)
    k_cache = torch.zeros(1, bs * HEAD_DIM, dtype=dtype, device=device)
    slot_mapping = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1],
                                dtype=torch.int64, device=device)

    _op()(q, kv, k_cache, slot_mapping, positions, cos_sin, eps, bs)
    torch.cuda.synchronize(device)
    flat_cache = k_cache.view(-1, HEAD_DIM)
    assert (flat_cache[4:] == 0).all(), "padded slots were written"
