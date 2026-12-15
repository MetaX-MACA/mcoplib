# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.fused_qk_norm_rope.

Op:
  fused_qk_norm_rope(qkv, num_heads_q, num_heads_k, num_heads_v, head_dim,
                     eps, q_weight, k_weight, cos_sin_cache, is_neox,
                     position_ids)
  qkv [T, (hq+hk+hv)*head_dim] bf16/fp16, in-place per-head RMSNorm(Q/K)
  + NeoX/GPT-J RoPE on Q/K (V untouched). head_dim in {64, 128, 256}.

Coverage: typical LLM attention shapes across {T, GQA ratio, head_dim
{64,128,256}, rotary_dim, NeoX/GPT-J, bf16/fp16}; the vLLM
test_qk_norm_rope_fusion matrix (16 Q / 4 KV heads, head_dim 128, T=5,
eps in {1e-5,1e-6}); target/draft attention geometries; fp32 cos/sin caches;
and every forced_token_heads_per_warp variant (base + multi-head-per-warp
kernels).
"""

import pytest
import torch

import mcoplib._C  # noqa: F401


def _op():
    return torch.ops._C.fused_qk_norm_rope


def make_cos_sin_cache(max_pos, rotary_dim, dtype, device):
    base = 10000.0
    inv_freq = 1.0 / (base ** (
        torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).contiguous()


def reference(qkv, hq, hk, hv, head_dim, eps, qw, kw, cos_sin, neox, pos):
    T = qkv.shape[0]
    total = hq + hk + hv
    x = qkv.view(T, total, head_dim).float()

    def norm(h, w):
        rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        return h * rms * w.float()

    q = norm(x[:, :hq], qw)
    k = norm(x[:, hq:hq + hk], kw)

    rotary_dim = cos_sin.shape[-1]
    half = rotary_dim // 2

    def rope(h, interleave):
        cs = cos_sin[pos.to(torch.int64)].float()
        cos = cs[:, :half].unsqueeze(1)
        sin = cs[:, half:].unsqueeze(1)
        if interleave:
            h0 = h[..., 0:rotary_dim:2]
            h1 = h[..., 1:rotary_dim:2]
            y0 = h0 * cos - h1 * sin
            y1 = h0 * sin + h1 * cos
            out = h.clone()
            out[..., 0:rotary_dim:2] = y0
            out[..., 1:rotary_dim:2] = y1
            return out
        else:
            h0 = h[..., :half]
            h1 = h[..., half:rotary_dim]
            y0 = h0 * cos - h1 * sin
            y1 = h0 * sin + h1 * cos
            return torch.cat((y0, y1, h[..., rotary_dim:]), dim=-1)

    q = rope(q, not neox)
    k = rope(k, not neox)

    out = x.clone()
    out[:, :hq] = q
    out[:, hq:hq + hk] = k
    return out.view(T, total * head_dim).to(qkv.dtype)


# (T, hq, hkv, head_dim, rotary_dim, neox, dtype) - typical LLM attention
CASES = [
    (1, 32, 8, 128, 64, True, torch.bfloat16),    # Llama-7B decode
    (128, 32, 8, 128, 64, True, torch.bfloat16),  # decode batch
    (1024, 32, 8, 128, 64, True, torch.bfloat16), # mid prefill
    (4096, 32, 8, 128, 64, True, torch.bfloat16), # large prefill
    (128, 40, 40, 128, 64, True, torch.bfloat16), # GPT-OSS MHA
    (1024, 40, 40, 128, 64, True, torch.bfloat16),
    (128, 32, 8, 64, 64, True, torch.bfloat16),   # head_dim 64, full rope
    (128, 32, 8, 128, 128, True, torch.bfloat16), # full-dim rope
    (128, 32, 8, 128, 64, False, torch.bfloat16), # GPT-J interleave
    (1024, 32, 8, 128, 64, False, torch.bfloat16),
    (128, 32, 8, 128, 64, True, torch.float16),   # fp16
    (4096, 64, 8, 128, 64, True, torch.bfloat16), # Llama-70B
    (5, 16, 4, 128, 64, True, torch.bfloat16),    # vLLM fusion-test shape
    (5, 16, 4, 128, 64, False, torch.float16),    # vLLM shape, GPT-J, fp16
    (5, 32, 8, 128, 64, True, torch.bfloat16),    # vLLM target geometry
    (5, 16, 8, 128, 64, True, torch.bfloat16),    # vLLM draft geometry
    (128, 32, 8, 256, 64, True, torch.bfloat16),  # head_dim 256
]


@pytest.mark.parametrize("T,hq,hkv,hd,rot,neox,dtype", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_qk_norm_rope(T, hq, hkv, hd, rot, neox, dtype):
    device = "cuda"
    eps = 1e-6
    max_pos = 4096
    total = hq + 2 * hkv

    torch.manual_seed(42 + T + hq)
    qkv = torch.randn(T, total * hd, dtype=dtype, device=device)
    qw = torch.randn(hd, dtype=dtype, device=device)
    kw = torch.randn(hd, dtype=dtype, device=device)
    cos_sin = make_cos_sin_cache(max_pos, rot, dtype, device)
    pos = torch.randint(0, max_pos, (T,), dtype=torch.int64, device=device)

    ref = reference(qkv.clone(), hq, hkv, hkv, hd, eps, qw, kw, cos_sin,
                    neox, pos)

    _op()(qkv, hq, hkv, hkv, hd, eps, qw, kw, cos_sin, neox, pos)
    torch.cuda.synchronize(device)

    cos = torch.nn.functional.cosine_similarity(
        qkv.float().flatten().unsqueeze(0),
        ref.float().flatten().unsqueeze(0)).item()
    assert cos >= 0.999, f"cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_qk_norm_rope_v_untouched():
    """The V segment must be bit-identical after the op."""
    device = "cuda"
    T, hq, hkv, hd = 64, 8, 2, 128
    total = hq + 2 * hkv
    qkv = torch.randn(T, total * hd, dtype=torch.bfloat16, device=device)
    v_before = qkv[:, (hq + hkv) * hd:].clone()
    qw = torch.randn(hd, dtype=torch.bfloat16, device=device)
    kw = torch.randn(hd, dtype=torch.bfloat16, device=device)
    cos_sin = make_cos_sin_cache(64, 64, torch.bfloat16, device)
    pos = torch.zeros(T, dtype=torch.int64, device=device)
    _op()(qkv, hq, hkv, hkv, hd, 1e-6, qw, kw, cos_sin, True, pos)
    torch.cuda.synchronize(device)
    assert torch.equal(qkv[:, (hq + hkv) * hd:], v_before), "V was modified"


# ---------------------------------------------------------------------------
# vLLM parity: mirrors tests/compile/passes/test_qk_norm_rope_fusion.py.
# That test drives 16 Q / 4 KV heads, head_dim=128, T=5 over
# {eps 1e-5, 1e-6} x {NeoX, GPT-J} x {bf16, fp16}, plus heterogeneous
# target/draft geometries, and compares elementwise against the unfused
# RMSNorm + RoPE reference with dtype-specific tolerances.
# ---------------------------------------------------------------------------

TOLERANCES = {
    torch.float16: (2e-3, 2e-3),
    torch.bfloat16: (1e-2, 1e-2),
}


def run_case(T, hq, hkv, hd, rot, neox, dtype, eps=1e-6, *,
             forced=-1, cache_dtype=None, seed=0, max_pos=4096):
    """Run the op once. Returns (qkv after op, reference, packed width)."""
    device = "cuda"
    total = hq + 2 * hkv
    cache_dtype = dtype if cache_dtype is None else cache_dtype

    torch.manual_seed(seed)
    qkv = torch.randn(T, total * hd, dtype=dtype, device=device)
    qw = torch.randn(hd, dtype=dtype, device=device)
    kw = torch.randn(hd, dtype=dtype, device=device)
    cos_sin = make_cos_sin_cache(max_pos, rot, cache_dtype, device)
    pos = torch.randint(0, max_pos, (T,), dtype=torch.int64, device=device)

    ref = reference(qkv.clone(), hq, hkv, hkv, hd, eps, qw, kw, cos_sin,
                    neox, pos)

    _op()(qkv, hq, hkv, hkv, hd, eps, qw, kw, cos_sin, neox, pos, forced)
    torch.cuda.synchronize(device)
    return qkv, ref, total


def assert_matches_reference(qkv, ref, total, hq, hkv, hd, dtype):
    """Elementwise Q/K check with the vLLM tolerances; V bit-exact."""
    atol, rtol = TOLERANCES[dtype]
    got = qkv.view(qkv.shape[0], total, hd)
    exp = ref.view(ref.shape[0], total, hd)
    torch.testing.assert_close(got[:, :hq + hkv], exp[:, :hq + hkv],
                               atol=atol, rtol=rtol)
    assert torch.equal(got[:, hq + hkv:], exp[:, hq + hkv:]), "V was modified"


@pytest.mark.parametrize("eps", [1e-5, 1e-6])
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_qk_norm_rope_vllm_matrix(eps, neox, dtype):
    """vLLM fusion-test matrix: 16 Q heads, 4 KV heads, head_dim 128, T=5."""
    T, hq, hkv, hd, rot = 5, 16, 4, 128, 64
    qkv, ref, total = run_case(T, hq, hkv, hd, rot, neox, dtype, eps)
    assert_matches_reference(qkv, ref, total, hq, hkv, hd, dtype)


@pytest.mark.parametrize("hq,hkv", [(32, 8), (16, 8)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_qk_norm_rope_target_draft_geometry(hq, hkv):
    """Target (32/8) and draft (16/8) attention geometries from vLLM."""
    T, hd, rot, dtype = 5, 128, 64, torch.bfloat16
    qkv, ref, total = run_case(T, hq, hkv, hd, rot, True, dtype, 1e-6)
    assert_matches_reference(qkv, ref, total, hq, hkv, hd, dtype)


@pytest.mark.parametrize("hd,rot", [(64, 64), (128, 64), (256, 64)])
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("forced", [1, 2, 4, 8])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_qk_norm_rope_forced_token_heads_per_warp(hd, rot, neox, forced):
    """forced=1 hits the base kernel; 2/4/8 hit the multi-heads-per-warp one."""
    T, hq, hkv, dtype = 32, 16, 4, torch.bfloat16
    qkv, ref, total = run_case(T, hq, hkv, hd, rot, neox, dtype, 1e-6,
                               forced=forced, seed=forced)
    assert_matches_reference(qkv, ref, total, hq, hkv, hd, dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_qk_norm_rope_fp32_cos_sin_cache():
    """The cos/sin cache may be fp32 while qkv and weights stay bf16."""
    T, hq, hkv, hd, rot, dtype = 5, 16, 4, 128, 64, torch.bfloat16
    qkv, ref, total = run_case(T, hq, hkv, hd, rot, True, dtype, 1e-5,
                               cache_dtype=torch.float32, seed=7)
    assert_matches_reference(qkv, ref, total, hq, hkv, hd, dtype)
