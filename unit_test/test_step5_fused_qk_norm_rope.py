# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.step5_fused_qk_norm_rope.

Op:
  step5_fused_qk_norm_rope(qkv, q_weight, k_weight, cos, sin, positions,
                           num_q_heads, num_kv_heads, head_dim,
                           rotary_pairs, eps, norm_weight_bias,
                           q_out=None, k_out=None, v_out=None)
    -> (q_out, k_out, v_out)
  qkv [T, q_width + 2*kv_width] bf16. Out-of-place: RMSNorm(Q/K) with
  weight+bias, partial NeoX RoPE on the first 2*rotary_pairs dims,
  V copied verbatim. Returns fresh bf16 tensors when outputs omitted.

Coverage: 10+ cases spanning typical LLM attention shapes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401


def _op():
    return torch.ops._C.step5_fused_qk_norm_rope


def make_cos_sin(max_pos, rotary_pairs, dtype, device):
    base = 10000.0
    inv_freq = 1.0 / (base ** (
        torch.arange(0, 2 * rotary_pairs, 2, dtype=torch.float32, device=device)
        / (2 * rotary_pairs)))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return (freqs.cos().to(dtype).contiguous(),
            freqs.sin().to(dtype).contiguous())


def reference(qkv, qw, kw, cos, sin, pos, hq, hkv, hd, rp, eps, bias):
    tokens = qkv.shape[0]
    q_width = hq * hd
    kv_width = hkv * hd

    def norm_rope(x, w, c, s):
        x32 = x.to(torch.float32)
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
        y32 = x32 * inv_rms * (w.to(torch.float32) + bias)
        y = y32.to(torch.bfloat16).to(torch.float32)
        if rp == 0:
            return y.to(torch.bfloat16)
        p = pos.reshape(-1).to(torch.int64)
        cv = c.index_select(0, p).to(torch.float32).unsqueeze(1)
        sv = s.index_select(0, p).to(torch.float32).unsqueeze(1)
        y0, y1 = y[..., :rp], y[..., rp:2 * rp]
        tail = y[..., 2 * rp:]
        return torch.cat(((y0 * cv - y1 * sv).to(torch.bfloat16),
                          (y0 * sv + y1 * cv).to(torch.bfloat16),
                          tail.to(torch.bfloat16)), dim=-1)

    q = norm_rope(
        qkv[:, :q_width].reshape(tokens, hq, hd), qw, cos, sin
    ).reshape(tokens, q_width)
    k = norm_rope(
        qkv[:, q_width:q_width + kv_width].reshape(tokens, hkv, hd),
        kw, cos, sin).reshape(tokens, kv_width)
    v = qkv[:, q_width + kv_width:q_width + 2 * kv_width].reshape(
        tokens, kv_width)
    return q, k, v


# (T, hq, hkv, head_dim, rotary_pairs) - typical LLM attention shapes
CASES = [
    (1, 32, 8, 128, 32),
    (128, 32, 8, 128, 32),
    (1024, 32, 8, 128, 32),
    (4096, 32, 8, 128, 32),
    (128, 40, 40, 128, 32),    # GPT-OSS MHA
    (1024, 40, 40, 128, 32),
    (128, 32, 8, 64, 32),      # head_dim 64
    (128, 32, 8, 128, 64),     # wider rope
    (128, 32, 8, 128, 0),      # no rope (pure norm)
    (4096, 64, 8, 128, 32),    # Llama-70B
    (128, 16, 4, 256, 32),     # head_dim 256
]


@pytest.mark.parametrize("T,hq,hkv,hd,rp", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_step5_fused_qk_norm_rope(T, hq, hkv, hd, rp):
    device = "cuda"
    eps = 1e-5
    bias = 1.0
    max_pos = 4096
    q_width = hq * hd
    kv_width = hkv * hd

    torch.manual_seed(42 + T + hq)
    qkv = torch.randn(
        T, q_width + 2 * kv_width, dtype=torch.bfloat16, device=device)
    qw = torch.randn(hd, dtype=torch.float32, device=device)
    kw = torch.randn(hd, dtype=torch.float32, device=device)
    cos, sin = make_cos_sin(max_pos, rp, torch.bfloat16, device)
    pos = torch.randint(0, max_pos, (T,), dtype=torch.int64, device=device)

    q, k, v = _op()(qkv, qw, kw, cos, sin, pos,
                    hq, hkv, hd, rp, eps, bias)
    torch.cuda.synchronize(device)

    rq, rk, rv = reference(qkv, qw, kw, cos, sin, pos,
                           hq, hkv, hd, rp, eps, bias)

    assert q.shape == (T, q_width) and k.shape == (T, kv_width)
    assert v.shape == (T, kv_width)
    assert q.dtype == torch.bfloat16

    q_cos = torch.nn.functional.cosine_similarity(
        q.float().flatten().unsqueeze(0),
        rq.float().flatten().unsqueeze(0)).item()
    k_cos = torch.nn.functional.cosine_similarity(
        k.float().flatten().unsqueeze(0),
        rk.float().flatten().unsqueeze(0)).item()
    assert q_cos >= 0.9999, f"q cos={q_cos}"
    assert k_cos >= 0.9999, f"k cos={k_cos}"
    assert torch.equal(v, rv), "V is not a verbatim copy"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_step5_fused_qk_norm_rope_prealloc():
    """Pre-allocated outputs must be written in place and returned."""
    device = "cuda"
    T, hq, hkv, hd, rp = 64, 8, 2, 128, 32
    q_width, kv_width = hq * hd, hkv * hd
    qkv = torch.randn(
        T, q_width + 2 * kv_width, dtype=torch.bfloat16, device=device)
    qw = torch.randn(hd, dtype=torch.float32, device=device)
    kw = torch.randn(hd, dtype=torch.float32, device=device)
    cos, sin = make_cos_sin(64, rp, torch.bfloat16, device)
    pos = torch.zeros(T, dtype=torch.int64, device=device)

    q_out = torch.full((T, q_width), float("nan"),
                       dtype=torch.bfloat16, device=device)
    k_out = torch.full((T, kv_width), float("nan"),
                       dtype=torch.bfloat16, device=device)
    v_out = torch.full((T, kv_width), float("nan"),
                       dtype=torch.bfloat16, device=device)

    q, k, v = _op()(qkv, qw, kw, cos, sin, pos,
                    hq, hkv, hd, rp, 1e-5, 1.0,
                    q_out, k_out, v_out)
    torch.cuda.synchronize(device)
    assert q.data_ptr() == q_out.data_ptr()
    assert k.data_ptr() == k_out.data_ptr()
    assert v.data_ptr() == v_out.data_ptr()
    assert not torch.isnan(q.float()).any()
    assert not torch.isnan(k.float()).any()
    assert not torch.isnan(v.float()).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_step5_fused_qk_norm_rope_qkv_untouched():
    """The input qkv must not be mutated."""
    device = "cuda"
    T, hq, hkv, hd, rp = 32, 8, 2, 128, 32
    q_width, kv_width = hq * hd, hkv * hd
    qkv = torch.randn(
        T, q_width + 2 * kv_width, dtype=torch.bfloat16, device=device)
    before = qkv.clone()
    qw = torch.randn(hd, dtype=torch.float32, device=device)
    kw = torch.randn(hd, dtype=torch.float32, device=device)
    cos, sin = make_cos_sin(64, rp, torch.bfloat16, device)
    pos = torch.zeros(T, dtype=torch.int64, device=device)
    _op()(qkv, qw, kw, cos, sin, pos, hq, hkv, hd, rp, 1e-5, 1.0)
    torch.cuda.synchronize(device)
    assert torch.equal(qkv, before), "qkv was mutated"
