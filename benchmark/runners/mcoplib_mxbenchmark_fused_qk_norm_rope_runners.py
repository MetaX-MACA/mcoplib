# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.fused_qk_norm_rope.

Op signature:
  fused_qk_norm_rope(qkv, num_heads_q, num_heads_k, num_heads_v, head_dim,
                     eps, q_weight, k_weight, cos_sin_cache, is_neox,
                     position_ids)
  qkv [T, (hq+hk+hv)*head_dim] bf16/fp16, in-place per-head RMSNorm(Q/K)
  + RoPE on Q/K (V untouched). head_dim in {64, 128, 256}.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass


def make_cos_sin_cache(max_pos, rotary_dim, dtype, device):
    base = 10000.0
    inv_freq = 1.0 / (base ** (
        torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).contiguous()


def reference_qk_norm_rope(qkv, num_heads_q, num_heads_k, num_heads_v,
                           head_dim, eps, q_weight, k_weight,
                           cos_sin_cache, is_neox, position_ids):
    T = qkv.shape[0]
    total = num_heads_q + num_heads_k + num_heads_v
    x = qkv.view(T, total, head_dim).float()

    q = x[:, :num_heads_q]
    k = x[:, num_heads_q:num_heads_q + num_heads_k]

    def norm(h, w):
        rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        return h * rms * w.float()

    q = norm(q, q_weight)
    k = norm(k, k_weight)

    rotary_dim = cos_sin_cache.shape[-1]
    half = rotary_dim // 2

    def rope(h, interleave):
        cs = cos_sin_cache[position_ids.to(torch.int64)].float()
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

    q = rope(q, not is_neox)
    k = rope(k, not is_neox)

    out = x.clone()
    out[:, :num_heads_q] = q
    out[:, num_heads_q:num_heads_q + num_heads_k] = k
    return out.view(T, total * head_dim).to(qkv.dtype)


class Fused_qk_norm_rope_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.num_heads_q = config.get("num_heads_q", 32)
        self.num_heads_kv = config.get("num_heads_kv", 8)
        self.head_dim = config.get("head_dim", 128)
        self.rotary_dim = config.get("rotary_dim", 64)
        self.eps = config.get("eps", 1e-6)
        self.is_neox = config.get("is_neox", True)
        self.max_pos = config.get("max_pos", 4096)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"T={self.num_tokens} hq={self.num_heads_q} "
            f"hkv={self.num_heads_kv} hd={self.head_dim}")
        total_heads = self.num_heads_q + 2 * self.num_heads_kv
        elems = self.num_tokens * total_heads * self.head_dim
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        state.add_element_count(elems)
        state.add_global_memory_reads(elems * es)
        state.add_global_memory_writes(elems * es)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        T = self.num_tokens
        total_heads = self.num_heads_q + 2 * self.num_heads_kv
        qkv = torch.randn(
            T, total_heads * self.head_dim, dtype=self.dtype, device=dev)
        q_weight = torch.randn(
            self.head_dim, dtype=self.dtype, device=dev)
        k_weight = torch.randn(
            self.head_dim, dtype=self.dtype, device=dev)
        cos_sin = make_cos_sin_cache(
            self.max_pos, self.rotary_dim, self.dtype, dev)
        positions = torch.randint(
            0, self.max_pos, (T,), dtype=torch.int64, device=dev)
        return qkv, q_weight, k_weight, cos_sin, positions

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            qkv, q_weight, k_weight, cos_sin, positions = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.fused_qk_norm_rope,
            qkv, self.num_heads_q, self.num_heads_kv, self.num_heads_kv,
            self.head_dim, self.eps, q_weight, k_weight, cos_sin,
            self.is_neox, positions)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        self.num_tokens = 128
        try:
            qkv, q_weight, k_weight, cos_sin, positions = self._prepare(dev)
            qkv_ref = reference_qk_norm_rope(
                qkv.clone(), self.num_heads_q, self.num_heads_kv,
                self.num_heads_kv, self.head_dim, self.eps,
                q_weight, k_weight, cos_sin, self.is_neox, positions)
            torch.ops._C.fused_qk_norm_rope(
                qkv, self.num_heads_q, self.num_heads_kv, self.num_heads_kv,
                self.head_dim, self.eps, q_weight, k_weight, cos_sin,
                self.is_neox, positions)
            torch.cuda.synchronize(dev)
            return self.check_diff(qkv, qkv_ref, threshold=0.999)
        finally:
            self.num_tokens = saved
