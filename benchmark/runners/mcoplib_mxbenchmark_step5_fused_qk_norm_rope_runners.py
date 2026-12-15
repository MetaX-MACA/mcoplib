# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.step5_fused_qk_norm_rope.

Op signature:
  step5_fused_qk_norm_rope(qkv, q_weight, k_weight, cos, sin, positions,
                           num_q_heads, num_kv_heads, head_dim,
                           rotary_pairs, eps, norm_weight_bias,
                           q_out=None, k_out=None, v_out=None)
    -> (q_out, k_out, v_out)
  qkv [T, q_width + 2*kv_width] bf16 (V copy included).
  Returns fresh bf16 tensors when outputs are omitted.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass


def make_cos_sin(max_pos, rotary_pairs, dtype, device):
    base = 10000.0
    inv_freq = 1.0 / (base ** (
        torch.arange(0, 2 * rotary_pairs, 2, dtype=torch.float32, device=device)
        / (2 * rotary_pairs)))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return (freqs.cos().to(dtype).contiguous(),
            freqs.sin().to(dtype).contiguous())


def reference_step5(qkv, q_weight, k_weight, cos, sin, positions,
                    num_q_heads, num_kv_heads, head_dim, rotary_pairs,
                    eps, norm_weight_bias):
    tokens = qkv.shape[0]
    q_width = num_q_heads * head_dim
    kv_width = num_kv_heads * head_dim

    def norm_rope(x, w, c, s):
        # x: [tokens, heads, head_dim]
        x32 = x.to(torch.float32)
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
        y32 = x32 * inv_rms * (w.to(torch.float32) + norm_weight_bias)
        # round to bf16 before RoPE (kernel contract)
        y = y32.to(torch.bfloat16).to(torch.float32)
        rp = rotary_pairs
        if rp == 0:
            return y.to(torch.bfloat16)
        pos = positions.reshape(-1).to(torch.int64)
        cv = c.index_select(0, pos).to(torch.float32).unsqueeze(1)
        sv = s.index_select(0, pos).to(torch.float32).unsqueeze(1)
        y0, y1 = y[..., :rp], y[..., rp:2 * rp]
        tail = y[..., 2 * rp:]
        return torch.cat(((y0 * cv - y1 * sv).to(torch.bfloat16),
                          (y0 * sv + y1 * cv).to(torch.bfloat16),
                          tail.to(torch.bfloat16)), dim=-1)

    q = norm_rope(
        qkv[:, :q_width].reshape(tokens, num_q_heads, head_dim),
        q_weight, cos, sin).reshape(tokens, q_width)
    k = norm_rope(
        qkv[:, q_width:q_width + kv_width].reshape(tokens, num_kv_heads,
                                                   head_dim),
        k_weight, cos, sin).reshape(tokens, kv_width)
    v = qkv[:, q_width + kv_width:q_width + 2 * kv_width].reshape(
        tokens, kv_width)
    return q, k, v


class Step5_fused_qk_norm_rope_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.num_q_heads = config.get("num_q_heads", 32)
        self.num_kv_heads = config.get("num_kv_heads", 8)
        self.head_dim = config.get("head_dim", 128)
        self.rotary_pairs = config.get("rotary_pairs", 32)
        self.eps = config.get("eps", 1e-5)
        self.norm_weight_bias = config.get("norm_weight_bias", 1.0)
        self.max_pos = config.get("max_pos", 4096)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"T={self.num_tokens} hq={self.num_q_heads} "
            f"hkv={self.num_kv_heads} hd={self.head_dim}")
        total_heads = self.num_q_heads + 2 * self.num_kv_heads
        elems = self.num_tokens * total_heads * self.head_dim
        state.add_element_count(elems)
        state.add_global_memory_reads(elems * 2)
        state.add_global_memory_writes(elems * 2)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        T = self.num_tokens
        q_width = self.num_q_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        qkv = torch.randn(
            T, q_width + 2 * kv_width, dtype=torch.bfloat16, device=dev)
        q_weight = torch.randn(
            self.head_dim, dtype=torch.float32, device=dev)
        k_weight = torch.randn(
            self.head_dim, dtype=torch.float32, device=dev)
        cos, sin = make_cos_sin(
            self.max_pos, self.rotary_pairs, torch.bfloat16, dev)
        positions = torch.randint(
            0, self.max_pos, (T,), dtype=torch.int64, device=dev)
        return qkv, q_weight, k_weight, cos, sin, positions

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            qkv, q_weight, k_weight, cos, sin, positions = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.step5_fused_qk_norm_rope,
            qkv, q_weight, k_weight, cos, sin, positions,
            self.num_q_heads, self.num_kv_heads, self.head_dim,
            self.rotary_pairs, self.eps, self.norm_weight_bias)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        self.num_tokens = 128
        try:
            qkv, q_weight, k_weight, cos, sin, positions = self._prepare(dev)
            q, k, v = torch.ops._C.step5_fused_qk_norm_rope(
                qkv, q_weight, k_weight, cos, sin, positions,
                self.num_q_heads, self.num_kv_heads, self.head_dim,
                self.rotary_pairs, self.eps, self.norm_weight_bias)
            torch.cuda.synchronize(dev)
            rq, rk, rv = reference_step5(
                qkv, q_weight, k_weight, cos, sin, positions,
                self.num_q_heads, self.num_kv_heads, self.head_dim,
                self.rotary_pairs, self.eps, self.norm_weight_bias)
            q_ok = self.check_diff(q, rq, threshold=0.9999)
            k_ok = self.check_diff(k, rk, threshold=0.9999)
            v_ok = torch.equal(v, rv)
            passed = q_ok[0] and k_ok[0] and v_ok
            diff = max(q_ok[1], k_ok[1])
            return passed, diff
        finally:
            self.num_tokens = saved
