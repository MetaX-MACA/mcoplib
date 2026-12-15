# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_insert.

Op signature:
  fused_deepseek_v4_qnorm_rope_kv_rope_insert(
      q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
      eps, cache_block_size)
  q [N, H, 512] bf16 (in-place qnorm+rope), kv [N, 512] bf16 (read-only),
  k_cache [num_blocks, block_stride_elements] bf16.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass

HEAD_DIM = 512
ROPE_DIM = 64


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


class Fused_deepseek_v4_qnorm_rope_kv_rope_insert_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 2048)
        self.n_heads = config.get("n_heads", 16)
        self.head_dim = config.get("head_dim", HEAD_DIM)
        self.rope_dim = config.get("rope_dim", ROPE_DIM)
        self.eps = config.get("eps", 1e-6)
        self.max_pos = config.get("max_pos", 4096)
        self.num_blocks = config.get("num_blocks", 128)
        self.block_size = config.get("block_size", 16)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", str(self.dtype))
        state.add_summary(
            "Shape", f"{self.num_tokens}x{self.n_heads}x{self.head_dim}")
        q_elements = self.num_tokens * self.n_heads * self.head_dim
        state.add_element_count(q_elements * 2)
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = (q_elements * es + self.num_tokens * self.head_dim * es
                 + self.num_tokens * 16 + self.max_pos * self.rope_dim * 4)
        writes = q_elements * es + self.num_tokens * self.head_dim * es
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _make_inputs(self, dev):
        torch.manual_seed(12000)
        q = torch.randn(
            (self.num_tokens, self.n_heads, self.head_dim),
            dtype=self.dtype, device=dev).contiguous()
        kv = torch.randn(
            (self.num_tokens, self.head_dim),
            dtype=self.dtype, device=dev).contiguous()
        positions = torch.arange(
            self.num_tokens, dtype=torch.int64, device=dev).contiguous()
        cos_sin_cache = make_cos_sin_cache(
            max(self.max_pos, self.num_tokens + 16),
            self.rope_dim, torch.float32, dev)
        # bf16 cache: [num_blocks, block_size * head_dim]
        k_cache = torch.zeros(
            (self.num_blocks, self.block_size * self.head_dim),
            dtype=self.dtype, device=dev).contiguous()
        slot_mapping = torch.arange(
            self.num_tokens, dtype=torch.int64, device=dev).contiguous()
        return q, kv, k_cache, slot_mapping, positions, cos_sin_cache

    def prepare_and_get_launcher(self, dev_id, tc_s):
        dev = f"cuda:{dev_id}"
        q, kv, k_cache, slot_mapping, positions, cos_sin_cache = self._make_inputs(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_insert,
            q, kv, k_cache, slot_mapping, positions, cos_sin_cache,
            self.eps, self.block_size)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        self.num_tokens = 128
        try:
            q, kv, k_cache, slot_mapping, positions, cos_sin_cache = self._make_inputs(dev)
            q_ref = rmsnorm_no_weight(q.clone(), self.eps)
            q_ref = apply_rope_gptj_last_k(q_ref, positions, cos_sin_cache).to(self.dtype)
            torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_insert(
                q, kv, k_cache, slot_mapping, positions, cos_sin_cache,
                self.eps, self.block_size)
            torch.cuda.synchronize(dev)
            passed = torch.allclose(
                q.float(), q_ref.float(), rtol=4e-2, atol=4e-2)
            diff = (q.float() - q_ref.float()).abs().max().item()
            return passed, diff
        finally:
            self.num_tokens = saved
