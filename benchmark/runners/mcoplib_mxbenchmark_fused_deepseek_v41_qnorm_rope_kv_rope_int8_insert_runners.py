# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert.

Op signature:
  fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert(
      q_in, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
      q_head_padded, eps, cache_block_size, apply_q_norm=True) -> Tensor
  q_in [N, num_heads_q, 512] bf16, kv [N, 512] bf16.
  Returns q_out [N, q_head_padded, 512]; k_cache is int8
  (per-token: 512 int8 codes + 16 fp32 group scales, 32 dims/group).
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass

HEAD_DIM = 512
ROPE_DIM = 64
CACHE_TOKEN_BYTES = 576  # 512 int8 + 16 fp32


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


class Fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 2048)
        self.n_heads = config.get("n_heads", 16)
        self.padded_heads = config.get("padded_heads", 32)
        self.head_dim = config.get("head_dim", HEAD_DIM)
        self.rope_dim = config.get("rope_dim", ROPE_DIM)
        self.eps = config.get("eps", 1e-6)
        self.max_pos = config.get("max_pos", 4096)
        self.num_blocks = config.get("num_blocks", 128)
        self.block_size = config.get("block_size", 16)

        if self.padded_heads not in (8, 16, 32, 64, 128):
            raise ValueError(f"unsupported padded_heads={self.padded_heads}")
        if self.padded_heads < self.n_heads:
            raise ValueError("padded_heads must be >= n_heads")

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", str(self.dtype))
        state.add_summary(
            "Shape",
            f"{self.num_tokens}x{self.n_heads}x{self.head_dim} "
            f"(padded={self.padded_heads})")
        q_elements = self.num_tokens * self.n_heads * self.head_dim
        q_out_elements = self.num_tokens * self.padded_heads * self.head_dim
        state.add_element_count(q_elements + q_out_elements)
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = (q_elements * es + self.num_tokens * self.head_dim * es
                 + self.num_tokens * 16 + self.max_pos * self.rope_dim * 4)
        writes = q_out_elements * es + self.num_tokens * CACHE_TOKEN_BYTES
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
        block_bytes = self.block_size * CACHE_TOKEN_BYTES
        k_cache = torch.full(
            (self.num_blocks, block_bytes), 0x7F,
            dtype=torch.int8, device=dev).contiguous()
        slot_mapping = torch.arange(
            self.num_tokens, dtype=torch.int64, device=dev).contiguous()
        return q, kv, k_cache, slot_mapping, positions, cos_sin_cache

    def prepare_and_get_launcher(self, dev_id, tc_s):
        dev = f"cuda:{dev_id}"
        q, kv, k_cache, slot_mapping, positions, cos_sin_cache = self._make_inputs(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert,
            q, kv, k_cache, slot_mapping, positions, cos_sin_cache,
            self.padded_heads, self.eps, self.block_size, True)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        self.num_tokens = 128
        try:
            q, kv, k_cache, slot_mapping, positions, cos_sin_cache = self._make_inputs(dev)
            q_ref = rmsnorm_no_weight(q.clone(), self.eps)
            q_ref = apply_rope_gptj_last_k(q_ref, positions, cos_sin_cache).to(self.dtype)
            q_out = torch.ops._C.fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert(
                q, kv, k_cache, slot_mapping, positions, cos_sin_cache,
                self.padded_heads, self.eps, self.block_size, True)
            torch.cuda.synchronize(dev)
            valid_out = q_out[:, :self.n_heads]
            pad_out = q_out[:, self.n_heads:self.padded_heads]
            passed = (
                torch.allclose(valid_out.float(), q_ref.float(), rtol=4e-2, atol=4e-2)
                and (pad_out.numel() == 0 or pad_out.abs().max().item() == 0.0)
                and q_out.shape == (self.num_tokens, self.padded_heads, self.head_dim)
            )
            diff = (valid_out.float() - q_ref.float()).abs().max().item()
            return passed, diff
        finally:
            self.num_tokens = saved
