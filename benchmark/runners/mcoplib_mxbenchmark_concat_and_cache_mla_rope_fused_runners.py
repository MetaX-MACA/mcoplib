# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused.

Op signature:
  concat_and_cache_mla_rope_fused(positions, q_pe, k_pe, kv_c,
                                  rope_cos_sin_cache, rope_is_neox,
                                  slot_mapping, kv_cache,
                                  kv_cache_dtype, kv_cache_quant_scale)
  q_pe [T, num_q_heads, rot_dim], k_pe [T, rot_dim], kv_c [T, kv_lora_rank]
  -> in-place RoPE on q_pe/k_pe + kv_cache [num_blocks, block_size,
     kv_lora_rank + rot_dim] write.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass


def make_cos_sin_cache(max_pos, rot_dim, dtype, device):
    base = 10000.0
    inv_freq = 1.0 / (base ** (
        torch.arange(0, rot_dim, 2, dtype=torch.float32, device=device) / rot_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).contiguous()


def apply_rope_neox(x, positions, cos_sin_cache):
    """GPT-NeoX style RoPE reference on the last dim of x [..., rot_dim]."""
    rot_dim = cos_sin_cache.shape[-1]
    half = rot_dim // 2
    cs = cos_sin_cache[positions.to(torch.int64)].float()
    cos = cs[..., :half]
    sin = cs[..., half:]
    while cos.dim() < x.dim():
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    x0 = x[..., :half].float()
    x1 = x[..., half:].float()
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.cat((y0, y1), dim=-1).to(x.dtype)


class Concat_and_cache_mla_rope_fused_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.num_q_heads = config.get("num_q_heads", 16)
        self.kv_lora_rank = config.get("kv_lora_rank", 512)
        self.rot_dim = config.get("rot_dim", 64)
        self.block_size = config.get("block_size", 64)
        self.num_blocks = config.get("num_blocks", 256)
        self.is_neox = config.get("is_neox", True)
        self.kv_cache_dtype = config.get("kv_cache_dtype", "auto")
        self.max_pos = config.get("max_pos", 4096)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"T={self.num_tokens} qh={self.num_q_heads} "
            f"rank={self.kv_lora_rank} rot={self.rot_dim}")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = (self.num_tokens * self.num_q_heads * self.rot_dim * es
                 + self.num_tokens * self.rot_dim * es
                 + self.num_tokens * self.kv_lora_rank * es
                 + self.num_tokens * self.max_pos * 0  # cache resident
                 + self.num_tokens * 16)
        writes = (self.num_tokens * self.num_q_heads * self.rot_dim * es
                  + self.num_tokens * self.rot_dim * es
                  + self.num_tokens * (self.kv_lora_rank + self.rot_dim) * es)
        state.add_element_count(
            self.num_tokens * (self.kv_lora_rank + self.rot_dim))
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        T = self.num_tokens
        q_pe = torch.randn(
            T, self.num_q_heads, self.rot_dim, dtype=self.dtype, device=dev)
        k_pe = torch.randn(T, self.rot_dim, dtype=self.dtype, device=dev)
        kv_c = torch.randn(
            T, self.kv_lora_rank, dtype=self.dtype, device=dev)
        positions = torch.randint(
            0, self.max_pos, (T,), dtype=torch.int64, device=dev)
        cos_sin = make_cos_sin_cache(
            self.max_pos, self.rot_dim, self.dtype, dev)
        slot_mapping = torch.arange(T, dtype=torch.int64, device=dev)
        kv_cache = torch.zeros(
            self.num_blocks, self.block_size,
            self.kv_lora_rank + self.rot_dim,
            dtype=self.dtype, device=dev)
        scale = torch.ones(1, dtype=torch.float32, device=dev)
        return q_pe, k_pe, kv_c, positions, cos_sin, slot_mapping, kv_cache, scale

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            (q_pe, k_pe, kv_c, positions, cos_sin,
             slot_mapping, kv_cache, scale) = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused,
            positions, q_pe, k_pe, kv_c, cos_sin, self.is_neox,
            slot_mapping, kv_cache, self.kv_cache_dtype, scale)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        self.num_tokens = 128
        try:
            (q_pe, k_pe, kv_c, positions, cos_sin,
             slot_mapping, kv_cache, scale) = self._prepare(dev)
            q_ref = apply_rope_neox(q_pe.clone(), positions, cos_sin)
            k_ref = apply_rope_neox(k_pe.clone(), positions, cos_sin)
            torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
                positions, q_pe, k_pe, kv_c, cos_sin, self.is_neox,
                slot_mapping, kv_cache, self.kv_cache_dtype, scale)
            torch.cuda.synchronize(dev)
            q_ok = self.check_diff(q_pe, q_ref, threshold=0.999)
            k_ok = self.check_diff(k_pe, k_ref, threshold=0.999)
            # cache layout: [num_blocks, block_size, kv_lora_rank + rot_dim];
            # slot_mapping = arange(T) so token t lives in flat row t.
            flat = kv_cache.view(
                -1, self.kv_lora_rank + self.rot_dim)
            cache_c = flat[:self.num_tokens, :self.kv_lora_rank]
            cache_k = flat[:self.num_tokens, self.kv_lora_rank:]
            c_ok = self.check_diff(cache_c, kv_c, threshold=0.999999)
            k_cache_ok = self.check_diff(cache_k, k_ref, threshold=0.999)
            passed = q_ok[0] and k_ok[0] and c_ok[0] and k_cache_ok[0]
            diff = max(q_ok[1], k_ok[1], c_ok[1], k_cache_ok[1])
            return passed, diff
        finally:
            self.num_tokens = saved
