# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C_cache_ops.indexer_k_quant_and_cache.

Op signature:
  indexer_k_quant_and_cache(k, kv_cache, slot_mapping,
                            quant_block_size, scale_fmt)
  k [num_tokens, head_dim] bf16/fp16 -> fp8-e4m3 quantized write into
  kv_cache [num_blocks, block_size, cache_stride]; per-quant-block fp32
  scales stored after the token data region of each block.
  scale_fmt: "ue8m0" rounds scale up to a power of two.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass

FP8_E4M3 = torch.float8_e4m3fn
FP8_E4M3FNUZ = torch.float8_e4m3fnuz
FP8_MAX = 448.0


class Indexer_k_quant_and_cache_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.head_dim = config.get("head_dim", 128)
        self.quant_block_size = config.get("quant_block_size", 32)
        self.block_size = config.get("block_size", 64)
        self.num_blocks = config.get("num_blocks", 256)
        self.scale_fmt = config.get("scale_fmt", "ue8m0")
        # cache layout written by the kernel:
        #   per token: [head_dim fp8 data][head_dim/quant_block_size fp32 scales]
        #   per block: block_size tokens, tightly packed.
        # The host wrapper reads cache_block_size from kv_cache.size(1) and
        # cache_block_stride from kv_cache.stride(0), so the tensor must keep
        # the [num_blocks, block_size, token_stride] shape.
        self.token_stride = self.head_dim + (
            self.head_dim * 4 // self.quant_block_size)
        self.cache_stride = self.block_size * self.token_stride

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"T={self.num_tokens} hd={self.head_dim} "
            f"qbs={self.quant_block_size}")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = self.num_tokens * self.head_dim * es
        reads += self.num_tokens * 8  # slot_mapping
        writes = self.num_tokens * self.head_dim * 1  # fp8
        writes += self.num_tokens * self.head_dim * 4 // self.quant_block_size
        state.add_element_count(self.num_tokens * self.head_dim)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        k = torch.randn(
            self.num_tokens, self.head_dim, dtype=self.dtype, device=dev)
        kv_cache = torch.zeros(
            self.num_blocks, self.block_size, self.token_stride,
            dtype=torch.uint8, device=dev)
        slot_mapping = torch.arange(
            self.num_tokens, dtype=torch.int64, device=dev)
        return k, kv_cache, slot_mapping

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            k, kv_cache, slot_mapping = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C_cache_ops.indexer_k_quant_and_cache,
            k, kv_cache, slot_mapping, self.quant_block_size, self.scale_fmt)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        self.num_tokens = 128
        try:
            k, kv_cache, slot_mapping = self._prepare(dev)
            # Sentinel: fill with 0xFF so we can tell "kernel did not write"
            # (bytes stay 0xFF) apart from "kernel wrote zeros".
            kv_cache.fill_(255)
            torch.ops._C_cache_ops.indexer_k_quant_and_cache(
                k, kv_cache, slot_mapping, self.quant_block_size, self.scale_fmt)
            torch.cuda.synchronize(dev)
            flat = kv_cache.view(-1)
            if bool((flat == 255).all()):
                # The kernel launched but wrote nothing. Historically this
                # happened when the kernel called fp8::scaled_convert (only an
                # assert(false) primary template on this backend) and died on
                # a device-side assert. The kernel now uses the hardware
                # rc_pack4_fp8_e4m3 pack path, so reaching this branch again
                # means a NEW regression - keep the sentinel check as a guard.
                raise RuntimeError(
                    "indexer_k_quant_and_cache wrote nothing to the cache "
                    "(sentinel 0xFF intact). The old scaled_convert bug is "
                    "fixed in cache_kernels.cu (now uses rc_pack4_fp8_e4m3), "
                    "so this indicates a new regression - please "
                    "investigate.")
            # The kernel reduces amax over a full warp (32 threads x 4 elems
            # = 128 elements), so the quant group is always 128 elements
            # regardless of quant_block_size (which only controls the scale
            # storage density). The dequant scale is read back from the cache
            # (what the kernel actually wrote), so no reference scale needed.
            T, D = k.shape
            Q = 128
            # kernel write offsets (bytes, cache_t = uint8):
            #   data:  block_idx*stride0 + block_offset*D + d
            #   scale: block_idx*stride0 + bs*D + (block_offset*D + d)*4/qbs
            #          (as float index: /4)
            bs = self.block_size
            stride0 = kv_cache.stride(0)
            data_region = bs * D
            got = []
            got_scale = []
            for t in range(T):
                blk = t // bs
                off = t % bs
                base = blk * stride0 + off * D
                got.append(flat[base:base + D].view(FP8_E4M3))
                # scale index (float elements) within the block; the kernel
                # writes ONE scale per 128-element quant group (one per warp)
                sidx = (off * D) * 4 // self.quant_block_size // 4
                n_scales = D // Q
                sbase = blk * stride0 + data_region
                got_scale.append(
                    flat[sbase + sidx * 4:sbase + (sidx + n_scales) * 4]
                    .view(torch.float32))
            got = torch.stack(got)
            got_scale = torch.stack(got_scale)
            deq = got.float() * got_scale.repeat_interleave(Q, dim=-1)
            return self.check_diff(deq, k.float(), threshold=0.99)
        finally:
            self.num_tokens = saved
