# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.per_token_group_fp8_quant_packed.

Op signature:
  per_token_group_fp8_quant_packed(input, output_q, output_s_packed,
                                   group_size, eps, fp8_min, fp8_max)
  input [M, K] bf16/fp16 -> output_q [M, K] fp8-e4m3,
  output_s_packed int32 [M, ceil(K/gs/4)] with UE8M0-packed scales,
  column-major strides [1, tma_aligned_mn].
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


def _detect_fp8_dtype(device):
    """The build's fp8 dtype. is_fp8_ocp() is hardcoded true in
    quantization/w8a8/fp8/common.cuh and the non-ROCm dispatch table
    (dispatch_utils.h) only registers Float8_e4m3fn, so e4m3fn is the
    only fp8 dtype this backend supports. No probing needed."""
    return FP8_E4M3


class Per_token_group_fp8_quant_packed_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch_size = config.get("batch_size", 4096)
        self.hidden_size = config.get("hidden_size", 4096)
        self.group_size = config.get("group_size", 128)
        self.eps = 1e-10

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape", f"({self.batch_size} {self.hidden_size})")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        groups_per_row = self.hidden_size // self.group_size
        k_num_packed = (groups_per_row + 3) // 4
        reads = self.batch_size * self.hidden_size * es
        writes = self.batch_size * self.hidden_size * 1  # fp8
        writes += self.batch_size * k_num_packed * 4     # packed scales
        state.add_element_count(self.batch_size * self.hidden_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        mn = self.batch_size
        k = self.hidden_size
        input_tensor = torch.randn(mn, k, dtype=self.dtype, device=dev) * 8
        quant_dtype = _detect_fp8_dtype(dev)
        groups_per_row = k // self.group_size
        k_num_packed = (groups_per_row + 3) // 4
        tma_aligned_mn = ((mn + 3) // 4) * 4
        out_q = torch.empty(mn, k, dtype=quant_dtype, device=dev)
        out_s_packed = torch.empty_strided(
            (mn, k_num_packed), (1, tma_aligned_mn),
            dtype=torch.int32, device=dev)
        return input_tensor, out_q, out_s_packed, quant_dtype

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            input_tensor, out_q, out_s_packed, _ = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.per_token_group_fp8_quant_packed,
            input_tensor, out_q, out_s_packed, self.group_size,
            self.eps, -FP8_MAX, FP8_MAX)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.batch_size, self.hidden_size)
        self.batch_size, self.hidden_size = 64, 512
        try:
            input_tensor, out_q, out_s_packed, quant_dtype = self._prepare(dev)
            torch.ops._C.per_token_group_fp8_quant_packed(
                input_tensor, out_q, out_s_packed, self.group_size,
                self.eps, -FP8_MAX, FP8_MAX)
            torch.cuda.synchronize(dev)
            # reference: per-group absmax fp8 quant, UE8M0 scales
            M, K = input_tensor.shape
            G = K // self.group_size
            xg = input_tensor.float().view(M, G, self.group_size)
            amax = xg.abs().amax(dim=-1).clamp(min=self.eps)
            scale = amax / FP8_MAX
            # UE8M0: scale rounded up to power of 2
            ue8m0_scale = torch.exp2(
                torch.ceil(torch.log2(scale.clamp(min=1e-30))))
            inv = 1.0 / ue8m0_scale
            ref_q = (xg * inv[:, :, None]).clamp(
                -FP8_MAX, FP8_MAX).to(quant_dtype).view(M, K)
            # dequantized comparison
            deq = out_q.float() * ue8m0_scale.repeat_interleave(
                self.group_size, dim=-1)
            ref_deq = input_tensor.float()
            return self.check_diff(deq, ref_deq, threshold=0.99)
        finally:
            (self.batch_size, self.hidden_size) = saved
