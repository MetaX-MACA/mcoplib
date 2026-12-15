# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.dynamic_scaled_fp8_quant.

Op signature:
  dynamic_scaled_fp8_quant(out, input, scale)
  input [..., d] bf16/fp16/fp32 -> out [..., d] fp8-e4m3, scale fp32 [1]
  Per-tensor dynamic absmax quantization.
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


class Dynamic_scaled_fp8_quant_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch_size = config.get("batch_size", 4096)
        self.hidden_size = config.get("hidden_size", 4096)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"({self.batch_size} {self.hidden_size}) -> "
            f"({self.batch_size} {self.hidden_size})")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = self.batch_size * self.hidden_size * es
        writes = self.batch_size * self.hidden_size * 1  # fp8
        state.add_element_count(self.batch_size * self.hidden_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        input_tensor = torch.randn(
            self.batch_size, self.hidden_size, dtype=self.dtype, device=dev)
        quant_dtype = _detect_fp8_dtype(dev)
        out = torch.empty(
            self.batch_size, self.hidden_size, dtype=quant_dtype, device=dev)
        scale = torch.empty(1, dtype=torch.float32, device=dev)
        return input_tensor, out, scale, quant_dtype

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            input_tensor, out, scale, _ = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.dynamic_scaled_fp8_quant,
            out, input_tensor, scale)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.batch_size, self.hidden_size)
        self.batch_size, self.hidden_size = 128, 1024
        try:
            input_tensor, out, scale, quant_dtype = self._prepare(dev)
            torch.ops._C.dynamic_scaled_fp8_quant(out, input_tensor, scale)
            torch.cuda.synchronize(dev)
            # reference: per-tensor absmax scale
            amax = input_tensor.float().abs().max()
            ref_scale = amax / FP8_MAX
            deq = out.float() * scale
            ref_deq = input_tensor.float()
            passed, diff = self.check_diff(deq, ref_deq, threshold=0.99)
            scale_ok = abs(scale.item() - ref_scale.item()) <= max(
                ref_scale.item() * 0.1, 1e-6)
            return (passed and scale_ok), diff
        finally:
            (self.batch_size, self.hidden_size) = saved
