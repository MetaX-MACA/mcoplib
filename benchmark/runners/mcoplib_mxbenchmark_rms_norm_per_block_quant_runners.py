# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.rms_norm_per_block_quant.

Op signature:
  rms_norm_per_block_quant(result, input, weight, scale, epsilon,
                           scale_ub=None, residual=None, group_size,
                           is_scale_transposed)
  input [M, H] bf16/fp16 -> result [M, H] fp8/int8, scale fp32 [M, G]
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
INT8_MAX = 127.0
INT8_MIN = -128.0
EPS = 1e-6


def _detect_quant_dtype(device):
    """The build's quant dtype. is_fp8_ocp() is hardcoded true in
    quantization/w8a8/fp8/common.cuh and the non-ROCm dispatch table
    (dispatch_utils.h) registers Float8_e4m3fn and Char, so e4m3fn is
    the fp8 dtype this backend supports. No probing needed."""
    return FP8_E4M3


class Rms_norm_per_block_quant_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch_size = config.get("batch_size", 4096)
        self.hidden_size = config.get("hidden_size", 4096)
        self.group_size = config.get("group_size", 128)
        self.epsilon = config.get("eps", EPS)
        self.num_groups = self.hidden_size // self.group_size

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"({self.batch_size} {self.hidden_size}) -> "
            f"({self.batch_size} {self.hidden_size})")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = self.batch_size * self.hidden_size * es
        reads += self.hidden_size * es  # weight
        writes = self.batch_size * self.hidden_size * 1  # fp8/int8
        writes += self.batch_size * self.num_groups * 4  # scales
        state.add_element_count(self.batch_size * self.hidden_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        input_tensor = torch.randn(
            self.batch_size, self.hidden_size, dtype=self.dtype, device=dev)
        weight = torch.randn(
            self.hidden_size, dtype=self.dtype, device=dev)
        quant_dtype = _detect_quant_dtype(dev)
        result = torch.empty(
            self.batch_size, self.hidden_size, dtype=quant_dtype, device=dev)
        scale = torch.empty(
            self.batch_size, self.num_groups, dtype=torch.float32, device=dev)
        return input_tensor, weight, result, scale, quant_dtype

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            input_tensor, weight, result, scale, _ = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.rms_norm_per_block_quant,
            result, input_tensor, weight, scale, self.epsilon,
            None, None, self.group_size, False)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.batch_size, self.hidden_size)
        self.batch_size, self.hidden_size = 128, 512
        self.num_groups = self.hidden_size // self.group_size
        try:
            input_tensor, weight, result, scale, quant_dtype = self._prepare(dev)
            torch.ops._C.rms_norm_per_block_quant(
                result, input_tensor, weight, scale, self.epsilon,
                None, None, self.group_size, False)
            torch.cuda.synchronize(dev)
            # reference: RMSNorm then per-group absmax quant
            M, H = input_tensor.shape
            G = H // self.group_size
            x = input_tensor.float()
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.epsilon)
            x_norm = (x * rms).to(input_tensor.dtype).float() * weight.float()
            grouped = x_norm.view(M, G, self.group_size)
            amax = grouped.abs().amax(dim=-1)
            qmax = INT8_MAX if quant_dtype == torch.int8 else FP8_MAX
            min_scale = (torch.finfo(torch.float32).eps
                         if quant_dtype == torch.int8
                         else 1.0 / (FP8_MAX * 512.0))
            ref_scale = (amax / qmax).clamp(min=min_scale)
            deq = result.float() * scale.repeat_interleave(
                self.group_size, dim=-1)
            passed, diff = self.check_diff(deq, x_norm, threshold=0.99)
            return passed, diff
        finally:
            (self.batch_size, self.hidden_size) = saved
            self.num_groups = self.hidden_size // self.group_size
