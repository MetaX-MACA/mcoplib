# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.swiglu_step_and_mul_per_block_quant.

Op signature:
  swiglu_step_and_mul_per_block_quant(out, input, limit, scales, group_size,
                                      scale_ub=None, is_scale_transposed=False,
                                      alpha=1.0, beta=0.0)
  input [M, 2H] bf16/fp16 -> out [M, H] fp8/int8/bf16, scales fp32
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
MIN_SCALE = 1.0 / (FP8_MAX * 512.0)


def _detect_fp8_dtype(device):
    """The build's fp8 dtype. is_fp8_ocp() is hardcoded true in
    quantization/w8a8/fp8/common.cuh and the non-ROCm dispatch table
    (dispatch_utils.h) only registers Float8_e4m3fn, so e4m3fn is the
    only fp8 dtype this backend supports. No probing needed."""
    return FP8_E4M3


def _reference(input, limit, group_size, quant_dtype, alpha=1.0, beta=0.0):
    M, H2 = input.shape
    H = H2 // 2
    gate = input[:, :H].float()
    up = input[:, H:].float()
    act = gate * torch.sigmoid(alpha * gate)
    g = torch.minimum(act, torch.tensor(limit, dtype=torch.float32,
                                        device=input.device))
    u = torch.clamp(up, -limit, limit) + beta
    a = g * u

    G = (H + group_size - 1) // group_size
    pad = G * group_size - H
    a_pad = torch.nn.functional.pad(a, (0, pad)) if pad else a
    ag = a_pad.view(M, G, group_size)
    amax = ag.abs().amax(dim=2).clamp(min=MIN_SCALE)
    scale = (amax / FP8_MAX).clamp(min=MIN_SCALE)
    inv = 1.0 / scale
    x = ag * inv[:, :, None]
    if quant_dtype == torch.int8:
        q = torch.where(x >= 0, (x + 0.5).floor(), (x - 0.5).ceil())
        q = q.clamp(-128, INT8_MAX).to(torch.int8)
    else:
        q = x.clamp(-FP8_MAX, FP8_MAX).to(quant_dtype)
    out = q.view(M, -1)[:, :H].contiguous()
    return out, a, scale


class Swiglu_step_and_mul_per_block_quant_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch_size = config.get("batch_size", 4096)
        self.hidden_size = config.get("hidden_size", 4096)
        self.group_size = config.get("group_size", 128)
        self.limit = config.get("limit", 7.0)
        self.input_size = self.hidden_size * 2
        self.num_groups = (self.hidden_size + self.group_size - 1) // self.group_size

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"({self.batch_size} {self.input_size}) -> "
            f"({self.batch_size} {self.hidden_size})")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = self.batch_size * self.input_size * es
        writes = self.batch_size * self.hidden_size * 1
        writes += self.batch_size * self.num_groups * 4
        state.add_element_count(self.batch_size * self.hidden_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        input_tensor = torch.randn(
            self.batch_size, self.input_size, dtype=self.dtype, device=dev)
        quant_dtype = _detect_fp8_dtype(dev)
        out = torch.empty(
            self.batch_size, self.hidden_size, dtype=quant_dtype, device=dev)
        scales = torch.empty(
            self.batch_size, self.num_groups, dtype=torch.float32, device=dev)
        return input_tensor, out, scales, quant_dtype

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            input_tensor, out, scales, _ = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.swiglu_step_and_mul_per_block_quant,
            out, input_tensor, self.limit, scales, self.group_size,
            None, False, 1.0, 0.0)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.batch_size, self.hidden_size, self.group_size)
        self.batch_size, self.hidden_size, self.group_size = 128, 512, 128
        self.input_size = self.hidden_size * 2
        self.num_groups = self.hidden_size // self.group_size
        try:
            input_tensor, out, scales, quant_dtype = self._prepare(dev)
            torch.ops._C.swiglu_step_and_mul_per_block_quant(
                out, input_tensor, self.limit, scales, self.group_size,
                None, False, 1.0, 0.0)
            torch.cuda.synchronize(dev)
            ref_q, ref_a, ref_scale = _reference(
                input_tensor, self.limit, self.group_size, quant_dtype)
            deq = out.float() * scales.repeat_interleave(
                self.group_size, dim=-1)
            return self.check_diff(deq, ref_a, threshold=0.99)
        finally:
            (self.batch_size, self.hidden_size, self.group_size) = saved
            self.input_size = self.hidden_size * 2
            self.num_groups = (self.hidden_size + self.group_size - 1) // self.group_size
