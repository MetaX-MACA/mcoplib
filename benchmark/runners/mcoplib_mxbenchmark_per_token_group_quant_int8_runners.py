# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.per_token_group_quant_int8.

Op signature:
  per_token_group_quant_int8(input, output_q, output_s, group_size, eps,
                             int8_min, int8_max)
  input [M, K] bf16/fp16 -> output_q [M, K] int8, output_s fp32 [M, G]
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass

INT8_MAX = 127.0
INT8_MIN = -128.0


class Per_token_group_quant_int8_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch_size = config.get("batch_size", 4096)
        self.hidden_size = config.get("hidden_size", 4096)
        self.group_size = config.get("group_size", 128)
        self.eps = 1e-10
        self.num_groups = self.hidden_size // self.group_size

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary("Shape", f"({self.batch_size} {self.hidden_size})")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = self.batch_size * self.hidden_size * es
        writes = self.batch_size * self.hidden_size * 1  # int8
        writes += self.batch_size * self.num_groups * 4  # fp32 scales
        state.add_element_count(self.batch_size * self.hidden_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        input_tensor = torch.randn(
            self.batch_size, self.hidden_size, dtype=self.dtype, device=dev) * 8
        out_q = torch.empty(
            self.batch_size, self.hidden_size, dtype=torch.int8, device=dev)
        out_s = torch.empty(
            self.batch_size, self.num_groups, dtype=torch.float32, device=dev)
        return input_tensor, out_q, out_s

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            input_tensor, out_q, out_s = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.per_token_group_quant_int8,
            input_tensor, out_q, out_s, self.group_size, self.eps,
            INT8_MIN, INT8_MAX)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.batch_size, self.hidden_size)
        self.batch_size, self.hidden_size = 128, 512
        self.num_groups = self.hidden_size // self.group_size
        try:
            input_tensor, out_q, out_s = self._prepare(dev)
            torch.ops._C.per_token_group_quant_int8(
                input_tensor, out_q, out_s, self.group_size, self.eps,
                INT8_MIN, INT8_MAX)
            torch.cuda.synchronize(dev)
            # reference: per-group absmax int8 quant
            M, K = input_tensor.shape
            G = K // self.group_size
            xg = input_tensor.float().view(M, G, self.group_size)
            amax = xg.abs().amax(dim=-1).clamp(min=self.eps)
            scale = amax / INT8_MAX
            inv = 1.0 / scale
            x = xg * inv[:, :, None]
            ref_q = torch.where(
                x >= 0, (x + 0.5).floor(), (x - 0.5).ceil())
            ref_q = ref_q.clamp(INT8_MIN, INT8_MAX).to(torch.int8).view(M, K)
            # dequantized cosine similarity
            deq = out_q.float() * out_s.repeat_interleave(
                self.group_size, dim=-1)
            ref_deq = input_tensor.float()
            return self.check_diff(deq, ref_deq, threshold=0.99)
        finally:
            (self.batch_size, self.hidden_size) = saved
            self.num_groups = self.hidden_size // self.group_size
