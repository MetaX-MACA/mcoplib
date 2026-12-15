# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._moe_C.shuffle_rows.

Op signature:
  shuffle_rows(input_tensor, dst2src_map, output_tensor)
  input [num_src_rows, H], dst2src_map int32 [num_dest_rows],
  output [num_dest_rows, H].
  Row r of output = input[dst2src_map[r]] (or zeros when map[r] < 0 or
  >= num_src_rows).
  H must be divisible by 128 / elem_size / 8 (= 8 for bf16/fp16).
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._moe_C
except ImportError:
    pass


class Shuffle_rows_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_src_rows = config.get("num_src_rows", 4096)
        self.num_dest_rows = config.get("num_dest_rows", 4096)
        self.hidden_size = config.get("hidden_size", 4096)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"({self.num_src_rows} {self.hidden_size}) -> "
            f"({self.num_dest_rows} {self.hidden_size})")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = self.num_dest_rows * self.hidden_size * es
        reads += self.num_dest_rows * 4  # dst2src_map
        writes = self.num_dest_rows * self.hidden_size * es
        state.add_element_count(self.num_dest_rows * self.hidden_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        src = torch.randn(
            self.num_src_rows, self.hidden_size, dtype=self.dtype, device=dev)
        dst2src = torch.randint(
            0, self.num_src_rows, (self.num_dest_rows,),
            dtype=torch.int32, device=dev)
        out = torch.empty(
            self.num_dest_rows, self.hidden_size, dtype=self.dtype, device=dev)
        return src, dst2src, out

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            src, dst2src, out = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._moe_C.shuffle_rows, src, dst2src, out)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.num_src_rows, self.num_dest_rows, self.hidden_size)
        self.num_src_rows, self.num_dest_rows, self.hidden_size = 64, 128, 1024
        try:
            src, dst2src, out = self._prepare(dev)
            torch.ops._moe_C.shuffle_rows(src, dst2src, out)
            torch.cuda.synchronize(dev)
            ref = src[dst2src.to(torch.int64)]
            exact = torch.equal(out, ref)
            return exact, 0.0 if exact else 1.0
        finally:
            (self.num_src_rows, self.num_dest_rows, self.hidden_size) = saved
