# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.permute_cols.

Op signature:
  permute_cols(A, perm) -> Tensor
  A [M, K] fp16/bf16 (K % 8 == 0), perm int32 [K] -> out [M, K]
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass


class Permute_cols_runner(OpBenchmarkBase):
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
        reads += self.hidden_size * 4  # perm
        writes = self.batch_size * self.hidden_size * es
        state.add_element_count(self.batch_size * self.hidden_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        A = torch.randn(
            self.batch_size, self.hidden_size, dtype=self.dtype, device=dev)
        perm = torch.randperm(
            self.hidden_size, dtype=torch.int32, device=dev)
        return A, perm

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            A, perm = self._prepare(dev)
        return self.make_launcher(dev_id, torch.ops._C.permute_cols, A, perm)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.batch_size, self.hidden_size)
        self.batch_size, self.hidden_size = 128, 1024
        try:
            A, perm = self._prepare(dev)
            out = torch.ops._C.permute_cols(A, perm)
            torch.cuda.synchronize(dev)
            ref = A[:, perm.to(torch.int64)]
            exact = torch.equal(out, ref)
            return exact, 0.0 if exact else 1.0
        finally:
            (self.batch_size, self.hidden_size) = saved
