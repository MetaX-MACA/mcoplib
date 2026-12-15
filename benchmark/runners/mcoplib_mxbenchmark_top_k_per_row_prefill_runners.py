# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.top_k_per_row_prefill.

Op signature:
  top_k_per_row_prefill(logits, rowStarts, rowEnds, indices,
                        numRows, stride0, stride1, topK)
  logits [numRows, L] fp32; ragged rows [rowStarts[i], rowEnds[i]);
  output indices are RELATIVE to rowStarts[i]; short rows padded with -1.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass


class Top_k_per_row_prefill_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_rows = config.get("num_rows", 64)
        self.vocab_size = config.get("vocab_size", 65536)
        self.top_k = config.get("top_k", 512)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "float32")
        state.add_summary(
            "Shape",
            f"({self.num_rows} {self.vocab_size}) topk={self.top_k}")
        reads = self.num_rows * self.vocab_size * 4
        reads += self.num_rows * 8  # row starts + ends
        writes = self.num_rows * self.top_k * 4
        state.add_element_count(self.num_rows * self.vocab_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        g = torch.Generator(device=dev).manual_seed(seed)
        logits = torch.randn(
            self.num_rows, self.vocab_size,
            generator=g, dtype=torch.float32, device=dev)
        # ragged rows: full-width rows for the perf path
        row_starts = torch.zeros(
            self.num_rows, dtype=torch.int32, device=dev)
        row_ends = torch.full(
            (self.num_rows,), self.vocab_size, dtype=torch.int32, device=dev)
        indices = torch.empty(
            self.num_rows, self.top_k, dtype=torch.int32, device=dev)
        return logits, row_starts, row_ends, indices

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            logits, row_starts, row_ends, indices = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.top_k_per_row_prefill,
            logits, row_starts, row_ends, indices,
            self.num_rows, logits.stride(0), logits.stride(1), self.top_k)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.num_rows, self.vocab_size, self.top_k)
        self.num_rows, self.vocab_size, self.top_k = 8, 4096, 64
        try:
            logits, row_starts, row_ends, indices = self._prepare(dev)
            # make rows 6..7 ragged (shorter than top_k) to exercise the
            # -1 padding path; rows 0..5 stay full-width
            row_ends[6] = 100
            row_ends[7] = 32
            torch.ops._C.top_k_per_row_prefill(
                logits, row_starts, row_ends, indices,
                self.num_rows, logits.stride(0), logits.stride(1), self.top_k)
            torch.cuda.synchronize(dev)
            # strict contract: gathered values == torch.topk values per row
            for row in range(self.num_rows):
                end = min(int(row_ends[row].item()), logits.size(1))
                k_i = min(self.top_k, end)
                expected = torch.topk(
                    logits[row, :end], k_i, largest=True, sorted=True).values
                actual_idx = indices[row, :k_i].to(torch.int64)
                actual = logits[row].gather(0, actual_idx)
                actual = torch.sort(actual, descending=True).values
                assert torch.equal(actual, expected), (
                    f"row {row}: topk mismatch")
                if k_i < self.top_k:
                    assert (indices[row, k_i:] == -1).all(), (
                        f"row {row}: tail not -1 padded")
            return True, 0.0
        finally:
            (self.num_rows, self.vocab_size, self.top_k) = saved
