# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.prepare_topk_scores.

Op signature:
  prepare_topk_scores(scores_in, summary_valid, row_starts, row_ends,
                      scores_out, num_regions, padded_regions,
                      has_summary_valid)
  scores_in [rows, num_regions] fp32, summary_valid [rows, num_regions] bool,
  row_starts/row_ends int32 [rows] -> scores_out [rows, padded_regions] fp32.
  Semantics: out[r, c] = in[r, c] if (starts <= c < ends and valid) else -inf;
  columns >= num_regions are -inf.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass

BLOCK_N = 256


class Prepare_topk_scores_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_rows = config.get("num_rows", 64)
        self.num_regions = config.get("num_regions", 16384)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "float32")
        state.add_summary(
            "Shape",
            f"({self.num_rows} {self.num_regions})")
        reads = self.num_rows * self.num_regions * 4
        reads += self.num_rows * self.num_regions  # bool valid
        reads += self.num_rows * 8
        writes = self.num_rows * self.num_regions * 4
        state.add_element_count(self.num_rows * self.num_regions)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        g = torch.Generator(device=dev).manual_seed(seed)
        scores = torch.randn(
            self.num_rows, self.num_regions,
            generator=g, dtype=torch.float32, device=dev)
        valid = torch.ones(
            self.num_rows, self.num_regions, dtype=torch.bool, device=dev)
        valid[:, torch.arange(self.num_regions, device=dev) % 17 == 0] = False
        starts = torch.zeros(self.num_rows, dtype=torch.int32, device=dev)
        ends = torch.full(
            (self.num_rows,), self.num_regions, dtype=torch.int32, device=dev)
        out = torch.full(
            (self.num_rows, self.num_regions),
            7.0, dtype=torch.float32, device=dev)
        return scores, valid, starts, ends, out

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            scores, valid, starts, ends, out = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.prepare_topk_scores,
            scores, valid, starts, ends, out,
            self.num_regions, self.num_regions, True)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.num_rows, self.num_regions)
        self.num_rows, self.num_regions = 8, 2048
        try:
            scores, valid, starts, ends, out = self._prepare(dev)
            torch.ops._C.prepare_topk_scores(
                scores, valid, starts, ends, out,
                self.num_regions, self.num_regions, True)
            torch.cuda.synchronize(dev)
            # golden reference
            rows, n = scores.shape
            cols = torch.arange(n, device=dev)
            visible = ((cols < n)
                       & (cols >= starts.to(torch.int64).unsqueeze(1))
                       & (cols < ends.to(torch.int64).unsqueeze(1)))
            ref = torch.where(visible & valid, scores,
                              torch.full_like(scores, -float("inf")))
            exact = torch.equal(out, ref)
            return exact, 0.0 if exact else 1.0
        finally:
            (self.num_rows, self.num_regions) = saved
