# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.ggml_moe_get_block_size.

Op signature:
  ggml_moe_get_block_size(type) -> int
  Pure host-side lookup; benchmarked as a launch-overhead micro-op.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass

GGML_TYPES = [2, 3, 6, 7, 8, 10, 11, 12, 13, 14]


class Ggml_moe_get_block_size_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        # The framework expands list-valued config entries into one config
        # per element, so accept both a scalar and a list here.
        types = config.get("ggml_types", GGML_TYPES)
        self.ggml_types = list(types) if isinstance(types, (list, tuple)) \
            else [types]

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "int32")
        state.add_summary("Shape", f"types={self.ggml_types}")
        state.add_element_count(len(self.ggml_types))

    def prepare_and_get_launcher(self, dev_id, tc_s):
        op = torch.ops._C.ggml_moe_get_block_size

        def launcher(launch):
            for t in self.ggml_types:
                op(t)

        return launcher

    def run_verification(self, dev_id):
        for t in self.ggml_types:
            bs = torch.ops._C.ggml_moe_get_block_size(t)
            assert isinstance(bs, int), f"type {t}: non-int result {bs}"
            assert bs >= 0, f"type {t}: negative block size {bs}"
        return True, 0.0
