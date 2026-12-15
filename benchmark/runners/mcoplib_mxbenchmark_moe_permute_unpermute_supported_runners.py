# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._moe_C.moe_permute_unpermute_supported.

Op signature:
  moe_permute_unpermute_supported() -> bool
  Pure host-side capability query; benchmarked as a micro-op.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._moe_C
except ImportError:
    pass


class Moe_permute_unpermute_supported_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bool")
        state.add_summary("Shape", "()")
        state.add_element_count(1)

    def prepare_and_get_launcher(self, dev_id, tc_s):
        op = torch.ops._moe_C.moe_permute_unpermute_supported

        def launcher(launch):
            op()

        return launcher

    def run_verification(self, dev_id):
        supported = torch.ops._moe_C.moe_permute_unpermute_supported()
        assert isinstance(supported, bool), (
            f"expected bool, got {type(supported)}")
        return True, 0.0
