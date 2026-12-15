# SPDX-License-Identifier: Apache-2.0
"""C5: reuse C4 kernels and tune the preclassified copy on MetaX C500.

prepare() retains C4 guards and allocates its12N-byte workspace before timing.
Each prepared call recomputes classification and copies with2048/1. Explicit
stage options and all C4 fallback paths preserve the retained implementation.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys

import triton


def _retained_module():
    path = Path(__file__).with_name("triton_sglang_deepep_permute_config.py").resolve()
    name = "_deepep_permute_file_" + hashlib.sha256(str(path).encode()).hexdigest()
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return module


_retained = _retained_module()


class _Pipeline(_retained._Pipeline):
    COPY_BLOCK = 2048
    COPY_WARPS = 1

    def prepare(self, grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                a1_scales_ptr, topk, hidden_size, BLOCK_SIZE, K, **options):
        original = super().prepare(
            grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
            a1_scales_ptr, topk, hidden_size, BLOCK_SIZE=BLOCK_SIZE, K=K, **options)
        if not original.workspace or not set(options).issubset({"num_warps"}):
            return original

        counts, single_dst = original.workspace
        copy_block = self.COPY_BLOCK
        copy_options = dict(options, num_warps=self.COPY_WARPS)
        tokens = input_ptr.shape[0]

        def launch():
            classification = _retained._classify_routes[(triton.cdiv(tokens, 128),)](
                src2dst_ptr, counts, single_dst, tokens, TOPK=topk, ROWS=128,
                num_warps=4, num_stages=1)
            copy = _retained._copy_preclassified[grid](
                input_ptr, gateup_input_ptr, src2dst_ptr, counts, single_dst,
                topk, hidden_size, BLOCK_SIZE=copy_block, K=K, **copy_options)
            return _retained._Stages("preprocess_tuned", classify=classification, copy=copy)

        launch.workspace = original.workspace
        return launch


deepep_permute_triton_kernel_opt = _Pipeline()
