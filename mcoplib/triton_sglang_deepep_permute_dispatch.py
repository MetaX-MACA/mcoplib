# SPDX-License-Identifier: Apache-2.0
"""Experimental C500 dispatch ranges using the unchanged retained C6 kernel."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import torch

from mcoplib.device_platform import uses_c500_strategy


def _load_c6():
    path = Path(__file__).with_name("triton_sglang_deepep_permute_fused.py").resolve()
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


_c6 = _load_c6()


class _Pipeline(_c6._Pipeline):
    MIN_TOKENS = 1024
    MAX_RATIO_NUM = 7
    MAX_RATIO_DEN = 4

    def prepare(self, grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                a1_scales_ptr, topk, hidden_size, BLOCK_SIZE, K, **options):
        original = super().prepare(
            grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
            a1_scales_ptr, topk, hidden_size, BLOCK_SIZE=BLOCK_SIZE, K=K, **options)
        if getattr(original, "dynamic_routing", False):
            return original
        tokens = input_ptr.shape[0]
        eligible = (
            input_ptr.is_cuda and input_ptr.ndim == 2 and gateup_input_ptr.ndim == 2
            and tokens >= self.MIN_TOKENS
            and self.MAX_RATIO_DEN * gateup_input_ptr.shape[0] <= self.MAX_RATIO_NUM * tokens
            and topk == K == 8 and hidden_size == 6144 and BLOCK_SIZE == 512
            and input_ptr.shape[1] == gateup_input_ptr.shape[1] == hidden_size
            and input_ptr.dtype == gateup_input_ptr.dtype == torch.bfloat16
            and src2dst_ptr.dtype == torch.int64
            and input_ptr.is_contiguous() and gateup_input_ptr.is_contiguous()
            and src2dst_ptr.is_contiguous() and src2dst_ptr.numel() == tokens * topk
            and input_ptr.device == gateup_input_ptr.device == src2dst_ptr.device
            and isinstance(grid, tuple) and grid == (tokens,)
            and options.get("num_warps", 4) == 8
            and set(options).issubset({"num_warps"})
            and uses_c500_strategy(input_ptr.device)
        )
        if not eligible:
            return original
        copy_options = dict(options, num_warps=1)

        def launch():
            result = _c6._fused_scalar_route_copy[grid](
                input_ptr, gateup_input_ptr, src2dst_ptr, topk, hidden_size,
                BLOCK_SIZE=2048, K=K, **copy_options)
            return _c6._c5._retained._Stages("extended_fused_scalar_route_copy", copy=result)

        launch.workspace = ()
        launch.dynamic_routing = True
        return launch


deepep_permute_triton_kernel_opt = _Pipeline()
