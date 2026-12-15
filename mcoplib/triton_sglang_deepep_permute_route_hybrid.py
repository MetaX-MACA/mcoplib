# SPDX-License-Identifier: Apache-2.0
"""C500 per-token empty/partial/full route copy experiment; retain G64 fallback."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import torch

from mcoplib.device_platform import uses_c500_strategy
import triton
import triton.language as tl


def _load_retained():
    path = Path(__file__).with_name("triton_sglang_deepep_permute_token_order.py").resolve()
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


_retained = _load_retained()


_g64_copy = _retained._permuted_token_copy


@triton.jit
def _hybrid_route_copy(
    input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr, a1_scales_ptr,
    topk, hidden_size, tokens, GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, K: tl.constexpr,
):
    pid = tl.program_id(0)
    if GROUPS > 1:
        rows_per_group = tokens // GROUPS
        rectangle = rows_per_group * GROUPS
        permuted = (pid % GROUPS) * rows_per_group + pid // GROUPS
        pid = tl.where(pid < rectangle, permuted, pid)
    routes = src2dst_ptr + pid * topk
    d0 = tl.load(routes + 0)
    d1 = tl.load(routes + 1)
    d2 = tl.load(routes + 2)
    d3 = tl.load(routes + 3)
    d4 = tl.load(routes + 4)
    d5 = tl.load(routes + 5)
    d6 = tl.load(routes + 6)
    d7 = tl.load(routes + 7)
    any_valid = (d0 >= 0) | (d1 >= 0) | (d2 >= 0) | (d3 >= 0) | (d4 >= 0) | (d5 >= 0) | (d6 >= 0) | (d7 >= 0)
    all_valid = (d0 >= 0) & (d1 >= 0) & (d2 >= 0) & (d3 >= 0) & (d4 >= 0) & (d5 >= 0) & (d6 >= 0) & (d7 >= 0)
    if any_valid:
        if all_valid:
            # Reuse the retained full-fanout copy body, including G64 traversal.
            _g64_copy(input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                      a1_scales_ptr, topk, hidden_size, tokens, GROUPS=GROUPS,
                      BLOCK_SIZE=2048, K=K)
        else:
            offsets = tl.arange(0, BLOCK_SIZE)
            valid = offsets < hidden_size
            values = tl.load(input_ptr + pid * hidden_size + offsets,
                             mask=valid).to(gateup_input_ptr.dtype.element_ty)
            if d0 >= 0:
                tl.store(gateup_input_ptr + d0 * hidden_size + offsets,
                         values, mask=valid)
            if d1 >= 0:
                tl.store(gateup_input_ptr + d1 * hidden_size + offsets,
                         values, mask=valid)
            if d2 >= 0:
                tl.store(gateup_input_ptr + d2 * hidden_size + offsets,
                         values, mask=valid)
            if d3 >= 0:
                tl.store(gateup_input_ptr + d3 * hidden_size + offsets,
                         values, mask=valid)
            if d4 >= 0:
                tl.store(gateup_input_ptr + d4 * hidden_size + offsets,
                         values, mask=valid)
            if d5 >= 0:
                tl.store(gateup_input_ptr + d5 * hidden_size + offsets,
                         values, mask=valid)
            if d6 >= 0:
                tl.store(gateup_input_ptr + d6 * hidden_size + offsets,
                         values, mask=valid)
            if d7 >= 0:
                tl.store(gateup_input_ptr + d7 * hidden_size + offsets,
                         values, mask=valid)


class _Pipeline(_retained._Pipeline):
    DENSE_MIN_TOKENS = 1024
    DENSE_MAX_TOKENS = 16384

    def __init__(self, hybrid):
        super().__init__(64)
        self.hybrid = hybrid
        self.copy_block = 8192 if hybrid else 2048


    def prepare(self, grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                a1_scales_ptr, topk, hidden_size, BLOCK_SIZE, K, **options):
        original = super().prepare(
            grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
            a1_scales_ptr, topk, hidden_size, BLOCK_SIZE=BLOCK_SIZE, K=K, **options)
        if not self.hybrid:
            return original
        tokens = input_ptr.shape[0]
        eligible = (
            input_ptr.is_cuda and input_ptr.ndim == 2 and gateup_input_ptr.ndim == 2
            and self.DENSE_MIN_TOKENS <= tokens <= self.DENSE_MAX_TOKENS
            and 7 * tokens < 4 * gateup_input_ptr.shape[0] <= 9 * tokens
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
        copy_options = dict(options, num_warps=4)

        def launch():
            result = _hybrid_route_copy[grid](
                input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                a1_scales_ptr, topk, hidden_size, tokens, GROUPS=self.groups, BLOCK_SIZE=self.copy_block,
                K=K, **copy_options)
            return _retained._retained._c6._c5._retained._Stages("dense_hybrid_route_copy", baseline=result)

        launch.workspace = ()
        launch.dynamic_routing = True
        return launch


hybrid_kernel = _Pipeline(True)
control_kernel = _Pipeline(False)
deepep_permute_triton_kernel_opt = hybrid_kernel
