# SPDX-License-Identifier: Apache-2.0
"""C500 dense-route token traversal experiments; retain the fused dispatch."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import torch

from mcoplib.device_platform import uses_c500_strategy
import triton
import triton.language as tl


def _load_dispatch():
    path = Path(__file__).with_name("triton_sglang_deepep_permute_dispatch.py").resolve()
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


_retained = _load_dispatch()


@triton.jit
def _permuted_token_copy(
    input_ptr,
    gateup_input_ptr,
    src2dst_ptr,
    topk_ids_ptr,
    a1_scales_ptr,
    topk,
    hidden_size,
    tokens,
    GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K: tl.constexpr
):
    OutDtype = gateup_input_ptr.dtype.element_ty
    pid = tl.program_id(0)
    if GROUPS > 1:
        rows_per_group = tokens // GROUPS
        rectangle = rows_per_group * GROUPS
        permuted = (pid % GROUPS) * rows_per_group + pid // GROUPS
        pid = tl.where(pid < rectangle, permuted, pid)
    offset_topk = tl.arange(0, K)
    mask_topk = offset_topk < topk

    src2dst_ptr = src2dst_ptr + pid * topk
    input_ptr = input_ptr + pid * hidden_size

    dst_idx = tl.load(src2dst_ptr + offset_topk, mask=mask_topk, other=-1)
    dst_mask = dst_idx >= 0 and mask_topk

    out_ptrs = gateup_input_ptr + dst_idx * hidden_size

    for start_offset in tl.range(0, hidden_size, BLOCK_SIZE):
        offset_block = start_offset + tl.arange(0, BLOCK_SIZE)
        mask_block = offset_block < hidden_size

        input_data = tl.load(input_ptr + offset_block[None, :], mask=mask_block[None, :]).to(OutDtype)
        tl.store((out_ptrs[:, None] + offset_block[None, :]), input_data, mask=(mask_block[None, :] and dst_mask[:, None]))


class _Pipeline(_retained._Pipeline):
    DENSE_MIN_TOKENS = 1024
    DENSE_MAX_TOKENS = 16384

    def __init__(self, groups):
        self.groups = groups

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
            result = _permuted_token_copy[grid](
                input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                a1_scales_ptr, topk, hidden_size, tokens, GROUPS=self.groups, BLOCK_SIZE=2048,
                K=K, **copy_options)
            return _retained._c6._c5._retained._Stages("dense_permuted_token_copy", baseline=result)

        launch.workspace = ()
        launch.dynamic_routing = True
        return launch


g16_kernel = _Pipeline(16)
g64_kernel = _Pipeline(64)
control_kernel = _Pipeline(1)
deepep_permute_triton_kernel_opt = g64_kernel
