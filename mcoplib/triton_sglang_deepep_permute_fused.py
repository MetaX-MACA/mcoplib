# SPDX-License-Identifier: Apache-2.0
"""C6 candidate: classify and copy in one kernel inside the retained C5 guard."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import torch

from mcoplib.device_platform import uses_c500_strategy
import triton
import triton.language as tl


def _load_c5():
    path = Path(__file__).with_name("triton_sglang_deepep_permute_preprocess_config.py").resolve()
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


_c5 = _load_c5()


@triton.jit
def _fused_route_copy(input_ptr, output_ptr, src2dst, topk, hidden_size,
                      BLOCK_SIZE: tl.constexpr, K: tl.constexpr):
    token = tl.program_id(0)
    slots = tl.arange(0, K)
    destinations = tl.load(src2dst + token * topk + slots,
                           mask=slots < topk, other=-1)
    valid = (destinations >= 0) & (slots < topk)
    count = tl.sum(valid.to(tl.int32), axis=0)
    input_row = input_ptr + token * hidden_size
    out_dtype = output_ptr.dtype.element_ty
    if count == 1:
        destination = tl.max(tl.where(valid, destinations, -1), axis=0)
        output_row = output_ptr + destination * hidden_size
        columns = tl.arange(0, BLOCK_SIZE)
        for start in tl.range(0, hidden_size, BLOCK_SIZE):
            offsets = start + columns
            column_mask = offsets < hidden_size
            values = tl.load(input_row + offsets, mask=column_mask, other=0).to(out_dtype)
            tl.store(output_row + offsets, values, mask=column_mask)
    elif count > 1:
        output_rows = output_ptr + destinations * hidden_size
        for multi_start in tl.range(0, hidden_size, BLOCK_SIZE):
            multi_offsets = multi_start + tl.arange(0, BLOCK_SIZE)
            multi_mask = multi_offsets < hidden_size
            multi_values = tl.load(input_row + multi_offsets[None, :],
                                   mask=multi_mask[None, :], other=0).to(out_dtype)
            tl.store(output_rows[:, None] + multi_offsets[None, :], multi_values,
                     mask=multi_mask[None, :] & valid[:, None])


@triton.jit
def _fused_scalar_route_copy(input_ptr, gateup_input_ptr, src2dst_ptr, topk, hidden_size, BLOCK_SIZE: tl.constexpr, K: tl.constexpr):
    out_dtype = gateup_input_ptr.dtype.element_ty
    token = tl.program_id(0)
    input_row = input_ptr + token * hidden_size
    mapping_row = src2dst_ptr + token * topk
    count = 0
    single_dst = tl.full((), -1, tl.int64)
    for slot in tl.static_range(0, K):
        dst = tl.load(mapping_row + slot, mask=slot < topk, other=-1)
        valid = dst >= 0
        count += valid.to(tl.int32)
        single_dst = tl.where(valid, dst, single_dst)
    if count == 1:
        columns = tl.arange(0, BLOCK_SIZE)
        output_row = gateup_input_ptr + single_dst * hidden_size
        for start in tl.range(0, hidden_size, BLOCK_SIZE):
            offsets = start + columns
            mask = offsets < hidden_size
            values = tl.load(input_row + offsets, mask=mask, other=0).to(out_dtype)
            tl.store(output_row + offsets, values, mask=mask)
    elif count > 1:
        route_slots = tl.arange(0, K)
        multi_dst = tl.load(mapping_row + route_slots, mask=route_slots < topk, other=-1)
        multi_dst_mask = (multi_dst >= 0) & (route_slots < topk)
        multi_output_rows = gateup_input_ptr + multi_dst * hidden_size
        for multi_start in tl.range(0, hidden_size, BLOCK_SIZE):
            multi_offsets = multi_start + tl.arange(0, BLOCK_SIZE)
            multi_mask = multi_offsets < hidden_size
            multi_values = tl.load(input_row + multi_offsets[None, :], mask=multi_mask[None, :], other=0).to(out_dtype)
            tl.store(multi_output_rows[:, None] + multi_offsets[None, :], multi_values, mask=multi_mask[None, :] & multi_dst_mask[:, None])

class _Pipeline(_c5._Pipeline):
    COPY_BLOCK = 2048
    COPY_WARPS = 1
    CLASSIFICATION = "scalar"

    def prepare(self, grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                a1_scales_ptr, topk, hidden_size, BLOCK_SIZE, K, **options):
        tokens = input_ptr.shape[0]
        eligible = (
            input_ptr.is_cuda and input_ptr.ndim == 2 and gateup_input_ptr.ndim == 2
            and tokens >= 2048 and 2 * gateup_input_ptr.shape[0] <= 3 * tokens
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
            return super().prepare(
                grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                a1_scales_ptr, topk, hidden_size, BLOCK_SIZE=BLOCK_SIZE, K=K, **options)
        copy_block = self.COPY_BLOCK
        copy_kernel = (_fused_scalar_route_copy if self.CLASSIFICATION == "scalar"
                       else _fused_route_copy)
        copy_path = "fused_scalar_route_copy" if self.CLASSIFICATION == "scalar" else "fused_route_copy"
        copy_options = dict(options, num_warps=self.COPY_WARPS)

        def launch():
            result = copy_kernel[grid](
                input_ptr, gateup_input_ptr, src2dst_ptr, topk, hidden_size,
                BLOCK_SIZE=copy_block, K=K, **copy_options)
            return _c5._retained._Stages(copy_path, copy=result)

        launch.workspace = ()
        launch.dynamic_routing = True
        return launch


deepep_permute_triton_kernel_opt = _Pipeline()
