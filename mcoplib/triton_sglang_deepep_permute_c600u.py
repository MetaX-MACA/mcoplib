# SPDX-License-Identifier: Apache-2.0
"""DeepEP permute entries for the resolved xcore1600 strategy."""

import torch

from mcoplib.device_platform import uses_xcore1600_strategy
import triton
import triton.language as tl

from mcoplib.triton_sglang_deepep_permute_config import _Stages, _baseline
from mcoplib.triton_sglang_deepep_permute_fused import _fused_scalar_route_copy


@triton.jit
def _dual_route_copy(input_ptr, gateup_input_ptr, src2dst_ptr, topk, hidden_size, BLOCK_SIZE: tl.constexpr, K: tl.constexpr):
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
        if count == 2:
            # single_dst is the last valid index; xor recovers the other index.
            other_dst = tl.xor_sum(tl.where(multi_dst_mask, multi_dst, 0), axis=0) ^ single_dst
            pair_row0 = gateup_input_ptr + single_dst * hidden_size
            pair_row1 = gateup_input_ptr + other_dst * hidden_size
            pair_columns = tl.arange(0, BLOCK_SIZE)
            for pair_start in tl.range(0, hidden_size, BLOCK_SIZE):
                pair_offsets = pair_start + pair_columns
                pair_mask = pair_offsets < hidden_size
                pair_values = tl.load(input_row + pair_offsets, mask=pair_mask, other=0).to(out_dtype)
                tl.store(pair_row0 + pair_offsets, pair_values, mask=pair_mask)
                tl.store(pair_row1 + pair_offsets, pair_values, mask=pair_mask)
        else:
            multi_output_rows = gateup_input_ptr + multi_dst * hidden_size
            for multi_start in tl.range(0, hidden_size, BLOCK_SIZE):
                multi_offsets = multi_start + tl.arange(0, BLOCK_SIZE)
                multi_mask = multi_offsets < hidden_size
                multi_values = tl.load(input_row + multi_offsets[None, :], mask=multi_mask[None, :], other=0).to(out_dtype)
                tl.store(multi_output_rows[:, None] + multi_offsets[None, :], multi_values, mask=multi_mask[None, :] & multi_dst_mask[:, None])


class _Permute:
    def __init__(self, *, tune, fuse=False, min_fused_tokens=2048, max_fused_ratio=(3, 2),
                 copy_kernel=_fused_scalar_route_copy):
        self.tune = tune
        self.copy_kernel = copy_kernel
        self.fuse = fuse
        self.min_fused_tokens = min_fused_tokens
        self.max_fused_ratio = max_fused_ratio

    def prepare(self, grid, input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                a1_scales_ptr, topk, hidden_size, BLOCK_SIZE, K, **options):
        compatible = (
            self.tune and input_ptr.is_cuda and input_ptr.ndim == 2
            and gateup_input_ptr.ndim == 2
            and topk == K == 8 and hidden_size == 6144 and BLOCK_SIZE == 512
            and input_ptr.shape[1] == gateup_input_ptr.shape[1] == hidden_size
            and input_ptr.dtype == gateup_input_ptr.dtype == torch.bfloat16
            and src2dst_ptr.dtype == torch.int64
            and input_ptr.is_contiguous() and gateup_input_ptr.is_contiguous()
            and src2dst_ptr.is_contiguous()
            and input_ptr.device == gateup_input_ptr.device == src2dst_ptr.device
            and grid == (input_ptr.shape[0],)
            and src2dst_ptr.numel() == input_ptr.shape[0] * topk
            and options == {"num_warps": 8}
            and uses_xcore1600_strategy(input_ptr.device)
        )
        ratio_num, ratio_den = self.max_fused_ratio
        fused = (
            compatible and self.fuse and input_ptr.shape[0] >= self.min_fused_tokens
            and ratio_den * gateup_input_ptr.shape[0] <= ratio_num * input_ptr.shape[0]
        )
        if fused:
            def launch():
                result = self.copy_kernel[grid](
                    input_ptr, gateup_input_ptr, src2dst_ptr, topk, hidden_size,
                    BLOCK_SIZE=2048, K=K, num_warps=1)
                return _Stages("c600u_fused", copy=result)
        else:
            block_size = 2048 if compatible else BLOCK_SIZE
            launch_options = {"num_warps": 4} if compatible else options
            path = "c600u_tuned" if compatible else "baseline"

            def launch():
                result = _baseline[grid](
                    input_ptr, gateup_input_ptr, src2dst_ptr, topk_ids_ptr,
                    a1_scales_ptr, topk, hidden_size, BLOCK_SIZE=block_size,
                    K=K, **launch_options)
                return _Stages(path, baseline=result)

        launch.workspace = ()
        launch.dynamic_routing = fused
        return launch

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            return self.prepare(grid, *args, **kwargs)()
        return launch


original = _Permute(tune=False)
tuned = _Permute(tune=True)
deepep_permute_triton_kernel_opt = _Permute(tune=True, fuse=True)
lower_threshold = _Permute(tune=True, fuse=True, min_fused_tokens=1024)
density_160 = _Permute(tune=True, fuse=True, min_fused_tokens=1024, max_fused_ratio=(8, 5))
density_175 = _Permute(tune=True, fuse=True, min_fused_tokens=1024, max_fused_ratio=(7, 4))
tokens_768 = _Permute(tune=True, fuse=True, min_fused_tokens=768, max_fused_ratio=(7, 4))
tokens_512 = _Permute(tune=True, fuse=True, min_fused_tokens=512, max_fused_ratio=(7, 4))

dual_route = _Permute(tune=True, fuse=True, min_fused_tokens=512,
                      max_fused_ratio=(7, 4), copy_kernel=_dual_route_copy)
