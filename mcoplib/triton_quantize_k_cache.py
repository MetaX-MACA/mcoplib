"""Triton kernels for GLM FP8 MLA K-cache quantization."""

from typing import Optional, Tuple

import torch

from .triton_utils import HAS_TRITON, tl, triton
from ._k_cache_platform import (
    uses_c500_strategy as _uses_c500_strategy,
    uses_xcore1600_strategy as _uses_xcore1600_strategy,
)

try:
    from .triton_quantize_k_cache_gluon import _quantize_k_cache_gluon_kernel
except ImportError:
    _quantize_k_cache_gluon_kernel = None


try:
    from .triton_quantize_k_cache_gluon import _quantize_k_cache_no_rope_c500_kernel
except ImportError:
    _quantize_k_cache_no_rope_c500_kernel = None


try:
    from .triton_quantize_k_cache_gluon import _quantize_k_cache_two_shared_c500_kernel
except ImportError:
    _quantize_k_cache_two_shared_c500_kernel = None


try:
    from .triton_quantize_k_cache_c600u import _quantize_k_cache_c600u_kernel
except ImportError:
    _quantize_k_cache_c600u_kernel = None

try:
    from .triton_quantize_k_cache_c600u import _quantize_k_cache_raw_midrange_c600u_kernel
except ImportError:
    _quantize_k_cache_raw_midrange_c600u_kernel = None

try:
    from .triton_quantize_k_cache_c600u import _quantize_k_cache_group_c600u_kernel
except ImportError:
    _quantize_k_cache_group_c600u_kernel = None


try:
    from .triton_quantize_k_cache_c600u import _quantize_k_cache_decode_inline_c600u_kernel
except ImportError:
    _quantize_k_cache_decode_inline_c600u_kernel = None


try:
    from .triton_quantize_k_cache_c600u import _quantize_k_cache_decode_norope_c600u_kernel
except ImportError:
    _quantize_k_cache_decode_norope_c600u_kernel = None


try:
    from .triton_quantize_k_cache_c600u import _quantize_k_cache_decode_four_group_c600u_kernel
except ImportError:
    _quantize_k_cache_decode_four_group_c600u_kernel = None


DIM_NOPE = 512
DIM_ROPE = 64
GROUP_SIZE = 128
NUM_NOPE_GROUPS = DIM_NOPE // GROUP_SIZE
NOPE_PART_BYTES = DIM_NOPE + NUM_NOPE_GROUPS * 4
ROPE_PART_BYTES = DIM_ROPE * 2


def _fp8_dtype() -> torch.dtype:
    """Return the FP8 format used by the MLA cache byte layout."""
    return torch.float8_e4m3fn


def _single_token_num_warps(device: torch.device) -> int:
    # Keep the launch choice separate from the platform strategy predicate.
    return 1 if _uses_c500_strategy(device) else 4


@triton.jit
def _bounded_fp8_e4m3(values):
    # The caller has already clamped FP32 values to [-448, 448]. Round
    # normals by the discarded significand bits; subnormals have step 2^-9.
    bits = values.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    sign = (bits >> 24) & 0x80
    normal = ((magnitude + 0x7FFFF + ((magnitude >> 20) & 1)) >> 20) - 960
    subnormal = (tl.abs(values) + 16384.0).to(tl.int32, bitcast=True) - 0x46800000
    encoded = sign | tl.where(magnitude < 0x3C800000, subnormal, normal)
    return encoded.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _bounded_fp8_e4m3_magic(values):
    bits = values.to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    magic_bits = tl.maximum(bits & 0x7F800000, 0x3C800000) + 0x0A000000
    rounded_bits = (tl.abs(values) + magic_bits.to(tl.float32, bitcast=True)).to(tl.int32, bitcast=True)
    rounded = (rounded_bits & 0x7FFFFF) + (magic_bits >> 20) - 1128
    return (sign | rounded).to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _quantize_k_cache_fast_kernel(
    output_nope_q_ptr,
    output_nope_s_ptr,
    output_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    output_nope_q_stride_0: int,
    output_nope_s_stride_0: int,
    output_rope_stride_0: int,
    k_nope_stride_0: int,
    k_rope_stride_0: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BOUNDED_FP8: tl.constexpr = False,
):
    # two dimensions: axis 0: token dim
    # axis 1: block dim for the dimensions.
    token_id = tl.program_id(0)
    raw_block_id = tl.program_id(1)

    # The blocks will be divided into the nope and rope.
    if DIM_ROPE == 0 or raw_block_id < NUM_NOPE_BLOCKS:
        # a. quant nope
        effective_block_id = raw_block_id
        # get the offsets for the nope part in the hidden dim
        # [0..127] [128..255]
        # 0*128 + [0..127], 1*128 + [0..127],
        offs = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        mask = offs < DIM_NOPE
        # token_id * k_nope_stride_0  : is the token dim
        ptr = k_nope_ptr + token_id * k_nope_stride_0 + offs

        y = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        # the ref impl do not have a `tl.maximum(... eps)`, so we remove it here
        y_s = tl.max(tl.abs(y)) / FP8_MAX
        y_s_inv = 1.0 / y_s
        scaled = tl.clamp(y * y_s_inv, FP8_MIN, FP8_MAX)
        if BOUNDED_FP8:
            y_q = _bounded_fp8_e4m3(scaled)
        else:
            y_q = scaled.to(output_nope_q_ptr.dtype.element_ty)
        if DIM_ROPE == 0:
            # Packed FMA lowering can erase -0 during scaling. Nonnegative
            # scales let us restore the input sign without changing magnitude.
            bits = y_q.to(tl.uint8, bitcast=True)
            sign = ((y.to(tl.uint32, bitcast=True) >> 24) & 0x80).to(tl.uint8)
            y_q = (bits | sign).to(output_nope_q_ptr.dtype.element_ty, bitcast=True)
        # store the fp8 scaled part and the scales.
        dst_q_ptr = output_nope_q_ptr + token_id * output_nope_q_stride_0 + offs
        dst_s_ptr = (
            output_nope_s_ptr + token_id * output_nope_s_stride_0 + effective_block_id
        )

        tl.store(
            dst_q_ptr, y_q, mask=mask
        )
        tl.store(dst_s_ptr, y_s)
    else:
        # b. copy rope
        # pass the nope blocks
        effective_block_id = raw_block_id - NUM_NOPE_BLOCKS

        offs = effective_block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        mask = offs < DIM_ROPE

        src_ptr = k_rope_ptr + token_id * k_rope_stride_0 + offs
        dst_ptr = output_rope_ptr + token_id * output_rope_stride_0 + offs

        data = tl.load(src_ptr, mask=mask)
        tl.store(dst_ptr, data, mask=mask)


@triton.jit
def _quantize_k_cache_fast_kernel_optimized(
    output_nope_q_ptr,
    output_nope_s_ptr,
    output_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    num_tokens,
    output_nope_q_stride_0: int,
    output_nope_s_stride_0: int,
    output_rope_stride_0: int,
    k_nope_stride_0: int,
    k_rope_stride_0: int,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BOUNDED_FP8: tl.constexpr = False,
    RAW_NOPE_OUTPUT: tl.constexpr = False,
):
    if RAW_NOPE_OUTPUT:
        output_nope_s_ptr = (output_nope_q_ptr + 4 * GROUP_SIZE).to(tl.pointer_type(tl.float32))
        output_nope_q_ptr = output_nope_q_ptr.to(tl.pointer_type(tl.float8e4nv))

    token_block_id = tl.program_id(0)
    group_id = tl.program_id(1)

    token_offsets = token_block_id * BLOCK_M + tl.arange(0, BLOCK_M)
    group_offsets = group_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    token_mask = token_offsets < num_tokens

    input_offsets = (
        token_offsets[:, None] * k_nope_stride_0 + group_offsets[None, :]
    )
    values = tl.load(
        k_nope_ptr + input_offsets,
        mask=token_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    max_abs = tl.max(tl.abs(values), axis=1)
    if DIM_ROPE == 0:
        # Match the per-token no-RoPE path, including scale=0 for zero groups.
        scales = tl.div_rn(max_abs, FP8_MAX)
        inverse_scales = tl.div_rn(1.0, scales)
    else:
        scales = max_abs / FP8_MAX
        scales = tl.where(max_abs > 0.0, scales, 1.0)
        inverse_scales = 1.0 / scales
    scaled = tl.clamp(
        values * inverse_scales[:, None], FP8_MIN, FP8_MAX
    )
    if BOUNDED_FP8:
        quantized = _bounded_fp8_e4m3(scaled)
    else:
        quantized = scaled.to(output_nope_q_ptr.dtype.element_ty)
    if DIM_ROPE == 0:
        # Packed FMA lowering can erase the sign of a rounded zero.
        bits = quantized.to(tl.uint8, bitcast=True)
        sign = ((values.to(tl.uint32, bitcast=True) >> 24) & 0x80).to(tl.uint8)
        quantized = tl.where((bits & 0x7F) == 0, sign, bits).to(
            output_nope_q_ptr.dtype.element_ty, bitcast=True
        )

    output_q_offsets = (
        token_offsets[:, None] * output_nope_q_stride_0
        + group_offsets[None, :]
    )
    output_s_offsets = (
        token_offsets * output_nope_s_stride_0 + group_id
    )
    tl.store(
        output_nope_q_ptr + output_q_offsets,
        quantized,
        mask=token_mask[:, None],
    )
    tl.store(
        output_nope_s_ptr + output_s_offsets,
        scales,
        mask=token_mask,
    )

    if DIM_ROPE > 0:
        if group_id == 0:
            rope_offsets = tl.arange(0, DIM_ROPE)
            rope_input_offsets = (
                token_offsets[:, None] * k_rope_stride_0
                + rope_offsets[None, :]
            )
            rope_output_offsets = (
                token_offsets[:, None] * output_rope_stride_0
                + rope_offsets[None, :]
            )
            rope = tl.load(
                k_rope_ptr + rope_input_offsets,
                mask=token_mask[:, None],
                other=0.0,
            )
            tl.store(
                output_rope_ptr + rope_output_offsets,
                rope,
                mask=token_mask[:, None],
            )


@triton.jit
def _quantize_k_cache_all_groups_kernel(
    output_nope_q_ptr,
    output_nope_s_ptr,
    output_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    num_tokens,
    output_nope_q_stride_0: int,
    output_nope_s_stride_0: int,
    output_rope_stride_0: int,
    k_nope_stride_0: int,
    k_rope_stride_0: int,
    BLOCK_M: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BOUNDED_FP8: tl.constexpr = False,
    MAGIC_FP8: tl.constexpr = False,
):
    token_block_id = tl.program_id(0)
    token_offsets = token_block_id * BLOCK_M + tl.arange(0, BLOCK_M)
    nope_offsets = tl.arange(0, DIM_NOPE)
    token_mask = token_offsets < num_tokens

    input_offsets = (
        token_offsets[:, None] * k_nope_stride_0 + nope_offsets[None, :]
    )
    values = tl.load(
        k_nope_ptr + input_offsets,
        mask=token_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    values_grouped = tl.reshape(values, (BLOCK_M, NUM_GROUPS, GROUP_SIZE))
    max_abs = tl.max(tl.abs(values_grouped), axis=2)
    scales = max_abs / FP8_MAX
    safe_scales = tl.where(max_abs > 0.0, scales, 1.0)
    inverse_scales = 1.0 / safe_scales
    scaled_grouped = tl.clamp(
        values_grouped * inverse_scales[:, :, None], FP8_MIN, FP8_MAX
    )
    if BOUNDED_FP8:
        if MAGIC_FP8:
            quantized_grouped = _bounded_fp8_e4m3_magic(scaled_grouped)
        else:
            quantized_grouped = _bounded_fp8_e4m3(scaled_grouped)
    else:
        quantized_grouped = scaled_grouped.to(output_nope_q_ptr.dtype.element_ty)
    quantized = tl.reshape(quantized_grouped, (BLOCK_M, DIM_NOPE))

    output_q_offsets = (
        token_offsets[:, None] * output_nope_q_stride_0
        + nope_offsets[None, :]
    )
    group_offsets = tl.arange(0, NUM_GROUPS)
    output_s_offsets = (
        token_offsets[:, None] * output_nope_s_stride_0
        + group_offsets[None, :]
    )
    tl.store(
        output_nope_q_ptr + output_q_offsets,
        quantized,
        mask=token_mask[:, None],
    )
    tl.store(
        output_nope_s_ptr + output_s_offsets,
        safe_scales,
        mask=token_mask[:, None],
    )

    rope_offsets = tl.arange(0, DIM_ROPE)
    rope_input_offsets = (
        token_offsets[:, None] * k_rope_stride_0 + rope_offsets[None, :]
    )
    rope_output_offsets = (
        token_offsets[:, None] * output_rope_stride_0 + rope_offsets[None, :]
    )
    rope = tl.load(
        k_rope_ptr + rope_input_offsets,
        mask=token_mask[:, None],
        other=0.0,
    )
    tl.store(
        output_rope_ptr + rope_output_offsets,
        rope,
        mask=token_mask[:, None],
    )


def _allocate_outputs(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = k_nope.shape[0]
    if out is None:
        nope_part = torch.empty(
            (num_tokens, 1, NOPE_PART_BYTES), dtype=torch.uint8, device=k_nope.device
        )
        rope_part = torch.empty(
            (num_tokens, 1, ROPE_PART_BYTES), dtype=torch.uint8, device=k_rope.device
        )
    else:
        nope_part, rope_part = out
    nope_q = nope_part.narrow(-1, 0, DIM_NOPE).view(_fp8_dtype())
    nope_s = nope_part.narrow(-1, DIM_NOPE, NUM_NOPE_GROUPS * 4).view(torch.float32)
    rope = rope_part.view(torch.bfloat16)
    return nope_part, rope_part, nope_q, nope_s, rope


def _launch_single_token(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nope_part, rope_part, nope_q, nope_s, rope = _allocate_outputs(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    if num_tokens:
        _quantize_k_cache_fast_kernel[(num_tokens, NUM_NOPE_GROUPS + 1)](
            nope_q,
            nope_s,
            rope,
            k_nope,
            k_rope,
            nope_q.stride(0),
            nope_s.stride(0),
            rope.stride(0),
            k_nope.stride(0),
            k_rope.stride(0),
            NUM_NOPE_BLOCKS=NUM_NOPE_GROUPS,
            GROUP_SIZE=GROUP_SIZE,
            DIM_NOPE=DIM_NOPE,
            DIM_ROPE=DIM_ROPE,
            FP8_MIN=torch.finfo(_fp8_dtype()).min,
            FP8_MAX=torch.finfo(_fp8_dtype()).max,
            num_warps=_single_token_num_warps(k_nope.device),
        )
    return nope_part, rope_part


@triton.jit
def _quantize_k_cache_single_token_c600u_kernel(
    output_nope_q_ptr,
    output_nope_s_ptr,
    output_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    output_nope_q_stride_0: int,
    output_nope_s_stride_0: int,
    output_rope_stride_0: int,
    k_nope_stride_0: int,
    k_rope_stride_0: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    token_id = tl.program_id(0)
    block_id = tl.program_id(1)
    if DIM_ROPE == 0 or block_id < NUM_NOPE_BLOCKS:
        offsets = block_id * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        valid = offsets < DIM_NOPE
        values = tl.load(
            k_nope_ptr + token_id * k_nope_stride_0 + offsets,
            mask=valid, other=0.0,
        ).to(tl.float32)
        scales = tl.max(tl.abs(values)) / FP8_MAX
        inverse = 1.0 / scales
        quantized = tl.clamp(values * inverse, FP8_MIN, FP8_MAX).to(
            output_nope_q_ptr.dtype.element_ty
        )
        # C600-U packs the two multiplies into FMA(+0), which can erase
        # negative zero. Restore zero signs to match the original 4-warp path.
        bits = quantized.to(tl.uint8, bitcast=True)
        sign = ((values.to(tl.uint32, bitcast=True) >> 24) & 0x80).to(tl.uint8)
        bits = tl.where((bits & 0x7F) == 0, sign, bits)
        quantized = bits.to(output_nope_q_ptr.dtype.element_ty, bitcast=True)
        tl.store(output_nope_q_ptr + token_id * output_nope_q_stride_0 + offsets,
                 quantized, mask=valid)
        tl.store(output_nope_s_ptr + token_id * output_nope_s_stride_0 + block_id,
                 scales)
    else:
        offsets = (block_id - NUM_NOPE_BLOCKS) * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        valid = offsets < DIM_ROPE
        rope = tl.load(k_rope_ptr + token_id * k_rope_stride_0 + offsets, mask=valid)
        tl.store(output_rope_ptr + token_id * output_rope_stride_0 + offsets,
                 rope, mask=valid)


@triton.jit
def _quantize_k_cache_single_token_c600u_raw_kernel(
    output_nope_ptr,
    output_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    output_nope_q_stride_0: int,
    output_nope_s_stride_0: int,
    output_rope_stride_0: int,
    k_nope_stride_0: int,
    k_rope_stride_0: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # Interpret the packed byte buffers on device, keeping the U1b math intact.
    _quantize_k_cache_single_token_c600u_kernel(
        output_nope_ptr.to(tl.pointer_type(tl.float8e4nv)),
        (output_nope_ptr + DIM_NOPE).to(tl.pointer_type(tl.float32)),
        output_rope_ptr.to(tl.pointer_type(tl.bfloat16)),
        k_nope_ptr, k_rope_ptr,
        output_nope_q_stride_0, output_nope_s_stride_0, output_rope_stride_0,
        k_nope_stride_0, k_rope_stride_0,
        NUM_NOPE_BLOCKS, GROUP_SIZE, DIM_NOPE, DIM_ROPE, FP8_MIN, FP8_MAX,
    )


@triton.jit
def _quantize_k_cache_single_group_norope_c600u_kernel(
    output_ptr, input_ptr, input_stride: int,
):
    _quantize_k_cache_single_token_c600u_kernel(
        output_ptr.to(tl.pointer_type(tl.float8e4nv)),
        (output_ptr + 512).to(tl.pointer_type(tl.float32)),
        None, input_ptr, None, 528, 132, 0, input_stride, 0,
        NUM_NOPE_BLOCKS=4, GROUP_SIZE=128, DIM_NOPE=512, DIM_ROPE=0,
        FP8_MIN=-448.0, FP8_MAX=448.0,
    )


def _allocate_outputs_c600u_raw(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if out is not None:
        return out
    num_tokens = k_nope.shape[0]
    return (
        torch.empty((num_tokens, 1, NOPE_PART_BYTES), dtype=torch.uint8, device=k_nope.device),
        torch.empty((num_tokens, 1, ROPE_PART_BYTES), dtype=torch.uint8, device=k_rope.device),
    )


def _launch_single_token_c600u_raw(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nope_part, rope_part = _allocate_outputs_c600u_raw(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    if num_tokens:
        _quantize_k_cache_single_token_c600u_raw_kernel[(num_tokens, NUM_NOPE_GROUPS + 1)](
            nope_part, rope_part, k_nope, k_rope,
            nope_part.stride(0), nope_part.stride(0) // 4, rope_part.stride(0) // 2,
            k_nope.stride(0), k_rope.stride(0),
            NUM_NOPE_BLOCKS=NUM_NOPE_GROUPS,
            GROUP_SIZE=GROUP_SIZE,
            DIM_NOPE=DIM_NOPE,
            DIM_ROPE=DIM_ROPE,
            FP8_MIN=torch.finfo(_fp8_dtype()).min,
            FP8_MAX=torch.finfo(_fp8_dtype()).max,
            num_warps=1,
        )
    return nope_part, rope_part


def _launch_single_token_c600u(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # C600-U experiment: leave the original C500 launcher unchanged.
    nope_part, rope_part, nope_q, nope_s, rope = _allocate_outputs(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    if num_tokens:
        _quantize_k_cache_single_token_c600u_kernel[(num_tokens, NUM_NOPE_GROUPS + 1)](
            nope_q,
            nope_s,
            rope,
            k_nope,
            k_rope,
            nope_q.stride(0),
            nope_s.stride(0),
            rope.stride(0),
            k_nope.stride(0),
            k_rope.stride(0),
            NUM_NOPE_BLOCKS=NUM_NOPE_GROUPS,
            GROUP_SIZE=GROUP_SIZE,
            DIM_NOPE=DIM_NOPE,
            DIM_ROPE=DIM_ROPE,
            FP8_MIN=torch.finfo(_fp8_dtype()).min,
            FP8_MAX=torch.finfo(_fp8_dtype()).max,
            num_warps=1,
        )
    return nope_part, rope_part


def _launch_multi_token(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    block_m: Optional[int],
    num_warps: Optional[int],
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nope_part, rope_part, nope_q, nope_s, rope = _allocate_outputs(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    block_m = block_m if block_m is not None else (4 if num_tokens <= 4096 else 32)
    num_warps = num_warps if num_warps is not None else 1
    if num_tokens:
        grid = (triton.cdiv(num_tokens, block_m), NUM_NOPE_GROUPS)
        _quantize_k_cache_fast_kernel_optimized[grid](
            nope_q,
            nope_s,
            rope,
            k_nope,
            k_rope,
            num_tokens,
            nope_q.stride(0),
            nope_s.stride(0),
            rope.stride(0),
            k_nope.stride(0),
            k_rope.stride(0),
            BLOCK_M=block_m,
            GROUP_SIZE=GROUP_SIZE,
            DIM_ROPE=DIM_ROPE,
            FP8_MIN=torch.finfo(_fp8_dtype()).min,
            FP8_MAX=torch.finfo(_fp8_dtype()).max,
            num_warps=num_warps,
            # Larger tiles can spill with the integer rounding epilogue.
            BOUNDED_FP8=block_m <= 4 and _uses_c500_strategy(k_nope.device),
        )
    return nope_part, rope_part


def _launch_all_groups(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    block_m: int = 4,
    num_warps: int = 1,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nope_part, rope_part, nope_q, nope_s, rope = _allocate_outputs(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    kernel = (_quantize_k_cache_gluon_kernel
              if num_tokens > 32768 and _quantize_k_cache_gluon_kernel is not None
              and block_m == 4 and num_warps == 1
              and _uses_c500_strategy(k_nope.device)
              else _quantize_k_cache_all_groups_kernel)
    if num_tokens:
        kernel[(triton.cdiv(num_tokens, block_m),)](
            nope_q,
            nope_s,
            rope,
            k_nope,
            k_rope,
            num_tokens,
            nope_q.stride(0),
            nope_s.stride(0),
            rope.stride(0),
            k_nope.stride(0),
            k_rope.stride(0),
            BLOCK_M=block_m,
            NUM_GROUPS=NUM_NOPE_GROUPS,
            GROUP_SIZE=GROUP_SIZE,
            DIM_NOPE=DIM_NOPE,
            DIM_ROPE=DIM_ROPE,
            FP8_MIN=torch.finfo(_fp8_dtype()).min,
            FP8_MAX=torch.finfo(_fp8_dtype()).max,
            num_warps=num_warps,
            BOUNDED_FP8=_uses_c500_strategy(k_nope.device),
            MAGIC_FP8=24576 <= num_tokens <= 32768,
        )
    return nope_part, rope_part


def _launch_all_groups_c600u(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nope_part, rope_part, nope_q, nope_s, rope = _allocate_outputs(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    _quantize_k_cache_c600u_kernel[(triton.cdiv(num_tokens, 4),)](
        nope_q, nope_s, rope, k_nope, k_rope, num_tokens,
        nope_q.stride(0), nope_s.stride(0), rope.stride(0),
        k_nope.stride(0), k_rope.stride(0),
        BLOCK_M=4, NUM_GROUPS=NUM_NOPE_GROUPS, GROUP_SIZE=GROUP_SIZE,
        DIM_ROPE=DIM_ROPE,
        FP8_MIN=torch.finfo(_fp8_dtype()).min,
        FP8_MAX=torch.finfo(_fp8_dtype()).max, num_warps=1,
    )
    return nope_part, rope_part


def _launch_decode_inline_c600u(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nope_part, rope_part = _allocate_outputs_c600u_raw(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    _quantize_k_cache_decode_inline_c600u_kernel[(num_tokens, 3)](
        nope_part, rope_part, k_nope, k_rope,
        nope_part.stride(0), nope_part.stride(0) // 4,
        rope_part.stride(0) // 2, k_nope.stride(0), k_rope.stride(0),
        GROUP_SIZE=GROUP_SIZE, DIM_NOPE=DIM_NOPE, DIM_ROPE=DIM_ROPE,
        FP8_MIN=torch.finfo(_fp8_dtype()).min,
        FP8_MAX=torch.finfo(_fp8_dtype()).max, num_warps=1,
    )
    return nope_part, rope_part


def _launch_decode_four_group_c600u(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nope_part, rope_part = _allocate_outputs_c600u_raw(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    _quantize_k_cache_decode_four_group_c600u_kernel[(num_tokens, 2)](
        nope_part, rope_part, k_nope, k_rope,
        nope_part.stride(0), nope_part.stride(0) // 4,
        rope_part.stride(0) // 2, k_nope.stride(0), k_rope.stride(0),
        GROUP_SIZE=GROUP_SIZE, DIM_NOPE=DIM_NOPE, DIM_ROPE=DIM_ROPE,
        FP8_MIN=torch.finfo(_fp8_dtype()).min,
        FP8_MAX=torch.finfo(_fp8_dtype()).max, num_warps=1,
    )
    return nope_part, rope_part


def _launch_group_c600u(
    k_nope: torch.Tensor, k_rope: torch.Tensor,
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nope_part, rope_part = _allocate_outputs_c600u_raw(k_nope, k_rope, out)
    num_tokens = k_nope.shape[0]
    _quantize_k_cache_group_c600u_kernel[(triton.cdiv(num_tokens, 4), NUM_NOPE_GROUPS)](
        nope_part, nope_part, rope_part, k_nope, k_rope, num_tokens,
        nope_part.stride(0), nope_part.stride(0) // 4, rope_part.stride(0) // 2,
        k_nope.stride(0), k_rope.stride(0),
        BLOCK_M=4, GROUP_SIZE=GROUP_SIZE, DIM_ROPE=DIM_ROPE,
        FP8_MIN=torch.finfo(_fp8_dtype()).min,
        FP8_MAX=torch.finfo(_fp8_dtype()).max, RAW_OUTPUT=True, num_warps=1,
    )
    return nope_part, rope_part


def _allocate_outputs_no_rope(k_nope: torch.Tensor, out=None) -> Tuple[torch.Tensor, torch.Tensor]:
    if out is not None:
        return out
    num_tokens = k_nope.shape[0]
    return (
        torch.empty((num_tokens, 1, NOPE_PART_BYTES), dtype=torch.uint8, device=k_nope.device),
        torch.empty((num_tokens, 1, 0), dtype=torch.uint8, device=k_nope.device),
    )


def _launch_no_rope(
    k_nope: torch.Tensor,
    block_m: Optional[int],
    num_warps: Optional[int],
    out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_tokens = k_nope.shape[0]
    nope_part, rope_part = _allocate_outputs_no_rope(k_nope, out)
    if not num_tokens:
        return nope_part, rope_part

    default_config = block_m is None and num_warps is None
    use_xcore1600 = _uses_xcore1600_strategy(k_nope.device)
    if default_config and num_tokens <= 64 and use_xcore1600:
        if num_tokens >= 32 and _quantize_k_cache_decode_norope_c600u_kernel is not None:
            _quantize_k_cache_decode_norope_c600u_kernel[(num_tokens, 2)](
                nope_part, k_nope, k_nope.stride(0), num_warps=1,
            )
        else:
            _quantize_k_cache_single_group_norope_c600u_kernel[(num_tokens, NUM_NOPE_GROUPS)](
                nope_part, k_nope, k_nope.stride(0), num_warps=1,
            )
        return nope_part, rope_part

    fp8 = torch.finfo(_fp8_dtype())

    if (default_config and 1024 <= num_tokens <= 4096
            and _uses_c500_strategy(k_nope.device)
            and _quantize_k_cache_no_rope_c500_kernel is not None
            and _quantize_k_cache_two_shared_c500_kernel is not None):
        _quantize_k_cache_two_shared_c500_kernel[(triton.cdiv(num_tokens, 2),)](
            nope_part, k_nope, num_tokens, k_nope.stride(0), num_warps=1,
        )
        return nope_part, rope_part

    if (default_config and num_tokens >= 256
            and _uses_c500_strategy(k_nope.device)
            and _quantize_k_cache_no_rope_c500_kernel is not None):
        rows_per_program = 2 if num_tokens <= 4096 else 4
        _quantize_k_cache_no_rope_c500_kernel[(triton.cdiv(num_tokens, rows_per_program),)](
            nope_part, k_nope, num_tokens, k_nope.stride(0), BLOCK_M=rows_per_program, num_warps=1,
        )
        return nope_part, rope_part

    if (default_config and use_xcore1600 and 128 <= num_tokens < 512
            and _quantize_k_cache_raw_midrange_c600u_kernel is not None):
        rows_per_program = 2 if num_tokens <= 224 else 4
        _quantize_k_cache_raw_midrange_c600u_kernel[(triton.cdiv(num_tokens, rows_per_program),)](
            nope_part, k_nope, num_tokens, NOPE_PART_BYTES, k_nope.stride(0),
            BLOCK_M=rows_per_program, num_warps=1,
        )
        return nope_part, rope_part

    if (default_config and use_xcore1600 and num_tokens >= 512
            and _quantize_k_cache_c600u_kernel is not None):
        _quantize_k_cache_c600u_kernel[(triton.cdiv(num_tokens, 4),)](
            nope_part, None, None, k_nope, None, num_tokens,
            NOPE_PART_BYTES, NOPE_PART_BYTES // 4, 0, k_nope.stride(0), 0,
            BLOCK_M=4, NUM_GROUPS=NUM_NOPE_GROUPS, GROUP_SIZE=GROUP_SIZE,
            DIM_ROPE=0, FP8_MIN=fp8.min, FP8_MAX=fp8.max,
            NEGATIVE_ZERO_FMA=num_tokens >= 16384, RAW_NOPE_OUTPUT=True, num_warps=1,
        )
        return nope_part, rope_part

    if default_config and use_xcore1600 and 64 < num_tokens < 768:
        _quantize_k_cache_fast_kernel_optimized[
            (triton.cdiv(num_tokens, 4), NUM_NOPE_GROUPS)
        ](
            nope_part, None, None, k_nope, None, num_tokens,
            NOPE_PART_BYTES, NOPE_PART_BYTES // 4, 0, k_nope.stride(0), 0,
            BLOCK_M=4, GROUP_SIZE=GROUP_SIZE, DIM_ROPE=0,
            FP8_MIN=fp8.min, FP8_MAX=fp8.max, RAW_NOPE_OUTPUT=True, num_warps=1,
        )
        return nope_part, rope_part

    if (default_config and 65 <= num_tokens < 1024
            and _uses_c500_strategy(k_nope.device)):
        _quantize_k_cache_fast_kernel_optimized[(triton.cdiv(num_tokens, 4), NUM_NOPE_GROUPS)](
            nope_part, None, None, k_nope, None, num_tokens,
            NOPE_PART_BYTES, NOPE_PART_BYTES // 4, 0, k_nope.stride(0), 0,
            BLOCK_M=4, GROUP_SIZE=GROUP_SIZE, DIM_ROPE=0,
            FP8_MIN=fp8.min, FP8_MAX=fp8.max, RAW_NOPE_OUTPUT=True, num_warps=1,
        )
        return nope_part, rope_part

    nope_q = nope_part.view(_fp8_dtype())
    nope_s = nope_part.narrow(-1, DIM_NOPE, NUM_NOPE_GROUPS * 4).view(torch.float32)
    # DIM_ROPE=0 removes the RoPE paths at compile time.
    args = (nope_q, nope_s, rope_part, k_nope, k_nope)
    strides = (NOPE_PART_BYTES, NOPE_PART_BYTES // 4, 0, k_nope.stride(0), 0)
    if default_config and num_tokens <= 64:
        _quantize_k_cache_fast_kernel[(num_tokens, NUM_NOPE_GROUPS)](
            *args, *strides, NUM_NOPE_BLOCKS=NUM_NOPE_GROUPS, GROUP_SIZE=GROUP_SIZE,
            DIM_NOPE=DIM_NOPE, DIM_ROPE=0, FP8_MIN=fp8.min, FP8_MAX=fp8.max,
            BOUNDED_FP8=_uses_c500_strategy(k_nope.device),
            num_warps=_single_token_num_warps(k_nope.device),
        )
    else:
        block_m = 4 if block_m is None else block_m
        num_warps = 1 if num_warps is None else num_warps
        _quantize_k_cache_fast_kernel_optimized[
            (triton.cdiv(num_tokens, block_m), NUM_NOPE_GROUPS)
        ](
            *args, num_tokens, *strides, BLOCK_M=block_m, GROUP_SIZE=GROUP_SIZE,
            DIM_ROPE=0, FP8_MIN=fp8.min, FP8_MAX=fp8.max, num_warps=num_warps,
        )
    return nope_part, rope_part


def _normalize_and_validate_inputs(
    k_nope: torch.Tensor, k_rope: Optional[torch.Tensor], tile_size: int
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for quantize_k_cache_separate_optimized")

    # Kernels use only row strides and pointers; a singleton head needs no view.
    if not ((k_nope.ndim == 2 and k_nope.shape[1] == DIM_NOPE)
            or (k_nope.ndim == 3 and k_nope.shape[1:] == (1, DIM_NOPE))):
        raise ValueError(
            f"Expected k_nope shape [N, {DIM_NOPE}] or [N, 1, {DIM_NOPE}], "
            f"got {tuple(k_nope.shape)}"
        )
    if not k_nope.is_cuda:
        raise ValueError("k_nope and k_rope must be CUDA tensors")
    if k_nope.dtype != torch.bfloat16:
        raise TypeError("k_nope and k_rope must both have dtype torch.bfloat16")
    if k_rope is not None:
        if not ((k_rope.ndim == 2 or (k_rope.ndim == 3 and k_rope.shape[1] == 1))
                and k_rope.shape[-1] in (0, DIM_ROPE)):
            raise ValueError(
                f"Expected k_rope shape [N, R] or [N, 1, R] with R=0 or {DIM_ROPE}, "
                f"got {tuple(k_rope.shape)}"
            )
        if k_nope.shape[0] != k_rope.shape[0]:
            raise ValueError(
                "k_nope and k_rope must have the same number of tokens, got "
                f"{k_nope.shape[0]} and {k_rope.shape[0]}"
            )
        if k_nope.device != k_rope.device:
            raise ValueError("k_nope and k_rope must be on the same device")
        if k_rope.dtype != torch.bfloat16:
            raise TypeError("k_nope and k_rope must both have dtype torch.bfloat16")
        k_rope = k_rope.contiguous() if k_rope.shape[-1] else None
    if tile_size != GROUP_SIZE:
        raise ValueError(
            f"The optimized kernel requires tile_size={GROUP_SIZE}, got {tile_size}"
        )
    return k_nope.contiguous(), k_rope


def _quantize_input_byte_range(tensor: torch.Tensor) -> Tuple[int, int]:
    count = tensor.numel()
    if not count:
        return 0, 0
    start = tensor.data_ptr()
    if tensor.is_contiguous():
        return start, start + count * tensor.element_size()
    span = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return start, start + span * tensor.element_size()


def _validate_quantize_outputs(k_nope, k_rope, out, original_inputs):
    if not isinstance(out, tuple):
        raise TypeError("out must be a tuple of two tensors")
    if len(out) != 2:
        raise ValueError("out must contain the NoPE and RoPE buffers")
    num_tokens = k_nope.shape[0]
    device = k_nope.device
    widths = (NOPE_PART_BYTES, 0 if k_rope is None else ROPE_PART_BYTES)
    regions = []
    for index, (buffer, width, alignment, view_unit) in enumerate(zip(out, widths, (16, 2), (4, 2))):
        if not isinstance(buffer, torch.Tensor):
            raise TypeError(f"out[{index}] must be a Tensor")
        if buffer.dtype != torch.uint8:
            raise TypeError(f"out[{index}] must have dtype torch.uint8")
        if buffer.device != device:
            raise ValueError(f"out[{index}] must be on the input device")
        if buffer.shape != (num_tokens, 1, width):
            raise ValueError(f"out[{index}] must have shape {(num_tokens, 1, width)}")
        if not buffer.is_contiguous() or (num_tokens and width and buffer.stride() != (width, width, 1)):
            raise ValueError(f"out[{index}] requires standard contiguous layout")
        if num_tokens and width:
            start = buffer.data_ptr()
            if start % alignment or buffer.storage_offset() % view_unit:
                raise ValueError(f"out[{index}] has insufficient alignment")
            regions.append((start, start + num_tokens * width))
        else:
            regions.append((0, 0))
    a, b = regions
    if a[0] < b[1] and b[0] < a[1]:
        raise ValueError("out buffers must not overlap")
    if num_tokens:
        for source in original_inputs:
            if source is None:
                continue
            start, end = _quantize_input_byte_range(source)
            for left, right in regions:
                if left < end and start < right:
                    raise ValueError("out buffers must not overlap original inputs")
    return out


def quantize_k_cache_separate_optimized(
    k_nope: torch.Tensor,
    k_rope: Optional[torch.Tensor],
    tile_size: int = GROUP_SIZE,
    block_m: Optional[int] = None,
    num_warps: Optional[int] = None,
    *,
    out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize GLM MLA keys into separate NoPE and RoPE byte buffers.

    NoPE has shape ``[N, 512]`` or ``[N, 1, 512]``. RoPE has shape
    ``[N, R]`` or ``[N, 1, R]``, with R=64 or 0. Pass None for absent RoPE.
    The uint8 outputs have shapes ``[N, 1, 528]`` and ``[N, 1, 2 * R]``.
    Each NoPE row contains 512 E4M3FN bytes followed by four FP32 scales.
    The RoPE buffer holds the original BF16 bytes.

    With ``out=None``, allocate the output buffers. Otherwise ``out`` must be
    a pair of uint8 CUDA tensors with exactly the documented output shapes
    and standard contiguous row strides. For nonempty outputs the NoPE base
    must be 16-byte aligned and the RoPE base 2-byte aligned. Buffers may be
    disjoint views of the same storage, but must not overlap one another or
    the original inputs. The supplied tensors are returned and overwritten
    on each call. Callers control their lifetime when reusing them.
    """
    if block_m is not None and block_m not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError(f"Unsupported block_m={block_m}")
    if num_warps is not None and num_warps not in (1, 2, 4):
        raise ValueError(f"Unsupported num_warps={num_warps}")

    if out is not None:
        original_inputs = (k_nope, k_rope)
    k_nope, k_rope = _normalize_and_validate_inputs(k_nope, k_rope, tile_size)
    if out is not None:
        out = _validate_quantize_outputs(k_nope, k_rope, out, original_inputs)
        if not k_nope.shape[0]:
            return out
    if k_rope is None:
        return _launch_no_rope(k_nope, block_m, num_warps, out=out)
    num_tokens = k_nope.shape[0]

    if _uses_xcore1600_strategy(k_nope.device):
        if block_m is None and num_warps is None and num_tokens <= 64:
            if num_tokens >= 57 and _quantize_k_cache_decode_four_group_c600u_kernel is not None:
                return _launch_decode_four_group_c600u(k_nope, k_rope, out=out)
            if num_tokens >= 32 and _quantize_k_cache_decode_inline_c600u_kernel is not None:
                return _launch_decode_inline_c600u(k_nope, k_rope, out=out)
            return _launch_single_token_c600u_raw(k_nope, k_rope, out=out)
        if (block_m is None and num_warps is None and 1024 <= num_tokens < 2048
                and _quantize_k_cache_c600u_kernel is not None):
            return _launch_all_groups_c600u(k_nope, k_rope, out=out)
        if (block_m is None and num_warps is None and 65 <= num_tokens < 2048
                and _quantize_k_cache_group_c600u_kernel is not None):
            return _launch_group_c600u(k_nope, k_rope, out=out)
        if block_m is None and num_warps is None and 2048 <= num_tokens < 8192:
            if _quantize_k_cache_c600u_kernel is not None:
                return _launch_all_groups_c600u(k_nope, k_rope, out=out)
            return _launch_all_groups(k_nope, k_rope, block_m=4, num_warps=1, out=out)
        if (block_m is None and num_warps is None and num_tokens >= 8192
                and _quantize_k_cache_c600u_kernel is not None):
            return _launch_all_groups_c600u(k_nope, k_rope, out=out)


    if block_m is None and num_warps is None and num_tokens <= 64:
        return _launch_single_token(k_nope, k_rope, out=out)
    if block_m is None and num_warps is None and _uses_c500_strategy(k_nope.device):
        if 4096 < num_tokens <= 32768:
            return _launch_all_groups(k_nope, k_rope, block_m=2, num_warps=1, out=out)
    if block_m is None and num_warps is None and num_tokens >= 8192:
        return _launch_all_groups(k_nope, k_rope, out=out)
    return _launch_multi_token(k_nope, k_rope, block_m, num_warps, out=out)


__all__ = ["quantize_k_cache_separate_optimized"]
