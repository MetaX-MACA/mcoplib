"""Explicit C500 lane ownership for the large-prefill FP8 cache kernel."""

import triton.experimental.gluon as gluon
import triton.experimental.gluon.language as gl


@gluon.jit
def _bounded_fp8_e4m3_gluon(values):
    bits = values.to(gl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    sign = (bits >> 24) & 0x80
    # At exponent E+20, an FP32 ULP equals an E4M3 ULP at exponent E.
    # Clamp E to -6 so the same addition also rounds FP8 subnormals.
    magic_bits = gl.maximum(magnitude & 0x7F800000, 0x3C800000) + 0x0A000000
    rounded_bits = (gl.abs(values) + magic_bits.to(gl.float32, bitcast=True)).to(gl.int32, bitcast=True)
    rounded = (rounded_bits & 0x7FFFFF) + (magic_bits >> 20) - 1128
    encoded = sign | rounded
    return encoded.to(gl.uint8).to(gl.float8e4nv, bitcast=True)


@gluon.jit
def _quantize_k_cache_gluon_kernel(
    output_nope_q_ptr, output_nope_s_ptr, output_rope_ptr,
    k_nope_ptr, k_rope_ptr, num_tokens,
    output_nope_q_stride_0: int, output_nope_s_stride_0: int,
    output_rope_stride_0: int, k_nope_stride_0: int, k_rope_stride_0: int,
    BLOCK_M: gl.constexpr, NUM_GROUPS: gl.constexpr, GROUP_SIZE: gl.constexpr,
    DIM_NOPE: gl.constexpr, DIM_ROPE: gl.constexpr,
    FP8_MIN: gl.constexpr, FP8_MAX: gl.constexpr,
    BOUNDED_FP8: gl.constexpr,
    MAGIC_FP8: gl.constexpr = False,
):
    # Four rows x four groups x four reduction lanes = 64 physical lanes.
    layout: gl.constexpr = gl.BlockedLayout([1, 1, 16], [4, 4, 4], [1, 1, 1], [2, 1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, layout))
    group_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, layout))
    column_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(0, layout))
    tokens = gl.program_id(0) * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    groups = gl.arange(0, NUM_GROUPS, layout=group_layout)
    columns = gl.arange(0, GROUP_SIZE, layout=column_layout)
    rows_3d = tokens.expand_dims(1).expand_dims(2)
    cols_3d = groups.expand_dims(0).expand_dims(2) * GROUP_SIZE + columns.expand_dims(0).expand_dims(0)
    mask = rows_3d < num_tokens
    values = gl.load(k_nope_ptr + rows_3d * k_nope_stride_0 + cols_3d, mask=mask, other=0.0).to(gl.float32)
    maximum = gl.max(gl.abs(values), axis=2)
    # Match the retained Triton lowering: hardware rcp(448), then multiply.
    denominator = gl.full((BLOCK_M, NUM_GROUPS), FP8_MAX, gl.float32, gl.SliceLayout(2, layout))
    reciprocal = gl.inline_asm_elementwise(
        "rcp_f32 $0, $1", constraints="=r,r", args=[denominator],
        dtype=gl.float32, is_pure=True, pack=1,
    )
    scales = gl.where(maximum > 0.0, maximum * reciprocal, 1.0)
    rope_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [1, 1], [1, 0])
    rope_rows = gl.program_id(0) * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, rope_layout))
    rope_cols = gl.arange(0, DIM_ROPE, layout=gl.SliceLayout(0, rope_layout))
    rope = gl.load(
        k_rope_ptr + rope_rows[:, None] * k_rope_stride_0 + rope_cols[None, :],
        mask=rope_rows[:, None] < num_tokens, other=0.0,
    )
    inverse = 1.0 / scales
    quantized = _bounded_fp8_e4m3_gluon(
        gl.minimum(gl.maximum(values * inverse.expand_dims(2), FP8_MIN), FP8_MAX)
    )
    gl.store(output_nope_q_ptr + rows_3d * output_nope_q_stride_0 + cols_3d, quantized, mask=mask)
    gl.store(
        output_nope_s_ptr + tokens.expand_dims(1) * output_nope_s_stride_0 + groups.expand_dims(0),
        scales, mask=tokens.expand_dims(1) < num_tokens,
    )
    gl.store(
        output_rope_ptr + rope_rows[:, None] * output_rope_stride_0 + rope_cols[None, :],
        rope, mask=rope_rows[:, None] < num_tokens,
    )


@gluon.jit
def _bounded_fp8_e4m3_no_rope_shared_exp(values):
    bits = values.to(gl.uint32, bitcast=True)
    exponent = gl.maximum((bits >> 23) & 0xff, 121)
    magic_bits = (exponent + 20) << 23
    rounded_bits = (gl.abs(values) + magic_bits.to(gl.float32, bitcast=True)).to(gl.uint32, bitcast=True)
    magnitude = (rounded_bits & 0x7fffff) + ((exponent - 121) << 3)
    return (((bits >> 24) & 0x80) | magnitude).to(gl.uint8).to(gl.float8e4nv, bitcast=True)


@gluon.jit
def _split_four_no_rope(values, BLOCK_M: gl.constexpr = 4):
    even, odd = gl.split(gl.reshape(values, (BLOCK_M, 4, 64, 2)))
    first, third = gl.split(gl.reshape(even, (BLOCK_M, 4, 32, 2)))
    second, fourth = gl.split(gl.reshape(odd, (BLOCK_M, 4, 32, 2)))
    return first, second, third, fourth


@gluon.jit
def _quantize_k_cache_no_rope_c500_kernel(
    output_ptr, input_ptr, num_tokens, input_stride: int, BLOCK_M: gl.constexpr = 4,
):
    # Two or four rows, four groups per row; eight or four reduction lanes.
    layout: gl.constexpr = gl.BlockedLayout([1, 1, 16], [2, 4, 8] if BLOCK_M == 2 else [4, 4, 4], [1, 1, 1], [2, 1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, layout))
    group_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, layout))
    column_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(0, layout))
    tokens = gl.program_id(0) * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    groups = gl.arange(0, 4, layout=group_layout)
    columns = gl.arange(0, 128, layout=column_layout)
    rows = tokens.expand_dims(1).expand_dims(2)
    cols = groups.expand_dims(0).expand_dims(2) * 128 + columns.expand_dims(0).expand_dims(0)
    values = gl.load(input_ptr + rows * input_stride + cols,
                     mask=rows < num_tokens, other=0.0).to(gl.float32)
    maximum = gl.max(gl.abs(values), 2)
    # No-RoPE follows the original per-token contract, including zero scales.
    scales = gl.fdiv(maximum, 448.0, ieee_rounding=True)
    inverse = gl.fdiv(1.0, scales, ieee_rounding=True)
    # Materialize -0.0 by bits so the packed FMA retains negative zero.
    neg_zero_bits = gl.full((BLOCK_M, 4, 128), 0x80000000, gl.uint32, layout)
    scaled = gl.fma(values, inverse.expand_dims(2),
                    neg_zero_bits.to(gl.float32, bitcast=True))
    clamped = gl.minimum(gl.maximum(scaled, -448.0), 448.0)
    if BLOCK_M == 4:
        quantized = _bounded_fp8_e4m3_no_rope_shared_exp(clamped)
    else:
        quantized = _bounded_fp8_e4m3_gluon(clamped)
    bits = quantized.to(gl.uint8, bitcast=True)
    b0, b1, b2, b3 = _split_four_no_rope(bits, BLOCK_M)
    packed = b0.to(gl.uint32) | (b1.to(gl.uint32) << 8) | (b2.to(gl.uint32) << 16) | (b3.to(gl.uint32) << 24)
    word_layout: gl.constexpr = gl.BlockedLayout([1, 1, 4], [2, 4, 8] if BLOCK_M == 2 else [4, 4, 4], [1, 1, 1], [2, 1, 0])
    word_row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, word_layout))
    word_group_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, word_layout))
    word_col_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(0, word_layout))
    word_rows = gl.convert_layout(tokens, word_row_layout).expand_dims(1).expand_dims(2)
    word_groups = gl.convert_layout(groups, word_group_layout).expand_dims(0).expand_dims(2)
    word_cols = word_groups * 32 + gl.arange(0, 32, layout=word_col_layout).expand_dims(0).expand_dims(0)
    gl.store(output_ptr.to(gl.pointer_type(gl.uint32)) + word_rows * 132 + word_cols,
             gl.convert_layout(packed, word_layout), mask=word_rows < num_tokens)
    gl.store((output_ptr + 512).to(gl.pointer_type(gl.float32)) + tokens.expand_dims(1) * 132 + groups.expand_dims(0),
             scales, mask=tokens.expand_dims(1) < num_tokens)


@gluon.jit
def _quantize_k_cache_two_shared_c500_kernel(
    output_ptr, input_ptr, num_tokens, input_stride: int,
):
    BLOCK_M: gl.constexpr = 2
    # A separate two-row entry leaves the retained four-row JIT unchanged.
    layout: gl.constexpr = gl.BlockedLayout([1, 1, 16], [2, 4, 8] if BLOCK_M == 2 else [4, 4, 4], [1, 1, 1], [2, 1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, layout))
    group_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, layout))
    column_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(0, layout))
    tokens = gl.program_id(0) * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    groups = gl.arange(0, 4, layout=group_layout)
    columns = gl.arange(0, 128, layout=column_layout)
    rows = tokens.expand_dims(1).expand_dims(2)
    cols = groups.expand_dims(0).expand_dims(2) * 128 + columns.expand_dims(0).expand_dims(0)
    values = gl.load(input_ptr + rows * input_stride + cols,
                     mask=rows < num_tokens, other=0.0).to(gl.float32)
    maximum = gl.max(gl.abs(values), 2)
    # No-RoPE follows the original per-token contract, including zero scales.
    scales = gl.fdiv(maximum, 448.0, ieee_rounding=True)
    inverse = gl.fdiv(1.0, scales, ieee_rounding=True)
    # Materialize -0.0 by bits so the packed FMA retains negative zero.
    neg_zero_bits = gl.full((BLOCK_M, 4, 128), 0x80000000, gl.uint32, layout)
    scaled = gl.fma(values, inverse.expand_dims(2),
                    neg_zero_bits.to(gl.float32, bitcast=True))
    clamped = gl.minimum(gl.maximum(scaled, -448.0), 448.0)
    quantized = _bounded_fp8_e4m3_no_rope_shared_exp(clamped)
    bits = quantized.to(gl.uint8, bitcast=True)
    b0, b1, b2, b3 = _split_four_no_rope(bits, BLOCK_M)
    packed = b0.to(gl.uint32) | (b1.to(gl.uint32) << 8) | (b2.to(gl.uint32) << 16) | (b3.to(gl.uint32) << 24)
    word_layout: gl.constexpr = gl.BlockedLayout([1, 1, 4], [2, 4, 8] if BLOCK_M == 2 else [4, 4, 4], [1, 1, 1], [2, 1, 0])
    word_row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, word_layout))
    word_group_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, word_layout))
    word_col_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(0, word_layout))
    word_rows = gl.convert_layout(tokens, word_row_layout).expand_dims(1).expand_dims(2)
    word_groups = gl.convert_layout(groups, word_group_layout).expand_dims(0).expand_dims(2)
    word_cols = word_groups * 32 + gl.arange(0, 32, layout=word_col_layout).expand_dims(0).expand_dims(0)
    gl.store(output_ptr.to(gl.pointer_type(gl.uint32)) + word_rows * 132 + word_cols,
             gl.convert_layout(packed, word_layout), mask=word_rows < num_tokens)
    gl.store((output_ptr + 512).to(gl.pointer_type(gl.float32)) + tokens.expand_dims(1) * 132 + groups.expand_dims(0),
             scales, mask=tokens.expand_dims(1) < num_tokens)
