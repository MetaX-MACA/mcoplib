"""One MACA entry for inverse RoPE + grouped BF16 WO-A + INT8."""

import torch
import mcoplib.sgl_kernel  # Registers the AOT operator; never builds on import.

__all__ = ["fused_invrope_wo_a_bf16_int8_cuda"]


def fused_invrope_wo_a_bf16_int8_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    freqs_real: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run inverse RoPE, grouped WO-A and exact per-token INT8 on MACA.

    x is BF16 [T,8,4096], 1<=T<=32; weight is contiguous BF16 [8,1024,4096].
    x requires stride_d=1, non-overlapping positive token/group strides
    divisible by eight BF16 elements; x/weight require 16-byte alignment.
    freqs_real is contiguous FP32 [max_positions,64], storing interleaved
    cosine/sine pairs; positions is contiguous INT64 [T] with indices in
    [0,max_positions). All inputs must reside on the same device.

    T=2..16 consumes rotated BF16 packs internally and leaves x unchanged.
    Other T currently rotate each head's last 64 dimensions in x in place;
    copy x before those calls if its original values are still needed.
    NoPE values and storage padding are unchanged. x's storage span must not
    overlap weight/freqs_real/positions, which remain unchanged. There is no
    RoPE temporary. The operator schema conservatively marks x as mutable.
    T=1..8 couples RoPE, GEMV/GEMM and Quant in one cooperative kernel.
    T=9..16 fuses RoPE+GEMM followed by independent CUDA Quant.
    T=17..24 uses separate RoPE followed by fused GEMM+Quant;
    T=25..32 uses RoPE, GEMM and independent CUDA Quant.
    Returns contiguous INT8 [T,8192] and FP32 scales [T,1].
    """
    return torch.ops.sgl_kernel.fused_invrope_wo_a_bf16_int8_cuda(
        x, weight, freqs_real, positions
    )
