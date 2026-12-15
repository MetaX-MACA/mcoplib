from typing import Tuple, Union
import torch
import mcoplib.op  as api

class FusedBiasGelu(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:

        output = api.fused_gelu_fwd(input,bias)
        ctx.save_for_backward(input,bias)
        return output

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> torch.Tensor:

        (input, bias) = ctx.saved_tensors

        gx = api.fused_gelu_bwd(input, grad_output, bias)
        gb = gx.sum(dim=tuple(range(gx.dim() - 1)))
        return gx, gb


def fused_apply_bias_gelu(
    t: torch.Tensor,
    bias: torch.Tensor = None,
) -> torch.Tensor:
    if bias is None:
        bias = torch.zeros(t.shape[-1], dtype=t.dtype, device=t.device)
    return FusedBiasGelu.apply(t, bias)
