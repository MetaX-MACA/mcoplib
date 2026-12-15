# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Optional, Union

import pytest
import torch

try:
    import vllm._custom_ops as ops
except ImportError:  # vllm is optional for this repo; the low-level op is used.
    ops = None

try:
    from vllm.model_executor.layers.layernorm import RMSNorm
except ImportError:
    class RMSNorm(torch.nn.Module):
        """vLLM-compatible reference RMSNorm (forward_native only)."""

        def __init__(self, hidden_size: int, eps: float = 1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(hidden_size))
            self.variance_epsilon = eps

        def forward_native(self, x, residual=None):
            if residual is not None:
                x = x + residual
                residual = x
            # vLLM does the reduction in float32 for numerical stability; the
            # fused kernel does the same, so the reference must match it.
            x = x.to(torch.float32)
            variance = x.pow(2).mean(dim=-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.variance_epsilon)
            x = x.to(self.weight.dtype)
            x = self.weight * x
            if residual is not None:
                return x, residual
            return x

import mcoplib._C
import mcoplib.op as mcop_ops

DTYPES = [torch.bfloat16, torch.float]
QUANT_DTYPES = [torch.int8]
VEC_HIDDEN_SIZES = range(1024, 1030)
# Avoid combinatorial explosion with full Cartesian product
NUM_TOKENS_HIDDEN_SIZES = [
    *[(1, i) for i in [1, 64, *VEC_HIDDEN_SIZES, 5120, 5137]],
    *[(83, i) for i in [1, 1033, 2048, 5120]],
    *[(2048, i) for i in [1, 64, *VEC_HIDDEN_SIZES, 5137]],
    *[(4096, i) for i in [1, 64, 5137]],
]

ADD_RESIDUAL = [False, True]
SCALE_UBS = [True, False]
SEEDS = [0]
CUDA_DEVICES = [
    f"cuda:{i}" for i in range(1 if torch.cuda.device_count() == 1 else 2)
]

EPS = 1e-6

## Helpers
def scaled_int8_quant(
    input: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    azp: Optional[torch.Tensor] = None,
    symmetric: bool = True
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Quantize the input tensor to int8 and return the quantized tensor and scale, and maybe azp.

    Args:
        input: The input tensor to be quantized to int8.
        scale: Optional scaling factor for the int8 quantization.
            When not provided, we invoke dynamic-per-token quantization.
        azp: Optional zero-point for the int8 quantization.
            Must be provided for asymmetric quantization if `scale` is provided.
        symmetric: Whether to use symmetric quantization (scale only, azp ignored).

    Returns:
      tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]] : Output int8 tensor, scales, and optionally azp.
    """
    if scale is not None:
        # static-per-tensor quantization.
        assert symmetric == (
            azp
            is None), "azp must only be provided for asymmetric quantization."
        output = torch.round(input.float() / scale.float()).clamp(
            -128, 127).to(torch.int8)
        return output, scale, azp

    # Dynamic-per-token quantization, mirroring the fused kernel:
    #   scale = max(amax / 127, FLT_EPSILON), code = round(x / scale)
    # computed in pure PyTorch.  This used to call
    # torch.ops._C.dynamic_scaled_int8_quant, whose bf16 kernel faults on some
    # devices (Xnack/ATU fault in
    # dynamic_scaled_int8_quant_kernel<BFloat16, float>), and a reference
    # should not depend on the library under test anyway.
    input_f = input.float()
    absmax = input_f.abs().amax(dim=-1, keepdim=True)
    input_scales = (absmax / 127.0).clamp(min=torch.finfo(torch.float32).eps)
    output = torch.round(input_f * (1.0 / input_scales)).clamp(
        -128, 127).to(torch.int8)
    input_azp = (None if symmetric
                 else torch.zeros_like(input_scales, dtype=torch.int32))
    return output, input_scales, input_azp

def as_float32_tensor(x: Union[float, torch.tensor]) -> torch.tensor:
    return torch.as_tensor(x, dtype=torch.float32, device='cuda')


def ref_rms_norm(rms_norm_layer: RMSNorm,
                 x: torch.Tensor,
                 residual: Optional[torch.Tensor]) \
        -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    if residual is not None:
        residual = residual.clone()
        input_dtype = residual.dtype
        # The fused kernel adds x+residual in float32 and only rounds the
        # residual output back to the input dtype; mirror that here so the
        # normalized values (and hence the per-token scale) agree.
        out, residual = rms_norm_layer.forward_native(
            x.to(torch.float32), residual.to(torch.float32))
        residual = residual.to(input_dtype)
    else:
        out = rms_norm_layer.forward_native(x)

    return out, residual


def ref_dynamic_per_token_quant(rms_norm_layer: RMSNorm,
                                x: torch.Tensor,
                                quant_dtype: torch.dtype,
                                residual: Optional[torch.Tensor],
                                scale_ub: Optional[torch.Tensor]) \
        -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if scale_ub is not None:
        assert quant_dtype == torch.float8_e4m3fn

    # Norm
    torch_out, residual = ref_rms_norm(rms_norm_layer, x, residual)



    assert quant_dtype == torch.int8
    torch_out, scales, _ = scaled_int8_quant(torch_out)

    return torch_out, scales, residual


def ref_impl(rms_norm_layer: RMSNorm,
             x: torch.Tensor,
             quant_dtype: torch.dtype,
             residual: Optional[torch.Tensor],
             scale_ub: Optional[torch.Tensor]) \
        -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    return ref_dynamic_per_token_quant(rms_norm_layer, x, quant_dtype,
                                       residual, scale_ub)


def ops_dynamic_per_token_quant(weight: torch.Tensor,
                                x: torch.Tensor,
                                quant_dtype: torch.dtype,
                                residual: Optional[torch.Tensor],
                                scale_ub: Optional[torch.Tensor]) \
        -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if residual is not None:
        residual = residual.clone()

    output = torch.empty_like(x, dtype=quant_dtype)
    scales = torch.empty((x.numel() // x.shape[-1], 1),
                         device=x.device,
                         dtype=torch.float32)

    # The low-level operator writes result/scale/residual in place and its
    # schema returns nothing.
    torch.ops._C.rms_norm_dynamic_per_token_quant(output, x, weight, scales,
                                                  EPS, scale_ub, residual)
    return output, scales, residual


def ops_impl(weight: torch.Tensor,
             x: torch.Tensor,
             quant_dtype: torch.dtype,
             residual: Optional[torch.Tensor],
             scale_ub: Optional[torch.Tensor]) \
        -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    return ops_dynamic_per_token_quant(weight, x, quant_dtype, residual,
                                       scale_ub)


@pytest.mark.parametrize("num_tokens, hidden_size", NUM_TOKENS_HIDDEN_SIZES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@pytest.mark.parametrize("scale_ub", SCALE_UBS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_rms_norm(
    num_tokens: int,
    hidden_size: int,
    add_residual: bool,
    scale_ub: bool,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    torch.random.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.set_default_device(device)

    # The parametrization uses bools; normalize so "no scale_ub" really is
    # None (the OP rejects scale_ub for int8).
    if not scale_ub:
        scale_ub = None

    if scale_ub is not None and quant_dtype != torch.float8_e4m3fn:
        # skip
        return

    layer = RMSNorm(hidden_size, EPS).to(dtype=dtype)

    # Make weights
    layer.weight.data.normal_(mean=1.0, std=0.1)

    # Make inputs
    scale = 1 / (hidden_size)
    x = torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
    residual = torch.randn_like(x) * scale if add_residual else None
    if scale_ub is not None:
        rms_x, _ = ref_rms_norm(layer, x, residual)
        scale_ub = torch.mean(rms_x).to(dtype=torch.float32, device='cuda')

    ref_out, ref_scales, ref_residual = \
        ref_impl(layer, x, quant_dtype, residual, scale_ub)
    ops_out, ops_scales, ops_residual = \
        ops_impl(layer.weight, x, quant_dtype, residual, scale_ub)

    assert ref_out.dtype == quant_dtype
    assert ops_out.dtype == quant_dtype
    assert torch.allclose(ref_scales, ops_scales)
    if quant_dtype == torch.int8:
        # big atol to account for round-off errors.
        assert torch.allclose(ref_out, ops_out, atol=1)
    else:
        assert torch.allclose(ref_out.to(dtype=torch.float32),
                              ops_out.to(dtype=torch.float32))
    if add_residual:
        assert torch.allclose(ref_residual, ops_residual)

    output = torch.empty_like(x, dtype=quant_dtype)
    scales = torch.empty((x.numel() // x.shape[-1], 1),
                         device=x.device,
                         dtype=torch.float32)


## Regression tests for the local fixes

def _run_dynamic_per_token_quant(x, weight, residual=None,
                                 quant_dtype=torch.int8):
    num_tokens = x.numel() // x.shape[-1]
    output = torch.empty(num_tokens, x.shape[-1], dtype=quant_dtype,
                         device=x.device)
    scales = torch.empty((num_tokens, 1), dtype=torch.float32,
                         device=x.device)
    # The schema is ``-> ()``; the operator writes both tensors in place.
    torch.ops._C.rms_norm_dynamic_per_token_quant(
        output, x, weight, scales, EPS, None, residual)
    return output, scales


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("hidden_size,gap",
                         [(65, 4), (513, 4), (1024, 2)])
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@torch.inference_mode()
def test_rms_norm_dynamic_per_token_quant_input_row_stride(
        dtype, hidden_size, gap, add_residual):
    """Regression: the per-token scale must read the caller's input row.

    The kernel vectorizes only when ``hidden_size`` and the row stride are
    multiples of 4.  Otherwise ``compute_dynamic_per_token_scales`` takes the
    scalar path, which used the packed ``token_offset`` instead of the input
    row stride.  Every token then derived its scale from row 0, so a
    row-padded buffer produced wrong scales/codes for tokens 1..N-1 while the
    residual and output stay packed.
    """
    device = CUDA_DEVICES[0]
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_default_device(device)

    num_tokens = 6
    layer = RMSNorm(hidden_size, EPS).to(dtype=dtype)
    layer.weight.data.normal_(mean=1.0, std=0.1)

    scale = 1.0 / hidden_size
    padded = torch.randn(num_tokens, hidden_size + gap, dtype=dtype) * scale
    x = padded[:, :hidden_size]
    assert x.stride(0) == hidden_size + gap
    assert x.stride(-1) == 1
    # This combination must take the non-vectorized scalar path.
    assert hidden_size % 4 != 0 or (hidden_size + gap) % 4 != 0

    residual = (torch.randn(num_tokens, hidden_size, dtype=dtype) * scale
                if add_residual else None)
    ref_residual = residual.clone() if residual is not None else None
    ops_residual = residual.clone() if residual is not None else None

    ref_out, ref_scales, ref_residual = ref_impl(
        layer, x, torch.int8, ref_residual, None)
    ops_out, ops_scales = _run_dynamic_per_token_quant(
        x, layer.weight, ops_residual)

    assert ops_out.is_contiguous()
    torch.testing.assert_close(ops_scales, ref_scales, atol=1e-6, rtol=1e-5)
    # Codes may differ by one step due to the reference's rounding path.
    assert torch.allclose(ref_out, ops_out, atol=1)
    if add_residual:
        torch.testing.assert_close(ops_residual, ref_residual)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("add_residual", ADD_RESIDUAL)
@torch.inference_mode()
def test_rms_norm_dynamic_per_token_quant_int8_keeps_sign(dtype,
                                                          add_residual):
    """Deterministic regression for the ``float_to_int8_rn`` signedness fix.

    The helper used to hold its result in a ``uint32_t``.  The unsigned
    comparisons then sent every value in [0, 127] to -128 and every negative
    value to 127, i.e. a uniform positive row came back all -128.  A uniform
    row makes |value / scale| == 127 for every element, so the correct codes
    are exactly +127 / -127 and the bug is visible without any tolerance.
    """
    device = CUDA_DEVICES[0]
    torch.set_default_device(device)

    hidden_size = 1024
    num_tokens = 4

    x = torch.zeros(num_tokens, hidden_size, dtype=dtype)
    x[0] = 1.0
    x[1] = -1.0
    x[2, 0::2] = 1.0
    x[2, 1::2] = -1.0
    # Row 3 has amax 1.0, so 0.25 maps to 127 * 0.25 = 31.75 and rounds away
    # from zero to +-32; the quarter step stays clear of the 0.5 boundary.
    x[3, 0] = 1.0
    x[3, 1] = -1.0
    x[3, 2] = 0.25
    x[3, 3] = -0.25

    weight = torch.ones(hidden_size, dtype=dtype)
    residual = torch.zeros_like(x) if add_residual else None
    ops_residual = residual.clone() if residual is not None else None

    out, scales = _run_dynamic_per_token_quant(x, weight, ops_residual)
    torch.cuda.synchronize(device)

    codes = out.to(torch.int16)
    assert torch.all(codes[0] == 127), \
        f"uniform positive row got {codes[0].unique().tolist()}"
    assert torch.all(codes[1] == -127), \
        f"uniform negative row got {codes[1].unique().tolist()}"
    assert torch.all(codes[2, 0::2] == 127)
    assert torch.all(codes[2, 1::2] == -127)
    assert codes[3, 0] == 127
    assert codes[3, 1] == -127
    assert codes[3, 2] == 32
    assert codes[3, 3] == -32
    assert torch.all(codes[3, 4:] == 0)

    if add_residual:
        # Residual is written as x + residual; a zero residual keeps x.
        torch.testing.assert_close(ops_residual, x, atol=0.0, rtol=0.0)


# --- upstream dev: fp16 weight / scalar fallback regression --------------------

@pytest.mark.parametrize("out_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("has_residual", [False, True])
def test_smooth_quant_fp16_weight_scalar_fallback_regression(out_dtype, has_residual):
    x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.bfloat16, device="cuda")
    residual = torch.ones_like(x) if has_residual else None
    weight = torch.full((3,), 0.5, dtype=torch.float16, device="cuda")
    smooth = torch.full((3,), 0.5, dtype=torch.float16, device="cuda")
    out = torch.empty_like(x, dtype=out_dtype)
    scales = torch.empty((2, 1), dtype=torch.float32, device="cuda")
    after_res, after_norm = torch.empty_like(x), torch.empty_like(x)
    mcop_ops.rms_norm_dynamic_per_token_quant(
        out, x, weight, smooth, scales, 1e-6, after_res, after_norm, residual)
    z = x.float() + (residual.float() if residual is not None else 0)
    norm = z / torch.sqrt(z.square().mean(-1, keepdim=True) + 1e-6) * weight.float()
    val = norm * smooth.float()
    ref_scale = val.abs().amax(-1, keepdim=True) / 127.0
    ref = (torch.round(val / ref_scale).clamp(-127, 127).to(torch.int8)
           if out_dtype == torch.int8
           else (val / ref_scale).clamp(-448, 448).to(out_dtype))
    torch.testing.assert_close(after_res, z.to(x.dtype), rtol=0, atol=0)
    torch.testing.assert_close(after_norm, norm.to(x.dtype), rtol=0, atol=0)
    torch.testing.assert_close(scales, ref_scale, rtol=2e-6, atol=1e-9)
    torch.testing.assert_close(out.float(), ref.float(), rtol=0, atol=0)
