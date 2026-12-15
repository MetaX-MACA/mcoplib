"""Unit test for mcoplib.fused_gelu.fused_apply_bias_gelu.

Regression coverage for the two defects fixed in this wrapper:
  * public entrance fused_apply_bias_gelu(t) raised TypeError (missing `bias`)
  * backward returned a single gradient for a two-input Function, so autograd
    failed with "returned an incorrect number of gradients (expected 2, got 1)"
    and the bias gradient was never produced

The CUDA kernel implements the tanh approximation of GELU, so the reference here
uses the same formula (an erf reference is ~4.7e-4 away and would misjudge fp32).

Shape grid: the bias length always follows `shape[-1]`, and the bias gradient is
reduced over every leading (broadcast) dimension, so the tests stay valid for any
rank >= 2.

Run: pytest unit_test/test_fused_apply_bias_gelu_autograd.py -q
"""

import math

import pytest
import torch

from mcoplib.fused_gelu import FusedBiasGelu, fused_apply_bias_gelu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SHAPES = [(1, 2, 8), (2, 4, 16), (1, 1, 64)]
_TOL = {torch.float32: (1e-5, 1e-6), torch.float16: (2e-3, 2e-3),
        torch.bfloat16: (1.6e-2, 1.6e-2)}
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def tanh_gelu_ref(x, b, dy=None):
    """fp64 reference of the tanh-approximate GELU (forward, or dL/dx if dy given)."""
    u = x.double() + b.double()
    t = torch.tanh(_SQRT_2_OVER_PI * (u + 0.044715 * u ** 3))
    if dy is None:
        return 0.5 * u * (1.0 + t)
    du = 0.5 * (1.0 + t) + 0.5 * u * (1.0 - t * t) * _SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * u * u)
    return dy.double() * du


def leading_dims(x):
    """Dimensions over which a [shape[-1]] bias is broadcast."""
    return tuple(range(x.dim() - 1))


def assert_close(got, ref, dtype, msg=""):
    rtol, atol = _TOL[dtype]
    torch.testing.assert_close(got.detach().double().cpu(), ref.double().cpu(),
                               rtol=rtol, atol=atol, msg=msg)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_public_one_arg_call_is_callable(shape, dtype):
    """Regression: pre-fix fused_apply_bias_gelu(x) raised TypeError."""
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device="cuda")
    x_ref = x.clone()

    out = fused_apply_bias_gelu(x)

    assert isinstance(out, torch.Tensor) and out.shape == x.shape
    assert torch.isfinite(out).all()
    torch.testing.assert_close(x, x_ref, rtol=0, atol=0)      # input untouched
    zero_bias = torch.zeros(shape[-1], dtype=dtype, device="cuda")
    assert_close(out, tanh_gelu_ref(x_ref, zero_bias), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_one_arg_equals_explicit_zero_bias(shape, dtype):
    """The default (bias=None) must be exactly "zero bias", not some other path."""
    torch.manual_seed(1)
    x = torch.randn(*shape, dtype=dtype, device="cuda")
    zero = torch.zeros(shape[-1], dtype=dtype, device="cuda")
    assert_close(fused_apply_bias_gelu(x), FusedBiasGelu.apply(x, zero), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_forward_with_explicit_bias(shape, dtype):
    torch.manual_seed(2)
    x = torch.randn(*shape, dtype=dtype, device="cuda")
    b = torch.randn(shape[-1], dtype=dtype, device="cuda") / 4
    x_ref, b_ref = x.clone(), b.clone()

    out = FusedBiasGelu.apply(x, b)

    assert out.shape == x.shape
    torch.testing.assert_close(x, x_ref, rtol=0, atol=0)
    torch.testing.assert_close(b, b_ref, rtol=0, atol=0)
    assert_close(out, tanh_gelu_ref(x_ref, b_ref), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_backward_returns_gradients_for_both_inputs(shape, dtype):
    """Regression: pre-fix autograd raised "expected 2, got 1" here."""
    torch.manual_seed(3)
    x = torch.randn(*shape, dtype=dtype, device="cuda").requires_grad_(True)
    b = (torch.randn(shape[-1], dtype=dtype, device="cuda") / 4).requires_grad_(True)
    dy = torch.ones_like(x)

    y = FusedBiasGelu.apply(x, b)
    grads = torch.autograd.grad(y, (x, b), dy)

    assert len(grads) == 2, "backward must return one gradient per forward input"
    gx, gb = grads
    expected = tanh_gelu_ref(x.detach(), b.detach(), dy)
    assert_close(gx, expected, dtype, "grad wrt input")
    # y = gelu(x + b): d/db is d/dx reduced over the broadcast dimensions
    assert_close(gb, expected.sum(leading_dims(x)), dtype, "grad wrt bias")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_backward_does_not_modify_inputs(shape, dtype):
    torch.manual_seed(4)
    x = torch.randn(*shape, dtype=dtype, device="cuda").requires_grad_(True)
    b = torch.randn(shape[-1], dtype=dtype, device="cuda").requires_grad_(True)
    x_ref, b_ref = x.detach().clone(), b.detach().clone()

    y = FusedBiasGelu.apply(x, b)
    torch.autograd.grad(y, (x, b), torch.ones_like(y))

    torch.testing.assert_close(x.detach(), x_ref, rtol=0, atol=0)
    torch.testing.assert_close(b.detach(), b_ref, rtol=0, atol=0)
