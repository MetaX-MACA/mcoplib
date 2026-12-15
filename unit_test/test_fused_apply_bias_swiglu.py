"""Unit test for mcoplib.fused_bias_swiglu.fused_apply_bias_swiglu.

Regression coverage for the backward aliasing defect:
  * pre-fix `fused_bias_swiglu_bwd` did `at::Tensor grad_input = input;`, i.e. the
    backward overwrote the saved activation in place.  A single backward looked
    fine, but any second use of the same forward value (retain_graph, a second
    consumer, gradient checkpointing) returned garbage, and the caller's input
    tensor was silently destroyed.

The op keeps silu exact (fp32 math), so the fp64 reference below is the exact
analytic derivative.

Run: pytest unit_test/test_fused_apply_bias_swiglu_autograd.py -q
"""

import pytest
import torch

from mcoplib.fused_bias_swiglu import fused_apply_bias_swiglu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

LOW = [torch.float16, torch.bfloat16]
SHAPES = [(1, 2, 8), (2, 3, 24), (2, 1, 2056)]
_TOL = {torch.float32: (1e-5, 1e-6), torch.float16: (2e-3, 2e-3),
        torch.bfloat16: (1.6e-2, 1.6e-2)}


def swiglu_ref(x, dy=None):
    """fp64 SiLU(gate)*up; x[..., :h] is gate, x[..., h:] is up."""
    h = x.shape[-1] // 2
    gate, up = x[..., :h].double(), x[..., h:].double()
    sig = torch.sigmoid(gate)
    if dy is None:
        return gate * sig * up
    g = dy.double()
    return torch.cat([g * up * sig * (1.0 + gate * (1.0 - sig)), g * gate * sig], dim=-1)


def assert_close(got, ref, dtype, msg=""):
    rtol, atol = _TOL[dtype]
    torch.testing.assert_close(got.detach().double().cpu(), ref.double().cpu(),
                               rtol=rtol, atol=atol, msg=msg)


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("shape", SHAPES)
def test_forward_matches_reference(dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(*shape[:-1], shape[-1] * 2, dtype=dtype, device="cuda")
    x_ref = x.clone()

    y = fused_apply_bias_swiglu(x)

    assert y.shape == shape
    torch.testing.assert_close(x, x_ref, rtol=0, atol=0)
    assert_close(y, swiglu_ref(x_ref), dtype)


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("shape", SHAPES)
def test_single_backward_matches_reference(dtype, shape):
    torch.manual_seed(1)
    x = torch.randn(*shape[:-1], shape[-1] * 2, dtype=dtype, device="cuda").requires_grad_(True)
    dy = torch.randn(shape, dtype=dtype, device="cuda") / 2
    x_ref, dy_ref = x.detach().clone(), dy.clone()

    y = fused_apply_bias_swiglu(x)
    grad = torch.autograd.grad(y, x, dy)[0]

    assert_close(grad, swiglu_ref(x_ref, dy_ref), dtype)
    torch.testing.assert_close(dy, dy_ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("shape", [(1, 2, 8), (2, 3, 24)])
def test_backward_must_not_overwrite_input(dtype, shape):
    """Regression: pre-fix the saved activation was 100% overwritten by backward."""
    torch.manual_seed(2)
    x = torch.randn(*shape[:-1], shape[-1] * 2, dtype=dtype, device="cuda").requires_grad_(True)
    x_ref = x.detach().clone()
    dy = torch.ones(shape, dtype=dtype, device="cuda")

    y = fused_apply_bias_swiglu(x)
    grad = torch.autograd.grad(y, x, dy)[0]

    torch.testing.assert_close(x.detach(), x_ref, rtol=0, atol=0,
                               msg="backward must not destroy the saved activation")
    assert_close(grad, swiglu_ref(x_ref, dy), dtype)


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("shape", SHAPES)
def test_retained_graph_repeats_same_derivative(dtype, shape):
    """Regression: pre-fix the second backward read the clobbered activation."""
    torch.manual_seed(3)
    x = torch.randn(*shape[:-1], shape[-1] * 2, dtype=dtype, device="cuda").requires_grad_(True)
    dy = torch.ones(shape, dtype=dtype, device="cuda")
    x_ref = x.detach().clone()

    y = fused_apply_bias_swiglu(x)
    first = torch.autograd.grad(y, x, dy, retain_graph=True)[0].detach().clone()
    second = torch.autograd.grad(y, x, dy)[0].detach().clone()

    expected = swiglu_ref(x_ref, dy)
    assert_close(first, expected, dtype, "first backward")
    assert_close(second, expected, dtype, "second backward (retained graph)")
