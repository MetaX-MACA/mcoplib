# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for the fused ``silu_and_mul_quant`` op.

Ported from ``vllm/tests/kernels/test_fused_quant_activation.py::test_silu_and_mul``.

For a row ``x`` of ``2 * d`` elements split into ``gate = x[..., :d]`` and
``up = x[..., d:]``, the op computes elementwise

    out[t, i] = fp8_e4m3(clamp(silu(gate) * up * (1 / scale), -448, 448))

``scale`` is a single-element float32 tensor holding the static per-tensor
dequantization scale, so the reference is the native ``SiluAndMul`` activation
followed by a static FP8 quantization with the same scale.

The op is exposed by mcoplib as ``torch.ops._C.silu_and_mul_quant``; it has no
Meta/FakeTensor implementation, so ``torch.library.opcheck`` is not used here.
"""

import pytest
import torch
import torch.nn.functional as F

import mcoplib._C  # noqa: F401  Registers torch.ops._C.silu_and_mul_quant.

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0

DTYPES = [torch.bfloat16, torch.float16]
NUM_TOKENS = [1, 17, 86, 1234, 3045]  # Arbitrary values for testing
HIDDEN_SIZES = [16, 48, 128, 1562, 4096]  # Arbitrary values for testing
SEEDS = [0]
CUDA_DEVICES = [
    f"cuda:{i}" for i in range(1 if torch.cuda.device_count() == 1 else 2)
]


def ref_impl(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Native SiluAndMul followed by static per-tensor FP8 quantization."""
    d = x.shape[-1] // 2
    act = F.silu(x[..., :d]) * x[..., d:]
    # The kernel computes `1 / scale` once and multiplies, so mirror that to
    # avoid spurious differences at FP8 rounding boundaries.
    inverted_scale = torch.reciprocal(scale)
    q = (act.to(torch.float32) * inverted_scale).clamp(-FP8_MAX, FP8_MAX)
    return q.to(FP8_DTYPE)


def ops_impl(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_shape = (*x.shape[:-1], x.shape[-1] // 2)
    out = torch.empty(out_shape, dtype=FP8_DTYPE, device=x.device)
    torch.ops._C.silu_and_mul_quant(out, x, scale)
    return out


def _fp8_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance in FP8 representable steps, comparing bit patterns as integers."""
    a = a.view(torch.uint8).to(torch.int16)
    b = b.view(torch.uint8).to(torch.int16)

    def ordered(x: torch.Tensor) -> torch.Tensor:
        sign = (x & 0x80) != 0
        return torch.where(sign, 0x80 - (x & 0x7F), 0x80 + (x & 0x7F))

    return torch.abs(ordered(a) - ordered(b))


def _assert_fp8_close(
    actual: torch.Tensor, expected: torch.Tensor, max_ulp: int = 1
) -> None:
    """Compare two FP8 tensors, allowing at most ``max_ulp`` representable steps.

    The kernel evaluates silu with device ``expf`` in float32 before rounding to
    the input dtype, while the reference uses ATen's activation kernel. On a few
    values per million the two land on opposite sides of an FP8 rounding
    boundary, so a one-step difference is expected; a real implementation error
    shifts many elements by far more than that.
    """
    assert actual.dtype == expected.dtype == FP8_DTYPE
    assert actual.shape == expected.shape

    dist = _fp8_ulp_distance(actual, expected)
    bad = dist > max_ulp
    if bad.any():
        n = bad.sum().item()
        idx = tuple(torch.nonzero(bad, as_tuple=False)[0].tolist())
        raise AssertionError(
            f"silu_and_mul_quant mismatch: {n}/{actual.numel()} elements are more "
            f"than {max_ulp} FP8 ulp away, worst={dist.max().item()}, first at "
            f"{idx}: actual={actual.to(torch.float32)[idx].item()} "
            f"expected={expected.to(torch.float32)[idx].item()}"
        )


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    """Reference parity for the shape/dtype matrix used by the vLLM test."""
    torch.cuda.set_device(device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Static dequant scale, drawn the same way as the upstream test.
    scale = torch.randn((1), device=device, dtype=torch.float32)
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)

    ref_out = ref_impl(x, scale)
    ops_out = ops_impl(x, scale)

    assert ops_out.dtype == FP8_DTYPE
    assert ref_out.shape == ops_out.shape == (num_tokens, hidden_size // 2)
    _assert_fp8_close(ops_out, ref_out)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_saturation(dtype: torch.dtype, device: str) -> None:
    """Values past FP8 range must saturate at +/-448 instead of wrapping."""
    torch.cuda.set_device(device)
    num_tokens, d = 64, 128
    scale = torch.tensor([1.0], device=device, dtype=torch.float32)

    # silu(x) ~ x for large positive x, so |act| ~ 1e4 here.
    x = torch.full((num_tokens, 2 * d), 1.0e4, dtype=dtype, device=device)
    out = ops_impl(x, scale)
    assert (out.to(torch.float32) == FP8_MAX).all()

    x = torch.full((num_tokens, 2 * d), -1.0e4, dtype=dtype, device=device)
    out = ops_impl(x, scale)
    # silu(-1e4) ~ 0, so gate * up underflows to ~0 rather than -448.
    assert (out.to(torch.float32).abs() < 1.0e-3).all()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_zero_input(dtype: torch.dtype, device: str) -> None:
    """All-zero input must produce all-zero FP8 output."""
    torch.cuda.set_device(device)
    scale = torch.tensor([4.0], device=device, dtype=torch.float32)
    x = torch.zeros(32, 256, dtype=dtype, device=device)

    out = ops_impl(x, scale)
    assert (out.to(torch.float32) == 0.0).all()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_scale_scaling(dtype: torch.dtype, device: str) -> None:
    """Halving the scale must halve the quantized values (no saturation)."""
    torch.cuda.set_device(device)
    torch.manual_seed(1234)

    x = torch.randn(128, 512, dtype=dtype, device=device) * 0.1

    scale = torch.tensor([2.0], device=device, dtype=torch.float32)
    out = ops_impl(x, scale)

    _assert_fp8_close(out, ref_impl(x, scale))
    assert not (out.to(torch.float32).abs() == FP8_MAX).any()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_multi_dim_input(dtype: torch.dtype, device: str) -> None:
    """The op flattens leading dims, so 3D inputs must match the reference."""
    torch.cuda.set_device(device)
    torch.manual_seed(7)

    scale = torch.tensor([1.0], device=device, dtype=torch.float32)
    x = torch.randn(2, 17, 256, dtype=dtype, device=device)

    ref_out = ref_impl(x, scale)
    ops_out = ops_impl(x, scale)

    assert ops_out.shape == (2, 17, 128)
    _assert_fp8_close(ops_out, ref_out)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_invalid_dtype(dtype: torch.dtype, device: str) -> None:
    """Only FP8 e4m3 outputs are accepted; other dtypes must be rejected."""
    torch.cuda.set_device(device)
    scale = torch.tensor([1.0], device=device, dtype=torch.float32)
    x = torch.randn(8, 64, dtype=dtype, device=device)

    out = torch.empty((8, 32), dtype=torch.float16, device=device)
    with pytest.raises(RuntimeError):
        torch.ops._C.silu_and_mul_quant(out, x, scale)
