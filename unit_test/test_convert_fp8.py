#!/usr/bin/env python3
"""Unit tests for convert_fp8.

Mirrors vLLM's tests/kernels/attention/test_cache.py::test_fp8_e4m3_conversion.

`torch.ops._C_cache_ops.convert_fp8(dst_cache, src_cache, scale,
kv_cache_dtype)` converts block by block, using `src_cache.stride(0)` as the
block stride:

    float / half / bf16 -> uint8 :  dst = E4M3(src / scale)     (RN, satfinite)
    uint8 -> float / half / bf16 :  dst = E4M3_to_float(src) * scale

`kv_cache_dtype` must be "fp8" or "fp8_e4m3": the "auto" branch dispatches to
`fp8::scaled_convert<..., kAuto>`, which has no implementation and falls into
`assert(false); __builtin_unreachable();` (see
op/vllm/quantization/w8a8/fp8/metax/quant_utils.cuh:291), so it is not tested.

The dequantizing direction is unusable on this hardware -- see
`_require_decode()` -- and those cases are reported as xfail rather than
silently dropped.

Run:
  pytest unit_test/test_convert_fp8.py -v
"""

import pytest
import torch

import mcoplib._C  # noqa: F401  registers torch.ops._C_cache_ops


def e4m3_decode_table(device: "torch.device | str") -> torch.Tensor:
    """256-entry OCP E4M3 (bias 7) -> float32 table; 0x7F/0xFF decode to NaN."""
    codes = torch.arange(256, dtype=torch.int32, device=device)
    exponent = (codes >> 3) & 0xF
    mantissa = (codes & 0x7).to(torch.float32)
    value = torch.where(
        exponent == 0,
        mantissa * 2.0**-9,  # subnormal: mantissa / 8 * 2^-6
        (1.0 + mantissa / 8.0) * torch.pow(2.0, exponent.to(torch.float32) - 7.0),
    )
    value = torch.where((codes & 0x80) != 0, -value, value)
    value[(codes & 0x7F) == 0x7F] = float("nan")
    return value


def _decode_works() -> bool:
    """Probe the uint8 -> float32 direction with one known byte (0x46 == 3.5)."""
    probe = torch.tensor([[0x46]], dtype=torch.uint8, device="cuda")
    out = torch.empty(1, 1, dtype=torch.float32, device="cuda")
    torch.ops._C_cache_ops.convert_fp8(out, probe, 1.0, "fp8")
    return bool(torch.isfinite(out).all()) and abs(float(out.item()) - 3.5) < 1e-3


def _require_decode() -> None:
    """xfail the dequantizing cases while the MACA fp8 decode is broken."""
    if not _decode_works():
        pytest.xfail(
            "fp8 -> float returns inf on MACA: __nv_cvt_fp8_to_halfraw maps to "
            "__maca_cvt_fp8_to_halfraw, whose __MACA_ARCH__ >= 890 branch "
            "(__maca_cvt_fp8x2_to_halfraw2 in common/maca_fp8.hpp) feeds the raw "
            "byte through __float2half and overflows. The conversion is in "
            "op/vllm/quantization/w8a8/fp8/metax/quant_utils.cuh:"
            "scaled_vec_conversion<float, uint8_t>."
        )


@torch.inference_mode()
def test_quantize_known_bytes() -> None:
    """Pin down exact E4M3 codes: zero, subnormal, normal, max and saturation."""
    device = "cuda"
    # 3 * 2**-10 sits exactly halfway between codes 0x01 and 0x02; round-half-
    # to-even must pick 0x02, so this case also catches a truncating converter.
    values = [
        0.0, 0.5, 1.0, 2.0, 3.5, -3.5,
        2.0**-9, 2.0**-6, 3 * 2.0**-10,
        448.0, 1e9, -1e9,
    ]
    expected = [
        0x00, 0x30, 0x38, 0x40, 0x46, 0xC6,
        0x01, 0x08, 0x02,
        0x7E, 0x7E, 0xFE,
    ]

    src = torch.tensor([values], dtype=torch.float32, device=device)
    dst = torch.empty(src.shape, dtype=torch.uint8, device=device)

    torch.ops._C_cache_ops.convert_fp8(dst, src, 1.0, "fp8")

    got = dst[0].tolist()
    assert got == expected, (
        "E4M3 codes differ: "
        + ", ".join(
            f"{v:g}->{g:#04x}(want {e:#04x})"
            for v, g, e in zip(values, got, expected)
            if g != e
        )
    )


@torch.inference_mode()
def test_quantize_applies_scale_before_saturating() -> None:
    """x / scale is evaluated first, so the clamp bounds x / scale, not x."""
    device = "cuda"
    src = torch.tensor(
        [[-224.0, -112.0, 112.0, 224.0]], dtype=torch.float32, device=device
    )
    dst = torch.empty(src.shape, dtype=torch.uint8, device=device)

    torch.ops._C_cache_ops.convert_fp8(dst, src, 0.5, "fp8")

    # Halving is exact, so these land on -448, -224, 224 and 448.
    assert dst[0].tolist() == [0xFE, 0xF6, 0x76, 0x7E]


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3"])
@pytest.mark.parametrize("scale", [1.0, 0.1])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize("shape", [(8, 16, 576), (8, 8, 64, 16)])
@torch.inference_mode()
def test_quantize(
    dtype: torch.dtype,
    shape: tuple,
    scale: float,
    kv_cache_dtype: str,
) -> None:
    device = "cuda"
    torch.manual_seed(0)
    # The kernel stores E4M3(x / scale), and E4M3 tops out at 448, so the input
    # range shrinks with the scale. |x| < 224 * scale keeps x / scale below 224,
    # i.e. the value set of the upstream test at scale = 1 and no saturation.
    limit = 224.0 * scale
    # In float32 first so the value set does not depend on uniform_() support
    # for the narrower dtypes.
    src = (
        torch.rand(shape, dtype=torch.float32, device=device) * 2 * limit - limit
    ).to(dtype)
    dst = torch.empty(shape, dtype=torch.uint8, device=device)

    torch.ops._C_cache_ops.convert_fp8(dst, src, scale, kv_cache_dtype)

    got = e4m3_decode_table(device)[dst.long()] * scale
    exp = src.float()
    # One half-step of E4M3 is |v| * 2**-4 for normals; subnormals bottom out at
    # 2**-9, so there the half-step is 2**-10 * scale.
    tol = exp.abs() * 2**-4 + 2**-10 * abs(scale) + 1e-6
    bad = ~((got - exp).abs() <= tol)  # also flags a NaN / inf decode
    if bool(bad.any()):
        worst = int((got - exp).abs().argmax())
        raise AssertionError(
            f"{int(bad.sum())}/{bad.numel()} elements beyond one E4M3 "
            f"half-step (scale={scale}): worst decoded="
            f"{got.flatten()[worst].item()} expected="
            f"{exp.flatten()[worst].item()} "
            f"byte={int(dst.flatten()[worst].item())}"
        )


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
@torch.inference_mode()
def test_dequantize(dtype: torch.dtype) -> None:
    device = "cuda"
    _require_decode()

    # Skip 0x7F / 0xFF, the two NaN encodings.
    codes = torch.tensor(
        [[0x00, 0x01, 0x08, 0x38, 0x46, 0x7E], [0x80, 0xC6, 0xFE, 0x30, 0x40, 0x02]],
        dtype=torch.uint8,
        device=device,
    )
    scale = 0.1
    dst = torch.empty(codes.shape, dtype=dtype, device=device)

    torch.ops._C_cache_ops.convert_fp8(dst, codes, scale, "fp8")

    exp = (e4m3_decode_table(device)[codes.long()] * scale).to(dtype)
    torch.testing.assert_close(dst, exp)


@pytest.mark.parametrize("head_size", [64, 80])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
@torch.inference_mode()
def test_round_trip(dtype: torch.dtype, head_size: int) -> None:
    """Upstream's case: quantize then dequantize, compare with the original."""
    device = "cuda"
    _require_decode()

    num_blocks, num_heads, block_size = 8, 8, 16
    shape = (num_blocks, num_heads, head_size, block_size)
    torch.manual_seed(0)
    cache = (
        torch.rand(shape, dtype=torch.float32, device=device) * 448.0 - 224.0
    ).to(dtype)

    cache_fp8 = torch.empty(shape, dtype=torch.uint8, device=device)
    torch.ops._C_cache_ops.convert_fp8(cache_fp8, cache, 1.0, "fp8")

    converted = torch.empty(shape, dtype=dtype, device=device)
    torch.ops._C_cache_ops.convert_fp8(converted, cache_fp8, 1.0, "fp8")

    torch.testing.assert_close(cache, converted, atol=0.001, rtol=0.1)
