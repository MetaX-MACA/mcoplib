"""Unit test for `mcoplib.sgl_kernel.static_scaled_int8_quant`.

Contract:
    symmetric  : round-to-nearest-even of  f32(x) / scale   saturated to [-127, 127]
    asymmetric : round-to-nearest-even of  f32(x) / scale   saturated to int32,
                 then `+ zero_point`, then saturated to [-128, 127]

The reference is evaluated in float64 from the dtype-rounded inputs, so it does
not depend on any production operator.  A code that lands within the float32
evaluation uncertainty of a rounding boundary is accepted for either neighbour
(the vLLM and SGLang entries differ only in `x / scale` vs `x * (1/scale)`).
"""

import importlib

import pytest
import torch

pytestmark = pytest.mark.native_gpu

DEVICE = "cuda"
PAD = 64
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
# Covers the vectorised body, the scalar tail, and the per-hidden-size kernel
# families (block sizes 1024 / 256 / min(hidden, ...)).
STATIC_SHAPES = [(2, 32), (1, 64), (3, 256), (4, 257), (2, 1024)]

_EPS32 = 2.0 ** -23
_INT32_MIN = -(2 ** 31)
_INT32_MAX = 2 ** 31 - 1

_SENTINEL = {
    torch.float32: 1234.5,
    torch.float16: 1234.0,
    torch.bfloat16: 1234.0,
    torch.int8: 91,
    torch.uint8: 91,
    torch.int32: 1234567,
    torch.int64: 1234567,
}


class _ModuleProxy:
    """Resolve `module.op` first, then `torch.ops.<namespace>.op`.

    Ops declared with TORCH_LIBRARY live under `torch.ops.<namespace>` (not as
    module attributes), so importing the extension registers them but does not
    expose them as attributes.
    """

    def __init__(self, module):
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_namespace", module.__name__.rsplit(".", 1)[-1])

    def __getattr__(self, name):
        module = object.__getattribute__(self, "_module")
        try:
            return getattr(module, name)
        except AttributeError:
            pass
        namespace = getattr(torch.ops, object.__getattribute__(self, "_namespace"), None)
        target = getattr(namespace, name, None) if namespace is not None else None
        if target is not None:
            return target
        raise AttributeError(
            f"{module.__name__} has no attribute {name!r} and "
            f"torch.ops.{object.__getattribute__(self, '_namespace')}.{name} is not registered"
        )

    def __repr__(self):
        return f"<native module proxy for {object.__getattribute__(self, '_module').__name__}>"


def native_module(name):
    """Import `name` (e.g. "mcoplib._C") and return a module/ops proxy."""
    return _ModuleProxy(importlib.import_module(name))


class Guarded:
    """A device tensor wrapped in an immutable guard region."""

    def __init__(self, tensor):
        src = tensor.detach().to(DEVICE).contiguous()
        flat = src.reshape(-1)
        pad = PAD
        buf = torch.empty(flat.numel() + 2 * pad, dtype=src.dtype, device=DEVICE)
        buf.fill_(_SENTINEL.get(src.dtype, 0))
        buf[pad:pad + flat.numel()] = flat
        self._buf = buf
        self._expected = buf.clone()
        self._pad = pad
        self._numel = flat.numel()
        self.tensor = buf[pad:pad + flat.numel()].view(src.shape)

    def unchanged(self, label="guarded tensor"):
        torch.cuda.synchronize()
        if not torch.equal(self._buf, self._expected):
            diff = (self._buf != self._expected).nonzero().flatten().tolist()
            raise AssertionError(
                f"{label}: {len(diff)} element(s) changed, first at flat index "
                f"{diff[0]} (guard region is "
                f"[0,{self._pad}) and [{self._pad + self._numel},{self._pad * 2 + self._numel}))"
            )


def _seed(*parts):
    value = 0
    for part in parts:
        for ch in str(part):
            value = (value * 131 + ord(ch)) & 0x7FFFFFFF
    return value


def _values(dtype, shape, pattern, scale):
    gen = torch.Generator().manual_seed(_seed(dtype, shape, pattern, scale) & 0xFFFF)
    n = shape[0] * shape[1]
    if pattern == "mixed":
        x = torch.randn(n, dtype=torch.float32, generator=gen) * 3.0
    elif pattern == "ties":
        # Exact half-integer ratios (scale is a power of two, so the product is
        # exactly representable in every dtype here).
        k = (torch.arange(n, dtype=torch.float32) % 401) - 200
        x = (k + 0.5) * float(scale)
        x = torch.where(torch.arange(n) % 2 == 0, x, -x)
    elif pattern == "range":
        x = torch.linspace(-140.0, 140.0, n, dtype=torch.float32) * float(scale)
    elif pattern == "zero":
        x = torch.zeros(n, dtype=torch.float32)
    elif pattern == "large":
        # Beyond int32 after the scale division, still finite in the input dtype.
        big = torch.finfo(dtype).max
        x = torch.where(torch.arange(n) % 2 == 0,
                        torch.full((n,), float(big)),
                        torch.full((n,), -float(big)))
    else:
        raise ValueError(pattern)
    return x.reshape(shape).to(dtype)


def _ratio(values, scale):
    """float32 `x / scale`, exactly as both kernels compute it."""
    return (values.to(torch.float32) / float(scale))


def _reference_codes(values, scale, azp):
    ratio = _ratio(values, scale)
    if azp is None:
        return torch.round(ratio).clamp(-127.0, 127.0).to(torch.int64)
    q = torch.round(ratio.to(torch.float64))
    q = q.clamp(float(_INT32_MIN), float(_INT32_MAX)) + float(azp)
    return q.clamp(-128.0, 127.0).to(torch.int64)


def _assert_codes(got, want, ratio, azp, label):
    got = got.reshape(-1).to(torch.int64)
    want = want.reshape(-1).to(torch.int64)
    ratio = ratio.reshape(-1)
    bad = got != want
    if not bool(bad.any()):
        return
    # Allowed: the two neighbours of a rounding boundary, if the float32 ratio
    # is within 8*eps32*max(1,|ratio|) of that boundary.
    tol = 8.0 * _EPS32 * torch.clamp(ratio.abs(), min=1.0)
    lo = torch.minimum(got, want)
    boundary = lo.to(torch.float32) - float(0 if azp is None else azp) + 0.5
    near = (torch.maximum(got, want) - lo == 1) & ((ratio - boundary).abs() <= tol)
    real = bad & ~near
    if bool(real.any()):
        idx = int(real.nonzero()[0].item())
        raise AssertionError(
            f"{label}: {int(real.sum())} of {got.numel()} codes are wrong; first at "
            f"flat index {idx}: got {int(got[idx])}, expected {int(want[idx])} "
            f"(ratio {float(ratio[idx]):.9g}, azp {azp})"
        )


def int8_static(op, dtype, shape, pattern, scale, azp):
    """Run one static-scaled INT8 quantisation case and check every output."""
    values = _values(dtype, shape, pattern, scale)
    out = Guarded(torch.full(shape, 91, dtype=torch.int8))
    inp = Guarded(values)
    scl = Guarded(torch.tensor([float(scale)], dtype=torch.float32))
    zp = None if azp is None else Guarded(torch.tensor([int(azp)], dtype=torch.int32))

    op(out.tensor, inp.tensor, scl.tensor, None if zp is None else zp.tensor)
    torch.cuda.synchronize()

    got = out.tensor.detach().cpu()
    rounded = inp.tensor.detach().cpu()
    want = _reference_codes(rounded, scale, azp)
    _assert_codes(got, want, _ratio(rounded, scale), azp,
                  f"{op} {dtype} {shape} {pattern} scale={scale} azp={azp}")

    inp.unchanged("input")
    scl.unchanged("scale")
    if zp is not None:
        zp.unchanged("zero_point")


@pytest.fixture(scope="module")
def op():
    return native_module("mcoplib.sgl_kernel").static_scaled_int8_quant


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", STATIC_SHAPES)
@pytest.mark.parametrize("pattern", ["mixed", "ties", "range", "zero"])
@pytest.mark.parametrize("scale", [0.5, 2.0])
@pytest.mark.parametrize("azp", [None, -3, 17])
def test_rounding_saturation_and_zero_point(op, dtype, shape, pattern, scale, azp):
    int8_static(op, dtype, shape, pattern, scale, azp)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale", [2 ** -16, 1.0])
@pytest.mark.parametrize("azp", [None, -3, 17])
def test_finite_values_beyond_int32_conversion_range(op, dtype, scale, azp):
    int8_static(op, dtype, (2, 32), "large", scale, azp)


@pytest.mark.parametrize("field", ["input", "output", "scale_length", "zero_point_length"])
def test_explicit_host_rejections(op, field):
    x = Guarded(torch.ones((3, 64)))
    out = Guarded(torch.full((3, 64), 91, dtype=torch.int8))
    s = Guarded(torch.ones(2 if field == "scale_length" else 1))
    z = Guarded(torch.zeros(2 if field == "zero_point_length" else 1, dtype=torch.int32))
    xv = x.tensor[:, ::2] if field == "input" else x.tensor
    ov = out.tensor[:, ::2] if field == "output" else out.tensor
    with pytest.raises(RuntimeError):
        op(ov, xv, s.tensor, z.tensor)
    for obj in [x, out, s, z]:
        obj.unchanged()
