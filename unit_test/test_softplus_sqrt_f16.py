"""Unit test for `mcoplib.op.softplus_sqrt_f16`.

Kernel contract:  out = sqrt(softplus(x)) in FP16.
    numel <= 1 MiB, non-contiguous, or a misaligned data pointer:
        at::sqrt(at::softplus(input)) -- ATen evaluates both in FP16, so the
        result is coarse for the tiny-value tail (verified: the same values
        come from CPU half-precision).
    otherwise:
        custom kernel, FP32 math with
        softplus(x) = x (x > 15), exp(x) (x < -15), log1p(exp(x)).

Two independent things are checked: the mathematical result against a stable
FP64 logaddexp reference (or the ATen FP16 result on the fallback branch), and
(in the graph case) that the launch reaches the caller's stream so a
capture/replay sees the new input.

The strided / misaligned / graph cases run in child processes: a launch that
faults or misses the capture can wedge the device, and the parent must be able
to time out and kill it.
"""

import importlib
import math
import os
import subprocess
import sys

import pytest
import torch

DEVICE = "cuda"
FP16_RTOL = 3e-3
FP16_ATOL = 2e-7

_BOUNDARIES = [-40.0, -20.0, -15.001, -15.0, -14.999, -2.0, -1.0, -0.5, 0.0,
               0.5, 1.0, 14.999, 15.0, 15.001, 20.0, 40.0]

PAD = 64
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
    """Import `name` (e.g. "mcoplib.op") and return a module/ops proxy."""
    return _ModuleProxy(importlib.import_module(name))


class Guarded:
    """A device tensor wrapped in an immutable guard region.

    The payload is copied into a sentinel-filled buffer; `unchanged()` asserts
    that neither the payload nor the surrounding sentinel bytes moved, so a
    write outside the declared extent fails loudly.
    """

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


def _values(n, pattern):
    if pattern == "zero":
        return torch.zeros(n, dtype=torch.float32)
    if pattern == "mixed":
        gen = torch.Generator().manual_seed(_seed(n, pattern) & 0xFFFF)
        return torch.randn(n, dtype=torch.float32, generator=gen) * 8.0
    if pattern == "boundaries":
        rep = torch.tensor(_BOUNDARIES, dtype=torch.float32)
        reps = (n + rep.numel() - 1) // rep.numel()
        return rep.repeat(reps)[:n]
    raise ValueError(pattern)


def _reference(x):
    """sqrt(logaddexp(0, x)) in FP64, from the stored FP16 values."""
    x64 = x.detach().to(torch.float16).to(torch.float64)
    softplus = torch.maximum(x64, torch.zeros_like(x64)) + torch.log1p(torch.exp(-x64.abs()))
    return torch.sqrt(softplus)


def _assert_close(got, want, label):
    got64 = got.detach().to(torch.float64).reshape(-1)
    want64 = want.detach().to(torch.float64).reshape(-1)
    if got64.numel() != want64.numel():
        raise AssertionError(f"{label}: got {got64.numel()} values, want {want64.numel()}")
    tol = FP16_ATOL + FP16_RTOL * want64.abs()
    bad = (got64 - want64).abs() > tol
    if bool(bad.any()):
        idx = int(bad.nonzero()[0].item())
        raise AssertionError(
            f"{label}: {int(bad.sum())} of {got64.numel()} values exceed "
            f"rtol={FP16_RTOL} atol={FP16_ATOL}; first at {idx}: "
            f"got {float(got64[idx]):.9g}, expected {float(want64[idx]):.9g}"
        )


def case(op, n, pattern, strided=False):
    """One correctness case; `strided` builds a non-contiguous FP16 input.

    The strided variant puts 7.5 in the gaps between the logical zeros, so an
    implementation that ignores the input strides and reads densely produces
    7.5-derived values instead of the softplus(0) constant.  A storage-offset
    view also leaves the pointer unaligned, which the vectorised kernel does not
    tolerate; large strided inputs therefore run in a child process whose fault
    cannot take the rest of the session down with it.
    """
    if strided and n > 1024 * 1024:
        _strided_child_case(n)
        return
    if strided and n > 0:
        base = torch.full((2 * n + 2,), 7.5, dtype=torch.float16, device=DEVICE)
        base[1:1 + 2 * n:2] = 0.0
        x = base[1:1 + 2 * n:2]
        assert not x.is_contiguous()
        ref = torch.zeros(n, dtype=torch.float16)
        before = base.clone()
        out = op(x)
        torch.cuda.synchronize()
        if not torch.equal(base, before):
            raise AssertionError("input storage was modified")
    else:
        ref = _values(n, pattern).to(torch.float16)
        x = ref.to(DEVICE).contiguous()
        before = x.clone()
        out = op(x)
        torch.cuda.synchronize()
        if not torch.equal(x.cpu(), before.cpu()):
            raise AssertionError("input was modified")

    if out.dtype != torch.float16:
        raise AssertionError(f"output dtype {out.dtype}, expected torch.float16")
    if out.shape != x.shape:
        raise AssertionError(f"output shape {tuple(out.shape)} != input {tuple(x.shape)}")

    label = f"softplus_sqrt_f16 n={n} pattern={pattern} strided={strided}"
    # The op contract has two branches:
    #   numel <= 1 MiB, non-contiguous, or a misaligned data pointer
    #       -> at::sqrt(at::softplus(x)) evaluated in FP16;
    #   otherwise the custom kernel does the FP32 math.
    # ATen's FP16 path is deliberately coarse for the tiny-value tail, so an
    # FP64 mathematical reference is only valid for the kernel branch.
    aten_path = (x.numel() <= 1024 * 1024 or not x.is_contiguous()
                 or x.data_ptr() % 16 != 0)
    if aten_path:
        want = torch.nn.functional.softplus(ref.to(torch.float16)).sqrt()
    else:
        want = _reference(ref)
    _assert_close(out.cpu(), want, label)


_STRIDED_CHILD = r"""
import math, sys, torch
import mcoplib.op as mop

n = int(sys.argv[1])
base = torch.full((2 * n + 2,), 7.5, dtype=torch.float16, device="cuda")
base[1:1 + 2 * n:2] = 0.0
x = base[1:1 + 2 * n:2]
before = base.clone()
out = mop.softplus_sqrt_f16(x)
torch.cuda.synchronize()
if not torch.equal(base, before):
    print("MODIFIED")
    sys.exit(4)
want = math.sqrt(math.log1p(math.exp(0.0)))
got = out.to(torch.float64)
bad = (got - want).abs() > 2e-7 + 3e-3 * abs(want)
if bool(bad.any()):
    print("MISMATCH", int(bad.sum()), float(got[0]))
    sys.exit(2)
print("OK")
sys.exit(0)
"""


def _strided_child_case(n, timeout=120):
    """Run the strided check in a child: a device fault must not poison pytest."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _STRIDED_CHILD, str(int(n))],
            cwd=os.getcwd(), capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise AssertionError(
            f"strided input n={n}: the launch did not finish within {timeout}s "
            "(child killed; the device queue stopped making progress)"
        )
    tail = " | ".join((proc.stdout + proc.stderr).strip().splitlines()[-4:])
    if proc.returncode == 0:
        return
    if proc.returncode == 2:
        raise AssertionError(
            f"strided input n={n}: the kernel read the gaps as data ({tail})"
        )
    if proc.returncode == 4:
        raise AssertionError(f"strided input n={n}: input storage was modified ({tail})")
    raise AssertionError(
        f"strided input n={n}: the call faulted the device (rc={proc.returncode}): {tail}"
    )


_MISALIGNED_CHILD = r"""
import sys, torch
import torch.nn.functional as F
import mcoplib.op as mop

n = int(sys.argv[1])
base = torch.full((n + 1,), 7.5, dtype=torch.float16, device="cuda")
x = base[1:]                       # contiguous, but data_ptr is 2-byte aligned
assert x.is_contiguous()
assert x.numel() > 1024 * 1024
assert x.data_ptr() % 16 != 0
before = base.clone()
out = mop.softplus_sqrt_f16(x)
torch.cuda.synchronize()
if not torch.equal(base, before):
    print("MODIFIED")
    sys.exit(4)
want = F.softplus(x).sqrt()
if not torch.equal(out, want):
    diff = (out.float() - want.float()).abs()
    print("MISMATCH", int((diff > 0).sum()), float(diff.max()))
    sys.exit(2)
print("OK")
sys.exit(0)
"""


def misaligned_case(n, timeout=120):
    """A contiguous view with an unaligned data pointer.

    The vectorised kernel loads float4, so a storage-offset view such as
    ``base[1:]`` must fall back to the ATen branch instead of faulting; the
    child process keeps a regression from poisoning the test session.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _MISALIGNED_CHILD, str(int(n))],
            cwd=os.getcwd(), capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise AssertionError(
            f"misaligned contiguous input n={n}: the launch did not finish "
            f"within {timeout}s (child killed; device queue stopped)"
        )
    tail = " | ".join((proc.stdout + proc.stderr).strip().splitlines()[-4:])
    if proc.returncode == 0:
        return
    if proc.returncode == 2:
        raise AssertionError(
            f"misaligned contiguous input n={n}: wrong values ({tail})")
    if proc.returncode == 4:
        raise AssertionError(
            f"misaligned contiguous input n={n}: input storage modified ({tail})")
    raise AssertionError(
        f"misaligned contiguous input n={n}: the call faulted the device "
        f"(rc={proc.returncode}): {tail}")


_GRAPH_CHILD = r"""
import math, sys, torch
import mcoplib.op as mop

n = int(sys.argv[1])
op = mop.softplus_sqrt_f16
stream = torch.cuda.Stream()
x = torch.zeros(n, dtype=torch.float16, device="cuda")
torch.cuda.synchronize()
with torch.cuda.stream(stream):
    op(x)                       # warm-up on the capture stream
stream.synchronize()

graph = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(graph, stream=stream):
        out = op(x)
except Exception as exc:
    print("CAPTURE_ERROR", type(exc).__name__, exc)
    sys.exit(3)

with torch.cuda.stream(stream):
    x.fill_(4.0)
graph.replay()
stream.synchronize()
want = math.sqrt(math.log1p(math.exp(4.0)))
got = float(out.cpu()[0].item())
if abs(got - want) > 2e-7 + 3e-3 * abs(want):
    print("STALE", got, want)
    sys.exit(2)
print("OK", got)
sys.exit(0)
"""


def graph_case(n, timeout=90):
    """Capture on a non-default stream, change the input, replay, compare.

    A launch that does not take the caller's stream is invisible to the
    capture: the replay keeps the old output.  Such a launch can also wedge the
    device, so this runs in a child process that the parent can kill.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _GRAPH_CHILD, str(int(n))],
            cwd=os.getcwd(), capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise AssertionError(
            f"graph capture/replay for n={n} did not finish within {timeout}s; "
            "the launch likely left the caller's stream (child killed)"
        )
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-4:]
    detail = " | ".join(tail)
    if proc.returncode == 0:
        return
    if proc.returncode == 2:
        raise AssertionError(
            f"graph replay for n={n} kept a stale output ({detail}); "
            "the launch did not use the caller's stream"
        )
    if proc.returncode == 3:
        raise AssertionError(
            f"graph capture on a non-default stream failed for n={n} ({detail})"
        )
    raise AssertionError(f"graph child for n={n} exited {proc.returncode}: {detail}")


pytestmark = pytest.mark.native_gpu


@pytest.fixture(scope="module")
def operation():
    return native_module("mcoplib.op").softplus_sqrt_f16


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 1024, 1048576, 1048577, 1048584])
@pytest.mark.parametrize("pattern", ["zero", "mixed", "boundaries"])
def test_scalar_vector_tail_and_dispatch_threshold(operation, n, pattern):
    case(operation, n, pattern)


@pytest.mark.parametrize("n", [33, 1048584])
def test_strided_input_reading(operation, n):
    case(operation, n, "zero", strided=True)


@pytest.mark.parametrize("n", [1048584])
def test_contiguous_misaligned_storage_offset(n):
    misaligned_case(n)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_large_non_fp16_rejected(operation, dtype):
    x = Guarded(torch.ones(1048584, dtype=dtype))
    with pytest.raises(RuntimeError):
        operation(x.tensor)
    x.unchanged()


@pytest.mark.parametrize("n", [1024, 1048584])
def test_nondefault_stream_graph_capture_and_replay(n):
    graph_case(n)
