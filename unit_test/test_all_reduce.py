"""Correctness tests and benchmark for mcoplib.op.all_reduce_max/sum.

The correctness cases mirror the red-issue test for all_reduce_max: the
operator reduces each row along the last dimension (it is not a cross-device
all-reduce).  Shapes cover the vector kernel (hidden % 8 == 0) and the scalar
kernel (hidden % 8 != 0); patterns cover zero, mixed-sign, all-negative and
values below the historical -9999 sentinel.  The output buffer is surrounded
by guard elements and the input must stay read-only.

Run the correctness tests with pytest, or the benchmark directly:

    python -m pytest unit_test/test_all_reduce.py -q
    python unit_test/test_all_reduce.py
"""
import pytest
import torch
from mcoplib.op import all_reduce_max
from mcoplib.op import all_reduce_sum


# ----------------------------------------------------------------- correctness
SHAPES = [(1, 4096), (3, 4104), (2, 4097)]
PATTERNS = ["zero", "mixed", "negative", "below_seed"]


def _input(shape, pattern):
    rows, cols = shape
    if pattern == "zero":
        return torch.zeros(shape, dtype=torch.bfloat16)
    if pattern == "mixed":
        return (torch.arange(rows * cols).view(shape) % 17 - 8).to(torch.bfloat16)
    if pattern == "negative":
        return (-(torch.arange(rows * cols).view(shape) % 9 + 1)).to(torch.bfloat16)
    # below_seed: every element is below the old -9999 sentinel.
    t = torch.full(shape, -32768.0, dtype=torch.bfloat16)
    t[:, -1] = -16384.0
    return t


def _check_row_max(cpu):
    """Run all_reduce_max on ``cpu`` and check values, guards and input."""
    expected = cpu.double().amax(-1).to(cpu.dtype)
    x = cpu.cuda()
    storage = torch.full((cpu.shape[0] + 2,), 123.0, dtype=x.dtype, device=x.device)
    out = storage[1:-1]
    out.fill_(float("nan"))

    all_reduce_max(x, out)

    assert torch.equal(out.cpu(), expected), (
        f"{tuple(cpu.shape)}: got {out.tolist()[:8]} expected {expected.tolist()[:8]}"
    )
    assert storage[0].item() == 123.0 and storage[-1].item() == 123.0, (
        "output guard elements were modified"
    )
    assert torch.equal(x.cpu(), cpu), "input was modified"


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "%dx%d" % s)
@pytest.mark.parametrize("pattern", PATTERNS)
def test_all_reduce_max_row_values(shape, pattern):
    _check_row_max(_input(shape, pattern))


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "%dx%d" % s)
@pytest.mark.parametrize("value", [-1.0e6, torch.finfo(torch.bfloat16).min])
def test_all_reduce_max_extreme_negative(shape, value):
    # A max reduction must return the real row maximum even when every element
    # is far below the historical finite sentinel (-9999 / -99999).
    _check_row_max(torch.full(shape, value, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int32])
def test_all_reduce_max_rejects_non_bf16(dtype):
    x = torch.ones(1, 4096, dtype=dtype, device="cuda")
    out = torch.empty(1, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="Only bfloat16"):
        all_reduce_max(x, out)


# ------------------------------------------------------------------- benchmark
def benchmark(func, args, warmup=2, rep=10):
    for _ in range(warmup):
        func(*args)
    start_event = [torch.cuda.Event(enable_timing=True) for i in range(rep)]
    end_event = [torch.cuda.Event(enable_timing=True) for i in range(rep)]
    for i in range(rep):
        start_event[i].record()
        func(*args)
        end_event[i].record()
    torch.cuda.synchronize()
    dur = torch.tensor(
        [s.elapsed_time(e) for s, e in zip(start_event, end_event)],
        dtype=torch.float,
    )
    return dur

def fwd_flash_max(input, output):
    all_reduce_max(input, output)

def fwd_flash_sum(input, output):
    all_reduce_sum(input, output)


def benchmark_all_reduce(m, n, dtype, warmup=10, rep=100):
    device = 'cuda'
    gating_out = torch.randn((m, n), dtype=dtype, device=device)
    output = torch.zeros(m, device=device, dtype=dtype)
    dur_infi = benchmark(fwd_flash_max, (gating_out, output), warmup, rep)
    print(f"fwd_flash_max: m={m}, n={n}, dtype={dtype}, infi={dur_infi.mean().item()}")

    dur_infi = benchmark(fwd_flash_sum, (gating_out, output), warmup, rep)
    print(f"fwd_flash_sum: m={m}, n={n}, dtype={dtype}, infi={dur_infi.mean().item()}")

if __name__ == "__main__":
    benchmark_all_reduce(4096, 4096, torch.bfloat16)
