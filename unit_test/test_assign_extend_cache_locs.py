"""AOT cache-slot gather tests. Device-data failures run in isolated processes."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import mcoplib.op as ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/MACA")


def make_case(lengths, pool_len=257):
    lengths = torch.tensor(lengths, dtype=torch.int64)
    b = lengths.numel()
    # Non-sorted and repeated rows, nonzero offsets, signed conversion extremes.
    req = (torch.arange(b, dtype=torch.int64) * 7 + 11) % 19
    start = (torch.arange(b, dtype=torch.int64) * 13) % (pool_len - lengths + 1)
    pool = torch.arange(19 * pool_len, dtype=torch.int32).reshape(19, pool_len) - 2000
    if pool_len:
        pool[:, 0] = -(2**31)
        pool[:, -1] = 2**31 - 1
    end = start + lengths
    expected = torch.cat([pool[r, s:e].long() for r, s, e in zip(req, start, end)]) if b else torch.empty(0, dtype=torch.int64)
    inputs = [x.cuda() for x in (req, pool, start, end)]
    # Contiguous view with storage offset: check both output red zones.
    storage = torch.full((expected.numel() + 2,), -987654321, device="cuda", dtype=torch.int64)
    return inputs, storage, expected


def check_case(lengths, uniform=None, pool_len=257):
    inputs, storage, expected = make_case(lengths, pool_len)
    snapshots = [x.clone() for x in inputs]
    req, pool, start, end = inputs
    out = storage[1:-1]
    if uniform is None:
        ret = ops.assign_extend_cache_locs(req, pool, start, end, out, pool_len)
    else:
        ret = ops.assign_extend_cache_locs_uniform(req, pool, start, out, pool_len, uniform)
    assert ret is None
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    assert storage[0].item() == storage[-1].item() == -987654321
    for before, after in zip(snapshots, inputs):
        assert torch.equal(before, after)


@pytest.mark.parametrize("batch", [0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 129, 257])
@pytest.mark.parametrize("draft", [0, 1, 3, 5, 6, 8, 17])
def test_uniform(batch, draft):
    check_case([draft] * batch, uniform=draft)


@pytest.mark.parametrize("batch", [0, 1, 2, 4, 8, 16, 32, 64, 128, 129, 257])
@pytest.mark.parametrize("pattern", ["zero", "mixed", "random"])
def test_ragged(batch, pattern):
    gen = torch.Generator().manual_seed(42 + batch)
    lengths = ([0] * batch if pattern == "zero" else
               ([5, 0, 1, 7, 2] * ((batch + 4) // 5))[:batch] if pattern == "mixed" else
               torch.randint(0, 18, (batch,), generator=gen).tolist())
    check_case(lengths)


@pytest.mark.parametrize("lengths,pool_len", [
    ([5, 0, 1, 7, 2], 257), ([0, 0, 0], 0),
    ([257, 0, 257], 257), ([4097], 4097),
    ([257] * 32, 257), ([0, 4097, 1, 0], 8192),
])
def test_ragged_boundaries_and_long_intervals(lengths, pool_len):
    check_case(lengths, pool_len=pool_len)


@pytest.mark.parametrize("batch", [15, 17, 63, 65, 127])
def test_ragged_dispatch_boundaries(batch):
    check_case(([0, 1, 7, 0, 13] * ((batch + 4) // 5))[:batch])


@pytest.mark.parametrize("batch", [7, 15, 17, 31, 33, 63, 65, 127])
@pytest.mark.parametrize("draft", [1, 5, 6, 8])
def test_uniform_small_dispatch_boundaries(batch, draft):
    check_case([draft] * batch, uniform=draft)


@pytest.mark.parametrize("batch", [8, 9, 16, 64, 128])
def test_ragged_long_last_request(batch):
    check_case([0] * (batch - 1) + [4096], pool_len=8192)


@pytest.mark.parametrize("batch", [3, 5, 7, 9, 15, 16])
@pytest.mark.parametrize("length", [7, 8, 9, 63, 64, 65])
def test_ragged_prefetch_copy_boundaries(batch, length):
    # Mix empty intervals with both sides of the first 8/64-lane copy tile.
    check_case(([length, 0, length - 1] * ((batch + 2) // 3))[:batch])


@pytest.mark.parametrize("batch", [17, 31, 32, 33, 63, 64, 65, 66, 95, 96, 127, 128])
@pytest.mark.parametrize("pattern", ["even", "odd", "last_long"])
def test_ragged_wide_scan_and_pairs(batch, pattern):
    # Distinguish both members of each pair and cross each 16-lane row boundary.
    # Odd B leaves a final singleton pair; the other member must contribute zero.
    if pattern == "last_long":
        lengths = [0] * (batch - 1) + [4096]
    else:
        parity = 0 if pattern == "even" else 1
        lengths = [1 + i % 17 if i % 2 == parity else 0 for i in range(batch)]
    check_case(lengths, pool_len=8192)


@pytest.mark.parametrize("pool_len", [(1 << 25) - 1, 1 << 25])
def test_ragged_prefix_width_boundary(pool_len):
    # B * pool_len lies just below/above UINT32_MAX. Only touch the last
    # pool element: this tests dispatch and large offsets without huge output.
    batch = 128
    pool = torch.empty((1, pool_len), device="cuda", dtype=torch.int32)
    pool[0, -1] = -(2**31)
    req = torch.zeros(batch, device="cuda", dtype=torch.int64)
    start = torch.full_like(req, pool_len - 1)
    end = torch.full_like(req, pool_len)
    out = torch.empty_like(req)
    ops.assign_extend_cache_locs(req, pool, start, end, out, pool_len)
    torch.testing.assert_close(out.cpu(), torch.full((batch,), -(2**31), dtype=torch.int64), rtol=0, atol=0)


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("which", ["req", "pool", "start", "end", "out"])
@pytest.mark.parametrize("invalid", ["dtype", "cpu", "dim", "contiguous"])
def test_metadata_errors(uniform, which, invalid):
    if uniform and which == "end":
        pytest.skip("uniform has no end_offset")
    inputs, storage, _ = make_case([1, 1])
    values = dict(zip(["req", "pool", "start", "end"], inputs))
    values["out"] = storage[1:-1]
    t = values[which]
    if invalid == "dtype":
        t = t.float()
    elif invalid == "cpu":
        t = t.cpu()
    elif invalid == "dim":
        t = t.unsqueeze(0)
    else:
        t = torch.stack([t, t], dim=-1)[..., 0]
        assert not t.is_contiguous()
    values[which] = t
    with pytest.raises(RuntimeError):
        if uniform:
            ops.assign_extend_cache_locs_uniform(values["req"], values["pool"], values["start"], values["out"], 257, 1)
        else:
            ops.assign_extend_cache_locs(values["req"], values["pool"], values["start"], values["end"], values["out"], 257)


def test_scalar_shape_and_alias_errors():
    (req, pool, start, end), storage, _ = make_case([1, 1])
    out = storage[1:-1]
    for bad_pool_len in [-1, 256, 258]:
        with pytest.raises(RuntimeError, match="pool_len"):
            ops.assign_extend_cache_locs(req, pool, start, end, out, bad_pool_len)
    for bad_draft in [-1, -5]:
        with pytest.raises(RuntimeError, match="draft_token_num"):
            ops.assign_extend_cache_locs_uniform(req, pool, start, out, 257, bad_draft)
    with pytest.raises(RuntimeError, match="shape"):
        ops.assign_extend_cache_locs_uniform(req, pool, start, out[:1], 257, 1)
    with pytest.raises(RuntimeError, match="start_offset"):
        ops.assign_extend_cache_locs(req, pool, start[:1], end, out, 257)
    with pytest.raises(RuntimeError, match="end_offset"):
        ops.assign_extend_cache_locs(req, pool, start, end[:1], out, 257)
    for alias in [req, start, end, pool.flatten()[:4].view(torch.int64)]:
        with pytest.raises(RuntimeError, match="memory location|overlap"):
            ops.assign_extend_cache_locs(req, pool, start, end, alias, 257)
    with pytest.raises(RuntimeError, match="empty"):
        ops.assign_extend_cache_locs(req[:0], pool, start[:0], end[:0], out, 257)


@pytest.mark.parametrize("uniform", [False, True])
def test_current_stream_graph_and_no_allocation(uniform):
    (req, pool, start, end), storage, expected = make_case([5] * 16)
    out = storage[1:-1]
    def call():
        if uniform:
            ops.assign_extend_cache_locs_uniform(req, pool, start, out, 257, 5)
        else:
            ops.assign_extend_cache_locs(req, pool, start, end, out, 257)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(10):
            call()
        assert torch.cuda.max_memory_allocated() == before
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            call()
        out.fill_(-1)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    # Replay must read current inputs, not values captured on the host.
    pool.add_(3)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu(), expected + 3, rtol=0, atol=0)


def test_zero_width_uniform():
    check_case([0, 0], uniform=0, pool_len=0)


def test_no_runtime_compiler(monkeypatch):
    # After normal module/runtime initialization, forbid launching a compiler
    # subprocess while visiting previously unused runtime shapes.
    def forbidden(*args, **kwargs):
        raise AssertionError("AOT operator attempted to spawn a subprocess")
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    for batch, draft in [(7, 2), (19, 9), (65, 11), (131, 33)]:
        check_case([draft] * batch, uniform=draft)
        check_case(([0, draft] * batch)[:batch])


def test_other_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two devices")
    (req, pool, start, end), storage, _ = make_case([1, 1])
    with pytest.raises(RuntimeError, match="same device"):
        ops.assign_extend_cache_locs(req.to("cuda:1"), pool, start, end, storage[1:-1], 257)
    with torch.cuda.device(1):
        ops.assign_extend_cache_locs(req, pool, start, end, storage[1:-1], 257)
    torch.cuda.synchronize(0)


DEVICE_ERRORS = [
    "negative_length", "end_oob", "start_negative", "request_oob", "end_narrowing", "second_chunk_negative",
    "out_short", "out_long", "empty_invalid", "empty_request_oob",
    "pipeline_negative", "pipeline_out_short", "uniform_oob",
    "paired_odd_negative", "paired_odd_request_oob", "wide_negative", "wide_out_short",
    "uniform_zero_invalid", "general_negative", "general_out_short", "single_negative", "single_out_short", "warp_negative", "warp_out_short",
]


def run_device_error(case):
    if case.startswith("general"):
        b = 129
    elif case.startswith("single"):
        b = 1
    elif case.startswith("warp") or case == "second_chunk_negative":
        b = 65
    elif case.startswith("paired"):
        b = 66
    elif case.startswith("wide"):
        b = 32
    elif case.startswith("pipeline"):
        b = 16
    elif case == "empty_request_oob":
        b = 8
    else:
        b = 2
    (req, pool, start, end), storage, _ = make_case([1] * b)
    out = storage[1:-1]
    if case in ("negative_length", "general_negative", "single_negative", "warp_negative", "wide_negative"):
        end[0] = start[0] - 1
    elif case == "paired_odd_negative":
        end[-1] = start[-1] - 1
    elif case == "paired_odd_request_oob":
        req[-1] = pool.size(0)
    elif case == "pipeline_negative":
        end[-1] = start[-1] - 1
    elif case == "pipeline_out_short":
        out = out[:0]
    elif case == "empty_request_oob":
        end.copy_(start)
        req[-1] = pool.size(0)
        out = out[:0]
    elif case == "end_narrowing":
        end[0] = (1 << 32) + 1
    elif case == "second_chunk_negative":
        end[64] = start[64] - 1
    elif case == "end_oob":
        end[0] = 258
    elif case == "start_negative":
        start[0] = -1
    elif case == "request_oob":
        req[0] = pool.size(0)
    elif case in ("out_short", "general_out_short", "single_out_short", "warp_out_short", "wide_out_short"):
        out = out[:0]
    elif case == "out_long":
        out = storage
    elif case == "empty_invalid":
        start[0], end[0] = 1, 0
        out = out[:0]
    elif case == "uniform_oob":
        start[0] = 257
    elif case == "uniform_zero_invalid":
        start[0] = -1
        out = out[:0]
    # Complete setup before testing the operator's asynchronous failure.
    torch.cuda.synchronize()
    try:
        if case.startswith("uniform"):
            ops.assign_extend_cache_locs_uniform(req, pool, start, out, 257, 0 if "zero" in case else 1)
        else:
            ops.assign_extend_cache_locs(req, pool, start, end, out, 257)
        torch.cuda.synchronize()
    except RuntimeError as exc:
        print("EXPECTED_DEVICE_ERROR:", exc, flush=True)
        return
    raise AssertionError("invalid device data was silently accepted")


@pytest.mark.parametrize("case", DEVICE_ERRORS)
def test_device_errors_in_subprocess(case):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--device-error", case],
        env=env, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EXPECTED_DEVICE_ERROR:" in result.stdout, result.stdout + result.stderr


if __name__ == "__main__":
    run_device_error(sys.argv[2])

