"""Correctness and C500 performance regression coverage.

Run after building/installing mcoplib:
    python -m pytest -q -s unit_test/test_copy_cache_planned.py

The optimized path is the public installed API, never a JIT replacement.
Only the current mcoplib operator is measured; no baseline or JIT compilation.
Timing is printed, not asserted or written to report files.
"""
from statistics import median

import pytest
import torch
from mcoplib.copy_cache_planned import copy_cache_planned


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def _case(batch, capacity, width, page, mla, pattern, *, active=None,
          padding=3, dtype=torch.uint8, skip=False):
    """Independent byte reference; inactive plan entries are deliberately invalid."""
    generator = torch.Generator().manual_seed(7301 + batch + capacity)
    active = batch if active is None else active
    counts = torch.zeros(batch, dtype=torch.int32)
    for r in range(active):
        counts[r] = (capacity if pattern == 'dense' else
                     capacity if pattern == 'burst' and r == active - 1 else
                     capacity if pattern == 'sparse' and r % 8 == 0 else
                     int(torch.randint(capacity + 1, (), generator=generator))
                     if pattern == 'random' else 0)
    total = int(counts.sum())
    slots = max(256, 2 * total)
    row = ((page * 584 + 575) // 576) * 576 if page else width
    size = ((slots + page - 1) // page) * row if page else slots * row
    itemsize = torch.empty((), dtype=dtype).element_size()
    assert size % itemsize == 0
    def host():
        raw = torch.randint(256, (size,), generator=generator, dtype=torch.uint8)
        return raw.view(dtype).pin_memory()
    hk, hv = host(), host()
    expected = torch.full((size,), 193, dtype=torch.uint8)
    expected_v = expected.clone()
    src = torch.full((batch, capacity + padding), -1, dtype=torch.int64)
    dst = torch.full_like(src, -1, dtype=torch.int32)
    sources = torch.randint(slots, (total,), generator=generator)
    targets = torch.randperm(slots, generator=generator)[:total]
    cursor = 0
    for r in range(active):
        n = int(counts[r])
        src[r, :n] = sources[cursor:cursor+n]
        dst[r, :n] = targets[cursor:cursor+n]
        cursor += n
    if not skip:
        for s, d in zip(sources.tolist(), targets.tolist()):
            parts = [(s * width, d * width, width)] if not page else [
                (s // page * row + s % page * 576,
                 d // page * row + d % page * 576, 576),
                (s // page * row + page * 576 + s % page * 8,
                 d // page * row + page * 576 + d % page * 8, 8)]
            for so, do, n in parts:
                expected[do:do+n] = hk.view(torch.uint8)[so:so+n]
                if not mla:
                    expected_v[do:do+n] = hv.view(torch.uint8)[so:so+n]
    counts[active:] = -1
    out = torch.full((size,), 193, dtype=torch.uint8, device='cuda').view(dtype)
    args = (src.cuda()[:, :capacity], dst.cuda()[:, :capacity], counts.cuda(),
            torch.tensor([active], dtype=torch.int32, device='cuda'),
            hk, hv, out, out.clone(), width)
    kwargs = dict(is_mla=mla, page_size=page, skip_io=skip)
    return args, kwargs, expected, expected_v


def _check(fn, args, kwargs, expected, expected_v):
    args[6].view(torch.uint8).fill_(193)
    args[7].view(torch.uint8).fill_(193)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(*args, **kwargs)
    stream.synchronize()
    assert torch.equal(args[6].cpu().view(torch.uint8), expected)
    assert torch.equal(args[7].cpu().view(torch.uint8), expected_v)


@pytest.mark.parametrize('batch,capacity,active', [
    (0, 4, 0), (1, 0, 1), (1, 1, 1), (63, 7, 63), (64, 7, 64),
    (65, 13, 0), (65, 13, 3), (65, 13, 65), (127, 33, 97)])
@pytest.mark.parametrize('width,page,mla,dtype', [
    (8, 0, True, torch.uint8), (513, 0, False, torch.uint8),
    (1024, 0, True, torch.float16), (4096, 0, False, torch.bfloat16),
    (584, 16, True, torch.uint8), (584, 64, True, torch.uint8)])
@pytest.mark.parametrize('skip', [False, True])
def test_copy_cache_planned(batch, capacity, active, width, page, mla, dtype, skip):
    case = _case(batch, capacity, width, page, mla, 'random',
                 active=active, dtype=dtype, skip=skip)
    _check(copy_cache_planned, *case)


def _latency_us(args, kwargs):
    for _ in range(10):
        copy_cache_planned(*args, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(50):
            copy_cache_planned(*args, **kwargs)
    samples = []
    for _ in range(7):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 50)
    return median(samples)


@pytest.fixture(scope='session')
def performance_rows():
    rows = []
    yield rows
    if not rows:
        return
    print('\nmcoplib 当前性能（Graph 重放，耗时中位数，单位：微秒）')
    print('| 请求数×容量 | 缺失分布 | 每项字节 | 页大小 | 模式 | 耗时 |')
    print('|---|---|---:|---:|---|---:|')
    for row in rows:
        print(row)

@pytest.mark.parametrize('batch,capacity,pattern', [
    (1, 1, 'dense'), (1, 8192, 'dense'), (2, 8192, 'random'), (1, 257, 'dense'), (32, 32, 'dense'),
    (63, 7, 'random'), (64, 7, 'random'), (65, 13, 'random'),
    (100, 2, 'dense'), (256, 4, 'sparse'), (256, 128, 'burst'),
    (257, 17, 'random')])
@pytest.mark.parametrize('width,page,mla', [
    (656, 0, True), (512, 0, True), (1024, 0, True), (4096, 0, False),
    (513, 0, True), (584, 16, True), (584, 64, True)])
def test_copy_cache_planned_performance(batch, capacity, pattern, width, page, mla, performance_rows):
    case = _case(batch, capacity, width, page, mla, pattern)
    args, kwargs, _, _ = case
    _check(copy_cache_planned, *case)
    elapsed = _latency_us(args, kwargs)
    label = {'dense': '密集', 'sparse': '稀疏', 'burst': '集中', 'random': '随机'}[pattern]
    performance_rows.append(
        f'| {batch}×{capacity} | {label} | {width} | {page} | '
        f'{"MLA" if mla else "KV"} | {elapsed:.2f} |')


def test_reject_bad_plan_dtype():
    args, kwargs, _, _ = _case(1, 1, 8, 0, True, 'dense')
    args = (args[0].to(torch.int32), *args[1:])
    with pytest.raises(RuntimeError, match='dtype'):
        copy_cache_planned(*args, **kwargs)

@pytest.mark.parametrize('width', [1008, 1024, 1040, 1536, 2048, 4096, 8192])
@pytest.mark.parametrize('offset', [0, 1, 8])
@pytest.mark.parametrize('batch', [3, 65])
def test_copy_cache_vector_alignment(width, offset, batch):
    """Exercise vector dispatch boundaries and misaligned host/device storage."""
    args, kwargs, expected, expected_v = _case(batch, 7, width, 0, False, 'random')
    args = list(args)
    for i in (4, 5, 6, 7):
        original = args[i]
        storage = torch.empty(original.numel() + offset, dtype=original.dtype,
                              device=original.device, pin_memory=(i < 6))
        args[i] = storage[offset:]
        args[i].copy_(original)
    _check(copy_cache_planned, tuple(args), kwargs, expected, expected_v)


def test_num_blocks_is_not_public():
    import inspect
    assert 'num_blocks' not in inspect.signature(copy_cache_planned).parameters
    args, kwargs, _, _ = _case(1, 1, 8, 0, True, 'dense')
    with pytest.raises(TypeError, match='num_blocks'):
        copy_cache_planned(*args, num_blocks=4, **kwargs)
