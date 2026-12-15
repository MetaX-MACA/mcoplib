"""Exact DCP selection checks and CUDA-graph event benchmarks.

Run with pytest -s to print each configuration. Bandwidth counts one logical
input read and one output write, rather than radix passes or cache traffic.
The API selects a multiset; its output order is intentionally unspecified.
"""
from statistics import median

import pytest
import torch
import torch.nn.functional as F

import mcoplib._C  # Register torch.ops._C operators.


def select(gathered, topk, out=None):
    return torch.ops._C.stable_topk_from_gathered_candidates(gathered, topk, out=out)


def reference(gathered, topk):
    rows, n, _ = gathered.shape
    result = torch.full((rows, topk), -1, device=gathered.device, dtype=torch.int32)
    if not rows or not n or not topk:
        return result
    # Unsigned uint64 ranking mapped to signed int64 ordering for torch.topk.
    bits = gathered[..., 0].contiguous().view(torch.int32).to(torch.int64) & 0xffffffff
    ordered = bits ^ torch.where(bits & 0x80000000 != 0, 0xffffffff, 0x80000000)
    ids = gathered[..., 1].to(torch.int32)
    keys = (ordered << 32) | ((~ids.to(torch.int64)) & 0xffffffff)
    keys = torch.where(ids >= 0, keys, 0)
    signed = keys ^ (-9223372036854775808)
    positions = signed.topk(min(topk, n), dim=1).indices
    result[:, :min(topk, n)] = ids.gather(1, positions).clamp_min(-1)
    return result


def check(actual, expected):
    a = actual.sort(dim=1).values
    b = expected.sort(dim=1).values
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    if not a.numel() or not torch.count_nonzero(a).item():
        cosine = 1.0
    else:
        cosine = F.cosine_similarity(a.reshape(1, -1).double(), b.reshape(1, -1).double()).item()
    assert cosine >= 0.99999, cosine
    return cosine


def benchmark(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(10):
            fn()
    samples = []
    for _ in range(3):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 100)
    return median(samples)


def make_input(rows, n, mode, layout):
    generator = torch.Generator(device='cuda').manual_seed(rows * 117 + n)
    data = torch.empty((rows, n, 2), device='cuda', dtype=torch.float32)
    scores = torch.randn((rows, n), generator=generator, device='cuda')
    ids = torch.arange(n, device='cuda').expand(rows, n).clone()
    if mode == 'ties':
        scores = (ids % 7).float()
        ids = ids.flip(1)
    elif mode == 'invalid':
        ids[:, ::3] = -1
    elif mode == 'few_valid':
        ids[:, 3:] = -1
    elif mode == 'all_invalid':
        ids.fill_(-1)
    elif mode == 'duplicates':
        ids = ids % 13
        scores = (ids % 3).float()
    elif mode == 'negative':
        scores = -scores.abs() - 0.001
    elif mode == 'special':
        bit_patterns = torch.tensor([0, -2147483648, 2139095040, -8388608,
                                     2143289345, 2143289346, -4194303, 1, -2147483647],
                                    device='cuda', dtype=torch.int32)
        scores = bit_patterns[torch.arange(n, device='cuda') % len(bit_patterns)].view(torch.float32).expand(rows, n).clone()
    elif mode == 'collapsed':
        # Every score identical: the top-byte bucket overflows any staging
        # budget once n is large, exercising the barrier-round refinement.
        scores = torch.zeros_like(scores)
    data[..., 0] = scores
    data[..., 1] = ids.float()
    if layout == 'strided':
        storage = torch.empty((rows * 2, n * 2, 4), device='cuda')
        view = storage[::2, ::2, ::2]
        view.copy_(data)
        data = view
    elif layout == 'transpose':
        data = data.transpose(0, 1).contiguous().transpose(0, 1)
    return data


# DCP-relevant sizes plus non-tile-aligned and streaming-path boundaries.
CASES = [(rows, n, k, 'random', 'contiguous', bool(rows % 2))
         for rows in (1, 4, 32) for n, k in
         ((512, 512), (1024, 512), (2048, 1024), (4096, 2048),
          (8192, 2048), (16384, 2048), (32768, 1024), (513, 17))]
CASES += [(4, n, k, mode, layout, True)
          for mode in ('ties', 'invalid', 'few_valid', 'all_invalid', 'duplicates',
                       'negative', 'special', 'collapsed')
          for n, k, layout in ((1024, 512, 'contiguous'), (2051, 1024, 'strided'),
                               (8193, 2048, 'transpose'), (37, 53, 'contiguous'))]
CASES += [(r, n, k, 'random', 'contiguous', out)
          for r, n, k, out in ((0, 512, 16, False), (3, 0, 17, True),
                                (3, 512, 0, False), (1, 1, 1, True),
                                (7, 257, 256, False), (2, 1025, 1025, True),
                                (2, 4097, 1, False), (3, 8192, 8192, True))]
# Collapsed scores past the staging budget force the degenerate refinement.
CASES += [(4, 16384, 2048, 'collapsed', 'contiguous', True),
          (2, 16385, 1024, 'collapsed', 'strided', False)]


@pytest.mark.parametrize('rows,n,k,mode,layout,use_out', CASES)
def test_selection(rows, n, k, mode, layout, use_out):
    data = make_input(rows, n, mode, layout)
    output_storage = torch.full((rows, k * 2 + 2), -777, device='cuda', dtype=torch.int32)
    out = output_storage[:, 1:1 + 2 * k:2] if use_out else None
    expected = reference(data, k)
    actual = select(data, k, out)
    if out is not None:
        assert actual is out
        assert (output_storage[:, ::2] == -777).all().item()
    cosine = check(actual, expected)
    ms = benchmark(lambda: select(data, k, out))
    # Recheck after repeated graph execution as well as the eager call.
    check(actual, expected)
    io_bytes = (data.numel() * data.element_size() + rows * k * 4) if rows and k else 0
    print(f'ACC=PASS cosine={cosine:.8f} shape={tuple(data.shape)} dtype={data.dtype} '
          f'k={k} mode={mode} layout={layout} out={use_out} '
          f'GPU_us={ms * 1000:.3f} logical_GBps={io_bytes / (ms * 1e6) if ms else 0:.3f}')


@pytest.mark.parametrize('with_out', [False, True])
@pytest.mark.parametrize('n,k', [(1024, 512), (4096, 2048), (16384, 1024), (0, 32)])
def test_graph_replay_changed_inputs(with_out, n, k):
    data = make_input(4, n, 'random', 'contiguous')
    out = torch.empty((4, k), dtype=torch.int32, device='cuda') if with_out else None
    for _ in range(10):
        select(data, k, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = select(data, k, out)
    for mode in ('ties', 'invalid', 'duplicates', 'all_invalid', 'special'):
        data.copy_(make_input(4, n, mode, 'contiguous'))
        graph.replay()
        check(actual, reference(data, k))
    if with_out:
        assert actual is out


@pytest.mark.parametrize('kind', ['dtype', 'rank', 'last_dim', 'negative_k',
                                  'out_dtype', 'out_shape', 'out_overlap'])
def test_invalid_arguments(kind):
    data = make_input(2, 32, 'random', 'contiguous')
    k, out = 8, None
    if kind == 'dtype':
        data = data.half()
    elif kind == 'rank':
        data = data[..., 0]
    elif kind == 'last_dim':
        data = data[..., :1]
    elif kind == 'negative_k':
        k = -1
    elif kind == 'out_dtype':
        out = torch.empty((2, k), device='cuda', dtype=torch.int64)
    elif kind == 'out_shape':
        out = torch.empty((2, k + 1), device='cuda', dtype=torch.int32)
    elif kind == 'out_overlap':
        out = torch.empty((1, k), device='cuda', dtype=torch.int32).expand(2, k)
    with pytest.raises((RuntimeError, ValueError)):
        select(data, k, out)


@pytest.mark.parametrize('n', [3, 1024, 8193])
def test_duplicate_cutoff_keeps_later_winner(n):
    data = torch.zeros((1, n, 2), device='cuda')
    data[0, -1, 0] = 1
    data[0, -1, 1] = 1
    check(select(data, 2), reference(data, 2))


def test_input_output_storage_alias_rejected():
    data = make_input(1, 8193, 'random', 'contiguous')
    out = data.view(torch.int32)[:, :1, 0]
    with pytest.raises(RuntimeError, match='share storage'):
        select(data, 1, out)


def test_minimum_valid_key_and_broadcast_input():
    data = torch.tensor([[0., 1.], [0., -1.], [0., 3.]], device='cuda')
    data.view(torch.int32)[0, 0] = -1
    gathered = data.unsqueeze(0).expand(5, -1, -1)
    check(select(gathered, 3), reference(gathered, 3))


# DCP merge shapes for DeepSeek-V4-FLASH/Pro, DeepSeek-V4.1-PRO/FLASH and
# GLM5.3: every rank contributes `topk` candidates, so n = topk * world_size,
# and production topk values are 512 or 1024.
DCP_CASES = [(rows, topk * world, topk)
             for rows in (1, 4, 32, 128)
             for topk in (512, 1024)
             for world in (2, 4, 8, 16)]


@pytest.mark.parametrize('rows,n,k', DCP_CASES)
def test_dcp_model_shapes(rows, n, k):
    data = make_input(rows, n, 'random', 'contiguous')
    out = torch.empty((rows, k), dtype=torch.int32, device='cuda')
    expected = reference(data, k)
    actual = select(data, k, out)
    cosine = check(actual, expected)
    ms = benchmark(lambda: select(data, k, out))
    check(actual, expected)
    io_bytes = data.numel() * data.element_size() + rows * k * 4
    print(f'ACC=PASS cosine={cosine:.8f} shape={tuple(data.shape)} dtype={data.dtype} '
          f'k={k} mode=random layout=contiguous out=True '
          f'GPU_us={ms * 1000:.3f} logical_GBps={io_bytes / (ms * 1e6) if ms else 0:.3f}')


@pytest.mark.parametrize('rows,n,k', [(1, 4096, 1024), (32, 4096, 1024), (128, 8192, 2048)])
def test_reference_performance(rows, n, k):
    data = make_input(rows, n, 'random', 'contiguous')
    out = torch.empty((rows, k), device='cuda', dtype=torch.int32)
    native_ms = benchmark(lambda: select(data, k, out))
    ref_ms = benchmark(lambda: reference(data, k))
    check(out, reference(data, k))
    print(f'BASELINE shape={tuple(data.shape)} k={k} CUDA_us={native_ms * 1000:.3f} '
          f'PyTorch_us={ref_ms * 1000:.3f} speedup={ref_ms / native_ms:.2f}x')
