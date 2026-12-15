# SPDX-License-Identifier: Apache-2.0
"""Self-contained correctness tests for the retained DeepEP permute entries.

After selecting an idle GPU:
    CUDA_VISIBLE_DEVICES=0 python -m pytest -q unit_test/test_triton_sglang_deepep_permute.py

Include the larger token-boundary cases with ``-o addopts=''``. No experiment
attachments, captured-shape JSON, native extension build or timing runner is
required. Both explicit entries are tested; their existing guards decide which
optimized or fallback path executes on the actual device.
"""

import importlib

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")

SENTINEL = -23


@pytest.fixture(scope="module")
def device(record_testsuite_property):
    if not torch.cuda.is_available():
        pytest.skip("DeepEP permute requires a CUDA/MACA device")
    selected = torch.device("cuda", torch.cuda.current_device())
    record_testsuite_property("device", str(selected))
    # Record the shared resolver's actual ISA/platform without introducing a
    # product-name dispatcher or requiring an optional, uncommitted helper.
    try:
        from mcoplib.device_platform import get_device_platform
    except ImportError:
        info = None
    else:
        info = get_device_platform(selected)
    for field in ("actual_xcore", "compiled_platform", "optimization_strategy"):
        record_testsuite_property(field, getattr(info, field, None) or "unresolved")
    return selected


@pytest.fixture(scope="module", params=("c500", "c600u"))
def permute(request, device):
    # Exercise both public interfaces, including their guarded fallbacks. This
    # does not claim that both devices' fast paths ran on the available GPU.
    if request.param == "c500":
        module = importlib.import_module("mcoplib.triton_sglang_deepep_permute_route_hybrid")
        return module.deepep_permute_triton_kernel_opt
    module = importlib.import_module("mcoplib.triton_sglang_deepep_permute_c600u")
    return module.dual_route


def _make_mapping(tokens, rows, topk, mode, generator):
    mapping = torch.full((tokens * topk,), -17, dtype=torch.int64)
    mapping[::2] = -1
    if isinstance(mode, int):
        counts = torch.full((tokens,), mode, dtype=torch.int64)
    elif mode == "mixed":
        # Include empty, single, dual, partial and full-fanout tokens while
        # leaving unwritten output holes, even inside the dense dispatch range.
        counts = torch.zeros(tokens, dtype=torch.int64)
        active = max(1, tokens // 3)
        counts[:active] = torch.arange(active) % (topk + 1)
    else:
        assert mode == "random"
        slots = torch.randperm(tokens * topk, generator=generator)[:min(rows, tokens * topk)]
        destinations = torch.randperm(rows, generator=generator)[:slots.numel()]
        mapping[slots] = destinations
        return mapping.view(tokens, topk)
    assert int(counts.sum()) <= rows
    shuffled_slots = torch.rand(tokens, topk, generator=generator).argsort(dim=1)
    slots = (torch.arange(tokens)[:, None] * topk + shuffled_slots)[
        torch.arange(topk)[None, :] < counts[:, None]
    ]
    mapping[slots] = torch.randperm(rows, generator=generator)[:slots.numel()]
    return mapping.view(tokens, topk)


def _make_inputs(device, tokens, rows, hidden=6144, topk=8, mode="random",
                 dtype=torch.bfloat16, special_bits=False):
    generator = torch.Generator().manual_seed(18241 + tokens * 13 + rows)
    mapping_cpu = _make_mapping(tokens, rows, topk, mode, generator)
    if special_bits:
        # Include signed zeros, subnormals, infinities and NaN payloads. Check
        # their raw bits rather than applying floating-point NaN comparisons.
        bits = torch.tensor([
            0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x3F80, 0xBF80,
            0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC1, 0x7F81, 0xFFC1,
        ], dtype=torch.int32).to(torch.int16)
        values = bits.repeat((tokens * hidden + len(bits) - 1) // len(bits))
        x_cpu = values[:tokens * hidden].view(torch.bfloat16).reshape(tokens, hidden)
    else:
        x_cpu = torch.randn(tokens, hidden, generator=generator).to(dtype)
    x = x_cpu.to(device)
    mapping = mapping_cpu.to(device)
    ids = torch.where(mapping >= 0, 0, -1)
    backing = torch.full((rows + 2, hidden), SENTINEL, dtype=dtype, device=device)
    return x, backing, mapping, ids, x_cpu, mapping_cpu


def _reference(x_cpu, mapping_cpu, rows):
    """Independent CPU scatter; includes holes and guard rows in the result."""
    expected = torch.full((rows + 2, x_cpu.shape[1]), SENTINEL, dtype=x_cpu.dtype)
    for slot in range(mapping_cpu.shape[1]):
        valid = mapping_cpu[:, slot] >= 0
        expected.index_copy_(0, mapping_cpu[valid, slot] + 1, x_cpu[valid])
    return expected


def _check(backing, x_cpu, mapping_cpu, special_bits=False):
    actual = backing.cpu()
    expected = _reference(x_cpu, mapping_cpu, backing.shape[0] - 2)
    if special_bits:
        actual, expected = actual.view(torch.int16), expected.view(torch.int16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _prepare(permute, x, backing, mapping, ids):
    return permute.prepare(
        (x.shape[0],), x, backing[1:-1], mapping.view(-1), ids, None,
        mapping.shape[1], x.shape[1], BLOCK_SIZE=512,
        K=triton.next_power_of_2(mapping.shape[1]), num_warps=8,
    )


@pytest.mark.parametrize("tokens,rows,mode", [
    pytest.param(40, 40, "random", id="captured-small"),
    pytest.param(314, 314, "random", id="captured-314"),
    pytest.param(511, 766, "mixed", id="below-512"),
    pytest.param(512, 768, "mixed", id="at-512"),
    pytest.param(513, 769, "mixed", id="above-512"),
    pytest.param(1023, 2046, "mixed", id="below-1024"),
    pytest.param(1024, 2048, "mixed", id="at-1024"),
    pytest.param(1025, 2050, "mixed", id="g64-remainder"),
    pytest.param(1024, 1792, "mixed", id="density-1.75"),
    pytest.param(1024, 1793, "mixed", id="above-density-1.75"),
    pytest.param(1024, 2304, "mixed", id="density-2.25"),
    pytest.param(1024, 2305, "mixed", id="above-density-2.25"),
    pytest.param(1024, 2048, 0, id="dense-all-invalid"),
    pytest.param(1024, 0, 0, id="zero-output-rows"),
    pytest.param(2047, 2047, 1, id="below-2048-single"),
    pytest.param(2048, 2048, 1, id="at-2048-single"),
    pytest.param(2049, 3073, "mixed", id="above-2048"),
    pytest.param(1645, 2006, "random", id="captured-8555"),
    pytest.param(3779, 6820, "random", id="captured-2550"),
])
def test_permute_exact(permute, device, tokens, rows, mode):
    x, backing, mapping, ids, x_cpu, mapping_cpu = _make_inputs(device, tokens, rows, mode=mode)
    _prepare(permute, x, backing, mapping, ids)()
    _check(backing, x_cpu, mapping_cpu)
    torch.testing.assert_close(x.cpu(), x_cpu, rtol=0, atol=0)
    torch.testing.assert_close(mapping.cpu(), mapping_cpu, rtol=0, atol=0)


@pytest.mark.parametrize("fanout", range(9))
def test_every_fanout_and_unwritten_holes(permute, device, fanout):
    x, backing, mapping, ids, x_cpu, mapping_cpu = _make_inputs(
        device, 17, 17 * fanout + 3, mode=fanout)
    _prepare(permute, x, backing, mapping, ids)()
    _check(backing, x_cpu, mapping_cpu)


@pytest.mark.parametrize("hidden,topk,dtype", [
    (1, 1, torch.bfloat16),
    (513, 3, torch.bfloat16),
    (6145, 8, torch.bfloat16),
    (513, 3, torch.float16),
    (513, 3, torch.float32),
])
def test_tail_and_dtype_fallbacks(permute, device, hidden, topk, dtype):
    x, backing, mapping, ids, x_cpu, mapping_cpu = _make_inputs(
        device, 7, 11, hidden=hidden, topk=topk, mode="mixed", dtype=dtype)
    _prepare(permute, x, backing, mapping, ids)()
    _check(backing, x_cpu, mapping_cpu)


def test_original_launch_syntax(permute, device):
    x, backing, mapping, ids, x_cpu, mapping_cpu = _make_inputs(device, 1025, 2050, mode="mixed")
    permute[(1025,)](x, backing[1:-1], mapping.view(-1), ids, None,
                     8, 6144, BLOCK_SIZE=512, K=8, num_warps=8)
    _check(backing, x_cpu, mapping_cpu)


@pytest.mark.parametrize("tokens,rows", [(512, 768), (1025, 2050), (2049, 3073)])
def test_prepared_call_reads_updated_routes(permute, device, tokens, rows):
    x, backing, mapping, ids, x_cpu, mapping_cpu = _make_inputs(device, tokens, rows)
    launch = _prepare(permute, x, backing, mapping, ids)
    launch()
    _check(backing, x_cpu, mapping_cpu)

    # Reuse the callable and addresses: valid routes -> none -> mixed routes.
    mapping.fill_(-17)
    ids.fill_(-1)
    backing.fill_(SENTINEL)
    launch()
    actual = backing.cpu()
    torch.testing.assert_close(actual, torch.full_like(actual, SENTINEL), rtol=0, atol=0)

    updated = _make_mapping(tokens, rows, 8, "mixed", torch.Generator().manual_seed(42))
    mapping.copy_(updated)
    ids.copy_(torch.where(updated >= 0, 0, -1))
    backing.fill_(SENTINEL)
    launch()
    _check(backing, x_cpu, updated)


@pytest.mark.parametrize("rows", [1025, 2050])
def test_bfloat16_special_values_preserve_bits(permute, device, rows):
    x, backing, mapping, ids, x_cpu, mapping_cpu = _make_inputs(
        device, 1025, rows, mode="random" if rows == 1025 else "mixed", special_bits=True)
    _prepare(permute, x, backing, mapping, ids)()
    _check(backing, x_cpu, mapping_cpu, special_bits=True)


@pytest.mark.full
@pytest.mark.parametrize("tokens", [16383, 16384, 16385])
def test_large_token_dispatch_boundary(permute, device, tokens):
    x, backing, mapping, ids, x_cpu, mapping_cpu = _make_inputs(device, tokens, 2 * tokens, mode="mixed")
    _prepare(permute, x, backing, mapping, ids)()
    _check(backing, x_cpu, mapping_cpu)
