"""Unified MACA inverse RoPE + WO-A + INT8: production semantics and boundaries."""
import ctypes
import importlib.util
import os
from pathlib import Path
import sys

import pytest
import torch


@pytest.fixture(scope="module")
def entries():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/MACA device required")
    # Avoid the independently reproduced Torch stream-pool creation wait.
    # Both test streams are real GPU streams; numerical operations are not mocked.
    torch.ones(1, device="cuda")
    torch.cuda.synchronize()
    runtime = ctypes.CDLL(str(Path(os.environ.get("MACA_PATH", "/opt/maca")) / "lib/libmcruntime.so"))
    runtime.mcStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    runtime.mcStreamCreate.restype = ctypes.c_int
    runtime.mcStreamDestroy.argtypes = [ctypes.c_void_p]
    runtime.mcStreamDestroy.restype = ctypes.c_int
    pointer = ctypes.c_void_p()
    assert runtime.mcStreamCreate(ctypes.byref(pointer)) == 0
    streams = (torch.cuda.default_stream(), torch.cuda.ExternalStream(pointer.value))
    try:
        from mcoplib.fused_wo_a_int8 import fused_invrope_wo_a_bf16_int8_cuda
        reference_path = os.environ.get("MCOPLIB_WO_A_REFERENCE_MODULE")
        if reference_path:
            # Isolated frozen-extension tests may not load the full model's
            # optional dependencies. Use an explicitly selected, source-audited
            # production operator migration; never replace the reference math.
            spec = importlib.util.spec_from_file_location("wo_a_production_reference", reference_path)
            reference = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = reference
            spec.loader.exec_module(reference)
            model = quant = attention = reference
        else:
            model = pytest.importorskip("sglang.srt.models.deepseek_v4")
            quant = pytest.importorskip("sglang.kernels.ops.quantization.int8_kernel")
            attention = pytest.importorskip("sglang.kernels.ops.attention.dsv4")
        torch.manual_seed(4321)
        weight = torch.randn(8, 1024, 4096, device="cuda", dtype=torch.bfloat16)
        unit_weight = torch.zeros_like(weight)
        unit_weight[:, :, 0] = 1
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device="cuda").float() / 64))
        angles = torch.arange(256, device="cuda").float()[:, None] * inv_freq[None, :]
        freqs_complex = torch.polar(torch.ones_like(angles), angles)
        freqs_real = torch.view_as_real(freqs_complex).flatten(1).contiguous()
        yield {"op": fused_invrope_wo_a_bf16_int8_cuda,
               "gemm": model._apply_wo_a_bf16_matmul, "quant": quant.per_token_quant_int8,
               "rope": attention.fused_rope_inplace, "streams": streams,
               "weight": weight, "unit_weight": unit_weight,
               "freqs_complex": freqs_complex, "freqs_real": freqs_real}
    finally:
        torch.cuda.synchronize()
        assert runtime.mcStreamDestroy(pointer) == 0


def make_positions(tokens):
    positions = torch.arange(tokens, device="cuda", dtype=torch.int64) * 7
    positions[-1] = 255
    if tokens > 2:
        positions[1] = positions[0]
    return positions


def assert_reference(entries, x, weight, freqs_real=None):
    freqs_real = entries["freqs_real"] if freqs_real is None else freqs_real
    positions = make_positions(x.shape[0])
    x_before, w_before = x.clone(), weight.clone()
    f_before, p_before = freqs_real.clone(), positions.clone()
    rotated = x.clone(memory_format=torch.contiguous_format)
    entries["rope"](rotated.view(x.shape[0], 64, 512)[..., -64:], None,
                    entries["freqs_complex"], positions=positions, inverse=True)
    y = entries["gemm"](rotated, weight, is_decode=True, fast_path=True)
    expected_q, expected_scale = entries["quant"](y.flatten(1).contiguous())
    q, scale = entries["op"](x, weight, freqs_real, positions)
    torch.cuda.current_stream().synchronize()
    assert q.dtype == torch.int8 and q.shape == (x.shape[0], 8192) and q.is_contiguous()
    assert scale.dtype == torch.float32 and scale.shape == (x.shape[0], 1) and scale.is_contiguous()
    assert torch.equal(q, expected_q)
    assert torch.equal(scale.view(torch.int32), expected_scale.view(torch.int32))
    expected_x = x_before if 2 <= x.shape[0] <= 16 else rotated
    assert torch.equal(x.view(torch.int16), expected_x.view(torch.int16))
    assert torch.equal(x.view(x.shape[0], 8, 8, 512)[..., :448].view(torch.int16),
                       x_before.view(x.shape[0], 8, 8, 512)[..., :448].view(torch.int16))
    assert torch.equal(weight.view(torch.int16), w_before.view(torch.int16))
    assert torch.equal(freqs_real, f_before) and torch.equal(positions, p_before)


@pytest.mark.parametrize("tokens", range(1, 33))
@pytest.mark.parametrize("strided", (False, True))
@pytest.mark.parametrize("stream_id", (0, 1))
def test_reference_parity(entries, tokens, strided, stream_id):
    streams, weight = entries["streams"], entries["weight"]
    with torch.cuda.stream(streams[stream_id]):
        torch.manual_seed(1234 + tokens)
        backing = torch.randn(tokens, 10 if strided else 8, 4096,
                              device="cuda", dtype=torch.bfloat16)
        x = backing[:, 1:9] if strided else backing
        for kind in ("random", "zero", "small"):
            x.normal_()
            if kind == "zero":
                x.zero_()
            elif kind == "small":
                x.mul_(1e-6)
            before = backing.clone()
            assert_reference(entries, x, weight)
            if strided:
                assert torch.equal(backing[:, :1].view(torch.int16), before[:, :1].view(torch.int16))
                assert torch.equal(backing[:, 9:].view(torch.int16), before[:, 9:].view(torch.int16))


@pytest.mark.parametrize("tokens", (1, 8, 9, 16, 17, 24, 25, 32))
def test_half_away_truth(entries, tokens):
    op, weight = entries["op"], entries["unit_weight"]
    values = torch.tensor([127, 126.5, -126.5, .5, -.5, 1.5, -1.5, 0],
                          device="cuda", dtype=torch.bfloat16)
    truth = torch.tensor([127, 127, -127, 1, -1, 2, -2, 0],
                         device="cuda", dtype=torch.int8)
    x = torch.zeros(tokens, 8, 4096, device="cuda", dtype=torch.bfloat16)
    x[:, :, 0] = values
    q, scale = op(x, weight, entries["freqs_real"], make_positions(tokens))
    torch.cuda.synchronize()
    assert torch.equal(q.view(tokens, 8, 1024), truth[None, :, None].expand(tokens, 8, 1024))
    assert torch.equal(scale, torch.ones_like(scale))


@pytest.mark.parametrize("tokens", (9, 16, 25, 32))
@pytest.mark.parametrize("kind", ("nan", "all_nan", "inf", "tiny", "subnormal", "large"))
def test_independent_cuda_quant_edges(entries, tokens, kind):
    weight = entries["unit_weight"]
    x = torch.zeros(tokens, 8, 4096, device="cuda", dtype=torch.bfloat16)
    x[:, :, 0] = 127
    if kind == "nan":
        x[:, 0, 0] = float("nan")
    elif kind == "all_nan":
        x[:, :, 0] = float("nan")
    elif kind == "inf":
        x[:, 0, 0] = float("inf")
    else:
        x.mul_({"tiny": 1e-20, "subnormal": 2.0**-130, "large": 2.0**100}[kind])
    assert_reference(entries, x, weight)


@pytest.mark.parametrize("tokens", (1, 9))
@pytest.mark.parametrize("kind", ("cpu", "dtype", "weight_dtype", "weight_shape", "weight_layout",
                                  "rank", "groups", "width", "empty", "large_t", "overlap", "unaligned", "unaligned_weight", "stride_d",
                                  "freq_cpu", "freq_dtype", "freq_width", "freq_empty", "freq_layout",
                                  "pos_cpu", "pos_dtype", "pos_length"))
def test_invalid_contracts(entries, tokens, kind):
    op, weight = entries["op"], entries["weight"]
    freqs_real, positions = entries["freqs_real"], make_positions(tokens)
    x = torch.empty(tokens, 8, 4096, device="cuda", dtype=torch.bfloat16)
    if kind == "cpu":
        x = x.cpu()
    elif kind == "dtype":
        x = x.float()
    elif kind == "weight_dtype":
        weight = weight.half()
    elif kind == "weight_shape":
        weight = weight[:, :-1]
    elif kind == "weight_layout":
        weight = weight.transpose(0, 1).contiguous().transpose(0, 1)
    elif kind == "rank":
        x = x.flatten(1)
    elif kind == "groups":
        x = x[:, :7]
    elif kind == "width":
        x = x[:, :, :-1]
    elif kind == "empty":
        x = x[:0]
    elif kind == "large_t":
        x = torch.empty(33, 8, 4096, device="cuda", dtype=torch.bfloat16)
    elif kind == "overlap":
        x = torch.empty(tokens, 1, 4096, device="cuda", dtype=torch.bfloat16).expand(tokens, 8, 4096)
    elif kind == "unaligned":
        x = torch.empty(tokens*8*4096+1, device="cuda", dtype=torch.bfloat16)[1:].view(tokens, 8, 4096)
    elif kind == "unaligned_weight":
        weight = torch.empty(weight.numel()+1, device="cuda", dtype=torch.bfloat16)[1:].view_as(weight)
    elif kind == "stride_d":
        x = torch.empty(tokens, 8, 8192, device="cuda", dtype=torch.bfloat16)[:, :, ::2]
    elif kind == "freq_cpu":
        freqs_real = freqs_real.cpu()
    elif kind == "freq_dtype":
        freqs_real = freqs_real.half()
    elif kind == "freq_width":
        freqs_real = freqs_real[:, :-1].contiguous()
    elif kind == "freq_empty":
        freqs_real = freqs_real[:0]
    elif kind == "freq_layout":
        freqs_real = freqs_real.t().contiguous().t()
    elif kind == "pos_cpu":
        positions = positions.cpu()
    elif kind == "pos_dtype":
        positions = positions.int()
    elif kind == "pos_length":
        positions = positions[:-1]
    with pytest.raises((RuntimeError, NotImplementedError)):
        op(x, weight, freqs_real, positions)


@pytest.mark.parametrize("tokens", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32))
def test_unaligned_freq_storage(entries, tokens):
    freqs_real = entries["freqs_real"]
    backing = torch.empty(freqs_real.numel()+1, device="cuda", dtype=torch.float32)
    view = backing[1:].view_as(freqs_real)
    view.copy_(freqs_real)
    x = torch.randn(tokens, 8, 4096, device="cuda", dtype=torch.bfloat16)
    assert_reference(entries, x, entries["weight"], view)


@pytest.mark.parametrize("tokens", tuple(range(1, 17)))
def test_rope_rotates_each_head(entries, tokens):
    x = torch.zeros(tokens, 8, 4096, device="cuda", dtype=torch.bfloat16)
    heads = x.view(tokens, 64, 512)
    heads[:, :, 448] = 1
    heads[:, :, 449] = 2
    before = x.clone()
    weight = torch.zeros_like(entries["weight"])
    for head in range(8):
        weight[:, head, head*512+448] = 1
        weight[:, head+8, head*512+449] = 1
    freqs_real = torch.zeros(1, 64, device="cuda", dtype=torch.float32)
    freqs_real[:, 1::2] = 1  # inverse rotation: (1,2) -> (2,-1)
    positions = torch.zeros(tokens, device="cuda", dtype=torch.int64)
    q, scale = entries["op"](x, weight, freqs_real, positions)
    expected = torch.zeros(tokens, 8, 1024, device="cuda", dtype=torch.int8)
    expected[:, :, :8] = 127
    expected[:, :, 8:16] = -64
    torch.cuda.synchronize()
    assert torch.equal(q.view_as(expected), expected)
    assert torch.equal(scale, torch.full_like(scale, 2.0/127.0))
    if not 2 <= tokens <= 16:
        before.view(tokens, 64, 512)[:, :, 448] = 2
        before.view(tokens, 64, 512)[:, :, 449] = -1
    assert torch.equal(x.view(torch.int16), before.view(torch.int16))


def test_strided_positions_rejected(entries):
    tokens = 9
    x = torch.zeros(tokens, 8, 4096, device="cuda", dtype=torch.bfloat16)
    positions = torch.zeros(tokens*2, device="cuda", dtype=torch.int64)[::2]
    with pytest.raises(RuntimeError):
        entries["op"](x, entries["weight"], entries["freqs_real"], positions)


@pytest.mark.parametrize("tokens", (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25, 32))
def test_group_stride_padding(entries, tokens):
    backing = torch.randn(tokens, 10, 4104, device="cuda", dtype=torch.bfloat16)
    x = backing[:, 1:9, :4096]
    before = backing.clone()
    assert_reference(entries, x, entries["weight"])
    assert torch.equal(backing[:, :1].view(torch.int16), before[:, :1].view(torch.int16))
    assert torch.equal(backing[:, 9:].view(torch.int16), before[:, 9:].view(torch.int16))
    assert torch.equal(backing[:, 1:9, 4096:].view(torch.int16),
                       before[:, 1:9, 4096:].view(torch.int16))


@pytest.mark.parametrize("kind", ("weight", "freqs", "positions"))
def test_readonly_alias_rejected_before_mutation(entries, kind):
    x = torch.randn(1, 8, 4096, device="cuda", dtype=torch.bfloat16)
    weight, freqs, positions = entries["weight"], entries["freqs_real"], make_positions(1)
    if kind == "weight":
        x = weight.view(-1)[:x.numel()].view_as(x)
    elif kind == "freqs":
        freqs = x.view(torch.float32).view(256, 64)
    else:
        positions = x.view(torch.int64).flatten()[:1]
    before = x.clone()
    with pytest.raises(RuntimeError, match="storage span disjoint"):
        entries["op"](x, weight, freqs, positions)
    assert torch.equal(x.view(torch.int16), before.view(torch.int16))


def test_dispatch_schema_marks_mutation(entries):
    schema = torch.ops.sgl_kernel.fused_invrope_wo_a_bf16_int8_cuda.default._schema
    assert schema.arguments[0].alias_info.is_write
    assert all(arg.alias_info is None for arg in schema.arguments[1:])
