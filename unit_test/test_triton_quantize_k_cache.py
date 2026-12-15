import pytest
import torch

from mcoplib._k_cache_platform import uses_c500_strategy, uses_xcore1600_strategy

triton = pytest.importorskip("triton")
import triton.language as tl

from mcoplib.triton_quantize_k_cache import (  # noqa: E402
    _bounded_fp8_e4m3,
    _bounded_fp8_e4m3_magic,
    quantize_k_cache_separate_optimized,
)

try:
    import triton.experimental.gluon as gluon
    import triton.experimental.gluon.language as gl
    from mcoplib.triton_quantize_k_cache_gluon import _bounded_fp8_e4m3_gluon
except ImportError:
    gluon = None


DIM_NOPE = 512
DIM_ROPE = 64
GROUP_SIZE = 128
FP8_E4M3_RTOL = 1 / 8
FP8_E4M3_ATOL = 2**-9


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernel requires a CUDA device"
)


PREFILL_SHAPES = [2 * 1024, 4 * 1024, 8 * 1024, 16 * 1024]
DECODING_SHAPES = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    14,
    16,
    20,
    24,
    28,
    32,
    40,
    48,
    56,
    64,
]
DEFAULT_SHAPES = sorted([*PREFILL_SHAPES, *DECODING_SHAPES])

# The GLM-5.2 baseline set is selectable independently with
# pytest -k glm52_target_shapes. Keep it separate from historical coverage.
GLM52_QUANTIZATION_TEST_SET = {
    "decode": [1, 2, 4, 8, 16, 32, 64, 65, 96, 127, 128],
    "prefill": [1024, 2048, 4096, 8192, 16384, 32768, 65536],
}


def _unpack(nope_part, rope_part):
    nope_bytes = nope_part.squeeze(1)
    rope_bytes = rope_part.squeeze(1)
    nope_q = nope_bytes[:, :DIM_NOPE].view(torch.float8_e4m3fn)
    nope_s = nope_bytes[:, DIM_NOPE:].view(torch.float32)
    rope = rope_bytes.view(torch.bfloat16)
    return nope_q, nope_s, rope


@pytest.mark.parametrize(
    "num_tokens,block_m,num_warps",
    [(shape, None, None) for shape in DEFAULT_SHAPES] + [(7, 4, 1)],
)
def test_quantize_k_cache_separate_optimized(num_tokens, block_m, num_warps):
    _check_quantization(num_tokens, block_m, num_warps)


@pytest.mark.parametrize(
    "num_tokens",
    [
        pytest.param(n, id=f"glm52-{phase}-{n}")
        for phase, shapes in GLM52_QUANTIZATION_TEST_SET.items()
        for n in shapes
    ],
)
def test_quantize_k_cache_glm52_target_shapes(num_tokens):
    _check_quantization(num_tokens, block_m=None, num_warps=None)


@pytest.mark.parametrize("num_tokens", [24575, 24576, 24577, 28673, 32769])
def test_quantize_k_cache_magic_dispatch_boundaries(num_tokens):
    _check_quantization(num_tokens, block_m=None, num_warps=None)


def _check_quantization(num_tokens, block_m, num_warps):
    torch.manual_seed(7)
    device = torch.device("cuda")
    k_nope = torch.randn(
        (num_tokens, 1, DIM_NOPE), dtype=torch.bfloat16, device=device
    )
    k_rope = torch.randn(
        (num_tokens, 1, DIM_ROPE), dtype=torch.bfloat16, device=device
    )

    nope_part, rope_part = quantize_k_cache_separate_optimized(
        k_nope, k_rope, block_m=block_m, num_warps=num_warps
    )

    assert nope_part.shape == (num_tokens, 1, 528)
    assert rope_part.shape == (num_tokens, 1, 128)
    assert nope_part.dtype == torch.uint8
    assert rope_part.dtype == torch.uint8

    nope_q, nope_s, rope = _unpack(nope_part, rope_part)
    grouped = k_nope.squeeze(1).float().reshape(-1, 4, GROUP_SIZE)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    expected_s = grouped.abs().amax(dim=-1) / fp8_max
    if block_m is None and num_warps is None and num_tokens <= 64:
        expected_q_float = grouped * (1.0 / expected_s).unsqueeze(-1)
    else:
        safe_s = torch.where(expected_s > 0, expected_s, 1.0)
        expected_q_float = grouped / safe_s.unsqueeze(-1)
    expected_q = expected_q_float.clamp(-fp8_max, fp8_max).to(
        torch.float8_e4m3fn
    ).reshape(-1, DIM_NOPE)

    torch.testing.assert_close(nope_s, expected_s, rtol=1e-5, atol=1e-7)
    # PyTorch and Triton may choose adjacent E4M3 code points at rounding
    # boundaries. One E4M3 quantization interval is therefore allowed here.
    torch.testing.assert_close(
        nope_q.float(),
        expected_q.float(),
        rtol=FP8_E4M3_RTOL,
        atol=FP8_E4M3_ATOL,
    )
    torch.testing.assert_close(rope, k_rope.squeeze(1), rtol=0, atol=0)

def test_quantize_k_cache_rejects_invalid_configuration():
    device = torch.device("cuda")
    k_nope = torch.empty((1, DIM_NOPE), dtype=torch.bfloat16, device=device)
    k_rope = torch.empty((1, DIM_ROPE), dtype=torch.bfloat16, device=device)

    with pytest.raises(ValueError, match="tile_size=128"):
        quantize_k_cache_separate_optimized(k_nope, k_rope, tile_size=64)
    with pytest.raises(ValueError, match="Unsupported block_m"):
        quantize_k_cache_separate_optimized(k_nope, k_rope, block_m=3)
    with pytest.raises(TypeError, match="torch.bfloat16"):
        quantize_k_cache_separate_optimized(k_nope.float(), k_rope)
    with pytest.raises(ValueError, match="Expected k_nope shape"):
        quantize_k_cache_separate_optimized(k_nope[:, None, :].expand(-1, 2, -1), k_rope)


@pytest.mark.parametrize("num_tokens", [0, 7, 65, 4097, 65537])
@pytest.mark.parametrize("with_head,strided", [(False, False), (True, False), (False, True), (True, True)])
def test_quantize_k_cache_layouts(num_tokens, with_head, strided):
    torch.manual_seed(31)
    step = 2 if strided else 1
    nope = torch.randn((num_tokens, 512 * step), device="cuda", dtype=torch.bfloat16)[:, ::step]
    rope = torch.randn((num_tokens, 64 * step), device="cuda", dtype=torch.bfloat16)[:, ::step]
    reference = quantize_k_cache_separate_optimized(nope.contiguous(), rope.contiguous())
    if with_head:
        nope, rope = nope[:, None, :], rope[:, None, :]
    actual = quantize_k_cache_separate_optimized(nope, rope)
    assert actual[0].shape == (num_tokens, 1, 528)
    assert actual[1].shape == (num_tokens, 1, 128)
    for left, right in zip(reference, actual):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [0, 1, 64, 65, 127, 1023, 1024, 1025, 2048, 4095, 4096, 8192, 8193, 16384, 32768, 65536, 65537])
def test_quantize_k_cache_without_rope(num_tokens):
    torch.manual_seed(53)
    nope = torch.randn((num_tokens, 1024), dtype=torch.bfloat16, device="cuda")[:, ::2]
    if num_tokens:
        nope[0, :GROUP_SIZE] = 0
    packed, rope_part = quantize_k_cache_separate_optimized(nope, None)
    assert packed.shape == (num_tokens, 1, 528) and packed.dtype == torch.uint8
    assert rope_part.shape == (num_tokens, 1, 0) and rope_part.dtype == torch.uint8

    empty_rope = torch.empty_like(nope[:, :0])
    for key, rope in ((nope, empty_rope), (nope[:, None], empty_rope[:, None])):
        result, tail = quantize_k_cache_separate_optimized(key, rope)
        torch.testing.assert_close(result, packed, rtol=0, atol=0)
        assert tail.shape == rope_part.shape

    grouped = nope.float().reshape(num_tokens, 4, GROUP_SIZE)
    scales = grouped.abs().amax(dim=-1) / 448.0
    actual_scales = packed[..., 512:].view(torch.float32).squeeze(1)
    torch.testing.assert_close(actual_scales, scales, rtol=1e-6, atol=0)
    expected = (grouped * (1.0 / scales).unsqueeze(-1)).clamp(-448.0, 448.0)
    expected = expected.to(torch.float8_e4m3fn).float()
    actual = packed[..., :512].view(torch.float8_e4m3fn).float().reshape_as(grouped)
    active = scales > 0
    torch.testing.assert_close(actual[active], expected[active],
                               rtol=FP8_E4M3_RTOL, atol=FP8_E4M3_ATOL)


def test_quantize_k_cache_without_rope_explicit_tile_and_input_validation():
    nope = torch.ones((7, 512), dtype=torch.bfloat16, device="cuda")
    packed, rope_part = quantize_k_cache_separate_optimized(nope, None, block_m=2, num_warps=1)
    assert rope_part.shape == (7, 1, 0)
    torch.testing.assert_close(packed[..., 512:].view(torch.float32),
                               torch.full((7, 1, 4), 1.0 / 448.0, device="cuda"))
    with pytest.raises(ValueError, match="same number of tokens"):
        quantize_k_cache_separate_optimized(nope, nope[:1, :0])
    with pytest.raises(ValueError, match="Expected k_rope shape"):
        quantize_k_cache_separate_optimized(nope, nope[:, :1])


@pytest.mark.parametrize(
    "num_tokens",
    [65, 255, 256, 257, 383, 447, 510, 511, 512, 513, 640, 767, 768, 769, 895, 1023,
     1024, 1025, 4095, 4096, 4097, 32769, 65537],
)
def test_quantize_k_cache_without_rope_c500_exact_bytes(num_tokens, monkeypatch):
    if not uses_c500_strategy(torch.cuda.current_device()):
        pytest.skip("C500 no-RoPE specialization")
    torch.manual_seed(16013)
    nope = torch.randn((num_tokens, 512), dtype=torch.bfloat16, device="cuda")
    # Keep zeros, signed zeros, overflowed scales, NaNs and subnormal values
    # in the same input as ordinary values and a partial four-row block.
    nope[0, :128] = 0.0
    nope[1, :128] = -0.0
    nope[2, 0] = float("inf")
    nope[3, 128] = -float("inf")
    nope[4, 256] = float("nan")
    nope[5, :128] = -1e-39
    nope[6, :128] = -1e-8
    nope[6, 0] = 1.0
    nope[6, 1] = -0.0
    actual = quantize_k_cache_separate_optimized(nope, None)
    assert actual[0][6, 0, 1].item() == 0x80
    assert actual[0][6, 0, 2].item() == 0x80
    explicit = quantize_k_cache_separate_optimized(nope, None, block_m=4, num_warps=1)
    monkeypatch.setitem(quantize_k_cache_separate_optimized.__globals__,
                        "_quantize_k_cache_no_rope_c500_kernel", None)
    fallback = quantize_k_cache_separate_optimized(nope, None)
    for expected in (explicit, fallback):
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_quantize_k_cache_rope_preserves_all_bf16_bits():
    # A partial large-prefill tile also checks NaN payloads and signed zeros
    # survive the byte-preserving RoPE copy.
    num_tokens = 32769
    nope = torch.zeros((num_tokens, 1, DIM_NOPE), device="cuda", dtype=torch.bfloat16)
    rope = torch.arange(num_tokens * DIM_ROPE, device="cuda", dtype=torch.int32)
    rope = rope.to(torch.int16).view(torch.bfloat16).reshape(num_tokens, 1, DIM_ROPE)
    _, rope_part = quantize_k_cache_separate_optimized(nope, rope)
    torch.testing.assert_close(rope_part, rope.view(torch.uint8), rtol=0, atol=0)


def test_quantize_k_cache_gluon_fallback(monkeypatch):
    if quantize_k_cache_separate_optimized.__globals__.get("_quantize_k_cache_gluon_kernel") is None:
        pytest.skip("Gluon kernel is not available")
    torch.manual_seed(37)
    nope = torch.randn((32769, 1, 512), device="cuda", dtype=torch.bfloat16)
    rope = torch.randn((32769, 1, 64), device="cuda", dtype=torch.bfloat16)
    reference = quantize_k_cache_separate_optimized(nope, rope)
    monkeypatch.setitem(quantize_k_cache_separate_optimized.__globals__, "_quantize_k_cache_gluon_kernel", None)
    actual = quantize_k_cache_separate_optimized(nope, rope)
    for left, right in zip(reference, actual):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@triton.jit
def _check_bounded_fp8_kernel(src, dst, N: tl.constexpr, BLOCK: tl.constexpr, MAGIC: tl.constexpr = False):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + offsets, offsets < N, other=0.0)
    x = tl.clamp(x, -448.0, 448.0)
    if MAGIC:
        encoded = _bounded_fp8_e4m3_magic(x).to(tl.uint8, bitcast=True)
    else:
        encoded = _bounded_fp8_e4m3(x).to(tl.uint8, bitcast=True)
    tl.store(dst + offsets, encoded, offsets < N)


if gluon is not None:
    @gluon.jit
    def _check_bounded_fp8_gluon_kernel(src, dst, N: gl.constexpr, BLOCK: gl.constexpr, WARP_SIZE: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1], [WARP_SIZE], [1], [0])
        offsets = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
        x = gl.load(src + offsets, offsets < N, other=0.0)
        x = gl.minimum(gl.maximum(x, -448.0), 448.0)
        encoded = _bounded_fp8_e4m3_gluon(x).to(gl.uint8, bitcast=True)
        gl.store(dst + offsets, encoded, offsets < N)


@pytest.mark.parametrize("backend", ["triton", "triton_magic", "gluon"])
def test_bounded_fp8_all_rounding_boundaries(backend):
    if backend == "gluon" and gluon is None:
        pytest.skip("Gluon is not available")
    # All finite positive E4M3 codes, every midpoint and the adjacent FP32
    # values on either side; both signs also exercise signed zero.
    codes = torch.arange(127, device="cuda", dtype=torch.uint8)
    values = codes.view(torch.float8_e4m3fn).float()
    midpoints = (values[:-1] + values[1:]) / 2
    positive = torch.cat((values, midpoints,
                          torch.nextafter(midpoints, torch.full_like(midpoints, float("-inf"))),
                          torch.nextafter(midpoints, torch.full_like(midpoints, float("inf")))))
    torch.manual_seed(19)
    random_values = torch.cat((torch.randn(65536, device="cuda") * 200,
                               torch.randn(65536, device="cuda") * 0.01))
    data = torch.cat((positive, -positive, random_values)).clamp(-448, 448)
    output = torch.empty(data.shape, device="cuda", dtype=torch.uint8)
    if backend == "gluon":
        warp_size = triton.runtime.driver.active.get_current_target().warp_size
        _check_bounded_fp8_gluon_kernel[(triton.cdiv(data.numel(), 256),)](
            data, output, N=data.numel(), BLOCK=256, WARP_SIZE=warp_size, num_warps=1)
    else:
        _check_bounded_fp8_kernel[(triton.cdiv(data.numel(), 256),)](
            data, output, N=data.numel(), BLOCK=256, MAGIC=backend == "triton_magic", num_warps=1)
    expected = data.to(torch.float8_e4m3fn).view(torch.uint8)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)

@pytest.mark.parametrize("num_tokens", [0, 1, 64, 65, 256, 511, 512, 1024, 4096, 4097, 65536])
@pytest.mark.parametrize("rope_width", [0, 64])
@pytest.mark.parametrize("config", [(None, None), (2, 1)])
def test_quantize_k_cache_optional_out_reuse(num_tokens, rope_width, config):
    x = torch.randn((num_tokens, 1, 512), dtype=torch.bfloat16, device="cuda")
    r = torch.randn((num_tokens, 1, rope_width), dtype=torch.bfloat16, device="cuda")
    if num_tokens > 6:
        x[0, 0, :128] = 0.0
        x[1, 0, :128] = -0.0
        x[2, 0, 0] = float("inf")
        x[3, 0, 128] = -float("inf")
        x[4, 0, 256] = float("nan")
        x[5, 0, :128] = -1e-39
        x[6, 0, :128] = -1e-8
        x[6, 0, 0] = 1.0
    options = dict(block_m=config[0], num_warps=config[1])
    buffers = (torch.full((num_tokens, 1, 528), 165, dtype=torch.uint8, device="cuda"),
               torch.full((num_tokens, 1, 2 * rope_width), 165, dtype=torch.uint8, device="cuda"))
    for _ in range(2):
        reference = quantize_k_cache_separate_optimized(x, r, **options)
        actual = quantize_k_cache_separate_optimized(x, r, out=buffers, **options)
        for got, expected, supplied in zip(actual, reference, buffers):
            assert got is supplied
            assert torch.equal(got, expected)
        x.neg_()


@pytest.mark.parametrize("n", [8, 65536])
def test_quantize_k_cache_optional_out_shared_storage_and_alignment(n):
    x = torch.randn((n, 512), dtype=torch.bfloat16, device="cuda")
    r = torch.randn((n, 64), dtype=torch.bfloat16, device="cuda")
    reference = quantize_k_cache_separate_optimized(x, r)
    parent = torch.empty((16 + n * (528 + 128),), dtype=torch.uint8, device="cuda")
    buffers = (parent[16:16 + n * 528].view(n, 1, 528),
               parent[16 + n * 528:].view(n, 1, 128))
    actual = quantize_k_cache_separate_optimized(x, r, out=buffers)
    assert all(torch.equal(a, b) for a, b in zip(actual, reference))
    rope_storage = torch.empty((2 + n * 128,), dtype=torch.uint8, device="cuda")
    shifted = (buffers[0], rope_storage[2:].view(n, 1, 128))
    actual = quantize_k_cache_separate_optimized(x, r, out=shifted)
    assert all(torch.equal(a, b) for a, b in zip(actual, reference))


def test_quantize_k_cache_optional_out_overlap_rejected():
    n = 8
    storage = torch.randn((n, 1024), dtype=torch.bfloat16, device="cuda")
    x = storage[:, ::2]
    original = storage.clone()
    q = storage.view(torch.uint8).flatten()[:n * 528].view(n, 1, 528)
    empty = torch.empty((n, 1, 0), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        quantize_k_cache_separate_optimized(x, None, out=(q, empty))
    assert torch.equal(storage, original)
    x = x.contiguous()
    r = torch.randn((n, 64), dtype=torch.bfloat16, device="cuda")
    q = torch.empty((n, 1, 528), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        quantize_k_cache_separate_optimized(x, r, out=(q, r.view(torch.uint8)[:, None]))
    parent = torch.empty((n * 528 + n * 128,), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        quantize_k_cache_separate_optimized(x, r, out=(parent[:n*528].view(n, 1, 528),
                                                     parent[16:16+n*128].view(n, 1, 128)))


@pytest.mark.parametrize("invalid", ["container", "length", "element", "dtype", "device", "shape", "layout", "alignment"])
def test_quantize_k_cache_optional_out_validation(invalid):
    n = 8
    x = torch.randn((n, 512), dtype=torch.bfloat16, device="cuda")
    buffers = (torch.empty((n, 1, 528), dtype=torch.uint8, device="cuda"),
               torch.empty((n, 1, 0), dtype=torch.uint8, device="cuda"))
    if invalid == "container":
        bad, error = list(buffers), TypeError
    elif invalid == "length":
        bad, error = buffers[:1], ValueError
    elif invalid == "element":
        bad, error = (buffers[0], None), TypeError
    elif invalid == "dtype":
        bad, error = (buffers[0].float(), buffers[1]), TypeError
    elif invalid == "device":
        bad, error = (buffers[0].cpu(), buffers[1]), ValueError
    elif invalid == "shape":
        bad, error = (buffers[0][:-1], buffers[1]), ValueError
    elif invalid == "layout":
        bad, error = (torch.empty((n,1,1056), dtype=torch.uint8, device="cuda")[:,:,::2], buffers[1]), ValueError
    else:
        parent = torch.empty((1+n*528,), dtype=torch.uint8, device="cuda")
        bad, error = (parent[1:].view(n,1,528), buffers[1]), ValueError
    with pytest.raises(error):
        quantize_k_cache_separate_optimized(x, None, out=bad)


def test_quantize_k_cache_optional_out_no_output_allocation_and_graph(monkeypatch):
    x = torch.randn((513, 512), dtype=torch.bfloat16, device="cuda")
    buffers = quantize_k_cache_separate_optimized(x, None)
    quantize_k_cache_separate_optimized(x, None, out=buffers)
    def forbidden(*args, **kwargs):
        raise AssertionError("output allocation while out is supplied")
    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", forbidden)
        actual = quantize_k_cache_separate_optimized(x, None, out=buffers)
        assert actual[0] is buffers[0] and actual[1] is buffers[1]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quantize_k_cache_separate_optimized(x, None, out=buffers)
    x.neg_()
    graph.replay()
    reference = quantize_k_cache_separate_optimized(x, None)
    assert all(torch.equal(a, b) for a, b in zip(buffers, reference))


@pytest.mark.parametrize("num_tokens", [1024, 4096])
def test_quantize_k_cache_c500_shared_entry_missing_fallback(num_tokens, monkeypatch):
    if not uses_c500_strategy(torch.cuda.current_device()):
        pytest.skip("C500 shared-exponent entry")
    x = torch.randn((num_tokens, 512), dtype=torch.bfloat16, device="cuda")
    x[0, :128] = -0.0
    x[1, 0] = float("inf")
    actual = quantize_k_cache_separate_optimized(x, None)
    monkeypatch.setitem(quantize_k_cache_separate_optimized.__globals__,
                        "_quantize_k_cache_two_shared_c500_kernel", None)
    reference = quantize_k_cache_separate_optimized(x, None)
    assert all(torch.equal(a, b) for a, b in zip(actual, reference))


def test_quantize_k_cache_optional_out_keyword_only():
    x = torch.ones((8, 512), dtype=torch.bfloat16, device="cuda")
    buffers = quantize_k_cache_separate_optimized(x, None)
    with pytest.raises(TypeError):
        quantize_k_cache_separate_optimized(x, None, 128, None, None, buffers)


def test_quantize_k_cache_optional_out_rejects_nonstandard_singleton_stride():
    x = torch.ones((8, 512), dtype=torch.bfloat16, device="cuda")
    q = torch.empty((8, 1, 528), dtype=torch.uint8, device="cuda").as_strided((8, 1, 528), (528, 1, 1))
    r = torch.empty((8, 1, 0), dtype=torch.uint8, device="cuda")
    assert q.is_contiguous()
    with pytest.raises(ValueError, match="layout"):
        quantize_k_cache_separate_optimized(x, None, out=(q, r))


# Specialized entry/fallback checks share the same public-interface test module.
@pytest.fixture
def _require_xcore1600_strategy():
    if not uses_xcore1600_strategy(torch.cuda.current_device()):
        pytest.skip("requires the resolved xcore1600 strategy")


@pytest.mark.parametrize("num_tokens", [0, 1, 2, 7, 32, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 127, 128, 129, 255, 256, 257, 511, 512, 513, 767, 768, 769, 1023, 1024, 1025, 1536, 2047, 2048, 2049, 4097, 8191, 8192, 8193, 65537])
@pytest.mark.parametrize("offset", [0, 1])
def test_quantize_k_cache_output_storage_reuse(num_tokens, offset):
    inputs = []
    for dim in (512, 64):
        storage = torch.randn(num_tokens * dim + offset, device="cuda", dtype=torch.bfloat16)
        inputs.append(storage[offset:].reshape(num_tokens, 1, dim))
    first = quantize_k_cache_separate_optimized(*inputs)
    saved = [part.clone() for part in first]
    second = quantize_k_cache_separate_optimized(inputs[0] + 1, inputs[1] + 1)
    for part, width in zip((*first, *second), (528, 128, 528, 128)):
        assert part.shape == (num_tokens, 1, width)
        assert part.dtype == torch.uint8 and part.is_contiguous()
    if num_tokens:
        assert len({part.untyped_storage().data_ptr() for part in (*first, *second)}) == 4
    assert all(torch.equal(part, copy) for part, copy in zip(first, saved))


@pytest.mark.usefixtures("_require_xcore1600_strategy")
@pytest.mark.parametrize("num_tokens", [1024, 1025, 1536, 2047, 2048, 2049, 4097, 8192, 8193, 16384, 65537])
@pytest.mark.parametrize("offset", [0, 1])
def test_xcore1600_layout_fallback(monkeypatch, num_tokens, offset):
    _check_xcore1600_fallback(monkeypatch, num_tokens, offset, "_quantize_k_cache_c600u_kernel")


@pytest.mark.usefixtures("_require_xcore1600_strategy")
@pytest.mark.parametrize("num_tokens", [65, 66, 67, 68, 69, 70, 71, 72, 127, 128, 129, 255, 256, 257, 511, 512, 513, 767, 768, 769, 1023])
@pytest.mark.parametrize("code_offset", [0, 64])
def test_xcore1600_raw_output_guards_and_rope_bits(monkeypatch, num_tokens, code_offset):
    k_nope = torch.randn((num_tokens, 1, 512), device="cuda", dtype=torch.bfloat16)
    bits = ((torch.arange(num_tokens * 64, device="cuda", dtype=torch.int32) + code_offset) % 65536).to(torch.int16)
    k_rope = bits.view(torch.bfloat16).reshape(num_tokens, 1, 64)
    storages = [torch.full((num_tokens * width + 32,), mark, dtype=torch.uint8, device="cuda")
                for width, mark in [(528, 0xA5), (128, 0x5A)]]
    parts = tuple(storage[16:-16].reshape(num_tokens, 1, width)
                  for storage, width in zip(storages, (528, 128)))
    monkeypatch.setitem(quantize_k_cache_separate_optimized.__globals__,
                        "_allocate_outputs_c600u_raw", lambda *args: parts)
    actual = quantize_k_cache_separate_optimized(k_nope, k_rope)
    assert all(left.data_ptr() == right.data_ptr() for left, right in zip(actual, parts))
    assert torch.equal(actual[1], k_rope.view(torch.uint8))
    for storage, mark in zip(storages, (0xA5, 0x5A)):
        assert bool((storage[:16] == mark).all())
        assert bool((storage[-16:] == mark).all())


@pytest.mark.usefixtures("_require_xcore1600_strategy")
@pytest.mark.parametrize("num_tokens", [65, 66, 127, 128, 129, 1023, 1024, 1025, 1536, 2047])
@pytest.mark.parametrize("offset", [0, 1])
def test_xcore1600_group_layout_fallback(monkeypatch, num_tokens, offset):
    _check_xcore1600_fallback(monkeypatch, num_tokens, offset, "_quantize_k_cache_group_c600u_kernel")


@pytest.mark.usefixtures("_require_xcore1600_strategy")
@pytest.mark.parametrize("num_tokens", [31, 32, 33, 47, 48, 49, 63, 64, 65])
@pytest.mark.parametrize("offset", [0, 1])
def test_xcore1600_decode_inline_bytes_fallback(monkeypatch, num_tokens, offset):
    scope = quantize_k_cache_separate_optimized.__globals__
    if "_quantize_k_cache_decode_four_group_c600u_kernel" in scope:
        monkeypatch.setitem(scope, "_quantize_k_cache_decode_four_group_c600u_kernel", None)
    if scope.get("_quantize_k_cache_decode_inline_c600u_kernel") is None:
        pytest.skip("C600-U inline decode kernel unavailable")
    bits = (torch.arange(num_tokens * 64 + offset, device="cuda", dtype=torch.int32)
            % 65536).to(torch.int16)
    rope = bits[offset:].view(torch.bfloat16).reshape(num_tokens, 1, 64)
    storage = torch.randn(num_tokens * 512 + offset, device="cuda", dtype=torch.bfloat16)
    nope = storage[offset:].reshape(num_tokens, 1, 512)
    nope[..., :128] = 0
    nope[..., 128:256] = -0.0
    actual = quantize_k_cache_separate_optimized(nope, rope)
    assert torch.equal(actual[1], rope.view(torch.uint8))
    monkeypatch.setitem(scope, "_quantize_k_cache_decode_inline_c600u_kernel", None)
    expected = quantize_k_cache_separate_optimized(nope, rope)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.usefixtures("_require_xcore1600_strategy")
def test_xcore1600_decode_inline_all_uniform_bf16_codes(monkeypatch):
    scope = quantize_k_cache_separate_optimized.__globals__
    if "_quantize_k_cache_decode_four_group_c600u_kernel" in scope:
        monkeypatch.setitem(scope, "_quantize_k_cache_decode_four_group_c600u_kernel", None)
    if scope.get("_quantize_k_cache_decode_inline_c600u_kernel") is None:
        pytest.skip("C600-U inline decode kernel unavailable")
    codes = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    rope = torch.zeros((64, 1, 64), device="cuda", dtype=torch.bfloat16)
    for start in range(0, 65536, 256):
        nope = codes[start:start + 256].reshape(64, 1, 4, 1).expand(64, 1, 4, 128).reshape(64, 1, 512).contiguous()
        actual = quantize_k_cache_separate_optimized(nope, rope)
        with monkeypatch.context() as fallback:
            fallback.setitem(scope, "_quantize_k_cache_decode_inline_c600u_kernel", None)
            expected = quantize_k_cache_separate_optimized(nope, rope)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected)), start


@pytest.mark.usefixtures("_require_xcore1600_strategy")
@pytest.mark.parametrize("num_tokens", [31, 32, 33, 55, 56, 57, 58, 63, 64, 65])
@pytest.mark.parametrize("offset", [0, 1])
def test_xcore1600_decode_four_group_bytes_fallback(monkeypatch, num_tokens, offset):
    scope = quantize_k_cache_separate_optimized.__globals__
    if scope.get("_quantize_k_cache_decode_four_group_c600u_kernel") is None:
        pytest.skip("C600-U four-group decode kernel unavailable")
    rope_bits = torch.arange(num_tokens * 64 + offset, device="cuda", dtype=torch.int32).to(torch.int16)
    rope = rope_bits[offset:].view(torch.bfloat16).reshape(num_tokens, 1, 64)
    storage = torch.randn(num_tokens * 512 + offset, device="cuda", dtype=torch.bfloat16)
    nope = storage[offset:].reshape(num_tokens, 1, 512)
    nope[..., :128] = 0.0
    nope[..., 128:256] = -0.0
    nope[..., 256:384:4] = -0.0
    nope[..., 257:384:4] = -(2**-133)
    actual = quantize_k_cache_separate_optimized(nope, rope)
    monkeypatch.setitem(scope, "_quantize_k_cache_decode_four_group_c600u_kernel", None)
    expected = quantize_k_cache_separate_optimized(nope, rope)
    assert torch.equal(actual[1], rope.view(torch.uint8))
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.usefixtures("_require_xcore1600_strategy")
def test_xcore1600_decode_four_group_all_uniform_bf16_codes(monkeypatch):
    scope = quantize_k_cache_separate_optimized.__globals__
    if scope.get("_quantize_k_cache_decode_four_group_c600u_kernel") is None:
        pytest.skip("C600-U four-group decode kernel unavailable")
    codes = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    rope = torch.zeros((64, 1, 64), device="cuda", dtype=torch.bfloat16)
    for start in range(0, 65536, 256):
        nope = codes[start:start + 256].reshape(64, 1, 4, 1).expand(64, 1, 4, 128).reshape(64, 1, 512).contiguous()
        actual = quantize_k_cache_separate_optimized(nope, rope)
        with monkeypatch.context() as fallback:
            fallback.setitem(scope, "_quantize_k_cache_decode_four_group_c600u_kernel", None)
            expected = quantize_k_cache_separate_optimized(nope, rope)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected)), start


@pytest.mark.usefixtures("_require_xcore1600_strategy")
@pytest.mark.parametrize("num_tokens", [56, 57, 63, 64])
def test_xcore1600_decode_four_group_output_guards(monkeypatch, num_tokens):
    scope = quantize_k_cache_separate_optimized.__globals__
    if scope.get("_quantize_k_cache_decode_four_group_c600u_kernel") is None:
        pytest.skip("C600-U four-group decode kernel unavailable")
    nope = torch.randn((num_tokens, 1, 512), device="cuda", dtype=torch.bfloat16)
    bits = (torch.arange(num_tokens * 64, device="cuda", dtype=torch.int32) + 32640).to(torch.int16)
    rope = bits.view(torch.bfloat16).reshape(num_tokens, 1, 64)
    storage = [torch.full((num_tokens * width + 32,), mark, device="cuda", dtype=torch.uint8)
               for width, mark in [(528, 0xA5), (128, 0x5A)]]
    outputs = tuple(part[16:-16].reshape(num_tokens, 1, width)
                    for part, width in zip(storage, (528, 128)))
    monkeypatch.setitem(scope, "_allocate_outputs_c600u_raw", lambda *args: outputs)
    actual = quantize_k_cache_separate_optimized(nope, rope)
    saved = tuple(part.clone() for part in actual)
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(actual, outputs))
    assert torch.equal(saved[1], rope.view(torch.uint8))
    monkeypatch.setitem(scope, "_quantize_k_cache_decode_four_group_c600u_kernel", None)
    expected = quantize_k_cache_separate_optimized(nope, rope)
    assert all(torch.equal(a, b) for a, b in zip(saved, expected))
    for part, mark in zip(storage, (0xA5, 0x5A)):
        assert bool((part[:16] == mark).all())
        assert bool((part[-16:] == mark).all())


def _check_xcore1600_fallback(monkeypatch, num_tokens, offset, kernel_name):
    scope = quantize_k_cache_separate_optimized.__globals__
    if scope.get(kernel_name) is None:
        pytest.skip("C600-U Gluon kernel unavailable")
    torch.manual_seed(47)
    inputs = []
    for dim in (512, 64):
        storage = torch.randn(num_tokens * dim + offset, device="cuda", dtype=torch.bfloat16)
        inputs.append(storage[offset:].reshape(num_tokens, 1, dim))
    actual = quantize_k_cache_separate_optimized(*inputs)
    monkeypatch.setitem(scope, kernel_name, None)
    fallback = quantize_k_cache_separate_optimized(*inputs)
    for left, right in zip(actual, fallback):
        assert torch.equal(left, right)


@pytest.mark.parametrize("num_tokens", [*range(1, 66), 127, 128, 129, 224, 225, 226, 383, 384, 385, 511, 512, 513, 767, 768, 769, 1025, 16385])
@pytest.mark.parametrize("offset", [0, 1])
def test_quantize_k_cache_no_rope_preserves_fp8_zero_sign(num_tokens, offset):
    storage = torch.full((num_tokens * 512 + offset,), 448.0, device="cuda", dtype=torch.bfloat16)
    nope = storage[offset:].view(num_tokens, 1, 512)
    nope.view(num_tokens, 1, 4, 128)[..., :5] = torch.tensor(
        [-0.0, -(2**-20), -(2**-9), 0.0, 2**-20], device=nope.device, dtype=nope.dtype
    )
    packed, _ = quantize_k_cache_separate_optimized(nope, None)
    actual = packed[..., :512].reshape(num_tokens, 1, 4, 128)[..., :5]
    expected = torch.tensor([0x80, 0x80, 0x81, 0x00, 0x00], device=nope.device, dtype=torch.uint8)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=0)
    scales = packed[..., 512:].view(torch.float32)
    torch.testing.assert_close(scales, torch.ones_like(scales), rtol=0, atol=0)
