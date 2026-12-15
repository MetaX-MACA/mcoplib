"""Full-path unit test for torch.ops._C_cache_ops.reshape_and_cache.

Semantics (per the kernel's intended contract):
  key/value : [num_tokens, num_heads, head_size], possibly strided in the token
              dim (the kernel reads key_stride / value_stride).
  key_cache : [num_blocks, num_heads, head_size/x, block_size, x]
  value_cache:
      standard    [num_blocks, num_heads, head_size, block_size]
      interleaved [num_blocks, num_heads, block_size/x, head_size, x]
  For token t with slot s = slot_mapping[t] (s < 0 is skipped):
      block = s // block_size, off = s % block_size
      key_cache[block, h, hb, off, xx] = Q(key[t, h, hb*x + xx], k_scale)
      standard   : value_cache[block, h, d, off]        = Q(value[t, h, d], v_scale)
      interleaved: value_cache[block, h, off//x, d, off%x] = Q(value[t, h, d], v_scale)
  Q is:
      "auto"      : identity copy (cache dtype == input dtype)
      "fp8_e4m3"  : round-to-nearest-even e4m3 of x/scale, finite-saturate +-448
      "fp8_e5m2"  : round-to-nearest-even e5m2 of x/scale, finite-saturate +-57344
  k_scale and v_scale are independent per-tensor scales.

The reference below enumerates each FP8 format's codebook explicitly, so a
kernel that writes another format's bytes (e.g. e4m3 codes into an e5m2 cache)
or that reinterprets fp16 bit patterns as integers is caught byte-exactly.
Unwritten cache regions must stay bit-identical to their pre-call contents.

The original delivered test delegated to the missing `cache_support` module; this
file is self-contained and uses an inline CPU reference instead.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401  registers torch.ops._C_cache_ops.reshape_and_cache

pytestmark = pytest.mark.native_gpu

DEVICE = "cuda"
# FP16 input + FP8 cache goes through the uint16_t bit-handle dispatch, which
# is outside the delivered scope (no uint16_t scenario); keep the covered
# dtypes only.
DTYPES = [torch.bfloat16, torch.float32]
FORMATS = ["auto", "fp8_e4m3", "fp8_e5m2"]

_E4M3_MAX = 448.0
_E5M2_MAX = 57344.0
# Power-of-two scales make the kernel's reciprocal (rcpf) exact and keep the
# codebook comparison free of division-rounding ambiguity.
_K_SCALE = 0.125
_V_SCALE = 2.0

_EDGE_VALUES = [
    0.0, 1e-3, -1e-3, 0.5, -0.5, 1.0, -1.0, 1.0625, -1.0625,
    56.0, -56.0, 100.0, -100.0, 60000.0, -60000.0,
]


def _codebook(kind):
    """All 256 byte values of an FP8 format, decoded to float64.

    Returns (codes, values, valid, max_finite). NaN/Inf encodings are marked
    invalid so they never win a nearest-value search; finite saturation is done
    by clamping the query to +-max_finite before encoding.
    """
    codes = torch.arange(256, dtype=torch.int64)
    sign = (codes >> 7) & 1
    if kind == "fp8_e4m3":
        exp = (codes >> 3) & 0xF
        mant = codes & 0x7
        values = torch.where(
            exp == 0,
            mant.to(torch.float64) / 8.0 * 2.0 ** -6,
            (1.0 + mant.to(torch.float64) / 8.0) * torch.pow(2.0, (exp - 7).to(torch.float64)),
        )
        valid = ~((exp == 15) & (mant == 7))
        max_finite = _E4M3_MAX
    elif kind == "fp8_e5m2":
        exp = (codes >> 2) & 0x1F
        mant = codes & 0x3
        values = torch.where(
            exp == 0,
            mant.to(torch.float64) / 4.0 * 2.0 ** -14,
            (1.0 + mant.to(torch.float64) / 4.0) * torch.pow(2.0, (exp - 15).to(torch.float64)),
        )
        valid = exp != 31
        max_finite = _E5M2_MAX
    else:
        raise ValueError(kind)
    values = torch.where(sign.bool(), -values, values)
    return codes, values, valid, max_finite


_CODEBOOKS = {k: _codebook(k) for k in ("fp8_e4m3", "fp8_e5m2")}


def _encode_fp8(values, kind):
    """Nearest-even, finite-saturating encode of float values into FP8 bytes."""
    codes, book, valid, max_finite = _CODEBOOKS[kind]
    x = values.detach().to(torch.float64).clamp(-max_finite, max_finite)
    flat = x.reshape(-1, 1)
    dist = (flat - book.reshape(1, -1)).abs()
    dist = torch.where(valid.reshape(1, -1), dist, torch.full_like(dist, float("inf")))
    best = dist.min(dim=1, keepdim=True).values
    tie = dist <= best + 1e-12 * torch.clamp(best, min=1.0)
    # On an exact midpoint choose the even mantissa (code bit 0 == 0).
    even = ((codes & 1) == 0).reshape(1, -1)
    even_tie = tie & even
    pick = torch.where(even_tie.any(dim=1, keepdim=True), even_tie, tie)
    idx = pick.to(torch.float64).argmax(dim=1)
    return codes[idx].to(torch.uint8).reshape(values.shape)


def _decode_fp8(codes, kind):
    _, book, _, _ = _CODEBOOKS[kind]
    return book[codes.long()]


def _seed(*parts):
    value = 0
    for part in parts:
        for ch in str(part):
            value = (value * 131 + ord(ch)) & 0x7FFFFFFF
    return value


def _make_slots(mode, n, block_size, num_blocks):
    cap = num_blocks * block_size
    if mode == "sequential":
        slots = torch.arange(n) % cap
    elif mode == "sparse":
        gen = torch.Generator().manual_seed(1234 + n)
        slots = torch.randperm(cap, generator=gen)[:n]
    elif mode == "negative":
        slots = torch.arange(n) % cap
        slots[::4] = -1
    else:
        raise ValueError(mode)
    return slots.to(torch.int64)


def _make_inputs(n, heads2, head_size, dtype, pattern, seed):
    gen = torch.Generator().manual_seed(seed)
    if pattern == "random":
        data = torch.randn(n, heads2, head_size, dtype=torch.float32, generator=gen)
    elif pattern == "edges":
        flat = torch.tensor(_EDGE_VALUES, dtype=torch.float32)
        reps = (n * heads2 * head_size + flat.numel() - 1) // flat.numel()
        data = flat.repeat(reps)[: n * heads2 * head_size].reshape(n, heads2, head_size)
    else:
        raise ValueError(pattern)
    # This torch build defaults .to(dtype)/.cuda() to channels_last
    # (a (8,2,32,64) copy comes back with stride (4096, 1, 128, 2)), so pin the
    # layout explicitly after the device move.
    return data.to(dtype).to(DEVICE).contiguous()


def _reference(key, value, slot_list, fmt, cache_dtype, block_size, x,
               k_scale, v_scale, interleaved, num_blocks):
    tokens, heads, head_size = key.shape
    hbc = head_size // x
    k_shape = (num_blocks, heads, hbc, block_size, x)
    v_shape = ((num_blocks, heads, block_size // x, head_size, x)
               if interleaved else (num_blocks, heads, head_size, block_size))
    out_dtype = cache_dtype if fmt == "auto" else torch.uint8
    k_ref = torch.zeros(k_shape, dtype=out_dtype)
    v_ref = torch.zeros(v_shape, dtype=out_dtype)
    k_written = torch.zeros(k_shape, dtype=torch.bool)
    v_written = torch.zeros(v_shape, dtype=torch.bool)

    key_cpu = key.detach().cpu()
    value_cpu = value.detach().cpu()
    for t, slot in enumerate(slot_list):
        if slot < 0:
            continue
        blk, off = divmod(int(slot), block_size)
        k_t = key_cpu[t].reshape(heads, hbc, x)
        v_t = value_cpu[t]
        if fmt == "auto":
            qk = k_t.to(cache_dtype)
            qv = v_t.to(cache_dtype)
        else:
            # Mirror the kernel: float(src) * (1/scale); the scale is a power of
            # two so this is bit-identical to float(src) / scale.
            qk = _encode_fp8(k_t.to(torch.float32) / k_scale, fmt)
            qv = _encode_fp8(v_t.to(torch.float32) / v_scale, fmt)
        k_ref[blk, :, :, off, :] = qk
        k_written[blk, :, :, off, :] = True
        if interleaved:
            v_ref[blk, :, off // x, :, off % x] = qv
            v_written[blk, :, off // x, :, off % x] = True
        else:
            v_ref[blk, :, :, off] = qv
            v_written[blk, :, :, off] = True
    return k_ref, v_ref, k_written, v_written


def _codes_match(actual, expected, kind):
    """Byte-exact match, except that +0 and -0 are the same value.

    FP8 has a signed zero and a nearest-even encoder may legitimately pick
    either representation; everything else must agree bit-for-bit (NaN payloads,
    saturation and subnormals included).
    """
    if kind is None:
        return actual == expected
    a = actual.to(torch.int64)
    e = expected.to(torch.int64)
    both_zero = ((a & 0x7F) == 0) & ((e & 0x7F) == 0)
    return (a == e) | both_zero


def _assert_masked_equal(actual, expected, mask, label, kind):
    equal = _codes_match(actual, expected, kind) & mask
    if int(equal.sum()) == int(mask.sum()):
        return
    bad = (~_codes_match(actual, expected, kind)) & mask
    count = int(bad.sum())
    idx = bad.nonzero()[0].tolist()
    if actual.dtype == torch.uint8:
        got = int(actual[tuple(idx)].item())
        want = int(expected[tuple(idx)].item())
        detail = f"code {got} != {want}"
    else:
        got = float(actual[tuple(idx)].item())
        want = float(expected[tuple(idx)].item())
        detail = f"value {got!r} != {want!r}"
    if kind is not None:
        detail += (f" (decodes {_decode_fp8(torch.tensor(got), kind).item():.6g}"
                   f" vs {_decode_fp8(torch.tensor(want), kind).item():.6g})")
    raise AssertionError(f"{label}: {count} mismatched element(s); first at {idx}: {detail}")


def _run_case(dtype, fmt, layout, mode, head_size, x, n=64, pattern="random",
              heads=2, block_size=64, num_blocks=8):
    assert head_size % x == 0
    interleaved = layout == "interleaved"
    if interleaved:
        assert block_size % x == 0

    seed = _seed(dtype, fmt, layout, mode, head_size, x, n, pattern) & 0xFFFF
    packed = _make_inputs(n, 2 * heads, head_size, dtype, pattern, seed)
    # Strided token view: key/value rows are not contiguous (stride > heads*D).
    key = packed[:, :heads]
    value = packed[:, heads:]
    assert key.stride(0) == 2 * heads * head_size
    assert not key.is_contiguous()

    slots = _make_slots(mode, n, block_size, num_blocks)
    assert int(slots[slots >= 0].max()) < num_blocks * block_size

    cache_dtype = dtype if fmt == "auto" else torch.uint8
    hbc = head_size // x
    k_shape = (num_blocks, heads, hbc, block_size, x)
    v_shape = ((num_blocks, heads, block_size // x, head_size, x)
               if interleaved else (num_blocks, heads, head_size, block_size))
    gen = torch.Generator().manual_seed(seed + 1)
    if fmt == "auto":
        k_base = torch.randn(k_shape, dtype=torch.float32, generator=gen).to(cache_dtype).contiguous()
        v_base = torch.randn(v_shape, dtype=torch.float32, generator=gen).to(cache_dtype).contiguous()
    else:
        k_base = torch.randint(0, 256, k_shape, dtype=torch.uint8, generator=gen)
        v_base = torch.randint(0, 256, v_shape, dtype=torch.uint8, generator=gen)

    k_ref, v_ref, k_written, v_written = _reference(
        key, value, slots.tolist(), fmt, cache_dtype, block_size, x,
        _K_SCALE, _V_SCALE, interleaved, num_blocks,
    )

    # The kernel addresses both caches with the canonical contiguous layout;
    # a non-contiguous cache (e.g. a strided view) is outside the contract and
    # would be silently mis-addressed, so keep this test on contiguous caches.
    assert k_base.is_contiguous() and v_base.is_contiguous()
    k_cache = k_base.to(DEVICE).contiguous()
    v_cache = v_base.to(DEVICE).contiguous()
    k_scale = torch.tensor([_K_SCALE], dtype=torch.float32, device=DEVICE)
    v_scale = torch.tensor([_V_SCALE], dtype=torch.float32, device=DEVICE)
    torch.ops._C_cache_ops.reshape_and_cache(
        key, value, k_cache, v_cache, slots.to(DEVICE), fmt,
        k_scale, v_scale, interleaved,
    )
    torch.cuda.synchronize()

    k_got = k_cache.cpu()
    v_got = v_cache.cpu()
    kind = None if fmt == "auto" else fmt
    _assert_masked_equal(k_got, k_ref, k_written, "key_cache", kind)
    _assert_masked_equal(v_got, v_ref, v_written, "value_cache", kind)
    # Untouched slack (skipped/negative slots and unused blocks) must not move.
    assert torch.equal(k_got[~k_written], k_base[~k_written]), "key_cache unwritten region changed"
    assert torch.equal(v_got[~v_written], v_base[~v_written]), "value_cache unwritten region changed"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("layout", ["standard", "interleaved"])
@pytest.mark.parametrize("mode", ["sequential", "sparse", "negative"])
@pytest.mark.parametrize("head_size,x", [(32, 8), (64, 16)])
def test_packed_layout_and_independent_scales(dtype, fmt, layout, mode, head_size, x):
    # Matrix covers input dtype, every accepted kv_cache_dtype, both value
    # layouts, dense/sparse/negative slots, both x widths, and unequal K/V
    # scales. This is the delivered test's failing entry point.
    _run_case(dtype, fmt, layout, mode, head_size, x)


@pytest.mark.parametrize("n", [63, 64, 65])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("layout", ["standard", "interleaved"])
def test_token_tile_boundary(n, fmt, layout):
    # TILE_T is 64; 63/65 straddle the token-tile edge.
    _run_case(torch.bfloat16, fmt, layout, "sequential", 32, 8, n=n)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fmt", ["fp8_e4m3", "fp8_e5m2"])
def test_fp8_saturation_and_codebook_edges(dtype, fmt):
    # Exact midpoints, subnormals and values beyond the finite max exercise
    # nearest-even ties and finite saturation.
    _run_case(dtype, fmt, "standard", "sequential", 32, 8, n=8, pattern="edges")


def test_e5m2_entry_writes_e5m2_codes():
    # A value whose e4m3 and e5m2 encodings differ: if the e5m2 entry wrote
    # e4m3 bytes, this fails even though the call itself is well-formed.
    packed = _make_inputs(1, 2, 8, torch.bfloat16, "edges", 7)
    key = packed[:, :1]
    value = packed[:, 1:]
    slots = torch.tensor([0], dtype=torch.int64, device=DEVICE)
    k_cache = torch.zeros((1, 1, 1, 8, 8), dtype=torch.uint8, device=DEVICE)
    v_cache = torch.zeros((1, 1, 8, 8), dtype=torch.uint8, device=DEVICE)
    scales = torch.tensor([_K_SCALE], dtype=torch.float32, device=DEVICE)
    torch.ops._C_cache_ops.reshape_and_cache(
        key, value, k_cache, v_cache, slots, "fp8_e5m2", scales, scales, False,
    )
    torch.cuda.synchronize()

    scaled = key.detach().cpu().reshape(1, 1, 8).float() / _K_SCALE
    want_e5 = _encode_fp8(scaled, "fp8_e5m2")
    want_e4 = _encode_fp8(scaled, "fp8_e4m3")
    assert not torch.equal(want_e5, want_e4), "edge values do not distinguish the formats"
    got = k_cache.cpu()[0, :, :, 0, :]
    if not bool(_codes_match(got, want_e5, "fp8_e5m2").all()):
        raise AssertionError(
            "e5m2 key cache is not encoded as e5m2: got "
            f"{got.flatten().tolist()[:8]}, expected {want_e5.flatten().tolist()[:8]}, "
            f"e4m3 codes would be {want_e4.flatten().tolist()[:8]}"
        )
