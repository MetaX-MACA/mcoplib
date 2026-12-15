#!/usr/bin/env python3
"""Unit tests for the MLA KV-cache insert op.

Mirrors vLLM's tests/kernels/attention/test_cache.py::test_concat_and_cache_mla.

`torch.ops._C_cache_ops.concat_and_cache_mla(kv_c, k_pe, kv_cache,
slot_mapping, kv_cache_dtype, scale, skip_scale=False)` writes, for every
token i whose slot_mapping[i] is non-negative,

    kv_cache[slot // block_size, slot % block_size] = [kv_c[i] | k_pe[i]],

storing E4M3(x / scale) when kv_cache_dtype == "fp8" and a plain copy
otherwise. With skip_scale=True the fp8 conversion divides by 1.0 rather than
by `scale`, i.e. the scale tensor is ignored (it must still be passed), which
is what the "quantize already-scaled values" callers want. A negative slot
leaves its entry untouched. The token count is
`slot_mapping.size(0)` rather than `kv_c.size(0)`, so kv_c / k_pe may carry
CUDA-graph padding past the last token.

The op has two dispatch paths: a 16-byte-vectorized one, taken for "auto" +
16-bit + contiguous + kv_lora_rank 512 + pe_dim 64 + power-of-two block_size,
and a generic scalar one that also honours the per-token row stride. Both are
covered below.

Run:
  pytest unit_test/test_concat_and_cache_mla.py -v
"""

import random

import pytest
import torch

import mcoplib._C  # noqa: F401  registers torch.ops._C_cache_ops

SENTINEL = -7.0  # must stay exactly representable in every dtype under test


def e4m3_decode_table(device: "torch.device | str") -> torch.Tensor:
    """256-entry OCP E4M3 (bias 7) -> float32 table; 0x7F/0xFF decode to NaN.

    The cache is decoded here instead of with
    `torch.ops._C_cache_ops.convert_fp8`: on MACA the fp8 -> half direction
    goes through `__maca_cvt_fp8_to_halfraw`, whose `__MACA_ARCH__ >= 890`
    fallback (`__maca_cvt_fp8x2_to_halfraw2` in common/maca_fp8.hpp) decodes
    every normal code to inf, which would make any two caches compare equal.
    The float -> E4M3 direction used by the kernel is fine, so only the
    readback below needs replacing.
    """
    codes = torch.arange(256, dtype=torch.int32, device=device)
    exponent = (codes >> 3) & 0xF
    mantissa = (codes & 0x7).to(torch.float32)
    value = torch.where(
        exponent == 0,
        mantissa * 2.0**-9,  # subnormal: mantissa / 8 * 2^-6
        (1.0 + mantissa / 8.0) * torch.pow(2.0, exponent.to(torch.float32) - 7.0),
    )
    value = torch.where((codes & 0x80) != 0, -value, value)
    value[(codes & 0x7F) == 0x7F] = float("nan")
    return value


def place_reference(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Scatter [kv_c | k_pe] into a fresh float32 [num_blocks, block_size, entry].

    The op takes its token count from slot_mapping.size(0), so kv_c / k_pe may
    be longer (CUDA-graph padding); only their first len(slot_mapping) rows are
    used. Slots are assumed distinct, so the order of the writes does not
    matter.
    """
    kv_lora_rank = kv_c.shape[1]
    ref = torch.zeros(
        num_blocks,
        block_size,
        kv_lora_rank + k_pe.shape[1],
        dtype=torch.float32,
        device=kv_c.device,
    )
    kv_c, k_pe = kv_c[: slot_mapping.shape[0]], k_pe[: slot_mapping.shape[0]]
    keep = slot_mapping >= 0
    slot = slot_mapping[keep]
    block, offset = slot // block_size, slot % block_size
    ref[block, offset, :kv_lora_rank] = kv_c[keep].float()
    ref[block, offset, kv_lora_rank:] = k_pe[keep].float()
    return ref


def assert_cache_close(
    kv_cache: torch.Tensor,
    ref: torch.Tensor,
    kv_cache_dtype: str,
    quant_scale: float,
    dtype: torch.dtype,
) -> None:
    """Compare the whole cache against the exact float32 reference.

    `quant_scale` is the divisor the kernel actually used: `scale` normally,
    or 1.0 when skip_scale=True.
    """
    if kv_cache_dtype != "fp8":
        # A plain copy, so there is no rounding to tolerate.
        torch.testing.assert_close(kv_cache, ref.to(dtype), atol=0, rtol=0)
        return

    got = e4m3_decode_table(kv_cache.device)[kv_cache.long()] * quant_scale
    diff = (got - ref).abs()
    # One half-step of E4M3 is |v| * 2**-4 for normals. Subnormals bottom out
    # at 2**-9, so there the half-step is 2**-10 * quant_scale.
    tol = ref.abs() * 2**-4 + 2**-10 * abs(quant_scale) + 1e-6
    # `~(... <= ...)` rather than `>` so a NaN / inf decode is flagged too.
    bad = ~(diff <= tol)
    if bool(bad.any()):
        worst = int(diff.argmax())
        raise AssertionError(
            f"{int(bad.sum())}/{diff.numel()} fp8 cache elements beyond one "
            f"E4M3 half-step: worst decoded={got.flatten()[worst].item()} "
            f"expected={ref.flatten()[worst].item()} "
            f"byte={int(kv_cache.flatten()[worst].item())}"
        )


@pytest.mark.parametrize("kv_lora_rank", [256, 512])
@pytest.mark.parametrize("qk_rope_head_dim", [64])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("skip_scale", [False, True])
@torch.inference_mode()
def test_concat_and_cache_mla(
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    block_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    skip_scale: bool,
) -> None:
    device = "cuda"
    num_tokens = 42
    num_blocks = 8
    entry_size = kv_lora_rank + qk_rope_head_dim

    torch.manual_seed(0)
    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens, qk_rope_head_dim, dtype=dtype, device=device)

    total_slots = num_blocks * block_size
    assert total_slots >= num_tokens, "not enough kv cache slots"
    slots = random.Random(0).sample(range(total_slots), num_tokens)
    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)

    scale_value = 0.1
    scale = torch.tensor(scale_value, dtype=torch.float32, device=device)
    # skip_scale quantizes with 1.0, so `scale` must have no effect at all.
    quant_scale = 1.0 if skip_scale else scale_value
    cache_dtype = torch.uint8 if kv_cache_dtype == "fp8" else dtype
    kv_cache = torch.zeros(
        num_blocks, block_size, entry_size, dtype=cache_dtype, device=device
    )

    ref = place_reference(kv_c, k_pe, slot_mapping, num_blocks, block_size)

    torch.ops._C_cache_ops.concat_and_cache_mla(
        kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale, skip_scale
    )

    assert_cache_close(kv_cache, ref, kv_cache_dtype, quant_scale, dtype)


@torch.inference_mode()
def test_skip_scale_ignores_scale_tensor() -> None:
    """With skip_scale=True the stored bytes must not depend on `scale`.

    Two runs differing only in the scale tensor (0.1 vs 7.0) have to write
    identical bytes, which then decode back to the unscaled reference. The
    same pair of scales with skip_scale=False must differ, so the equality
    above is not vacuous.
    """
    device = "cuda"
    dtype = torch.bfloat16
    kv_lora_rank, pe_dim = 512, 64
    num_tokens, block_size, num_blocks = 42, 16, 8

    torch.manual_seed(4)
    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens, pe_dim, dtype=dtype, device=device)
    slots = random.Random(5).sample(range(num_blocks * block_size), num_tokens)
    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)

    def run(scale_value: float, skip_scale: bool) -> torch.Tensor:
        cache = torch.zeros(
            num_blocks,
            block_size,
            kv_lora_rank + pe_dim,
            dtype=torch.uint8,
            device=device,
        )
        scale = torch.tensor(scale_value, dtype=torch.float32, device=device)
        torch.ops._C_cache_ops.concat_and_cache_mla(
            kv_c, k_pe, cache, slot_mapping, "fp8", scale, skip_scale
        )
        return cache

    skipped = run(0.1, True)
    torch.testing.assert_close(skipped, run(7.0, True), atol=0, rtol=0)
    # Sanity check: the scale is honoured when skip_scale is off.
    assert not torch.equal(skipped, run(0.1, False))

    ref = place_reference(kv_c, k_pe, slot_mapping, num_blocks, block_size)
    assert_cache_close(skipped, ref, "fp8", 1.0, dtype)


@torch.inference_mode()
def test_padded_token_is_skipped() -> None:
    """A -1 slot leaves its entry alone; tokens past slot_mapping are ignored."""
    device = "cuda"
    dtype = torch.bfloat16
    kv_lora_rank, pe_dim = 512, 64
    block_size, num_blocks = 16, 8
    num_tokens = 12
    padding = 5  # kv_c / k_pe are sized for a larger CUDA graph

    torch.manual_seed(1)
    kv_c = torch.randn(num_tokens + padding, kv_lora_rank, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens + padding, pe_dim, dtype=dtype, device=device)

    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    slot_mapping[-3:] = -1

    kv_cache = torch.full(
        (num_blocks, block_size, kv_lora_rank + pe_dim),
        SENTINEL,
        dtype=dtype,
        device=device,
    )
    scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    torch.ops._C_cache_ops.concat_and_cache_mla(
        kv_c, k_pe, kv_cache, slot_mapping, "auto", scale
    )

    expect = place_reference(
        kv_c, k_pe, slot_mapping, num_blocks, block_size
    ).to(dtype)
    got = kv_cache.reshape(num_blocks * block_size, -1)
    exp = expect.reshape(num_blocks * block_size, -1)

    written = torch.zeros(num_blocks * block_size, dtype=torch.bool, device=device)
    written[slot_mapping[slot_mapping >= 0]] = True

    torch.testing.assert_close(got[written], exp[written], atol=0, rtol=0)
    # Padded tokens are skipped before any store, and the trailing padding on
    # kv_c / k_pe is never read: no entry outside the mapping may change.
    torch.testing.assert_close(
        got[~written], torch.full_like(got[~written], SENTINEL), atol=0, rtol=0
    )


@torch.inference_mode()
def test_vectorized_path_matches_generic_path() -> None:
    """The 16-byte path and the scalar path must write identical bytes.

    "auto" + 16-bit + kv_lora_rank 512 + pe_dim 64 + power-of-two block_size +
    contiguous inputs selects the int4 kernel. Feeding the same values as a
    non-contiguous kv_c falls back to the scalar kernel, which is also the
    only case that exercises the per-token row stride.
    """
    device = "cuda"
    dtype = torch.bfloat16
    kv_lora_rank, pe_dim = 512, 64
    num_tokens, block_size, num_blocks = 42, 16, 8

    torch.manual_seed(2)
    wide = torch.randn(2 * num_tokens, kv_lora_rank, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens, pe_dim, dtype=dtype, device=device)
    contiguous = wide[::2].contiguous()
    strided = wide[::2]  # stride(0) == 2 * kv_lora_rank, stride(1) == 1
    assert not strided.is_contiguous()
    torch.testing.assert_close(strided, contiguous, atol=0, rtol=0)

    slots = random.Random(3).sample(range(num_blocks * block_size), num_tokens)
    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)
    scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    def run(kv_c: torch.Tensor) -> torch.Tensor:
        cache = torch.zeros(
            num_blocks,
            block_size,
            kv_lora_rank + pe_dim,
            dtype=dtype,
            device=device,
        )
        torch.ops._C_cache_ops.concat_and_cache_mla(
            kv_c, k_pe, cache, slot_mapping, "auto", scale
        )
        return cache

    fast, generic = run(contiguous), run(strided)
    expect = place_reference(
        contiguous, k_pe, slot_mapping, num_blocks, block_size
    ).to(dtype)

    torch.testing.assert_close(fast, generic, atol=0, rtol=0)
    torch.testing.assert_close(fast, expect, atol=0, rtol=0)


# ============================================================
# vLLM 0.34: fp8_ds_mla rows of 528 bytes (pe_dim == 0, no RoPE tail)
# in addition to the existing 656-byte rows.
# ============================================================
def _ds_mla_expected_row(kv_c_row, pe_row, pe_dim, row_bytes):
    """NoPE 4x128 E4M3 tiles + 4 fp32 power-of-two scales (+ RoPE tail)."""
    values = kv_c_row.float().view(4, 128)
    amax = values.abs().amax(dim=-1)
    tile_scale = torch.maximum(amax / 448.0,
                               torch.full_like(amax, 1e-4))
    # exp2(ceil(log2(x))) in fp32, exactly as the kernel computes it.
    tile_scale = torch.exp2(torch.ceil(torch.log2(tile_scale)))
    q = (values / tile_scale[:, None]).to(torch.float8_e4m3fn)
    row = torch.zeros(row_bytes, dtype=torch.uint8, device=kv_c_row.device)
    row[:512] = q.view(torch.uint8).reshape(-1)
    row[512:528] = tile_scale.view(torch.uint8)
    if row_bytes == 656:
        if pe_dim == 0:
            row[528:] = 0
        else:
            row[528:] = pe_row.view(torch.uint8)
    return row


@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("pe_dim,row_bytes", [(0, 528), (0, 656), (64, 656)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_concat_and_cache_mla_ds_mla_rows(block_size, pe_dim, row_bytes, dtype):
    device = "cuda"
    torch.manual_seed(3)
    num_tokens, kv_lora_rank = 6, 512
    num_blocks = 2
    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens, pe_dim, dtype=dtype, device=device)
    kv_cache = torch.zeros(num_blocks, block_size, row_bytes,
                           dtype=torch.uint8, device=device)
    slots = torch.tensor([0, 5, 2, 7, -1, 1], dtype=torch.int64, device=device)
    scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    torch.ops._C_cache_ops.concat_and_cache_mla(
        kv_c, k_pe, kv_cache, slots, "fp8_ds_mla", scale, False)
    torch.cuda.synchronize()

    rows = kv_cache.view(-1, row_bytes)
    touched = set()
    for t, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        touched.add(slot)
        exp = _ds_mla_expected_row(kv_c[t], k_pe[t], pe_dim, row_bytes)
        got = rows[slot]
        # E4M3 data may differ by one code at rounding boundaries.
        diff = (got[:512].long() - exp[:512].long()).abs()
        assert bool((diff <= 1).all()), f"token {t}: data byte mismatch"
        # Scales are power-of-two floats and must match bit-exactly.
        assert torch.equal(got[512:528], exp[512:528]), f"token {t}: scale"
        if row_bytes == 656:
            assert torch.equal(got[528:], exp[528:]), f"token {t}: rope tail"
    for slot in range(num_blocks * block_size):
        if slot not in touched:
            assert bool((rows[slot] == 0).all().item())


@torch.inference_mode()
def test_concat_and_cache_mla_ds_mla_rejects_528_with_rope():
    device = "cuda"
    kv_c = torch.zeros(2, 512, dtype=torch.bfloat16, device=device)
    k_pe = torch.zeros(2, 64, dtype=torch.bfloat16, device=device)
    kv_cache = torch.zeros(1, 16, 528, dtype=torch.uint8, device=device)
    slots = torch.tensor([0, 1], dtype=torch.int64, device=device)
    scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        torch.ops._C_cache_ops.concat_and_cache_mla(
            kv_c, k_pe, kv_cache, slots, "fp8_ds_mla", scale, False)
