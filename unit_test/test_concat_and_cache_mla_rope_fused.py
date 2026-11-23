#!/usr/bin/env python3
"""Unit test for the fused MLA RoPE + KV-cache write op.

Mirrors vLLM's tests/kernels/core/test_rotary_embedding_mla_cache_fused.py.

`torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused` does, per token:
  1. rotate q_pe ([T, H, rot_dim]) and k_pe ([T, rot_dim]) in place,
  2. write [kv_c | rotated k_pe] into
     kv_cache[slot // block_size, slot % block_size],

where slot = slot_mapping[token] and a negative slot skips the token entirely.

The cos/sin cache is stored as [max_position, rot_dim], the first half holding
cos and the second half sin, which is what the kernel reads at
cos_sin_ptr[pair] and cos_sin_ptr[pair + rot_dim / 2].

Run:
  pytest unit_test/test_concat_and_cache_mla_rope_fused.py -v
"""

import random

import pytest
import torch

import mcoplib._C  # noqa: F401  registers torch.ops._C_cache_ops

# Same defaults as vLLM's get_default_atol/get_default_rtol.
ATOL = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1.6e-2}
RTOL = {torch.float32: 1.3e-6, torch.float16: 1e-3, torch.bfloat16: 1.6e-2}


def make_cos_sin_cache(
    max_position: int,
    rot_dim: int,
    base: float = 10000.0,
    device: str = "cuda",
) -> torch.Tensor:
    """[max_position, rot_dim] cache holding cos in the first half, sin in the
    second."""
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, rot_dim, 2, dtype=torch.float32, device=device)
            / rot_dim
        )
    )
    positions = torch.arange(
        max_position, dtype=torch.float32, device=device
    )
    freqs = torch.outer(positions, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def rope_reference(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_neox: bool,
) -> torch.Tensor:
    """RoPE over the last dim; cos/sin broadcast against it.

    neox: out[i] = x[i] * cos[i] - x[i + d/2] * sin[i]
    gptj: out[2i] = x[2i] * cos[i] - x[2i + 1] * sin[i]
    """
    half = x.shape[-1] // 2
    if is_neox:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., ::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x2 * cos + x1 * sin
    return out


def e4m3_decode_table(device: str) -> torch.Tensor:
    """256-entry OCP E4M3 (bias 7) -> float32 table; 0x7F/0xFF decode to NaN.

    The cache is decoded here instead of with
    `torch.ops._C_cache_ops.convert_fp8`: on MACA the fp8 -> half direction
    goes through `__maca_cvt_fp8_to_halfraw`, whose `__MACA_ARCH__ >= 890`
    fallback (`__maca_cvt_fp8x2_to_halfraw2` in common/maca_fp8.hpp) decodes
    every byte to inf on C-series parts, which would make the whole cache
    compare equal no matter what the kernel wrote.
    """
    codes = torch.arange(256, dtype=torch.int32, device=device)
    exponent = (codes >> 3) & 0xF
    mantissa = (codes & 0x7).to(torch.float32)
    value = torch.where(
        exponent == 0,
        mantissa * 2.0**-9,  # subnormal: mantissa / 8 * 2^-6
        (1.0 + mantissa / 8.0)
        * torch.pow(2.0, exponent.to(torch.float32) - 7.0),
    )
    value = torch.where((codes & 0x80) != 0, -value, value)
    value[(codes & 0x7F) == 0x7F] = float("nan")
    return value


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float])
@pytest.mark.parametrize("is_neox_style", [False, True])
@pytest.mark.parametrize("seq_len", [11, 42])
@pytest.mark.parametrize("qk_rope_head_dim", [64, 128])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("block_size", [16, 64, 256])
@torch.inference_mode()
def test_concat_and_cache_mla_rope_fused(
    dtype: torch.dtype,
    is_neox_style: bool,
    seq_len: int,
    qk_rope_head_dim: int,
    kv_cache_dtype: str,
    block_size: int,
) -> None:
    device = "cuda"
    num_q_heads = 128
    kv_lora_rank = 512
    num_blocks = 64
    max_position = 8192

    torch.manual_seed(0)
    rot_dim = qk_rope_head_dim
    entry_size = kv_lora_rank + rot_dim

    cos_sin_cache = make_cos_sin_cache(max_position, rot_dim, device=device)
    positions = torch.randint(
        0, max_position, (seq_len,), dtype=torch.int64, device=device
    )

    q_pe = torch.randn(seq_len, num_q_heads, rot_dim, dtype=dtype, device=device)
    k_pe = torch.randn(seq_len, rot_dim, dtype=dtype, device=device)
    kv_c = torch.randn(seq_len, kv_lora_rank, dtype=dtype, device=device)

    # The op rotates q_pe / k_pe in place, so build the reference first.
    cos_sin = cos_sin_cache[positions].to(dtype)
    cos, sin = cos_sin[:, : rot_dim // 2], cos_sin[:, rot_dim // 2 :]
    q_pe_ref = rope_reference(
        q_pe.clone(), cos.unsqueeze(1), sin.unsqueeze(1), is_neox_style
    )
    k_pe_ref = rope_reference(k_pe.clone(), cos, sin, is_neox_style)

    total_slots = num_blocks * block_size
    assert total_slots >= seq_len, "not enough kv cache slots"
    slots = random.Random(0).sample(range(total_slots), seq_len)
    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)

    kv_cache_scale = torch.tensor([0.1], dtype=torch.float32, device=device)
    cache_dtype = torch.uint8 if kv_cache_dtype == "fp8" else dtype

    kv_cache = torch.zeros(
        num_blocks, block_size, entry_size, dtype=cache_dtype, device=device
    )

    ref_native = torch.zeros(
        num_blocks, block_size, entry_size, dtype=dtype, device=device
    )
    block_idx = slot_mapping // block_size
    entry_idx = slot_mapping % block_size
    ref_native[block_idx, entry_idx, :kv_lora_rank] = kv_c
    ref_native[block_idx, entry_idx, kv_lora_rank:] = k_pe_ref

    torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox_style,
        slot_mapping,
        kv_cache,
        kv_cache_dtype,
        kv_cache_scale,
    )

    atol, rtol = ATOL[dtype], RTOL[dtype]
    torch.testing.assert_close(q_pe, q_pe_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_pe, k_pe_ref, atol=atol, rtol=rtol)

    if kv_cache_dtype == "fp8":
        # Compare against the exact (unquantized) reference instead of a
        # re-quantized copy. A value that lands on an E4M3 rounding boundary
        # may round to either of two adjacent codes, so a byte-for-byte
        # comparison of two quantized tensors is inherently flaky. E4M3 has a
        # 3-bit mantissa, so one half-step is |v| * 2**-4.
        stored = kv_cache[block_idx, entry_idx]
        got = e4m3_decode_table(device)[stored.long()] * kv_cache_scale
        exp = torch.cat([kv_c, k_pe_ref], dim=-1).float()
        diff = (got - exp).abs()
        tolerance = exp.abs() * 2**-4 + 1e-3
        # `~(... <= ...)` rather than `> ` so non-finite results are flagged
        # too: NaN compares false against everything.
        bad = ~(diff <= tolerance)
        if bool(bad.any()):
            worst = int(diff.argmax())
            raise AssertionError(
                f"{int(bad.sum())}/{diff.numel()} fp8 cache elements beyond one "
                f"E4M3 half-step: worst decoded={got.flatten()[worst].item()} "
                f"expected={exp.flatten()[worst].item()} "
                f"byte={int(stored.flatten()[worst].item())}"
            )
    else:
        # The kv_c (nope) region is a byte copy; the k_pe region is the same
        # RoPE as above, so the same dtype tolerance applies.
        torch.testing.assert_close(kv_cache, ref_native, atol=atol, rtol=rtol)


@pytest.mark.parametrize("is_neox_style", [False, True])
@torch.inference_mode()
def test_padded_slot_is_skipped(is_neox_style: bool) -> None:
    """A -1 slot must leave both the cache and q_pe / k_pe untouched."""
    device = "cuda"
    dtype = torch.bfloat16
    seq_len = 8
    num_q_heads = 8
    rot_dim = 64
    kv_lora_rank = 512
    block_size = 16
    num_blocks = 4

    cos_sin_cache = make_cos_sin_cache(1024, rot_dim, device=device)
    positions = torch.randint(0, 1024, (seq_len,), dtype=torch.int64, device=device)
    q_pe = torch.randn(seq_len, num_q_heads, rot_dim, dtype=dtype, device=device)
    k_pe = torch.randn(seq_len, rot_dim, dtype=dtype, device=device)
    kv_c = torch.randn(seq_len, kv_lora_rank, dtype=dtype, device=device)
    q_pe_orig, k_pe_orig = q_pe.clone(), k_pe.clone()

    slot_mapping = torch.arange(seq_len, dtype=torch.int64, device=device)
    slot_mapping[1::2] = -1

    kv_cache = torch.zeros(
        num_blocks, block_size, kv_lora_rank + rot_dim, dtype=dtype, device=device
    )
    kv_cache_scale = torch.tensor([1.0], dtype=torch.float32, device=device)

    torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox_style,
        slot_mapping,
        kv_cache,
        "auto",
        kv_cache_scale,
    )

    cos_sin = cos_sin_cache[positions].to(dtype)
    cos, sin = cos_sin[:, : rot_dim // 2], cos_sin[:, rot_dim // 2 :]
    keep = torch.arange(seq_len, device=device)[slot_mapping >= 0]

    # Padded tokens are skipped before RoPE runs, so their q_pe / k_pe keep
    # their original values.
    torch.testing.assert_close(q_pe[1::2], q_pe_orig[1::2])
    torch.testing.assert_close(k_pe[1::2], k_pe_orig[1::2])

    q_pe_ref = rope_reference(
        q_pe_orig[keep], cos[keep].unsqueeze(1), sin[keep].unsqueeze(1), is_neox_style
    )
    k_pe_ref = rope_reference(k_pe_orig[keep], cos[keep], sin[keep], is_neox_style)
    torch.testing.assert_close(q_pe[keep], q_pe_ref, atol=1.6e-2, rtol=1.6e-2)
    torch.testing.assert_close(k_pe[keep], k_pe_ref, atol=1.6e-2, rtol=1.6e-2)

    slots = slot_mapping[keep]
    written = kv_cache[slots // block_size, slots % block_size]
    torch.testing.assert_close(written[:, :kv_lora_rank], kv_c[keep])
    torch.testing.assert_close(
        written[:, kv_lora_rank:], k_pe_ref, atol=1.6e-2, rtol=1.6e-2
    )
