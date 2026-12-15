import math

import pytest
import torch

import mcoplib.op as _ops
from mcoplib.custom_ops import (
    fused_add_rms_norm_dynamic_per_token_quant_padding_output as _rms_quant_int8,
)
from mcoplib.custom_ops import (
    fused_fp8_add_rms_norm_dynamic_per_token_quant_padding_output as _rms_quant_fp8,
)

pytestmark = pytest.mark.native_gpu

# The kernel dispatches on input.size(-1): five specialized branches use vec4
# (float arithmetic), everything else uses the scalar generic branch (bf16
# products). The generic branch's scale pointer is written at byte offset
# hidden_size, so hidden_size must be a multiple of 4 or the float store is
# misaligned and traps; keep generic sizes 4-aligned.
SPECIALIZED_HIDDEN = [3072, 4096, 5120, 6144, 7168]
GENERIC_HIDDEN = [64, 2048, 7172]
ALL_HIDDEN = GENERIC_HIDDEN + SPECIALIZED_HIDDEN

_FP32_EPS = torch.finfo(torch.float32).eps
_FP8_MAX = 448.0


def _align_packed(hidden):
    # Same layout the sglang fused path uses: 2*pad_size bytes per row, the
    # first hidden_size bytes are codes and the next 4 hold the fp32 scale.
    return math.ceil((hidden // 2 + 2) / 256) * 256


def _make_tensors(rows, hidden, residual, pattern):
    seed = (hidden * 1000003 + rows * 9176 + (3 if residual else 0)
            + len(pattern) * 7) % (2 ** 31)
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def pattern_tensor():
        if pattern == "ones":
            return torch.ones(rows, hidden, dtype=torch.bfloat16, device="cuda")
        if pattern == "zero":
            return torch.zeros(rows, hidden, dtype=torch.bfloat16, device="cuda")
        if pattern == "tiny":
            return (torch.randn(rows, hidden, dtype=torch.float32, device="cuda",
                                generator=gen) * 1e-4).to(torch.bfloat16)
        return torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda",
                           generator=gen)

    input = pattern_tensor()
    weight = torch.randn(hidden, dtype=torch.bfloat16, device="cuda", generator=gen)
    res = pattern_tensor() if residual else None
    return input, res, weight


def _reference(input, residual_orig, weight, eps, fp8, specialized):
    """CPU fp64 reference mirroring the kernel's branch-specific rounding.

    Generic branch multiplies in bf16 (both the absmax term and the quant input
    are rounded to bf16), specialized branches keep float arithmetic.
    """
    ic = input.detach().cpu()
    wc = weight.detach().cpu()
    if residual_orig is not None:
        sum64 = ic.double() + residual_orig.detach().cpu().double()
        x_gen = sum64.to(torch.bfloat16)
        x_spec = sum64
        ss = sum64.pow(2).sum(-1)
        residual_ref = sum64.to(torch.bfloat16)
    else:
        x_gen = ic
        x_spec = ic.double()
        ss = ic.double().pow(2).sum(-1)
        residual_ref = None

    hidden = ic.shape[-1]
    rms = torch.rsqrt(ss / hidden + eps)
    wd = wc.double()
    qmax = _FP8_MAX if fp8 else 127.0
    min_scale = 1.0 / (_FP8_MAX * _FP8_MAX) if fp8 else _FP32_EPS

    if specialized:
        qval = x_spec * wd * rms[:, None]
        absmax = (x_spec * wd).abs().amax(-1)
        x_used = x_spec
    else:
        tmp = (x_gen.double() * rms[:, None]).to(torch.bfloat16)
        qval = (tmp.double() * wd).to(torch.bfloat16)
        absmax = ((x_gen.double() * wd).to(torch.bfloat16).double()).abs().amax(-1)
        x_used = x_gen.double()

    scale = (absmax * rms / qmax).clamp_min(min_scale)
    out_rms = (x_used * rms[:, None] * wd).to(torch.bfloat16)
    return {
        "residual": residual_ref,
        "rms": rms,
        "qval": qval.double(),
        "scale": scale,
        "out_rms": out_rms,
    }


def _quantize(ratio, fp8):
    if fp8:
        return torch.clamp(ratio, -_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return torch.round(ratio).clamp(-127, 127).to(torch.int8)


def _code_bytes(t):
    return t.contiguous().view(torch.uint8)


def _assert_codes(actual, ratio, fp8):
    """Code must match; a neighbouring code is allowed only when the reference
    ratio lies within fp32 uncertainty of a decision boundary."""
    delta = 8 * _FP32_EPS * torch.clamp(ratio.abs(), min=1.0)
    ref = _code_bytes(_quantize(ratio, fp8))
    lo = _code_bytes(_quantize(ratio - delta, fp8))
    hi = _code_bytes(_quantize(ratio + delta, fp8))
    act = _code_bytes(actual.cpu())
    near = lo != hi
    ok = (act == ref) | (near & ((act == lo) | (act == hi)))
    bad = (~ok).sum().item()
    assert bad == 0, (
        f"{bad}/{ok.numel()} code(s) differ from reference; "
        f"max |ratio|={ratio.abs().max().item():.4g}"
    )


def _check_quant(actual, scales, ref, fp8):
    torch.testing.assert_close(
        scales.float().cpu().reshape(-1), ref["scale"].float().reshape(-1),
        rtol=3e-5, atol=1e-10,
    )
    ratio = ref["qval"].float() * (1.0 / scales.float().cpu()[:, 0])[:, None]
    _assert_codes(actual, ratio, fp8)


def _check_rms(actual, ref):
    torch.testing.assert_close(
        actual.float().cpu(), ref["out_rms"].float(), rtol=0.016, atol=1e-4
    )


def _check_packing(packed, out_q, scales, ref, hidden, pad_size, fp8,
                   input, residual, residual_orig, weight, input0, weight0, eps):
    rows = input.shape[0]
    # 1) Python wrapper layout: codes in [0, hidden), fp32 scale at hidden.
    pk = packed.cpu().view(torch.uint8)
    assert pk.shape[-1] == 2 * pad_size
    assert torch.equal(pk[:, :hidden], _code_bytes(out_q.cpu()))
    packed_scale = pk[:, hidden:hidden + 4].contiguous().view(torch.float32)
    assert torch.equal(packed_scale, scales.cpu())

    # 2) Kernel must not write past the scale: pre-fill a raw buffer with a
    # sentinel and call the native op so the padding bytes are observable.
    buf = torch.full((rows, 2 * pad_size), 0x7F, dtype=torch.uint8, device="cuda")
    out_arg = buf.view(torch.float8_e4m3fn if fp8 else torch.int8)
    rms_buf = torch.empty_like(input)
    q_buf = torch.empty((rows, hidden),
                        dtype=torch.float8_e4m3fn if fp8 else torch.int8,
                        device="cuda")
    scales_buf = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
    res_arg = residual_orig.clone() if residual_orig is not None else None
    _ops.fused_add_rms_norm_dynamic_per_token_quant_padding_output(
        out_arg, rms_buf, q_buf, scales_buf, input, res_arg, weight, pad_size, eps
    )
    buf_c = buf.cpu()
    assert torch.equal(buf_c[:, :hidden], _code_bytes(q_buf.cpu()))
    assert torch.equal(
        buf_c[:, hidden + 4:],
        torch.full_like(buf_c[:, hidden + 4:], 0x7F),
    ), "kernel wrote into the row padding"
    assert torch.equal(
        buf_c[:, hidden:hidden + 4].contiguous().view(torch.float32),
        scales_buf.cpu(),
    )

    # 3) In-place residual and untouched input/weight.
    assert torch.equal(input, input0), "input was modified"
    assert torch.equal(weight, weight0), "weight was modified"
    if residual_orig is not None:
        assert torch.equal(residual.cpu(), ref["residual"]), "residual is not bf16(input+residual)"


def _run_padding(hidden, rows, fp8, residual, pattern, check, eps=1e-6):
    specialized = hidden in SPECIALIZED_HIDDEN
    pad_size = _align_packed(hidden)
    input, res, weight = _make_tensors(rows, hidden, residual, pattern)
    input0, weight0 = input.clone(), weight.clone()
    residual_orig = res.clone() if res is not None else None

    fn = _rms_quant_fp8 if fp8 else _rms_quant_int8
    packed, residual_out, out_rms, out_q, scales = fn(
        input, res, weight, pad_size, eps
    )
    ref = _reference(input, residual_orig, weight, eps, fp8, specialized)

    if check == "rms":
        _check_rms(out_rms, ref)
    elif check == "quant":
        _check_quant(out_q, scales, ref, fp8)
    elif check == "packing":
        _check_packing(packed, out_q, scales, ref, hidden, pad_size, fp8,
                       input, residual_out, residual_orig, weight, input0, weight0, eps)
    else:
        raise ValueError(check)


@pytest.mark.parametrize("hidden", ALL_HIDDEN)
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("pattern", ["ones", "mixed", "zero", "tiny"])
@pytest.mark.parametrize("check", ["rms", "quant", "packing"])
def test_rms_quantization_and_packed_outputs(hidden, rows, residual, pattern, check):
    _run_padding(hidden, rows, False, residual, pattern, check)


@pytest.mark.parametrize("hidden", ALL_HIDDEN)
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("pattern", ["ones", "mixed", "zero", "tiny"])
@pytest.mark.parametrize("check", ["rms", "quant", "packing"])
def test_fp8_rms_quantization_and_packed_outputs(hidden, rows, residual, pattern, check):
    _run_padding(hidden, rows, True, residual, pattern, check)


@pytest.mark.parametrize("eps", [1e-6, 1e-4, .25])
@pytest.mark.parametrize("hidden", [64, 2048, 3072, 7168, 7172])
@pytest.mark.parametrize("residual", [False, True])
def test_epsilon_changes_small_input_quantization(eps, hidden, residual):
    _run_padding(hidden, 3, False, residual, "tiny", "quant", eps=eps)


@pytest.mark.parametrize("eps", [1e-6, .25])
@pytest.mark.parametrize("hidden", [64, 7172])
@pytest.mark.parametrize("residual", [False, True])
def test_fp8_epsilon_changes_small_input_quantization(eps, hidden, residual):
    _run_padding(hidden, 3, True, residual, "tiny", "quant", eps=eps)


@pytest.mark.parametrize("hidden", GENERIC_HIDDEN)
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("pattern", ["ones", "mixed", "tiny"])
def test_generic_branch_aux_rms_is_weighted(hidden, residual, pattern):
    # The generic branch's auxiliary normalized output must be weighted, like
    # the specialized branches and the reference implementation.
    _run_padding(hidden, 3, False, residual, pattern, "rms")
