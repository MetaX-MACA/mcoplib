# SPDX-License-Identifier: Apache-2.0
"""Correctness/graph contracts for the native Step5 four-way fusion.

Run: CUDA_VISIBLE_DEVICES=0 python -m pytest -q unit_test/test_step5_qknorm_rope_fp8_cache.py
An isolated build can be loaded with MCOPLIB_STEP5_TEST_LIBRARY=/path/to/step5.so.
"""
import os

import pytest
import torch

if os.environ.get("MCOPLIB_STEP5_TEST_LIBRARY"):
    torch.ops.load_library(os.environ["MCOPLIB_STEP5_TEST_LIBRARY"])

import mcoplib._meta_registrations  # noqa: F401 -- native schema and FakeTensor support

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/MACA")
FP8 = torch.float8_e4m3fn


def make_case(t=17, qh=32, kvh=2, rp=32, page=16, blocks=1024,
              device="cuda", negative=True):
    torch.manual_seed(1203 + t + rp)
    qkv = torch.randn(t, (qh + 2 * kvh) * 192, device=device, dtype=torch.bfloat16)
    wq = torch.randn(192, device=device) * 0.25
    wk = torch.randn(192, device=device) * 0.25
    max_pos = 4096
    angles = torch.randn(max_pos, rp, device=device)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    positions = torch.randint(max_pos, (t,), device=device)
    if t:
        positions[0] = max_pos - 1
    slots = torch.randperm(blocks * page, device=device)[:t]
    assert slots.numel() == t
    if negative and t:
        slots[::7] = -1
        if t > 1:
            slots[1] = blocks * page  # upper-out-of-range slots also skip
    cache = (torch.randn(2, blocks, page, kvh, 192, device=device) * 0.1).to(FP8)
    return dict(qkv=qkv, q_weight=wq, k_weight=wk, cos=cos, sin=sin,
                positions=positions, slot_mapping=slots,
                q_scale=torch.tensor(0.25, device=device),
                k_scale=torch.tensor([0.5], device=device),
                v_scale=torch.tensor([0.125], device=device),
                kv_cache=cache, num_q_heads=qh, num_kv_heads=kvh,
                rotary_pairs=rp, prefill=False,
                q_out=torch.empty(t, qh * 192, device=device, dtype=FP8))


def reference(d):
    t, qh, kvh = d["qkv"].shape[0], d["num_q_heads"], d["num_kv_heads"]
    rp = d["rotary_pairs"]
    x = d["qkv"].view(t, qh + 2 * kvh, 192).float()
    c = d["cos"][d["positions"]].float().unsqueeze(1)
    s = d["sin"][d["positions"]].float().unsqueeze(1)

    def norm_rope(x, w):
        y = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + d.get("eps", 1e-6))
             * (w + d.get("norm_weight_bias", 1.0))).bfloat16().float()
        lo, hi = y[..., :rp], y[..., rp:2 * rp]
        rotated = torch.cat(((lo * c - hi * s).bfloat16().float(),
                             (hi * c + lo * s).bfloat16().float(), y[..., 2 * rp:]), -1)
        # Different FP32 reduction trees can cross a BF16 rounding midpoint.
        # Propagate one BF16 ULP through the two RoPE products; cancellation
        # near zero can then exceed one ULP of the final FP8 value.
        def bf16_ulp(v):
            return torch.exp2(torch.floor(torch.log2(v.abs().clamp_min(2**-126))) - 7)
        u = bf16_ulp(y)
        lo_u, hi_u = u[..., :rp], u[..., rp:2 * rp]
        propagated = torch.cat((lo_u * c.abs() + hi_u * s.abs(),
                                hi_u * c.abs() + lo_u * s.abs(), u[..., 2 * rp:]), -1)
        return rotated, propagated + bf16_ulp(rotated)

    def quant(x, scale):
        # Match the native static quantizer and production Triton: compute
        # an FP32 reciprocal once, then multiply (division can round differently).
        return (x * scale.reciprocal()).clamp(-448, 448).to(FP8)

    q, q_error = norm_rope(x[:, :qh], d["q_weight"])
    k, k_error = norm_rope(x[:, qh:qh + kvh], d["k_weight"])
    q = quant(q, d["q_scale"]).reshape(t, qh * 192)
    k = quant(k, d["k_scale"])
    v = quant(x[:, qh + kvh:], d["v_scale"])
    return q, k, v, (q_error / d["q_scale"]).reshape(t, qh * 192), k_error / d["k_scale"]


def assert_fp8(actual, expected, roundoff=0):
    assert actual.dtype == expected.dtype == FP8
    if not actual.numel():
        return
    a, e = actual.float(), expected.float()
    assert torch.isfinite(a).all()
    # FP8 rounding plus propagated BF16 boundary error; also bound mismatch rate.
    ulp = torch.exp2(torch.floor(torch.log2(e.abs().clamp_min(2**-6))) - 3)
    assert ((a - e).abs() <= ulp + roundoff + 1e-7).all(), (a - e).abs().max().item()
    # +0 and -0 represent the same value; fused arithmetic can change zero sign.
    mismatch = (a != e).float().mean()
    assert mismatch <= 1e-3, mismatch.item()


def check_result(d, out, dep, expected, before, original):
    assert out.shape == (d["qkv"].shape[0], d["num_q_heads"] * 192)
    assert out.is_contiguous() and dep.shape == (0,) and dep.device == out.device
    assert torch.equal(d["qkv"], original)
    q, k, v, q_error, k_error = expected
    assert_fp8(out, q, q_error)
    cache = d["kv_cache"]
    slots = d["slot_mapping"]
    capacity = cache.shape[1] * cache.shape[2]
    valid = (slots >= 0) & (slots < capacity)
    flat_bytes = cache.view(torch.uint8).flatten(1, 2)
    # Compare K and V only at written slots; unused capacity cannot dilute errors.
    assert_fp8(flat_bytes[0, slots[valid]].view(FP8), k.view(torch.uint8)[valid].view(FP8), k_error[valid])
    assert_fp8(flat_bytes[1, slots[valid]].view(FP8), v.view(torch.uint8)[valid].view(FP8))
    untouched = torch.ones(capacity, device=slots.device, dtype=torch.bool)
    untouched[slots[valid]] = False
    assert torch.equal(flat_bytes[:, untouched], before.flatten(1, 2)[:, untouched])


def run_case(d):
    expected = reference(d)
    before = d["kv_cache"].view(torch.uint8).clone()
    original = d["qkv"].clone()
    dep = torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(**d)
    out = d["q_out"]
    check_result(d, out, dep, expected, before, original)
    return out, dep


@pytest.mark.parametrize("rp", [32, 96])
@pytest.mark.parametrize("t,qh,kvh,prefill", [(8192, 16, 1, True)] +
                         [(t, 32, 2, False) for t in (8, 16, 32, 64, 128, 256)])
def test_jira_matrix(t, qh, kvh, prefill, rp):
    d = make_case(t, qh, kvh, rp)
    d["prefill"] = prefill
    run_case(d)


@pytest.mark.parametrize("rp", [32, 96])
@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("t,qh,kvh", [(0, 16, 1), (1, 32, 2), (3, 16, 1), (5, 32, 2), (17, 16, 1), (257, 32, 2)])
def test_tail_empty_and_dispatch(t, qh, kvh, rp, prefill):
    d = make_case(t, qh, kvh, rp, page=7, blocks=64)
    d.update(prefill=prefill, eps=1e-5, norm_weight_bias=0.0)
    d["q_out"] = torch.empty(t, qh * 192, device="cuda", dtype=FP8)
    out, _ = run_case(d)
    assert out is d["q_out"]


@pytest.mark.parametrize("rp", [32, 96])
def test_non_power_scales_and_saturation(rp):
    d = make_case(32, rp=rp)
    d["q_scale"].fill_(0.03)
    d["k_scale"].fill_(0.07)
    d["v_scale"].fill_(0.0011)
    d["qkv"][0].zero_()
    run_case(d)


def test_all_slots_skipped_q_still_written():
    d = make_case()
    d["slot_mapping"].fill_(-1)
    run_case(d)


def test_partial_rope_tail():
    d = make_case(rp=32)
    d["cos"].zero_()
    d["sin"].fill_(1)
    run_case(d)


def test_page_boundaries():
    d = make_case(t=6, negative=False)
    d["slot_mapping"].copy_(torch.tensor([0, 15, 16, 31, 32, 16383], device="cuda"))
    run_case(d)


def test_nondefault_stream_and_graph_scale_replay():
    d = make_case(t=33, negative=False)
    d["q_out"] = torch.empty(33, 32 * 192, device="cuda", dtype=FP8)
    before, original = d["kv_cache"].view(torch.uint8).clone(), d["qkv"].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Producer and fusion on the same non-default stream.
        d["qkv"].mul_(0.75)
        original = d["qkv"].clone()
        for _ in range(3):
            torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(**d)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dep = torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(**d)
            out = d["q_out"]
        # Replay must read the new device scale values, not captured host scalars.
        d["q_scale"].fill_(0.5)
        d["k_scale"].fill_(0.25)
        d["v_scale"].fill_(0.0625)
        d["qkv"].add_(0.125)
        original = d["qkv"].clone()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    check_result(d, out, dep, reference(d), before, original)


def test_compile_and_fake():
    d = make_case(t=8)
    expected, before, original = reference(d), d["kv_cache"].view(torch.uint8).clone(), d["qkv"].clone()
    # AOT functionalization sees the two explicit mutations and the fresh dummy.
    compiled = torch.compile(
        torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default,
        backend="aot_eager", fullgraph=True,
    )
    dep = compiled(**d)
    out = d["q_out"]
    check_result(d, out, dep, expected, before, original)


@pytest.mark.parametrize("hidden_cache", [False, True])
def test_compile_cache_consumer_dependency(hidden_cache):
    d = make_case(t=5, qh=16, kvh=1, rp=96, negative=False)
    d["prefill"] = True

    if hidden_cache:
        # vLLM-style boundary: both custom ops access the original layer cache
        # outside the compiled graph. AOT must not clone just the writer's cache.
        @torch.library.custom_op("step5_test::prepare_hidden_cache", mutates_args=())
        def prepare(qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty_like(d["q_out"])
            dependency = torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(
                **dict(d, qkv=qkv, q_out=out)
            )
            return out, dependency

        @prepare.register_fake
        def _(qkv):
            return (qkv.new_empty((qkv.shape[0], 16 * 192), dtype=FP8),
                    qkv.new_empty((0,), dtype=FP8))

        @torch.library.custom_op("step5_test::consume_hidden_cache", mutates_args=())
        def consume(dependency: torch.Tensor) -> torch.Tensor:
            return d["kv_cache"].clone()

        @consume.register_fake
        def _(dependency):
            return dependency.new_empty(d["kv_cache"].shape)
    else:
        # When cache is visible to AOT, pass its functionalized value to the
        # consumer too; reading an undeclared captured alias would see old data.
        @torch.library.custom_op("step5_test::consume_visible_cache", mutates_args=())
        def consume(dependency: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
            return cache.clone()

        @consume.register_fake
        def _(dependency, cache):
            return torch.empty_like(cache)

    def step(qkv):
        if hidden_cache:
            out, dependency = prepare(qkv)
            observed = consume(dependency)
        else:
            dependency = torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(
                **dict(d, qkv=qkv)
            )
            out = d["q_out"]
            observed = consume(dependency, d["kv_cache"])
        return out, dependency, observed

    compiled = torch.compile(step, backend="aot_eager", fullgraph=True)
    previous_dep = None
    for _ in range(2):
        d["qkv"].add_(0.125)
        original = d["qkv"].clone()
        before = d["kv_cache"].view(torch.uint8).clone()
        expected = reference(d)
        out, dep, observed = compiled(d["qkv"])
        check_result(d, out, dep, expected, before, original)
        assert dep is not previous_dep
        assert torch.equal(observed.view(torch.uint8), d["kv_cache"].view(torch.uint8))
        previous_dep = dep


@pytest.mark.parametrize("bad", ["qkv_dtype", "positions_dtype", "cache_dtype", "heads",
                                "rp", "weights", "scale", "cache_shape", "q_out",
                                "noncontiguous", "unaligned", "overlap", "eps", "cpu_scale"])
def test_reject_invalid_metadata(bad):
    d = make_case(t=8)
    if bad == "qkv_dtype": d["qkv"] = d["qkv"].float()
    elif bad == "positions_dtype": d["positions"] = d["positions"].int()
    elif bad == "cache_dtype": d["kv_cache"] = d["kv_cache"].bfloat16()
    elif bad == "heads": d["num_q_heads"] = 8
    elif bad == "rp": d["rotary_pairs"] = 64
    elif bad == "weights": d["q_weight"] = d["q_weight"][:191]
    elif bad == "scale": d["q_scale"] = torch.ones(2, device="cuda")
    elif bad == "cache_shape": d["kv_cache"] = d["kv_cache"][0]
    elif bad == "q_out": d["q_out"] = torch.empty(8, 32 * 192 - 8, device="cuda", dtype=FP8)
    elif bad == "noncontiguous": d["qkv"] = d["qkv"].t().contiguous().t()
    elif bad == "unaligned":
        storage = torch.empty(d["qkv"].numel() + 1, device="cuda", dtype=torch.bfloat16)
        d["qkv"] = storage[1:].view_as(d["qkv"])
    elif bad == "overlap": d["q_out"] = d["qkv"].view(torch.uint8).flatten()[:8 * 32 * 192].view(FP8).view(8, -1)
    elif bad == "eps": d["eps"] = float("nan")
    elif bad == "cpu_scale": d["q_scale"] = torch.tensor(0.5)
    with pytest.raises(RuntimeError, match="step5_fp8_cache"):
        torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(**d)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two devices")
def test_device_guard_and_mixed_device_rejection():
    with torch.cuda.device(1):
        d = make_case(t=8, device="cuda:1")
    with torch.cuda.device(0):
        run_case(d)
        assert torch.cuda.current_device() == 0
        d["k_scale"] = torch.ones(1, device="cuda:0")
        with pytest.raises(RuntimeError, match="qkv CUDA device"):
            torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(**d)


@pytest.mark.parametrize("invalid", [False, True])
def test_boxed_tensor_handles_released(invalid):
    """Both successful calls and rejected inputs must release owned ABI handles."""
    import gc

    def call_once():
        d = make_case(t=8, rp=32)
        if invalid:
            d["q_out"] = torch.empty(8, 6144, device="cuda", dtype=torch.bfloat16)
            with pytest.raises(RuntimeError, match="q_out"):
                torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(**d)
        else:
            torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(**d)

    call_once()  # Initialize generators/runtime before recording live memory.
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for _ in range(4):
        call_once()
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == before


def test_eager_dispatch_mode_observes_operator():
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default:
                seen.append(func)
            return func(*args, **(kwargs or {}))

    d = make_case(t=8, rp=32)
    expected = reference(d)
    before, original = d["kv_cache"].view(torch.uint8).clone(), d["qkv"].clone()
    with Observe():
        dep = torch.ops._C.step5_fused_qk_norm_rope_fp8_cache.default(**d)
        out = d["q_out"]
    assert len(seen) == 1
    check_result(d, out, dep, expected, before, original)
