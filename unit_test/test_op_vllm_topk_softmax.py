import sys

import pytest
import torch

import mcoplib._moe_C  # noqa: F401  registers torch.ops._moe_C.topk_softmax

TARGET_GBPS = 1300.0        # single-die C500 target
DATASHEET_DUAL = 3480.0     # dual-die datasheet peak (context only)
COS_SIM_PASS = 0.99999

# (num_experts, topk) pairs derived from the required config tuples
#   (NUM_SHARED, NUM_EXPERTS, NUM_EXPERT_GROUP, TOPK_GROUP, TOPK)
# The GROUP / SHARED columns are model-config context and do not map to
# topk_softmax kernel args; only (num_experts, topk) reach the op.
CONFIGS = [
    (160, 8), (256, 8), (288, 8), (320, 8), (384, 8), (448, 8), (896, 16),
    (160, 9), (256, 9), (320, 9), (384, 9), (448, 9),
]

# token sweep: small -> latency bound, large -> bandwidth bound
TOKEN_SWEEP = [1, 16, 64, 256, 1024, 4096,5760, 8192, 16384, 32768]

WARMUP = 20
ITERS = 100


def topk_softmax(topk_weights, topk_indices, token_expert_indices,
                 gating_output, renormalize=False, bias=None):
    torch.ops._moe_C.topk_softmax(
        topk_weights, topk_indices, token_expert_indices,
        gating_output, renormalize, bias)


def reference(gating_output, topk, renormalize, bias=None):
    """torch softmax + topk reference (fp32)."""
    g = gating_output.float()
    probs = torch.softmax(g, dim=-1)
    if bias is not None:
        choice = probs + bias.float().unsqueeze(0)
    else:
        choice = probs
    # select by (biased) choice, but return unbiased probs as weights
    _, idx = torch.topk(choice, topk, dim=-1)
    w = torch.gather(probs, 1, idx)
    if renormalize:
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return w, idx


def cos_sim(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    denom = (a.norm() * b.norm()).clamp_min(1e-30)
    return float((a @ b) / denom)


def values_match(gating_output, idx_ref, idx_test):
    """Tie-safe: the *values* at the selected experts must match as a set."""
    g = gating_output.float()
    vr = torch.gather(g, 1, idx_ref.long()).sort(dim=-1).values
    vt = torch.gather(g, 1, idx_test.long()).sort(dim=-1).values
    return torch.allclose(vr, vt, atol=1e-2, rtol=1e-2)


def bench_one(num_experts, topk, renormalize, dtype, verbose=True):
    peak = 0.0
    all_pass = True
    for T in TOKEN_SWEEP:
        gating = torch.randn((T, num_experts), dtype=dtype, device="cuda")
        tw = torch.empty((T, topk), dtype=torch.float32, device="cuda")
        ti = torch.empty((T, topk), dtype=torch.int32, device="cuda")
        tei = torch.empty((T, topk), dtype=torch.int32, device="cuda")

        # correctness
        topk_softmax(tw, ti, tei, gating, renormalize, None)
        torch.cuda.synchronize()
        w_ref, idx_ref = reference(gating, topk, renormalize, None)
        # sort both weight vectors descending for a stable cos_sim
        w_test_sorted = tw.sort(dim=-1, descending=True).values
        w_ref_sorted = w_ref.sort(dim=-1, descending=True).values
        cs = cos_sim(w_ref_sorted, w_test_sorted)
        vm = values_match(gating, idx_ref, ti)
        ok = (cs >= COS_SIM_PASS) and vm
        all_pass = all_pass and ok

        # timing
        for _ in range(WARMUP):
            topk_softmax(tw, ti, tei, gating, renormalize, None)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(ITERS):
            topk_softmax(tw, ti, tei, gating, renormalize, None)
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / ITERS

        read_bytes = T * num_experts * gating.element_size()
        write_bytes = T * topk * (4 + 4 + 4)
        gbps = (read_bytes + write_bytes) / (ms * 1e-3) / 1e9
        peak = max(peak, gbps)

        if verbose:
            status = "OK  " if ok else "FAIL"
            print(f"[topk_softmax] E={num_experts:4d} k={topk:2d} "
                  f"renorm={int(renormalize)} T={T:6d}  "
                  f"cos_sim={cs:.6f} {status} "
                  f"{ms:8.4f} ms  {gbps:8.1f} GB/s")
    return peak, all_pass


def main():
    dtype = torch.bfloat16
    if len(sys.argv) > 1 and sys.argv[1] == "fp32":
        dtype = torch.float32
    print(f"=== topk_softmax bandwidth/accuracy  dtype={dtype} ===")
    global_peak = 0.0
    global_pass = True
    peak_table = []
    for (E, k) in CONFIGS:
        for renorm in (False, True):
            peak, ok = bench_one(E, k, renorm, dtype)
            global_peak = max(global_peak, peak)
            global_pass = global_pass and ok
            peak_table.append((E, k, renorm, peak, ok))
            print()

    print("================ PEAK PER CONFIG ================")
    for (E, k, renorm, peak, ok) in peak_table:
        print(f"  E={E:4d} k={k:2d} renorm={int(renorm)}: "
              f"peak {peak:8.1f} GB/s  {'PASS' if ok else 'FAIL'}")
    reached = "reached" if global_peak >= TARGET_GBPS else "NOT reached"
    print(f"\nPeak bandwidth: {global_peak:.1f} GB/s  "
          f"(single-die target {int(TARGET_GBPS)} -> {reached}; "
          f"dual-die datasheet {int(DATASHEET_DUAL)})")
    print(f"Accuracy: {'ALL PASS' if global_pass else 'SOME FAILED'} "
          f"(cos_sim >= {COS_SIM_PASS})")
    sys.exit(0 if global_pass else 1)


if __name__ == "__main__":
    main()


# ============================================================
# Row-padded gating_output (vLLM 0.34): Inductor can hand the router a
# view whose row stride is larger than num_experts, e.g. a [M, 60] view of
# a [M, 64] GEMM output. The fused fast paths require packed rows, so the
# launcher must fall back to the stride-aware unfused path.
# ============================================================

def _row_padded_reference(gating, topk, sigmoid, routed_scaling_factor=1.0):
    if sigmoid:
        scores = torch.sigmoid(gating.float())
    else:
        scores = torch.softmax(gating.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(scores, topk, dim=-1)
    if sigmoid:
        topk_weights = topk_weights * routed_scaling_factor
    return topk_weights, topk_ids


def _check_selected_probs(gating, weights, indices, sigmoid):
    """Every selected expert's weight must equal its reference probability.

    This validates that the stride-aware path reads the right row elements,
    independent of tie-breaking order between the fused and unfused kernels.
    """
    scores = (torch.sigmoid(gating.float()) if sigmoid
              else torch.softmax(gating.float(), dim=-1))
    gathered = scores.gather(1, indices.long())
    torch.testing.assert_close(weights, gathered, rtol=1e-5, atol=1e-6)
    num_tokens, topk = indices.shape
    for r in range(num_tokens):
        row = indices[r].tolist()
        assert len(set(row)) == topk, "duplicate expert ids"
        assert all(0 <= e < gating.shape[1] for e in row), "expert id out of range"


@pytest.mark.parametrize("num_experts,padding", [(60, 4), (128, 32), (288, 24)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_topk_softmax_row_padded(num_experts, padding, dtype):
    device = "cuda"
    num_tokens, topk = 7, 4
    base = torch.randn(num_tokens, num_experts + padding, dtype=dtype,
                       device=device)
    gating = base[:, :num_experts]  # stride(0) = num_experts + padding
    assert gating.stride(0) != num_experts and gating.stride(1) == 1

    topk_weights = torch.empty(num_tokens, topk, dtype=torch.float32,
                               device=device)
    topk_indices = torch.empty(num_tokens, topk, dtype=torch.int32,
                               device=device)
    token_expert_indices = torch.empty(num_tokens, topk, dtype=torch.int32,
                                       device=device)
    torch.ops._moe_C.topk_softmax(topk_weights, topk_indices,
                                  token_expert_indices, gating, False, None,
                                  None)
    _check_selected_probs(gating, topk_weights, topk_indices, sigmoid=False)

    if dtype == torch.float32:
        ref_w, ref_i = _row_padded_reference(gating, topk, sigmoid=False)
        torch.testing.assert_close(topk_weights, ref_w, rtol=1e-5, atol=1e-6)
        assert torch.equal(topk_indices, ref_i.to(torch.int32))


@pytest.mark.parametrize("num_experts,padding", [(60, 4), (256, 64)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_topk_sigmoid_row_padded(num_experts, padding, dtype):
    device = "cuda"
    num_tokens, topk = 7, 4
    base = torch.randn(num_tokens, num_experts + padding, dtype=dtype,
                       device=device)
    gating = base[:, :num_experts]
    assert gating.stride(0) != num_experts

    topk_weights = torch.empty(num_tokens, topk, dtype=torch.float32,
                               device=device)
    topk_indices = torch.empty(num_tokens, topk, dtype=torch.int32,
                               device=device)
    token_expert_indices = torch.empty(num_tokens, topk, dtype=torch.int32,
                                       device=device)
    torch.ops._moe_C.topk_sigmoid(topk_weights, topk_indices,
                                  token_expert_indices, gating, False, None,
                                  1.0, None)
    _check_selected_probs(gating, topk_weights, topk_indices, sigmoid=True)

    if dtype == torch.float32:
        ref_w, ref_i = _row_padded_reference(gating, topk, sigmoid=True)
        torch.testing.assert_close(topk_weights, ref_w, rtol=1e-5, atol=1e-6)
        assert torch.equal(topk_indices, ref_i.to(torch.int32))
