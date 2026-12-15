"""Correctness + latency test for `prepare_moe_input`.

The operator turns the per-token expert routing (`topk_ids`, [num_tokens, topk])
into the expert-major layout the grouped GEMMs consume:

    expert_offsets      [E + 1]        prefix sums of the per-expert token counts
    blockscale_offsets  [E + 1]        same, but each expert rounded up to 128
    problem_sizes1      [E, 3]         [count, 2 * n, k]
    problem_sizes2      [E, 3]         [count, k, n]
    input_permutation   [num_tokens * topk]
                                       input_permutation[start] = token index
    output_permutation  [num_tokens * topk]
                                       output_permutation[flat] = expert-major slot

`input_permutation` / `output_permutation` are filled with `atomicAdd`, so the
order *inside* one expert is whatever the hardware produced; only the grouping
is part of the contract.  The checker therefore validates the grouping exactly
(multiset per expert) and the offsets / problem sizes bit-exactly.

The 12 reference shapes at the end are timed the way the mxbench runner times
them (L2 flushed between launches) and compared against the A100 reference
latencies; a shape is acceptable when C500 <= A100 / 0.75, i.e. it reaches at
least 75% of the A100 throughput.

Usage:
    python unit_test/test_prepare_moe_input.py --cases 2048 --warmup 10 --iters 100
"""

import argparse
import math
import os
import random
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

_RUNNING_TESTS = "pytest" in sys.modules
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_SGL_IMPORT_ERROR = None
try:
    import mcoplib.sgl_kernel  # noqa: F401
except Exception as exc:  # pragma: no cover - only hit without a build
    _SGL_IMPORT_ERROR = exc

DEFAULT_CASES = 2048
DEFAULT_WARMUP = 10
DEFAULT_ITERS = 100
DEFAULT_SEED = 20261126
DEVICE = "cuda"


# ============================================================
# Shapes
# ============================================================

# The reference shapes: (num_tokens, topk), benchmarked with the same
# configuration the mxbench runner uses (E = 256, n = 2048, k = 4096).
SWEEP_SHAPES: Tuple[Tuple[int, int], ...] = (
    (1, 2), (1, 6), (1, 8),
    (512, 2), (512, 6), (512, 8),
    (65535, 2), (65535, 6), (65535, 8),
    (8192, 2), (8192, 6), (8192, 8),
)
SWEEP_EXPERTS = 256
SWEEP_N = 2048
SWEEP_K = 4096

# A100 reference latencies (us) of the 12 reference shapes, as reported by the
# mxbench runner.  The acceptance rule is
#       ratio = A100_time / C500_time >= 75%      (i.e. C500 <= A100 / 0.75)
PERF_A100_US = {
    (1, 2): 37.570,
    (1, 6): 37.429,
    (1, 8): 39.130,
    (512, 2): 47.815,
    (512, 6): 48.734,
    (512, 8): 46.222,
    (65535, 2): 214.100,
    (65535, 6): 588.900,
    (65535, 8): 770.700,
    (8192, 2): 65.528,
    (8192, 6): 129.400,
    (8192, 8): 157.000,
}
# Required ratio: C500 must be at most A100/0.75.
PERF_RATIO_REQUIRED = 0.75
PERF_TARGETS = {
    shape: (a100, a100 / PERF_RATIO_REQUIRED)
    for shape, a100 in PERF_A100_US.items()
}

# Routing configurations of the mainstream MoE models.  (label, E, topk)
MODEL_PRESETS: Tuple[Tuple[str, int, int], ...] = (
    ("deepseek_v3", 256, 8),
    ("deepseek_v2", 160, 6),
    ("deepseek_v3_1", 256, 8),
    ("qwen3_235b", 128, 8),
    ("qwen3_30b", 128, 8),
    ("qwen3_next", 512, 10),
    ("mixtral_8x7b", 8, 2),
    ("mixtral_8x22b", 8, 2),
    ("llama4_maverick", 128, 1),
    ("llama4_scout", 16, 1),
    ("gpt_oss_120b", 128, 4),
    ("gpt_oss_20b", 32, 4),
    ("kimi_k2", 384, 8),
    ("glm_4_5", 160, 8),
    ("minimax_m2", 256, 8),
    ("dbrx", 16, 4),
    ("arctic", 128, 2),
    ("olmoe", 64, 8),
    ("granitemoe", 8, 2),
    ("jetmoe", 8, 2),
    ("phi_moe", 16, 2),
    ("ernie_4_5", 64, 6),
    ("hunyuan_large", 64, 8),
    ("seed_oss", 256, 8),
)

TOKEN_COUNTS = (1, 2, 3, 7, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
                8192, 16384, 32768, 65535)
TOPK_VALUES = (1, 2, 3, 4, 6, 8, 10, 16)
EXPERT_COUNTS = (1, 2, 8, 16, 32, 64, 128, 160, 256, 384, 512)

# Expert counts that cross MOE_MAX_SMEM_EXPERTS in prepare_moe_input.cu (the
# histogram keeps one int32 bin per expert in shared memory; above the limit it
# falls back to counting straight into global memory).  8192 is the last
# shared-memory size, 8193 the first fallback one, 16384 well inside it.  They
# are kept out of EXPERT_COUNTS so the broad grid stays on mainstream shapes.
LARGE_EXPERT_COUNTS = (8192, 8193, 16384)

# Routing distributions exercised by the correctness cases.
DISTS = ("uniform", "skewed", "hot", "single", "duplicates")


@dataclass(frozen=True)
class MoECase:
    case_id: int
    label: str
    num_tokens: int
    topk: int
    num_experts: int
    n: int
    k: int
    use_blockscale: bool
    dist: str = "uniform"

    @property
    def num_slots(self) -> int:
        return self.num_tokens * self.topk


def _case(cid: int, num_tokens: int, topk: int, num_experts: int, n: int,
          k: int, use_blockscale: bool, dist: str) -> MoECase:
    label = f"M{num_tokens}_K{topk}_E{num_experts}"
    if use_blockscale:
        label += "_bs"
    return MoECase(cid, label, num_tokens, topk, num_experts, n, k,
                   use_blockscale, dist)


def _sweep_cases() -> List[MoECase]:
    return [
        _case(i, tokens, topk, SWEEP_EXPERTS, SWEEP_N, SWEEP_K, False,
              "uniform")
        for i, (tokens, topk) in enumerate(SWEEP_SHAPES)
    ]


def build_cases(n_cases: int = DEFAULT_CASES, seed: int = DEFAULT_SEED
                ) -> List[MoECase]:
    """Sweep shapes first, then model presets, edge cases, and a broad sweep."""
    cases: List[MoECase] = _sweep_cases()[:n_cases]
    seen = {(c.num_tokens, c.topk, c.num_experts, c.use_blockscale, c.dist)
            for c in cases}
    rng = random.Random(seed)

    def add(num_tokens: int, topk: int, num_experts: int, n: int, k: int,
            use_blockscale: bool, dist: str) -> None:
        key = (num_tokens, topk, num_experts, use_blockscale, dist)
        if key in seen or len(cases) >= n_cases:
            return
        seen.add(key)
        cases.append(_case(len(cases), num_tokens, topk, num_experts, n, k,
                           use_blockscale, dist))

    # 1. Large expert counts: the only cases that leave the shared-memory
    #    histogram path.  8193 is not a multiple of the 256-thread prefix-sum
    #    block either, so the tail-chunk handling gets covered too.  Placed
    #    early so even a small --cases run still covers the branch.
    for experts in LARGE_EXPERT_COUNTS:
        for tokens, topk in ((3, 1), (512, 4), (4096, 8)):
            add(tokens, topk, experts, SWEEP_N, SWEEP_K, False, "uniform")
        add(1024, 4, experts, SWEEP_N, SWEEP_K, True, "hot")

    # 2. Model presets: every family over a spread of token counts.
    preset_tokens = (1, 8, 64, 512, 2048, 8192, 32768)
    for name, experts, topk in MODEL_PRESETS:
        for tokens in preset_tokens:
            add(tokens, topk, experts, SWEEP_N, SWEEP_K, False, "uniform")
            if len(cases) >= n_cases:
                break
        # one blockscale run per family (grouped-GEMM blockscale layout)
        add(2048, topk, experts, SWEEP_N, SWEEP_K, True, "uniform")

    # 3. Edge cases: one expert, one token, one slot, everything in one expert,
    #    duplicated experts inside a single token's top-k.
    for experts in (1, 2, 8):
        for tokens in (1, 2, 5, 16):
            for topk in (1, 2, 8):
                add(tokens, topk, experts, SWEEP_N, SWEEP_K, False, "uniform")
    for dist in ("single", "duplicates", "hot", "skewed"):
        for experts, topk in ((8, 2), (128, 8), (256, 8), (160, 6)):
            for tokens in (1, 64, 1024):
                add(tokens, topk, experts, SWEEP_N, SWEEP_K, False, dist)
                add(tokens, topk, experts, SWEEP_N, SWEEP_K, True, dist)

    # 4. Broad grid: tokens x topk x experts, both offset layouts.
    grid = [(t, k, e, bs)
            for t in TOKEN_COUNTS for k in TOPK_VALUES
            for e in EXPERT_COUNTS for bs in (False, True)]
    rng.shuffle(grid)
    for tokens, topk, experts, bs in grid:
        add(tokens, topk, experts, SWEEP_N, SWEEP_K, bs,
            rng.choice(DISTS))
        if len(cases) >= n_cases:
            break

    # 5. Fill any remainder with random plausible shapes.
    while len(cases) < n_cases:
        tokens = rng.choice(TOKEN_COUNTS + (5, 17, 33, 100, 777, 1234, 5000,
                                            12345, 40000))
        topk = rng.choice(TOPK_VALUES)
        experts = rng.choice(EXPERT_COUNTS)
        add(tokens, topk, experts, SWEEP_N, SWEEP_K, rng.random() < 0.25,
            rng.choice(DISTS))
    return cases


# ============================================================
# Input generation
# ============================================================

def _routing_ids(case: MoECase, gen: torch.Generator) -> torch.Tensor:
    """[num_tokens, topk] int32 expert ids on CPU."""
    m, topk, e = case.num_tokens, case.topk, case.num_experts
    if case.dist == "single":
        return torch.zeros(m, topk, dtype=torch.int32)
    if case.dist == "hot":
        # 80% of the traffic lands on the first 1/8 of the experts.
        hot = max(1, e // 8)
        mask = torch.rand(m, topk, generator=gen) < 0.8
        ids = torch.randint(0, e, (m, topk), generator=gen, dtype=torch.int32)
        ids = torch.where(mask, ids % hot, ids)
        return ids
    if case.dist == "skewed":
        # Zipf-ish: expert = floor(e * u^3) concentrates on the low ids.
        u = torch.rand(m, topk, generator=gen)
        return (u.pow(3) * e).to(torch.int64).clamp_(0, e - 1).to(torch.int32)
    if case.dist == "duplicates":
        # A token may route to the same expert more than once.
        ids = torch.randint(0, max(1, e // 4 + 1), (m, topk), generator=gen,
                            dtype=torch.int32)
        if topk >= 2:
            src, dst = ids[:, 0::2], ids[:, 1::2]
            width = min(src.size(1), dst.size(1))
            dst[:, :width] = src[:, :width]
        return ids
    return torch.randint(0, e, (m, topk), generator=gen, dtype=torch.int32)


def generate_inputs(case: MoECase, seed: int = DEFAULT_SEED):
    gen = torch.Generator()
    gen.manual_seed((seed + case.case_id * 7919) & 0x7FFFFFFF)
    ids = _routing_ids(case, gen)
    return ids.to(DEVICE)


def allocate_outputs(case: MoECase):
    e = case.num_experts
    n_slots = case.num_slots
    opts = dict(dtype=torch.int32, device=DEVICE)
    expert_offsets = torch.zeros(e + 1, **opts)
    blockscale_offsets = (torch.zeros(e + 1, **opts)
                          if case.use_blockscale else None)
    problem_sizes1 = torch.zeros(e, 3, **opts)
    problem_sizes2 = torch.zeros(e, 3, **opts)
    input_permutation = torch.full((n_slots,), -1, **opts)
    output_permutation = torch.full((n_slots,), -1, **opts)
    return (expert_offsets, blockscale_offsets, problem_sizes1, problem_sizes2,
            input_permutation, output_permutation)


def run_operator(case: MoECase, topk_ids, outputs):
    (expert_offsets, blockscale_offsets, problem_sizes1, problem_sizes2,
     input_permutation, output_permutation) = outputs
    torch.ops.sgl_kernel.prepare_moe_input(
        topk_ids, expert_offsets, blockscale_offsets, problem_sizes1,
        problem_sizes2, input_permutation, output_permutation,
        case.num_experts, case.n, case.k)


# ============================================================
# Reference implementation
# ============================================================

@dataclass
class Reference:
    expert_offsets: torch.Tensor
    blockscale_offsets: Optional[torch.Tensor]
    problem_sizes1: torch.Tensor
    problem_sizes2: torch.Tensor
    input_permutation: torch.Tensor   # one valid ordering
    output_permutation: torch.Tensor


def reference_prepare_moe_input(case: MoECase, topk_ids: torch.Tensor
                                ) -> Reference:
    ids = topk_ids.detach().to("cpu", torch.int64)
    e = case.num_experts
    topk = case.topk
    flat = ids.reshape(-1)
    total = flat.numel()

    counts = torch.bincount(flat, minlength=e)
    expert_offsets = torch.zeros(e + 1, dtype=torch.int64)
    expert_offsets[1:] = torch.cumsum(counts, dim=0)

    if case.use_blockscale:
        rounded = (counts + 127) // 128 * 128
        blockscale_offsets = torch.zeros(e + 1, dtype=torch.int64)
        blockscale_offsets[1:] = torch.cumsum(rounded, dim=0)
    else:
        blockscale_offsets = None

    problem_sizes1 = torch.zeros(e, 3, dtype=torch.int64)
    problem_sizes1[:, 0] = counts
    problem_sizes1[:, 1] = 2 * case.n
    problem_sizes1[:, 2] = case.k
    problem_sizes2 = torch.zeros(e, 3, dtype=torch.int64)
    problem_sizes2[:, 0] = counts
    problem_sizes2[:, 1] = case.k
    problem_sizes2[:, 2] = case.n

    # The kernel's within-expert order comes from atomicAdd, so pick any stable
    # order as the reference; the checker compares per-expert multisets.
    order = torch.argsort(flat, stable=True)
    output_permutation = torch.empty(total, dtype=torch.int64)
    output_permutation[order] = torch.arange(total, dtype=torch.int64)
    input_permutation = order // topk

    return Reference(expert_offsets, blockscale_offsets, problem_sizes1,
                     problem_sizes2, input_permutation, output_permutation)


# ============================================================
# Verification
# ============================================================

def check_outputs(case: MoECase, topk_ids: torch.Tensor, ref: Reference,
                  outputs) -> List[str]:
    (expert_offsets, blockscale_offsets, problem_sizes1, problem_sizes2,
     input_permutation, output_permutation) = outputs
    errors: List[str] = []

    def same(name, got, want):
        got_c = got.detach().to("cpu", torch.int64).reshape(want.shape)
        if not torch.equal(got_c, want):
            bad = (got_c != want).nonzero().flatten()[:6].tolist()
            errors.append(f"{name} mismatch at {bad}: "
                          f"got {got_c.reshape(-1)[bad].tolist()} "
                          f"want {want.reshape(-1)[bad].tolist()}")

    same("expert_offsets", expert_offsets, ref.expert_offsets)
    same("problem_sizes1", problem_sizes1, ref.problem_sizes1)
    same("problem_sizes2", problem_sizes2, ref.problem_sizes2)
    if case.use_blockscale:
        same("blockscale_offsets", blockscale_offsets, ref.blockscale_offsets)
    elif blockscale_offsets is not None:
        errors.append("blockscale_offsets should be None")

    total = case.num_slots
    topk = case.topk
    ip = input_permutation.detach().to("cpu", torch.int64)
    op = output_permutation.detach().to("cpu", torch.int64)
    flat = topk_ids.detach().to("cpu", torch.int64).reshape(-1)

    if ip.numel() != total or op.numel() != total:
        errors.append(f"permutation size {ip.numel()}/{op.numel()} != {total}")
        return errors

    # 1. output_permutation must be a bijection onto [0, total).
    if not torch.equal(torch.sort(op).values, torch.arange(total)):
        errors.append("output_permutation is not a permutation of 0..N-1")
        return errors

    # 2. every slot must land inside its own expert's range.
    off = ref.expert_offsets
    lo, hi = off[flat], off[flat + 1]
    outside = ((op < lo) | (op >= hi)).nonzero().flatten()
    if outside.numel():
        k = outside[:6].tolist()
        errors.append(f"{outside.numel()} slots outside their expert range, "
                      f"e.g. flat={k} expert={flat[k].tolist()} "
                      f"slot={op[k].tolist()}")

    # 3. the two permutations must describe the same mapping.
    inv = torch.empty(total, dtype=torch.int64)
    inv[op] = torch.arange(total)
    bad_ip = (ip != (inv // topk)).nonzero().flatten()
    if bad_ip.numel():
        k = bad_ip[:6].tolist()
        errors.append(f"input_permutation inconsistent at {k}: "
                      f"got {ip[k].tolist()} want {(inv // topk)[k].tolist()}")

    if errors:
        return errors

    # 4. per-expert multisets (expert, token) must match the reference.
    expert_of_slot = torch.repeat_interleave(torch.arange(case.num_experts),
                                             ref.expert_offsets.diff())
    key = expert_of_slot * (total + 1)
    got_keys = torch.sort(key + ip).values
    want_keys = torch.sort(key + ref.input_permutation).values
    if not torch.equal(got_keys, want_keys):
        diff = (got_keys != want_keys).nonzero().flatten()[:6].tolist()
        errors.append(f"per-expert token multiset mismatch, e.g. at {diff}")
    return errors


# ============================================================
# Timing
# ============================================================

# The mxbench runner flushes the L2 between launches, which costs this operator
# 5% (mid sizes) to 25% (large sizes) of its apparent latency -- matching the
# reference numbers requires reproducing that.  128 MiB >> the L2 of the card,
# so one zero_() between launches is enough.
_FLUSH = None


def _flush_buffer():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32,
                             device=DEVICE)
    return _FLUSH


def benchmark(case: MoECase, topk_ids, outputs, warmup: int,
              iters: int, flush: bool = True) -> float:
    flush_buf = _flush_buffer() if flush else None
    for _ in range(warmup):
        run_operator(case, topk_ids, outputs)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    base_ms = 0.0
    if flush:
        start.record()
        for _ in range(iters):
            flush_buf.zero_()
        end.record()
        end.synchronize()
        base_ms = start.elapsed_time(end) / iters

    start.record()
    for _ in range(iters):
        if flush:
            flush_buf.zero_()
        run_operator(case, topk_ids, outputs)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters - base_ms


# ============================================================
# Suite driver
# ============================================================

@dataclass
class SuiteResult:
    total: int
    passed: int
    failed: int
    times_ms: List[float]
    shape_times_ms: dict          # (num_tokens, topk, E) -> (us, cases)
    sweep_times_us: dict          # (num_tokens, topk) -> us


def _sweep_key(case: MoECase) -> Optional[Tuple[int, int]]:
    key = (case.num_tokens, case.topk)
    if key in PERF_TARGETS and case.num_experts == SWEEP_EXPERTS \
            and not case.use_blockscale and case.dist == "uniform":
        return key
    return None


def run_suite(n_cases: int, warmup: int, iters: int, seed: int,
              verbose: bool = True) -> SuiteResult:
    cases = build_cases(n_cases, seed)
    passed = failed = 0
    times: List[float] = []
    shape_times: dict = {}
    sweep_times: dict = {}

    for case in cases:
        topk_ids = generate_inputs(case, seed)
        outputs = allocate_outputs(case)
        run_operator(case, topk_ids, outputs)
        torch.cuda.synchronize()

        ref = reference_prepare_moe_input(case, topk_ids)
        errors = check_outputs(case, topk_ids, ref, outputs)

        t_ms = benchmark(case, topk_ids, outputs, warmup, iters, flush=False)
        times.append(t_ms)

        skey = shape_times.setdefault(
            (case.num_tokens, case.topk, case.num_experts), [0.0, 0])
        skey[0] += t_ms
        skey[1] += 1
        sweep_key = _sweep_key(case)
        if sweep_key is not None:
            sweep_times[sweep_key] = t_ms * 1e3

        if errors:
            failed += 1
            if verbose:
                detail = "; ".join(errors[:3])
                print(f"[{case.case_id + 1:5d}/{len(cases)}] FAIL "
                      f"{case.label:<24s} {detail}")
        else:
            passed += 1
            if verbose:
                print(f"[{case.case_id + 1:5d}/{len(cases)}] PASS "
                      f"{case.label:<24s} {t_ms * 1e3:8.2f} us")

    # The reference shapes are re-measured at the end: the first cases of a run
    # are taken while the device is still ramping its clocks, which inflates
    # the small shapes by up to 40%.  Median of three once everything is warm,
    # with the mxbench-style L2 flush so the numbers are comparable with the
    # A100 reference table.
    for case in cases[:len(SWEEP_SHAPES)]:
        key = _sweep_key(case)
        if key is None:
            continue
        ids = generate_inputs(case, seed)
        out = allocate_outputs(case)
        samples = sorted(benchmark(case, ids, out, warmup, iters, flush=True) * 1e3
                         for _ in range(3))
        sweep_times[key] = samples[1]

    return SuiteResult(len(cases), passed, failed, times, shape_times,
                       sweep_times)


def print_summary(result: SuiteResult, n_cases: int, warmup: int, iters: int,
                  seed: int) -> None:
    line = "=" * 110
    print(line)
    print(f"Cases      : {result.total}  (passed {result.passed}, "
          f"failed {result.failed})")
    print(f"Warmup     : {warmup}")
    print(f"Iterations : {iters}")
    print(f"Seed       : {seed}")
    if result.times_ms:
        avg = sum(result.times_ms) / len(result.times_ms) * 1e3
        print(f"Avg GPU Time    : {avg:.3f} us  (mean over passed cases)")
    print(line)
    print("Reference shapes ((num_tokens, topk), E=256, n=2048, k=4096, int32)")
    print("Latency is measured with an L2 flush between launches (as mxbench "
          "does).")
    print(f"{'shape':>14s} {'C500':>10s} {'A100':>9s} {'A100/C500':>10s} "
          f"{'need':>9s} {'min ratio':>10s}  verdict")
    n_pass = 0
    for shape in SWEEP_SHAPES:
        got = result.sweep_times_us.get(shape)
        a100, target = PERF_TARGETS[shape]
        if got is None:
            print(f"{str(shape):>14s} {'n/a':>10s} {a100:9.3f} {'—':>10s} "
                  f"{target:9.3f} {PERF_RATIO_REQUIRED:9.0%}  skipped")
            continue
        ratio = a100 / got
        ok = ratio >= PERF_RATIO_REQUIRED
        n_pass += int(ok)
        print(f"{str(shape):>14s} {got:10.2f} {a100:9.3f} {ratio:9.1%} "
              f"{target:9.3f} {PERF_RATIO_REQUIRED:9.0%}  "
              f"{'PASS' if ok else 'OVER'} ({(ratio - PERF_RATIO_REQUIRED) * 100:+.1f}%)")
    print(f"Reference-shape score: {n_pass}/12 at >= "
          f"{PERF_RATIO_REQUIRED:.0%} of A100")
    print("-" * 110)
    print(f"Unique Shapes   : {len(result.shape_times_ms)}")
    print(line)


def main(argv=None):
    global DEVICE
    parser = argparse.ArgumentParser(
        description="prepare_moe_input correctness + latency test")
    parser.add_argument("--cases", type=int, default=DEFAULT_CASES)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--quiet", action="store_true",
                        help="only print the summary")
    args = parser.parse_args(argv)

    DEVICE = args.device
    if _SGL_IMPORT_ERROR is not None:
        raise RuntimeError(
            f"mcoplib.sgl_kernel is not available: {_SGL_IMPORT_ERROR!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is not available")
    if args.cases <= 0 or args.iters <= 0 or args.warmup < 0:
        raise ValueError("invalid cases/warmup/iters")

    print("=" * 110)
    print("prepare_moe_input unit test")
    print(f"Cases      : {args.cases}")
    print(f"Warmup     : {args.warmup}")
    print(f"Iterations : {args.iters} (latency averaged)")
    print(f"Seed       : {args.seed}")
    print(f"Device     : {torch.cuda.get_device_name()}")
    print("=" * 110)

    result = run_suite(args.cases, args.warmup, args.iters, args.seed,
                       verbose=not args.quiet)
    print_summary(result, args.cases, args.warmup, args.iters, args.seed)
    if result.failed:
        raise SystemExit(1)


def test_prepare_moe_input():
    """pytest entry point."""
    result = run_suite(256, 5, 20, DEFAULT_SEED, verbose=False)
    assert result.failed == 0, f"{result.failed} cases failed"


if __name__ == "__main__":
    main()
