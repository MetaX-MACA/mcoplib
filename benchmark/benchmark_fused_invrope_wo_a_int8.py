#!/usr/bin/env python3
"""Production-reference checks and paired event timings for DSV4.1 WO-A INT8.

Run in the target SGLang environment. Imports are deferred so --help is usable
without Torch/SGLang. This runner never substitutes a reimplemented GEMM for
the production oracle. Input resets are outside each invocation's event pair.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import statistics
import time
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference-only", action="store_true")
    mode.add_argument("--fused-op", help="Public allocating API, module:function")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--wo-a-only", action="store_true",
                       help="Two-input fused API: prepare external RoPE once, then measure WO-A + INT8")
    scope.add_argument("--external-rope", action="store_true",
                       help="Two-input fused API: measure original external RoPE followed by fused WO-A + INT8")
    scope.add_argument("--inplace-rope", action="store_true",
                       help="Four-input API mutates x with inverse RoPE; reset outside every event pair")
    parser.add_argument("--readonly-batches", default="",
                        help="With --inplace-rope, these T values must leave x unchanged")
    parser.add_argument("--sglang-root", type=Path)
    parser.add_argument("--reference-module", type=Path,
                        help="Experimental migration of the original three production implementations")
    parser.add_argument("--extension", type=Path, help="Frozen mcoplib.sgl_kernel shared library")
    parser.add_argument("--allow-jit-build", action="store_true",
                        help="Owner-only preparation: allow reference JIT compilation on cache miss")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batches", default="1,2,4,6,8,16,32")
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--scenarios", default="decode,verify")
    parser.add_argument("--layouts", default="contiguous,strided")
    parser.add_argument("--seeds", default="1234,4321")
    parser.add_argument("--patterns", default="random,zero")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--queue-cycles", type=int, default=0, help="Diagnostic only: GPU submission runway outside measured intervals")
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--json", type=Path, required=True, help="Raw samples and identities")
    args = parser.parse_args()
    args.readonly_batches = [int(x) for x in args.readonly_batches.split(",") if x.strip()]
    if args.readonly_batches and (not args.inplace_rope or any(
            t < 1 or t > 32 for t in args.readonly_batches)):
        parser.error("--readonly-batches requires --inplace-rope and T in [1,32]")
    for name in ("batches", "seeds"):
        setattr(args, name, [int(x) for x in getattr(args, name).split(",")])
    for name, allowed in (("scenarios", {"decode", "verify"}),
                          ("layouts", {"contiguous", "strided"}),
                          ("patterns", {"random", "zero"})):
        values = getattr(args, name).split(",")
        if not values or any(x not in allowed for x in values):
            parser.error(f"--{name} must contain values from {sorted(allowed)}")
        setattr(args, name, values)
    if not args.batches or any(t < 1 or t > 32 for t in args.batches):
        parser.error("--batches must be in [1,32]")
    if args.groups < 1 or min(args.warmup, args.samples, args.runs) < 1:
        parser.error("groups, warmup, samples and runs must be positive")
    if args.queue_cycles < 0:
        parser.error("queue-cycles must be nonnegative")
    if not args.seeds:
        parser.error("at least one seed is required")
    if args.extension and not args.fused_op:
        parser.error("--extension requires --fused-op")
    return args


def source_identity(fn):
    path = Path(inspect.getsourcefile(fn)).resolve()
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_callable(spec):
    module, sep, name = spec.partition(":")
    if not sep:
        raise ValueError("--fused-op must be module:function")
    fn = getattr(importlib.import_module(module), name)
    if not callable(fn):
        raise TypeError(f"not callable: {spec}")
    return fn


def forbid_compiler_processes(event, args):
    if event != "subprocess.Popen":
        return
    executable = Path(str(args[0])).name
    command = args[1]
    compiler = executable in {"ninja", "nvcc", "cucc", "gcc", "g++", "cc", "c++",
                              "clang", "clang++", "hipcc", "ccache", "sccache"}
    compiler = compiler or bool(re.fullmatch(
        r"(?:.+-)?(?:gcc|g\+\+|clang\+\+|clang|cc|c\+\+)(?:-\d+(?:\.\d+)*)?", executable))
    if compiler and "--version" not in command and "-V" not in command:
        raise RuntimeError("Compilation belongs to the user; prepare the JIT cache with --allow-jit-build")


def readonly_jit_cache():
    # Do not replace the production kernels. Only reject their build paths;
    # a cache hit continues through the original loaders and CompiledKernel.
    from sglang.kernels.jit.utils.compile import ninja
    import triton.compiler.compiler as compiler

    def denied(*args, **kwargs):
        raise RuntimeError("Reference JIT cache miss; owner must prepare it with --allow-jit-build")

    ninja.build = denied
    if compiler.knobs.compilation.always_compile:
        raise RuntimeError("Disable TRITON_ALWAYS_COMPILE during validation")
    original_manager = compiler.get_cache_manager

    class ReadOnlyCache:
        def __init__(self, wrapped):
            self.wrapped = wrapped

        def get_group(self, name):
            group = self.wrapped.get_group(name)
            if not group or name not in group:
                denied()
            return group

        def __getattr__(self, name):
            if name in {"put", "put_group"}:
                return denied
            return getattr(self.wrapped, name)

    compiler.get_cache_manager = lambda key: ReadOnlyCache(original_manager(key))


def load_frozen_extension(path):
    import mcoplib

    name = "mcoplib.sgl_kernel"
    if name in sys.modules:
        raise RuntimeError("Load the frozen extension before importing a live sgl_kernel")
    spec = importlib.util.spec_from_file_location(name, path.resolve())
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    mcoplib.sgl_kernel = module
    return {"file": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def quant_output(torch, result, t, g):
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise TypeError("expected exactly (q, scales)")
    q, scale = result
    if not isinstance(q, torch.Tensor) or not isinstance(scale, torch.Tensor):
        raise TypeError("q and scales must be tensors")
    if q.dtype != torch.int8 or tuple(q.shape) != (t, g * 1024) or not q.is_contiguous():
        raise ValueError(f"invalid q: dtype={q.dtype}, shape={q.shape}, stride={q.stride()}")
    if scale.dtype != torch.float32 or tuple(scale.shape) != (t, 1) or not scale.is_contiguous():
        raise ValueError(f"invalid scales: dtype={scale.dtype}, shape={scale.shape}")
    return q, scale


def compare(torch, reference, candidate):
    rq, rs = reference
    cq, cs = candidate
    if cq.device != rq.device or cs.device != rs.device:
        raise ValueError("candidate outputs must be on the input device")
    difference = (rq.to(torch.int16) - cq.to(torch.int16)).abs()
    absolute = (rs - cs).abs()
    q_exact = torch.equal(rq, cq)
    scale_exact = torch.equal(rs.view(torch.int32), cs.view(torch.int32))
    finite = bool(torch.isfinite(cs).all().item())
    return {
        "q_exact": q_exact,
        "scale_exact": scale_exact,
        "mismatch_ratio": (difference != 0).float().mean().item(),
        "max_q_diff": difference.max().item(),
        "scale_max_abs": absolute.max().item() if finite else None,
        "scale_max_rel": (absolute / rs.abs().clamp_min(1e-30)).max().item() if finite else None,
        "finite_scale": finite,
    }


def percentiles(samples):
    # p50 is the median; p90 uses linear interpolation at (n-1)*0.9.
    ordered = sorted(samples)
    location = (len(ordered) - 1) * 0.9
    lo = int(location)
    hi = min(lo + 1, len(ordered) - 1)
    p90 = ordered[lo] + (ordered[hi] - ordered[lo]) * (location - lo)
    return {"median_ms": statistics.median(ordered),
            "p50_ms": statistics.median(ordered), "p90_ms": p90}


def timed_pairs(torch, baseline, reset, fused, args, fused_reset=None):
    results = []
    for run in range(args.runs):
        labels = ("baseline", "fused") if fused is not None else ("baseline",)
        # torch.cuda.Event creates its CUDA handle on first record. Initialize
        # both endpoints outside all measured ranges, then perform the usual
        # operator warmup so event creation cannot extend a sampled interval.
        events = {label: [(torch.cuda.Event(enable_timing=True),
                           torch.cuda.Event(enable_timing=True))
                          for _ in range(args.samples)] for label in labels}
        for pairs in events.values():
            for start, end in pairs:
                start.record()
                end.record()
        runway = None
        if args.queue_cycles:
            runway = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            runway[0].record(); runway[1].record()
            torch.cuda._sleep(1)
        torch.cuda.synchronize()
        for _ in range(args.warmup):
            reset()
            baseline()
            if fused is not None:
                if fused_reset is not None:
                    fused_reset()
                fused()
        torch.cuda.synchronize()
        if runway:
            runway[0].record()
            torch.cuda._sleep(args.queue_cycles)
            runway[1].record()
            submit_start = time.perf_counter()
        for sample in range(args.samples):
            order = ("baseline", "fused") if (sample + run) % 2 == 0 else ("fused", "baseline")
            for label in order:
                if label == "fused" and fused is None:
                    continue
                if label == "baseline":
                    reset()  # Enqueued on this stream before start.record().
                elif fused_reset is not None:
                    fused_reset()  # External RoPE mutates its own work view.
                start, end = events[label][sample]
                start.record()
                output = baseline() if label == "baseline" else fused()
                end.record()
                del output
        queue_guard = None
        if runway:
            submission_ms = (time.perf_counter() - submit_start) * 1000
            pending = {label: not pairs[0][0].query() for label, pairs in events.items()}
            if not all(pending.values()):
                raise RuntimeError("GPU submission runway expired; queued diagnostic is invalid")
            queue_guard = {"cycles": args.queue_cycles, "cpu_submission_ms": submission_ms,
                           "first_events_pending_after_submission": pending}
        torch.cuda.synchronize()
        record = {"run": run + 1}
        if queue_guard:
            queue_guard["gpu_runway_ms"] = runway[0].elapsed_time(runway[1])
            record["queue_guard"] = queue_guard
        for label, pairs in events.items():
            if pairs:
                samples = [a.elapsed_time(b) for a, b in pairs]
                if any(x <= 0 for x in samples):
                    raise RuntimeError("non-positive event duration; timing batch is invalid")
                record[label] = {**percentiles(samples), "samples_ms": samples}
        if fused is not None:
            record["speedup"] = record["baseline"]["median_ms"] / record["fused"]["median_ms"]
            record["faster"] = record["speedup"] > 1.0
        results.append(record)
    return results


def run(args):
    if args.sglang_root:
        sys.path.insert(0, str(args.sglang_root.resolve() / "python"))
    if not args.allow_jit_build:
        sys.addaudithook(forbid_compiler_processes)
    import torch
    extension = load_frozen_extension(args.extension) if args.extension else None
    reference_module = None
    migration_manifest = None
    if args.reference_module:
        manifest_path = args.reference_module.with_name("source_manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if hashlib.sha256(args.reference_module.read_bytes()).hexdigest() != manifest["local_reference_sha256"]:
            raise RuntimeError("Migrated production reference differs from its source manifest")
        rope_source = args.reference_module.with_name("original_rope.cuh")
        if hashlib.sha256(rope_source.read_bytes()).hexdigest() != manifest["local_rope_sha256"]:
            raise RuntimeError("Migrated original RoPE device source changed")
        migration_manifest = {"file": str(manifest_path.resolve()),
                              "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
        spec = importlib.util.spec_from_file_location("invrope_production_reference", args.reference_module.resolve())
        reference_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = reference_module
        spec.loader.exec_module(reference_module)
        fused_rope_inplace = reference_module.fused_rope_inplace
        per_token_quant_int8 = reference_module.per_token_quant_int8
        _apply_wo_a_bf16_matmul = reference_module._apply_wo_a_bf16_matmul
    else:
        from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
        from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
        from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul

    if not args.allow_jit_build:
        readonly_jit_cache()

    fused = load_callable(args.fused_op) if args.fused_op else None
    candidate_mutates = args.external_rope or args.inplace_rope
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    if reference_module is not None:
        if args.groups != reference_module.REFERENCE_GROUPS or properties.name != reference_module.REFERENCE_DEVICE:
            raise ValueError("Migrated baseline is scoped to the production G=8 C500 ordinary path")
    report = {
        "task_id": "sglang-fused-invrope-wo-a-int8-maca",
        "reference_only": fused is None,
        "candidate_mutates_input": candidate_mutates,
        "fusion_scope": ("wo-a-int8" if args.wo_a_only else
                         "external-rope+wo-a-int8" if args.external_rope else "invrope-wo-a-int8"),
        "torch": torch.__version__,
        "device": str(properties),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "reference_sources": {fn.__name__: source_identity(fn) for fn in (
            fused_rope_inplace, _apply_wo_a_bf16_matmul, per_token_quant_int8)},
        "reference_migration_manifest": migration_manifest,
        "candidate": source_identity(fused) if fused else None,
        "frozen_extension": extension,
        "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "statistic": "single-invocation CUDA event; median=p50; p90 linear interpolation",
        "timing_protocol": ("queued_single_invocation_diagnostic_v3; no eager API acceptance" if args.queue_cycles else "eager_api_preinitialized_events_v2; includes API enqueue gaps; event creation precedes warmup"),
        "runner": {"file": str(Path(__file__).resolve()),
                   "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "cases": [],
    }

    def save():
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    # Every head has its own 64-wide RoPE window inside its 512 BF16 values.
    max_pos = 256
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device).float() / 64))
    angles = torch.arange(max_pos, device=device).float()[:, None] * inv_freq[None, :]
    frequencies = torch.polar(torch.ones_like(angles), angles).to(torch.complex64)
    frequencies_real = torch.view_as_real(frequencies).flatten(1).contiguous()
    g = args.groups
    for layout in args.layouts:
        for scenario in args.scenarios:
            for t in args.batches:
                candidate_mutates = args.external_rope or (
                    args.inplace_rope and t not in args.readonly_batches)
                case = {"tokens": t, "groups": g, "scenario": scenario, "layout": layout,
                        "candidate_mutates_input": candidate_mutates,
                        "checks": [], "timings": []}
                report["cases"].append(case)
                for seed in args.seeds:
                    torch.manual_seed(seed + t * 1009 + g)
                    padding, offset = (8, 4) if layout == "strided" else (0, 0)
                    storage = torch.randn(t, g * 8 + padding, 512, device=device, dtype=torch.bfloat16)
                    heads = storage[:, offset:offset + g * 8, :]
                    x = heads.view(t, g, 4096)
                    work = storage.clone()
                    work_heads = work[:, offset:offset + g * 8, :]
                    work_x = work_heads.view(t, g, 4096)
                    weight = torch.randn(g, 1024, 4096, device=device, dtype=torch.bfloat16)
                    positions = (torch.arange(t, device=device, dtype=torch.int64) * 17) % max_pos
                    # Include repeated and end-of-table positions for every t>=2.
                    positions[-1] = max_pos - 1
                    if t > 2:
                        positions[1] = positions[0]

                    if args.wo_a_only:
                        # Preparation is outside correctness/timing calls; both
                        # sides consume exactly the same BF16 RoPE output view.
                        fused_rope_inplace(heads[..., -64:], None, frequencies,
                                           positions=positions, inverse=True)
                    if candidate_mutates:
                        candidate_storage = storage.clone()
                        candidate_heads = candidate_storage[:, offset:offset + g * 8, :]
                        candidate_x = candidate_heads.view(t, g, 4096)

                    def reset_candidate():
                        candidate_storage.copy_(storage)

                    def reset():
                        work.copy_(storage)

                    def baseline():
                        if not args.wo_a_only:
                            fused_rope_inplace(work_heads[..., -64:], None, frequencies,
                                               positions=positions, inverse=True)
                        y = _apply_wo_a_bf16_matmul(
                            work_x, weight, is_decode=scenario == "decode",
                            is_target_verify=scenario == "verify", fast_path=True,
                        )
                        if not isinstance(y, torch.Tensor) or y.dtype != torch.bfloat16:
                            raise TypeError("production reference must return a BF16 tensor")
                        return per_token_quant_int8(y.flatten(1).contiguous())

                    def candidate():
                        if args.wo_a_only:
                            return fused(x, weight)
                        if args.external_rope:
                            fused_rope_inplace(candidate_heads[..., -64:], None, frequencies,
                                               positions=positions, inverse=True)
                            return fused(candidate_x, weight)
                        return fused(candidate_x if candidate_mutates else x, weight, frequencies_real, positions)

                    case["input_stride"] = list(x.stride())
                    case["storage_offset"] = x.storage_offset()
                    for pattern in args.patterns:
                        saved_heads = heads.clone()
                        if pattern == "zero":
                            heads.zero_()
                        before = storage.clone()
                        reset()
                        reference = quant_output(torch, baseline(), t, g)
                        if fused is not None:
                            try:
                                if candidate_mutates:
                                    reset_candidate()
                                output = quant_output(torch, candidate(), t, g)
                                check = compare(torch, reference, output)
                                check["passed"] = (check["q_exact"] and check["scale_exact"]
                                                   and check["finite_scale"])
                            except (TypeError, ValueError) as error:
                                check = {"passed": False, "error": str(error)}
                            check["input_unchanged"] = torch.equal(
                                before.view(torch.int16), storage.view(torch.int16))
                            if candidate_mutates:
                                check["candidate_matches_reference_rope"] = torch.equal(
                                    candidate_storage.view(torch.int16), work.view(torch.int16))
                                check["passed"] = check["passed"] and check["candidate_matches_reference_rope"]
                            check["passed"] = check["passed"] and check["input_unchanged"]
                        else:
                            check = {"passed": bool(torch.isfinite(reference[1]).all().item())}
                        check.update(seed=seed, pattern=pattern)
                        case["checks"].append(check)
                        storage.copy_(before)
                        heads.copy_(saved_heads)
                        save()
                correct = all(check["passed"] for check in case["checks"])
                if correct and not args.correctness_only:
                    # Complete all seeds/patterns for this case before timing.
                    # The final seed's original random input has been restored.
                    before_timing = storage.clone()
                    case["timing_seed"] = args.seeds[-1]
                    case["timings"] = timed_pairs(torch, baseline, reset,
                                                   candidate if fused else None, args,
                                                   reset_candidate if candidate_mutates else None)
                    case["input_unchanged_after_timing"] = torch.equal(
                        storage.view(torch.int16), before_timing.view(torch.int16))
                    correct = correct and case["input_unchanged_after_timing"]
                    if fused is not None and candidate_mutates:
                        case["candidate_matches_reference_rope_after_timing"] = torch.equal(
                            candidate_storage.view(torch.int16), work.view(torch.int16))
                        correct = correct and case["candidate_matches_reference_rope_after_timing"]
                faster = fused is None or args.correctness_only or all(
                    row["faster"] for row in case["timings"])
                case["passed"] = correct and faster
                print(f"T={t} G={g} {scenario} {layout}: "
                      f"{'PASS' if case['passed'] else 'FAIL'} "
                      + ", ".join(f"run {r['run']} baseline={r['baseline']['p50_ms']:.6f}ms"
                                  + (f" fused={r['fused']['p50_ms']:.6f}ms speedup={r['speedup']:.3f}x"
                                     if fused else "") for r in case["timings"]), flush=True)
                save()
    report["requested_checks_passed"] = all(case["passed"] for case in report["cases"])
    report["full_acceptance_scope"] = (
        set(args.batches) >= {1, 2, 4, 6, 8, 16, 32} and g == 8
        and set(args.scenarios) == {"decode", "verify"}
        and set(args.layouts) == {"contiguous", "strided"}
        and set(args.patterns) == {"random", "zero"}
        and len(set(args.seeds)) >= 2 and args.runs >= 2 and not args.queue_cycles
    )
    # This runner checks numerical/event gates. Device-load, final ISA, single
    # launch, no-intermediate-store and artifact provenance remain separate.
    report["numerical_and_event_gates_passed"] = bool(
        fused is not None and not args.correctness_only
        and report["full_acceptance_scope"] and report["requested_checks_passed"])
    save()
    return 0 if report["requested_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
