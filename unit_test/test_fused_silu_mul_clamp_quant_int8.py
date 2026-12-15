#!/usr/bin/env python3
"""Correctness and large-batch benchmark for clamped SwiGLU + INT8 quant.

Baseline operator chain for prefill:

    silu_and_mul_clamp(gate_up, out, swiglu_limit)
    per_token_quant_int8(out)

Expected fused API:

    fused_op(
        gate_up: bf16 [M, 2 * N],
        swiglu_limit: float,
    ) -> (int8 [M, N], fp32 [M, 1])

Run from the mcoplib repository after installing the extension and SGLang:

    python unit_test/test_fused_silu_mul_clamp_quant_int8.py
    python unit_test/test_fused_silu_mul_clamp_quant_int8.py --correctness-only
    python unit_test/test_fused_silu_mul_clamp_quant_int8.py --tokens 4096,16384 --intermediate-size 8192 --input-std 4

The default candidate is mcoplib.op:fused_silu_mul_clamp_quant_int8.
Use --reference-only for the unfused SGLang chain. Accuracy thresholds default
to exact INT8 equality; --max-q-diff, --max-mismatch-ratio and --scale-rtol
allow explicit tolerances for backend math differences. Timings include output
allocation on both sides and exclude input generation and validation.
"""

from __future__ import annotations

import argparse
import importlib
import statistics
import os
from pathlib import Path
from typing import Callable


def configure_maca_jit() -> None:
    """Select a real compiler before Torch/SGLang cache their toolchain paths.

    Only this process's environment changes; system symlinks are untouched.
    An explicitly configured working non-mock toolchain is preserved.
    """
    maca = Path(os.environ.get("MACA_PATH", "/opt/maca"))
    real_home = maca / "tools" / "cu-bridge"
    real_nvcc = real_home / "bin" / "nvcc"
    if not real_nvcc.is_file():
        return
    configured = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = Path(configured) / "bin" / "nvcc" if configured else None
    if nvcc is None or not nvcc.is_file() or "mock" in nvcc.resolve().parts:
        os.environ["CUDA_HOME"] = str(real_home)
        os.environ["CUDA_PATH"] = str(real_home)
    # Keep first-use JIT products in the mounted project workspace.
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(__file__).resolve().parents[1] / ".cache"))


configure_maca_jit()

import torch

try:
    from sglang.kernels.ops.activation.silu_and_mul_clamp import (
        silu_and_mul_clamp,
    )
except ImportError:
    # Older installed SGLang builds expose the same implementation here.
    from sglang.kernels.ops.moe.dsv4 import silu_and_mul_clamp
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8


def parse_ints(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise ValueError("tokens must be a nonempty list of positive integers")
    return values


def import_callable(spec: str) -> Callable:
    module_name, sep, function_name = spec.partition(":")
    if not sep:
        raise ValueError(
            f"--fused-op must be module:function, got {spec!r}"
        )
    module = importlib.import_module(module_name)
    function = getattr(module, function_name)
    if not callable(function):
        raise TypeError(f"{spec!r} is not callable")
    return function


def normalize_quant_output(
    output,
    *,
    rows: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(output, (tuple, list)) or len(output) < 2:
        raise TypeError(
            "fused op must return (int8_output, float32_scale)"
        )
    q, scale = output[:2]
    if q.shape != (rows, width) or scale.shape != (rows, 1):
        raise ValueError(f"expected output shapes {(rows,width)}, {(rows,1)}; got {q.shape}, {scale.shape}")
    if q.device != scale.device:
        raise ValueError("q and scale must be on the same device")
    if q.numel() != rows * width:
        raise ValueError(
            f"quantized output has {q.numel()} values, expected {rows * width}"
        )
    q = q.reshape(rows, width)
    scale = scale.reshape(rows, 1)
    if q.dtype != torch.int8:
        raise TypeError(f"quantized output dtype must be int8, got {q.dtype}")
    if scale.dtype != torch.float32:
        raise TypeError(f"scale must be float32, got {scale.dtype}")
    return q, scale


def run_reference(
    *,
    gate_up: torch.Tensor,
    swiglu_limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, doubled_width = gate_up.shape
    if doubled_width % 2:
        raise ValueError("gate_up last dimension must be even")
    activated = gate_up.new_empty((rows, doubled_width // 2))
    silu_and_mul_clamp(gate_up, activated, swiglu_limit)
    q, scale = per_token_quant_int8(activated)
    return q, scale


def compare_outputs(
    *,
    ref_q: torch.Tensor,
    ref_scale: torch.Tensor,
    fused_q: torch.Tensor,
    fused_scale: torch.Tensor,
) -> dict[str, float | bool]:
    if ref_q.shape != fused_q.shape:
        raise ValueError(
            f"q shape mismatch: ref={tuple(ref_q.shape)}, "
            f"fused={tuple(fused_q.shape)}"
        )
    if ref_scale.shape != fused_scale.shape:
        raise ValueError(
            f"scale shape mismatch: ref={tuple(ref_scale.shape)}, "
            f"fused={tuple(fused_scale.shape)}"
        )
    q_diff = (ref_q.to(torch.int16) - fused_q.to(torch.int16)).abs()
    scale_abs_diff = (ref_scale - fused_scale).abs()
    scale_rel = scale_abs_diff / ref_scale.abs().clamp_min(1e-12)
    return {
        "mismatch_ratio": (q_diff != 0).float().mean().item(),
        "max_q_diff": float(q_diff.max().item()),
        "scale_max_abs": scale_abs_diff.max().item(),
        "scale_max_rel": scale_rel.max().item(),
        "q_exact": bool(q_diff.max().item() == 0),
    }


def cuda_time(
    fn: Callable[[], object],
    *,
    warmup: int,
    iterations: int,
    trials: int,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return statistics.median(samples)


def run_case(
    *,
    args: argparse.Namespace,
    fused_op: Callable | None,
    rows: int,
) -> dict[str, object]:
    device = torch.device(args.device)
    width = args.intermediate_size
    torch.manual_seed(args.seed + rows)
    gate_up = (
        torch.randn(
            rows,
            2 * width,
            device=device,
            dtype=torch.bfloat16,
        )
        * args.input_std
    )

    ref_q, ref_scale = run_reference(
        gate_up=gate_up,
        swiglu_limit=args.swiglu_limit,
    )
    if fused_op is None:
        mutated = False
        metrics = {
            "mismatch_ratio": float("nan"),
            "max_q_diff": float("nan"),
            "scale_max_abs": float("nan"),
            "scale_max_rel": float("nan"),
            "q_exact": False,
        }
        passed = bool(
            ref_q.dtype == torch.int8
            and ref_q.shape == (rows, width)
            and torch.isfinite(ref_scale).all()
        )
    else:
        gate_up_before = gate_up.clone()
        fused_result = fused_op(gate_up, args.swiglu_limit)
        fused_q, fused_scale = normalize_quant_output(
            fused_result, rows=rows, width=width
        )
        if fused_q.device != gate_up.device:
            raise ValueError("fused output must be on the input device")
        mutated = not torch.equal(gate_up, gate_up_before)
        metrics = compare_outputs(
            ref_q=ref_q,
            ref_scale=ref_scale,
            fused_q=fused_q,
            fused_scale=fused_scale,
        )
        passed = (
            not mutated
            and torch.isfinite(fused_scale).all().item()
            and torch.isfinite(ref_scale).all().item()
            and metrics["mismatch_ratio"] <= args.max_mismatch_ratio
            and metrics["max_q_diff"] <= args.max_q_diff
            and metrics["scale_max_rel"] <= args.scale_rtol
        )

    baseline_ms = fused_ms = speedup = float("nan")
    if not args.correctness_only:

        def baseline_call():
            activated = gate_up.new_empty((rows, width))
            silu_and_mul_clamp(
                gate_up, activated, args.swiglu_limit
            )
            return per_token_quant_int8(activated)

        def fused_call():
            return fused_op(gate_up, args.swiglu_limit)

        baseline_ms = cuda_time(
            baseline_call,
            warmup=args.warmup,
            iterations=args.iterations,
            trials=args.trials,
        )
        if fused_op is not None:
            fused_ms = cuda_time(
                fused_call,
                warmup=args.warmup,
                iterations=args.iterations,
                trials=args.trials,
            )
            speedup = baseline_ms / fused_ms if fused_ms else float("nan")

    intermediate_mb = rows * width * 2 / (1024**2)
    return {
        "tokens": rows,
        "intermediate_size": width,
        "swiglu_limit": args.swiglu_limit,
        "baseline_ms": baseline_ms,
        "fused_ms": fused_ms,
        "speedup": speedup,
        "avoided_bf16_intermediate_mb": intermediate_mb,
        "mutated_input": mutated,
        **metrics,
        "passed": passed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark fused clamped SwiGLU + INT8 quantization"
    )
    parser.add_argument(
        "--fused-op",
        default="mcoplib.op:fused_silu_mul_clamp_quant_int8",
        help="Candidate module:function (default: mcoplib fusion).",
    )
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Benchmark only the unfused reference chain",
    )
    parser.add_argument(
        "--tokens",
        default="4096,8192,16384,24576,32768,65536",
        help="Prefill token counts",
    )
    parser.add_argument("--intermediate-size", type=int, default=2304)
    parser.add_argument("--swiglu-limit", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--input-std", type=float, default=0.02,
                        help="Input standard deviation; use 4 or 8 to exercise clamping")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-mismatch-ratio", type=float, default=0.0)
    parser.add_argument("--max-q-diff", type=float, default=0.0)
    parser.add_argument("--scale-rtol", type=float, default=1e-5)
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()
    if not args.reference_only and not args.fused_op:
        parser.error("--fused-op is required unless --reference-only is used")
    if not 1 <= args.intermediate_size <= 24576:
        parser.error("--intermediate-size must be in [1,24576]")
    if args.warmup < 0 or args.iterations <= 0 or args.trials <= 0:
        parser.error("warmup must be nonnegative; iterations/trials must be positive")
    import math
    if not math.isfinite(args.swiglu_limit) or args.swiglu_limit < 0:
        parser.error("--swiglu-limit must be finite and nonnegative")
    if not math.isfinite(args.input_std) or args.input_std < 0:
        parser.error("--input-std must be finite and nonnegative")
    for value in (args.max_mismatch_ratio, args.max_q_diff, args.scale_rtol):
        if not math.isfinite(value) or value < 0:
            parser.error("accuracy thresholds must be finite and nonnegative")
    try:
        parse_ints(args.tokens)
    except ValueError as error:
        parser.error(str(error))
    return args


def main() -> int:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA/MACA device is not available")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must be a CUDA/MACA device")
    # Some PyTorch/MACA versions reject an unindexed torch.device("cuda").
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(device_index)
    args.device = str(torch.device("cuda", device_index))
    fused_op = None if args.reference_only else import_callable(args.fused_op)
    print(
        "fused_op=reference-only"
        if fused_op is None
        else f"fused_op={args.fused_op}"
    )
    print(
        f"shape=[T,{2 * args.intermediate_size}] bf16 "
        f"-> int8 [T,{args.intermediate_size}], "
        f"swiglu_limit={args.swiglu_limit}"
    )

    results = []
    for rows in parse_ints(args.tokens):
        print(f"\n[tokens={rows}]", flush=True)
        result = run_case(args=args, fused_op=fused_op, rows=rows)
        results.append(result)
        print(
            f"  {'PASS' if result['passed'] else 'FAIL'}: "
            f"baseline={result['baseline_ms']:.6f} ms, "
            f"fused={result['fused_ms']:.6f} ms, "
            f"speedup={result['speedup']:.3f}x, "
            f"q_mismatch={result['mismatch_ratio'] * 100:.6f}%, "
            f"max_q_diff={result['max_q_diff']:.0f}, "
            f"scale_max_rel={result['scale_max_rel']:.3e}, "
            f"input_mutated={result['mutated_input']}",
            flush=True,
        )

    print("\nSummary")
    print(
        "| tokens | baseline ms | fused ms | speedup | "
        "avoided BF16 MB | q mismatch | max q diff | scale max rel | result |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for result in results:
        print(
            f"| {result['tokens']} | {result['baseline_ms']:.6f} | "
            f"{result['fused_ms']:.6f} | {result['speedup']:.3f}x | "
            f"{result['avoided_bf16_intermediate_mb']:.1f} | "
            f"{result['mismatch_ratio'] * 100:.6f}% | "
            f"{result['max_q_diff']:.0f} | "
            f"{result['scale_max_rel']:.3e} | "
            f"{'PASS' if result['passed'] else 'FAIL'} |"
        )
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
