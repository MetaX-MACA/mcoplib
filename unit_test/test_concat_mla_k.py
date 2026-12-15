
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import sys
import time
import argparse
import torch

import mcoplib
import mcoplib.sgl_kernel


# ============================================================
# Configuration
# ============================================================

NUM_HEADS = 128
NOPE_DIM = 128
ROPE_DIM = 64
HEAD_DIM = NOPE_DIM + ROPE_DIM

DTYPE = torch.bfloat16

# Accuracy test
RANDOM_SEED = 20261104
CHUNK_TOKENS = 256

# Performance test
WARMUP_ITERS = 10
REPEAT_ITERS = 100
MEASURE_ROUNDS = 1

CSV_PATH = "concat_mla_k_perf_100_C500.csv"

# Original performance benchmark shapes
PERF_SHAPES = [
    (1, 128, 192),
    (1024, 128, 192),
    (16384, 128, 192),
    (256, 128, 192),
    (4096, 128, 192),
    (512, 128, 192),
    (64, 128, 192),
    (65536, 128, 192),
    (8192, 128, 192),
]

# Mainstream model-oriented token shapes
MODEL_TOKEN_SHAPES = [
    # Decode
    1, 2, 4, 8, 16, 32, 64,

    # Small prefill
    128, 256, 512,

    # Medium prefill
    1024, 2048, 3072, 4096,

    # Large prefill
    6144, 8192, 12288, 16384,

    # Long context
    24576, 32768, 49152, 65536,
]

# Boundary token shapes
BOUNDARY_TOKEN_SHAPES = [
    3, 7, 15, 17,
    31, 33,
    63, 65,
    127, 129,
    255, 257,
    511, 513,
    1023, 1025,
    2047, 2049,
    4095, 4097,
    8191, 8193,
]

concat_mla_k = torch.ops.sgl_kernel.concat_mla_k


# ============================================================
# Tensor creation
# ============================================================

def make_tensors(num_tokens, padded=False, seed=None):
    if seed is None:
        k_nope = torch.randn((num_tokens, NUM_HEADS, NOPE_DIM), device="cuda", dtype=DTYPE)
        k_rope = torch.randn((num_tokens, 1, ROPE_DIM), device="cuda", dtype=DTYPE)
    else:
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)

        k_nope = torch.randn((num_tokens, NUM_HEADS, NOPE_DIM), device="cuda", dtype=DTYPE, generator=generator)
        k_rope = torch.randn((num_tokens, 1, ROPE_DIM), device="cuda", dtype=DTYPE, generator=generator)

    if padded:
        k_storage = torch.empty((num_tokens, NUM_HEADS, HEAD_DIM + 4), device="cuda", dtype=DTYPE)
        nope_storage = torch.empty((num_tokens, NUM_HEADS, NOPE_DIM + 4), device="cuda", dtype=DTYPE)
        rope_storage = torch.empty((num_tokens, 1, ROPE_DIM + 2), device="cuda", dtype=DTYPE)

        k = k_storage[:, :, :HEAD_DIM]
        k_nope_view = nope_storage[:, :, :NOPE_DIM]
        k_rope_view = rope_storage[:, :, :ROPE_DIM]

        k_nope_view.copy_(k_nope)
        k_rope_view.copy_(k_rope)

        k_nope = k_nope_view
        k_rope = k_rope_view

    else:
        k = torch.empty((num_tokens, NUM_HEADS, HEAD_DIM), device="cuda", dtype=DTYPE)

    k.fill_(float("nan"))

    return k, k_nope, k_rope


# ============================================================
# Correctness verification
# ============================================================

def check_correctness(k, k_nope, k_rope, chunk_tokens=CHUNK_TOKENS):
    num_tokens = k.shape[0]

    concat_mla_k(k, k_nope, k_rope)
    torch.cuda.synchronize()

    for start in range(0, num_tokens, chunk_tokens):
        end = min(start + chunk_tokens, num_tokens)

        expected = torch.cat((k_nope[start:end], k_rope[start:end].expand(-1, NUM_HEADS, -1)), dim=-1)
        actual = k[start:end]

        if not torch.equal(actual, expected):
            diff = (actual.float() - expected.float()).abs()
            diff = torch.nan_to_num(diff, nan=float("inf"), posinf=float("inf"), neginf=float("inf"))

            max_diff = diff.max().item()
            mismatch_count = torch.count_nonzero(actual != expected).item()

            print(f"[VERIFY] FAIL: tokens [{start}, {end}), max_diff={max_diff}, mismatch={mismatch_count}")
            return False

    return True


# ============================================================
# Accuracy test case generation
# ============================================================

def generate_accuracy_cases():
    cases = []

    # 2048 cases:
    # Token=1~512, each repeated 4 times.
    # Continuous and padded layouts are alternated.
    for repeat_id in range(4):
        for num_tokens in range(1, 513):
            cases.append((num_tokens, repeat_id % 2 == 1, repeat_id * 10000 + num_tokens))

    # Boundary shapes
    for i, num_tokens in enumerate(BOUNDARY_TOKEN_SHAPES):
        cases.append((num_tokens, i % 2 == 1, 300000 + i))

    # Model-oriented shapes
    for i, num_tokens in enumerate(MODEL_TOKEN_SHAPES):
        cases.append((num_tokens, i % 2 == 1, 400000 + i))

    return cases


# ============================================================
# Accuracy test
# ============================================================

def run_accuracy_test(max_cases=0):
    cases = generate_accuracy_cases()

    if max_cases > 0:
        cases = cases[:max_cases]

    total_cases = len(cases)
    passed = 0
    failed = 0

    print("\n" + "=" * 100)
    print("concat_mla_k Accuracy Regression Test")
    print("=" * 100)
    print(f"Total cases       : {total_cases}")
    print(f"Random seed       : {RANDOM_SEED}")
    print(f"Chunk tokens      : {CHUNK_TOKENS}")
    print(f"Data type         : {DTYPE}")
    print(f"Num heads         : {NUM_HEADS}")
    print(f"NOPE dim          : {NOPE_DIM}")
    print(f"ROPE dim          : {ROPE_DIM}")
    print("=" * 100)

    if total_cases < 2000:
        print("[ERROR] Accuracy test cases must be at least 2000")
        return False

    start_time = time.time()

    for index, (num_tokens, padded, seed) in enumerate(cases, start=1):
        k = None
        k_nope = None
        k_rope = None

        try:
            k, k_nope, k_rope = make_tensors(num_tokens, padded, seed)

            acc_pass = check_correctness(k, k_nope, k_rope)

            if acc_pass:
                passed += 1
            else:
                failed += 1
                print(f"[FAIL] Case={index}/{total_cases}, tokens={num_tokens}, padded={padded}, seed={seed}")

        except Exception as e:
            failed += 1
            print(f"[ERROR] Case={index}/{total_cases}, tokens={num_tokens}, padded={padded}, seed={seed}, error={repr(e)}")

        finally:
            del k, k_nope, k_rope

        if index % 100 == 0:
            print(f"[PROGRESS] {index}/{total_cases}, PASS={passed}, FAIL={failed}")
            torch.cuda.empty_cache()

    torch.cuda.synchronize()

    elapsed = time.time() - start_time

    print("\n" + "=" * 100)
    print("Accuracy Test Summary")
    print("=" * 100)
    print(f"Total cases : {total_cases}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print(f"Elapsed     : {elapsed:.2f} seconds")
    print(f"PASS rate   : {passed / total_cases * 100:.2f}%")
    print("=" * 100)

    if failed == 0:
        print("[RESULT] ALL ACCURACY TESTS PASSED")
        return True

    print("[RESULT] ACCURACY TEST FAILED")
    return False


# ============================================================
# CUDA Graph benchmark
# ============================================================

def benchmark_cuda_graph(k, k_nope, k_rope):
    for _ in range(WARMUP_ITERS):
        concat_mla_k(k, k_nope, k_rope)

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        for _ in range(REPEAT_ITERS):
            concat_mla_k(k, k_nope, k_rope)

    torch.cuda.synchronize()

    round_times = []

    for _ in range(MEASURE_ROUNDS):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        graph.replay()
        end_event.record()

        end_event.synchronize()

        total_ms = start_event.elapsed_time(end_event)
        avg_us = total_ms * 1000.0 / REPEAT_ITERS

        round_times.append(avg_us)

    del graph

    sorted_times = sorted(round_times)
    n = len(sorted_times)

    avg_us = sum(round_times) / n

    if n % 2 == 0:
        p50_us = (sorted_times[n // 2 - 1] + sorted_times[n // 2]) / 2.0
    else:
        p50_us = sorted_times[n // 2]

    min_us = sorted_times[0]
    max_us = sorted_times[-1]

    variance = sum((x - avg_us) ** 2 for x in round_times) / n
    std_us = variance ** 0.5

    return avg_us, p50_us, min_us, max_us, std_us


# ============================================================
# Effective bandwidth
# ============================================================

def calculate_effective_bandwidth(num_tokens, avg_us):
    output_bytes = num_tokens * NUM_HEADS * HEAD_DIM * 2
    nope_bytes = num_tokens * NUM_HEADS * NOPE_DIM * 2

    total_bytes = output_bytes + nope_bytes

    if avg_us <= 0:
        return 0.0

    return total_bytes / avg_us / 1000.0


# ============================================================
# CSV
# ============================================================

def save_csv(results, csv_path):
    fieldnames = [
        "Device",
        "Shape",
        "Tokens",
        "Dtype",
        "Warmup_Iters",
        "Repeat_Iters",
        "Measure_Rounds",
        "Total_Invocations",
        "Avg_GPU_us",
        "P50_GPU_us",
        "Min_GPU_us",
        "Max_GPU_us",
        "Std_GPU_us",
        "Effective_BW_GBps",
        "Acc_Pass",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[CSV] Saved: {os.path.abspath(csv_path)}")


# ============================================================
# Performance benchmark
# ============================================================

def run_performance_test(device_name, csv_path):
    results = []

    print("\n" + "=" * 100)
    print("concat_mla_k Performance Benchmark")
    print("=" * 100)
    print(f"Device          : {device_name}")
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA            : {torch.version.cuda}")
    print(f"Operator        : sgl_kernel::concat_mla_k")
    print(f"Warmup          : {WARMUP_ITERS}")
    print(f"Repeat per round: {REPEAT_ITERS}")
    print(f"Measure rounds  : {MEASURE_ROUNDS}")
    print(f"Total calls     : {REPEAT_ITERS * MEASURE_ROUNDS}")
    print(f"Shapes          : {len(PERF_SHAPES)}")
    print("=" * 100)

    for shape in PERF_SHAPES:
        num_tokens = shape[0]

        print("\n" + "=" * 100)
        print(f"concat_mla_k | Shape={shape} | dtype={DTYPE}")
        print("=" * 100)

        k = None
        k_nope = None
        k_rope = None

        try:
            k, k_nope, k_rope = make_tensors(num_tokens)

            # Correctness verification before benchmark
            acc_pass = check_correctness(k, k_nope, k_rope)

            if not acc_pass:
                print(f"[SKIP] Shape={shape}: correctness failed")
                continue

            print("[VERIFY] PASS")

            avg_us, p50_us, min_us, max_us, std_us = benchmark_cuda_graph(k, k_nope, k_rope)

            bw = calculate_effective_bandwidth(num_tokens, avg_us)

            print(f"  Avg GPU time : {avg_us:.4f} us")
            print(f"  P50 GPU time : {p50_us:.4f} us")
            print(f"  Min GPU time : {min_us:.4f} us")
            print(f"  Max GPU time : {max_us:.4f} us")
            print(f"  Std GPU time : {std_us:.4f} us")
            print(f"  Effective BW : {bw:.2f} GB/s")

            results.append({
                "Device": device_name,
                "Shape": str(shape),
                "Tokens": num_tokens,
                "Dtype": str(DTYPE),
                "Warmup_Iters": WARMUP_ITERS,
                "Repeat_Iters": REPEAT_ITERS,
                "Measure_Rounds": MEASURE_ROUNDS,
                "Total_Invocations": REPEAT_ITERS * MEASURE_ROUNDS,
                "Avg_GPU_us": f"{avg_us:.4f}",
                "P50_GPU_us": f"{p50_us:.4f}",
                "Min_GPU_us": f"{min_us:.4f}",
                "Max_GPU_us": f"{max_us:.4f}",
                "Std_GPU_us": f"{std_us:.4f}",
                "Effective_BW_GBps": f"{bw:.2f}",
                "Acc_Pass": "Yes",
            })

        except Exception as e:
            print(f"[ERROR] Shape={shape}: {e}")
            import traceback
            traceback.print_exc()

        finally:
            del k, k_nope, k_rope
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 100)
    print("Performance Benchmark Summary")
    print("=" * 100)

    print(f"{'Shape':<26}{'Avg(us)':>12}{'P50(us)':>12}{'Min(us)':>12}{'Max(us)':>12}{'Std(us)':>12}{'BW(GB/s)':>14}")

    for row in results:
        print(f"{row['Shape']:<26}{float(row['Avg_GPU_us']):>12.4f}{float(row['P50_GPU_us']):>12.4f}{float(row['Min_GPU_us']):>12.4f}{float(row['Max_GPU_us']):>12.4f}{float(row['Std_GPU_us']):>12.4f}{float(row['Effective_BW_GBps']):>14.2f}")

    print("=" * 100)

    if results:
        save_csv(results, csv_path)
    else:
        print("[WARN] No valid benchmark results")

    return len(results) == len(PERF_SHAPES)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", type=str, default=CSV_PATH, help="Output CSV path")
    parser.add_argument("--max-accuracy-cases", type=int, default=0, help="Limit accuracy cases; 0 means all cases")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is not available")

    device_name = torch.cuda.get_device_name(0)

    print("=" * 100)
    print("concat_mla_k Combined Accuracy and Performance Test")
    print("=" * 100)
    print(f"Device          : {device_name}")
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA            : {torch.version.cuda}")
    print(f"Operator        : sgl_kernel::concat_mla_k")
    print(f"Num heads       : {NUM_HEADS}")
    print(f"NOPE dim        : {NOPE_DIM}")
    print(f"ROPE dim        : {ROPE_DIM}")
    print(f"Head dim        : {HEAD_DIM}")
    print("=" * 100)

    # --------------------------------------------------------
    # Step 1: Accuracy regression test
    # --------------------------------------------------------

    print("\n[STEP 1/2] Accuracy regression test")

    if not run_accuracy_test(args.max_accuracy_cases):
        print("\n[STOP] Accuracy test failed. Performance benchmark will not run.")
        sys.exit(1)

    # --------------------------------------------------------
    # Step 2: Performance benchmark
    # --------------------------------------------------------

    print("\n[STEP 2/2] Performance benchmark")

    success = run_performance_test(device_name, args.csv)

    if success:
        print("\n[RESULT] ACCURACY AND PERFORMANCE TEST COMPLETED")
        sys.exit(0)

    print("\n[RESULT] PERFORMANCE BENCHMARK INCOMPLETE")
    sys.exit(1)


if __name__ == "__main__":
    main()
