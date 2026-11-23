#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# concat_mla_absorb_q 单元测试（精度回归 + 性能基准）
#
# 算子语义：out = concat([a, b], dim=-1)
#   a   : (T, H, 512)  q_nope
#   b   : (T, H, 64)   q_pe / rope
#   out : (T, H, 576)
#
# 覆盖目标（对应 concat_mla.cu 的实现分支）：
#   1. small kernel, items_per_warp=1 分支   : T*H <= 512
#   2. small kernel, items_per_warp=4 分支   : 512 < T*H <= 8192
#   3. 8192 分界两侧                        : 走 small / 老 kernel
#   4. 512 分界两侧                         : 1/warp 与 4/warp 切换
#   5. 非连续布局（padded）                  : stride 检查不过 → 回退老 kernel
#   6. 残缺 warp（items 非 4 整除）          : b_valid 边界防护
#
# 用法：
#   python unit_test/test_concat_mla_absorb_q.py
#   python unit_test/test_concat_mla_absorb_q.py --max-accuracy-cases 100
#   python unit_test/test_concat_mla_absorb_q.py --skip-perf

import os
import csv
import sys
import time
import random
import argparse
import torch

import mcoplib
import mcoplib.sgl_kernel


# ============================================================
# Configuration
# ============================================================

NOPE_DIM = 512
ROPE_DIM = 64
HEAD_DIM = NOPE_DIM + ROPE_DIM

DTYPE = torch.bfloat16

# Accuracy test
RANDOM_SEED = 20261106
CHUNK_ITEMS = 4096  # 分块校验，控制 CPU 端峰值内存

# Performance test
WARMUP_ITERS = 10
REPEAT_ITERS = 100
MEASURE_ROUNDS = 1

CSV_PATH = "concat_mla_absorb_q_perf_100_C500.csv"

# 性能基准 shape（与 benchmark/runners 保持一致）
PERF_SHAPES = [
    (1, 32),
    (1, 128),
    (64, 32),
    (64, 128),
    (512, 32),
    (512, 128),
    (4096, 32),
    (4096, 128),
]

# 主流模型 token 数（H=128 时对应 items=T*128）
MODEL_TOKEN_SHAPES = [
    # Decode
    1, 2, 4, 8, 16, 32, 64,
    # Small prefill
    128, 256, 512,
    # Medium prefill
    1024, 2048, 3072, 4096,
    # Large prefill
    6144, 8192, 12288, 16384,
]

# 随机采样用的 head 数候选（主流 MLA/MQA 模型配置，含单头 latent）
HEAD_CHOICES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128]

# 边界 token 数：覆盖 512 与 8192 两个分界（H=128 时 items=T*128）
#   T=4   -> items=512    （1/warp 上边界）
#   T=5   -> items=640    （4/warp 下边界）
#   T=64  -> items=8192   （small kernel 上边界）
#   T=65  -> items=8320   （老 kernel 下边界）
BOUNDARY_TOKEN_SHAPES = [
    1, 3, 4, 5, 7,
    31, 33,
    63, 64, 65,
    127, 129,
    255, 257,
]

concat_mla_absorb_q = torch.ops.sgl_kernel.concat_mla_absorb_q


# ============================================================
# Tensor creation
# ============================================================

def make_tensors(num_tokens, num_heads, padded=False, seed=None):
    """创建 a/b/out 三元组。padded=True 时构造非连续布局。

    padded 布局：在最后一维多分配 8 个元素再切片，
    使 stride(2) 仍为 1 但 stride(0)/stride(1) 不再是紧凑值，
    从而触发 host 侧 stride 检查失败 → 回退老 kernel 路径。
    """
    if seed is None:
        a = torch.randn((num_tokens, num_heads, NOPE_DIM), device="cuda", dtype=DTYPE)
        b = torch.randn((num_tokens, num_heads, ROPE_DIM), device="cuda", dtype=DTYPE)
    else:
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)

        a = torch.randn((num_tokens, num_heads, NOPE_DIM), device="cuda", dtype=DTYPE, generator=generator)
        b = torch.randn((num_tokens, num_heads, ROPE_DIM), device="cuda", dtype=DTYPE, generator=generator)

    if padded:
        a_storage = torch.empty((num_tokens, num_heads, NOPE_DIM + 8), device="cuda", dtype=DTYPE)
        b_storage = torch.empty((num_tokens, num_heads, ROPE_DIM + 8), device="cuda", dtype=DTYPE)
        out_storage = torch.empty((num_tokens, num_heads, HEAD_DIM + 8), device="cuda", dtype=DTYPE)

        a_view = a_storage[:, :, :NOPE_DIM]
        b_view = b_storage[:, :, :ROPE_DIM]
        out_view = out_storage[:, :, :HEAD_DIM]

        a_view.copy_(a)
        b_view.copy_(b)

        a = a_view
        b = b_view
        out = out_view
    else:
        out = torch.empty((num_tokens, num_heads, HEAD_DIM), device="cuda", dtype=DTYPE)

    out.fill_(float("nan"))

    return a, b, out


# ============================================================
# Correctness verification
# ============================================================

def check_correctness(a, b, out, chunk_items=CHUNK_ITEMS):
    """分块与 torch.cat 逐位比对（搬运类算子要求 bit-exact）。"""
    num_tokens, num_heads = a.shape[0], a.shape[1]
    total_items = num_tokens * num_heads

    concat_mla_absorb_q(a, b, out)
    torch.cuda.synchronize()

    for start in range(0, total_items, chunk_items):
        end = min(start + chunk_items, total_items)

        t0 = start // num_heads
        t1 = (end + num_heads - 1) // num_heads

        expected = torch.cat((a[t0:t1], b[t0:t1]), dim=-1)
        actual = out[t0:t1]

        if not torch.equal(actual, expected):
            diff = (actual.float() - expected.float()).abs()
            diff = torch.nan_to_num(diff, nan=float("inf"), posinf=float("inf"), neginf=float("inf"))

            max_diff = diff.max().item()
            mismatch_count = torch.count_nonzero(actual != expected).item()

            print(f"[VERIFY] FAIL: items [{start}, {end}), max_diff={max_diff}, mismatch={mismatch_count}")
            return False

    return True


# ============================================================
# Accuracy test case generation
# ============================================================

def generate_accuracy_cases():
    """生成 >= 2000 个精度用例。

    用例构成：
      A. 随机采样 2048 例：T、H、padded 全部随机
         - T: 1..512 均匀采样（覆盖 decode 到中等 prefill）
         - H: 从常见 head 数 {16, 24, 32, 48, 64, 96, 128} 随机
         - padded: 抛硬币
         - 覆盖 1/warp、4/warp、老 kernel 三条路径的随机组合
      B. 边界 shape（确定性）：512/8192 分界两侧 + 2 的幂边界
         - 14 个 T × 2 个 H = 28 例
      C. 模型典型 shape（确定性）：decode/prefill token 数
         - 18 个 T × 2 个 H = 36 例
    总计 2112 例

    随机性说明：使用固定 seed 的 random.Random 实例，保证可复现；
    每个用例的 tensor 数据 seed 由采样位置派生，互不相同。
    """
    rng = random.Random(RANDOM_SEED)
    cases = []

    # A. 随机采样：T、H 随机，padded 以 0.2 概率出现
    #    （生产流量输入几乎必然连续，padded 只测回退路径的防御契约，占比压低）
    for i in range(2048):
        num_tokens = rng.randint(1, 512)
        num_heads = rng.choice(HEAD_CHOICES)
        padded = rng.random() < 0.2
        seed = 100000 + i
        cases.append((num_tokens, num_heads, padded, seed))

    # B. 边界 shape（H=32 与 H=128 都测，覆盖不同 items_per_warp 组合）
    for i, num_tokens in enumerate(BOUNDARY_TOKEN_SHAPES):
        cases.append((num_tokens, 32, i % 2 == 1, 300000 + i))
        cases.append((num_tokens, 128, i % 2 == 1, 300100 + i))

    # C. 模型典型 shape
    for i, num_tokens in enumerate(MODEL_TOKEN_SHAPES):
        cases.append((num_tokens, 32, i % 2 == 1, 400000 + i))
        cases.append((num_tokens, 128, i % 2 == 1, 400100 + i))

    return cases


# ============================================================
# List cases
# ============================================================

def list_cases(csv_path=None, max_cases=0):
    """打印（可选导出 CSV）全部精度用例清单。

    每行: index, tokens, heads, items, padded, seed, 走哪条 kernel 路径
    """
    cases = generate_accuracy_cases()

    if max_cases > 0:
        cases = cases[:max_cases]

    def kernel_path(num_tokens, num_heads, padded):
        items = num_tokens * num_heads
        if padded:
            return "old_kernel (padded fallback)"
        if items <= 8192:
            return "small_kernel, %d item/warp" % (1 if items <= 512 else 4)
        return "old_kernel"

    header = f"{'idx':>5} {'tokens':>7} {'heads':>6} {'items':>7} {'padded':>7} {'seed':>7}  path"
    print(header)
    print("-" * len(header))

    rows = []
    for index, (num_tokens, num_heads, padded, seed) in enumerate(cases, start=1):
        items = num_tokens * num_heads
        path = kernel_path(num_tokens, num_heads, padded)
        rows.append((index, num_tokens, num_heads, items, padded, seed, path))
        print(f"{index:>5} {num_tokens:>7} {num_heads:>6} {items:>7} {str(padded):>7} {seed:>7}  {path:<32}")

    print("-" * len(header))
    print(f"Total: {len(rows)} cases")

    # 路径统计
    stats = {}
    for _, _, _, _, _, _, path in rows:
        stats[path] = stats.get(path, 0) + 1
    print("\nPath distribution:")
    for path, count in sorted(stats.items()):
        print(f"  {path:<32} {count:>6} ({count / len(rows) * 100:.1f}%)")

    if csv_path:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "tokens", "heads", "items", "padded", "seed", "kernel_path"])
            writer.writerows(rows)
        print(f"\n[CSV] Saved: {os.path.abspath(csv_path)}")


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
    print("concat_mla_absorb_q Accuracy Regression Test")
    print("=" * 100)
    print(f"Total cases       : {total_cases}")
    print(f"Random seed base  : {RANDOM_SEED}")
    print(f"Chunk items       : {CHUNK_ITEMS}")
    print(f"Data type         : {DTYPE}")
    print(f"NOPE dim          : {NOPE_DIM}")
    print(f"ROPE dim          : {ROPE_DIM}")
    print(f"Head dim          : {HEAD_DIM}")
    print("=" * 100)

    if total_cases < 2000:
        print("[ERROR] Accuracy test cases must be at least 2000")
        return False

    start_time = time.time()

    for index, (num_tokens, num_heads, padded, seed) in enumerate(cases, start=1):
        a = None
        b = None
        out = None

        try:
            a, b, out = make_tensors(num_tokens, num_heads, padded, seed)

            acc_pass = check_correctness(a, b, out)

            if acc_pass:
                passed += 1
            else:
                failed += 1
                print(f"[FAIL] Case={index}/{total_cases}, tokens={num_tokens}, heads={num_heads}, padded={padded}, seed={seed}")

        except Exception as e:
            failed += 1
            print(f"[ERROR] Case={index}/{total_cases}, tokens={num_tokens}, heads={num_heads}, padded={padded}, seed={seed}, error={repr(e)}")

        finally:
            del a, b, out

        if index % 200 == 0:
            status = "OK" if failed == 0 else "HAS FAILURES"
            print(f"[PROGRESS] {index}/{total_cases}, PASSED={passed}, FAILED={failed} ({status})")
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

def benchmark_cuda_graph(a, b, out):
    for _ in range(WARMUP_ITERS):
        concat_mla_absorb_q(a, b, out)

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        for _ in range(REPEAT_ITERS):
            concat_mla_absorb_q(a, b, out)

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

def calculate_effective_bandwidth(num_tokens, num_heads, avg_us):
    # 读 a + 读 b + 写 out
    total_bytes = num_tokens * num_heads * (NOPE_DIM + ROPE_DIM + HEAD_DIM) * 2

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
        "Heads",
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
    print("concat_mla_absorb_q Performance Benchmark")
    print("=" * 100)
    print(f"Device          : {device_name}")
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA            : {torch.version.cuda}")
    print(f"Operator        : sgl_kernel::concat_mla_absorb_q")
    print(f"Warmup          : {WARMUP_ITERS}")
    print(f"Repeat per round: {REPEAT_ITERS}")
    print(f"Measure rounds  : {MEASURE_ROUNDS}")
    print(f"Total calls     : {REPEAT_ITERS * MEASURE_ROUNDS}")
    print(f"Shapes          : {len(PERF_SHAPES)}")
    print("=" * 100)

    for shape in PERF_SHAPES:
        num_tokens, num_heads = shape

        print("\n" + "=" * 100)
        print(f"concat_mla_absorb_q | Shape={shape} | dtype={DTYPE}")
        print("=" * 100)

        a = None
        b = None
        out = None

        try:
            a, b, out = make_tensors(num_tokens, num_heads)

            # Correctness verification before benchmark
            acc_pass = check_correctness(a, b, out)

            if not acc_pass:
                print(f"[SKIP] Shape={shape}: correctness failed")
                continue

            print("[VERIFY] PASS")

            avg_us, p50_us, min_us, max_us, std_us = benchmark_cuda_graph(a, b, out)

            bw = calculate_effective_bandwidth(num_tokens, num_heads, avg_us)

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
                "Heads": num_heads,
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
            del a, b, out
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 100)
    print("Performance Benchmark Summary")
    print("=" * 100)

    print(f"{'Shape':<16}{'Avg(us)':>12}{'P50(us)':>12}{'Min(us)':>12}{'Max(us)':>12}{'Std(us)':>12}{'BW(GB/s)':>14}")

    for row in results:
        print(f"{row['Shape']:<16}{float(row['Avg_GPU_us']):>12.4f}{float(row['P50_GPU_us']):>12.4f}{float(row['Min_GPU_us']):>12.4f}{float(row['Max_GPU_us']):>12.4f}{float(row['Std_GPU_us']):>12.4f}{float(row['Effective_BW_GBps']):>14.2f}")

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

    parser.add_argument("--max-accuracy-cases", type=int, default=0, help="Limit accuracy cases; 0 means all cases")
    parser.add_argument("--list-cases", action="store_true", help="Only list accuracy cases, do not run tests")
    parser.add_argument("--list-csv", type=str, default="", help="Export case list to this CSV (used with --list-cases)")
    parser.add_argument("--perf", action="store_true", help="Also run performance benchmark (generates CSV)")
    parser.add_argument("--csv", type=str, default=CSV_PATH, help="Perf output CSV path (used with --perf)")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is not available")

    device_name = torch.cuda.get_device_name(0)

    if args.list_cases:
        list_cases(csv_path=args.list_csv if args.list_csv else None,
                   max_cases=args.max_accuracy_cases)
        sys.exit(0)

    print("=" * 100)
    print("concat_mla_absorb_q Accuracy Regression Test")
    print("=" * 100)
    print(f"Device          : {device_name}")
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA            : {torch.version.cuda}")
    print(f"Operator        : sgl_kernel::concat_mla_absorb_q")
    print(f"NOPE dim        : {NOPE_DIM}")
    print(f"ROPE dim        : {ROPE_DIM}")
    print(f"Head dim        : {HEAD_DIM}")
    print("=" * 100)

    # --------------------------------------------------------
    # Accuracy regression test
    # --------------------------------------------------------

    if not run_accuracy_test(args.max_accuracy_cases):
        print("\n" + "=" * 100)
        print("[RESULT] ACCURACY TEST FAILED")
        print("=" * 100)
        sys.exit(1)

    if not args.perf:
        print("\n" + "=" * 100)
        print("[RESULT] ACCURACY TEST PASSED")
        print("=" * 100)
        sys.exit(0)

    # --------------------------------------------------------
    # Optional performance benchmark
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
