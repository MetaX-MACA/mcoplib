import argparse
import math
import os
import torch
import triton
import triton.language as tl
from mcoplib.triton_sglang_w8a8_block_fp8_matmul import (
    _w8a8_block_fp8_matmul, w8a8_block_fp8_matmul_launch_config
)

DEFAULT_CASES = [
    (32, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (64, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (128, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (256, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (512, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (1024, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (2048, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (4096, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (8192, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (16384, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (32768, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (65536, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (131072, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
    (262144, 288, 5120, "in:fp8_e4m3_w:fp8_e4m3_o:bf16"),
]

def parse_out_dtype(dtype_str: str) -> torch.dtype:
    if "o:bf16" in dtype_str:
        return torch.bfloat16
    if "o:fp16" in dtype_str:
        return torch.float16
    return torch.float32


def run_benchmark(
    M: int,
    K: int,
    N: int,
    out_dtype: torch.dtype,
    group_n: int,
    group_k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    group_size_m: int,
    num_warps: int,
    num_stages: int,
    warmup: int,
    rep: int,
    verify: bool = False,
):
    assert group_k % block_k == 0 and group_k >= block_k, (
        f"算子要求 group_k ({group_k}) 必须能被 BLOCK_SIZE_K ({block_k}) 整除"
    )

    device = torch.device("cuda")
    fp8_dtype = torch.float8_e4m3fn

    # A: (M, K), B: (N, K) (标准线性层权重布局，stride_bk=1, stride_bn=K)
    A = (torch.randn((M, K), device=device, dtype=torch.float32) * 0.5).to(fp8_dtype)
    B = (torch.randn((N, K), device=device, dtype=torch.float32) * 0.5).to(fp8_dtype)
    C = torch.empty((M, N), device=device, dtype=out_dtype)

    num_k_groups = math.ceil(K / group_k)
    num_n_groups = math.ceil(N / group_n)
    As = torch.rand((M, num_k_groups), device=device, dtype=torch.float32) * 0.1 + 0.01
    Bs = torch.rand((num_n_groups, num_k_groups), device=device, dtype=torch.float32) * 0.1 + 0.01

    needs_masking = (K % block_k) != 0
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)

    def launch():
        kwargs = w8a8_block_fp8_matmul_launch_config(M)
        _w8a8_block_fp8_matmul[grid](
            A,
            B,
            C,
            As,
            Bs,
            M,
            N,
            K,
            group_n,
            group_k,
            A.stride(0),
            A.stride(1),
            B.stride(1),
            B.stride(0),
            C.stride(0),
            C.stride(1),
            As.stride(0),
            As.stride(1),
            Bs.stride(1),
            Bs.stride(0),
            needs_masking=needs_masking,
            **kwargs
        )

    max_abs_err = None
    if verify and M <= 2048:
        launch()
        torch.cuda.synchronize()
        A_f32 = A.to(torch.float32)
        B_f32 = B.to(torch.float32)
        # 按 block 展开 scale
        As_exp = As.repeat_interleave(group_k, dim=1)[:, :K]
        Bs_exp = (
            Bs.repeat_interleave(group_n, dim=0)[:N, :]
            .repeat_interleave(group_k, dim=1)[:, :K]
        )
        ref = ((A_f32 * As_exp) @ (B_f32 * Bs_exp).T).to(out_dtype)
        max_abs_err = (C - ref).abs().max().item()

    # 使用 triton.testing.do_bench 自动完成预热、L2 cache flush 和 CUDA Event 计时
    latency_ms = triton.testing.do_bench(launch, warmup=warmup, rep=rep)
    latency_us = latency_ms * 1e3

    # 访存字节数 = A + B + C + As + Bs（单位按十进制 GB/s = 1e9 B/s，与附件一致）
    total_bytes = (
        A.numel() * A.element_size()
        + B.numel() * B.element_size()
        + C.numel() * C.element_size()
        + As.numel() * As.element_size()
        + Bs.numel() * Bs.element_size()
    )
    bandwidth_gb_s = total_bytes / (latency_ms * 1e-3) / 1e9
    tflops = (2.0 * M * N * K) / (latency_ms * 1e-3) / 1e12

    shapes_info = (
        f"A={tuple(A.shape)}, B={tuple(B.shape)}, C={tuple(C.shape)}, "
        f"As={tuple(As.shape)}, Bs={tuple(Bs.shape)}"
    )

    del A, B, C, As, Bs
    torch.cuda.empty_cache()

    return {
        "M": M,
        "K": K,
        "N": N,
        "shapes": shapes_info,
        "latency_us": latency_us,
        "bandwidth_gb_s": bandwidth_gb_s,
        "tflops": tflops,
        "max_abs_err": max_abs_err,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark _w8a8_block_fp8_matmul")
    parser.add_argument("--group-n", type=int, default=32, help="N 方向量化 block 大小")
    parser.add_argument("--group-k", type=int, default=32, help="K 方向量化 block 大小")
    parser.add_argument("--block-m", type=int, default=64, help="BLOCK_SIZE_M")
    parser.add_argument("--block-n", type=int, default=64, help="BLOCK_SIZE_N")
    parser.add_argument("--block-k", type=int, default=32, help="BLOCK_SIZE_K (需整除 group_k)")
    parser.add_argument("--group-size-m", type=int, default=8, help="GROUP_SIZE_M")
    parser.add_argument("--num-warps", type=int, default=4, help="Triton num_warps")
    parser.add_argument("--num-stages", type=int, default=3, help="Triton num_stages")
    parser.add_argument("--warmup", type=int, default=25, help="do_bench warmup (ms)")
    parser.add_argument("--rep", type=int, default=100, help="do_bench rep (ms)")
    parser.add_argument("--verify", action="store_true", help="对 M<=2048 校验数值精度")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU。")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Info] GPU: {gpu_name}")
    print(
        f"[Info] Config: group=({args.group_n}, {args.group_k}), "
        f"BLOCK=({args.block_m}, {args.block_n}, {args.block_k}), "
        f"GROUP_SIZE_M={args.group_size_m}, warps={args.num_warps}, stages={args.num_stages}"
    )

    header = (
        f"{'M':>8} | {'K':>5} | {'N':>5} | {'耗时(us)':>12} | "
        f"{'带宽(GB/s)':>12} | {'TFLOPS':>9} | {'Tensor Shapes'}"
    )
    if args.verify:
        header += " | max_err"
    print("\n" + header)
    print("-" * len(header))

    for M, K, N, dtype_str in DEFAULT_CASES:
        out_dtype = parse_out_dtype(dtype_str)
        # 当 M 较小时可适当收缩 BLOCK_SIZE_M，避免浪费计算
        bm = min(args.block_m, M) if M in (16, 32) else args.block_m
        res = run_benchmark(
            M=M,
            K=K,
            N=N,
            out_dtype=out_dtype,
            group_n=args.group_n,
            group_k=args.group_k,
            block_m=bm,
            block_n=args.block_n,
            block_k=args.block_k,
            group_size_m=args.group_size_m,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            warmup=args.warmup,
            rep=args.rep,
            verify=args.verify,
        )
        line = (
            f"{res['M']:>8} | {res['K']:>5} | {res['N']:>5} | "
            f"{res['latency_us']:>12.3f} | {res['bandwidth_gb_s']:>12.3f} | "
            f"{res['tflops']:>9.3f} | {res['shapes']}"
        )
        if args.verify:
            err_str = f"{res['max_abs_err']:.4e}" if res["max_abs_err"] is not None else "skip"
            line += f" | {err_str}"
        print(line)


if __name__ == "__main__":
    main()
