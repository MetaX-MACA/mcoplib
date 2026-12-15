import argparse, csv
import torch
from sglang.kernels.ops.attention.dsv4.elementwise import _jit_fused_rope_module
import mcoplib
import mcoplib._C
import mcoplib.sgl_kernel

ROPE_DIM, NUM_Q_HEADS, MAX_POS = 64, 64, 65536
OURS = torch.ops.sgl_kernel.deepseek_qk_rope   # (q, k, freqs_real, positions, inverse)，原地

def build_batch_sizes():
    # 假设省略的部分为 80 到 10240 之间所有 80 的倍数
    sizes = list(range(10240, 0, -80))
    for b in [4, 1, 8192, 5376, 2816, 1024, 4608, 7168, 2048, 4396, 6912, 4449, 1536]:
        if b not in sizes:
            sizes.append(b)
    return sizes

def make_freqs_cis(max_pos, dim, device):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    freqs = torch.outer(torch.arange(max_pos, device=device).float(), inv_freq)
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64 [max_pos, 32]

def ref_rope(x, freqs_cis, positions, inverse):
    f = freqs_cis[positions].unsqueeze(1)
    if inverse:
        f = f.conj()
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * f).flatten(-2).to(x.dtype)

def make_inputs(B, nk, pos_dtype, device):
    q = torch.randn(B, NUM_Q_HEADS, ROPE_DIM, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, nk, ROPE_DIM, dtype=torch.bfloat16, device=device) if nk else None
    pos = torch.randint(0, MAX_POS, (B,), dtype=pos_dtype, device=device)
    return q, k, pos

def check(fn, B, nk, freqs_cis, freqs_real, pos_dtype, inverse, device):
    """fn(q, k, freqs_real, pos, inverse) 原地旋转，与 torch 参考实现对比"""
    q, k, pos = make_inputs(B, nk, pos_dtype, device)
    q_ref = ref_rope(q, freqs_cis, pos.long(), inverse)
    k_ref = ref_rope(k, freqs_cis, pos.long(), inverse) if k is not None else None
    fn(q, k, freqs_real, pos, inverse)
    torch.cuda.synchronize()
    torch.testing.assert_close(q, q_ref, atol=1e-2, rtol=1e-2)
    if k is not None:
        torch.testing.assert_close(k, k_ref, atol=1e-2, rtol=1e-2)

def bench(fn, warmup, iters, use_graph):
    """返回单次调用平均耗时（us）"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    if use_graph:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(iters):
                fn()
        g.replay(); torch.cuda.synchronize()
        reps = 5
        st.record()
        for _ in range(reps):
            g.replay()
        ed.record(); torch.cuda.synchronize()
        return st.elapsed_time(ed) * 1e3 / (reps * iters)
    st.record()
    for _ in range(iters):
        fn()
    ed.record(); torch.cuda.synchronize()
    return st.elapsed_time(ed) * 1e3 / iters

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--with-k", action="store_true", help="同时对 k([B,1,64]) 做 rope")
    p.add_argument("--inverse", action="store_true")
    p.add_argument("--pos-dtype", choices=["int32", "int64"], default="int64")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--no-graph", action="store_true", help="不用 CUDA Graph 计时")
    p.add_argument("--no-check", action="store_true", help="跳过正确性校验")
    p.add_argument("--csv", default=None)
    a = p.parse_args()

    dev = torch.device("cuda")
    pos_dtype = torch.int32 if a.pos_dtype == "int32" else torch.int64
    nk = 1 if a.with_k else 0
    freqs_cis = make_freqs_cis(MAX_POS, ROPE_DIM, dev)
    # 预先转换好 fp32 频率表 [P,64]，两个算子共用，计时只包含 kernel 本身
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
    SGL = _jit_fused_rope_module().forward

    print(f"GPU: {torch.cuda.get_device_name(dev)}  k_heads={nk} pos={a.pos_dtype} "
          f"inverse={a.inverse} graph={not a.no_graph}")
    hdr = (f"{'q shape':>18} {'k shape':>14} {'check':>6} {'sglang(us)':>11} {'ours(us)':>10} "
           f"{'speedup':>8} {'MB':>8} {'sgl GB/s':>9} {'ours GB/s':>10}")
    print(hdr); print("-" * len(hdr))

    rows = []
    for B in build_batch_sizes():
        status = "skip"
        if not a.no_check:
            for fn in (SGL, OURS):
                check(fn, B, nk, freqs_cis, freqs_real, pos_dtype, a.inverse, dev)
            status = "ok"
        q, k, pos = make_inputs(B, nk, pos_dtype, dev)
        t_sgl = bench(lambda: SGL(q, k, freqs_real, pos, a.inverse), a.warmup, a.iters, not a.no_graph)
        t_our = bench(lambda: OURS(q, k, freqs_real, pos, a.inverse), a.warmup, a.iters, not a.no_graph)
        nbytes = (2 * B * (NUM_Q_HEADS + nk) * ROPE_DIM * 2   # q/k 读+写, bf16
                  + B * ROPE_DIM * 4                          # 每 token 一行 fp32 freqs
                  + B * pos.element_size())                   # positions
        bw_sgl, bw_our = (nbytes / (t * 1e-6) / 1e9 for t in (t_sgl, t_our))
        qs, ks = str(tuple(q.shape)), (str(tuple(k.shape)) if k is not None else "None")
        print(f"{qs:>18} {ks:>14} {status:>6} {t_sgl:>11.2f} {t_our:>10.2f} "
              f"{t_sgl / t_our:>7.2f}x {nbytes/1e6:>8.2f} {bw_sgl:>9.1f} {bw_our:>10.1f}")
        rows.append(dict(batch=B, q_shape=qs, k_shape=ks, check=status,
                         sglang_us=round(t_sgl, 3), ours_us=round(t_our, 3),
                         speedup=round(t_sgl / t_our, 3), bytes=nbytes,
                         sglang_gbps=round(bw_sgl, 2), ours_gbps=round(bw_our, 2)))

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"saved {len(rows)} rows to {a.csv}")
    sp = sorted(r["speedup"] for r in rows)
    print(f"speedup (sglang/ours): min {sp[0]:.2f}x  median {sp[len(sp)//2]:.2f}x  max {sp[-1]:.2f}x")

if __name__ == "__main__":
    main()