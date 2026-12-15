"""Standalone correctness + timing for deepep_post_reorder_triton_kernel (GPU required).

Usage: python bench_post_reorder.py [--warmup 5] [--iters 50] [--device 0]
"""
import argparse
import statistics

import torch

from mcoplib.triton_deepep_post_reorder import post_reorder_launch_config, deepep_post_reorder_triton_kernel

TOPK = 8
HIDDEN = 6144
DTYPE = torch.bfloat16
IDX_DTYPE = torch.int32      # src2dst / topk_ids
WEIGHT_DTYPE = torch.float32  # topk_weights

# (tokens, valid): valid = number of (token, slot) pairs routed to this rank = packed input rows.
SHAPES = [
    (8, 8), (13, 15), (16, 16), (24, 35), (31, 31), (40, 40), (64, 64),
    (128, 128), (128, 256), (256, 256), (512, 512), (512, 1024),
    (1024, 1024), (1024, 2048), (2048, 2048), (2048, 4096),
    (4096, 4096), (4096, 8192), (8192, 8192), (8192, 16384),
]


def make_inputs(tokens, valid):
    assert valid <= tokens * TOPK
    x = (torch.randn(valid, HIDDEN, device='cuda') * .1).to(DTYPE)
    y = torch.zeros(tokens, HIDDEN, device='cuda', dtype=DTYPE)
    flat = torch.full((tokens * TOPK,), -1, dtype=torch.int64, device='cuda')
    slots = torch.randperm(tokens * TOPK, device='cuda')[:valid]
    flat[slots] = torch.randperm(valid, device='cuda')
    indices = flat.view(tokens, TOPK)
    src2dst = indices.to(IDX_DTYPE).contiguous()
    topk_ids = torch.where(indices >= 0, 0, -1).to(IDX_DTYPE).contiguous()
    # Powers of two keep the reference exact regardless of FMA choices.
    weights = (torch.randint(0, 3, (tokens, TOPK), device='cuda').float() * .25).to(WEIGHT_DTYPE)
    return x, y, src2dst, topk_ids, weights, indices


def reference(x, weights, indices, tokens):
    ref = torch.zeros(tokens, HIDDEN, device='cuda', dtype=DTYPE)
    for slot in range(TOPK):
        m = indices[:, slot] >= 0
        contrib = (x[indices[m, slot]] * weights[m, slot, None].to(DTYPE)).to(DTYPE)
        ref[m] = (ref[m] + contrib).to(DTYPE)
    return ref


def time_call(call, warmup, iters):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for b, e in ev:
        b.record(); call(); e.record()
    t1.record()
    t1.synchronize()
    per = [b.elapsed_time(e) * 1000 for b, e in ev]  # us
    return t0.elapsed_time(t1) * 1000 / iters, statistics.median(per), min(per), max(per)


def run(tokens, valid, warmup, iters):
    x, y, src2dst, topk_ids, weights, indices = make_inputs(tokens, valid)
    kwargs = post_reorder_launch_config(tokens)

    def call():
        deepep_post_reorder_triton_kernel[(tokens,)](x, y, src2dst, topk_ids, weights, TOPK, HIDDEN, **kwargs)

    call()
    torch.testing.assert_close(y, reference(x, weights, indices, tokens), rtol=.02, atol=.002)

    idx_bytes = src2dst.numel() * src2dst.element_size() + topk_ids.numel() * topk_ids.element_size()
    read = valid * HIDDEN * x.element_size() + idx_bytes + weights.numel() * weights.element_size()
    write = tokens * HIDDEN * y.element_size()
    avg, med, mn, mx = time_call(call, warmup, iters)
    return dict(avg=avg, med=med, min=mn, max=mx, read=read, write=write,
                bw=(read + write) / (med * 1e-6) / 1e9, cfg=kwargs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--iters', type=int, default=50)
    args = p.parse_args()
    torch.cuda.set_device(args.device)
    torch.manual_seed(0)
    print(f'device={torch.cuda.get_device_name(args.device)} topk={TOPK} hidden={HIDDEN} '
          f'dtype={str(DTYPE).split(".")[-1]} warmup={args.warmup} iters={args.iters}')
    hdr = (f'{"tokens":>7} {"valid":>7} {"avg_us":>9} {"med_us":>9} {"min_us":>9} {"max_us":>9} '
           f'{"read_MB":>9} {"write_MB":>9} {"GB/s":>9}  status / config')
    print(hdr); print('-' * len(hdr))
    failures = 0
    for tokens, valid in SHAPES:
        try:
            r = run(tokens, valid, args.warmup, args.iters)
            print(f'{tokens:>7} {valid:>7} {r["avg"]:>9.3f} {r["med"]:>9.3f} {r["min"]:>9.3f} {r["max"]:>9.3f} '
                  f'{r["read"] / 1e6:>9.3f} {r["write"] / 1e6:>9.3f} {r["bw"]:>9.2f}  PASS {r["cfg"]}', flush=True)
        except Exception as exc:
            failures += 1
            print(f'{tokens:>7} {valid:>7}  FAIL {exc!r}', flush=True)
            if 'illegal' in str(exc).lower() or 'device-side assert' in str(exc).lower():
                raise
    print(f'\n{len(SHAPES) - failures} passed, {failures} failed  (GB/s uses median time)')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
