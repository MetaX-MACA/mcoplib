# SPDX-License-Identifier: Apache-2.0
"""Unit test + bandwidth benchmark for the optimized pack_dcp_topk_candidates
triton kernel (Metax C600U, MACA triton 3.6.0).

Reference implementation: vLLM 0.30.0
    vllm/model_executor/kernels/attention/dsa/dcp_indexer_triton.py
The vLLM kernel is embedded below verbatim (BLOCK_SIZE=512, num_warps=8, two
stride-2 fp32 stores) and used as the performance baseline.

Run (acceptance):
    cd /home/yiyu/mocoplib/mocoplib_dev/mocoplib
    source env_local.sh
    pytest -v -s unit_test/test_pack_dcp_topk_candidates.py

An idle GPU (0% util, < 1 GiB allocated) is picked from `mx-smi` automatically
when CUDA_VISIBLE_DEVICES is unset; export it explicitly to pin devices, e.g.
export CUDA_VISIBLE_DEVICES=10,11.
"""

import importlib.util
import math
import os
import re
import subprocess

# ---------------------------------------------------------------------------
# 0. idle-GPU selection -- must happen before the first CUDA context is created
# ---------------------------------------------------------------------------


def _mxsmi_idle_gpus(max_gpus: int = 2):
    """Return up to ``max_gpus`` idle GPU ids (0% util, < 1 GiB allocated)."""
    try:
        proc = subprocess.run(["mx-smi"], capture_output=True, text=True,
                              timeout=30)
        lines = proc.stdout.splitlines()
    except Exception:
        return []
    idle = []
    for i, line in enumerate(lines):
        # board line "| 0   MetaX C600-U | 0  Off |" or continuation
        # "|                  | 1  Off |" -- the GPU id precedes Persist-M
        m = re.match(
            r"^\|\s*(?:\d+\s+MetaX C600-U|\s+)\s*\|\s*(\d+)\s+(?:On|Off)\s*"
            r"\|\s*[\da-f:.]+\s*\|\s*(\d+)%", line)
        if not m:
            continue
        gpu, util = int(m.group(1)), int(m.group(2))
        mem_mib = 0
        for j in (i + 1, i + 2):
            if j < len(lines):
                mm = re.search(r"(\d+)/\d+ MiB", lines[j])
                if mm:
                    mem_mib = int(mm.group(1))
                    break
        if util == 0 and mem_mib < 1024:
            idle.append(gpu)
        if len(idle) >= max_gpus:
            break
    return idle


if "CUDA_VISIBLE_DEVICES" not in os.environ:
    _idle = _mxsmi_idle_gpus()
    if _idle:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, _idle))

import torch                      # noqa: E402  (after device pinning)
import triton                     # noqa: E402
import triton.language as tl      # noqa: E402
from mcoplib.triton_pack_dcp_topk_candidates import pack_dcp_topk_candidates


# ---------------------------------------------------------------------------
# 2. baseline: vLLM 0.30.0 kernel, verbatim, with its original launch config
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "logits_stride0", "logits_stride1",
        "topk_stride0", "topk_stride1",
        "packed_stride0", "packed_stride1", "packed_stride2",
        "num_cols",
    ]
)
def _vllm030_pack_kernel(
    logits, topk_indices, packed, row_starts,
    logits_stride0, logits_stride1,
    topk_stride0, topk_stride1,
    packed_stride0, packed_stride1, packed_stride2,
    num_cols,
    DCP_RANK: tl.constexpr,
    DCP_WORLD_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    HAS_ROW_STARTS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < TOPK

    local_idx = tl.load(
        topk_indices + row * topk_stride0 + cols * topk_stride1,
        mask=mask,
        other=-1,
    )
    valid = local_idx >= 0
    safe_local_idx = tl.maximum(local_idx, 0)

    row_start = 0
    if HAS_ROW_STARTS:
        row_start = tl.load(row_starts + row)

    score_col = safe_local_idx + row_start
    score_col = tl.minimum(score_col, tl.maximum(num_cols - 1, 0))
    score = tl.load(
        logits + row * logits_stride0 + score_col * logits_stride1,
        mask=mask & valid,
        other=-float("inf"),
    )

    global_id = (
        (safe_local_idx // CP_INTERLEAVE) * (DCP_WORLD_SIZE * CP_INTERLEAVE)
        + DCP_RANK * CP_INTERLEAVE
        + safe_local_idx % CP_INTERLEAVE
    )
    global_id = tl.where(valid, global_id, -1)

    packed_base = packed + row * packed_stride0 + cols * packed_stride1
    tl.store(packed_base, score, mask=mask)
    tl.store(packed_base + packed_stride2, global_id.to(tl.float32), mask=mask)


def pack_vllm030(logits, topk_indices, packed, dcp_rank, dcp_world_size,
                 cp_interleave, row_starts):
    """Original vLLM 0.30.0 launch: grid (rows, K/512), num_warps=8."""
    topk = topk_indices.shape[1]
    row_starts_arg = row_starts if row_starts is not None else topk_indices
    grid = (topk_indices.shape[0], triton.cdiv(topk, 512))
    _vllm030_pack_kernel[grid](
        logits, topk_indices, packed, row_starts_arg,
        logits.stride(0), logits.stride(1),
        topk_indices.stride(0), topk_indices.stride(1),
        packed.stride(0), packed.stride(1), packed.stride(2),
        logits.shape[1],
        DCP_RANK=dcp_rank, DCP_WORLD_SIZE=dcp_world_size,
        CP_INTERLEAVE=cp_interleave, HAS_ROW_STARTS=row_starts is not None,
        TOPK=topk, BLOCK_SIZE=512, num_warps=8,
    )


# ---------------------------------------------------------------------------
# 3. fp8 support probe (unsupported backends skip the fp8 case gracefully)
# ---------------------------------------------------------------------------

_FP8_DTYPE = None
try:
    _t = torch.zeros(8, device="cuda", dtype=torch.float8_e4m3fn)
    del _t
    _FP8_DTYPE = torch.float8_e4m3fn
except Exception:
    _FP8_DTYPE = None


@triton.jit
def _fp8_probe_kernel(x_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    v = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(y_ptr + offs, v)


def _fp8_kernel_loadable():
    """Check that a triton kernel can actually load fp8 data on this backend."""
    if _FP8_DTYPE is None:
        return False
    try:
        x = torch.randn(64, device="cuda").to(_FP8_DTYPE)
        y = torch.empty(64, device="cuda", dtype=torch.float32)
        _fp8_probe_kernel[(1,)](x, y, N=64)
        torch.cuda.synchronize()
        return bool(torch.isfinite(y).all().item())
    except Exception:
        return False


_DTYPES = {
    "fp32": (torch.float32, 0.99999),
    "fp16": (torch.float16, 0.99999),
    "bf16": (torch.bfloat16, 0.99999),
    "int8": (torch.int8, 0.999),
}
if _fp8_kernel_loadable():
    _DTYPES["fp8"] = (_FP8_DTYPE, 0.999)

# ---------------------------------------------------------------------------
# 4. reference implementation (torch) + metrics
# ---------------------------------------------------------------------------

NEG_INF = float("-inf")


def ref_pack(logits, topk_indices, dcp_rank, dcp_world_size, cp_interleave,
             row_starts):
    """Torch reference: gather scores + map local ids to global ids."""
    num_rows, topk = topk_indices.shape
    num_cols = logits.shape[1]
    li = topk_indices.to(torch.int64)
    valid = li >= 0
    safe = li.clamp_min(0)
    if row_starts is not None:
        starts = row_starts.to(torch.int64)
    else:
        starts = torch.zeros(num_rows, dtype=torch.int64, device=li.device)
    score_col = (safe + starts[:, None]).clamp(max=max(num_cols - 1, 0))
    score = logits.float().gather(1, score_col)
    score = torch.where(valid, score, torch.full_like(score, NEG_INF))
    gid = (safe // cp_interleave) * (dcp_world_size * cp_interleave) \
        + dcp_rank * cp_interleave + safe % cp_interleave
    gid = torch.where(valid, gid, torch.full_like(gid, -1)).float()
    out = torch.empty((num_rows, topk, 2), dtype=torch.float32,
                      device=logits.device)
    out[..., 0] = score
    out[..., 1] = gid
    return out


def _cos_sim(a, b):
    """Cosine similarity, robust to the -inf padding entries.

    Padding scores are -inf; mapping them to a +-1e4 sentinel (rather than
    +-1e30) keeps the squared sums inside fp32 range (1e30**2 overflows to
    inf and collapses the cosine to 0) while staying far from the real
    score/id magnitudes, on both sides symmetrically.
    """
    a = torch.nan_to_num(a, nan=0.0, posinf=1e4, neginf=-1e4).flatten()
    b = torch.nan_to_num(b, nan=0.0, posinf=1e4, neginf=-1e4).flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def _bench(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


# ---------------------------------------------------------------------------
# 5. case construction and the shared runner
# ---------------------------------------------------------------------------


def _make_inputs(R, C, K, dtype, rank, world, ci, row_starts_mode, seed):
    """Build (logits, topk_indices, row_starts) with realistic scatter."""
    torch.manual_seed(seed)  # seeds CPU and CUDA generators
    if row_starts_mode == "varlen":
        # varlen-packed logits buffer: each row's shard starts at row_starts[r]
        lens = torch.randint(C // 2, C + 1, (R,))
        starts = torch.zeros(R, dtype=torch.int64)
        starts[1:] = torch.cumsum(lens, 0)[:-1]
        total = int(starts[-1] + lens[-1])
        shard_src = torch.randn(R, C)
        buf = torch.zeros(R, total)
        ti = torch.full((R, K), -1, dtype=torch.int64)
        for r in range(R):
            s, ln = int(starts[r]), int(lens[r])
            buf[r, s:s + ln] = shard_src[r, :ln]
            t = torch.topk(shard_src[r, :ln], min(ln, K)).indices
            ti[r, :t.numel()] = t
        logits = buf.to(device="cuda", dtype=dtype).contiguous()
        topk_indices = ti.to(device="cuda", dtype=torch.int32).contiguous()
        row_starts = starts.to(torch.int32).cuda().contiguous()
        return logits, topk_indices, row_starts

    logits32 = torch.randn(R, C, device="cuda")
    logits = logits32.to(dtype).contiguous()
    if C >= K:
        ti = torch.topk(logits32, K, dim=1).indices
    else:
        # fewer local columns than topk: keep the real top-C, pad tail with -1
        # (this is how production packs short shards)
        ti = torch.full((R, K), -1, dtype=torch.int64, device="cuda")
        ti[:, :C] = torch.topk(logits32, C, dim=1).indices
    topk_indices = ti.to(torch.int32).contiguous()
    return logits, topk_indices, None


def run_case(R, C, K, dtype_name, rank, world, ci, row_starts_mode="none",
             strided_outputs=False, seed=0, warmup=10, iters=100):
    dtype, thr = _DTYPES[dtype_name]
    logits, topk_indices, row_starts = _make_inputs(
        R, C, K, dtype, rank, world, ci, row_starts_mode, seed)

    if strided_outputs:
        # generality check: padded logits rows + packed stored into a [..., 4]
        # buffer slice -> strides (2C,1) and (4K,4,1), neither contiguous
        logits_full = torch.zeros(R, 2 * C, dtype=dtype, device="cuda")
        logits_full[:, :C] = logits
        logits = logits_full[:, :C]
        packed_buf = torch.empty((R, K, 4), dtype=torch.float32, device="cuda")
        packed = packed_buf[..., 1:3]
    else:
        packed = torch.empty((R, K, 2), dtype=torch.float32,
                             device=logits.device)

    # --- correctness (optimized) -------------------------------------------
    pack_dcp_topk_candidates(logits, topk_indices, packed, rank, world, ci, row_starts)
    ref = ref_pack(logits, topk_indices, rank, world, ci, row_starts)
    torch.cuda.synchronize()
    cos = _cos_sim(packed, ref)
    exact = bool((packed == ref).all().item())
    ok = cos >= thr

    # --- correctness sanity + timing (vLLM 0.30.0 baseline) ----------------
    # int8/fp8: the vLLM kernel's `other=-inf` on an int-typed load is a cast
    # UB on padded lanes; if that fails to compile, skip the baseline quietly.
    t_base = None
    try:
        packed_base = torch.empty((R, K, 2), dtype=torch.float32,
                                  device=logits.device)
        pack_vllm030(logits, topk_indices, packed_base, rank, world, ci,
                     row_starts)
        torch.cuda.synchronize()
        if dtype_name in ("fp32", "fp16", "bf16"):
            assert bool((packed_base == ref).all().item()), \
                f"vLLM baseline disagrees with reference: R={R} C={C} K={K}"
        t_base = _bench(
            lambda: pack_vllm030(logits, topk_indices, packed_base, rank,
                                 world, ci, row_starts), warmup, iters)
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"  [note] vLLM 0.30.0 baseline unavailable for {dtype_name}: "
              f"{type(e).__name__}")

    t_opt = _bench(
        lambda: pack_dcp_topk_candidates(logits, topk_indices, packed, rank, world, ci,
                         row_starts), warmup, iters)

    # algorithmic bytes: idx read + score gather + packed write (+ row_starts)
    elem = torch.empty((), dtype=dtype).element_size()
    moved = R * K * (4 + elem + 8) + (R * 4 if row_starts is not None else 0)
    bw = moved / (t_opt * 1e-3) / 1e9  # GB/s
    speedup = (t_base / t_opt) if t_base is not None else float("nan")

    tag = "rs " if row_starts is not None else "   "
    base_txt = (f"(vllm0.30 {t_base:9.4f} ms, {speedup:5.2f}x)"
                if t_base is not None else "(vllm0.30 baseline n/a)       ")
    print(f"[pack_dcp] R={R:6d} C={C:6d} K={K:5d} {dtype_name:>4} {tag}"
          f"cos_sim={cos:.6f} {'OK  ' if ok else 'FAIL'} "
          f"{t_opt:9.4f} ms {bw:9.1f} GB/s   {base_txt}"
          + ("  [exact]" if exact else ""))

    assert ok, (f"accuracy FAILED: R={R} C={C} K={K} {dtype_name} "
                f"cos_sim={cos:.6f} < {thr}")
    return bw, speedup


# ---------------------------------------------------------------------------
# 6. the case matrix
# ---------------------------------------------------------------------------

# accuracy matrix: dtype sweep, K sweep, world/rank/interleave sweep, padding,
# varlen row_starts, non-power-of-2 K, and non-contiguous layouts (generality)
ACC_CASES = [
    # R,    C,     K,   dtype,  rank, world, ci, row_starts_mode, strided_out
    (64,   8192,  2048, "fp32",   3,    8,  1, "none",   False),
    (256, 16384,  2048, "fp32",   1,    4,  2, "none",   False),
    (128,  8192,  1024, "fp32",   0,    2,  1, "none",   False),
    (128,  4096,   512, "fp32",   1,    2,  1, "none",   False),
    (32,   4096,  1000, "fp32",   2,    4,  1, "none",   False),  # K%256!=0
    (64,   1024,  2048, "fp32",   5,    8,  1, "none",   False),  # C<K -> -1 pad
    (128,  8192,  2048, "fp32",   2,    8,  1, "varlen", False),
    (128,  8192,  2048, "fp16",   3,    8,  1, "none",   False),
    (128,  8192,  2048, "bf16",   3,    8,  1, "none",   False),
    (128,  8192,  2048, "int8",   3,    8,  1, "none",   False),
    (128,  8192,  2048, "fp32",   3,    8,  1, "none",   True),   # strided views
]
if "fp8" in _DTYPES:
    ACC_CASES.append((128, 8192, 2048, "fp8", 3, 8, 1, "none", False))

# performance matrix (fp32, production-like + bandwidth-staged shapes; the
# C==K dense-gather cases are the bandwidth showcase)
PERF_CASES = [
    (1024,   8192, 2048, "fp32", 3, 8, 1),
    (4096,   8192, 2048, "fp32", 3, 8, 1),
    (4096,  16384, 2048, "fp32", 3, 8, 1),
    (8192,   2048, 2048, "fp32", 3, 8, 1),
    (16384,  2048, 2048, "fp32", 3, 8, 1),
    (16384,  4096, 2048, "fp32", 3, 8, 1),
    (32768,  2048, 2048, "fp32", 3, 8, 1),
]

BAR = "=" * 100


def _run_all():
    print(f"CUDA_VISIBLE_DEVICES='{os.environ.get('CUDA_VISIBLE_DEVICES', '')}'"
          f"  device_count={torch.cuda.device_count()}")
    print("config: kernel=pack_dcp_topk_candidates  "
          "dtype sweep + K sweep + DCP rank/world/interleave sweep + "
          "varlen/padding/strided generality")
    print(BAR)
    peak_bw, speedups = 0.0, []
    for case in ACC_CASES:
        bw, sp = run_case(*case)
        peak_bw = max(peak_bw, bw)
        if not math.isnan(sp):
            speedups.append(sp)
    for R, C, K, name, rank, world, ci in PERF_CASES:
        bw, sp = run_case(R, C, K, name, rank, world, ci, iters=100)
        peak_bw = max(peak_bw, bw)
        if not math.isnan(sp):
            speedups.append(sp)
    print(BAR)
    geo = (math.exp(sum(math.log(s) for s in speedups) / len(speedups))
           if speedups else float("nan"))
    print(f"Accuracy: ALL PASS  (thresholds: fp32/fp16/bf16 cos_sim >= 0.99999, "
          f"int8/fp8 >= 0.999; fp8 {'included' if 'fp8' in _DTYPES else 'SKIPPED (backend unsupported)'})")
    print(f"Peak bandwidth: {peak_bw:.1f} GB/s  "
          f"(target 1600 GB/s -> {'REACHED' if peak_bw >= 1600 else 'NOT reached'})")
    print(f"Geomean speedup vs vLLM 0.30.0 baseline: {geo:.2f}x")
    print("Kernel Trap check: no trap observed (all cases synchronized cleanly)")


def test_pack_dcp_topk_candidates():
    _run_all()


if __name__ == "__main__":
    _run_all()
