// SPDX-License-Identifier: Apache-2.0
#include "../torch_utils.h"
#include "../cuda_utils.h"
#include <cub/block/block_scan.cuh>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>

namespace {
// 256 threads per CTA: the streaming path's select assumes blockDim covers
// all 256 histogram bins, and measurements show the split kernel's time is
// set by the per-CTA critical path length — halving threads/CTA doubles that
// path and cancels any residency gain (128-thread build was 0.66-1.01x).
constexpr int kThreads = 256;
constexpr unsigned long long kFullWarp = 0xffffffffffffffffULL;  // MACA warp = 64 lanes.
using Key = unsigned long long;
using Scan = cub::BlockScan<int, kThreads>;

// Per-CTA key cache ceiling: 4096 keys = 32KB dynamic shared memory, which
// stays under the 48KB default (no opt-in attribute needed) while letting
// both the C600U (128KB/SM) and the C500 (64KB/SM) host several CTAs per SM.
constexpr int kChunkCap = 4096;
static_assert(kChunkCap * 8 + 8 * 1024 <= 64 * 1024,
              "selector shared memory must fit C500's 64KB limit");

// Same unsigned lexicographic key as vLLM's CuTeDSL selector. In particular,
// preserve signed zeros and NaN bit patterns rather than using float compares.
__device__ __forceinline__ Key make_key(float score, float idv) {
  const int id = static_cast<int>(idv);
  if (id < 0) return 0;  // key==0 marks invalid candidates exactly.
  const uint32_t bits = __float_as_uint(score);
  const uint32_t ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
  return (Key(ordered) << 32) | uint32_t(~uint32_t(id));
}

__device__ __forceinline__ Key candidate_key(const float* row, int col,
                                             int64_t stride1, int64_t stride2) {
  return make_key(row[int64_t(col) * stride1], row[int64_t(col) * stride1 + stride2]);
}

// One 64-lane warp scans a 256-bin histogram (4 ascending bins per lane,
// same layout as sglang's warp64_detect) and commits the bin holding the
// rank-th largest key, the count strictly above it, the bin population, and
// whether the bin is consumed at its lower edge (which finishes the radix
// early). Exactly one lane matches; the ascending suffix-count recurrence
// can never underflow.
__device__ __forceinline__ void warp64_select_bin(
    const uint32_t* hist, uint32_t rank, int shift, Key* prefix,
    uint32_t* remaining, uint32_t* done, uint32_t* bin_out, uint32_t* above_out,
    uint32_t* eqcnt_out) {
  const uint32_t lane = threadIdx.x & 63u;
  const uint32_t base = lane * 4u;
  uint32_t local[4], lsum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    local[j] = hist[base + j];
    lsum += local[j];
  }
  uint32_t incl = lsum;
#pragma unroll
  for (int off = 1; off < 64; off <<= 1) {
    const uint32_t up = __shfl_up_sync(kFullWarp, incl, off);
    if (lane >= off) incl += up;
  }
  const uint32_t total = __shfl_sync(kFullWarp, incl, 63);
  uint32_t cge = total - (incl - lsum);  // keys in this bin or any higher bin
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t cgt = cge - local[j];
    if (cgt < rank && rank <= cge) {  // the rank-th largest key is here
      const uint32_t bin = base + j;
      *prefix |= Key(bin) << shift;
      *remaining = rank - cgt;
      *done = (rank == cge) ? 1u : 0u;
      *bin_out = bin;
      *above_out = cgt;
      *eqcnt_out = local[j];
    }
    cge = cgt;
  }
}

// ---------------------------------------------------------------- smem path
// One CTA per row; the whole row of 64-bit keys is cached in dynamic shared
// memory (n <= kChunkCap). A single 64-lane-warp shuffle scan replaces the
// per-round cub block scan, and rows with no more valid candidates than topk
// skip the radix entirely: the threshold stays zero and the compression's
// equal-key materialization emits exactly the -1 padding.
__global__ __launch_bounds__(kThreads) void stable_topk_smem_kernel(
    const float* __restrict__ input, int* __restrict__ output, int n, int k,
    int64_t s0, int64_t s1, int64_t s2, int64_t o0, int64_t o1, int vec) {
  extern __shared__ Key s_keys[];
  __shared__ uint32_t s_hist[256];
  __shared__ typename Scan::TempStorage scan;
  __shared__ Key s_prefix;
  __shared__ uint32_t s_bin, s_above, s_eqcnt, s_remaining, s_done;
  const int tid = threadIdx.x;
  const float* row = input + int64_t(blockIdx.x) * s0;
  int* out = output + int64_t(blockIdx.x) * o0;
  for (int col = tid; col < k; col += kThreads) out[int64_t(col) * o1] = -1;
  uint32_t valid = 0;
  if (vec == 2) {
    const float4* in4 = reinterpret_cast<const float4*>(row);
    const int pairs = n >> 1;
#pragma unroll 4
    for (int i = tid; i < pairs; i += kThreads) {
      const float4 p = in4[i];
      const Key ka = make_key(p.x, p.y);
      const Key kb = make_key(p.z, p.w);
      s_keys[2 * i] = ka;
      s_keys[2 * i + 1] = kb;
      valid += (ka != 0) + (kb != 0);
    }
    if ((n & 1) != 0 && tid == 0) {
      const float2 p = reinterpret_cast<const float2*>(row)[n - 1];
      const Key key = make_key(p.x, p.y);
      s_keys[n - 1] = key;
      valid += key != 0;
    }
  } else if (vec == 1) {
    const float2* in2 = reinterpret_cast<const float2*>(row);
#pragma unroll 4
    for (int i = tid; i < n; i += kThreads) {
      const float2 p = in2[i];
      const Key key = make_key(p.x, p.y);
      s_keys[i] = key;
      valid += key != 0;
    }
  } else {
    for (int i = tid; i < n; i += kThreads) {
      const Key key = candidate_key(row, i, s1, s2);
      s_keys[i] = key;
      valid += key != 0;
    }
  }
  __syncthreads();
  int valid_off, valid_total;
  Scan(scan).ExclusiveSum(int(valid), valid_off, valid_total);
  __syncthreads();
  Key threshold = 0;
  if (valid_total > k) {
    if (tid == 0) {
      s_prefix = 0;
      s_remaining = uint32_t(k);
      s_done = 0;
    }
    __syncthreads();
    // MSD radix select: each pass retains only the bucket containing the kth
    // key. Buckets above it are represented implicitly by the final threshold.
    for (int shift = 56; shift >= 0; shift -= 8) {
      for (int b = tid; b < 256; b += kThreads) s_hist[b] = 0;
      __syncthreads();
      const Key high_mask = shift == 56 ? Key(0) : (~Key(0) << (shift + 8));
      const Key cur = s_prefix;
      for (int i = tid; i < n; i += kThreads) {
        const Key key = s_keys[i];
        if ((key & high_mask) == cur)
          atomicAdd(&s_hist[uint32_t(key >> shift) & 255u], 1u);
      }
      __syncthreads();
      if (tid < 64)
        warp64_select_bin(s_hist, s_remaining, shift, &s_prefix, &s_remaining,
                          &s_done, &s_bin, &s_above, &s_eqcnt);
      __syncthreads();
      if (s_done) break;
    }
    threshold = s_prefix;
  }
  // Scan per-thread counts once, rather than synchronizing for every tile.
  // All keys above the cutoff precede the limited number of cutoff-equal keys.
  int above_count = 0, equal_count = 0;
  for (int i = tid; i < n; i += kThreads) {
    const Key key = s_keys[i];
    above_count += key > threshold;
    equal_count += key == threshold;
  }
  int above_offset, above_total;
  Scan(scan).ExclusiveSum(above_count, above_offset, above_total);
  __syncthreads();
  int equal_offset;
  Scan(scan).ExclusiveSum(equal_count, equal_offset);
  const int equal_limit = k - above_total;
  int w = above_offset;
  for (int i = tid; i < n; i += kThreads) {
    const Key key = s_keys[i];
    if (key > threshold) out[int64_t(w++) * o1] = int(~uint32_t(key));
  }
  // Equal keys encode the same ID, including -1 for the invalid key zero.
  const int equal_take = std::min(equal_count, std::max(0, equal_limit - equal_offset));
  for (int i = 0; i < equal_take; ++i)
    out[int64_t(above_total + equal_offset + i) * o1] = int(~uint32_t(threshold));
}

// -------------------------------------------------------------- split-K path
struct RowState {
  uint32_t hist[3][256];  // round-1 histogram plus two rotating buffers.
  uint32_t arrival;       // barrier counter; target rises by g each round.
  uint32_t p_counter;     // valid-key total (P <= k selects the fast path).
  uint32_t out_counter;   // output slots claimed for keys above the pivot.
  uint32_t stage_counter; // staging slots claimed for pivot-bin keys.
  uint32_t stage_arrival; // staging-completion counter; last arriver refines.
  uint32_t done;          // exit counter; the last CTA out re-zeroes the row.
};

// Every CTA of a row calls this immediately before returning. Each thread
// fences its own prior workspace reads, then tid 0 posts the exit counter;
// seeing done == g - 1 therefore proves (by program order on every CTA) that
// all other CTAs finished their final workspace accesses, so the last CTA
// can restore the launch-start state — hist[0] plus the accumulator words —
// without racing anyone. The kernel boundary then publishes the reset to the
// next launch, which is what lets the host skip the workspace memset.

// Release/acquire pair used by the split-K barrier (same contract as the
// sglang topk_decode split-K kernel: fenced counter release, volatile spin
// with a bounded-staleness watchdog atomic, acquire fence after the wait).
__device__ __forceinline__ void sk_wait_ge(uint32_t* ptr, int target, int tid) {
  if (tid == 0) {
    volatile uint32_t* v = ptr;
    int spins = 0;
#pragma unroll 1
    while (*v < uint32_t(target)) {
      if ((++spins & 1023) == 0 && atomicAdd(ptr, 0u) >= uint32_t(target)) break;
    }
    __threadfence();
  }
  __syncthreads();
}

__device__ __forceinline__ void row_reset_on_exit(RowState* st, int g, int tid) {
  __shared__ uint32_t s_i_am_last;
  __syncthreads();   // the whole CTA reaches the exit point together
  __threadfence();   // each thread's workspace reads complete before the post
  if (tid == 0)
    s_i_am_last = (atomicAdd(&st->done, 1u) == uint32_t(g - 1)) ? 1u : 0u;
  __syncthreads();
  if (s_i_am_last) {
    for (int b = tid; b < 256; b += kThreads) st->hist[0][b] = 0;
    if (tid == 0) {
      st->arrival = 0;
      st->p_counter = 0;
      st->out_counter = 0;
      st->stage_counter = 0;
      st->stage_arrival = 0;
      st->done = 0;
      __threadfence();
    }
  }
}

// g CTAs per row, each caching one chunk of keys in shared memory, so the
// input is read from DRAM exactly once. One global round fixes the top byte
// of the threshold; keys in higher buckets stream straight to the output,
// pivot-bucket keys stage to the workspace, and the last CTA to finish
// staging refines the staged subset inside the CTA (no further barriers).
__global__ __launch_bounds__(kThreads) void stable_topk_splitk_kernel(
    const float* __restrict__ input, int* __restrict__ output, int n, int k,
    int g, int chunk, int64_t s0, int64_t s1, int64_t s2, int64_t o0,
    int64_t o1, int vec, int stage_cap, RowState* __restrict__ state,
    Key* __restrict__ staging) {
  const int row = int(blockIdx.x / unsigned(g));
  const int cta = int(blockIdx.x % unsigned(g));
  const int tid = threadIdx.x;
  RowState* st = state + row;
  int* out = output + int64_t(row) * o0;
  const float* rowp = input + int64_t(row) * s0;
  const int begin = cta * chunk;
  const int cnt = min(chunk, n - begin);

  extern __shared__ __align__(16) Key s_keys[];  // uint4 staging reads
  __shared__ uint32_t s_hist[256];
  __shared__ typename Scan::TempStorage scan;
  __shared__ Key s_prefix;
  __shared__ uint32_t s_bin, s_above, s_eqcnt, s_remaining, s_done;
  __shared__ uint32_t s_valid, s_base, s_eqbase, s_last;

  // Stage 1: load the chunk as 64-bit keys. Aligned contiguous inputs read
  // two candidates per 16B float4 (the DRAM ceiling is ~1.4TB/s with 16B
  // loads vs ~0.9TB/s with 8B loads on C600U); plain-contiguous falls back
  // to one 8B float2 per candidate, strided layouts to scalar loads.
  uint32_t my_valid = 0;
  if (vec == 2) {
    const float4* in4 = reinterpret_cast<const float4*>(rowp + int64_t(begin) * s1);
    const int pairs = cnt >> 1;
#pragma unroll 4
    for (int i = tid; i < pairs; i += kThreads) {
      const float4 p = in4[i];
      const Key ka = make_key(p.x, p.y);
      const Key kb = make_key(p.z, p.w);
      s_keys[2 * i] = ka;
      s_keys[2 * i + 1] = kb;
      my_valid += (ka != 0) + (kb != 0);
    }
    if ((cnt & 1) != 0 && tid == 0) {
      const float2 p = reinterpret_cast<const float2*>(rowp + int64_t(begin) * s1)[cnt - 1];
      const Key key = make_key(p.x, p.y);
      s_keys[cnt - 1] = key;
      my_valid += key != 0;
    }
  } else if (vec == 1) {
    const float2* in2 = reinterpret_cast<const float2*>(rowp + int64_t(begin) * s1);
#pragma unroll 4
    for (int i = tid; i < cnt; i += kThreads) {
      const float2 p = in2[i];
      const Key key = make_key(p.x, p.y);
      s_keys[i] = key;
      my_valid += key != 0;
    }
  } else {
    for (int i = tid; i < cnt; i += kThreads) {
      const Key key = candidate_key(rowp, begin + i, s1, s2);
      s_keys[i] = key;
      my_valid += key != 0;
    }
  }
  __syncthreads();
  if (tid == 0) {
    s_prefix = 0;
    s_remaining = uint32_t(k);
    s_done = 0;
  }
  {
    uint32_t v = my_valid;
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down_sync(kFullWarp, v, off);
    if ((tid & 63) == 0 && v > 0) atomicAdd(&st->p_counter, v);
  }
  for (int b = tid; b < 256; b += kThreads) s_hist[b] = 0;
  __syncthreads();

  // Round 1: top-byte histogram, merged into the per-row workspace.
  for (int i = tid; i < cnt; i += kThreads)
    atomicAdd(&s_hist[uint32_t(s_keys[i] >> 56)], 1u);
  __syncthreads();
  for (int b = tid; b < 256; b += kThreads)
    if (s_hist[b] > 0) atomicAdd(&st->hist[0][b], s_hist[b]);
  if (cta == 0) {  // pre-zero the refinement buffers used by later rounds
    for (int b = tid; b < 256; b += kThreads) {
      st->hist[1][b] = 0;
      st->hist[2][b] = 0;
    }
  }
  __syncthreads();  // every CTA's p_counter release precedes the arrival
  if (tid == 0) {
    __threadfence();
    atomicAdd(&st->arrival, 1u);
  }
  sk_wait_ge(&st->arrival, g, tid);

  if (tid == 0) s_valid = uint32_t(atomicAdd(&st->p_counter, 0u));
  if (tid < 64)
    warp64_select_bin(st->hist[0], s_remaining, 56, &s_prefix, &s_remaining,
                      &s_done, &s_bin, &s_above, &s_eqcnt);
  __syncthreads();
  const uint32_t P = s_valid;
  const uint32_t above = s_above;

  if (P <= uint32_t(k)) {
    // Fast path: every valid candidate fits, so the threshold is zero and
    // CTA 0 pads [P, k) with -1 while the rest stream their valid IDs out.
    int v_off, v_tot;
    Scan(scan).ExclusiveSum(int(my_valid), v_off, v_tot);
    __syncthreads();
    if (tid == 0) s_base = uint32_t(atomicAdd(&st->out_counter, uint32_t(v_tot)));
    __syncthreads();
    int w = v_off;
    for (int i = tid; i < cnt; i += kThreads) {
      const Key key = s_keys[i];
      if (key != 0) out[int64_t(s_base + w++) * o1] = int(~uint32_t(key));
    }
    if (cta == 0)
      for (int col = int(P) + tid; col < k; col += kThreads)
        out[int64_t(col) * o1] = -1;
    row_reset_on_exit(st, g, tid);
    return;
  }

  Key* stage_row = staging + int64_t(row) * stage_cap;
  // Adaptive radix depth: keep running global barrier rounds only until the
  // pivot bin is sharp enough to stage. Realistic score distributions
  // concentrate the byte-7 bin brutally (randn scores in [1,2) all share top
  // byte 0xBF — about n/3.5 keys per row), and one byte-6 round collapses it
  // ~64x. Staging such a bin would instead hand the single-CTA refiner
  // thousands of keys to scan once per round.
  const uint32_t eq_stage = std::min(uint32_t(stage_cap), 2048u);
  uint32_t above_total = above;  // keys with a prefix strictly above s_prefix
  int depth = 56;                // radix depth of the last completed round
  int arrival_target = g;        // round 1 consumed g arrivals
  int buf = 1;                   // 3-cycle scratch histogram
  for (int s = 48; s >= 0; s -= 8) {
    if (s_done || s_eqcnt <= eq_stage) break;
    const Key high_mask = ~Key(0) << (s + 8);
    const Key cur = s_prefix;
    for (int b = tid; b < 256; b += kThreads) s_hist[b] = 0;
    __syncthreads();
    for (int i = tid; i < cnt; i += kThreads) {
      const Key key = s_keys[i];
      if ((key & high_mask) == cur)
        atomicAdd(&s_hist[uint32_t(key >> s) & 255u], 1u);
    }
    __syncthreads();
    for (int b = tid; b < 256; b += kThreads)
      if (s_hist[b] > 0) atomicAdd(&st->hist[buf][b], s_hist[b]);
    // 3-cycle the buffers (1 -> 2 -> 0 -> ...): the zero target was last
    // scanned two rounds ago, so two barriers separate the zero from any
    // lagging reader's scan. A 1<->2 cycle would race round r's zero with
    // round r-1's post-barrier scan of the same buffer.
    const int next_buf = buf == 2 ? 0 : buf + 1;
    if (cta == 0) {  // zero the buffer two rounds ahead of any reader
      for (int b = tid; b < 256; b += kThreads) st->hist[next_buf][b] = 0;
    }
    if (tid == 0) {
      __threadfence();
      atomicAdd(&st->arrival, 1u);
    }
    arrival_target += g;
    sk_wait_ge(&st->arrival, arrival_target, tid);
    if (tid < 64)
      warp64_select_bin(st->hist[buf], s_remaining, s, &s_prefix, &s_remaining,
                        &s_done, &s_bin, &s_above, &s_eqcnt);
    __syncthreads();
    above_total += s_above;  // the select reports the within-bin part only
    buf = next_buf;
    depth = s;
  }
  if (!s_done && s_eqcnt <= eq_stage) {
    // Staging sweep at the current radix depth: keys with a strictly greater
    // prefix claim output slots directly; pivot-prefix keys stage for the
    // refiner, which the last CTA to finish staging becomes.
    const Key cur = s_prefix;
    const int dep = depth;
    // Count sweep reads the key buffer as uint4 pairs (one 16B load per two
    // keys; measured -1.4us per 512-CTA grid on this part vs 8B loads — wider
    // loads pay off on these streaming passes but not on the atomic-bound
    // histogram). Thread 0 also folds in the odd tail key so every key is
    // counted exactly once before the scans.
    const uint4* k4 = reinterpret_cast<const uint4*>(s_keys);
    const int spairs = cnt >> 1;
    const Key sthr = cur >> dep;
    int gt_count = 0, eq_count = 0;
    for (int j = tid; j < spairs; j += kThreads) {
      const uint4 v = k4[j];
      const Key ka = (Key(v.y) << 32) | v.x;
      const Key kb = (Key(v.w) << 32) | v.z;
      gt_count += ((ka >> dep) > sthr) + ((kb >> dep) > sthr);
      eq_count += ((ka >> dep) == sthr) + ((kb >> dep) == sthr);
    }
    if ((cnt & 1) != 0 && tid == 0) {
      const Key pk = s_keys[cnt - 1] >> dep;
      gt_count += pk > sthr;
      eq_count += pk == sthr;
    }
    int gt_off, gt_tot;
    Scan(scan).ExclusiveSum(gt_count, gt_off, gt_tot);
    __syncthreads();
    int eq_off, eq_tot;
    Scan(scan).ExclusiveSum(eq_count, eq_off, eq_tot);
    __syncthreads();
    if (tid == 0) {
      s_base = gt_tot > 0 ? uint32_t(atomicAdd(&st->out_counter, uint32_t(gt_tot))) : 0;
      s_eqbase = eq_tot > 0 ? uint32_t(atomicAdd(&st->stage_counter, uint32_t(eq_tot))) : 0;
    }
    __syncthreads();
    // One fused sweep classifies and writes both streams: each key is read
    // from shared memory once instead of once per stream. Per-stream write
    // order (ascending i within a thread, ExclusiveSum offsets across
    // threads) is identical to the two-sweep form, so the output is
    // bitwise unchanged.
    int wgt = gt_off, weq = eq_off;
    for (int j = tid; j < spairs; j += kThreads) {
      const uint4 v = k4[j];
      const Key ka = (Key(v.y) << 32) | v.x;
      const Key kb = (Key(v.w) << 32) | v.z;
      const Key pa = ka >> dep;   // full-width: dep can descend below 32
      const Key pb = kb >> dep;
      if (pa > sthr) {
        out[int64_t(s_base + wgt) * o1] = int(~uint32_t(ka));
        ++wgt;
      } else if (pa == sthr) {
        stage_row[s_eqbase + weq] = ka;
        ++weq;
      }
      if (pb > sthr) {
        out[int64_t(s_base + wgt) * o1] = int(~uint32_t(kb));
        ++wgt;
      } else if (pb == sthr) {
        stage_row[s_eqbase + weq] = kb;
        ++weq;
      }
    }
    if ((cnt & 1) != 0 && tid == 0) {
      const Key key = s_keys[cnt - 1];
      const Key pk = key >> dep;
      if (pk > sthr) {
        out[int64_t(s_base + wgt) * o1] = int(~uint32_t(key));
        ++wgt;
      } else if (pk == sthr) {
        stage_row[s_eqbase + weq] = key;
        ++weq;
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_last = uint32_t(atomicAdd(&st->stage_arrival, 1u));
    }
    __syncthreads();
    if (s_last != uint32_t(g - 1)) {
      row_reset_on_exit(st, g, tid);
      return;
    }
    __threadfence();  // acquire: the staged keys are now stable

    // Refiner: MSD radix over the staged subset (streamed from the workspace;
    // it is L2-resident and at most eq_stage keys). s_prefix / s_remaining /
    // s_done carry over from the last global round.
    const uint32_t staged = s_eqcnt;
    for (int shift = depth - 8; shift >= 0; shift -= 8) {
      if (s_done) break;
      for (int b = tid; b < 256; b += kThreads) s_hist[b] = 0;
      __syncthreads();
      const Key high_mask = ~Key(0) << (shift + 8);
      const Key cur2 = s_prefix;
      for (int i = tid; i < int(staged); i += kThreads) {
        const Key key = stage_row[i];
        if ((key & high_mask) == cur2)
          atomicAdd(&s_hist[uint32_t(key >> shift) & 255u], 1u);
      }
      __syncthreads();
      if (tid < 64)
        warp64_select_bin(s_hist, s_remaining, shift, &s_prefix, &s_remaining,
                          &s_done, &s_bin, &s_above, &s_eqcnt);
      __syncthreads();
    }
    const Key thr = s_prefix;
    // count(key >= thr) == k - above_total, so the staged writes below plus
    // the equal-key materialization cover the output exactly.
    int a_count = 0;
    for (int i = tid; i < int(staged); i += kThreads) a_count += stage_row[i] > thr;
    int a_off, a_tot;
    Scan(scan).ExclusiveSum(a_count, a_off, a_tot);
    __syncthreads();
    int w2 = a_off;
    for (int i = tid; i < int(staged); i += kThreads) {
      const Key key = stage_row[i];
      if (key > thr) out[int64_t(above_total + w2++) * o1] = int(~uint32_t(key));
    }
    const int eq_need = std::max(0, k - int(above_total) - a_tot);
    for (int i = tid; i < eq_need; i += kThreads)
      out[int64_t(above_total + a_tot + i) * o1] = int(~uint32_t(thr));
    row_reset_on_exit(st, g, tid);
    return;
  }

  // The radix finished on a bin edge (s_done) or exhausted its depth with a
  // bin still too large to stage (bitwise-identical keys): compact against
  // the final threshold — each CTA claims its share of the strictly-greater
  // slots, then CTA 0 materializes the equal-key tail.
  const Key thr = s_prefix;
  int a_count = 0;
  for (int i = tid; i < cnt; i += kThreads) a_count += s_keys[i] > thr;
  int a_off, a_tot;
  Scan(scan).ExclusiveSum(a_count, a_off, a_tot);
  __syncthreads();
  if (tid == 0) s_base = uint32_t(atomicAdd(&st->out_counter, uint32_t(a_tot)));
  __syncthreads();
  int w = a_off;
  for (int i = tid; i < cnt; i += kThreads) {
    const Key key = s_keys[i];
    if (key > thr) out[int64_t(s_base + w++) * o1] = int(~uint32_t(key));
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    atomicAdd(&st->arrival, 1u);
  }
  arrival_target += g;
  sk_wait_ge(&st->arrival, arrival_target, tid);
  if (cta == 0) {
    const uint32_t total_above = uint32_t(atomicAdd(&st->out_counter, 0u));
    for (int i = tid; i < k - int(total_above); i += kThreads)
      out[int64_t(total_above + i) * o1] = int(~uint32_t(thr));
  }
  row_reset_on_exit(st, g, tid);
}

// ------------------------------------------------------------- streaming path
// One CTA per row, from the original implementation. With Items > 0 the whole
// row lives in per-thread registers across all radix passes — no shared or
// global round trip for keys — which beats both shared-memory caching and
// split-K in the mid-size regime (see the dispatch thresholds in the host
// wrapper). Items == 0 keeps the original gmem-streaming fallback for rows
// too long to cache anywhere; it re-reads the row each pass.
// The (kThreads, 2) bound pins two resident CTAs per SM: at Items=32 the
// 64 key registers sit near the 128-register edge, and one extra live value
// from the valid-count fast path is enough to fall off the cliff and halve
// occupancy (measured +21% at (128, 8192, 1024) without the bound).
template <int Items>
__global__ __launch_bounds__(kThreads, 2) void stable_topk_stream_kernel(
    const float* input, int* output, int n, int k, int64_t s0, int64_t s1,
    int64_t s2, int64_t o0, int64_t o1) {
  __shared__ int histogram[256];
  __shared__ typename Scan::TempStorage scan;
  __shared__ Key prefix;
  __shared__ int remaining, finished;
  const int tid = threadIdx.x;
  const float* row = input + int64_t(blockIdx.x) * s0;
  int* out = output + int64_t(blockIdx.x) * o0;
  Key keys[Items > 0 ? Items : 1];
  // The valid-count fast path below is instantiated only for Items <= 16:
  // every measured beneficiary (few_valid / all_invalid sweeps) dispatches
  // to those sizes, while at Items = 32 the scan's live values push the
  // kernel past the 128-register budget pinned by launch_bounds and the
  // spills cost more than the path can ever save there.
  constexpr bool kFastPath = Items > 0 && Items <= 16;
  [[maybe_unused]] int valid_count = 0;
  if constexpr (kFastPath) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      int col = tid + i * kThreads;
      keys[i] = col < n ? candidate_key(row, col, s1, s2) : 0;
      valid_count += keys[i] != 0;
    }
  } else if constexpr (Items > 0) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      int col = tid + i * kThreads;
      keys[i] = col < n ? candidate_key(row, col, s1, s2) : 0;
    }
  }
  for (int64_t col = tid; col < k; col += kThreads) out[col * o1] = -1;
  if (tid == 0) {
    prefix = 0;
    remaining = min(k, n);
    finished = 0;
  }
  __syncthreads();
  const int rounds = Items > 0 ? Items : (n + kThreads - 1) / kThreads;
  // Rows with no more valid candidates than topk skip the radix entirely:
  // threshold 0 streams every valid key in ascending column order and the
  // equal-key materialization pads the rest with -1 — the same fast path the
  // smem kernel uses. One block scan pays for itself whenever it triggers.
  if constexpr (kFastPath) {
    int valid_off, valid_total;
    Scan(scan).ExclusiveSum(valid_count, valid_off, valid_total);
    __syncthreads();
    if (tid == 0 && valid_total <= k) finished = 1;
    __syncthreads();
  }
  if (!finished) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    histogram[tid] = 0;
    __syncthreads();
    const Key high_mask = shift == 56 ? 0 : (~Key(0) << (shift + 8));
    const Key current = prefix;
    for (int i = 0; i < rounds; ++i) {
      int col = tid + i * kThreads;
      Key key;
      if constexpr (Items > 0) key = keys[i];
      else key = col < n ? candidate_key(row, col, s1, s2) : 0;
      if (col < n && (key & high_mask) == current)
        atomicAdd(histogram + ((key >> shift) & 255), 1);
    }
    __syncthreads();
    const int count = histogram[255 - tid];
    int before;
    Scan(scan).ExclusiveSum(count, before);
    const int rank = remaining;
    const bool owns = before < rank && rank <= before + count;
    __syncthreads();
    if (owns) {
      prefix = current | (Key(255 - tid) << shift);
      remaining = rank - before;
      finished = rank == before + count;
    }
    __syncthreads();
    if (finished) break;
  }
  }  // !finished
  const Key threshold = prefix;
  int above_count = 0, equal_count = 0;
  for (int i = 0; i < rounds; ++i) {
    const int col = tid + i * kThreads;
    Key key;
    if constexpr (Items > 0) key = keys[i];
    else key = col < n ? candidate_key(row, col, s1, s2) : 0;
    above_count += col < n && key > threshold;
    equal_count += col < n && key == threshold;
  }
  int above_offset, above_total;
  Scan(scan).ExclusiveSum(above_count, above_offset, above_total);
  __syncthreads();
  int equal_offset;
  Scan(scan).ExclusiveSum(equal_count, equal_offset);
  const int equal_limit = k - above_total;
  for (int i = 0; i < rounds; ++i) {
    const int col = tid + i * kThreads;
    Key key;
    if constexpr (Items > 0) key = keys[i];
    else key = col < n ? candidate_key(row, col, s1, s2) : 0;
    if (col < n && key > threshold)
      out[int64_t(above_offset++) * o1] = int(~uint32_t(key));
  }
  const int equal_take = std::min(equal_count, std::max(0, equal_limit - equal_offset));
  for (int i = 0; i < equal_take; ++i)
    out[int64_t(above_total + equal_offset + i) * o1] = int(~uint32_t(threshold));
}

// One persistent zeroed split workspace per device. The split kernel's last
// CTA per row re-zeroes its RowState on exit, so a reused buffer needs no
// memset launch — the ~8µs memset node drops out of graph capture/replay.
// Ownership follows the cuBLAS-workspace contract: the buffer belongs to the
// stream that most recently launched with it, handed off through a recorded
// event; concurrent use from different streams or graphs needs the caller's
// external ordering.
struct DevWs {
  void* ptr = nullptr;
  size_t bytes = 0;
  cudaEvent_t done = nullptr;
  cudaStream_t owner = nullptr;
  bool used = false;
};
std::mutex s_ws_mu;
std::map<int, DevWs> s_ws;
}  // namespace

torch::stable::Tensor stable_topk_from_gathered_candidates(
    torch::stable::Tensor gathered, int64_t topk,
    std::optional<torch::stable::Tensor> out) {
  STD_TORCH_CHECK(gathered.is_cuda() && gathered.dim() == 3 && gathered.size(2) == 2,
              "gathered must be a CUDA tensor of shape [rows, candidates, 2]");
  STD_TORCH_CHECK(gathered.scalar_type() == torch::headeronly::ScalarType::Float,
              "gathered must have dtype float32 (packed scores and token IDs)");
  STD_TORCH_CHECK(topk >= 0 && topk <= std::numeric_limits<int>::max(),
              "topk must be a nonnegative int32 value");
  STD_TORCH_CHECK(gathered.size(0) <= std::numeric_limits<int>::max() &&
              gathered.size(1) <= std::numeric_limits<int>::max() - kThreads,
              "rows and candidate count exceed supported launch bounds");
  const torch::stable::accelerator::DeviceGuard guard(gathered.get_device_index());
  const std::array<int64_t, 2> result_shape{gathered.size(0), topk};
  auto result = out.has_value() ? *out : torch::stable::empty(
      result_shape, torch::headeronly::ScalarType::Int, std::nullopt,
      torch::stable::Device(torch::headeronly::DeviceType::CUDA, gathered.get_device_index()));
  STD_TORCH_CHECK(result.device() == gathered.device() && result.scalar_type() == torch::headeronly::ScalarType::Int &&
              result.dim() == 2 && result.size(0) == gathered.size(0) &&
              result.size(1) == topk, "out must be int32 [rows, topk] on gathered's device");
  STD_TORCH_CHECK(result.stride(1) > 0 && (result.size(0) <= 1 ||
              result.stride(0) >= topk * result.stride(1)),
              "out must have nonoverlapping rows and a positive column stride");
  STD_TORCH_CHECK((reinterpret_cast<uintptr_t>(result.data_ptr()) -
        uint64_t(result.storage_offset()) * result.element_size()) !=
        (reinterpret_cast<uintptr_t>(gathered.data_ptr()) -
        uint64_t(gathered.storage_offset()) * gathered.element_size()),
              "out must not share storage with gathered");
  const int64_t rows64 = gathered.size(0);
  if (rows64 == 0 || topk == 0) return result;
  const int n = int(gathered.size(1));
  if (n == 0) {
    torch::stable::fill_(result, -1);
    return result;
  }
  const int k = int(topk);
  const int64_t s0 = gathered.stride(0), s1 = gathered.stride(1),
                s2 = gathered.stride(2);
  const int64_t o0 = result.stride(0), o1 = result.stride(1);
  // Vector width: 16B float4 (two candidates per load) when the base pointer
  // and the row stride keep every row 16B-aligned — the DRAM ceiling is
  // ~1.4TB/s with 16B loads vs ~0.9TB/s with 8B loads on C600U. Plain
  // contiguous falls back to one 8B float2 per candidate; strided or
  // transpose layouts use scalar loads.
  const uintptr_t base = reinterpret_cast<uintptr_t>(gathered.const_data_ptr<float>());
  int vec = 0;
  if (s1 == 2 && s2 == 1 && s0 % 2 == 0 && (base & 7) == 0) {
    vec = 1;
    if (s0 % 4 == 0 && (base & 15) == 0) vec = 2;
  }
  const cudaStream_t stream = ::get_current_cuda_stream();

  const int dev = gathered.get_device();
  int num_sms = 0, optin = 0, smem_per_sm = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  // 32KB dynamic + ~3KB static fits the 48KB default (no opt-in needed) and
  // leaves room for >=2 resident CTAs on both C600U and C500 SMs.
  int chunk_cap = std::min({kChunkCap,
                             std::max(1024, (optin - 8192) / 8),
                             std::max(1024, (smem_per_sm / 2 - 4096) / 8)});
  static const bool debug = [] {
    const char* e = std::getenv("DCP_TOPK_DEBUG");
    return e && e[0] && e[0] != '0';
  }();

  auto launch_stream = [&] {
    stable_topk_stream_kernel<0><<<unsigned(rows64), kThreads, 0, stream>>>(
        gathered.const_data_ptr<float>(), result.mutable_data_ptr<int>(), n, k, s0, s1, s2, o0, o1);
  };

  // Register-resident regime: with the whole row in per-thread registers the
  // radix passes touch no memory for keys at all, which A/B sweeps showed
  // beating the smem path for every batch size from n=513 through 4096 and
  // beating split-K for n up to 8192 once rows alone fill two CTAs per SM
  // (below that, split-K's extra parallelism wins; through n=512 the smem
  // path's P<=k fast path and float4 loads win).
  if (n > 512 && (n <= 4096 || (n <= 8192 && rows64 >= 2 * int64_t(num_sms)))) {
    if (debug) {
      auto reg_info = [](const char* tag, auto kern) {
        cudaFuncAttributes fa{};
        CUDA_CHECK(cudaFuncGetAttributes(&fa, kern));
        int occ = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, kern, kThreads, 0));
        std::fprintf(stderr, "[dcp_topk] path=reg %s regs=%d local=%dB occ/sm=%d\n",
                     tag, fa.numRegs, int(fa.localSizeBytes), occ);
      };
      reg_info("items4", stable_topk_stream_kernel<4>);
      reg_info("items8", stable_topk_stream_kernel<8>);
      reg_info("items16", stable_topk_stream_kernel<16>);
      reg_info("items32", stable_topk_stream_kernel<32>);
    }
    if (n <= 1024)
      stable_topk_stream_kernel<4><<<unsigned(rows64), kThreads, 0, stream>>>(
          gathered.const_data_ptr<float>(), result.mutable_data_ptr<int>(), n, k, s0, s1, s2, o0, o1);
    else if (n <= 2048)
      stable_topk_stream_kernel<8><<<unsigned(rows64), kThreads, 0, stream>>>(
          gathered.const_data_ptr<float>(), result.mutable_data_ptr<int>(), n, k, s0, s1, s2, o0, o1);
    else if (n <= 4096)
      stable_topk_stream_kernel<16><<<unsigned(rows64), kThreads, 0, stream>>>(
          gathered.const_data_ptr<float>(), result.mutable_data_ptr<int>(), n, k, s0, s1, s2, o0, o1);
    else
      stable_topk_stream_kernel<32><<<unsigned(rows64), kThreads, 0, stream>>>(
          gathered.const_data_ptr<float>(), result.mutable_data_ptr<int>(), n, k, s0, s1, s2, o0, o1);
    CUDA_CHECK(cudaGetLastError());
    return result;
  }

  if (n <= chunk_cap) {
    stable_topk_smem_kernel<<<unsigned(rows64), kThreads, n * 8, stream>>>(
        gathered.const_data_ptr<float>(), result.mutable_data_ptr<int>(), n, k, s0, s1, s2,
        o0, o1, vec);
    CUDA_CHECK(cudaGetLastError());
    return result;
  }

  int blocks_per_sm = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, stable_topk_splitk_kernel, kThreads, chunk_cap * 8));
  const int cap = std::max(1, blocks_per_sm) * num_sms;
  const bool too_long = (n + chunk_cap - 1) / chunk_cap > cap;
  if (too_long) {
    launch_stream();
    CUDA_CHECK(cudaGetLastError());
    return result;
  }
  // Split geometry: the phase probe measured g=16/chunk=2048 about 28% faster
  // than g=8/4096 at (32,32768) and g=4 (one 64KB-smem CTA per SM) far worse,
  // so split chunks cap at 2048 keys. Aim for ~4 waves of CTAs, keep chunks
  // >=1K and even (float4 loads need 16B-aligned chunk starts), and never let
  // one row's barrier exceed residency.
  const int split_cap = std::min(chunk_cap, 2048);
  const int g_bw = std::max(1, (4 * num_sms + int(rows64) - 1) / int(rows64));
  int chunk = std::clamp((n + g_bw - 1) / g_bw, 1024, split_cap) & ~1;
  int g = (n + chunk - 1) / chunk;
  if (g > cap) {
    chunk = chunk_cap & ~1;
    g = (n + chunk - 1) / chunk;
  }
  if (rows64 * g > (int64_t(1) << 31) - 1) {
    launch_stream();
    CUDA_CHECK(cudaGetLastError());
    return result;
  }
  // Staging budget: 8K keys per row capped by a 128MB workspace; rows whose
  // pivot bucket cannot fit fall back to the barrier-round refinement.
  const int stage_cap = int(std::min<int64_t>({n, 8192, (int64_t(16) << 20) / std::max<int64_t>(1, rows64)}));
  auto staging = torch::stable::empty(
      std::array<int64_t, 1>{rows64 * int64_t(stage_cap) * int64_t(sizeof(Key))},
      torch::headeronly::ScalarType::Byte, std::nullopt,
      torch::stable::Device(torch::headeronly::DeviceType::CUDA, gathered.get_device_index()));
  // Workspace: prefer the persistent per-device buffer (no memset launch).
  // Reuse on the owning stream is safe in stream order; a handoff requires
  // the recorded event to have completed; growing must also prove the old
  // buffer idle before cudaFree (no reliance on an implicit device sync).
  const size_t ws_bytes = size_t(rows64) * sizeof(RowState);
  void* ws_ptr = nullptr;
  torch::stable::Tensor ws;
  {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    std::lock_guard<std::mutex> guard(s_ws_mu);
    DevWs& w = s_ws[dev];
    const bool same_stream = w.used && w.owner == stream;
    bool ev_done = true;
    if (w.used && w.done != nullptr) {
      const cudaError_t q = cudaEventQuery(w.done);
      if (q == cudaErrorNotReady) (void)cudaGetLastError();
      ev_done = (q == cudaSuccess);
    }
    if (w.ptr != nullptr && w.bytes >= ws_bytes && (!w.used || same_stream || ev_done)) {
      w.owner = stream;
      w.used = true;
      ws_ptr = w.ptr;
    } else if (cap_status != cudaStreamCaptureStatusActive &&
               (!w.used || ev_done) && ws_bytes <= (size_t(64) << 20)) {
      if (w.ptr != nullptr) {
        CUDA_CHECK(cudaFree(w.ptr));
        if (w.done != nullptr) CUDA_CHECK(cudaEventDestroy(w.done));
      }
      CUDA_CHECK(cudaMalloc(&w.ptr, ws_bytes));
      CUDA_CHECK(cudaMemsetAsync(w.ptr, 0, ws_bytes, stream));
      CUDA_CHECK(cudaEventCreate(&w.done));
      w.bytes = ws_bytes;
      w.owner = stream;
      w.used = true;
      ws_ptr = w.ptr;
    }
  }
  if (ws_ptr == nullptr) {
    // Capture without a warmed buffer, a busy handoff, or an oversized ask:
    // a private tensor plus an in-stream memset stays correct in every mode.
    const std::array<int64_t, 1> ws_shape{int64_t(ws_bytes)};
    ws = torch::stable::empty(
        ws_shape, torch::headeronly::ScalarType::Byte, std::nullopt,
        torch::stable::Device(torch::headeronly::DeviceType::CUDA, gathered.get_device_index()));
    CUDA_CHECK(cudaMemsetAsync(ws.data_ptr(), 0, ws_bytes, stream));
    ws_ptr = ws.data_ptr();
  }
  if (debug) {
    cudaFuncAttributes fa{};
    CUDA_CHECK(cudaFuncGetAttributes(&fa, stable_topk_smem_kernel));
    cudaFuncAttributes fb{};
    CUDA_CHECK(cudaFuncGetAttributes(&fb, stable_topk_splitk_kernel));
    int resident = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, stable_topk_splitk_kernel, kThreads, chunk * 8));
    std::fprintf(stderr,
                 "[dcp_topk] rows=%d n=%d k=%d sms=%d optin=%d smem/sm=%d "
                 "chunk_cap=%d blocks/sm=%d g=%d chunk=%d stage_cap=%d vec=%d "
                 "resident/sm=%d ws=%s regs(smem=%d splitk=%d)\n",
                 int(rows64), n, k, num_sms, optin, smem_per_sm, chunk_cap,
                 blocks_per_sm, g, chunk, stage_cap, vec, resident,
                 ws.defined() ? "private" : "persist", fa.numRegs, fb.numRegs);
  }
  stable_topk_splitk_kernel<<<unsigned(rows64 * g), kThreads, chunk * 8, stream>>>(
      gathered.const_data_ptr<float>(), result.mutable_data_ptr<int>(), n, k, g, chunk, s0,
      s1, s2, o0, o1, vec, stage_cap,
      reinterpret_cast<RowState*>(ws_ptr),
      reinterpret_cast<Key*>(staging.data_ptr()));
  CUDA_CHECK(cudaGetLastError());
  if (!ws.defined()) {  // publish completion for a later cross-stream handoff
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    if (cap_status == cudaStreamCaptureStatusNone) {
      std::lock_guard<std::mutex> guard(s_ws_mu);
      const auto it = s_ws.find(dev);
      if (it != s_ws.end() && it->second.ptr == ws_ptr)
        CUDA_CHECK(cudaEventRecord(it->second.done, stream));
    }
  }
  return result;
}
