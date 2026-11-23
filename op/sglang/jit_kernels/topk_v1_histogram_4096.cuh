// Two histogram configurations for MetaX C500/C280:
//   1024 threads / 4096 bins / 4 float4 per thread (capacity 16384),
//    256 threads / 2048 bins / 4 float4 per thread (capacity 4096).
// Adapted from mcoplib/op/vllm/topk_histogram_4096.cuh, rewritten for
// warp_size = 64 (MACA) instead of 32 (NVIDIA).
//
// Single HBM pass: each thread loads its share of the row into registers,
// builds a (1 << HistBits)-bin coarse histogram in shared memory, scans it to
// find the threshold bin, then scatters from registers -- no second HBM read.
// Tie-breaking runs a 4-round FP32 radix on the threshold bin's candidates
// (also register/staged, no HBM re-read).
//
// Capacity: BlockSize * kVecsPerThread * 4 = 16384 (1024-thread tier) or
// 4096 (256-thread tier). Caller must fall back to the 2-pass radix path for
// longer rows.

#ifndef TOPK_V1_HISTOGRAM_4096_CUH_
#define TOPK_V1_HISTOGRAM_4096_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace topk_v1_hist4096 {

// C500 / C280 has warp_size = 64.
constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kWarpSize = 64;
constexpr uint32_t RADIX = 256;
// 4 float4/thread = 16 floats/thread. kMaxLen = 4*4*1024 = 16384.
// Larger kVecsPerThread (8, 16) causes RF spills on C280 (64 regs/thread
// at 1024 threads = 1 block/SM; going higher spills to local mem, killing
// perf in tests: bs=4096 seq=16384 dropped from 410 to 125 GB/s at
// kVecsPerThread=16). Keep at 4; longer rows use the 2-pass radix path.
constexpr uint32_t kVecsPerThread = 4;
constexpr uint32_t kMaxLen = kVecsPerThread * 4 * kBlockSize;  // 16384

struct alignas(16) MatchBin {
  uint32_t bin, above_count, equal_count;
};
struct alignas(8) Tie {
  uint32_t idx;
  float score;
};

template <uint32_t TopK, uint32_t BlockSize = kBlockSize, uint32_t HistBits = 12>
struct SmemT {
  static constexpr uint32_t kNumWarps = BlockSize / kWarpSize;
  static constexpr uint32_t HIST_BINS = 1u << HistBits;
  alignas(128) uint32_t counter_gt;
  alignas(128) uint32_t counter_eq;
  MatchBin match;
  uint32_t warp_sum[kNumWarps];
  uint32_t scan_buf[BlockSize];  // prefix-scan scratch, one entry per thread
  union {
    uint32_t histogram[HIST_BINS];
    Tie tie_buffer[TopK > 1024 ? TopK : 1024];
  };
};

__device__ __forceinline__ uint32_t convert_to_uint32_v2(float x) {
  uint32_t bits = __float_as_uint(x);
  const uint32_t magnitude = bits & 0x7FFFFFFFu;
  if (magnitude > 0x7F800000u) return 0xFFFFFFFFu;  // All NaNs rank first.
  if (magnitude == 0) bits = 0;  // Signed zeros are equal.
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exact bounded-memory fallback for a dense coarse bin. Scan all candidates
// instead of truncating them; integer keys preserve FP32 subnormals under FTZ.
template <uint32_t TopK, uint32_t BlockSize = kBlockSize>
__device__ void exact_radix_topk(const float* scores, int32_t* output,
                                uint32_t length, void* scratch) {
  constexpr uint32_t kBlockSize = BlockSize;
  struct Scratch {
    uint32_t histogram[2][RADIX + 1];
    uint32_t threshold, above, greater_count, equal_count;
  };
  auto* s = static_cast<Scratch*>(scratch);
  const uint32_t tx = threadIdx.x;
  uint32_t prefix = 0, mask = 0, remain = TopK;

#pragma unroll
  for (int round = 0; round < 4; ++round) {
    const uint32_t shift = 24 - round * 8;
    if (tx < RADIX) s->histogram[0][tx] = 0;
    if (tx == 0) s->histogram[0][RADIX] = 0;  // sentinel bin
    __syncthreads();
    for (uint32_t idx = tx; idx < length; idx += kBlockSize) {
      const uint32_t key = convert_to_uint32_v2(scores[idx]);
      if ((key & mask) == prefix) {
        atomicAdd(&s->histogram[0][(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const uint32_t offset = 1u << step;
      if (tx < RADIX) {
        const uint32_t next = tx + offset;
        s->histogram[(step + 1) & 1][tx] =
            s->histogram[step & 1][tx] +
            (next < RADIX ? s->histogram[step & 1][next] : 0u);
      }
      __syncthreads();
    }
    if (tx < RADIX && s->histogram[0][tx] >= remain &&
        s->histogram[0][tx + 1] < remain) {
      s->threshold = tx;
      s->above = s->histogram[0][tx + 1];
    }
    __syncthreads();
    prefix |= s->threshold << shift;
    mask |= 255u << shift;
    remain -= s->above;
    // Every thread must read the shared threshold before the next iteration.
    __syncthreads();
  }

  if (tx == 0) s->greater_count = s->equal_count = 0;
  __syncthreads();
  const uint32_t num_above = TopK - remain;
  for (uint32_t idx = tx; idx < length; idx += kBlockSize) {
    const uint32_t key = convert_to_uint32_v2(scores[idx]);
    if (key > prefix) {
      output[atomicAdd(&s->greater_count, 1u)] = static_cast<int32_t>(idx);
    } else if (key == prefix) {
      const uint32_t pos = atomicAdd(&s->equal_count, 1u);
      if (pos < remain) output[num_above + pos] = static_cast<int32_t>(idx);
    }
  }
  __syncthreads();
}

// kBits-wide bin from the FP16 sign-magnitude key (ascending: high values ->
// high bins). FP16's 5-bit exponent + 10-bit mantissa gives finer binning
// (5 exp + kBits-5 mantissa) than the FP32 high bits (8 exp + kBits-8 mantissa)
// -- fewer candidates land in the threshold bin, so tie-breaking is cheaper.
template <uint32_t kBits>
__device__ __forceinline__ uint32_t extract_coarse_bin_N(float x) {
  const uint32_t raw = __float_as_uint(x);
  if ((raw & 0x7FFFFFFFu) > 0x7F800000u) return (1u << kBits) - 1;
  if ((raw & 0x7FFFFFFFu) == 0) x = 0.0f;
  __half h = __float2half_rn(x);
  uint16_t bits = __half_as_ushort(h);
  uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits)
                                 : static_cast<uint16_t>(bits | 0x8000);
  return key >> (16 - kBits);
}

// Convert two FP32 scores to coarse bins together.
template <uint32_t kBits>
__device__ __forceinline__ void extract_coarse_bin_N2(float a, float b,
                                                      uint32_t& ka, uint32_t& kb) {
  constexpr uint32_t kMaxBin = (1u << kBits) - 1u;
  // Same as extract_coarse_bin_N: NaN and signed zeros are resolved on the
  // FP32 bits before the half2 conversion.
  const uint32_t ra = __float_as_uint(a);
  const uint32_t rb = __float_as_uint(b);
  const uint32_t ma = ra & 0x7FFFFFFFu;
  const uint32_t mb = rb & 0x7FFFFFFFu;
  const bool nan_a = ma > 0x7F800000u;
  const bool nan_b = mb > 0x7F800000u;
  if (ma == 0u) a = 0.0f;
  if (mb == 0u) b = 0.0f;
  const __half2 h = __floats2half2_rn(a, b);
  const uint32_t bits = __half2_as_uint(h);
  const uint16_t ba = static_cast<uint16_t>(bits & 0xFFFFu);
  const uint16_t bb = static_cast<uint16_t>(bits >> 16);
  const uint16_t ta = (ba & 0x8000) ? static_cast<uint16_t>(~ba)
                                    : static_cast<uint16_t>(ba | 0x8000);
  const uint16_t tb = (bb & 0x8000) ? static_cast<uint16_t>(~bb)
                                    : static_cast<uint16_t>(bb | 0x8000);
  ka = nan_a ? kMaxBin : (ta >> (16 - kBits));
  kb = nan_b ? kMaxBin : (tb >> (16 - kBits));
}

// Warp inclusive prefix sum for warp_size = 64 (6 rounds of shuffle-up).
__device__ __forceinline__ uint32_t warp_inclusive_sum64(uint32_t lane,
                                                         uint32_t v) {
#pragma unroll
  for (uint32_t o = 1; o < kWarpSize; o *= 2) {
    uint32_t n = __shfl_up_sync(0xFFFFFFFFFFFFFFFFULL, v, o);
    if (lane >= o) v += n;
  }
  return v;
}

// Warp-wide reduce (butterfly xor) for warp_size = 64.
__device__ __forceinline__ uint32_t warp_reduce_sum_full64(uint32_t v) {
#pragma unroll
  for (uint32_t mask = kWarpSize / 2; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, v, mask);
  }
  return v;
}

// 4-round FP32 radix tie-breaking. ties[] is in shared memory, num_ties
// elements. Each thread handles one tie (so num_ties <= kBlockSize).
template <uint32_t TopK>
__device__ void tie_handle(const Tie* ties, uint32_t num_ties,
                           uint32_t num_above, int32_t* output, void* _smem) {
  constexpr uint32_t kNumWarps = kBlockSize / kWarpSize;
  struct TS {
    alignas(128) uint32_t counter;
    alignas(128) MatchBin match;
    uint32_t histogram[RADIX];
    uint32_t warp_sum[kNumWarps];
  };
  auto* s = static_cast<TS*>(_smem);
  const auto tx = threadIdx.x;
  const auto li = tx % kWarpSize, wi = tx / kWarpSize;

  const bool has = tx < num_ties;
  const auto tie = has ? ties[tx] : Tie{0, 0.0f};
  const uint32_t key = convert_to_uint32_v2(tie.score);

  bool active = has;
  uint32_t remain = TopK - num_above;
  uint32_t wpos = TopK;
  if (tx == 0) s->counter = 0;
  __syncthreads();

#pragma unroll
  for (int r = 0; r < 4; r++) {
    const uint32_t sh = 24 - r * 8;
    const uint32_t bin = (key >> sh) & 0xFF;

    if (tx < RADIX) s->histogram[tx] = 0;
    __syncthreads();
    if (active) atomicAdd(&s->histogram[bin], 1);
    __syncthreads();

    // 256-bin prefix scan: 4 warps cover 256 bins (64 bins/warp).
    // Each thread in the first 4 warps handles one bin.
    uint32_t hv = 0, wi2 = 0;
    if (tx < RADIX) {
      hv = s->histogram[tx];
      wi2 = warp_inclusive_sum64(li, hv);
      if (li == kWarpSize - 1) s->warp_sum[wi] = wi2;
    }
    __syncthreads();

    if (tx < RADIX) {
      // wi = tx / 64, li = tx % 64. Cross-warp prefix.
      const auto tmp = (li < (RADIX / kWarpSize)) ? s->warp_sum[li] : 0;
      // sum of warps 0..wi-1
      const auto inter = warp_reduce_sum_full64(li < wi ? tmp : 0);
      const auto tot = warp_reduce_sum_full64(tmp);
      const auto above = tot - (inter + wi2);
      if (above < remain && above + hv >= remain) {
        s->match = {tx, above, remain - above};
      }
    }
    __syncthreads();

    const auto [thr, na, _] = s->match;
    if (active) {
      if (bin > thr) {
        wpos = num_above + atomicAdd(&s->counter, 1);
        active = false;
      } else if (bin < thr) {
        active = false;
      } else if (r == 3) {
        wpos = TopK - atomicAdd(&s->match.equal_count, -1u);
      }
    }
    remain -= na;
    if (!remain) break;
  }
  if (wpos < TopK) output[wpos] = static_cast<int32_t>(tie.idx);
}


// The 256-thread tier retains the original candidate capacity (up to TopK).
// Each thread owns 2 candidates for TopK=512, or 4 for TopK=1024.
// The original one-candidate/thread tie_handle above is kept for the 1024 tier.
template <uint32_t TopK>
__device__ void tie_handle_256(const Tie* ties, uint32_t num_ties,
                             uint32_t num_above, int32_t* output, void* _smem) {
  constexpr uint32_t kThreads = 256;
  constexpr uint32_t kNumWarps = kThreads / kWarpSize;
  constexpr uint32_t kTiesPerThread = (TopK + kThreads - 1) / kThreads;
  static_assert(TopK == 512 || TopK == 1024, "unsupported TopK");
  struct TS {
    alignas(128) uint32_t counter;
    alignas(128) MatchBin match;
    uint32_t histogram[RADIX];
    uint32_t warp_sum[kNumWarps];
  };
  using Smem = SmemT<TopK, kThreads, 11>;
  static_assert(offsetof(Smem, tie_buffer) >=
                    offsetof(TS, warp_sum) + sizeof(uint32_t) * kNumWarps,
                "tie scratch must not overwrite staged candidates");
  auto* s = static_cast<TS*>(_smem);
  const uint32_t tx = threadIdx.x;
  const uint32_t li = tx % kWarpSize, wi = tx / kWarpSize;

  Tie local[kTiesPerThread];
  uint32_t keys[kTiesPerThread];
  uint32_t wpos[kTiesPerThread];
  bool active[kTiesPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kTiesPerThread; ++i) {
    const uint32_t pos = tx + i * kThreads;
    const bool has = pos < num_ties;
    local[i] = has ? ties[pos] : Tie{0, 0.0f};
    keys[i] = convert_to_uint32_v2(local[i].score);
    wpos[i] = TopK;
    active[i] = has;
  }
  uint32_t remain = TopK - num_above;
  if (tx == 0) s->counter = 0;
  __syncthreads();

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const uint32_t shift = 24 - r * 8;
    if (tx < RADIX) s->histogram[tx] = 0;
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < kTiesPerThread; ++i) {
      if (active[i]) atomicAdd(&s->histogram[(keys[i] >> shift) & 255u], 1u);
    }
    __syncthreads();

    const uint32_t hv = s->histogram[tx];
    const uint32_t inclusive = warp_inclusive_sum64(li, hv);
    if (li == kWarpSize - 1) s->warp_sum[wi] = inclusive;
    __syncthreads();
    const uint32_t tmp = li < kNumWarps ? s->warp_sum[li] : 0u;
    const uint32_t inter = warp_reduce_sum_full64(li < wi ? tmp : 0u);
    const uint32_t total = warp_reduce_sum_full64(tmp);
    const uint32_t above = total - (inter + inclusive);
    if (above < remain && above + hv >= remain) {
      s->match = {tx, above, remain - above};
    }
    __syncthreads();

    // equal_count is updated atomically below; read only the immutable fields.
    const uint32_t threshold = s->match.bin;
    const uint32_t num_above_round = s->match.above_count;
#pragma unroll
    for (uint32_t i = 0; i < kTiesPerThread; ++i) {
      if (active[i]) {
        const uint32_t bin = (keys[i] >> shift) & 255u;
        if (bin > threshold) {
          wpos[i] = num_above + atomicAdd(&s->counter, 1u);
          active[i] = false;
        } else if (bin < threshold) {
          active[i] = false;
        } else if (r == 3) {
          wpos[i] = TopK - atomicAdd(&s->match.equal_count, -1u);
        }
      }
    }
    remain -= num_above_round;
  }
#pragma unroll
  for (uint32_t i = 0; i < kTiesPerThread; ++i) {
    if (wpos[i] < TopK) output[wpos[i]] = static_cast<int32_t>(local[i].idx);
  }
}

// Exactly two histogram configurations; vecs stays fixed at four.
template <uint32_t TopK, uint32_t BlockSize = kBlockSize, uint32_t HistBits = 12>
__device__ void histogram_4096_topk(const float* __restrict__ scores,
                                    int32_t* __restrict__ output,
                                    uint32_t length, void* _smem) {
  constexpr uint32_t kBlockSize = BlockSize;
  constexpr uint32_t HIST_BITS = HistBits;
  constexpr uint32_t HIST_BINS = 1u << HIST_BITS;
  constexpr uint32_t ITEMS_PER_THREAD = HIST_BINS / kBlockSize;
  constexpr uint32_t kNumWarps = kBlockSize / kWarpSize;
  static_assert(((BlockSize == 1024 && HistBits == 12) ||
                 (BlockSize == 256 && HistBits == 11)) && kVecsPerThread == 4,
                "only 1024/4096/vecs4 and 256/2048/vecs4 are supported");
  static_assert(kBlockSize % kWarpSize == 0 && kBlockSize >= RADIX, "invalid block size");

  using Smem = SmemT<TopK, BlockSize, HistBits>;
  auto* smem = static_cast<Smem*>(_smem);
  const auto tx = threadIdx.x;
  const auto lane_id = tx % kWarpSize;
  const auto warp_id = tx / kWarpSize;

  // Phase 1: Load all data into RF + build histogram.
  float4 vecs[kVecsPerThread];
  // Zero the histogram (one uint4 per thread (1024-thread / 4096-bin tier) or two
  // uint4 per thread (256-thread / 2048-bin tier)).
  // Always true for both tiers (ITEMS_PER_THREAD = 4 or 8); kept as a guard in
  // case a future tier has fewer bins than threads per uint4 store.
  if constexpr (ITEMS_PER_THREAD >= 4) {
#pragma unroll
    for (uint32_t i = tx; i < HIST_BINS / 4; i += kBlockSize) {
      reinterpret_cast<uint4*>(smem->histogram)[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (tx == 0) {
    smem->counter_gt = 0;
    smem->counter_eq = 0;
    // Sentinel: HIST_BINS means "no match found yet". The scan below will
    // overwrite this with the real threshold bin. If no thread matches
    // (shouldn't happen for length >= TopK), the scatter phase will treat
    // thr_bin = HIST_BINS as "above everything" -> 0 elements selected,
    // which is at least deterministic rather than garbage.
    smem->match = {HIST_BINS, 0, 0};
  }

  // Both tiers retain scalar prefix/tail peeling for misaligned rows.
  const auto row_addr = reinterpret_cast<uintptr_t>(scores);
  const bool row_aligned = (row_addr & (alignof(float4) - 1)) == 0;
  uint32_t vec4_prefix = 0;
  uint32_t vec4_length = (length + 3) / 4;
  uint32_t vec4_tail = length;
  vec4_prefix = row_aligned ? 0u :
      static_cast<uint32_t>((alignof(float4) - (row_addr & (alignof(float4) - 1))) / sizeof(float));
  vec4_length = (length - vec4_prefix) / 4;
  vec4_tail = vec4_prefix + vec4_length * 4;
  const auto row_input_vec4 = reinterpret_cast<const float4*>(scores + vec4_prefix);
  const float kNegInf = __uint_as_float(0xFF800000u);

  // Coarse-bin cache: each uint32_t packs two 16-bit bins so the scatter phase
  // can skip the fp16 conversion. Bins are accumulated with |=, so the array is
  // zero-initialized first. Scalar peel edges recompute their bins instead of
  // reading the cache, so every cached slot is written before it is read.
  uint32_t bin_cache[kVecsPerThread * 2];
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread * 2; ++i) bin_cache[i] = 0;

  // Load this specialization's capacity into registers.
#pragma unroll
  for (uint32_t v = 0; v < kVecsPerThread; v++) {
    const uint32_t vec_idx = tx + v * kBlockSize;
    if (vec_idx >= vec4_length) {
      vecs[v] = {kNegInf, kNegInf, kNegInf, kNegInf};
      break;
    }
    vecs[v] = row_input_vec4[vec_idx];
  }
  __syncthreads();

  // Build the histogram and cache two bins per uint32_t.
#pragma unroll
  for (uint32_t v = 0; v < kVecsPerThread; ++v) {
    const uint32_t vec_idx = tx + v * kBlockSize;
    if (vec_idx >= vec4_length) break;
    const float* elems = reinterpret_cast<const float*>(&vecs[v]);
    uint32_t b0, b1, b2, b3;
    extract_coarse_bin_N2<HIST_BITS>(elems[0], elems[1], b0, b1);
    extract_coarse_bin_N2<HIST_BITS>(elems[2], elems[3], b2, b3);
    const uint32_t bb[4] = {b0, b1, b2, b3};
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e) {
      bin_cache[(v * 4 + e) >> 1] |= bb[e] << (((v * 4 + e) & 1u) * 16u);
      atomicAdd(&smem->histogram[bb[e]], 1);
    }
  }

  // Scalar prefix / tail: only non-empty when the row start is misaligned.
  for (uint32_t idx = tx; idx < vec4_prefix; idx += kBlockSize) {
    atomicAdd(&smem->histogram[extract_coarse_bin_N<HIST_BITS>(scores[idx])], 1);
  }
  for (uint32_t idx = vec4_tail + tx; idx < length; idx += kBlockSize) {
    atomicAdd(&smem->histogram[extract_coarse_bin_N<HIST_BITS>(scores[idx])], 1);
  }
  __syncthreads();

  // Scan thread sums within each warp, then scan the warp totals.
  uint32_t orig[ITEMS_PER_THREAD];
  uint32_t local_sum = 0;
#pragma unroll
  for (uint32_t i = 0; i < ITEMS_PER_THREAD; i++) {
    orig[i] = smem->histogram[tx * ITEMS_PER_THREAD + i];
    local_sum += orig[i];
  }
  const uint32_t warp_prefix = warp_inclusive_sum64(lane_id, local_sum);
  if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_prefix;
  __syncthreads();
  if (warp_id == 0) {
    const uint32_t warp_total = tx < kNumWarps ? smem->warp_sum[tx] : 0;
    const uint32_t block_prefix = warp_inclusive_sum64(lane_id, warp_total);
    if (tx < kNumWarps) smem->warp_sum[tx] = block_prefix;
  }
  __syncthreads();
  const uint32_t exclusive_thread_prefix = warp_prefix - local_sum +
      (warp_id ? smem->warp_sum[warp_id - 1] : 0);

  uint32_t prefix = exclusive_thread_prefix;
#pragma unroll
  for (uint32_t i = 0; i < ITEMS_PER_THREAD; i++) {
    const auto cum_here = prefix;  // exclusive prefix before bin i
    const auto above = length - cum_here - orig[i];
    if (above < TopK && above + orig[i] >= TopK) {
      smem->match = {.bin = tx * ITEMS_PER_THREAD + i,
                     .above_count = above,
                     .equal_count = orig[i]};
    }
    prefix += orig[i];
  }
  __syncthreads();

  // Phase 3: Scatter from registers.
  const auto [thr_bin, num_above, num_equal] = smem->match;
  const bool need_tie = (num_equal + num_above > TopK);
  // Preserve the original TopK candidate capacity in both tiers.
  // The 256-thread tie handler owns multiple candidates per thread.
  if (need_tie && num_equal > TopK) {
    __syncthreads();
    exact_radix_topk<TopK, BlockSize>(scores, output, length, _smem);
    return;
  }

  // Reuse cached bins in both tiers; scalar edges recompute their bins.
  auto emit = [&](uint32_t idx, uint32_t bin, float val) {
    if (bin > thr_bin) {
      const auto pos = ::atomicAdd(&smem->counter_gt, 1);
      if (pos < TopK) output[pos] = static_cast<int32_t>(idx);
    } else if (bin == thr_bin) {
      const auto pos = ::atomicAdd(&smem->counter_eq, 1);
      if (!need_tie) {
        if (pos + num_above < TopK) output[pos + num_above] = static_cast<int32_t>(idx);
      } else {
        if (pos < TopK) smem->tie_buffer[pos] = {idx, val};
      }
    }
  };

#pragma unroll
  for (uint32_t v = 0; v < kVecsPerThread; ++v) {
    const uint32_t vec_idx = tx + v * kBlockSize;
    if (vec_idx >= vec4_length) break;
    const uint32_t base_i = vec4_prefix + vec_idx * 4;
    const float* elems = reinterpret_cast<const float*>(&vecs[v]);
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e) {
      const uint32_t bin =
          (bin_cache[(v * 4 + e) >> 1] >> (((v * 4 + e) & 1u) * 16u)) & 0xFFFFu;
      emit(base_i + e, bin, elems[e]);
    }
  }
  for (uint32_t idx = tx; idx < vec4_prefix; idx += kBlockSize) {
    const float val = scores[idx];
    emit(idx, extract_coarse_bin_N<HIST_BITS>(val), val);
  }
  for (uint32_t idx = vec4_tail + tx; idx < length; idx += kBlockSize) {
    const float val = scores[idx];
    emit(idx, extract_coarse_bin_N<HIST_BITS>(val), val);
  }

  if (!need_tie) return;
  __syncthreads();

  const uint32_t num_ties = (num_equal < TopK) ? num_equal : TopK;
  const uint32_t topk_remain = TopK - num_above;

  // Tie-breaking. NOTE: the warp-ballot path ranks target = tie_buffer[warp_id],
  // so it requires kNumWarps >= num_ties: with warp=64 that is 16 ties for the
  // 1024-thread tier and 4 for the 256-thread tier. Larger tie sets fall back to
  // the 4-round radix handlers: tie_handle (one tie per thread, up to BlockSize)
  // or tie_handle_256 (2..4 ties per thread).
  if (num_ties <= kNumWarps) {
    if (lane_id >= num_ties || warp_id >= num_ties) return;
    const uint64_t mask = (num_ties >= 64)
                              ? 0xFFFFFFFFFFFFFFFFULL
                              : ((1ULL << num_ties) - 1ULL);
    const auto tie = smem->tie_buffer[lane_id];
    const auto target = smem->tie_buffer[warp_id];
    const uint32_t key = convert_to_uint32_v2(tie.score);
    const uint32_t target_key = convert_to_uint32_v2(target.score);
    const bool pred = (key > target_key) ||
                      (key == target_key && tie.idx < target.idx);
    const auto rank = static_cast<uint32_t>(__popcll(__ballot_sync(mask, pred)));
    if (lane_id == 0 && rank < topk_remain) {
      output[num_above + rank] = static_cast<int32_t>(target.idx);
    }
  } else {
    if constexpr (BlockSize == 1024) {
      tie_handle<TopK>(smem->tie_buffer, num_ties, num_above, output, smem);
    } else {
      tie_handle_256<TopK>(smem->tie_buffer, num_ties, num_above, output, smem);
    }
  }
}

}  // namespace topk_v1_hist4096

#endif  // TOPK_V1_HISTOGRAM_4096_CUH_
