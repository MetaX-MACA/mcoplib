// Copyright 2025 SGLang Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "sgl_kernel_ops.h"

namespace {
using B4 = short __attribute__((vector_size(8)));
using F4 = float __attribute__((vector_size(16)));
using U2 = uint32_t __attribute__((vector_size(8)));
constexpr int kV = 512;
constexpr int kTile = 32;
constexpr int kHeads = 32;
constexpr int kFp8Panel = 128;
constexpr int kMainKVRows = 67712;
constexpr float kProbScale = 256.f;
constexpr float kResidualScale = 32.f;
constexpr uint64_t kWave = ~uint64_t{0};

// E4M3FN values are exactly representable in BF16, including subnormals.
__device__ __forceinline__ short decode(uint8_t x) {
  const int mag = x & 127;
  const int sign = (x & 128) << 8;
  if (mag < 8) return sign | (__float_as_uint(mag * 0x1p-9f) >> 16);
  return sign | (mag == 127 ? 0x7fc0 : (120 << 7) + (mag << 4));
}

#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
// A key owns a row within each FP8 panel. Both the QK vector load and the
// PV transposed load consume this swizzled row without a second copy.
__device__ __forceinline__ int fp8_shared_column(int key, int dim) {
  return key * kFp8Panel + (dim ^ ((key & 3) * 32));
}

// The 16-byte row swizzle preserves the V LDS addresses while returning
// both words of each MMA fragment from the same transposed read.
__device__ __forceinline__ int main_fp8_kv_row_swizzle(int key) {
  return (key & 3) * 32 + (key & 4) * 4;
}

__device__ __forceinline__ U2 load_v_fp8_direct(uint8_t* panel, int lane, int dim_tile) {
  const int key = (lane >> 4) * 8 + ((lane & 15) >> 1);
  const int dim = dim_tile * 16 + (lane & 1) * 8;
  const int offset = key * kFp8Panel + (dim ^ main_fp8_kv_row_swizzle(key));
  const auto raw = __builtin_mxc_load_shared_trans_8x16_i64(reinterpret_cast<int64_t*>(panel + offset));
  U2 fragment;
  __builtin_memcpy(&fragment, &raw, sizeof(fragment));
  return fragment;
}

__device__ __forceinline__ U2 load_v_fp8(uint8_t* panel, int lane, int dim_tile) {
  const int key = (lane >> 4) * 8 + ((lane & 15) >> 1);
  const int swap = ((lane >> 4) ^ (lane >> 3)) & 1;
  const int dim = (dim_tile ^ ((lane >> 4) & 1)) * 16 + (lane & 1) * 8;
  const int offset = fp8_shared_column(key, dim) ^ (swap * 16);
  const int64_t raw = __builtin_mxc_load_shared_trans_8x16_i64(reinterpret_cast<int64_t*>(panel + offset));
  U2 fragment;
  __builtin_memcpy(&fragment, &raw, sizeof(fragment));
  return fragment;
}

// Each hardware read supplies one four-key word for each of two dim tiles.
struct Fp8VPair {
  U2 first, second;
};

__device__ __forceinline__ Fp8VPair load_v_fp8_pair(uint8_t* panel, int lane, int dim_tile) {
  const U2 a = load_v_fp8(panel, lane, dim_tile);
  const U2 b = load_v_fp8(panel, lane, dim_tile + 1);
  return {{a[0], b[1]}, {b[0], a[1]}};
}

__device__ __forceinline__ F4 accumulate_pv_fp8(U2 v, U2 main, U2 residual, F4 previous) {
  const F4 low = __builtin_mxc_mma_16x16x32f8(v, residual, F4{});
  const F4 high = __builtin_mxc_mma_16x16x32f8(v, main, previous);
  return high + low * (1.f / kResidualScale);
}

__device__ __forceinline__ uint32_t pack_probability_residual(F4 scaled, uint32_t main) {
  const auto first = __builtin_mxc_cvt_pk_f16tof32(__builtin_mxc_cvt_pk_f8tof16(uint16_t(main)));
  const auto second = __builtin_mxc_cvt_pk_f16tof32(__builtin_mxc_cvt_pk_f8tof16(uint16_t(main >> 16)));
  const F4 decoded = {first[0], first[1], second[0], second[1]};
  return __builtin_mxc_cvt_pk4_f32tof8((scaled - decoded) * kResidualScale);
}
#endif

struct Args {
  const uint8_t *q, *kv;
  const int32_t *indices, *length;
  const float *qs, *ks, *sink;
  __nv_bfloat16* out;
  float *max_logits, *lse;
  int rows, heads, topk;
  float scale;
};

// Each wave computes 16 heads. MMA accumulator lanes carry one head and four
// adjacent key/output columns. Two waves share each gathered KV tile.
template<int D, bool Fp8, bool DirectGather = false, int GatherTile = kTile,
         bool PackedPLayout = false, bool BoundedKVOffset = false, bool PackedOutput = false,
         bool PrefetchIndices = false, bool FixedMainShape = false, bool KeepTileDenominator = false,
         int OutputPartitions = 1>
__device__ __forceinline__ void prefill_body(Args a, bool packed_grid = PackedPLayout) {
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
  constexpr bool kUseFp8 = Fp8;
  constexpr bool kDirectGather = DirectGather;
#else
  constexpr bool kUseFp8 = false;
  constexpr bool kDirectGather = false;
#endif
  constexpr int kQKStep = kUseFp8 ? 32 : 16;
  const int t = threadIdx.x;
  const int lane = t & 63;
  const int row = lane & 15;
  const int col = (lane >> 4) * 4;
  constexpr bool kPackP = PackedPLayout && kDirectGather && GatherTile == kTile;
  constexpr bool kDeferDenominator = kPackP && !KeepTileDenominator;
  // The launch grid is shared by the optimized and fallback device images.
  const int token = packed_grid ? blockIdx.y : blockIdx.x;
  const int head = (packed_grid ? blockIdx.x : blockIdx.y) * kHeads + (t >> 6) * 16 + row;
  constexpr bool kFixedMainShape = FixedMainShape && kUseFp8 && kPackP;
  if constexpr (OutputPartitions > 1 && !kFixedMainShape) {
    if (blockIdx.z != 0) return;
  }
  constexpr int kPartitions = kFixedMainShape ? OutputPartitions : 1;
  constexpr int kOutputWidth = kV / kPartitions;
  const int output_partition = kPartitions == 1 ? 0 : blockIdx.z;
  const int output_offset = output_partition * kOutputWidth;
  const int heads = kFixedMainShape ? 64 : a.heads;
  const int topk = kFixedMainShape ? 2176 : a.topk;
  const int rows = kFixedMainShape ? kMainKVRows : a.rows;
  const int64_t query = int64_t(token) * heads + head;
  const auto* q = a.q + query * D;
  const auto* indices = a.indices + int64_t(token) * topk;
  const int length = kFixedMainShape ? topk : (a.length ? max(0, min(a.length[token], topk)) : topk);
  const float kv_scale = *a.ks;
  const float scale = *a.qs * kv_scale * a.scale;
  __shared__ __align__(8) short kv[kTile][D + 4];
  __shared__ int key[kTile];
  __shared__ __align__(8) short p[kHeads][kTile + 4];
  __shared__ __align__(16) uint8_t fp8_panels[D / kFp8Panel][GatherTile * kFp8Panel];
  __shared__ __align__(8) uint32_t p_main[kHeads][kTile / 4];
  __shared__ __align__(8) uint32_t p_residual[kHeads][kTile / 4];
  struct alignas(16) PackedP {
    U2 words[2];
  };
  __shared__ PackedP p_packed[kTile / 8][kHeads];

  using QFragment = std::conditional_t<kUseFp8, U2, B4>;
  QFragment qreg[D / kQKStep];
  #pragma unroll
  for (int d = 0; d < D / kQKStep; ++d) {
    if constexpr (kUseFp8) {
      qreg[d] = *reinterpret_cast<const U2*>(q + d * 32 + col * 2);
    } else {
      uint32_t v = *reinterpret_cast<const uint32_t*>(q + d * 16 + col);
      qreg[d] = {decode(v), decode(v >> 8), decode(v >> 16), decode(v >> 24)};
    }
  }
  F4 output[kOutputWidth / 16] = {};
  float m = -INFINITY, sum = 0;
  int next_id = -1;
  if constexpr (PrefetchIndices && kDirectGather) {
    static_assert(GatherTile == kTile);
    const int i = lane & (kTile - 1);
    next_id = (kFixedMainShape || i < length) ? indices[i] : -1;
  }
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
  const uint8_t* panel_bases[D / kFp8Panel];
  if constexpr (kFixedMainShape) {
    static_assert(BoundedKVOffset);
    #pragma unroll
    for (int panel = 0; panel < D / kFp8Panel; ++panel) {
      const uint8_t* panel_base = a.kv + panel * kFp8Panel;
      if (panel != 0) asm volatile("" : "+s"(panel_base));
      panel_bases[panel] = panel_base;
    }
  }
#endif
  for (int base = 0; base < length; base += GatherTile) {
    int lane_key = -1;
    using ValidMask = std::conditional_t<GatherTile == kTile, uint32_t, uint64_t>;
    ValidMask valid_keys = 0;
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
    if constexpr (kDirectGather) {
      // Each wave loads the group of IDs. The 32-key path duplicates its
      // first half to keep the same per-wave fragment ownership.
      int id;
      if constexpr (PrefetchIndices) {
        id = next_id;
      } else {
        const int i = base + (lane & (GatherTile - 1));
        id = i < length ? indices[i] : -1;
      }
      lane_key = id >= 0 && id < rows ? id : -1;
      valid_keys = static_cast<ValidMask>(__ballot_sync(kWave, lane_key >= 0));
      // Other waves may still read V from the preceding tile.
      if (base != 0) __syncthreads();
      constexpr int kBytesPerLoad = 16;
      constexpr int kVectorsPerRow = kFp8Panel / kBytesPerLoad;
      constexpr int kKeysPerCopy = 128 / kVectorsPerRow;
      const int dst_dim = (t % kVectorsPerRow) * kBytesPerLoad;
      int copy_id0 = -1, copy_id1 = -1;
      if constexpr (kFixedMainShape) {
        const int key0 = t / kVectorsPerRow;
        const int key1 = key0 + kKeysPerCopy;
        copy_id0 = int(__builtin_mxc_bsm_bpermute(key0 * 4, uint32_t(lane_key)));
        copy_id1 = int(__builtin_mxc_bsm_bpermute(key1 * 4, uint32_t(lane_key)));
        asm volatile("" : "+r"(copy_id0), "+r"(copy_id1));
      }
      #pragma unroll
      for (int row_base = 0; row_base < GatherTile; row_base += kKeysPerCopy) {
        if constexpr (GatherTile > kTile) {
          if (row_base >= kTile && length - base <= kTile) break;
        }
        const int k = row_base + t / kVectorsPerRow;
        const int id = kFixedMainShape ? (row_base == 0 ? copy_id0 : copy_id1)
                                       : __shfl_sync(kWave, lane_key, k, 64);
        const bool valid = kFixedMainShape ? uint32_t(id) < uint32_t(rows) : id >= 0;
        // The direct copy uses a contiguous destination per wave. Invert
        // the panel swizzle on the source; a masked copy writes zeros.
        const int src_dim = dst_dim ^ (kFixedMainShape ? main_fp8_kv_row_swizzle(k) : (k & 3) * 32);
        const uint8_t* row_src = nullptr;
        uint32_t byte_offset = 0;
        if constexpr (BoundedKVOffset) {
          // The launcher bounds rows * D by 2^32 bytes.
          byte_offset = valid ? uint32_t(id) * D + uint32_t(src_dim) : 0u;
          if constexpr (!kFixedMainShape) row_src = a.kv + byte_offset;
        }
        #pragma unroll
        for (int panel = 0; panel < D / kFp8Panel; ++panel) {
          const auto* src = kFixedMainShape ? panel_bases[panel] + byte_offset
              : BoundedKVOffset ? row_src + panel * kFp8Panel
              : a.kv + (valid ? int64_t(id) * D + panel * kFp8Panel + src_dim : 0);
          auto* dst = &fp8_panels[panel][k * kFp8Panel + dst_dim];
          if constexpr (kFixedMainShape) {
            constexpr int kUnsignedLessThan = 36;
            __builtin_mxc_ldg_b128_bsm_predicator(dst, const_cast<uint8_t*>(src), 0,
                                                 true, true, false, true, id, rows, kUnsignedLessThan);
          } else {
            __builtin_mxc_ldg_b128_bsm_predicator(dst, const_cast<uint8_t*>(src), 0,
                                                 true, true, false, true, int(valid), 1, 32);
          }
        }
      }
      // Complete all direct global-to-shared writes before QK reads the tile.
      __builtin_mxc_arrive(64);
    } else
#endif
    {
      if (t < kTile) {
        int id = base + t < length ? indices[base + t] : -1;
        key[t] = id >= 0 && id < a.rows ? id : -1;
      }
      __syncthreads();
      for (int i = t; i < kTile * (D / 4); i += blockDim.x) {
        const int k = i / (D / 4), d = i % (D / 4) * 4;
        const int id = key[k];
        uint32_t v = id < 0 ? 0 : *reinterpret_cast<const uint32_t*>(a.kv + int64_t(id) * D + d);
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
        if constexpr (kUseFp8) {
          *reinterpret_cast<uint32_t*>(&fp8_panels[d / kFp8Panel][fp8_shared_column(k, d % kFp8Panel)]) = v;
        } else
#endif
        {
          *reinterpret_cast<B4*>(&kv[k][d]) = {decode(v), decode(v >> 8), decode(v >> 16), decode(v >> 24)};
        }
      }
    }
    __syncthreads();

    // The two consumers use disjoint K/V slots. Each wave owns its P rows.
    #pragma unroll
    for (int chunk = 0; chunk < GatherTile / kTile; ++chunk) {
      const int row_offset = chunk * kTile;
      if constexpr (GatherTile > kTile) {
        if (row_offset >= length - base) break;
      }
      const uint32_t chunk_valid = static_cast<uint32_t>(valid_keys >> row_offset);
      F4 scores[2] = {};
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
      if constexpr (kDirectGather) {
        constexpr int kStepsPerPanel = kFp8Panel / 32;
        #pragma unroll
        for (int panel = 0; panel < D / kFp8Panel; ++panel) {
          #pragma unroll
          for (int k = 0; k < 2; ++k) {
            #pragma unroll
            for (int step = 0; step < kStepsPerPanel; ++step) {
              const int dim = step * 32 + col * 2;
              const int key = row_offset + k * 16 + row;
              const int offset = kFixedMainShape ? key * kFp8Panel + (dim ^ main_fp8_kv_row_swizzle(key))
                                                 : fp8_shared_column(key, dim);
              const auto* fragment = &fp8_panels[panel][offset];
              const auto kval = *reinterpret_cast<const U2*>(fragment);
              scores[k] = __builtin_mxc_mma_16x16x32f8(kval, qreg[panel * kStepsPerPanel + step], scores[k]);
            }
          }
        }
      } else
#endif
      {
        #pragma unroll
        for (int d = 0; d < D / kQKStep; ++d) {
          #pragma unroll
          for (int k = 0; k < 2; ++k) {
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
            if constexpr (kUseFp8) {
              constexpr int kStepsPerPanel = kFp8Panel / 32;
              const int dim = d % kStepsPerPanel * 32 + col * 2;
              const auto* fragment = &fp8_panels[d / kStepsPerPanel][fp8_shared_column(row_offset + k * 16 + row, dim)];
              scores[k] = __builtin_mxc_mma_16x16x32f8(*reinterpret_cast<const U2*>(fragment), qreg[d], scores[k]);
            } else
#endif
            {
              B4 kval = *reinterpret_cast<const B4*>(&kv[k * 16 + row][d * 16 + col]);
              scores[k] = __builtin_mxc_mma_16x16x16bf16(kval, qreg[d], scores[k]);
            }
          }
        }
      }
      float new_m = m;
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float x = scores[k][j] * scale;
          if constexpr (kDirectGather) {
            scores[k][j] = ((chunk_valid >> (k * 16 + col + j)) & 1) ? x : -INFINITY;
          } else {
            scores[k][j] = key[k * 16 + col + j] < 0 ? -INFINITY : x;
          }
          new_m = fmaxf(new_m, scores[k][j]);
        }
      }
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
      if constexpr (kFixedMainShape) {
        const auto local = __float_as_uint(new_m);
        uint32_t peer16 = __builtin_mxc_bsm_bpermute((lane ^ 16) * 4, local);
        uint32_t peer32 = __builtin_mxc_bsm_bpermute((lane ^ 32) * 4, local);
        uint32_t peer48 = __builtin_mxc_bsm_bpermute((lane ^ 48) * 4, local);
        asm volatile("" : "+r"(peer16), "+r"(peer32), "+r"(peer48));
        const float first = fmaxf(new_m, __uint_as_float(peer16));
        const float second = fmaxf(__uint_as_float(peer32), __uint_as_float(peer48));
        new_m = fmaxf(first, second);
      } else
#endif
      {
        new_m = fmaxf(new_m, __shfl_xor_sync(kWave, new_m, 16));
        new_m = fmaxf(new_m, __shfl_xor_sync(kWave, new_m, 32));
      }
      // Center the exponent at zero for an all-masked row so exp(-inf) is zero.
      const float probability_max = kFixedMainShape && new_m == -INFINITY ? 0.f : new_m;
      const float prev = !kFixedMainShape && m == -INFINITY
                             ? 0.f
                             : __expf(m - probability_max);
      float partial = 0.f;
      const int sh = (t >> 6) * 16 + row;
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        F4 probability;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float w = !kFixedMainShape && scores[k][j] == -INFINITY
                              ? 0.f
                              : __expf(scores[k][j] - probability_max);
          partial += w;
          if constexpr (kUseFp8) {
            probability[j] = w;
          } else {
            p[sh][k * 16 + col + j] = __float_as_uint(__bfloat162float(__float2bfloat16_rn(w))) >> 16;
          }
        }
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
        if constexpr (kUseFp8) {
          const F4 scaled = probability * kProbScale;
          const uint32_t main = __builtin_mxc_cvt_pk4_f32tof8(scaled);
          const int word = k * 4 + col / 4;
          if constexpr (kPackP) {
            p_packed[word / 2][sh].words[word % 2] = {main, pack_probability_residual(scaled, main)};
          } else {
            p_main[sh][word] = main;
            p_residual[sh][word] = pack_probability_residual(scaled, main);
          }
        }
#endif
      }
      if constexpr (!kDeferDenominator) {
        partial += __shfl_xor_sync(kWave, partial, 16);
        partial += __shfl_xor_sync(kWave, partial, 32);
      }
      sum = sum * prev + partial;
      m = new_m;
      __syncthreads();
      if constexpr (PrefetchIndices && kDirectGather) {
        // The next tile's indices stay in registers while this tile consumes V.
        const int i = base + kTile + (lane & (kTile - 1));
        next_id = (kFixedMainShape ? base + kTile < length : i < length) ? indices[i] : -1;
      }
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
      if constexpr (kUseFp8) {
        U2 main, residual;
        if constexpr (kPackP) {
          using U4 = uint32_t __attribute__((vector_size(16)));
          U4 packed;
          __builtin_memcpy(&packed, &p_packed[col / 4][sh], sizeof(packed));
          main = {packed[0], packed[2]};
          residual = {packed[1], packed[3]};
        } else {
          const int word = col / 2;
          main = *reinterpret_cast<const U2*>(&p_main[sh][word]);
          residual = *reinterpret_cast<const U2*>(&p_residual[sh][word]);
        }
        if constexpr (kFixedMainShape) {
          constexpr int kDimTilesPerPanel = kFp8Panel / 16;
          // Keep the first two V fragments of the next panel ready across each panel boundary.
          const auto read_v = [&](int d) {
            return load_v_fp8_direct(fp8_panels[d / kDimTilesPerPanel] + row_offset * kFp8Panel,
                                     lane, d % kDimTilesPerPanel);
          };
          if constexpr (kPartitions != 1) {
            // Each CTA computes the same probabilities and owns disjoint output columns.
            auto* output_panels = fp8_panels + output_partition * (kOutputWidth / kFp8Panel);
            #pragma unroll
            for (int d = 0; d < kOutputWidth / 16; ++d) {
              const auto v = load_v_fp8_direct(output_panels[d / kDimTilesPerPanel] + row_offset * kFp8Panel,
                                               lane, d % kDimTilesPerPanel);
              output[d] = accumulate_pv_fp8(v, main, residual, output[d] * prev);
            }
          } else {
            output[0] = accumulate_pv_fp8(read_v(0), main, residual, output[0] * prev);
            output[1] = accumulate_pv_fp8(read_v(1), main, residual, output[1] * prev);
            output[2] = accumulate_pv_fp8(read_v(2), main, residual, output[2] * prev);
            output[3] = accumulate_pv_fp8(read_v(3), main, residual, output[3] * prev);
            output[4] = accumulate_pv_fp8(read_v(4), main, residual, output[4] * prev);
            output[5] = accumulate_pv_fp8(read_v(5), main, residual, output[5] * prev);
            const U2 next_v8 = read_v(8);
            const U2 next_v9 = read_v(9);
            output[6] = accumulate_pv_fp8(read_v(6), main, residual, output[6] * prev);
            output[7] = accumulate_pv_fp8(read_v(7), main, residual, output[7] * prev);
            output[8] = accumulate_pv_fp8(next_v8, main, residual, output[8] * prev);
            output[9] = accumulate_pv_fp8(next_v9, main, residual, output[9] * prev);
            output[10] = accumulate_pv_fp8(read_v(10), main, residual, output[10] * prev);
            output[11] = accumulate_pv_fp8(read_v(11), main, residual, output[11] * prev);
            output[12] = accumulate_pv_fp8(read_v(12), main, residual, output[12] * prev);
            output[13] = accumulate_pv_fp8(read_v(13), main, residual, output[13] * prev);
            const U2 next_v16 = read_v(16);
            const U2 next_v17 = read_v(17);
            output[14] = accumulate_pv_fp8(read_v(14), main, residual, output[14] * prev);
            output[15] = accumulate_pv_fp8(read_v(15), main, residual, output[15] * prev);
            output[16] = accumulate_pv_fp8(next_v16, main, residual, output[16] * prev);
            output[17] = accumulate_pv_fp8(next_v17, main, residual, output[17] * prev);
            output[18] = accumulate_pv_fp8(read_v(18), main, residual, output[18] * prev);
            output[19] = accumulate_pv_fp8(read_v(19), main, residual, output[19] * prev);
            output[20] = accumulate_pv_fp8(read_v(20), main, residual, output[20] * prev);
            output[21] = accumulate_pv_fp8(read_v(21), main, residual, output[21] * prev);
            const U2 next_v24 = read_v(24);
            const U2 next_v25 = read_v(25);
            output[22] = accumulate_pv_fp8(read_v(22), main, residual, output[22] * prev);
            output[23] = accumulate_pv_fp8(read_v(23), main, residual, output[23] * prev);
            output[24] = accumulate_pv_fp8(next_v24, main, residual, output[24] * prev);
            output[25] = accumulate_pv_fp8(next_v25, main, residual, output[25] * prev);
            output[26] = accumulate_pv_fp8(read_v(26), main, residual, output[26] * prev);
            output[27] = accumulate_pv_fp8(read_v(27), main, residual, output[27] * prev);
            output[28] = accumulate_pv_fp8(read_v(28), main, residual, output[28] * prev);
            output[29] = accumulate_pv_fp8(read_v(29), main, residual, output[29] * prev);
            output[30] = accumulate_pv_fp8(read_v(30), main, residual, output[30] * prev);
            output[31] = accumulate_pv_fp8(read_v(31), main, residual, output[31] * prev);
          }
        } else {
          #pragma unroll
          for (int d = 0; d < kV / 16; d += 2) {
            constexpr int kDimTilesPerPanel = kFp8Panel / 16;
            const auto v = load_v_fp8_pair(fp8_panels[d / kDimTilesPerPanel] + row_offset * kFp8Panel,
                                            lane, d % kDimTilesPerPanel);
            output[d] = accumulate_pv_fp8(v.first, main, residual, output[d] * prev);
            output[d + 1] = accumulate_pv_fp8(v.second, main, residual, output[d + 1] * prev);
          }
        }
      } else
#endif
      {
        const B4 p0 = *reinterpret_cast<const B4*>(&p[sh][col]);
        const B4 p1 = *reinterpret_cast<const B4*>(&p[sh][16 + col]);
        #pragma unroll
        for (int d = 0; d < kV / 16; ++d) {
          const int dim = d * 16 + row;
          const B4 v0 = {kv[col][dim], kv[col + 1][dim], kv[col + 2][dim], kv[col + 3][dim]};
          const B4 v1 = {kv[16 + col][dim], kv[17 + col][dim], kv[18 + col][dim], kv[19 + col][dim]};
          F4 acc = output[d] * prev;
          acc = __builtin_mxc_mma_16x16x16bf16(v0, p0, acc);
          output[d] = __builtin_mxc_mma_16x16x16bf16(v1, p1, acc);
        }
      }
    }
  }
  if constexpr (kDeferDenominator) {
    // Lanes for one head use the same rescale, so combine their sums here.
    sum += __shfl_xor_sync(kWave, sum, 16);
    sum += __shfl_xor_sync(kWave, sum, 32);
  }
  float denom = sum;
  if (!kFixedMainShape && sum != 0.f && a.sink) denom += __expf(a.sink[head] - m);
  float norm = sum == 0.f ? 0.f : kv_scale / denom;
  if constexpr (kUseFp8) norm *= 1.f / kProbScale;
  if constexpr (PackedOutput && kUseFp8) {
    struct alignas(8) BF16Output {
      __nv_bfloat16 values[4];
    };
    static_assert(sizeof(BF16Output) == 8);
    #pragma unroll
    for (int d = 0; d < kOutputWidth / 16; ++d) {
      const F4 values = output[d] * norm;
      const BF16Output packed{{__float2bfloat16_rn(values[0]), __float2bfloat16_rn(values[1]),
                               __float2bfloat16_rn(values[2]), __float2bfloat16_rn(values[3])}};
      auto* dst = __builtin_assume_aligned(a.out + query * kV + output_offset + d * 16 + col, 8);
      __builtin_memcpy(dst, &packed, sizeof(packed));
    }
  } else {
    #pragma unroll
    for (int d = 0; d < kV / 16; ++d) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        a.out[query * kV + d * 16 + col + j] = __float2bfloat16_rn(output[d][j] * norm);
      }
    }
  }
  if (output_partition == 0 && col == 0) {
    a.max_logits[query] = m;
    a.lse[query] = sum == 0.f ? INFINITY : m + logf(sum);
  }
}

template<int D>
__global__ __launch_bounds__(128) void prefill(Args a) {
  prefill_body<D, false>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv(Args a) {
  prefill_body<512, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_wave_indices(Args a) {
  prefill_body<512, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_wave_indices_store64(Args a) {
  prefill_body<512, true, true, kTile, false, false, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_wave_indices_store64_offset32(Args a) {
  prefill_body<512, true, true, kTile, false, true, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_gather64(Args a) {
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
  prefill_body<512, true, true, 64>(a);
#else
  prefill_body<512, false>(a);
#endif
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_gather64_store64(Args a) {
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
  prefill_body<512, true, true, 64, false, false, true>(a);
#else
  prefill_body<512, false>(a);
#endif
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_packed_p(Args a) {
  prefill_body<512, true, true, kTile, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_packed_p_offset32(Args a) {
  prefill_body<512, true, true, kTile, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_main_shape(Args a) {
  prefill_body<512, true, true, kTile, true, true, true, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_packed_p_store64(Args a) {
  prefill_body<512, true, true, kTile, true, true, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_small_shape(Args a) {
  prefill_body<512, true, true, kTile, true, true, true, true, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_half_v(Args a) {
  prefill_body<512, true, true, kTile, true, true, true, true, true, true, 2>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_quarter_v(Args a) {
  prefill_body<512, true, true, kTile, true, true, true, true, true, true, 4>(a);
}

template<bool OverlapP, int OutputPartitions = 1, bool SkipEmptyQK = false, bool PrefetchP = false, bool InterleavePV = false, bool AdaptiveQK = false,
         bool ProbeAfterFirstValidTile = false>
__device__ __forceinline__ void prefill_mid_pipeline_body(Args a) {
#if defined(__MACA_ARCH__) && __MACA_ARCH__ == 1600
  constexpr int D = 512;
  constexpr int kOutputWidth = kV / OutputPartitions;
  static_assert(kV % OutputPartitions == 0 && kOutputWidth % kFp8Panel == 0);
  const int output_partition = OutputPartitions == 1 ? 0 : blockIdx.z;
  const int output_offset = output_partition * kOutputWidth;
  constexpr int heads = 64;
  constexpr int topk = 2176;
  constexpr int rows = kMainKVRows;
  const int t = threadIdx.x;
  const int lane = t & 63;
  const int row = lane & 15;
  const int col = (lane >> 4) * 4;
  const int sh = (t >> 6) * 16 + row;
  // Keep both epilogues on aligned 64-bit BF16 stores.
  using OutputWord = uint64_t __attribute__((may_alias));
  const int64_t query = int64_t(blockIdx.y) * heads + blockIdx.x * kHeads + sh;
  const auto* q = a.q + query * D;
  const auto* indices = a.indices + int64_t(blockIdx.y) * topk;
  const float kv_scale = *a.ks;
  const float scale = *a.qs * kv_scale * a.scale;
  __shared__ __align__(16) uint8_t kv_slots[2][D / kFp8Panel][kTile * kFp8Panel];
  struct alignas(16) PackedP {
    U2 words[2];
  };
  __shared__ PackedP p_packed[kTile / 8][kHeads];
  U2 qreg[D / 32];
  #pragma unroll
  for (int d = 0; d < D / 32; ++d) {
    qreg[d] = *reinterpret_cast<const U2*>(q + d * 32 + col * 2);
  }
  F4 output[kOutputWidth / 16] = {};
  float m = -INFINITY, sum = 0.f;
  const int lane_key = lane & (kTile - 1);
  int first_tile = 0;
  int next_id = indices[lane_key];
  const uint8_t* panel_bases[D / kFp8Panel];
  #pragma unroll
  for (int panel = 0; panel < D / kFp8Panel; ++panel) {
    const uint8_t* panel_base = a.kv + panel * kFp8Panel;
    if (panel != 0) asm volatile("" : "+s"(panel_base));
    panel_bases[panel] = panel_base;
  }

  const auto copy_kv_tile = [&](auto& panels, int lane_id) {
    constexpr int kBytesPerLoad = 16;
    constexpr int kVectorsPerRow = kFp8Panel / kBytesPerLoad;
    constexpr int kKeysPerCopy = 128 / kVectorsPerRow;
    const int key0 = t / kVectorsPerRow;
    const int key1 = key0 + kKeysPerCopy;
    const int dst_dim = (t % kVectorsPerRow) * kBytesPerLoad;
    int id0 = int(__builtin_mxc_bsm_bpermute(key0 * 4, uint32_t(lane_id)));
    int id1 = int(__builtin_mxc_bsm_bpermute(key1 * 4, uint32_t(lane_id)));
    asm volatile("" : "+r"(id0), "+r"(id1));
    #pragma unroll
    for (int k = 0; k < kTile; k += kKeysPerCopy) {
      const int key = key0 + k;
      const int id = k == 0 ? id0 : id1;
      const int src_dim = dst_dim ^ main_fp8_kv_row_swizzle(key);
      const uint32_t offset = uint32_t(id) < uint32_t(rows) ? uint32_t(id) * D + uint32_t(src_dim) : 0u;
      #pragma unroll
      for (int panel = 0; panel < D / kFp8Panel; ++panel) {
        const auto* src = panel_bases[panel] + offset;
        auto* dst = &panels[panel][key * kFp8Panel + dst_dim];
        constexpr int kUnsignedLessThan = 36;
        __builtin_mxc_ldg_b128_bsm_predicator(dst, const_cast<uint8_t*>(src), 0,
                                             true, true, false, true, id, rows, kUnsignedLessThan);
      }
    }
  };

  // Both waves read the same index row. The early return is uniform in the CTA.
  bool has_valid_key = __ballot_sync(kWave, uint32_t(next_id) < uint32_t(rows)) != 0;
  while (!has_valid_key && first_tile + kTile < topk) {
    first_tile += kTile;
    next_id = indices[first_tile + lane_key];
    has_valid_key = __ballot_sync(kWave, uint32_t(next_id) < uint32_t(rows)) != 0;
  }
  if (!has_valid_key) {
    const uint64_t zero = 0;
    #pragma unroll
    for (int d = 0; d < kOutputWidth; d += 16) {
      auto* dst = reinterpret_cast<OutputWord*>(a.out + query * kV + output_offset + d + col);
      *dst = zero;
    }
    if (output_partition == 0 && col == 0) {
      a.max_logits[query] = -INFINITY;
      a.lse[query] = INFINITY;
    }
    return;
  }

  copy_kv_tile(kv_slots[(first_tile / kTile) & 1], next_id);
  bool use_skip_qk = false;
  if constexpr (ProbeAfterFirstValidTile) {
    // Require empty tiles at two offsets with the same parity to detect repeated gaps.
    constexpr int kDistantProbeTile = topk / kTile / 4;
    static_assert(kDistantProbeTile % 2 == 1);
    if (first_tile + kDistantProbeTile * kTile < topk) {
      const int probe_tile = lane < kTile ? 1 : kDistantProbeTile;
      const int probe = indices[first_tile + probe_tile * kTile + lane_key];
      const uint64_t bits = __ballot_sync(kWave, uint32_t(probe) < uint32_t(rows));
      use_skip_qk = uint32_t(bits) == 0 && uint32_t(bits >> 32) == 0;
    }
  } else if constexpr (AdaptiveQK) {
    const int probe = indices[kTile + lane];
    const uint64_t bits = __ballot_sync(kWave, uint32_t(probe) < uint32_t(rows));
    use_skip_qk = first_tile != 0 || uint32_t(bits) == 0 || uint32_t(bits >> 32) == 0;
  }

  __builtin_mxc_arrive(64 | 4096);
  __builtin_mxc_barrier_inst();

  if constexpr (AdaptiveQK) {
    const auto run_tiles = [&](auto skip_qk) {
      constexpr bool skip_empty_qk = decltype(skip_qk)::value;
#include "sparse_mla_q8kv8_mid_tile_loop.inl"
    };
    if (use_skip_qk) {
      run_tiles(std::true_type{});
    } else {
      run_tiles(std::false_type{});
    }
  } else {
    constexpr bool skip_empty_qk = SkipEmptyQK;
#include "sparse_mla_q8kv8_mid_tile_loop.inl"
  }
  float norm = sum == 0.f ? 0.f : kv_scale / sum;
  norm *= 1.f / kProbScale;
  struct alignas(8) BF16Output {
    __nv_bfloat16 values[4];
  };
  static_assert(sizeof(BF16Output) == 8);
  #pragma unroll
  for (int d = 0; d < kOutputWidth / 16; ++d) {
    const F4 values = output[d] * norm;
    const BF16Output packed{{__float2bfloat16_rn(values[0]), __float2bfloat16_rn(values[1]),
                             __float2bfloat16_rn(values[2]), __float2bfloat16_rn(values[3])}};
    OutputWord word;
    __builtin_memcpy(&word, &packed, sizeof(word));
    auto* dst = reinterpret_cast<OutputWord*>(a.out + query * kV + output_offset + d * 16 + col);
    *dst = word;
  }
  if (output_partition == 0 && col == 0) {
    a.max_logits[query] = m;
    a.lse[query] = sum == 0.f ? INFINITY : m + logf(sum);
  }
#else
  // The BF16 fallback computes the whole output from one V partition.
  if constexpr (OutputPartitions > 1) {
    if (blockIdx.z != 0) return;
  }
  prefill_body<512, false>(a, /*packed_grid=*/true);
#endif
}


__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_mid_pipeline_adaptive_qk(Args a) {
  prefill_mid_pipeline_body<true, 1, false, true, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_mid_pipeline_prefetch_p(Args a) {
  prefill_mid_pipeline_body<true, 1, false, true, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_mid_pipeline_relative_probe(Args a) {
  prefill_mid_pipeline_body<true, 1, false, true, true, true, true>(a);
}



__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_pipeline_skip_full(Args a) {
  prefill_mid_pipeline_body<true, 1, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_pipeline_skip_half(Args a) {
  prefill_mid_pipeline_body<true, 2, true>(a);
}

__global__ __launch_bounds__(128) void prefill_fp8_qk_pv_pipeline_skip_quarter(Args a) {
  prefill_mid_pipeline_body<true, 4, true>(a);
}

void launch(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
            const at::Tensor& q_scale, const at::Tensor& kv_scale,
            const at::Tensor* sink, const at::Tensor* length,
            const at::Tensor& out, const at::Tensor& max_logits, const at::Tensor& lse,
            int64_t sq, int64_t skv, int64_t hq, int64_t hkv, int64_t dqk,
            int64_t dv, int64_t topk, double sm_scale, int64_t cuda_stream) {
  TORCH_CHECK(q.is_cuda(), "sparse_prefill_q8kv8: expected CUDA tensors");
  TORCH_CHECK(sq >= 0 && sq <= INT_MAX && skv >= 0 && skv <= INT_MAX &&
              hq > 0 && hq % 64 == 0 && hq / kHeads <= 65535 && hkv == 1 &&
              (dqk == 512 || dqk == 576) && dv == kV && topk > 0 &&
              topk <= INT_MAX - kTile && topk % 128 == 0 && std::isfinite(sm_scale),
              "sparse_prefill_q8kv8: invalid dimensions or attention scale");
  auto check = [&](const at::Tensor& x, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(x.device() == q.device() && x.scalar_type() == dtype &&
                x.is_contiguous() && x.sizes() == shape,
                "sparse_prefill_q8kv8: invalid tensor; expected shape ", shape,
                " and dtype ", dtype, " on ", q.device());
  };
  check(q, at::kFloat8_e4m3fn, {sq, hq, dqk});
  check(kv, at::kFloat8_e4m3fn, {skv, hkv, dqk});
  check(indices, at::kInt, {sq, hkv, topk});
  check(out, at::kBFloat16, {sq, hq, dv});
  check(max_logits, at::kFloat, {sq, hq});
  check(lse, at::kFloat, {sq, hq});
  check(q_scale, at::kFloat, q_scale.sizes());
  check(kv_scale, at::kFloat, kv_scale.sizes());
  TORCH_CHECK(q_scale.numel() == 1 && kv_scale.numel() == 1, "expected scalar Q and KV scales");
  if (sink) check(*sink, at::kFloat, {hq});
  if (length) check(*length, at::kInt, {sq});
  for (const auto* dst : {&out, &max_logits, &lse}) {
    for (const auto* src : {&q, &kv, &indices, &q_scale, &kv_scale, sink, length}) {
      if (src) at::assert_no_overlap(*dst, *src);
    }
  }
  at::assert_no_overlap(out, max_logits);
  at::assert_no_overlap(out, lse);
  at::assert_no_overlap(max_logits, lse);
  if (sq == 0) return;
  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  Args a{static_cast<const uint8_t*>(q.data_ptr()), static_cast<const uint8_t*>(kv.data_ptr()),
         indices.data_ptr<int32_t>(), length ? length->data_ptr<int32_t>() : nullptr,
         q_scale.data_ptr<float>(), kv_scale.data_ptr<float>(), sink ? sink->data_ptr<float>() : nullptr,
         static_cast<__nv_bfloat16*>(out.data_ptr()), max_logits.data_ptr<float>(), lse.data_ptr<float>(),
         int(skv), int(hq), int(topk), float(sm_scale)};
  const dim3 grid(sq, hq / kHeads);
  if (dqk == 512) {
    const bool aligned_q = reinterpret_cast<uintptr_t>(a.q) % alignof(U2) == 0;
    const bool aligned_kv = reinterpret_cast<uintptr_t>(a.kv) % 16 == 0;
    const bool aligned_out = reinterpret_cast<uintptr_t>(a.out) % 8 == 0;
    if (hq == 64 && aligned_q && aligned_kv && aligned_out && sq <= 1024 &&
        topk == 2176 && skv == kMainKVRows && !length && !sink) {
      const dim3 packed_grid(grid.y, grid.x);
      // Use fewer V partitions as Sq grows to limit repeated KV gathers.
      if (sq <= 6) {
        prefill_fp8_qk_pv_pipeline_skip_quarter<<<dim3(grid.y, grid.x, 4), 128, 0, stream>>>(a);
      } else if (sq <= 8) {
        prefill_fp8_qk_pv_pipeline_skip_half<<<dim3(grid.y, grid.x, 2), 128, 0, stream>>>(a);
      } else if (sq <= 14) {
        prefill_fp8_qk_pv_pipeline_skip_full<<<packed_grid, 128, 0, stream>>>(a);
      } else if (sq <= 15) {
        prefill_fp8_qk_pv_mid_pipeline_prefetch_p<<<packed_grid, 128, 0, stream>>>(a);
      } else if (sq <= 16) {
        prefill_fp8_qk_pv_mid_pipeline_relative_probe<<<packed_grid, 128, 0, stream>>>(a);
      } else if (sq <= 28) {
        prefill_fp8_qk_pv_mid_pipeline_adaptive_qk<<<packed_grid, 128, 0, stream>>>(a);
      } else if (sq < 256) {
        prefill_fp8_qk_pv_small_shape<<<packed_grid, 128, 0, stream>>>(a);
      } else {
        prefill_fp8_qk_pv_main_shape<<<packed_grid, 128, 0, stream>>>(a);
      }
    } else if (hq == 64 && aligned_q) {
      if (a.rows > 0 && reinterpret_cast<uintptr_t>(a.kv) % 16 == 0) {
        constexpr int64_t kMaxRowsFor32BitKV = (int64_t{1} << 32) / 512;
        // Short fixed-width rows benefit from gathering both 32-key tiles together.
        if (a.length == nullptr && topk <= 256 && sq >= 128 && sq <= 1024) {
          if (reinterpret_cast<uintptr_t>(a.out) % 8 == 0) {
            prefill_fp8_qk_pv_gather64_store64<<<grid, 128, 0, stream>>>(a);
          } else {
            prefill_fp8_qk_pv_gather64<<<grid, 128, 0, stream>>>(a);
          }
        } else if (a.length == nullptr && topk == 2176 && sq >= 256 && sq <= 1024) {
          const dim3 packed_grid(grid.y, grid.x);
          if (skv <= kMaxRowsFor32BitKV) {
            if (reinterpret_cast<uintptr_t>(a.out) % 8 == 0) {
              prefill_fp8_qk_pv_packed_p_store64<<<packed_grid, 128, 0, stream>>>(a);
            } else {
              prefill_fp8_qk_pv_packed_p_offset32<<<packed_grid, 128, 0, stream>>>(a);
            }
          } else {
            prefill_fp8_qk_pv_packed_p<<<packed_grid, 128, 0, stream>>>(a);
          }
        } else if (a.length != nullptr && topk == 2176 && sq >= 256 && sq <= 1024 &&
                   reinterpret_cast<uintptr_t>(a.out) % 8 == 0) {
          if (skv <= kMaxRowsFor32BitKV) {
            prefill_fp8_qk_pv_wave_indices_store64_offset32<<<grid, 128, 0, stream>>>(a);
          } else {
            prefill_fp8_qk_pv_wave_indices_store64<<<grid, 128, 0, stream>>>(a);
          }
        } else {
          prefill_fp8_qk_pv_wave_indices<<<grid, 128, 0, stream>>>(a);
        }
      } else {
        prefill_fp8_qk_pv<<<grid, 128, 0, stream>>>(a);
      }
    } else {
      prefill<512><<<grid, 128, 0, stream>>>(a);
    }
  } else {
    prefill<576><<<grid, 128, 0, stream>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

void sparse_prefill_q8kv8_dispatch(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    const at::Tensor& q_scale, const at::Tensor& kv_scale,
    const at::Tensor& out, const at::Tensor& max_logits, const at::Tensor& lse,
    int64_t s_q, int64_t s_kv, int64_t h_q, int64_t h_kv, int64_t d_qk,
    int64_t d_v, int64_t topk, double sm_scale, int64_t cuda_stream) {
    launch(q, kv, indices, q_scale, kv_scale, nullptr, nullptr,
           out, max_logits, lse, s_q, s_kv, h_q, h_kv, d_qk, d_v, topk, sm_scale, cuda_stream);
}

void sparse_prefill_q8kv8_dispatch_full(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    const at::Tensor& q_scale, const at::Tensor& kv_scale,
    const at::Tensor& attn_sink,
    const at::Tensor& topk_length,
    const at::Tensor& out, const at::Tensor& max_logits, const at::Tensor& lse,
    int64_t s_q, int64_t s_kv, int64_t h_q, int64_t h_kv, int64_t d_qk,
    int64_t d_v, int64_t topk, double sm_scale, int64_t cuda_stream) {
    launch(q, kv, indices, q_scale, kv_scale, &attn_sink, &topk_length,
           out, max_logits, lse, s_q, s_kv, h_q, h_kv, d_qk, d_v, topk, sm_scale, cuda_stream);
}

void sparse_prefill_q8kv8_dispatch_topk_length(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    const at::Tensor& q_scale, const at::Tensor& kv_scale,
    const at::Tensor& topk_length,
    const at::Tensor& out, const at::Tensor& max_logits, const at::Tensor& lse,
    int64_t s_q, int64_t s_kv, int64_t h_q, int64_t h_kv, int64_t d_qk,
    int64_t d_v, int64_t topk, double sm_scale, int64_t cuda_stream) {
    launch(q, kv, indices, q_scale, kv_scale, nullptr, &topk_length,
           out, max_logits, lse, s_q, s_kv, h_q, h_kv, d_qk, d_v, topk, sm_scale, cuda_stream);
}
