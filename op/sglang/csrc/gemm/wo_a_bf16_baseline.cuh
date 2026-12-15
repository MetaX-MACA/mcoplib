// C500 production copy of the verified independent GEMM family.
#if defined(__MACACC__)
// Standalone device copy of retained production G0 68708d4f. No ATen/pybind.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace wo_a_bf16_baseline_c500 {

constexpr int kGroups = 8;
constexpr int kRank = 1024;
constexpr int kDim = 4096;
// V31 control geometry: R96/K256/384 threads, T1 R64/K128/512 threads.
// Ordinary launch has no global residency limit. This is not an optimized
// replacement for the matching mcBLAS family; first measure the core gap.
constexpr int kRows = 96;
constexpr int kK = 256;
constexpr int kThreads = 384;
constexpr int kGemvBlocks = 128;
constexpr int kTilesPerGroup = (kRank + kRows - 1) / kRows;
constexpr int kBlocks = kGroups * kTilesPerGroup;

// Raw BF16 bits, using the same builtin operand ABI as the existing generated
// BF16 attention kernels. These vectors never convert BF16 values to FP16.
using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Word4 = uint32_t __attribute__((ext_vector_type(4)));

template <int Tokens, int Parts>
__device__ __forceinline__ int weight_offset(int row, int column) {
  // Six 16-row wave tiles; rotate each row's 8-element K packs by its
  // fragment lane. This is a bijective extension of the 4m XOR layout.
  const int physical_row = (row % 6) * 16 + row / 6;
  return physical_row * kK + (column ^ (((row / 6) & 7) * 8));
}

template <int Tokens, int Parts>
__device__ __forceinline__ int input_offset(int token, int column) {
  return token * kK + (column ^ ((token & 7) * 8));
}

__device__ __forceinline__ Word4 load_weight_pack(
    const __nv_bfloat16* weight, int group, int first_row,
    int row, int base, int column) {
  Word4 value = {};
  if (first_row + row < kRank) {
    const auto* src = weight + (int64_t(group) * kRank + first_row + row) * kDim + base + column;
    value = *reinterpret_cast<const Word4*>(src);
  }
  return value;
}

// Prefetch already-rotated raw BF16 without changing the source layout.
__device__ __forceinline__ Word4 load_input_pack(
    const __nv_bfloat16* x, int tokens, int group, int base, int pack,
    int64_t stride_t, int64_t stride_g) {
  const int token = pack / (kK / 8);
  const int column = (pack % (kK / 8)) * 8;
  Word4 value = {};
  if (token < tokens) {
    const auto* src = x + int64_t(token) * stride_t + int64_t(group) * stride_g + base + column;
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
      value = *reinterpret_cast<const Word4*>(src);
    } else {
#pragma unroll
      for (int pair = 0; pair < 4; ++pair)
        value[pair] = uint32_t(__bfloat16_as_ushort(src[2 * pair]))
            | (uint32_t(__bfloat16_as_ushort(src[2 * pair + 1])) << 16);
    }
  }
  return value;
}

template <int Tokens, int Parts = 1, bool VectorLds = false>
__global__ __launch_bounds__(Tokens == 1 ? 512 : kThreads) void kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int tokens,
    int64_t stride_t,
    int64_t stride_g,
    int64_t stride_y_t,
    int64_t stride_y_g) {
  static_assert(Tokens == 1 || Tokens == 16 || Tokens == 32);
  static_assert(Parts == 1 || Parts == 2 || Parts == 4);
  static_assert(Tokens != 1 || Parts == 1);
  constexpr int kRows = Tokens == 1 ? 64 : wo_a_bf16_baseline_c500::kRows;
  constexpr int kK = Tokens == 1 ? 128 : wo_a_bf16_baseline_c500::kK;
  constexpr int kThreads = Tokens == 1 ? 512 : wo_a_bf16_baseline_c500::kThreads;
  constexpr int kTilesPerGroup = (kRank + kRows - 1) / kRows;
  constexpr int kNTiles = Tokens == 1 ? 1 : Tokens / 16;
  constexpr int kGemvRows = Tokens == 1 ? kRows / (kThreads / 64) : 1;
  constexpr int kStageBytes = Tokens == 1 ? kDim * sizeof(__nv_bfloat16)
                                        : (kRows + Tokens) * kK * sizeof(__nv_bfloat16);
  __shared__ __align__(32) unsigned char storage[kStageBytes];
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int group = blockIdx.x / kTilesPerGroup;
  const int first_row = (blockIdx.x % kTilesPerGroup) * kRows;
  Float4 accum[Parts][kNTiles];
#pragma unroll
  for (int p = 0; p < Parts; ++p) {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) accum[p][n] = Float4{0, 0, 0, 0};
  }
  float even[kGemvRows] = {};
  float odd[kGemvRows] = {};

  if constexpr (Tokens == 1) {
    // Native T=1 loads weights directly into registers. Input is shared
    // once per CTA, avoiding shared weight staging and K-loop barriers.
    // Keep the original descending panels, independent even/odd FMA chains,
    // and the input BF16 bits.
    const auto* input = x + int64_t(group) * stride_g;
    const auto* weights = weight + (int64_t(group) * kRank + first_row) * kDim;
    const bool packed_weight = (reinterpret_cast<uintptr_t>(weight) & 3) == 0;
    // Publish each input value once per CTA, then reuse its BF16 bits
    // across all eight GEMV waves. No CTA barrier is needed inside K.
    static_assert(kThreads * 8 == kDim);
    auto* shared_input = reinterpret_cast<__nv_bfloat16*>(storage);
    const int input_column = tid * 8;
    const auto* src = input + input_column;
    Word4 input_pack = {};
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
      input_pack = *reinterpret_cast<const Word4*>(src);
    } else {
#pragma unroll
      for (int pair = 0; pair < 4; ++pair)
        input_pack[pair] = uint32_t(__bfloat16_as_ushort(src[2 * pair]))
            | (uint32_t(__bfloat16_as_ushort(src[2 * pair + 1])) << 16);
    }
    *reinterpret_cast<Word4*>(shared_input + input_column) = input_pack;
    __syncthreads();
    for (int stage = 0; stage < kDim / kK; ++stage) {
      const int column = kDim - (stage + 1) * kK + lane * 2;
      const uint32_t input_pair = *reinterpret_cast<const uint32_t*>(shared_input + column);
      const float x_even = __uint_as_float(input_pair << 16);
      const float x_odd = __uint_as_float(input_pair & 0xffff0000u);
#pragma unroll
      for (int r = 0; r < kGemvRows; ++r) {
        const auto* w = weights + (wave * kGemvRows + r) * kDim + column;
        float w_even, w_odd;
        if (packed_weight) {
          const uint32_t bits = *reinterpret_cast<const uint32_t*>(w);
          w_even = __uint_as_float(bits << 16);
          w_odd = __uint_as_float(bits & 0xffff0000u);
        } else {
          w_even = __bfloat162float(w[0]);
          w_odd = __bfloat162float(w[1]);
        }
        // Pack the two independent FP32 FMA chains without merging them.
        const Float2 sums = __builtin_mxc_pk_fma_f32(
            Float2{w_even, w_odd}, Float2{x_even, x_odd},
            Float2{even[r], odd[r]});
        even[r] = sums[0];
        odd[r] = sums[1];
      }
    }
  } else {
    auto* sw = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* sx = sw + kRows * kK;

    // Keep the next weight panel in registers. The current panel has already
    // reached shared memory before these registers are reused by its successor.
    // Misaligned contiguous views retain the original scalar loading path.
    constexpr int kWeightVectors = kRows * kK / (8 * kThreads);
    static_assert(kRows * kK % (8 * kThreads) == 0);
    static_assert(kWeightVectors == 8);
    const bool aligned_weight = (reinterpret_cast<uintptr_t>(weight) & 15) == 0;
    // Eight named vectors hold one K256 panel without an addressable array.
    Word4 weight0 = {}, weight1 = {}, weight2 = {}, weight3 = {};
    Word4 weight4 = {}, weight5 = {}, weight6 = {}, weight7 = {};
    if (aligned_weight) {
#pragma unroll
      for (int i = 0; i < kWeightVectors; ++i) {
        const int v = tid + i * kThreads;
        const int row = v / (kK / 8);
        const int column = (v % (kK / 8)) * 8;
        const int base = Tokens == 1 ? kDim - kK : 0;
        const Word4 value = load_weight_pack(weight, group, first_row, row, base, column);
        if (i == 0) weight0 = value;
        else if (i == 1) weight1 = value;
        else if (i == 2) weight2 = value;
        else if (i == 3) weight3 = value;
        else if (i == 4) weight4 = value;
        else if (i == 5) weight5 = value;
        else if (i == 6) weight6 = value;
        else weight7 = value;
      }
    }

    constexpr int kInputVectors = (Tokens * kK + 8 * kThreads - 1) / (8 * kThreads);
    static_assert(kInputVectors == 2 || kInputVectors == 3);
    // Named vectors keep raw X live across the K loop without an addressable
    // array. The current panel is published before these become next-panel X.
    Word4 input0 = load_input_pack(x, tokens, group, 0, tid, stride_t, stride_g);
    Word4 input1 = load_input_pack(x, tokens, group, 0, tid + kThreads, stride_t, stride_g);
    Word4 input2 = {};
    if constexpr (kInputVectors == 3)
      input2 = load_input_pack(x, tokens, group, 0, tid + 2 * kThreads, stride_t, stride_g);

    // The CTA barrier protects both first consumption and staging-buffer reuse.
    for (int stage = 0; stage < kDim / kK; ++stage) {
      const int base = Tokens == 1 ? kDim - (stage + 1) * kK : stage * kK;
#pragma unroll
      for (int i = 0; i < kWeightVectors; ++i) {
        const int v = tid + i * kThreads;
        const int row = v / (kK / 8);
        const int column = (v % (kK / 8)) * 8;
        auto* dst = sw + weight_offset<Tokens, Parts>(row, column);
        if (aligned_weight) {
          const Word4 value = i == 0 ? weight0 : i == 1 ? weight1 : i == 2 ? weight2
              : i == 3 ? weight3 : i == 4 ? weight4 : i == 5 ? weight5 : i == 6 ? weight6 : weight7;
          *reinterpret_cast<Word4*>(dst) = value;
        } else if (first_row + row < kRank) {
          const auto* src = weight + (int64_t(group) * kRank + first_row + row) * kDim + base + column;
#pragma unroll
          for (int e = 0; e < 8; ++e) dst[e] = src[e];
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) dst[e] = __ushort_as_bfloat16(0);
        }
      }
      // Publish raw X_rot bits into the original shared layout.
#pragma unroll
      for (int i = 0; i < kInputVectors; ++i) {
        const int pack = tid + i * kThreads;
        if (pack >= Tokens * kK / 8) continue;
        const int token = pack / (kK / 8);
        const int column = (pack % (kK / 8)) * 8;
        const Word4 input_pack = i == 0 ? input0 : i == 1 ? input1 : input2;
        const int offset = input_offset<Tokens, Parts>(token, column);
        *reinterpret_cast<Word4*>(sx + offset) = input_pack;
      }
      __syncthreads();
      // Issue independent global reads after the publish barrier so they can
      // overlap this stage's shared loads and MMA/GEMV. The closing barrier
      // still protects shared readers before the next iteration's publication.
      if (aligned_weight && stage + 1 < kDim / kK) {
#pragma unroll
        for (int i = 0; i < kWeightVectors; ++i) {
          const int v = tid + i * kThreads;
          const int row = v / (kK / 8);
          const int column = (v % (kK / 8)) * 8;
          const int next_base = Tokens == 1 ? kDim - (stage + 2) * kK : (stage + 1) * kK;
          const Word4 value = load_weight_pack(weight, group, first_row, row, next_base, column);
          if (i == 0) weight0 = value;
          else if (i == 1) weight1 = value;
          else if (i == 2) weight2 = value;
          else if (i == 3) weight3 = value;
          else if (i == 4) weight4 = value;
          else if (i == 5) weight5 = value;
          else if (i == 6) weight6 = value;
          else weight7 = value;
        }
      }
      if (stage + 1 < kDim / kK) {
        const int next_base = (stage + 1) * kK;
        input0 = load_input_pack(x, tokens, group, next_base, tid, stride_t, stride_g);
        input1 = load_input_pack(x, tokens, group, next_base, tid + kThreads, stride_t, stride_g);
        if constexpr (kInputVectors == 3)
          input2 = load_input_pack(x, tokens, group, next_base, tid + 2 * kThreads, stride_t, stride_g);
      }
      // One 16-row MMA tile per wave, six waves per R96 output tile.
      // Retain each output's K32/partial order across the wider K256 panels.
      if constexpr (VectorLds) {
        // Adjacent K halves are contiguous after the shared XOR swizzle.
        // Load both halves once; each output retains its original two-MMA order.
        static_assert(Tokens != 1);
#pragma unroll
        for (int chunk = 0; chunk < kK / 32; ++chunk) {
          const int row = (lane & 15) * 6 + wave;
          const int k_fragment = chunk * 32 + (lane >> 4) * 8;
          const Bf16x8 w = *reinterpret_cast<const Bf16x8*>(
              sw + weight_offset<Tokens, Parts>(row, k_fragment));
          const Bf16x4 w0 = __builtin_shufflevector(w, w, 0, 1, 2, 3);
          const Bf16x4 w1 = __builtin_shufflevector(w, w, 4, 5, 6, 7);
#pragma unroll
          for (int n = 0; n < kNTiles; ++n) {
            const Bf16x8 input = *reinterpret_cast<const Bf16x8*>(
                sx + input_offset<Tokens, Parts>(n * 16 + (lane & 15), k_fragment));
            const Bf16x4 x0 = __builtin_shufflevector(input, input, 0, 1, 2, 3);
            const Bf16x4 x1 = __builtin_shufflevector(input, input, 4, 5, 6, 7);
            // Preserve the existing 2m drain order on odd output rows.
            // Parts2/4 fold this condition to false at compile time.
            const bool reverse = Parts == 1 && (row & 1)
                && stage == kDim / kK - 1 && chunk == kK / 32 - 1;
            accum[chunk % Parts][n] = __builtin_mxc_mma_16x16x16bf16(
                reverse ? x1 : x0, reverse ? w1 : w0, accum[chunk % Parts][n]);
            accum[chunk % Parts][n] = __builtin_mxc_mma_16x16x16bf16(
                reverse ? x0 : x1, reverse ? w0 : w1, accum[chunk % Parts][n]);
          }
        }
      } else {
#pragma unroll
      for (int chunk = 0; chunk < kK / 32; ++chunk) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = (lane & 15) * 6 + wave;
          const int consume_half = Parts == 1 && (row & 1)
                  && stage == kDim / kK - 1 && chunk == kK / 32 - 1
              ? half ^ 1 : half;
          const int k_fragment = chunk * 32 + consume_half * 4 + (lane >> 4) * 8;
          const Bf16x4 w = *reinterpret_cast<const Bf16x4*>(
              sw + weight_offset<Tokens, Parts>(row, k_fragment));
#pragma unroll
          for (int n = 0; n < kNTiles; ++n) {
            const Bf16x4 input = *reinterpret_cast<const Bf16x4*>(
                sx + input_offset<Tokens, Parts>(n * 16 + (lane & 15), k_fragment));
            accum[chunk % Parts][n] = __builtin_mxc_mma_16x16x16bf16(
                input, w, accum[chunk % Parts][n]);
          }
        }
      }
      }
      __syncthreads();
    }
  }

  // Direct BF16 diagnostic output in the reference GEMM output strides.
  if constexpr (Tokens == 1) {
    constexpr uint64_t mask = 0xffffffffffffffffull;
#pragma unroll
    for (int r = 0; r < kGemvRows; ++r) {
      float sum = even[r] + odd[r];
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1)
        sum = sum + __shfl_down_sync_16(mask, sum, delta);
      const float p16 = __shfl_sync(mask, sum, 16, 64);
      const float p32 = __shfl_sync(mask, sum, 32, 64);
      const float p48 = __shfl_sync(mask, sum, 48, 64);
      // Original GEMV: group0 + ((group48 + group32) + group16).
      const float other = (p48 + p32) + p16;
      const float result = sum + other;
      if (lane == 0)
        y[int64_t(group) * stride_y_g + first_row + wave * kGemvRows + r] = __float2bfloat16_rn(result);
    }
  } else {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int token = n * 16 + (lane >> 4) * 4 + e;
        const int row = (lane & 15) * 6 + wave;
        float result;
        if constexpr (Parts == 1) {
          result = accum[0][n][e];
        } else if constexpr (Parts == 4) {
          // MC first exchanges wave^128, then wave^64: (p0+p2)+(p1+p3).
          const float even_part = __fadd_rn(accum[0][n][e], accum[2][n][e]);
          const float odd_part = __fadd_rn(accum[1][n][e], accum[3][n][e]);
          result = __fadd_rn(even_part, odd_part);
        } else {
          result = __fadd_rn(accum[0][n][e], accum[1][n][e]);
        }
        if (token < tokens && first_row + row < kRank)
          y[int64_t(token) * stride_y_t + int64_t(group) * stride_y_g + first_row + row]
              = __float2bfloat16_rn(result);
      }
    }
  }
}

} // namespace wo_a_bf16_baseline_c500

#endif
