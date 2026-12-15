// C500 WO-A + INT8 small/medium-T baseline, derived from the validated
// per-shape GEMM/quant implementation with optional T1 RoPE coupling.
// Shared loads and layout helpers come from the retained BF16 GEMM core.
#pragma once
#include "wo_a_bf16_baseline.cuh"
#include "wo_a_invrope_inplace.cuh"
#if defined(__MACACC__)
namespace wo_a_int8_c500 {
using namespace wo_a_bf16_baseline_c500;

template <int Tokens, int Parts, bool LocalAmax, bool FuseRoPE>
__device__ __forceinline__ void wo_a_body(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q,
    float* __restrict__ scales,
    float* __restrict__ maxima,
    int tokens,
    int64_t stride_t,
    int64_t stride_g,
    const float* freqs_real,
    const int64_t* positions) {
  static_assert(!FuseRoPE || (Tokens == 1 && Parts == 1 && !LocalAmax));
  static_assert(Tokens == 1 || Tokens == 16 || Tokens == 32);
  static_assert(Parts == 1 || Parts == 2 || Parts == 4);
  static_assert(Tokens != 1 || Parts == 1);
  static_assert(!LocalAmax || Tokens == 16);
  constexpr int kRows = Tokens == 1 ? 64 : wo_a_bf16_baseline_c500::kRows;
  constexpr int kK = Tokens == 1 ? 128 : wo_a_bf16_baseline_c500::kK;
  constexpr int kThreads = Tokens == 1 ? 512 : wo_a_bf16_baseline_c500::kThreads;
  constexpr int kTilesPerGroup = (kRank + kRows - 1) / kRows;
  constexpr int kBlocks = kGroups * kTilesPerGroup;
  constexpr int kOutputStride = kRows + 2;
  constexpr int kNTiles = Tokens == 1 ? 1 : Tokens / 16;
  constexpr int kGemvRows = Tokens == 1 ? kRows / (kThreads / 64) : 1;
  constexpr int kStageBytes = Tokens == 1 ? kDim * sizeof(__nv_bfloat16)
                                        : (kRows + Tokens) * kK * sizeof(__nv_bfloat16);
  static_assert(Tokens * kOutputStride * sizeof(__nv_bfloat16) <= kStageBytes);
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
    // Native T=1 loads weights directly into registers. BF16 input is shared
    // once per CTA, avoiding shared weight staging and K-loop barriers.
    // Keep the original descending panels, independent even/odd FMA chains,
    // and consume the BF16 inverse-RoPE output from the input publisher.
    const auto* input = x + int64_t(group) * stride_g;
    const auto* weights = weight + (int64_t(group) * kRank + first_row) * kDim;
    // The four-Tensor fused entry rejects weight pointers not aligned to
    // 16 bytes before this kernel is launched. Specialize only that path;
    // legacy two-op entries retain their original runtime alignment guard.
    const bool packed_weight = FuseRoPE || (reinterpret_cast<uintptr_t>(weight) & 3) == 0;
    // Publish each BF16 input pack once per CTA, then reuse its bits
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
    if constexpr (FuseRoPE) {
      // Each aligned pack is wholly NoPE or wholly inside one head's RoPE
      // window. Rotate once per CTA publication, before any GEMV consumer.
      if ((input_column & 511) >= 448) {
        const float* frequency = freqs_real + positions[0] * 64 + (input_column & 63);
        input_pack[0] = wo_a_invrope_inplace_c500::rotate_pair(input_pack[0], frequency);
        input_pack[1] = wo_a_invrope_inplace_c500::rotate_pair(input_pack[1], frequency + 2);
        input_pack[2] = wo_a_invrope_inplace_c500::rotate_pair(input_pack[2], frequency + 4);
        input_pack[3] = wo_a_invrope_inplace_c500::rotate_pair(input_pack[3], frequency + 6);
      }
    }
    *reinterpret_cast<Word4*>(shared_input + input_column) = input_pack;
    __syncthreads();
    // Preserve the one-panel supply window when the packed-only path is
    // specialized; a two-panel compiler unroll regressed measured latency.
#pragma nounroll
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
    // All waves must finish reading X before the epilogue reuses storage.
    __syncthreads();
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
      // Publish caller-provided BF16 packs without any additional rounding.
#pragma unroll
      for (int i = 0; i < kInputVectors; ++i) {
        const int pack = tid + i * kThreads;
        if (pack >= Tokens * kK / 8) continue;
        const int token = pack / (kK / 8);
        const int column = (pack % (kK / 8)) * 8;
        Word4 input_pack = i == 0 ? input0 : i == 1 ? input1 : input2;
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
      // V39: transfer the validated G0 contiguous fragment-pair loads.
      // Each output retains its original K32/partial and final 2m drain order.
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
          const bool reverse = Parts == 1 && (row & 1)
              && stage == kDim / kK - 1 && chunk == kK / 32 - 1;
          accum[chunk % Parts][n] = __builtin_mxc_mma_16x16x16bf16(
              reverse ? x1 : x0, reverse ? w1 : w0, accum[chunk % Parts][n]);
          accum[chunk % Parts][n] = __builtin_mxc_mma_16x16x16bf16(
              reverse ? x0 : x1, reverse ? w0 : w1, accum[chunk % Parts][n]);
        }
      }
      __syncthreads();
    }
  }

  // GEMV stores its results directly here; MMA reuses the staging allocation.
  // BF16 values have a token-major padded row layout for quantization.
  auto* values = reinterpret_cast<__nv_bfloat16*>(storage);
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
        values[wave * kGemvRows + r] = __float2bfloat16_rn(result);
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
        values[token * kOutputStride + row] = __float2bfloat16_rn(result);
      }
    }
  }
  __syncthreads();
  if constexpr (FuseRoPE) {
    // The existing CTA barrier publishes all 64 BF16-RN GEMV results.
    // Reduce this CTA's rows before grid1; the later CTA0 reduction across
    // 128 CTA maxima remains unchanged. Clamp each leaf to the same floor
    // first, so NaNs cannot survive into the full-wave XOR max tree.
    static_assert(Tokens == 1 && kRows == 64 && !LocalAmax);
    if (wave == 0) {
      float maximum = fmaxf(1e-10f, fabsf(__bfloat162float(values[lane])));
#pragma unroll
      for (int delta = 32; delta > 0; delta >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(
            uint64_t(-1), maximum, delta, 64));
      if (lane == 0) maxima[int(blockIdx.x) * tokens] = maximum;
    }
  } else {
    if (tid < tokens) {
      float maximum = 1e-10f;
      for (int r = 0; r < kRows; ++r)
        maximum = fmaxf(maximum, fabsf(__bfloat162float(values[tid * kOutputStride + r])));
      maxima[int(blockIdx.x) * tokens + tid] = maximum;
    }
  }

  // The host MUST use cooperative launch and enforce its residency bound.
  // SDK grid sync fences publishing writes and synchronizes all CTA threads.
  const auto grid = cooperative_groups::this_grid();
  grid.sync();
  if constexpr (FuseRoPE) {
    // All CTAs have finished reading the original x by this existing grid
    // barrier. Tile1 of each group owns its disjoint in-place tail update;
    // CTA0 remains free for scale reduction. The existing second grid fence
    // publishes both updates. GEMV consumers never observe a partial rotation.
    static_assert(kTilesPerGroup == 16);
    if ((blockIdx.x % kTilesPerGroup) == 1 && tid < (kDim / 512) * 32) {
      const int column = (tid >> 5) * 512 + 448 + 2 * (tid & 31);
      auto* pair = reinterpret_cast<unsigned*>(const_cast<__nv_bfloat16*>(x)
          + int64_t(group) * stride_g + column);
      const float* frequency = freqs_real + positions[0] * 64 + 2 * (tid & 31);
      *pair = wo_a_invrope_inplace_c500::rotate_pair(*pair, frequency);
    }
  }
  if constexpr (LocalAmax) {
    // Small T only: one wave per CTA reads the published tile maxima.
    // Adjacent lanes address adjacent tokens; XOR partners retain the same
    // token bits. Extra work is bounded to 2..8 tokens, with no full BF16
    // intermediate and no dependency on another CTA's inverse-scale store.
    if (wave == 0) {
      const int token_shift = tokens <= 2 ? 1 : tokens <= 4 ? 2 : 3;
      const int token_slots = 1 << token_shift;
      const int token = lane & (token_slots - 1);
      const int partition = lane >> token_shift;
      const int partitions = 64 >> token_shift;
      float maximum = 1e-10f;
      if (token < tokens) {
        for (int tile = partition; tile < kBlocks; tile += partitions)
          maximum = fmaxf(maximum, maxima[tile * tokens + token]);
      }
#pragma unroll
      for (int delta = 32; delta >= 2; delta >>= 1) {
        if (delta >= token_slots)
          maximum = fmaxf(maximum, __shfl_xor_sync(
              uint64_t(-1), maximum, delta, 64));
      }
      if (partition == 0 && token < tokens) {
        // Two BF16 padding entries form a disjoint, aligned FP32 slot.
        auto* inverse = reinterpret_cast<float*>(
            values + token * kOutputStride + kRows);
        *inverse = __fdiv_rn(127.0f, maximum);
        if (blockIdx.x == 0) scales[token] = __fdiv_rn(maximum, 127.0f);
      }
    }
    __syncthreads();
  } else {
    if constexpr (Tokens == 1) {
      // One complete wave in CTA0 covers all 128 published maxima. Retain
      // the existing second grid barrier to publish a single global inverse;
      // no replicated table scans, divisions, or extra CTA merge are needed.
      static_assert(kBlocks == 128);
      if (blockIdx.x == 0 && wave == 0) {
        const float first = maxima[lane];
        const float second = maxima[lane + 64];
        float maximum = fmaxf(1e-10f, fmaxf(first, second));
#pragma unroll
        for (int delta = 32; delta > 0; delta >>= 1)
          maximum = fmaxf(maximum, __shfl_xor_sync(
              uint64_t(-1), maximum, delta, 64));
        if (lane == 0) {
          maxima[kBlocks] = __fdiv_rn(127.0f, maximum);
          scales[0] = __fdiv_rn(maximum, 127.0f);
        }
      }
    } else {
      if (blockIdx.x == 0 && tid < tokens) {
        float maximum = 1e-10f;
        for (int tile = 0; tile < kBlocks; ++tile)
          maximum = fmaxf(maximum, maxima[tile * tokens + tid]);
        // Production Triton uses ordinary FP32 division. Explicit RN division
        // preserves that contract under the extension's --use_fast_math flags.
        // Compute once per token; the last scratch row publishes inverse scales.
        maxima[kBlocks * tokens + tid] = __fdiv_rn(127.0f, maximum);
        scales[tid] = __fdiv_rn(maximum, 127.0f);
      }
    }
    grid.sync();
  }
  for (int i = tid; i < tokens * kRows; i += kThreads) {
    const int token = i / kRows;
    const int row = i % kRows;
    const float inv_scale = LocalAmax
        ? *reinterpret_cast<const float*>(values + token * kOutputStride + kRows)
        : maxima[kBlocks * tokens + token];
    const float value = __bfloat162float(values[token * kOutputStride + row]);
    // Decode the rounded FP32 product to preserve the production multiply
    // boundary. Inlining roundf otherwise contracts its fractional subtraction
    // with this multiply. Normalized finite values are within [-127, 127],
    // so magnitudes >= 0.5 have a significand shift in [17, 24]. Integer
    // rounding below is half-away-from-zero, matching production libdevice.
    const uint32_t bits = __float_as_uint(value * inv_scale);
    const uint32_t magnitude = bits & 0x7fffffffu;
    int quantized = 0;
    if (magnitude >= 0x3f000000u) {
      const uint32_t shift = 150u - (magnitude >> 23);
      const uint32_t significand = (magnitude & 0x7fffffu) | 0x800000u;
      quantized = int((significand + (1u << (shift - 1))) >> shift);
      if (bits >> 31) quantized = -quantized;
    }
    if (first_row + row < kRank)
      q[int64_t(token) * (kGroups * kRank) + group * kRank + first_row + row] =
          static_cast<int8_t>(quantized);
  }
}


// Keep the existing device ABI for every already-qualified two-op path.
template <int Tokens, int Parts = 1, bool LocalAmax = false>
__global__ __launch_bounds__(Tokens == 1 ? 512 : kThreads) void wo_a_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q, float* __restrict__ scales, float* __restrict__ maxima,
    int tokens, int64_t stride_t, int64_t stride_g) {
  wo_a_body<Tokens, Parts, LocalAmax, false>(
      x, weight, q, scales, maxima, tokens, stride_t, stride_g, nullptr, nullptr);
}

__global__ __launch_bounds__(512) void invrope_wo_a_t1_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q, float* __restrict__ scales, float* __restrict__ maxima,
    int tokens, int64_t stride_t, int64_t stride_g,
    const float* __restrict__ freqs_real, const int64_t* __restrict__ positions) {
  wo_a_body<1, 1, false, true>(
      x, weight, q, scales, maxima, tokens, stride_t, stride_g, freqs_real, positions);
}

void launch_invrope_t1_quant(
    const at::Tensor& x, const at::Tensor& weight,
    const at::Tensor& freqs_real, const at::Tensor& positions,
    at::Tensor& q, at::Tensor& scales, at::Tensor& maxima,
    const cudaDeviceProp& properties) {
  TORCH_CHECK(properties.cooperativeLaunch, "device must support cooperative launch");
  const void* function = reinterpret_cast<const void*>(invrope_wo_a_t1_kernel);
  int active = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, function, 512, 0));
  TORCH_CHECK(active > 0 && int64_t(active) * properties.multiProcessorCount >= kGemvBlocks,
      "fused inverse RoPE WO-A INT8: cooperative grid exceeds residency capacity");
  auto* xp = reinterpret_cast<__nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* wp = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
  int8_t* qp = q.data_ptr<int8_t>(); float* sp = scales.data_ptr<float>();
  float* mp = maxima.data_ptr<float>(); int tokens = x.size(0);
  int64_t st = x.stride(0), sg = x.stride(1);
  const float* fp = freqs_real.data_ptr<float>();
  const int64_t* pp = positions.data_ptr<int64_t>();
  void* args[] = {&xp, &wp, &qp, &sp, &mp, &tokens, &st, &sg, &fp, &pp};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(function, dim3(kGemvBlocks), dim3(512),
      args, 0, at::cuda::getCurrentCUDAStream(x.get_device())));
}

template <int Tokens, int Parts = 1, bool LocalAmax = false>
void launch_quant(const at::Tensor& x,const at::Tensor& weight,
    at::Tensor& q,at::Tensor& scales,at::Tensor& maxima,
    const cudaDeviceProp& properties) {
  constexpr int threads=Tokens==1?512:wo_a_bf16_baseline_c500::kThreads;
  constexpr int blocks=Tokens==1?kGemvBlocks:wo_a_bf16_baseline_c500::kBlocks;
  const void* function=reinterpret_cast<const void*>(wo_a_kernel<Tokens,Parts,LocalAmax>);
  int active=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,function,threads,0));
  TORCH_CHECK(active>0 && int64_t(active)*properties.multiProcessorCount>=blocks,
      "fused WO-A INT8: cooperative grid exceeds residency capacity");
  const auto* xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* wp=reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
  int8_t* qp=q.data_ptr<int8_t>();float* sp=scales.data_ptr<float>();
  float* mp=maxima.data_ptr<float>();int tokens=x.size(0);
  int64_t st=x.stride(0),sg=x.stride(1);
  void* args[]={&xp,&wp,&qp,&sp,&mp,&tokens,&st,&sg};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(function,dim3(blocks),dim3(threads),args,0,
      at::cuda::getCurrentCUDAStream(x.get_device())));
}
} // namespace wo_a_int8_c500
#endif
