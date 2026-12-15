// Fixed-contract migration of SGLang deepseek_v4/rope.cuh inverse Q-only path.
#pragma once
#if defined(__MACACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace wo_a_invrope_inplace_c500 {
// Original logical warp mapping: four 32-thread heads per CTA (wave64 hardware).
constexpr int kThreads = 128;
constexpr int kHeadsPerBlock = 4;
constexpr int kHeads = 64;
constexpr int kHeadDim = 512;
constexpr int kRopeDim = 64;

// Shared by the T1 GEMV input publisher and its deferred in-place writeback.
// Keep the original inverse expression and BF16 RN boundary at each pair.
__device__ __forceinline__ unsigned rotate_pair(unsigned value, const float* frequency) {
  const float cosine = frequency[0];
  const float sine = frequency[1];
  const float real = __uint_as_float(value << 16);
  const float imag = __uint_as_float(value & 0xffff0000u);
  const auto rotated_real = __float2bfloat16_rn(real * cosine + imag * sine);
  const auto rotated_imag = __float2bfloat16_rn(imag * cosine - real * sine);
  return unsigned(__bfloat16_as_ushort(rotated_real))
      | (unsigned(__bfloat16_as_ushort(rotated_imag)) << 16);
}


// Publish each frequency row once per CTA, before issuing the W pipeline.
// Panel0 is NoPE-only; its existing shared_release publishes these stores
// before the first possible frequency read in panel1. No extra CTA barrier.
template <int Threads>
__device__ __forceinline__ void stage_frequencies(
    float* cached_freqs, const float* freqs, const int64_t* positions,
    int tokens) {
  for (int i = threadIdx.x; i < tokens * kRopeDim; i += Threads) {
    const int token = i / kRopeDim;
    cached_freqs[i] = freqs[positions[token] * kRopeDim + i % kRopeDim];
  }
}

// The caller has retired raw X and published shared frequencies. Each pair
// retains rotate_pair's production FMA/BF16 boundary.
template <class Pack>
__device__ __forceinline__ Pack rotate_input_pack(
    Pack value, const float* frequency) {
  value[0] = rotate_pair(value[0], frequency);
  value[1] = rotate_pair(value[1], frequency + 2);
  value[2] = rotate_pair(value[2], frequency + 4);
  value[3] = rotate_pair(value[3], frequency + 6);
  return value;
}

__global__ __launch_bounds__(kThreads, 16) void kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ freqs,
    const int64_t* __restrict__ positions,
    int64_t stride_t, int64_t stride_g) {
  const int global_head = blockIdx.x * kHeadsPerBlock + threadIdx.x / 32;
  const int token = global_head / kHeads;
  const int head = global_head % kHeads;
  const int lane = threadIdx.x % 32;
  auto* pair = reinterpret_cast<unsigned*>(x + int64_t(token) * stride_t
      + int64_t(head / 8) * stride_g + (head % 8) * kHeadDim
      + kHeadDim - kRopeDim) + lane;
  // Scalar FP32 accesses also support a table with only 4-byte alignment.
  const float* frequency = freqs + positions[token] * kRopeDim + 2 * lane;
  const float cosine = frequency[0];
  const float sine = frequency[1];
  const unsigned value = *pair;
  const float real = __uint_as_float(value << 16);
  const float imag = __uint_as_float(value & 0xffff0000u);
  const auto rotated_real = __float2bfloat16_rn(real * cosine + imag * sine);
  const auto rotated_imag = __float2bfloat16_rn(imag * cosine - real * sine);
  *pair = unsigned(__bfloat16_as_ushort(rotated_real))
      | (unsigned(__bfloat16_as_ushort(rotated_imag)) << 16);
}
} // namespace wo_a_invrope_inplace_c500
#endif
