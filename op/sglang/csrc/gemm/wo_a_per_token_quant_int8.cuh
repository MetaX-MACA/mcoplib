// C500 standalone per-token quantization for contiguous BF16 [T,8192].
#pragma once
#if defined(__MACACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace wo_a_quant_int8_c500 {
constexpr int kWidth = 8192;
constexpr int kThreads = 512;
constexpr int kElementsPerThread = 16;
static_assert(kThreads * kElementsPerThread == kWidth);

__device__ __forceinline__ unsigned maximum(unsigned a, unsigned b) {
  return a > b ? a : b;
}

__device__ __forceinline__ unsigned word_amax(unsigned word) {
  unsigned lo = word & 0x7fffu;
  unsigned hi = (word >> 16) & 0x7fffu;
  // Positive BF16 encodings are monotonic. Triton's original maxnum ignores
  // NaNs; discarding them here also makes an all-NaN row select the scale floor.
  lo = lo <= 0x7f80u ? lo : 0u;
  hi = hi <= 0x7f80u ? hi : 0u;
  return maximum(lo, hi);
}

__device__ __forceinline__ unsigned pack_amax(uint4 raw) {
  return maximum(maximum(word_amax(raw.x), word_amax(raw.y)),
                 maximum(word_amax(raw.z), word_amax(raw.w)));
}

__device__ __forceinline__ unsigned quantize(float value, float inverse) {
  // Normal FP32 operations use the kernel ABI's default RN mode, as in the
  // original quantizer. Freeze the product bits so contraction cannot merge
  // value*inverse into the following fractional subtraction. This empty asm
  // is a register-only compiler boundary, not a GPU instruction/memory fence.
  unsigned product_bits = __float_as_uint(value * inverse);
  asm volatile("" : "+r"(product_bits));
  const float product = __uint_as_float(product_bits);
  // Inf input normalizes to NaN when row amax is Inf. The original normalized
  // NaN-to-INT8 result on this backend is zero. Direct Inf casting is outside
  // this helper's bounded normalized-product contract.
  if ((__float_as_uint(product) & 0x7fffffffu) >= 0x7f800000u) return 0;
  // The normalized finite product is bounded near +/-127, so the C++ RTZ
  // conversion is in range and converting whole back to FP32 is exact.
  const int whole = static_cast<int>(product);
  const float fraction = product - static_cast<float>(whole);
  const int step = fabsf(fraction) >= 0.5f ? (product < 0.0f ? -1 : 1) : 0;
  return static_cast<unsigned>(whole + step) & 255u;
}

__device__ __forceinline__ unsigned quantize_four(
    unsigned first, unsigned second, float inverse) {
  const unsigned q0 = quantize(__uint_as_float(first << 16), inverse);
  const unsigned q1 = quantize(__uint_as_float(first & 0xffff0000u), inverse);
  const unsigned q2 = quantize(__uint_as_float(second << 16), inverse);
  const unsigned q3 = quantize(__uint_as_float(second & 0xffff0000u), inverse);
  return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

__global__ __launch_bounds__(kThreads) void kernel(
    const __nv_bfloat16* __restrict__ input,
    int8_t* __restrict__ output, float* __restrict__ scales) {
  const int tid = threadIdx.x;
  const int64_t row = blockIdx.x;
  const auto* source = reinterpret_cast<const uint4*>(input + row * kWidth);
  // Two 16-byte loads per thread, with packed BF16 kept live across reduction.
  const uint4 raw0 = source[2 * tid];
  const uint4 raw1 = source[2 * tid + 1];
  unsigned amax = maximum(pack_amax(raw0), pack_amax(raw1));

#pragma unroll
  for (int delta = 8; delta != 0; delta >>= 1)
    amax = maximum(amax, __shfl_xor_sync(uint64_t(-1), amax, delta, 16));
  __shared__ unsigned partial[kThreads / 16];
  __shared__ float inverse;
  if ((tid & 15) == 0) partial[tid >> 4] = amax;
  __syncthreads(); // All 32 SIMD16 partials are published before consumption.

  // One complete wave reads the 32 partials twice. Both width32 subgroups are
  // fully active, so no shuffle names an inactive lane or partial wave mask.
  if (tid < 64) {
    amax = partial[tid & 31];
#pragma unroll
    for (int delta = 16; delta != 0; delta >>= 1)
      amax = maximum(amax, __shfl_xor_sync(uint64_t(-1), amax, delta, 32));
    if (tid == 0) {
      const float maximum = fmaxf(__uint_as_float(amax << 16), 1e-10f);
      inverse = __fdiv_rn(127.0f, maximum);
      scales[row] = __fdiv_rn(maximum, 127.0f);
    }
  }
  __syncthreads(); // Every output thread observes the same FP32 inverse.

  const uint4 quantized = make_uint4(
      quantize_four(raw0.x, raw0.y, inverse),
      quantize_four(raw0.z, raw0.w, inverse),
      quantize_four(raw1.x, raw1.y, inverse),
      quantize_four(raw1.z, raw1.w, inverse));
  auto* destination = reinterpret_cast<uint4*>(output + row * kWidth);
  destination[tid] = quantized;
}
} // namespace wo_a_quant_int8_c500
#endif
