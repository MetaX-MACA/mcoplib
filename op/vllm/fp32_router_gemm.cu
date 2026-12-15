#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include "torch_utils.h"
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Router GEMM: activation(T) x weight(fp32) -> fp32 for the (E, H) shapes
// instantiated at the bottom of this file. Supports bf16 or fp32 activation;
// weight is always fp32.
// Extremely Optimized for Metax C500 (sm_80, 104 SMs, 1.55 TB/s).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>
#include <stdexcept>
// ---------------------------------------------------------------------------
// 128-bit Vectorized Load Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void load_weight_8(float const* __restrict__ ptr, float* dst) {
  float4 v0 = *reinterpret_cast<float4 const*>(ptr);
  float4 v1 = *reinterpret_cast<float4 const*>(ptr + 4);
  dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
  dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
}

__device__ __forceinline__ void load_activation_fp32_8(float const* __restrict__ ptr, float* dst) {
  float4 v0 = *reinterpret_cast<float4 const*>(ptr);
  float4 v1 = *reinterpret_cast<float4 const*>(ptr + 4);
  dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
  dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
}

__device__ __forceinline__ void load_activation_bf16_8(__nv_bfloat16 const* __restrict__ ptr, float* dst) {
  uint4 v = *reinterpret_cast<uint4 const*>(ptr);
  __nv_bfloat162 const* bf16x2_ptr = reinterpret_cast<__nv_bfloat162 const*>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f2 = __bfloat1622float2(bf16x2_ptr[i]);
    dst[i * 2] = f2.x;
    dst[i * 2 + 1] = f2.y;
  }
}

// ---------------------------------------------------------------------------
// VPT-wide Load Helpers
//
// One-wave execution means each thread owns VPT consecutive hidden elements, so
// VPT must follow the launch geometry (VPT = kHiddenDim / kBlockSize) instead of
// being fixed at the 8 elements the vector loaders below consume. VPT is always
// a multiple of 8 so the 16-byte vector accesses stay aligned.
// ---------------------------------------------------------------------------

template <int VPT>
__device__ __forceinline__ void load_weight(float const* __restrict__ ptr, float* dst) {
  static_assert(VPT % 8 == 0, "VPT must be a multiple of the 8-element vector load");
#pragma unroll
  for (int i = 0; i < VPT; i += 8) {
    load_weight_8(ptr + i, dst + i);
  }
}

template <int VPT>
__device__ __forceinline__ void load_activation_fp32(float const* __restrict__ ptr, float* dst) {
  static_assert(VPT % 8 == 0, "VPT must be a multiple of the 8-element vector load");
#pragma unroll
  for (int i = 0; i < VPT; i += 8) {
    load_activation_fp32_8(ptr + i, dst + i);
  }
}

template <int VPT>
__device__ __forceinline__ void load_activation_bf16(__nv_bfloat16 const* __restrict__ ptr, float* dst) {
  static_assert(VPT % 8 == 0, "VPT must be a multiple of the 8-element vector load");
#pragma unroll
  for (int i = 0; i < VPT; i += 8) {
    load_activation_bf16_8(ptr + i, dst + i);
  }
}

// ---------------------------------------------------------------------------
// SIMD-16 Reduction for Metax C500 micro-architecture
// ---------------------------------------------------------------------------

__device__ __forceinline__ float simd16_reduce_sum(float val) {
  val += __shfl_down_sync_16(0xffffffffffffffff, val, 8);
  val += __shfl_down_sync_16(0xffffffffffffffff, val, 4);
  val += __shfl_down_sync_16(0xffffffffffffffff, val, 2);
  val += __shfl_down_sync_16(0xffffffffffffffff, val, 1);
  return val;
}

// ---------------------------------------------------------------------------
// BF16 Activation Path - K-Loop Eliminated (One-Wave Execution)
// ---------------------------------------------------------------------------

template <int kBlockSize, int kNumTokens, int kEPB, int kNumExperts, int kHiddenDim, int kTGroups = 1>
__global__ void fp32_router_gemm_kernel_bf16(
    float* __restrict__ out, __nv_bfloat16 const* __restrict__ mat_a,
    float const* __restrict__ mat_b) {
  
  // One wave: blockDim * VPT covers the hidden dim exactly, so VPT follows the
  // launch geometry rather than being fixed at the 8-element vector width.
  constexpr int VPT = kHiddenDim / kBlockSize;
  constexpr int kSimd16Groups = kBlockSize / 16;
  constexpr int kMG = kNumTokens / kTGroups;

  static_assert(kNumTokens % kTGroups == 0);
  static_assert(kBlockSize % 16 == 0);
  static_assert(kHiddenDim % kBlockSize == 0,
                "one-wave execution needs blockDim to tile the hidden dim");
  static_assert(VPT % 8 == 0, "VPT must be a multiple of the vector load width");
  
  int const e_base = blockIdx.x * kEPB;
  int const tid = threadIdx.x % kBlockSize;
  int const tgroup = threadIdx.x / kBlockSize;
  int const m0 = tgroup * kMG;

  int const simd16_lane = tid & 15;
  int const simd16_group = tid >> 4; // 24..64 groups for block 384..1024

  float acc[kMG][kEPB] = {};

  int const k_base = tid * VPT;
  float b_float[kEPB][VPT];

  // SREG caching: the weights slice this thread owns is loaded once and kept in
  // registers across the whole M loop.
#pragma unroll
  for (int e = 0; e < kEPB; e++) {
    load_weight<VPT>(mat_b + (e_base + e) * kHiddenDim + k_base, b_float[e]);
  }

  // M-loop completely unrolled for high density FFMA
#pragma unroll
  for (int m_idx = 0; m_idx < kMG; m_idx++) {
    float a_float[VPT];
    load_activation_bf16<VPT>(mat_a + (size_t)(m0 + m_idx) * kHiddenDim + k_base, a_float);
#pragma unroll
    for (int e = 0; e < kEPB; e++) {
#pragma unroll
      for (int k = 0; k < VPT; k++) {
        acc[m_idx][e] += a_float[k] * b_float[e][k];
      }
    }
  }

  __shared__ float sm_reduction[kNumTokens][kEPB][kSimd16Groups];

#pragma unroll
  for (int m = 0; m < kMG; m++) {
#pragma unroll
    for (int e = 0; e < kEPB; e++) {
      float sum = simd16_reduce_sum(acc[m][e]);

      if (simd16_lane == 0) {
        sm_reduction[m0 + m][e][simd16_group] = sum;
      }
    }
  }

  __syncthreads();

  // Fold the kSimd16Groups partials and commit. Wide one-wave blocks reach 64
  // groups, more than a single warp can reduce, so each (token, expert) pair is
  // summed serially by one thread instead of the old two-subgroup pass.
  for (int idx = tid; idx < kMG * kEPB; idx += kBlockSize) {
    int const m = idx / kEPB;
    int const e = idx % kEPB;

    float final_sum = 0.0f;
    for (int g = 0; g < kSimd16Groups; g++) {
      final_sum += sm_reduction[m0 + m][e][g];
    }

    out[(m0 + m) * kNumExperts + e_base + e] = final_sum;
  }
}

// ---------------------------------------------------------------------------
// FP32 Activation Path - K-Loop Eliminated (One-Wave Execution)
// ---------------------------------------------------------------------------

template <int kBlockSize, int kNumTokens, int kEPB, int kNumExperts, int kHiddenDim, int kTGroups = 1>
__global__ void fp32_router_gemm_kernel_fp32(
    float* __restrict__ out, float const* __restrict__ mat_a,
    float const* __restrict__ mat_b) {
  
  // One wave: blockDim * VPT covers the hidden dim exactly, so VPT follows the
  // launch geometry rather than being fixed at the 8-element vector width.
  constexpr int VPT = kHiddenDim / kBlockSize;
  constexpr int kSimd16Groups = kBlockSize / 16;
  constexpr int kMG = kNumTokens / kTGroups;

  static_assert(kBlockSize % 16 == 0);
  static_assert(kNumTokens % kTGroups == 0);
  static_assert(kHiddenDim % kBlockSize == 0,
                "one-wave execution needs blockDim to tile the hidden dim");
  static_assert(VPT % 8 == 0, "VPT must be a multiple of the vector load width");

  int const e_base = blockIdx.x * kEPB;
  int const tid = threadIdx.x % kBlockSize;
  int const token_group = threadIdx.x / kBlockSize;
  int const m0 = token_group * kMG;

  int const simd16_lane = tid & 15;
  int const simd16_group = tid >> 4;

  float acc[kMG][kEPB] = {};

  int const k_base = tid * VPT;
  float b_float[kEPB][VPT];

#pragma unroll
  for (int e = 0; e < kEPB; e++) {
    load_weight<VPT>(mat_b + (e_base + e) * kHiddenDim + k_base, b_float[e]);
  }

#pragma unroll
  for (int m_idx = 0; m_idx < kMG; m_idx++) {
    float a_float[VPT];
    load_activation_fp32<VPT>(mat_a + (size_t)(m0 + m_idx) * kHiddenDim + k_base, a_float);

#pragma unroll
    for (int e = 0; e < kEPB; e++) {
#pragma unroll
      for (int k = 0; k < VPT; k++) {
        acc[m_idx][e] += a_float[k] * b_float[e][k];
      }
    }
  }

  __shared__ float sm_reduction[kNumTokens][kEPB][kSimd16Groups];

#pragma unroll
  for (int m = 0; m < kMG; m++) {
#pragma unroll
    for (int e = 0; e < kEPB; e++) {
      float sum = simd16_reduce_sum(acc[m][e]);
      if (simd16_lane == 0) {
        sm_reduction[m0 + m][e][simd16_group] = sum;
      }
    }
  }

  __syncthreads();

  // Fold the kSimd16Groups partials and commit. Wide one-wave blocks reach 64
  // groups, more than a single warp can reduce, so each (token, expert) pair is
  // summed serially by one thread instead of the old two-subgroup pass.
  for (int idx = tid; idx < kMG * kEPB; idx += kBlockSize) {
    int const m = idx / kEPB;
    int const e = idx % kEPB;

    float final_sum = 0.0f;
#pragma unroll
    for (int g = 0; g < kSimd16Groups; g++) {
      final_sum += sm_reduction[m0 + m][e][g];
    }

    out[(m0 + m) * kNumExperts + e_base + e] = final_sum;
  }
}

// ---------------------------------------------------------------------------
// C500 Tuned Launcher
// ---------------------------------------------------------------------------

template <typename InputT, int kBlockSize, int kEPB, int kNumTokens, int kNumExperts, int kHiddenDim, int kTGroups = 1>
static void launchFp32RouterGemm(float* output, InputT const* mat_a,
                                 float const* mat_b, cudaStream_t stream) {
  static_assert(kNumExperts % kEPB == 0);

  constexpr int kGridSize = kNumExperts / kEPB;
  constexpr int kBlockDim = kBlockSize * kTGroups;

  // One-wave geometry: the block must tile the hidden dim and stay launchable.
  static_assert(kHiddenDim % kBlockSize == 0,
                "kBlockSize must divide kHiddenDim");
  static_assert((kHiddenDim / kBlockSize) % 8 == 0,
                "elements per thread must be a multiple of the vector width");
  static_assert(kBlockDim <= 1024, "block size * token groups exceeds 1024");

  if constexpr (std::is_same_v<InputT, __nv_bfloat16>) {
    fp32_router_gemm_kernel_bf16<kBlockSize, kNumTokens, kEPB, kNumExperts,
                                  kHiddenDim, kTGroups>
        <<<kGridSize, kBlockDim, 0, stream>>>(output, mat_a, mat_b);
  } else {
    fp32_router_gemm_kernel_fp32<kBlockSize, kNumTokens, kEPB, kNumExperts,
                                 kHiddenDim, kTGroups>
        <<<kGridSize, kBlockDim, 0, stream>>>(output, mat_a, mat_b);
  }
}

static bool isBlackwellFamily() {
  static int sm = []() {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return major * 10 + minor;
  }();
  return sm >= 100;
}

template <typename InputT, int kNumTokens, int kNumExperts, int kHiddenDim>
void invokeFp32RouterGemm(float* output, InputT const* mat_a,
                          float const* mat_b, cudaStream_t stream) {
  // Default C500 geometry: a single wave with 8 hidden elements per thread.
  // It always tiles the hidden dim exactly, so VPT stays at the vector width.
  constexpr int kOneWaveBlock = kHiddenDim / 8;
  // The tuned branches below were measured with a 384-thread block, which only
  // tiles the hidden dim exactly for H % 384 == 0 (3072 and 6144).
  constexpr int kBlockSize = 384;

  if constexpr (std::is_same_v<InputT, __nv_bfloat16> &&
                kNumExperts == 256 && kHiddenDim == 6144) {
    if constexpr (kNumTokens >= 16 && kNumTokens % 2 == 0) {
      launchFp32RouterGemm<InputT, 192, 2, kNumTokens, kNumExperts, kHiddenDim,
                           2>(output, mat_a, mat_b, stream);
    } else {
      launchFp32RouterGemm<InputT, kBlockSize, 2, kNumTokens, kNumExperts,
                           kHiddenDim>(output, mat_a, mat_b, stream);
    }
  } else if constexpr (std::is_same_v<InputT, __nv_bfloat16> && kNumExperts == 256 &&
                  kHiddenDim == 5120) {
      if (!isBlackwellFamily()) {
        launchFp32RouterGemm<InputT, kOneWaveBlock, 1, kNumTokens, kNumExperts,
                             kHiddenDim>(output, mat_a, mat_b, stream);
        return;
      }
      if constexpr (kNumTokens > 16 && kNumTokens % 8 == 0) {
        constexpr int block_size = kNumTokens == 24 ? 160 : 128;
        launchFp32RouterGemm<InputT, block_size, 2, kNumTokens, kNumExperts,
                            kHiddenDim, 4>(output, mat_a, mat_b, stream);
      } else {
        constexpr int block_size = kNumTokens == 1 ? 64 : 128;
        constexpr int token_groups = kNumTokens % 2 == 0 ? 2 : 1;
        launchFp32RouterGemm<InputT, block_size, 1, kNumTokens, kNumExperts,
                            kHiddenDim, token_groups>(output, mat_a, mat_b,
                                                      stream);
      }
    } else if constexpr (std::is_same_v<InputT, __nv_bfloat16> &&
                        kNumExperts == 128 && kHiddenDim == 6144) {
    if constexpr (kNumTokens >= 12 && kNumTokens % 2 == 0) {
      launchFp32RouterGemm<InputT, 192, 1, kNumTokens, kNumExperts, kHiddenDim,
                           2>(output, mat_a, mat_b, stream);
    } else if constexpr (kNumTokens >= 6 && kNumTokens % 2 == 0) {
      launchFp32RouterGemm<InputT, kBlockSize, 1, kNumTokens, kNumExperts,
                           kHiddenDim, 2>(output, mat_a, mat_b, stream);
    } else {
      launchFp32RouterGemm<InputT, kBlockSize, 1, kNumTokens, kNumExperts,
                           kHiddenDim>(output, mat_a, mat_b, stream);
    }
  } else if constexpr (std::is_same_v<InputT, __nv_bfloat16> &&
                       kNumExperts == 256 && kHiddenDim == 3072) {
    if constexpr (kNumTokens >= 14 && kNumTokens % 2 == 0) {
      launchFp32RouterGemm<InputT, 192, 2, kNumTokens, kNumExperts, kHiddenDim,
                           2>(output, mat_a, mat_b, stream);
    } else if constexpr (kNumTokens >= 8 && kNumTokens <= 12 &&
                         kNumTokens % 2 == 0) {
      launchFp32RouterGemm<InputT, 192, 1, kNumTokens, kNumExperts, kHiddenDim,
                           2>(output, mat_a, mat_b, stream);
    } else {
      launchFp32RouterGemm<InputT, kBlockSize, 1, kNumTokens, kNumExperts,
                           kHiddenDim>(output, mat_a, mat_b, stream);
    }
  } else if constexpr (std::is_same_v<InputT, __nv_bfloat16> &&
                       kNumExperts == 256 && kHiddenDim == 8192) {
    // MuseSpark1x: the 8MB weight makes this shape FFMA-bound past M~10, so
    // the wider block wins at every M and token groups clear the M >= 28
    // accumulator cliff. Thresholds are from a B300 sweep. BS=192/384 are not
    // instantiable: they do not divide kHiddenDim, so the kernel's one-wave
    // VPT would not be integral.
    if (!isBlackwellFamily()) {
      launchFp32RouterGemm<InputT, kOneWaveBlock, 1, kNumTokens, kNumExperts,
                           kHiddenDim>(output, mat_a, mat_b, stream);
      return;
    }
    if constexpr (kNumTokens >= 10 && kNumTokens % 2 == 0) {
      launchFp32RouterGemm<InputT, 256, 2, kNumTokens, kNumExperts, kHiddenDim,
                           2>(output, mat_a, mat_b, stream);
    } else if constexpr (kNumTokens >= 13) {
      launchFp32RouterGemm<InputT, 256, 2, kNumTokens, kNumExperts, kHiddenDim>(
          output, mat_a, mat_b, stream);
    } else {
      launchFp32RouterGemm<InputT, 256, 1, kNumTokens, kNumExperts, kHiddenDim>(
          output, mat_a, mat_b, stream);
    }
  } else {
    launchFp32RouterGemm<InputT, kOneWaveBlock, 1, kNumTokens, kNumExperts,
                         kHiddenDim>(output, mat_a, mat_b, stream);
  }
}

// ---------------------------------------------------------------------------
// Explicit instantiations for both input types.
// Supported (E, H) pairs: (256, 3072), (128, 6144), (256, 5120),
// (352, 4096) [Step-5], and (256, 8192) [Muse Spark].
// ---------------------------------------------------------------------------

#define INSTANTIATE(T, M, E, H)                                    \
  template void invokeFp32RouterGemm<T, M, E, H>(float*, T const*, \
                                                 float const*, cudaStream_t);

#define INSTANTIATE_ALL(T, E, H) \
  INSTANTIATE(T, 1, E, H)        \
  INSTANTIATE(T, 2, E, H)        \
  INSTANTIATE(T, 3, E, H)        \
  INSTANTIATE(T, 4, E, H)        \
  INSTANTIATE(T, 5, E, H)        \
  INSTANTIATE(T, 6, E, H)        \
  INSTANTIATE(T, 7, E, H)        \
  INSTANTIATE(T, 8, E, H)        \
  INSTANTIATE(T, 9, E, H)        \
  INSTANTIATE(T, 10, E, H)       \
  INSTANTIATE(T, 11, E, H)       \
  INSTANTIATE(T, 12, E, H)       \
  INSTANTIATE(T, 13, E, H)       \
  INSTANTIATE(T, 14, E, H)       \
  INSTANTIATE(T, 15, E, H)       \
  INSTANTIATE(T, 16, E, H)       \
  INSTANTIATE(T, 17, E, H)       \
  INSTANTIATE(T, 18, E, H)       \
  INSTANTIATE(T, 19, E, H)       \
  INSTANTIATE(T, 20, E, H)       \
  INSTANTIATE(T, 21, E, H)       \
  INSTANTIATE(T, 22, E, H)       \
  INSTANTIATE(T, 23, E, H)       \
  INSTANTIATE(T, 24, E, H)       \
  INSTANTIATE(T, 25, E, H)       \
  INSTANTIATE(T, 26, E, H)       \
  INSTANTIATE(T, 27, E, H)       \
  INSTANTIATE(T, 28, E, H)       \
  INSTANTIATE(T, 29, E, H)       \
  INSTANTIATE(T, 30, E, H)       \
  INSTANTIATE(T, 31, E, H)       \
  INSTANTIATE(T, 32, E, H)

INSTANTIATE_ALL(float, 256, 3072)
INSTANTIATE_ALL(__nv_bfloat16, 256, 3072)
INSTANTIATE_ALL(float, 128, 6144)
INSTANTIATE_ALL(__nv_bfloat16, 128, 6144)
INSTANTIATE_ALL(float, 256, 6144)
INSTANTIATE_ALL(__nv_bfloat16, 256, 6144)

INSTANTIATE_ALL(float, 256, 5120)
INSTANTIATE_ALL(__nv_bfloat16, 256, 5120)

INSTANTIATE_ALL(float, 352, 4096)
INSTANTIATE_ALL(__nv_bfloat16, 352, 4096)
INSTANTIATE_ALL(float, 256, 8192)
INSTANTIATE_ALL(__nv_bfloat16, 256, 8192)

#define INSTANTIATE_LARGE(T, E, H) \
  INSTANTIATE(T, 33, E, H)         \
  INSTANTIATE(T, 34, E, H)         \
  INSTANTIATE(T, 35, E, H)         \
  INSTANTIATE(T, 36, E, H)         \
  INSTANTIATE(T, 37, E, H)         \
  INSTANTIATE(T, 38, E, H)         \
  INSTANTIATE(T, 39, E, H)         \
  INSTANTIATE(T, 40, E, H)         \
  INSTANTIATE(T, 41, E, H)         \
  INSTANTIATE(T, 42, E, H)         \
  INSTANTIATE(T, 43, E, H)         \
  INSTANTIATE(T, 44, E, H)         \
  INSTANTIATE(T, 45, E, H)         \
  INSTANTIATE(T, 46, E, H)         \
  INSTANTIATE(T, 47, E, H)         \
  INSTANTIATE(T, 48, E, H)

INSTANTIATE_LARGE(float, 256, 5120)
INSTANTIATE_LARGE(__nv_bfloat16, 256, 5120)

#undef INSTANTIATE_LARGE

#undef INSTANTIATE_ALL
#undef INSTANTIATE