#include "sgl_kernel/tile.cuh"
#include "sgl_kernel/type.cuh"
#include "sgl_kernel/vec.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include <cmath>
#include <algorithm>
#include <maca_fp8.h>
#include "../../../kernel/dispatch_utils.h"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

struct SiluAndMulClampParams {
  const void* __restrict__ input;
  void* __restrict__ output;
  float swiglu_limit;
};

constexpr int kBlocksPerSM = 32;

typedef __NATIVE_VECTOR__(4, unsigned int) v4u32;  // 16B

__device__ __forceinline__ void load16B(unsigned int* w, const void* src) {
  *reinterpret_cast<v4u32*>(w) = *reinterpret_cast<const v4u32*>(src);
}
__device__ __forceinline__ void store16B(void* dst, const unsigned int* d) {
  *reinterpret_cast<v4u32*>(dst) = *reinterpret_cast<const v4u32*>(d);
}

template <typename T>
__device__ __forceinline__ void silu_and_mul_clamp_op(unsigned int* rg, const unsigned int* ru, float limit) {
  constexpr int VEC = 16 / sizeof(T);
  T* g = reinterpret_cast<T*>(rg);
  const T* u = reinterpret_cast<const T*>(ru);
#pragma unroll
  for (int j = 0; j < VEC; ++j) {
    float ga = fminf(static_cast<float>(g[j]), limit);
    float silu = ga / (1.0f + expf(-ga));
    float up = fmaxf(fminf(static_cast<float>(u[j]), limit), -limit);
    g[j] = up * silu;
  }
}

template <typename T, int BLOCK, int ITEMS>
__global__ __launch_bounds__(BLOCK)
void silu_mul_clamp_kernel(const SiluAndMulClampParams params,
                           int64_t num_tokens, int64_t hv) {
  constexpr int VEC = 16 / sizeof(T);
  constexpr int64_t TILE = (int64_t)BLOCK * ITEMS;
  const int64_t n_tiles = hv / TILE;
  const int64_t h = hv * VEC;
  const float limit = params.swiglu_limit;
  const T* __restrict__ in  = reinterpret_cast<const T*>(params.input);
  T* __restrict__ out        = reinterpret_cast<T*>(params.output);

  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const T* __restrict__ gate = in + row * 2 * h;
    const T* __restrict__ up   = gate + h;
    T* __restrict__ o          = out + row * h;

    for (int64_t t = 0; t < n_tiles; ++t) {
      const int64_t base = t * TILE + threadIdx.x;
      alignas(16) unsigned int rg[ITEMS][4], ru[ITEMS][4];
#pragma unroll
      for (int it = 0; it < ITEMS; ++it) {
        const int64_t off = (base + it * BLOCK) * VEC;
        load16B(rg[it], gate + off);
        load16B(ru[it], up + off);
      }
#pragma unroll
      for (int it = 0; it < ITEMS; ++it)
        silu_and_mul_clamp_op<T>(rg[it], ru[it], limit);
#pragma unroll
      for (int it = 0; it < ITEMS; ++it)
        store16B(o + (base + it * BLOCK) * VEC, rg[it]);
    }

    for (int64_t v = n_tiles * TILE + threadIdx.x; v < hv; v += BLOCK) {
      alignas(16) unsigned int rg[4], ru[4];
      const int64_t off = v * VEC;
      load16B(rg, gate + off);
      load16B(ru, up + off);
      silu_and_mul_clamp_op<T>(rg, ru, limit);
      store16B(o + off, rg);
    }
  }
}

inline int sm_count() {
  static int cnt[64] = {0};
  int d = 0;
  cudaGetDevice(&d);
  if (cnt[d] == 0) cudaDeviceGetAttribute(&cnt[d], cudaDevAttrMultiProcessorCount, d);
  return cnt[d];
}

template <typename T>
void launch_silu_and_mul_clamp(const SiluAndMulClampParams& params, int64_t num_tokens, int64_t H,
         cudaStream_t stream) {
  constexpr int64_t VEC = 16 / (int64_t)sizeof(T);
  const int64_t hv = H / VEC;
  const int sms = sm_count();
  const int64_t g = std::max<int64_t>(
      1, std::min<int64_t>(num_tokens, (int64_t)sms * kBlocksPerSM));

  if (num_tokens >= (int64_t)sms * 2) {
    silu_mul_clamp_kernel<T, 64, 4><<<dim3((unsigned)g), 64, 0, stream>>>(
        params, num_tokens, hv);
  } else {
    silu_mul_clamp_kernel<T, 256, 1><<<dim3((unsigned)g), 256, 0, stream>>>(
        params, num_tokens, hv);
  }
}

void silu_and_mul_clamp_check(const torch::Tensor& input,
                        torch::Tensor& output, double swiglu_limit) {
  DEBUG_TRACE_PARAMS(input, output, swiglu_limit);
  DEBUG_DUMP_PARAMS(input, output, swiglu_limit);

  TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16 ||
                  input.scalar_type() == at::ScalarType::Half,
              "not support this datatype");
  TORCH_CHECK(output.scalar_type() == input.scalar_type(), "dtype mismatch");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous(),
              "input/output must be contiguous");

  uint32_t kVecSize = 16 / input.element_size();
  const auto out_dim = input.size(-1);
  const auto num_tokens = input.numel() / out_dim;
  const auto H = output.size(-1);
  TORCH_CHECK(out_dim % kVecSize == 0, "out_dim must be divisible by vector size");
  TORCH_CHECK(H % kVecSize == 0, "H must be divisible by vector size");
  TORCH_CHECK(out_dim == 2 * H, "input last dim must be 2x output last dim");

  const auto params = SiluAndMulClampParams{
      .input = input.data_ptr(),
      .output = output.data_ptr(),
      .swiglu_limit = static_cast<float>(swiglu_limit),
  };
  if (num_tokens == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto addr = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p); };
  TORCH_CHECK(addr(input.data_ptr()) % 16 == 0 && addr(output.data_ptr()) % 16 == 0,
              "silu_and_mul_clamp_check: 16B alignment required");

  if (input.dtype() == at::ScalarType::BFloat16) {
    launch_silu_and_mul_clamp<maca_bfloat16>(params, num_tokens, H, stream);
  } else if (input.dtype() == at::ScalarType::Half) {
    launch_silu_and_mul_clamp<half>(params, num_tokens, H, stream);
  } else {
    TORCH_CHECK(0, "not support this datatype");
  }
}
