// 2025 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#include <type_traits>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <cmath>

#include "../kernel/dispatch_utils.h"
#include <cub/cub.cuh>
#include <cub/util_type.cuh>

#include "../include/int8_quant_kernel.h"
#include <maca_fp8.h>

// ---- fp8 reorder-quant helpers (decoupled from int8 path) ----
template<typename OUT_T> struct dq_is_fp8 { static constexpr bool value = false; };
template<> struct dq_is_fp8<__maca_fp8_e4m3> { static constexpr bool value = true; };
template<typename OUT_T> struct dq_qmax     { static constexpr float value = 127.0f; };
template<> struct dq_qmax<__maca_fp8_e4m3>  { static constexpr float value = 448.0f; };
template<typename OUT_T> struct dq_inv_qmax { static constexpr float value = 0.0078740157f; };
template<> struct dq_inv_qmax<__maca_fp8_e4m3> { static constexpr float value = (1.0f / 448.0f); };
typedef __NATIVE_VECTOR__(4, float) dq_v4f32;
typedef __NATIVE_VECTOR__(2, unsigned int) dq_v2u32;
typedef __NATIVE_VECTOR__(4, unsigned int) dq_v4u32;
template<typename VT>
static __device__ __forceinline__ VT dq_nt_load(const void* p) {
    VT v;
    *reinterpret_cast<dq_v4u32*>(&v) = __builtin_nontemporal_load(reinterpret_cast<const dq_v4u32*>(p));
    return v;
}
template<typename VT1>
static __device__ __forceinline__ void dq_nt_store(void* dst, VT1 v) {
    if constexpr (sizeof(VT1) == 8) {
        __builtin_nontemporal_store(*reinterpret_cast<dq_v2u32*>(&v), reinterpret_cast<dq_v2u32*>(dst));
    } else {
        __builtin_nontemporal_store(*reinterpret_cast<unsigned int*>(&v), reinterpret_cast<unsigned int*>(dst));
    }
}

#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"
typedef __NATIVE_VECTOR__(4, float) v4f32;
typedef __NATIVE_VECTOR__(4, _Float16) v4f16;

// All-zero rows (amax == 0) make rcpf(0) = inf and q = NaN; clamp amax so the
// scale and the quantized bytes stay finite (q = 0 still reconstructs exact 0).
static constexpr float kFp8MinAbsMax = 1e-12f;

static __forceinline__ __device__ int8_t float_to_int8_rn(float x) {
#ifdef USE_ROCM
  static constexpr auto i8_min =
      static_cast<float>(std::numeric_limits<int8_t>::min());
  static constexpr auto i8_max =
      static_cast<float>(std::numeric_limits<int8_t>::max());

  // To match the rounding mode of CUDA, we use nearbyint.
  // It uses the current rounding mode, which is always FE_TONEAREST on HIP.
  // If that changes in the future, we may need to set the rounding mode
  // explicitly, either at runtime or compile time.
  float dst = std::nearbyint(x);

  // saturate
  dst = std::clamp(dst, i8_min, i8_max);
  return static_cast<int8_t>(dst);
#else
  // CUDA path
  //uint32_t dst;
  //asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(x));
  //return reinterpret_cast<const int8_t&>(dst);
  int32_t dst;
  dst = __float2int_rn(x);
  dst = min(dst, 127);
  dst = max(dst, -127);
  return reinterpret_cast<const int8_t&>(dst);
#endif
}

static inline __device__ int32_t float_to_int32_rn(float x) {
#ifdef USE_ROCM
  // int32_max is not exactly representable as float.
  // Therefore, we need to be careful and manually return int32_max on overflow.
  // For symmetry, we also do the same for int32_min, even though it is exactly
  // representable as float and the conversion should be exact.
  static constexpr auto i32_min = std::numeric_limits<int32_t>::min();
  static constexpr auto i32_min_f = static_cast<float>(i32_min);
  static constexpr auto i32_max = std::numeric_limits<int32_t>::max();
  static constexpr auto i32_max_f = static_cast<float>(i32_max);

  // To match the rounding mode of CUDA, we use nearbyint.
  // It uses the current rounding mode, which is always FE_TONEAREST on HIP.
  // If that changes in the future, we may need to set the rounding mode
  // explicitly, either at runtime or compile time.
  float dst = std::nearbyint(x);

  // saturate on the higher end.
  if (dst >= i32_max_f) {
    return i32_max;
  }
  // saturate on the lower end.
  if (dst <= i32_min_f) {
    return i32_min;
  }

  return static_cast<int32_t>(dst);
#else
  // CUDA path
  static constexpr auto i32_min = std::numeric_limits<int32_t>::min();
  static constexpr auto i32_min_f = static_cast<float>(i32_min);
  static constexpr auto i32_max = std::numeric_limits<int32_t>::max();
  static constexpr auto i32_max_f = static_cast<float>(i32_max);
  x = min(x, i32_max_f);
  x = max(x, i32_min_f);
  return __float2int_rn(x);
#endif
}

static inline __device__ int8_t int32_to_int8(int32_t x) {
#ifdef USE_ROCM
  static constexpr auto i8_min =
      static_cast<int32_t>(std::numeric_limits<int8_t>::min());
  static constexpr auto i8_max =
      static_cast<int32_t>(std::numeric_limits<int8_t>::max());

  // saturate
  int32_t dst = std::clamp(x, i8_min, i8_max);
  return static_cast<int8_t>(dst);
#else
  // CUDA path
  static constexpr auto i8_min =
      static_cast<int32_t>(std::numeric_limits<int8_t>::min());
  static constexpr auto i8_max =
      static_cast<int32_t>(std::numeric_limits<int8_t>::max());

  // saturate
  int32_t dst = std::clamp(x, i8_min, i8_max);
  return static_cast<int8_t>(dst);
#endif
}

template <typename scalar_t, typename scale_type>
__global__ void static_scaled_int8_quant_kernel(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type const* scale_ptr, const int hidden_size) {
  int const tid = threadIdx.x;
  int64_t const token_idx = blockIdx.x;
  scale_type const scale = *scale_ptr;

  // Must be performed using 64-bit math to avoid integer overflow.
  out += token_idx * hidden_size;
  input += token_idx * hidden_size;

  for (int i = tid; i < hidden_size; i += blockDim.x) {
    out[i] = float_to_int8_rn(static_cast<float>(input[i]) / scale);
  }
}

template <typename scalar_t, typename scale_type, typename azp_type>
__global__ void static_scaled_int8_azp_quant_kernel(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type const* scale_ptr, azp_type const* azp_ptr,
    const int hidden_size) {
  int const tid = threadIdx.x;
  int64_t const token_idx = blockIdx.x;
  scale_type const scale = *scale_ptr;
  azp_type const azp = *azp_ptr;

  // Must be performed using 64-bit math to avoid integer overflow.
  out += token_idx * hidden_size;
  input += token_idx * hidden_size;

  for (int i = tid; i < hidden_size; i += blockDim.x) {
    auto const val = static_cast<float>(input[i]);
    auto const quant_val = int32_to_int8(float_to_int32_rn(val / scale) + azp);
    out[i] = quant_val;
  }
}

template <typename scalar_t, typename scale_type, bool WITHMASK>
__global__ void dynamic_scaled_int8_quant_kernel(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, const int num_tokens, int *mask_buffer = NULL) {
  if constexpr(WITHMASK) {
    __shared__ int sm_max_token;
    if(threadIdx.x == 0) sm_max_token = mask_buffer[blockIdx.y]; 
    __syncthreads();
    if(blockIdx.x >= sm_max_token) return;
  }
  int const tid = threadIdx.x;
  int64_t const token_idx = blockIdx.y * num_tokens + blockIdx.x;
  float absmax_val = 0.0f;
  float const zero = 0.0f;

  for (int i = tid; i < hidden_size; i += blockDim.x) {
    float val = static_cast<float>(input[token_idx * hidden_size + i]);
    val = val > zero ? val : -val;
    absmax_val = val > absmax_val ? val : absmax_val;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStorage;
  float const block_absmax_val_maybe =
      BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim.x);
  __shared__ float block_absmax_val;
  if (tid == 0) {
    block_absmax_val = block_absmax_val_maybe;
    scale[token_idx] = block_absmax_val * 0.0078740157;
  }
  __syncthreads();

  float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
  for (int i = tid; i < hidden_size; i += blockDim.x) {
    out[token_idx * hidden_size + i] = float_to_int8_rn(
        static_cast<float>(input[token_idx * hidden_size + i]) * tmp_scale);
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1, int NUM_THREADS, bool WITHMASK>
__global__ void dynamic_scaled_int8_quant_kernel_sreg_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, int num_tokens, int* mask_buffer=NULL) {
  if constexpr(WITHMASK) {
    __shared__ int sm_max_token;
    if(threadIdx.x == 0) sm_max_token = mask_buffer[blockIdx.y]; 
    __syncthreads();
    if(blockIdx.x >= sm_max_token) return;
  }
  int const tid = threadIdx.x;
  int64_t const token_idx = blockIdx.y * num_tokens + blockIdx.x;
  float absmax_val = 0.0f;
  float const zero = 0.0f;
  constexpr int N = sizeof(VT) / sizeof(scalar_t);
  float reg_src0[N];
  scalar_t const* ptr_input = input + token_idx * hidden_size;
  int reg_length = NUM_THREADS * N;
  int length = min(hidden_size, reg_length);
  int index = tid * N;
  if(index < length) {
    VT reg_src;
    reg_src = *(VT*)(ptr_input + index);
    scalar_t* ptr_reg_src = (scalar_t*)&reg_src;
    #pragma unroll N
    for(int i = 0; i < N; i++) {
      reg_src0[i] = (float)ptr_reg_src[i];
    }
    #pragma unroll N
    for(int i = 0; i < N; i++) {
      float val = abs(reg_src0[i]);
      absmax_val = max(absmax_val, val);
    }
  }

  // using BlockReduce = cub::BlockReduce<float, NUM_THREADS>;
  // __shared__ typename BlockReduce::TempStorage reduceStorage;
  // float const block_absmax_val_maybe =
  //     BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, NUM_THREADS);
  // __shared__ float block_absmax_val;
  constexpr int sm_size = NUM_THREADS >> 4;
  constexpr int sm_size2 = sm_size / 2;

  __shared__ float sm_max[sm_size];
  float block_absmax_val;
  if constexpr(sm_size == 64) {
    for(int i = 8; i > 0; i >>= 1) {
      absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
      sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    __shared__ float sm_max2[sm_size>>4];
    if(threadIdx.x < sm_size) {
      float data = sm_max[threadIdx.x];
      for(int i = 8; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
      }
      int local_group_id = threadIdx.x >> 4;
      int local_lane_id = threadIdx.x & 15;
      if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
      }
    }
    __syncthreads();
    block_absmax_val = max(sm_max2[0], sm_max2[1]);
    block_absmax_val = max(block_absmax_val, sm_max2[2]);
    block_absmax_val = max(block_absmax_val, sm_max2[3]);
  } else if constexpr (sm_size == 32) {
    for(int i = 8; i > 0; i >>= 1) {
      absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
      sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    __shared__ float sm_max2[sm_size>>4];
    if(threadIdx.x < sm_size) {
      float data = sm_max[threadIdx.x];
      for(int i = 8; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
      }
      int local_group_id = threadIdx.x >> 4;
      int local_lane_id = threadIdx.x & 15;
      if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
      }
    }
    __syncthreads();
    block_absmax_val = max(sm_max2[0], sm_max2[1]);
  } else if constexpr(sm_size == 16) {
    for(int i = 8; i > 0; i >>=1 ) {
      absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i),absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
      sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    if(threadIdx.x < sm_size) {
      float data = sm_max[threadIdx.x];
      for(int i = 8; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
      }
      if(threadIdx.x == 0) {
        sm_max[0] = data;
      }
    }
    __syncthreads();
    block_absmax_val = sm_max[0];
  } else if constexpr(sm_size == 8) {
    for(int i = 8; i > 0; i >>=1 ) {
      absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i) , absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
      sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    if(threadIdx.x < sm_size) {
      float data = sm_max[threadIdx.x];
      for(int i = 4; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
      }
      if(threadIdx.x == 0) {
        sm_max[0] = data;
      }
    }
    __syncthreads();
    block_absmax_val = sm_max[0];
  } else if constexpr(sm_size == 4) {
    for(int i = 8; i > 0; i >>=1 ) {
      absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
      sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    if(threadIdx.x < sm_size) {
      float data = sm_max[threadIdx.x];
      for(int i = 2; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
      }
      if(threadIdx.x == 0) {
        sm_max[0] = data;
      }
    }
    __syncthreads();
    block_absmax_val = sm_max[0];
  }
  if (tid == 0) {
    // block_absmax_val = block_absmax_val_maybe;
    scale[token_idx] = static_cast<scale_type>(block_absmax_val * 0.0078740157);
  }
  __syncthreads();
  float const tmp_scale = 127.0f * __builtin_mxc_rcpf(block_absmax_val);
  int8_t* ptr_output = out + token_idx * hidden_size;
  if(index < length) {
    VT1 vdst;
    int8_t* ptr_reg = (int8_t*)&vdst;
    #pragma unroll N
    for(int i = 0; i < N; i++) {
      ptr_reg[i] = float_to_int8_rn(reg_src0[i] * tmp_scale);
    }
    *(VT1*)(ptr_output + index) = vdst;
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1, bool WITHMASK>
__global__ void dynamic_scaled_int8_quant_kernel_reg_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, int blockDim_x, int num_tokens, int* mask_buffer=NULL) {
  if constexpr(WITHMASK) {
    __shared__ int sm_max_token;
    if(threadIdx.x == 0) sm_max_token = mask_buffer[blockIdx.y]; 
    __syncthreads();
    if(blockIdx.x >= sm_max_token) return;
  }
  int const tid = threadIdx.x;
  int64_t const token_idx = blockIdx.y * num_tokens + blockIdx.x;
  float absmax_val = 0.0f;
  float const zero = 0.0f;
  constexpr int N = sizeof(VT) / sizeof(scalar_t);
  float reg_src0[N];
  float reg_src1[N];
  scalar_t const* ptr_input = input + token_idx * hidden_size;
  int reg_length = 2 * blockDim_x * N;
  int length = min(hidden_size, reg_length);
  int index = 2 * tid * N;
  if(index < length) {
    VT reg_src = *(VT*)(ptr_input + index);
    scalar_t* ptr_reg_src = (scalar_t*)&reg_src;
    #pragma unroll N
    for(int i = 0; i < N; i++) {
      reg_src0[i] = (float)ptr_reg_src[i];
    }
    reg_src = *(VT*)(ptr_input + index + N);
    #pragma unroll N
    for(int i = 0; i < N; i++) {
      reg_src1[i] = (float)ptr_reg_src[i];
    }
    #pragma unroll N
    for(int i = 0; i < N; i++) {
      float val = abs(reg_src0[i]);
      absmax_val =  max(val, absmax_val);
      val = abs(reg_src1[i]);
      absmax_val = max(val, absmax_val);
    }
  }

  // using BlockReduce = cub::BlockReduce<float, 512>;
  // __shared__ typename BlockReduce::TempStorage reduceStorage;
  // float const block_absmax_val_maybe =
  //     BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim_x);
  // __shared__ float block_absmax_val;
  __shared__ float sm_max[32];
  __shared__ float sm_max2[2];
  for(int i = 8; i >= 1; i >>= 1){
    absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i) , absmax_val);
  }
  int lane_id = threadIdx.x & 15;
  int group_id = threadIdx.x >> 4;
  if(lane_id == 0) {
    sm_max[group_id] = absmax_val;
  }
  __syncthreads();
  if(threadIdx.x < 32) {
    float data = sm_max[threadIdx.x];
    for(int i = 8; i >= 1; i>>=1) {
      data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
    }
    int local_group_id = threadIdx.x >> 4;
    int local_lane_id = threadIdx.x & 15;
    if(local_lane_id == 0) {
      sm_max2[local_group_id] = data;
    }
  }
  __syncthreads();
  float block_absmax_val = max(sm_max2[0], sm_max2[1]);

  if (tid == 0) {
    // block_absmax_val = (block_absmax_val_maybe);
    scale[token_idx] = static_cast<scale_type>(block_absmax_val * 0.0078740157);
  }
  // __syncthreads();
  float const tmp_scale = 127.0f * __builtin_mxc_rcpf(block_absmax_val);
  int8_t* ptr_output = out + token_idx * hidden_size;
  if(index < length) {
    VT1 vdst;
    int8_t* ptr_reg = (int8_t*)&vdst;
    #pragma unroll N
    for(int i = 0; i < N; i++) {
      ptr_reg[i] = float_to_int8_rn(
             reg_src0[i] * tmp_scale);
    }
    ptr_reg = ptr_reg + N;
    #pragma unroll N
    for(int i = 0; i < N; i++) {
      ptr_reg[i] = float_to_int8_rn(
            reg_src1[i] * tmp_scale);
    }
    *(VT1*)(ptr_output + index) = vdst;
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1, int NUM_REG, int NUM_THREADS, bool WITHMASK>
__global__ __launch_bounds__(1024) void dynamic_scaled_int8_quant_kernel_lh_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, int num_tokens, int* mask_buffer=NULL) {
  if constexpr(WITHMASK) {
    __shared__ int sm_max_token;
    if(threadIdx.x == 0) sm_max_token = mask_buffer[blockIdx.y]; 
    __syncthreads();
    if(blockIdx.x >= sm_max_token) return;
  }
  int const tid = threadIdx.x;
  int64_t const token_idx = blockIdx.y * num_tokens + blockIdx.x;
  float absmax_val = 0.0f;
  float const zero = 0.0f;
  constexpr int N = sizeof(VT) / sizeof(scalar_t);
  int stride = NUM_THREADS * N;
  float reg_src[NUM_REG][N];
  scalar_t const* ptr_input = input + token_idx * hidden_size;
  for(int i = tid * N, k = 0; i < hidden_size; i += stride, k++) {
    VT vsrc = *(VT*)(ptr_input + i);
    scalar_t *ptr_src = (scalar_t*)&vsrc;
    #pragma unroll N
    for(int j = 0; j < N; j++) {
        float val = static_cast<float>(ptr_src[j]);
        reg_src[k][j] = val;
        val = abs(val);
        absmax_val = max(val, absmax_val);
    }
  }
  using BlockReduce = cub::BlockReduce<float, NUM_THREADS>;
  __shared__ typename BlockReduce::TempStorage reduceStorage;
  float const block_absmax_val_maybe =
      BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, NUM_THREADS);
  __shared__ float block_absmax_val;
  if (tid == 0) {
    block_absmax_val = block_absmax_val_maybe;
    scale[token_idx] = block_absmax_val * 0.0078740157;
  }
  
  __syncthreads();

  float const tmp_scale = 127.0f * __builtin_mxc_rcpf(block_absmax_val);
  int8_t* ptr_output = out + token_idx * hidden_size;
  for(int i = tid * N, k = 0; i < hidden_size; i += stride, k++) {
    VT1 vdst;
    int8_t* ptr_reg = (int8_t*)&vdst;
    #pragma unroll N
    for(int j = 0; j < N; j++) {
        ptr_reg[j] = float_to_int8_rn(
            reg_src[k][j] * tmp_scale);
    }
    *(VT1*)(ptr_output + i) = vdst;
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1, bool WITHMASK>
__global__ void dynamic_scaled_int8_quant_kernel_sm_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, int blockDim_x, int num_tokens, int* mask_buffer=NULL) {
  if constexpr(WITHMASK) {
    __shared__ int sm_max_token;
    if(threadIdx.x == 0) sm_max_token = mask_buffer[blockIdx.y]; 
    __syncthreads();
    if(blockIdx.x >= sm_max_token) return;
  }
  int const tid = threadIdx.x;
  int64_t const token_idx = blockIdx.y * num_tokens + blockIdx.x;
  float absmax_val = 0.0f;
  float const zero = 0.0f;
  constexpr int N = sizeof(VT) / sizeof(scalar_t);
  int stride = blockDim_x * N;
  __shared__ float sm_buffer[8064];
  scalar_t const* ptr_input = input + token_idx * hidden_size;
  for(int i = tid * N; i < hidden_size; i += stride) {
    VT vsrc = *(VT*)(ptr_input + i);
    scalar_t *ptr_src = (scalar_t*)&vsrc;
    float* ptr_sm_buffer = sm_buffer + i;
    #pragma unroll N
    for(int j = 0; j < N; j++) {
        float val = static_cast<float>(ptr_src[j]);
        ptr_sm_buffer[j] = val;
        val = abs(val);
        absmax_val = max(val, absmax_val);
    }
  }
  using BlockReduce = cub::BlockReduce<float, 512>;
  __shared__ typename BlockReduce::TempStorage reduceStorage;
  float const block_absmax_val_maybe =
      BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim.x);
  __shared__ float block_absmax_val;
  if (tid == 0) {
    block_absmax_val = block_absmax_val_maybe;
    scale[token_idx] = block_absmax_val * 0.0078740157;
  }
  
  __syncthreads();

  float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
  int8_t* ptr_output = out + token_idx * hidden_size;
  for(int i = tid * N; i < hidden_size; i += stride) {
    VT1 vdst;
    int8_t* ptr_reg = (int8_t*)&vdst;
    float* ptr_sm_buffer = sm_buffer + i;
    #pragma unroll N
    for(int j = 0; j < N; j++) {
        ptr_reg[j] = float_to_int8_rn(
            ptr_sm_buffer[j] * tmp_scale);
    }
    *(VT1*)(ptr_output + i) = vdst;
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1, bool WITHMASK>
__launch_bounds__(1024) __global__ void dynamic_scaled_int8_quant_kernel_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, const int blockDim_x, const int num_tokens, int* mask_buffer=NULL) {
  if constexpr(WITHMASK) {
    __shared__ int sm_max_token;
    if(threadIdx.x == 0) sm_max_token = mask_buffer[blockIdx.y]; 
    __syncthreads();
    if(blockIdx.x >= sm_max_token) return;
  }
  constexpr int N = sizeof(VT) / sizeof(scalar_t);
  int const tid = threadIdx.x * N;
  int64_t const token_idx = blockIdx.y * num_tokens + blockIdx.x;
  float absmax_val = 0.0f;
  int stride = blockDim_x * N;
  const scalar_t * ptr_input = input + token_idx * hidden_size;

  for (int i = tid ; i < hidden_size; i += stride) {
    VT vsrc = *(VT*)(ptr_input + i);
    scalar_t *ptr_src = (scalar_t*)&vsrc;
    #pragma unroll N
    for(int j = 0; j < N; j++) {
        float val = static_cast<float>(ptr_src[j]);
        val = abs(val);
        absmax_val = max(val, absmax_val);
    }
  }

    using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStorage;
  float const block_absmax_val_maybe =
      BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim.x);
  __shared__ float block_absmax_val;
  if (tid == 0) {
    block_absmax_val = block_absmax_val_maybe;
    scale[token_idx] = block_absmax_val * 0.0078740157;
  }
  __syncthreads();

  float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
  int8_t* ptr_output = out + token_idx * hidden_size;
  for (int i = tid; i < hidden_size; i += stride) {
    VT vsrc = *(VT*)(ptr_input + i);
    VT1 vdst;
    scalar_t *ptr_src = (scalar_t*)&vsrc;
    int8_t* ptr_dst = (int8_t*)&vdst;
    #pragma unroll N
    for(int j = 0; j < N; ++j) {
        ptr_dst[j] = float_to_int8_rn(
        static_cast<float>(ptr_src[j]) * tmp_scale);
    }
    *(VT1*)(ptr_output + i) = vdst;
  }
}

template <typename scalar_t, typename scale_type, typename azp_type, bool WITHMASK>
__global__ void dynamic_scaled_int8_azp_quant_kernel(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, azp_type* azp, const int hidden_size, const int num_tokens, int* mask_buffer=NULL) {
  if constexpr(WITHMASK) {
    __shared__ int sm_max_token;
    if(threadIdx.x == 0) sm_max_token = mask_buffer[blockIdx.y]; 
    __syncthreads();
    if(blockIdx.x >= sm_max_token) return;
  }  
  int64_t const token_idx = blockIdx.y * num_tokens + blockIdx.x;
  // Scan for the min and max value for this token
  float max_val = std::numeric_limits<float>::min();
  float min_val = std::numeric_limits<float>::max();
  for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    auto val = static_cast<float>(input[token_idx * hidden_size + i]);
    max_val = std::max(max_val, val);
    min_val = std::min(min_val, val);
  }

  // Reduce the max and min values across the block
  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStorage;
  max_val = BlockReduce(reduceStorage).Reduce(max_val, cub::Max{}, blockDim.x);
  __syncthreads();  // Make sure min doesn't mess with max shared memory
  min_val = BlockReduce(reduceStorage).Reduce(min_val, cub::Min{}, blockDim.x);

  __shared__ scale_type scale_sh;
  __shared__ azp_type azp_sh;

  // Compute the scale and zero point and store them, only on the first thread
  if (threadIdx.x == 0) {
    float const scale_val = (max_val - min_val) / 255.0f;
    // Use rounding to even (same as torch.round)
    auto const azp_float = std::nearbyint(-128.0f - min_val / scale_val);
    auto const azp_val = static_cast<azp_type>(azp_float);

    // Store the scale and azp into shared and global
    scale[token_idx] = scale_sh = scale_val;
    azp[token_idx] = azp_sh = azp_val;
  }

  // Wait for the scale and azp to be computed
  __syncthreads();

  float const scale_val = scale_sh;
  azp_type const azp_val = azp_sh;

  // Quantize the values
  for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    auto const val = static_cast<float>(input[token_idx * hidden_size + i]);
    auto const quant_val =
        int32_to_int8(float_to_int32_rn(val / scale_val) + azp_val);
    out[token_idx * hidden_size + i] = quant_val;
  }
}

template <typename scalar_t, typename scale_type>
__global__ void dynamic_scaled_int8_quant_mask_kernel(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, const int num_tokens, const int mask_size, const int grid_size, int * mask) {
  int const tid = threadIdx.x;
  __shared__ int sm_mask[16];
  __shared__ int sm_stride[16];
  if(tid < mask_size) {
    sm_mask[tid] = mask[tid];
  }
  __syncthreads();
  if(tid < mask_size) {
    int tmp = 0;
    for(int i = 0; i < tid; i++) {
      tmp += sm_mask[i];
    }
    sm_stride[tid] = tmp;
  }
  __syncthreads();
  int total_tokens = sm_stride[mask_size - 1] + sm_mask[mask_size - 1];
  for(int idx = blockIdx.x; idx < total_tokens; idx += grid_size) {
    int token_id = mask_size - 1;
    while(idx < sm_stride[token_id]) {
      token_id--;
    }
    int64_t const token_idx = token_id * num_tokens + idx - sm_stride[token_id];
    float absmax_val = 0.0f;
    float const zero = 0.0f;

    for (int i = tid; i < hidden_size; i += blockDim.x) {
      float val = static_cast<float>(input[token_idx * hidden_size + i]);
      val = val > zero ? val : -val;
      absmax_val = val > absmax_val ? val : absmax_val;
    }

    using BlockReduce = cub::BlockReduce<float, 1024>;
    __shared__ typename BlockReduce::TempStorage reduceStorage;
    float const block_absmax_val_maybe =
        BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim.x);
    __shared__ float block_absmax_val;
    if (tid == 0) {
      block_absmax_val = block_absmax_val_maybe;
      scale[token_idx] = block_absmax_val * 0.0078740157;
    }
    __syncthreads();

    float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
    for (int i = tid; i < hidden_size; i += blockDim.x) {
      out[token_idx * hidden_size + i] = float_to_int8_rn(
          static_cast<float>(input[token_idx * hidden_size + i]) * tmp_scale);
    }
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1>
__global__ void dynamic_scaled_int8_quant_mask_kernel_sreg_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, int blockDim_x, int num_tokens, int mask_size, int grid_size, int* mask=NULL) {
  int const tid = threadIdx.x;
  __shared__ int sm_mask[16];
  __shared__ int sm_stride[16];
  if(tid < mask_size) {
    sm_mask[tid] = mask[tid];
  }
  __syncthreads();
  if(tid < mask_size) {
    int tmp = 0;
    for(int i = 0; i < tid; i++) {
      tmp += sm_mask[i];
    }
    sm_stride[tid] = tmp;
  }
  __syncthreads();
  int total_tokens = sm_stride[mask_size - 1] + sm_mask[mask_size - 1];
  for(int idx = blockIdx.x; idx < total_tokens; idx += grid_size) {
      int token_id = mask_size - 1;
      while(idx < sm_stride[token_id]) {
        token_id--;
      }
      int64_t const token_idx = token_id * num_tokens + idx - sm_stride[token_id];
      float absmax_val = static_cast<float>(0.0f);
      float const zero = 0.0f;
      constexpr int N = sizeof(VT) / sizeof(scalar_t);
      scalar_t reg_src0[N];
      scalar_t const* ptr_input = input + token_idx * hidden_size;
      int reg_length = blockDim_x * N;
      int length = min(hidden_size, reg_length);
      int index = tid * N;
      if(index < length) {
        *(VT*)reg_src0 = *(VT*)(ptr_input + index);
        #pragma unroll N
        for(int i = 0; i < N; i++) {
          scalar_t val = abs(reg_src0[i]);
          absmax_val = max(absmax_val, val);
        }
      }

      // using BlockReduce = cub::BlockReduce<float, 512>;
      // __shared__ typename BlockReduce::TempStorage reduceStorage;
      // float const block_absmax_val_maybe =
      //   BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim_x);
      // __shared__ scale_type block_absmax_val;
      __shared__ float sm_max[32];
      __shared__ float sm_max2[2];
      for(int i = 8; i >= 1; i >>= 1){
        absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i) , absmax_val);
      }
      int lane_id = threadIdx.x & 15;
      int group_id = threadIdx.x >> 4;
      if(lane_id == 0) {
        sm_max[group_id] = absmax_val;
      }
      __syncthreads();
      if(threadIdx.x < 32) {
        float data = sm_max[threadIdx.x];
        for(int i = 8; i >= 1; i>>=1) {
          data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
        }
        int local_group_id = threadIdx.x >> 4;
        int local_lane_id = threadIdx.x & 15;
        if(local_lane_id == 0) {
          sm_max2[local_group_id] = data;
        }
      }
      __syncthreads();
      float block_absmax_val = max(sm_max2[0], sm_max2[1]);

      if (tid == 0) {
        // block_absmax_val = static_cast<scale_type>(block_absmax_val_maybe);
        scale[token_idx] = static_cast<scale_type>(block_absmax_val * 0.0078740157);
      }
      __syncthreads();
      float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
      int8_t* ptr_output = out + token_idx * hidden_size;
      if(index < length) {
        VT1 vdst;
        int8_t* ptr_reg = (int8_t*)&vdst;
        #pragma unroll N
        for(int i = 0; i < N; i++) {
          ptr_reg[i] = float_to_int8_rn(
                static_cast<float>(reg_src0[i]) * tmp_scale);
        }
        *(VT1*)(ptr_output + index) = vdst;
      }
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1>
__global__ void dynamic_scaled_int8_quant_mask_kernel_reg_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, int blockDim_x, int num_tokens, int mask_size, int grid_size, int* mask=NULL) {
  int const tid = threadIdx.x;
  __shared__ int sm_mask[16];
  __shared__ int sm_stride[16];
  if(tid < mask_size) {
    sm_mask[tid] = mask[tid];
  }
  __syncthreads();
  if(tid < mask_size) {
    int tmp = 0;
    for(int i = 0; i < tid; i++) {
      tmp += sm_mask[i];
    }
    sm_stride[tid] = tmp;
  }
  __syncthreads();
  int total_tokens = sm_stride[mask_size - 1] + sm_mask[mask_size - 1];
  for(int idx = blockIdx.x; idx < total_tokens; idx += grid_size) 
  {
    int token_id = mask_size - 1;
    while(idx < sm_stride[token_id]) {
      token_id--;
    }
    int64_t const token_idx = token_id * num_tokens + idx - sm_stride[token_id];
    float absmax_val = static_cast<float>(0.0f);
    float const zero = 0.0f;
    constexpr int N = sizeof(VT) / sizeof(scalar_t);
    scalar_t reg_src0[N];
    scalar_t reg_src1[N];
    scalar_t const* ptr_input = input + token_idx * hidden_size;
    int reg_length = 2 * blockDim_x * N;
    int length = min(hidden_size, reg_length);
    int index = 2 * tid * N;
    if(index < length) {
      *(VT*)reg_src0 = *(VT*)(ptr_input + index);
      *(VT*)reg_src1 = *(VT*)(ptr_input + index + N);
      #pragma unroll N
      for(int i = 0; i < N; i++) {
        scalar_t val = abs(reg_src0[i]);
        absmax_val =  max(val, absmax_val);
        val = abs(reg_src1[i]);
        absmax_val = max(val, absmax_val);
      }
    }

    // using BlockReduce = cub::BlockReduce<scale_type, 512>;
    // __shared__ typename BlockReduce::TempStorage reduceStorage;
    // scale_type const block_absmax_val_maybe =
    //     BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim_x);
    // __shared__ scale_type block_absmax_val;
    __shared__ float sm_max[32];
    __shared__ float sm_max2[2];
    for(int i = 8; i >= 1; i >>= 1){
      absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i) , absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
      sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    if(threadIdx.x < 32) {
      float data = sm_max[threadIdx.x];
      for(int i = 8; i >= 1; i>>=1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
      }
      int local_group_id = threadIdx.x >> 4;
      int local_lane_id = threadIdx.x & 15;
      if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
      }
    }
    __syncthreads();
    float block_absmax_val = max(sm_max2[0], sm_max2[1]);
    if (tid == 0) {
      // block_absmax_val = block_absmax_val_maybe;
      scale[token_idx] = block_absmax_val * 0.0078740157;
    }
    // __syncthreads();
    float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
    int8_t* ptr_output = out + token_idx * hidden_size;
    if(index < length) {
      VT1 vdst;
      int8_t* ptr_reg = (int8_t*)&vdst;
      constexpr int ON = 2 * N;
      #pragma unroll N
      for(int i = 0; i < N; i++) {
        ptr_reg[i] = float_to_int8_rn(
              static_cast<float>(reg_src0[i]) * tmp_scale);
      }
      ptr_reg = ptr_reg + N;
      #pragma unroll N
      for(int i = 0; i < N; i++) {
        ptr_reg[i] = float_to_int8_rn(
              static_cast<float>(reg_src1[i]) * tmp_scale);
      }
      *(VT1*)(ptr_output + index) = vdst;
    }
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1>
__global__ void dynamic_scaled_int8_quant_mask_kernel_sm_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, int blockDim_x, int num_tokens, int mask_size, int grid_size, int* mask=NULL) {
  int const tid = threadIdx.x;
  __shared__ int sm_mask[16];
  __shared__ int sm_stride[16];
  if(tid < mask_size) {
    sm_mask[tid] = mask[tid];
  }
  __syncthreads();
  if(tid < mask_size) {
    int tmp = 0;
    for(int i = 0; i < tid; i++) {
      tmp += sm_mask[i];
    }
    sm_stride[tid] = tmp;
  }
  __syncthreads();
  int total_tokens = sm_stride[mask_size - 1] + sm_mask[mask_size - 1];
  for(int idx = blockIdx.x; idx < total_tokens; idx += grid_size) {
    int token_id = mask_size - 1;
    while(idx < sm_stride[token_id]) {
      token_id--;
    }
    int64_t const token_idx = token_id * num_tokens + idx - sm_stride[token_id];
    float absmax_val = 0.0f;
    float const zero = 0.0f;
    constexpr int N = sizeof(VT) / sizeof(scalar_t);
    int stride = blockDim_x * N;
    __shared__ float sm_buffer[8064];
    scalar_t const* ptr_input = input + token_idx * hidden_size;
    for(int i = tid * N; i < hidden_size; i += stride) {
      VT vsrc = *(VT*)(ptr_input + i);
      scalar_t *ptr_src = (scalar_t*)&vsrc;
      float* ptr_sm_buffer = sm_buffer + i;
      #pragma unroll N
      for(int j = 0; j < N; j++) {
          float val = static_cast<float>(ptr_src[j]);
          ptr_sm_buffer[j] = val;
          val = val > zero ? val : -val;
          absmax_val = val > absmax_val ? val : absmax_val;
      }
    }
    // using BlockReduce = cub::BlockReduce<float, 512>;
    // __shared__ typename BlockReduce::TempStorage reduceStorage;
    // float const block_absmax_val_maybe =
    //     BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim.x);
    // __shared__ float block_absmax_val;
    __shared__ float sm_max[32];
    __shared__ float sm_max2[2];
    for(int i = 8; i >= 1; i >>= 1){
      absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i) , absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
      sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    if(threadIdx.x < 32) {
      float data = sm_max[threadIdx.x];
      for(int i = 8; i >= 1; i>>=1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
      }
      int local_group_id = threadIdx.x >> 4;
      int local_lane_id = threadIdx.x & 15;
      if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
      }
    }
    __syncthreads();
    float block_absmax_val = max(sm_max2[0], sm_max2[1]);

    if (tid == 0) {
      // block_absmax_val = block_absmax_val_maybe;
      scale[token_idx] = block_absmax_val * 0.0078740157;
    }
    // __syncthreads();
    float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
    int8_t* ptr_output = out + token_idx * hidden_size;
    for(int i = tid * N; i < hidden_size; i += stride) {
      VT1 vdst;
      int8_t* ptr_reg = (int8_t*)&vdst;
      float* ptr_sm_buffer = sm_buffer + i;
      #pragma unroll N
      for(int j = 0; j < N; j++) {
          ptr_reg[j] = float_to_int8_rn(
              ptr_sm_buffer[j] * tmp_scale);
      }
      *(VT1*)(ptr_output + i) = vdst;
    }
  }
}

template <typename scalar_t, typename scale_type, typename VT, typename VT1>
__launch_bounds__(1024) __global__ void dynamic_scaled_int8_quant_mask_kernel_opt(
    scalar_t const* __restrict__ input, int8_t* __restrict__ out,
    scale_type* scale, const int hidden_size, const int blockDim_x, const int num_tokens, int mask_size, int grid_size, int* mask=NULL) {
  constexpr int N = sizeof(VT) / sizeof(scalar_t);
  int const tid = threadIdx.x * N;
  __shared__ int sm_mask[16];
  __shared__ int sm_stride[16];
  if(threadIdx.x < mask_size) {
    sm_mask[threadIdx.x] = mask[threadIdx.x];
  }
  __syncthreads();
  if(threadIdx.x < mask_size) {
    int tmp = 0;
    for(int i = 0; i < threadIdx.x; i++) {
      tmp += sm_mask[i];
    }
    sm_stride[threadIdx.x] = tmp;
  }
  __syncthreads();
  int total_tokens = sm_stride[mask_size - 1] + sm_mask[mask_size - 1];
  
  for(int idx = blockIdx.x; idx < total_tokens; idx += grid_size) {
    int token_id = mask_size - 1;
    while(idx < sm_stride[token_id]) {
      token_id--;
    }
    int64_t const token_idx = token_id * num_tokens + idx - sm_stride[token_id];
    float absmax_val = 0.0f;
    int stride = blockDim_x * N;
    const scalar_t * ptr_input = input + token_idx * hidden_size;

    for (int i = tid ; i < hidden_size; i += stride) {
      VT vsrc = *(VT*)(ptr_input + i);
      scalar_t *ptr_src = (scalar_t*)&vsrc;
      #pragma unroll N
      for(int j = 0; j < N; j++) {
          float val = static_cast<float>(ptr_src[j]);
          val = val > 0 ? val : -val;
          absmax_val = val > absmax_val ? val : absmax_val;
      }
    }

      using BlockReduce = cub::BlockReduce<float, 1024>;
    __shared__ typename BlockReduce::TempStorage reduceStorage;
    float const block_absmax_val_maybe =
        BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim.x);
    __shared__ float block_absmax_val;
    if (tid == 0) {
      block_absmax_val = block_absmax_val_maybe;
      scale[token_idx] = block_absmax_val * 0.0078740157;
    }
    __syncthreads();

    float const tmp_scale = 127.0f *__builtin_mxc_rcpf(block_absmax_val);
    int8_t* ptr_output = out + token_idx * hidden_size;
    for (int i = tid; i < hidden_size; i += stride) {
      VT vsrc = *(VT*)(ptr_input + i);
      VT1 vdst;
      scalar_t *ptr_src = (scalar_t*)&vsrc;
      int8_t* ptr_dst = (int8_t*)&vdst;
      #pragma unroll N
      for(int j = 0; j < N; ++j) {
          ptr_dst[j] = float_to_int8_rn(
          static_cast<float>(ptr_src[j]) * tmp_scale);
      }
      *(VT1*)(ptr_output + i) = vdst;
    }
  }
}

struct SwigluConfig {
    float alpha;
    float beta;
    float limit;
};

template<typename T, typename T1, typename VT, typename VT1, int NUM_VT, int type, bool has_swiglu_limit, bool has_weight, int NUM_THREADS> 
__global__ void silu_and_mul_mask_quant_pack(T* input, T* output,T1* mask, int mask_size, int64_t grid_size, int64_t num_tokens, int64_t hidden_size, int64_t out_stirde, SwigluConfig swiglu_config, T* weight = nullptr)
{
    constexpr int N = sizeof(VT) / sizeof(T);
    int const tid = threadIdx.x;
    __shared__ T1 sm_mask[1024];
    __shared__ T1 sm_stride[1024];
    if(tid < mask_size) {
        sm_mask[tid] = mask[tid];
    }

    int64_t hidden_size2 = hidden_size << 1;
    __syncthreads();
    if(tid < mask_size) {
        T1 tmp = 0;
        for(int i = 0; i < tid; i++) {
        tmp += sm_mask[i];
        }
        sm_stride[tid] = tmp;
    }
    int stride = NUM_THREADS * N;
    __syncthreads();
    int64_t total_tokens = sm_stride[mask_size - 1] + sm_mask[mask_size - 1];

    for(int64_t idx = blockIdx.x; idx < total_tokens; idx += grid_size) {
        float reg_i[NUM_VT][N];
        int64_t token_id = mask_size - 1;
        while(idx < sm_stride[token_id]) {
            token_id--;
        }
        int64_t const token_idx = token_id * num_tokens + idx - sm_stride[token_id];
        const T* ptr_input0 = input + token_idx * hidden_size2;
        const T* ptr_input1 = ptr_input0 + hidden_size;
        float absmax_val = 0.0f;
        T* ptr_weight = weight;
        for(int i = tid*N, j = 0; i < hidden_size; i += stride, j++) {
            VT vsrc0, vsrc1;
            vsrc0 = *(VT*)(ptr_input0 + i);
            vsrc1 = *(VT*)(ptr_input1 + i);
            T* ptr_local0 = (T*)&vsrc0;
            T* ptr_local1 = (T*)&vsrc1;
            VT vweight;
            T* ptr_local_weight = (T*)&vweight;
            if constexpr(has_weight) {
                vweight = *(VT*)(ptr_weight + i);
            }
            #pragma unroll N
            for(int k = 0; k < N; k++) {
                float val0 = static_cast<float>(ptr_local0[k]);
                float val1 = static_cast<float>(ptr_local1[k]);
                if constexpr(has_swiglu_limit) {
                  val0 = min(val0, swiglu_config.limit);
                  val1 = min(max(val1, -swiglu_config.limit), swiglu_config.limit);
                }
                float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0 * swiglu_config.alpha));
                float gate_up = (val1 + swiglu_config.beta) * sigmoid;
                if constexpr(has_weight) {
                  float val2 = static_cast<float>(ptr_local_weight[k]);
                  gate_up = gate_up * val2;
                }
                reg_i[j][k] = gate_up;
                absmax_val = max(absmax_val, abs(gate_up));
            }
        }

        // using BlockReduce = cub::BlockReduce<float, 512>;
        // __shared__ typename BlockReduce::TempStorage reduceStorage;
        // float const block_absmax_val_maybe =
        //     BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim_x);
        // __shared__ float block_absmax_val;
        constexpr int sm_size = NUM_THREADS >> 4;
        constexpr int sm_size2 = sm_size / 2;

        __shared__ float sm_max[sm_size];
        float block_absmax_val;
        if constexpr (sm_size == 32) {
            for(int i = 8; i > 0; i >>= 1) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            __shared__ float sm_max2[sm_size>>4];
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 8; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            int local_group_id = threadIdx.x >> 4;
            int local_lane_id = threadIdx.x & 15;
            if(local_lane_id == 0) {
                sm_max2[local_group_id] = data;
            }
            }
            __syncthreads();
            block_absmax_val = max(sm_max2[0], sm_max2[1]);
        } else if constexpr(sm_size == 16) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i),absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 8; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        } else if constexpr(sm_size == 8) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i) , absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 4; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        } else if constexpr(sm_size == 4) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 2; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        }

        int8_t* ptr_output = (int8_t*)(output + token_idx * out_stirde);
        float* ptr_scale = (float*)(ptr_output + hidden_size);
        if constexpr(type == 0) {
            if (tid == 0) {
              // block_absmax_val = block_absmax_val_maybe;
              ptr_scale[0] = (block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax) * 0.002232142857;
            }
            // __syncthreads();
            float const tmp_scale = 448.0f * __builtin_mxc_rcpf(block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax);
            for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
              VT1 vdst;
              uint32_t* ptr_reg_dst = (uint32_t*)&vdst;
              #pragma unroll
              for(int j = 0; j < N; j += 4) {
                v4f16 reg_tmp;
                #pragma unroll 4
                for(int t = 0; t < 4; t++) {
                  reg_tmp[t] = _Float16(reg_i[k][j + t] * tmp_scale);
                }
                *ptr_reg_dst++ = __builtin_mxc_cvt_pk4_f16tof8(reg_tmp);
              }
              *(VT1*)(ptr_output + i) = vdst;
          }
        } else {
          if (tid == 0) {
              // block_absmax_val = block_absmax_val_maybe;
              ptr_scale[0] = block_absmax_val * 0.0078740157;
          }
          // __syncthreads();
          float const tmp_scale = 127.0f * __builtin_mxc_rcpf(block_absmax_val);
          for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
              VT1 vdst;
              int8_t* ptr_dst = (int8_t*)&vdst;
              #pragma unroll N
              for(int j = 0; j < N; ++j) {
                  ptr_dst[j] = float_to_int8_rn(reg_i[k][j] * tmp_scale);
              }
              *(VT1*)(ptr_output + i) = vdst;
          } 
        }
    }
}

template<typename T, typename T1, typename VT, typename VT1, int NUM_VT, int NUM_THREADS, int type, bool has_swiglu_limit, bool has_weight> 
__global__ void silu_and_mul_mask_quant_pack_1mask(T* input, T* output,T1* mask, int grid_size, int64_t num_tokens, int64_t hidden_size, int64_t out_stirde, SwigluConfig swiglu_config, T* weight = nullptr)
{
    constexpr int N = sizeof(VT) / sizeof(T);
    int const tid = threadIdx.x;
    T1 mask_stride;
    mask_stride = mask[0];
    int64_t hidden_size2 = hidden_size << 1;
    int stride = NUM_THREADS * N;
    int total_tokens = mask_stride;
    T* ptr_weight = weight;
    for(int idx = blockIdx.x; idx < total_tokens; idx += grid_size) {
        float reg_i[NUM_VT][N];
        int64_t const token_idx = idx;
        const T* ptr_input0 = input + token_idx * hidden_size2;
        const T* ptr_input1 = ptr_input0 + hidden_size;
        float absmax_val = 0.0f;
        for(int i = tid*N, j = 0; i < hidden_size; i += stride, j++) {
            VT vsrc0, vsrc1;
            vsrc0 = *(VT*)(ptr_input0 + i);
            vsrc1 = *(VT*)(ptr_input1 + i);
            T* ptr_local0 = (T*)&vsrc0;
            T* ptr_local1 = (T*)&vsrc1;
            VT vweight;
            T* ptr_local_weight = (T*)&vweight;
            if constexpr(has_weight) {
                vweight = *(VT*)(ptr_weight + i);
            }
            #pragma unroll N
            for(int k = 0; k < N; k++) {
                float val0 = static_cast<float>(ptr_local0[k]);
                float val1 = static_cast<float>(ptr_local1[k]);
                if constexpr(has_swiglu_limit) {
                  val0 = min(val0, swiglu_config.limit);
                  val1 = min(max(val1, -swiglu_config.limit), swiglu_config.limit);
                }
                float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0 * swiglu_config.alpha));
                float gate_up = (val1 + swiglu_config.beta) * sigmoid;
                if constexpr(has_weight) {
                  float val2 = static_cast<float>(ptr_local_weight[k]);
                  gate_up = gate_up * val2;
                }
                reg_i[j][k] = gate_up;
                absmax_val = max(absmax_val, abs(gate_up));
            }
        }

        // using BlockReduce = cub::BlockReduce<float, NUM_THREADS>;
        // __shared__ typename BlockReduce::TempStorage reduceStorage;
        // float const block_absmax_val_maybe =
        //    BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, NUM_THREADS);
        // __shared__ float block_absmax_val;
        constexpr int sm_size = NUM_THREADS >> 4;
        constexpr int sm_size2 = sm_size / 2;

        __shared__ float sm_max[sm_size];
        float block_absmax_val;
        if constexpr (sm_size == 32) {
            for(int i = 8; i > 0; i >>= 1) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            __shared__ float sm_max2[sm_size>>4];
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 8; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            int local_group_id = threadIdx.x >> 4;
            int local_lane_id = threadIdx.x & 15;
            if(local_lane_id == 0) {
                sm_max2[local_group_id] = data;
            }
            }
            __syncthreads();
            block_absmax_val = max(sm_max2[0], sm_max2[1]);
        } else if constexpr(sm_size == 16) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i),absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 8; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        } else if constexpr(sm_size == 8) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i) , absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 4; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        } else if constexpr(sm_size == 4) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 2; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        }
        int8_t* ptr_output = (int8_t*)(output + token_idx * out_stirde);
        float* ptr_scale = (float*)(ptr_output + hidden_size);
        if constexpr(type == 0) {
            if (tid == 0) {
              // block_absmax_val = block_absmax_val_maybe;
              ptr_scale[0] = (block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax) * 0.002232142857;
            }
            __syncthreads();
            float const tmp_scale = 448.0f * __builtin_mxc_rcpf(block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax);
            for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
              VT1 vdst;
              uint32_t* ptr_reg_dst = (uint32_t*)&vdst;
              #pragma unroll
              for(int j = 0; j < N; j += 4) {
                v4f16 reg_tmp;
                #pragma unroll 4
                for(int t = 0; t < 4; t++) {
                  reg_tmp[t] = _Float16(reg_i[k][j + t] * tmp_scale);
                }
                *ptr_reg_dst++ = __builtin_mxc_cvt_pk4_f16tof8(reg_tmp);
              }
              *(VT1*)(ptr_output + i) = vdst;
          }
        } else {
          if (tid == 0) {
              // block_absmax_val = block_absmax_val_maybe;
              ptr_scale[0] = block_absmax_val * 0.0078740157;
          }
          __syncthreads();
          float const tmp_scale = 127.0f * __builtin_mxc_rcpf(block_absmax_val);
          for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
              VT1 vdst;
              int8_t* ptr_dst = (int8_t*)&vdst;
              #pragma unroll N
              for(int j = 0; j < N; ++j) {
                  ptr_dst[j] = float_to_int8_rn(reg_i[k][j] * tmp_scale);
              }
              *(VT1*)(ptr_output + i) = vdst;
          } 
        }
    }
}

template<typename T, typename T1, typename VT, typename VT1, typename VMASK_TYPE, int NUM_VT, int NUM_THREADS, int type, bool has_swiglu_limit, bool has_weight> 
__global__ void silu_and_mul_mask_quant_pack_2mask(T* input, T* output,T1* mask, int grid_size, int64_t num_tokens, int64_t hidden_size, int64_t out_stirde, SwigluConfig swiglu_config, T* weight = nullptr)
{
    constexpr int N = sizeof(VT) / sizeof(T);
    int const tid = threadIdx.x;
    VMASK_TYPE vmask_reg = *(VMASK_TYPE*)mask;
    T1 mask_stride[2];
    T1* ptr_mask = (T1*)&vmask_reg;
    mask_stride[0] = 0;
    mask_stride[1] = ptr_mask[0];
    int64_t hidden_size2 = hidden_size << 1;
    int stride = NUM_THREADS * N;
    int total_tokens = ptr_mask[0] + ptr_mask[1];
    T* ptr_weight = weight;
    for(int idx = blockIdx.x; idx < total_tokens; idx += grid_size) {
        float reg_i[NUM_VT][N];
        int64_t const expert_id = idx < mask_stride[1] ? 0 : 1;
        int64_t const token_idx = expert_id * num_tokens + idx - mask_stride[expert_id];
        const T* ptr_input0 = input + token_idx * hidden_size2;
        const T* ptr_input1 = ptr_input0 + hidden_size;
        float absmax_val = 0.0f;
        for(int i = tid*N, j = 0; i < hidden_size; i += stride, j++) {
            VT vsrc0, vsrc1;
            vsrc0 = *(VT*)(ptr_input0 + i);
            vsrc1 = *(VT*)(ptr_input1 + i);
            T* ptr_local0 = (T*)&vsrc0;
            T* ptr_local1 = (T*)&vsrc1;
            VT vweight;
            T* ptr_local_weight = (T*)&vweight;
            if constexpr(has_weight) {
                vweight = *(VT*)(ptr_weight + i);
            }
            #pragma unroll N
            for(int k = 0; k < N; k++) {
                float val0 = static_cast<float>(ptr_local0[k]);
                float val1 = static_cast<float>(ptr_local1[k]);
                if constexpr(has_swiglu_limit) {
                  val0 = min(val0, swiglu_config.limit);
                  val1 = min(max(val1, -swiglu_config.limit), swiglu_config.limit);
                }
                float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0 * swiglu_config.alpha));
                float gate_up = (val1 + swiglu_config.beta) * sigmoid;
                if constexpr(has_weight) {
                  float val2 = static_cast<float>(ptr_local_weight[k]);
                  gate_up = gate_up * val2;
                }
                reg_i[j][k] = gate_up;
                absmax_val = max(absmax_val, abs(gate_up));
            }
        }

        // using BlockReduce = cub::BlockReduce<float, NUM_THREADS>;
        // __shared__ typename BlockReduce::TempStorage reduceStorage;
        // float const block_absmax_val_maybe =
        //    BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, NUM_THREADS);
        // __shared__ float block_absmax_val;
        constexpr int sm_size = NUM_THREADS >> 4;
        constexpr int sm_size2 = sm_size / 2;

        __shared__ float sm_max[sm_size];
        float block_absmax_val;
        if constexpr (sm_size == 32) {
            for(int i = 8; i > 0; i >>= 1) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            __shared__ float sm_max2[sm_size>>4];
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 8; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            int local_group_id = threadIdx.x >> 4;
            int local_lane_id = threadIdx.x & 15;
            if(local_lane_id == 0) {
                sm_max2[local_group_id] = data;
            }
            }
            __syncthreads();
            block_absmax_val = max(sm_max2[0], sm_max2[1]);
        } else if constexpr(sm_size == 16) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i),absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 8; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        } else if constexpr(sm_size == 8) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i) , absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 4; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        } else if constexpr(sm_size == 4) {
            for(int i = 8; i > 0; i >>=1 ) {
            absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
            }
            int lane_id = threadIdx.x & 15;
            int group_id = threadIdx.x >> 4;
            if(lane_id == 0) {
            sm_max[group_id] = absmax_val;
            }
            __syncthreads();
            if(threadIdx.x < sm_size) {
            float data = sm_max[threadIdx.x];
            for(int i = 2; i >= 1; i >>= 1) {
                data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
            }
            if(threadIdx.x == 0) {
                sm_max[0] = data;
            }
            }
            __syncthreads();
            block_absmax_val = sm_max[0];
        }
        int8_t* ptr_output = (int8_t*)(output + token_idx * out_stirde);
        float* ptr_scale = (float*)(ptr_output + hidden_size);
        if constexpr(type == 0) {
            if (tid == 0) {
              // block_absmax_val = block_absmax_val_maybe;
              ptr_scale[0] = (block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax) * 0.002232142857;
            }
            __syncthreads();
            float const tmp_scale = 448.0f * __builtin_mxc_rcpf(block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax);
            for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
              VT1 vdst;
              uint32_t* ptr_reg_dst = (uint32_t*)&vdst;
              #pragma unroll
              for(int j = 0; j < N; j += 4) {
                v4f16 reg_tmp;
                #pragma unroll 4
                for(int t = 0; t < 4; t++) {
                  reg_tmp[t] = _Float16(reg_i[k][j + t] * tmp_scale);
                }
                *ptr_reg_dst++ = __builtin_mxc_cvt_pk4_f16tof8(reg_tmp);
              }
              *(VT1*)(ptr_output + i) = vdst;
          }
        } else {
          if (tid == 0) {
              // block_absmax_val = block_absmax_val_maybe;
              ptr_scale[0] = block_absmax_val * 0.0078740157;
          }
          __syncthreads();
          float const tmp_scale = 127.0f * __builtin_mxc_rcpf(block_absmax_val);
          for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
              VT1 vdst;
              int8_t* ptr_dst = (int8_t*)&vdst;
              #pragma unroll N
              for(int j = 0; j < N; ++j) {
                  ptr_dst[j] = float_to_int8_rn(reg_i[k][j] * tmp_scale);
              }
              *(VT1*)(ptr_output + i) = vdst;
          } 
        }
    }
}

template<typename T, typename VT, typename VT1, int NUM_VT, int type> 
__global__ void silu_and_mul_quant(T* input, int8_t* output, float* scale, int64_t hidden_size, int blockDim_x)
{
    constexpr int N = sizeof(VT) / sizeof(T);
    int const tid = threadIdx.x;
    int stride = blockDim_x * N;
    int64_t const token_idx = blockIdx.x;
    int64_t hidden_size2 = hidden_size << 1;
    const T* ptr_input0 = input + token_idx * hidden_size2;
    const T* ptr_input1 = ptr_input0 + hidden_size;
    float absmax_val = 0.0f;
    float reg_i[NUM_VT][N];
    for(int i = tid*N, j = 0; i < hidden_size; i += stride, j++) {
        VT vsrc0, vsrc1;
        vsrc0 = *(VT*)(ptr_input0 + i);
        vsrc1 = *(VT*)(ptr_input1 + i);
        T* ptr_local0 = (T*)&vsrc0;
        T* ptr_local1 = (T*)&vsrc1;
        #pragma unroll N
        for(int k = 0; k < N; k++) {
            float val0 = static_cast<float>(ptr_local0[k]);
            float val1 = static_cast<float>(ptr_local1[k]);
            float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
            float gate_up = val1 * sigmoid;
            reg_i[j][k] = gate_up;
            absmax_val = max(absmax_val, abs(gate_up));
        }
    }

    // using BlockReduce = cub::BlockReduce<float, 512>;
    // __shared__ typename BlockReduce::TempStorage reduceStorage;
    // float const block_absmax_val_maybe =
    //    BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max(), blockDim_x);
    // __shared__ float block_absmax_val;
    constexpr int sm_size = 512 >> 4;
    __shared__ float sm_max[sm_size];
    float block_absmax_val;
    for(int i = 8; i > 0; i >>= 1) {
    absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
    sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    __shared__ float sm_max2[sm_size>>4];
    if(threadIdx.x < sm_size) {
    float data = sm_max[threadIdx.x];
    for(int i = 8; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
    }
    int local_group_id = threadIdx.x >> 4;
    int local_lane_id = threadIdx.x & 15;
    if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
    }
    }
    __syncthreads();
    block_absmax_val = max(sm_max2[0], sm_max2[1]);
    int8_t* ptr_output = (int8_t*)(output + token_idx * hidden_size);
    float* ptr_scale = scale + token_idx;
    if constexpr(type == 0) {
        if (tid == 0) {
          // block_absmax_val = block_absmax_val_maybe;
          ptr_scale[0] = (block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax) * 0.002232142857;
        }
        __syncthreads();
        float const tmp_scale = 448.0f * __builtin_mxc_rcpf(block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax);
        for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
          VT1 vdst;
          uint32_t* ptr_reg_dst = (uint32_t*)&vdst;
          #pragma unroll
          for(int j = 0; j < N; j += 4) {
            v4f16 reg_tmp;
            #pragma unroll 4
            for(int t = 0; t < 4; t++) {
              reg_tmp[t] = _Float16(reg_i[k][j + t] * tmp_scale);
            }
            *ptr_reg_dst++ = __builtin_mxc_cvt_pk4_f16tof8(reg_tmp);
          }
          *(VT1*)(ptr_output + i) = vdst;
      }
    } else {
      if (tid == 0) {
          // block_absmax_val = block_absmax_val_maybe;
          ptr_scale[0] = block_absmax_val * 0.0078740157;
      }
      __syncthreads();
      float const tmp_scale = 127.0f * __builtin_mxc_rcpf(block_absmax_val);
      for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
          VT1 vdst;
          int8_t* ptr_dst = (int8_t*)&vdst;
          #pragma unroll N
          for(int j = 0; j < N; ++j) {
              ptr_dst[j] = float_to_int8_rn(reg_i[k][j] * tmp_scale);
          }
          *(VT1*)(ptr_output + i) = vdst;
      } 
    }
}

template<typename T, typename VT, typename VT1, int NUM_VT, int type> 
__global__ void silu_and_mul_sm_quant(T* input, int8_t* output, float* scale, int64_t hidden_size, int blockDim_x)
{
    constexpr int N = sizeof(VT) / sizeof(T);
    int const tid = threadIdx.x;
    int stride = blockDim_x * N;
    int64_t const token_idx = blockIdx.x;
    int64_t hidden_size2 = hidden_size << 1;
    const T* ptr_input0 = input + token_idx * hidden_size2;
    const T* ptr_input1 = ptr_input0 + hidden_size;
    float absmax_val = 0.0f;
    float reg_i[4][N];
    __shared__ float sm_gate[4096];
    int hidden_size1 = stride * 4;
    for(int i = tid*N, j = 0; i < hidden_size1; i += stride, j++) {
        VT vsrc0, vsrc1;
        vsrc0 = *(VT*)(ptr_input0 + i);
        vsrc1 = *(VT*)(ptr_input1 + i);
        T* ptr_local0 = (T*)&vsrc0;
        T* ptr_local1 = (T*)&vsrc1;
        #pragma unroll N
        for(int k = 0; k < N; k++) {
            float val0 = static_cast<float>(ptr_local0[k]);
            float val1 = static_cast<float>(ptr_local1[k]);
            float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
            float gate_up = val1 * sigmoid;
            reg_i[j][k] = gate_up;
            absmax_val = max(absmax_val, abs(gate_up));
        }
    }
    const T* ptr_input2 = ptr_input0 + hidden_size1;
    const T* ptr_input3 = ptr_input1 + hidden_size1;
    int remain_hidden_size = hidden_size - hidden_size1;
    for(int i = tid*N; i < remain_hidden_size; i += stride) {
        VT vsrc0, vsrc1;
        vsrc0 = *(VT*)(ptr_input2 + i);
        vsrc1 = *(VT*)(ptr_input3 + i);
        T* ptr_local0 = (T*)&vsrc0;
        T* ptr_local1 = (T*)&vsrc1;
        float* ptr_sm = sm_gate + i;
        #pragma unroll N
        for(int k = 0; k < N; k++) {
            float val0 = static_cast<float>(ptr_local0[k]);
            float val1 = static_cast<float>(ptr_local1[k]);
            float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
            float gate_up = val1 * sigmoid;
            ptr_sm[k] = gate_up;
            absmax_val = max(absmax_val, abs(gate_up));
        }
    }

    // using BlockReduce = cub::BlockReduce<float, 512>;
    // __shared__ typename BlockReduce::TempStorage reduceStorage;
    // float const block_absmax_val_maybe =
    //    BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max(), blockDim_x);
    // __shared__ float block_absmax_val;
    constexpr int sm_size = 512 >> 4;
    __shared__ float sm_max[sm_size];
    float block_absmax_val;
    for(int i = 8; i > 0; i >>= 1) {
    absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
    sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    __shared__ float sm_max2[sm_size>>4];
    if(threadIdx.x < sm_size) {
    float data = sm_max[threadIdx.x];
    for(int i = 8; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
    }
    int local_group_id = threadIdx.x >> 4;
    int local_lane_id = threadIdx.x & 15;
    if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
    }
    }
    __syncthreads();
    block_absmax_val = max(sm_max2[0], sm_max2[1]);
    int8_t* ptr_output = (int8_t*)(output + token_idx * hidden_size);
    if constexpr(type == 0) {
      if (tid == 0) {
        // block_absmax_val = block_absmax_val_maybe;
        scale[token_idx] = (block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax) * 0.002232142857;
      }
    } else {
      if (tid == 0) {
          // block_absmax_val = block_absmax_val_maybe;
          scale[token_idx] = block_absmax_val * 0.0078740157;
      }
    }
    __syncthreads();
    float tmp_scale;
    if constexpr(type == 0) {
      tmp_scale = 448.0f * __builtin_mxc_rcpf(block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax);
    } else {
      tmp_scale = 127.0f * __builtin_mxc_rcpf(block_absmax_val);
    }

    for (int i = tid*N, k = 0; i < hidden_size1; i += stride, k++) {
        VT1 vdst;
        if constexpr(type == 0) {
            uint32_t* ptr_reg_dst = (uint32_t*)&vdst;
            #pragma unroll
            for(int j = 0; j < N; j += 4) {
              v4f16 reg_tmp;
              #pragma unroll 4
              for(int t = 0; t < 4; t++) {
                reg_tmp[t] = _Float16(reg_i[k][j + t] * tmp_scale);
              }
              *ptr_reg_dst++ = __builtin_mxc_cvt_pk4_f16tof8(reg_tmp);
            }
        } else {
          int8_t* ptr_dst = (int8_t*)&vdst;
          #pragma unroll N
          for(int j = 0; j < N; ++j) {
              ptr_dst[j] = float_to_int8_rn(reg_i[k][j] * tmp_scale);
          }
        }
        *(VT1*)(ptr_output + i) = vdst;
    }

    ptr_output = ptr_output + hidden_size1;
    for(int i = tid*N; i < remain_hidden_size; i += stride) {
        VT1 vdst;
        float* ptr_sm = sm_gate + i;
        if constexpr(type == 0) {
          uint32_t* ptr_reg_dst = (uint32_t*)&vdst;
          #pragma unroll
          for(int j = 0; j < N; j += 4) {
            v4f16 reg_tmp;
            #pragma unroll 4
            for(int t = 0; t < 4; t++) {
              reg_tmp[t] = _Float16(ptr_sm[j + t] * tmp_scale);
            }
            *ptr_reg_dst++ = __builtin_mxc_cvt_pk4_f16tof8(reg_tmp);
          }
        } else {
          int8_t* ptr_dst = (int8_t*)&vdst;
          #pragma unroll N
          for(int j = 0; j < N; ++j) {
              ptr_dst[j] = float_to_int8_rn(ptr_sm[j] * tmp_scale);
          }
        }
        *(VT1*)(ptr_output + i) = vdst;
    }
}

#define SILU_SMOOTH_LUT_SIZE 65536
__device__ float g_silu_smooth_lut_bf16[SILU_SMOOTH_LUT_SIZE];
__device__ float g_silu_smooth_lut_f16[SILU_SMOOTH_LUT_SIZE];
__device__ int g_silu_smooth_lut_ready;

// One-time on-device silu table builder. Launched as a single block so
// __syncthreads orders every table write before the ready flag is published;
// any kernel launched later on the same stream (incl. inside a cuda graph)
// therefore observes a complete table. Later launches early-out on the flag.
__global__ void init_silu_smooth_lut_kernel() {
    if (g_silu_smooth_lut_ready != 0) return;
    for (int i = threadIdx.x; i < SILU_SMOOTH_LUT_SIZE; i += blockDim.x) {
        // bf16 bit pattern i -> fp32 -> silu (same fp32 formula as the
        // sizeof(T)==4 path in silu_and_mul_smooth_quant below)
        float const xb = __int_as_float((unsigned)i << 16);
        g_silu_smooth_lut_bf16[i] = xb * __builtin_mxc_rcpf(1.0f + __builtin_expf(-xb));
        // fp16 bit pattern i -> fp32 -> silu
        at::Half h;
        h.x = (unsigned short)i;
        float const xh = static_cast<float>(h);
        g_silu_smooth_lut_f16[i] = xh * __builtin_mxc_rcpf(1.0f + __builtin_expf(-xh));
    }
    __syncthreads();
    if (threadIdx.x == 0) g_silu_smooth_lut_ready = 1;
}

template<typename T, typename VT, typename VT1, int NUM_VT, int type, int BLOCK>
__global__ void silu_and_mul_smooth_quant(const T* __restrict__ input, int8_t* __restrict__ output,
                                          float* __restrict__ per_token_scale,
                                          const float* __restrict__ smooth_scale,
                                          int64_t inner_hidden_size,
                                          int64_t num_tokens, int m_rows)
{
    static_assert(sizeof(T) == 4 || std::is_same<T, at::BFloat16>::value ||
                      std::is_same<T, at::Half>::value,
                  "silu_and_mul_smooth_quant: LUT path needs a known 16-bit dtype");
    constexpr int N = sizeof(VT) / sizeof(T);
    int const tid = threadIdx.x;
    constexpr int stride = BLOCK * N;
    int64_t const token_base = (int64_t)blockIdx.x * m_rows;

    // Per-thread smooth_scale slice (columns tid*N + j*stride .. +N), loaded
    // once and reused by every token row this block owns.
    float sm[NUM_VT][N];
    #pragma unroll
    for (int j = 0; j < NUM_VT; ++j) {
        int const col = tid * N + j * stride;
        if (col < inner_hidden_size) {
            // inner_hidden_size % N == 0 and col % N == 0 -> 16B aligned float4s
            float4 const* p = reinterpret_cast<float4 const*>(smooth_scale + col);
            #pragma unroll
            for (int s = 0; s < N; s += 4) {
                float4 v = p[s >> 2];
                sm[j][s + 0] = v.x;  sm[j][s + 1] = v.y;
                sm[j][s + 2] = v.z;  sm[j][s + 3] = v.w;
            }
        }
    }

    // absmax staging: one partial per 16-lane shuffle group. sm_size = BLOCK/16
    // is a compile-time constant so the thread-0 fold below fully unrolls - a
    // runtime-bounded fold here was measured to cost 26 registers
    constexpr int sm_size = BLOCK >> 4;
    __shared__ __align__(16) float sm_max[sm_size];
    __shared__ float sm_max2;
    for (int m = 0; m < m_rows; ++m) {
        int64_t const token_idx = token_base + m;
        if (token_idx >= num_tokens) break; // uniform per block -> barrier safe
        const T* ptr_input0 = input + token_idx * (inner_hidden_size << 1);
        const T* ptr_input1 = ptr_input0 + inner_hidden_size;

        // pass 1: swiglu * smooth -> registers, per-thread absmax. x1/x2 are
        // single-pass streams -> non-temporal loads (keep the LUT L2-resident)
        float absmax_val = 0.0f;
        float reg_i[NUM_VT][N];
        #pragma unroll
        for (int j = 0; j < NUM_VT; ++j) {
            int const col = tid * N + j * stride;
            if (col < inner_hidden_size) {
                VT vsrc0 = dq_nt_load<VT>(ptr_input0 + col);
                VT vsrc1 = dq_nt_load<VT>(ptr_input1 + col);
                if constexpr (sizeof(T) == 4) {
                    // fp32: silu via hardware exp + fast reciprocal (a 65536-entry
                    // LUT cannot cover 2^32 fp32 bit patterns)
                    T const* ptr_local0 = reinterpret_cast<T const*>(&vsrc0);
                    T const* ptr_local1 = reinterpret_cast<T const*>(&vsrc1);
                    #pragma unroll
                    for (int k = 0; k < N; ++k) {
                        float val0 = static_cast<float>(ptr_local0[k]);
                        float val1 = static_cast<float>(ptr_local1[k]);
                        float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
                        float gate_up = val1 * sigmoid * sm[j][k];
                        reg_i[j][k] = gate_up;
                        absmax_val = fmaxf(absmax_val, fabsf(gate_up));
                    }
                } else if constexpr (std::is_same<T, at::BFloat16>::value) {
                    // bf16: silu through the LUT (bit-identical to the fp32 path
                    // above; bf16->fp32 is a 16-bit shift). One u32 word carries
                    // two elements, so the four bit-ops below serve both.
                    uint32_t const* w0 = reinterpret_cast<uint32_t const*>(&vsrc0);
                    uint32_t const* w1 = reinterpret_cast<uint32_t const*>(&vsrc1);
                    #pragma unroll
                    for (int w = 0; w < N / 2; ++w) {
                        uint32_t const gw = w0[w];
                        uint32_t const uw = w1[w];
                        float const s_lo = g_silu_smooth_lut_bf16[gw & 0xffffu];
                        float const s_hi = g_silu_smooth_lut_bf16[gw >> 16];
                        float const up_lo = __int_as_float(uw << 16);
                        float const up_hi = __int_as_float(uw & 0xffff0000u);
                        float const g0 = s_lo * up_lo * sm[j][2 * w];
                        float const g1 = s_hi * up_hi * sm[j][2 * w + 1];
                        reg_i[j][2 * w] = g0;
                        reg_i[j][2 * w + 1] = g1;
                        absmax_val = fmaxf(absmax_val, fmaxf(fabsf(g0), fabsf(g1)));
                    }
                } else {
                    // fp16: LUT indexed by the raw 16-bit pattern (bit-identical
                    // to the fp32 path); the up-conversion is a real cvt, not a
                    // shift, so this path stays scalar
                    uint16_t const* b0 = reinterpret_cast<uint16_t const*>(&vsrc0);
                    T const* ptr_local1 = reinterpret_cast<T const*>(&vsrc1);
                    #pragma unroll
                    for (int k = 0; k < N; ++k) {
                        float sigmoid = g_silu_smooth_lut_f16[b0[k]];
                        float val1 = static_cast<float>(ptr_local1[k]);
                        float gate_up = val1 * sigmoid * sm[j][k];
                        reg_i[j][k] = gate_up;
                        absmax_val = fmaxf(absmax_val, fabsf(gate_up));
                    }
                }
            }
        }

        // block absmax, 2-stage: every 16-lane shuffle subgroup reduces to its
        // leader, the sm_size leaders store one partial each, then thread 0
        // folds the partials in a fully unrolled scalar chain (constexpr
        // sm_size keeps the fold's registers out of the main loop's live
        // set). Two barriers per row order the single buffers: row m+1's
        // partial writes happen only after every thread passed the second
        // barrier of row m, i.e. after all row-m reads are complete.
        #pragma unroll
        for (int i = 8; i > 0; i >>= 1)
            absmax_val = fmaxf(absmax_val, __shfl_down_sync_16(0xffffffffffffffff, absmax_val, i));
        if ((tid & 15) == 0)
            sm_max[tid >> 4] = absmax_val;
        __syncthreads();
        if (tid == 0) {
            float v = sm_max[0];
            #pragma unroll
            for (int g = 1; g < sm_size; ++g)
                v = fmaxf(v, sm_max[g]);
            sm_max2 = v;
        }
        __syncthreads();
        float const block_absmax_val = sm_max2;

        // per-token scale output = absmax / QMAX (reciprocal of the internal
        // quant factor, matching smooth_per_token_dynamic_quant)
        if (tid == 0) {
            if constexpr (type == 0)  // fp8 e4m3
                per_token_scale[token_idx] = (block_absmax_val > 0.f ? block_absmax_val : kFp8MinAbsMax) * 0.002232142857f;
            else                      // int8
                per_token_scale[token_idx] = block_absmax_val * 0.0078740157f;
        }
        float const tmp_scale = (type == 0 ? 448.0f : 127.0f) * __builtin_mxc_rcpf(block_absmax_val);

        // pass 2: quantize straight from registers (SREG, no second global
        // read); q is write-once -> non-temporal store
        int8_t* ptr_output = output + token_idx * inner_hidden_size;
        #pragma unroll
        for (int j = 0; j < NUM_VT; ++j) {
            int const col = tid * N + j * stride;
            if (col < inner_hidden_size) {
                VT1 vdst;
                if constexpr (type == 0) {  // fp8: clamp +-448 then HW 4-wide pack
                    uint32_t* ptr_reg_dst = reinterpret_cast<uint32_t*>(&vdst);
                    #pragma unroll
                    for (int s = 0; s < N; s += 4) {
                        v4f32 reg_tmp;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            float q = reg_i[j][s + t] * tmp_scale;
                            reg_tmp[t] = fminf(fmaxf(q, -448.0f), 448.0f);
                        }
                        *ptr_reg_dst++ = __builtin_mxc_cvt_pk4_f32tof8(reg_tmp);
                    }
                } else {                   // int8: round-half-even + clamp +-127
                    int8_t* ptr_dst = reinterpret_cast<int8_t*>(&vdst);
                    #pragma unroll
                    for (int k = 0; k < N; ++k)
                        ptr_dst[k] = float_to_int8_rn(reg_i[j][k] * tmp_scale);
                }
                dq_nt_store<VT1>(ptr_output + col, vdst);
            }
        }
    }
}

template<typename T, typename T1, int type>
void launch_silu_mul_quant_pack(T* input, T* output, T1* mask, int64_t num_tokens, int64_t hidden_size, int64_t out_stride, int64_t mask_size,cudaStream_t stream, SwigluConfig swiglu_config, T* weight = nullptr) {
    int dev = 0;
    cudaGetDevice(&dev);
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    int gridsize = sm_count*4;
    int64_t inner_hidden_size = hidden_size / 2;
    int blocksize = 512;
    int N = sizeof(float4) / sizeof(T);
    if(mask_size == 1 && N == 8&&(inner_hidden_size & (N - 1)) == 0 && (out_stride & (N -1)) == 0) {
        int base = blocksize * N;
        if(inner_hidden_size <= 64*N) {
          gridsize = gridsize * 8;
          if(weight != nullptr) {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 64, type, true, true><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 64, type, false, true><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          } else {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 64, type, true, false><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 64, type, false, false><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          }
        } else if(inner_hidden_size <= 128*N) {
            gridsize = gridsize * 4;
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 128, type, true, true><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 128, type, false, true><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 128, type, true, false><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 128, type, false, false><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
          }
        } else if(inner_hidden_size <= 256*N) {
          gridsize = gridsize * 2;
          if(weight != nullptr) {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 256, type, true, true><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 256, type, false, true><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          } else {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 256, type, true, false><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 256, type, false, false><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          }
        } else if(inner_hidden_size <= base) {
           if(weight != nullptr) {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          } else {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 1, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          }
        } else if(inner_hidden_size <= base*2) {
          if(weight != nullptr) {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 2, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 2, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          } else {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 2, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 2, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          }

        } else if(inner_hidden_size <= base * 3) {
          if(weight != nullptr) {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 3, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 3, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          } else {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 3, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 3, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          }
        } else if(inner_hidden_size <= base * 4) {
          if(weight != nullptr) {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 4, 512, type,true,true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 4, 512, type,false,true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          } else {
            if(swiglu_config.limit > 0.0) {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 4, 512, type,true,false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            } else {
              silu_and_mul_mask_quant_pack_1mask<T, T1, float4, float2, 4, 512, type,false,false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
            }
          }
        } else {
            TORCH_CHECK(false, "silu_and_mul_mask_quant_pack_1mask: inner_hidden_size ", inner_hidden_size,
                        " exceeds max supported (base*4=", base * 4, ", mask_size=", mask_size,
                        ", sizeof(T1)=", sizeof(T1), ", type=", type, ")");
        }
    } else if(mask_size == 2 && (N == 8&&(inner_hidden_size & (N - 1)) == 0 && (out_stride & (N -1)) == 0)) {
        int base = blocksize * N;
        if(sizeof(T1) == 4) {
          if(inner_hidden_size <= 64 * N) {
            gridsize = gridsize * 8;
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 64, type, true, true><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 64, type, false, true><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 64, type, true, false><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 64, type, false, false><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else if(inner_hidden_size <= 128 * N){
            gridsize = gridsize * 4;
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 128, type, true, true><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 128, type, false, true><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 128, type, true, false><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 128, type, false, false><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else if(inner_hidden_size <= 256 * N) {
            gridsize = gridsize * 2;
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 256, type, true, true><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 256, type, false, true><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 256, type, true, false><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 256, type, false, false><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else if(inner_hidden_size <= base) {
              if(weight != nullptr) {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 512,type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 512,type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              } else {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 512,type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 1, 512,type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              }
          } else if(inner_hidden_size <= base*2) {
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 2, 512,type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 2, 512,type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 2, 512,type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 2, 512,type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else if(inner_hidden_size <= base * 3) {
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 3, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 3, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 3, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 3, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else if(inner_hidden_size <= base * 4) {
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 4, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 4, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 4, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float2, 4, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else {
              TORCH_CHECK(false, "silu_and_mul_mask_quant_pack_2mask (sizeof(T1)=4): inner_hidden_size ",
                          inner_hidden_size, " exceeds max supported (base*4=", base * 4,
                          ", mask_size=", mask_size, ", type=", type, ")");
          }
        } else if(sizeof(T1) == 8) {
          if(inner_hidden_size <= 64 * N) {
            gridsize = gridsize * 8;
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 64, type, true, true><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 64, type, false, true><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 64, type, true, false><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 64, type, false, false><<<gridsize, 64,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else if(inner_hidden_size <= 128 * N) {
            gridsize = gridsize * 4;
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 128, type, true, true><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 128, type, false, true><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 128, type, true, false><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 128, type, false, false><<<gridsize, 128,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else if(inner_hidden_size <= 256 * N) {
            gridsize = gridsize * 2;
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 256, type, true, true><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 256, type, false, true><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 256, type, true, false><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 256, type, false, false><<<gridsize, 256,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
          } else if(inner_hidden_size <= base) {
              if(weight != nullptr) {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              } else {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 1, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              }
          } else if(inner_hidden_size <= base*2) {
              if(weight != nullptr) {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 2, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 2, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              } else {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 2, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 2, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              }
              // silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 2, 512, type><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride);
          } else if(inner_hidden_size <= base * 3) {
              if(weight != nullptr) {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 3, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 3, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              } else {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 3, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 3, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              }
              // silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 3,512, type><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride);
          } else if(inner_hidden_size <= base * 4) {
              if(weight != nullptr) {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 4, 512, type, true, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 4, 512, type, false, true><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              } else {
                if(swiglu_config.limit > 0.0) {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 4, 512, type, true, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                } else {
                  silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 4, 512, type, false, false><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
                }
              }
              // silu_and_mul_mask_quant_pack_2mask<T, T1, float4, float2, float4, 4, 512, type><<<gridsize, 512,0,stream>>>(input, output, mask, gridsize, num_tokens, inner_hidden_size, out_stride);
          } else {
              TORCH_CHECK(false, "silu_and_mul_mask_quant_pack_2mask (sizeof(T1)=8): inner_hidden_size ",
                          inner_hidden_size, " exceeds max supported (base*4=", base * 4,
                          ", mask_size=", mask_size, ", type=", type, ")");
          }
        }

    } else if(N == 8&&(inner_hidden_size & (N - 1)) == 0 && (out_stride & (N -1)) == 0) {
        int base = blocksize * N;
        if(inner_hidden_size <= 64 * N) {
            constexpr int NUM_THREADS = 64;
            gridsize = gridsize * 8;
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, true, true, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, false, true, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, true, false, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, false, false, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
        } else if(inner_hidden_size <= 128 * N) {
            constexpr int NUM_THREADS = 128;
            gridsize = gridsize * 4;
            // silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, NUM_THREADS);
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, true, true, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, false, true, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, true, false, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, false, false, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
        } else if(inner_hidden_size <= 256 * N) {
            constexpr int NUM_THREADS = 256;
            gridsize = gridsize * 2;
            // silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, NUM_THREADS);
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, true, true, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, false, true, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, true, false, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, false, false, NUM_THREADS><<<gridsize, NUM_THREADS,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
        } else if(inner_hidden_size <= base) {
            // silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, blocksize);
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, true, true, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, false, true, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, true, false, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 1, type, false, false, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
        } else if(inner_hidden_size <= base*2) {
            // silu_and_mul_mask_quant_pack<T, T1, float4, float2, 2, type><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, blocksize);
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 2, type, true, true, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 2, type, false, true, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 2, type, true, false, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 2, type, false, false, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
        } else if(inner_hidden_size <= base * 3) {
            // silu_and_mul_mask_quant_pack<T, T1, float4, float2, 3, type><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, blocksize);
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 3, type, true, true, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 3, type, false, true, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 3, type, true, false, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 3, type, false, false, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
        } else if(inner_hidden_size <= base * 4) {
            // silu_and_mul_mask_quant_pack<T, T1, float4, float2, 4, type><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, blocksize);
            if(weight != nullptr) {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 4, type, true, true, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 4, type, false, true, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            } else {
              if(swiglu_config.limit > 0.0) {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 4, type, true, false, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              } else {
                silu_and_mul_mask_quant_pack<T, T1, float4, float2, 4, type, false, false, 512><<<gridsize, blocksize,0,stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, out_stride, swiglu_config, weight);
              }
            }
        } else {
            TORCH_CHECK(false, "silu_and_mul_mask_quant_pack: inner_hidden_size ", inner_hidden_size,
                        " exceeds max supported (base*4=", base * 4, ", mask_size=", mask_size,
                        ", sizeof(T1)=", sizeof(T1), ", type=", type, ")");
        }
    } else {
        TORCH_CHECK(false, "launch_silu_mul_quant_pack: unsupported configuration: inner_hidden_size=",
                    inner_hidden_size, ", N=", N, ", mask_size=", mask_size,
                    ", out_stride=", out_stride, ", sizeof(T1)=", sizeof(T1), ", type=", type,
                    " (requires N==8 and inner_hidden_size%N==0 and out_stride%N==0)");
    }
}

template<typename T, int type>
void launch_silu_mul_quan_no_mask(T* input, int8_t* output, float* scale, int64_t num_tokens, int64_t hidden_size,cudaStream_t stream) {
    int64_t inner_hidden_size = hidden_size / 2;
    int blocksize = 512;
    int N = sizeof(float4) / sizeof(T);
    if(N == 8&&(inner_hidden_size & (N - 1)) == 0) {
        int base = blocksize * N;
        if(inner_hidden_size <= base) {
            silu_and_mul_quant<T, float4, float2, 1, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else if(inner_hidden_size <= base*2) {
            silu_and_mul_quant<T, float4, float2, 2, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else if(inner_hidden_size <= base * 3) {
            silu_and_mul_quant<T, float4, float2, 3, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else if(inner_hidden_size <= base * 4) {
            silu_and_mul_quant<T, float4, float2, 4, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else if(inner_hidden_size <= base*4 + 4096) {
            silu_and_mul_sm_quant<T, float4, float2, 4, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else {
            TORCH_CHECK(false, "silu_and_mul_quant (N=8): inner_hidden_size ", inner_hidden_size,
                        " exceeds max supported (base*4+4096=", base * 4 + 4096, ", type=", type, ")");
        }
    } else if(N == 4 && (inner_hidden_size & (N - 1)) == 0) {
        int base = blocksize * N;
        if(inner_hidden_size <= base) {
            silu_and_mul_quant<T, float4, float, 1, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else if(inner_hidden_size <= base*2) {
            silu_and_mul_quant<T, float4, float, 2, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else if(inner_hidden_size <= base * 3) {
            silu_and_mul_quant<T, float4, float, 3, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else if(inner_hidden_size <= base * 4) {
            silu_and_mul_quant<T, float4, float, 4, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else if(inner_hidden_size <= base * 8) {
            silu_and_mul_quant<T, float4, float, 8, type><<<num_tokens, blocksize,0,stream>>>(input, output, scale, inner_hidden_size, blocksize);
        } else {
            TORCH_CHECK(false, "silu_and_mul_quant (N=4): inner_hidden_size ", inner_hidden_size,
                        " exceeds max supported (base*8=", base * 8, ", type=", type, ")");
        }
    } else {
        TORCH_CHECK(false, "launch_silu_mul_quan_no_mask: unsupported configuration: inner_hidden_size=",
                    inner_hidden_size, ", N=", N, ", type=", type,
                    " (requires N==4 or N==8 with inner_hidden_size%N==0)");
    }
}

template<typename T, int type>
void launch_silu_mul_smooth_quan_no_mask(const T* input, int8_t* output, float* per_token_scale,
                                         const float* smooth_scale, int64_t num_tokens,
                                         int64_t hidden_size, cudaStream_t stream) {
    int64_t inner_hidden_size = hidden_size / 2;
    // silu LUT init: single block, early-outs through the device-side ready
    // flag after its first run. Same stream as the consumer kernel below ->
    // stream ordered, and recorded by cuda graph capture like any launch.
    init_silu_smooth_lut_kernel<<<1, 512, 0, stream>>>();
    constexpr int blocksize = 448;
    int m_rows = 1;
    if (num_tokens >= 1024) m_rows = 2;
    if (num_tokens >= 1536) m_rows = 4;
    int64_t gridsize = (num_tokens + m_rows - 1) / m_rows;
    if (gridsize < 1) gridsize = 1;
    int N = sizeof(float4) / sizeof(T);
    if (N == 8 && (inner_hidden_size & (N - 1)) == 0) {
        int base = blocksize * N;
        if (inner_hidden_size <= base) {
            silu_and_mul_smooth_quant<T, float4, float2, 1, type, blocksize><<<gridsize, blocksize,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else if (inner_hidden_size <= base * 2) {
            silu_and_mul_smooth_quant<T, float4, float2, 2, type, blocksize><<<gridsize, blocksize,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else if (inner_hidden_size <= base * 3) {
            silu_and_mul_smooth_quant<T, float4, float2, 3, type, blocksize><<<gridsize, blocksize,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else if (inner_hidden_size <= 576 * N * 3) {
            // wide-block tier: 576*8*3 = 13824 columns at the NUM_VT=3
            // register footprint (70 regs -> 3 resident blocks/AP)
            silu_and_mul_smooth_quant<T, float4, float2, 3, type, 576><<<gridsize, 576,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else if (inner_hidden_size <= 896 * N * 2) {
            // 896*8*2 = 14336 columns at the NUM_VT=2 footprint (54 regs ->
            // 2 resident blocks/AP)
            silu_and_mul_smooth_quant<T, float4, float2, 2, type, 896><<<gridsize, 896,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else {
            TORCH_CHECK(false, "launch_silu_mul_smooth_quan_no_mask (N=8): inner_hidden_size ", inner_hidden_size,
                        " exceeds max supported (", 896 * N * 2, ", type=", type, ")");
        }
    } else if (N == 4 && (inner_hidden_size & (N - 1)) == 0) {
        int base = blocksize * N;
        if (inner_hidden_size <= base) {
            silu_and_mul_smooth_quant<T, float4, float, 1, type, blocksize><<<gridsize, blocksize,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else if (inner_hidden_size <= base * 2) {
            silu_and_mul_smooth_quant<T, float4, float, 2, type, blocksize><<<gridsize, blocksize,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else if (inner_hidden_size <= base * 3) {
            silu_and_mul_smooth_quant<T, float4, float, 3, type, blocksize><<<gridsize, blocksize,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else if (inner_hidden_size <= base * 4) {
            silu_and_mul_smooth_quant<T, float4, float, 4, type, blocksize><<<gridsize, blocksize,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else if (inner_hidden_size <= base * 8) {
            silu_and_mul_smooth_quant<T, float4, float, 8, type, blocksize><<<gridsize, blocksize,0,stream>>>(input, output, per_token_scale, smooth_scale, inner_hidden_size, num_tokens, m_rows);
        } else {
            TORCH_CHECK(false, "launch_silu_mul_smooth_quan_no_mask (N=4): inner_hidden_size ", inner_hidden_size,
                        " exceeds max supported (base*8=", base * 8, ", type=", type, ")");
        }
    } else {
        TORCH_CHECK(false, "launch_silu_mul_smooth_quan_no_mask: unsupported configuration: inner_hidden_size=",
                    inner_hidden_size, ", N=", N, ", type=", type,
                    " (requires N==4 or N==8 with inner_hidden_size%N==0)");
    }
}
template<typename T, typename T_IDS, typename VT, typename VT1, int NUM_VT, bool HAS_SCALE, typename OUT_T = int8_t, int NUM_THREADS=512> 
__global__ void silu_and_mul_reorder_quant(const T* input, const float* input_scale, OUT_T* output, float* scale, const T_IDS* reorder_topk_ids, int start_expert_id, int end_expert_id, int64_t hidden_size)
{
    constexpr int N = sizeof(VT) / sizeof(T);
    int const tid = threadIdx.x;
    int stride = NUM_THREADS * N;
    T_IDS reorder_tokens = reorder_topk_ids[blockIdx.x];
    if(reorder_tokens < start_expert_id || reorder_tokens > end_expert_id) return;
    float value_scale = 1;
    if constexpr(HAS_SCALE) {
      value_scale = input_scale[reorder_tokens - start_expert_id];
      value_scale = 1.0 / value_scale;
    }
    int64_t token_idx = blockIdx.x;
    int64_t hidden_size2 = hidden_size << 1;
    const T* ptr_input0 = input + token_idx * hidden_size2;
    const T* ptr_input1 = ptr_input0 + hidden_size;
    float absmax_val = 0.0f;
    float reg_i[NUM_VT][N];
    for(int i = tid*N, j = 0; i < hidden_size; i += stride, j++) {
        VT vsrc0 = dq_nt_load<VT>(ptr_input0 + i);
        VT vsrc1 = dq_nt_load<VT>(ptr_input1 + i);
        T* ptr_local0 = (T*)&vsrc0;
        T* ptr_local1 = (T*)&vsrc1;
        #pragma unroll N
        for(int k = 0; k < N; k++) {
            float val0 = static_cast<float>(ptr_local0[k]);
            float val1 = static_cast<float>(ptr_local1[k]);
            float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
            float gate_up = val1 * sigmoid;
            if constexpr(HAS_SCALE) {
              gate_up = gate_up * value_scale;
            }
            reg_i[j][k] = gate_up;
            absmax_val = max(absmax_val, abs(gate_up));
        }
    }

    // using BlockReduce = cub::BlockReduce<float, NUM_THREADS>;
    // __shared__ typename BlockReduce::TempStorage reduceStorage;
    // float const block_absmax_val_maybe =
    //     BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, NUM_THREADS);
    // __shared__ float block_absmax_val;
    constexpr int sm_size = 512 >> 4;
    __shared__ float sm_max[sm_size];
    float block_absmax_val;
    for(int i = 8; i > 0; i >>= 1) {
    absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
    sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    __shared__ float sm_max2[sm_size>>4];
    if(threadIdx.x < sm_size) {
    float data = sm_max[threadIdx.x];
    for(int i = 8; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
    }
    int local_group_id = threadIdx.x >> 4;
    int local_lane_id = threadIdx.x & 15;
    if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
    }
    }
    __syncthreads();
    block_absmax_val = max(sm_max2[0], sm_max2[1]);
    OUT_T* ptr_output = (OUT_T*)(output + token_idx * hidden_size);
    if (tid == 0) {
        // block_absmax_val = block_absmax_val_maybe;
        scale[token_idx] = block_absmax_val * (dq_inv_qmax<OUT_T>::value);
    }
    float const tmp_scale = (dq_qmax<OUT_T>::value) * __builtin_mxc_rcpf(block_absmax_val);
    for (int i = tid*N, k = 0; i < hidden_size; i += stride, k++) {
        VT1 vdst;
        if constexpr (dq_is_fp8<OUT_T>::value) {
            uint32_t* ptr_pk = (uint32_t*)&vdst;
            #pragma unroll
            for(int p = 0; p < N/4; ++p) {
                dq_v4f32 tmp;
                #pragma unroll
                for(int t = 0; t < 4; ++t) {
                    float rq = reg_i[k][p*4+t] * tmp_scale;
                    rq = fminf(fmaxf(rq, -448.0f), 448.0f);
                    tmp[t] = rq;
                }
                ptr_pk[p] = __builtin_mxc_cvt_pk4_f32tof8(tmp);
            }
        } else {
            int8_t* ptr_dst = (int8_t*)&vdst;
            #pragma unroll N
            for(int j = 0; j < N; ++j) {
                ptr_dst[j] = float_to_int8_rn(reg_i[k][j] * tmp_scale);
            }
        }
        dq_nt_store<VT1>(ptr_output + i, vdst);
    }
}



template<typename T, typename TYPE_IDS, typename VT, typename VT1, int NUM_VT, bool HAS_SCALE, typename OUT_T = int8_t> 
__global__ void silu_and_mul_sm_reorder_quant(const T* input, const float* input_scale, OUT_T* output, float* scale, const TYPE_IDS* reorder_topk_ids, int start_expert_id, int end_expert_id, int64_t hidden_size, int blockDim_x)
{
    constexpr int N = sizeof(VT) / sizeof(T);
    int const tid = threadIdx.x;
    int stride = blockDim_x * N;
    TYPE_IDS reorder_tokens = reorder_topk_ids[blockIdx.x];
    if(reorder_tokens < start_expert_id || reorder_tokens > end_expert_id) return;
    int64_t token_idx = blockIdx.x;
    int64_t hidden_size2 = hidden_size << 1;
    const T* ptr_input0 = input + token_idx * hidden_size2;
    const T* ptr_input1 = ptr_input0 + hidden_size;
    float absmax_val = 0.0f;
    float reg_i[4][N];
    __shared__ float sm_gate[4096];
    int hidden_size1 = stride * 4;
    float value_scale = 1;
    if constexpr(HAS_SCALE) {
      value_scale = input_scale[reorder_tokens - start_expert_id];
      value_scale = 1.0 / value_scale;
    }
    for(int i = tid*N, j = 0; i < hidden_size1; i += stride, j++) {
        VT vsrc0, vsrc1;
        vsrc0 = *(VT*)(ptr_input0 + i);
        vsrc1 = *(VT*)(ptr_input1 + i);
        T* ptr_local0 = (T*)&vsrc0;
        T* ptr_local1 = (T*)&vsrc1;
        #pragma unroll N
        for(int k = 0; k < N; k++) {
            float val0 = static_cast<float>(ptr_local0[k]);
            float val1 = static_cast<float>(ptr_local1[k]);
            float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
            float gate_up = val1 * sigmoid;
            if constexpr(HAS_SCALE) {
              gate_up = gate_up * value_scale;
            }
            reg_i[j][k] = gate_up;
            absmax_val = max(absmax_val, abs(gate_up));
        }
    }
    const T* ptr_input2 = ptr_input0 + hidden_size1;
    const T* ptr_input3 = ptr_input1 + hidden_size1;
    int remain_hidden_size = hidden_size - hidden_size1;
    for(int i = tid*N; i < remain_hidden_size; i += stride) {
        VT vsrc0, vsrc1;
        vsrc0 = *(VT*)(ptr_input2 + i);
        vsrc1 = *(VT*)(ptr_input3 + i);
        T* ptr_local0 = (T*)&vsrc0;
        T* ptr_local1 = (T*)&vsrc1;
        float* ptr_sm = sm_gate + i;
        #pragma unroll N
        for(int k = 0; k < N; k++) {
            float val0 = static_cast<float>(ptr_local0[k]);
            float val1 = static_cast<float>(ptr_local1[k]);
            float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
            float gate_up = val1 * sigmoid;
            if constexpr(HAS_SCALE) {
              gate_up = gate_up * value_scale;
            }
            ptr_sm[k] = gate_up;
            absmax_val = max(absmax_val, abs(gate_up));
        }
    }

    // using BlockReduce = cub::BlockReduce<float, 512>;
    // __shared__ typename BlockReduce::TempStorage reduceStorage;
    // float const block_absmax_val_maybe =
    //     BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, blockDim_x);
    // __shared__ float block_absmax_val;
    constexpr int sm_size = 512 >> 4;
    __shared__ float sm_max[sm_size];
    float block_absmax_val;
    for(int i = 8; i > 0; i >>= 1) {
    absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
    sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    __shared__ float sm_max2[sm_size>>4];
    if(threadIdx.x < sm_size) {
    float data = sm_max[threadIdx.x];
    for(int i = 8; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
    }
    int local_group_id = threadIdx.x >> 4;
    int local_lane_id = threadIdx.x & 15;
    if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
    }
    }
    __syncthreads();
    block_absmax_val = max(sm_max2[0], sm_max2[1]);
    OUT_T* ptr_output = (OUT_T*)(output + token_idx * hidden_size);
    if (tid == 0) {
        // block_absmax_val = block_absmax_val_maybe;
        scale[token_idx] = block_absmax_val * (dq_inv_qmax<OUT_T>::value);
    }
    float const tmp_scale = (dq_qmax<OUT_T>::value) * __builtin_mxc_rcpf(block_absmax_val);
    for (int i = tid*N, k = 0; i < hidden_size1; i += stride, k++) {
        VT1 vdst;
        if constexpr (dq_is_fp8<OUT_T>::value) {
            uint32_t* ptr_pk = (uint32_t*)&vdst;
            #pragma unroll
            for(int p = 0; p < N/4; ++p) {
                dq_v4f32 tmp;
                #pragma unroll
                for(int t = 0; t < 4; ++t) {
                    float rq = reg_i[k][p*4+t] * tmp_scale;
                    rq = fminf(fmaxf(rq, -448.0f), 448.0f);
                    tmp[t] = rq;
                }
                ptr_pk[p] = __builtin_mxc_cvt_pk4_f32tof8(tmp);
            }
        } else {
            int8_t* ptr_dst = (int8_t*)&vdst;
            #pragma unroll N
            for(int j = 0; j < N; ++j) {
                ptr_dst[j] = float_to_int8_rn(reg_i[k][j] * tmp_scale);
            }
        }
        dq_nt_store<VT1>(ptr_output + i, vdst);
    }

    ptr_output = ptr_output + hidden_size1;
    for(int i = tid*N; i < remain_hidden_size; i += stride) {
        VT1 vdst;
        float* ptr_sm = sm_gate + i;
        if constexpr (dq_is_fp8<OUT_T>::value) {
            uint32_t* ptr_pk = (uint32_t*)&vdst;
            #pragma unroll
            for(int p = 0; p < N/4; ++p) {
                dq_v4f32 tmp;
                #pragma unroll
                for(int t = 0; t < 4; ++t) {
                    float rq = ptr_sm[p*4+t] * tmp_scale;
                    rq = fminf(fmaxf(rq, -448.0f), 448.0f);
                    tmp[t] = rq;
                }
                ptr_pk[p] = __builtin_mxc_cvt_pk4_f32tof8(tmp);
            }
        } else {
            int8_t* ptr_dst = (int8_t*)&vdst;
            #pragma unroll N
            for(int j = 0; j < N; ++j) {
                ptr_dst[j] = float_to_int8_rn(ptr_sm[j] * tmp_scale);
            }
        }
        dq_nt_store<VT1>(ptr_output + i, vdst);
    }
}

template<typename T, typename TYPE_IDS, bool HAS_SCALE, int NUM_THREADS, typename OUT_T = int8_t> 
__global__ void silu_and_mul_common_reorder_quant(const T* input, const float* input_scale, OUT_T* output, float* scale, const TYPE_IDS* reorder_topk_ids, int start_expert_id, int end_expert_id, int64_t hidden_size)
{
    int const tid = threadIdx.x;
    TYPE_IDS reorder_tokens = reorder_topk_ids[blockIdx.x];
    if(reorder_tokens < start_expert_id || reorder_tokens > end_expert_id) return;
    int64_t token_idx = blockIdx.x;
    int64_t hidden_size2 = hidden_size << 1;
    const T* ptr_input0 = input + token_idx * hidden_size2;
    const T* ptr_input1 = ptr_input0 + hidden_size;
    float absmax_val = 0.0f;
    float value_scale = 1;
    if constexpr(HAS_SCALE) {
      value_scale = input_scale[reorder_tokens - start_expert_id];
      value_scale = 1.0 / value_scale;
    }
    for(int i = tid; i < hidden_size; i += NUM_THREADS) {
        float val0 = static_cast<float>(ptr_input0[i]);
        float val1 = static_cast<float>(ptr_input1[i]);
        float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
        float gate_up = val1 * sigmoid;
        if constexpr(HAS_SCALE) {
          gate_up = gate_up * value_scale;
        }
        absmax_val = max(absmax_val, abs(gate_up));
    }

    // using BlockReduce = cub::BlockReduce<float, NUM_THREADS>;
    // __shared__ typename BlockReduce::TempStorage reduceStorage;
    // float const block_absmax_val_maybe =
    //     BlockReduce(reduceStorage).Reduce(absmax_val, cub::Max{}, NUM_THREADS);
    // __shared__ float block_absmax_val;
    constexpr int sm_size = 512 >> 4;
    __shared__ float sm_max[sm_size];
    float block_absmax_val;
    for(int i = 8; i > 0; i >>= 1) {
    absmax_val = max(__shfl_down_sync_16(0xffffffffffffffff, absmax_val, i), absmax_val);
    }
    int lane_id = threadIdx.x & 15;
    int group_id = threadIdx.x >> 4;
    if(lane_id == 0) {
    sm_max[group_id] = absmax_val;
    }
    __syncthreads();
    __shared__ float sm_max2[sm_size>>4];
    if(threadIdx.x < sm_size) {
    float data = sm_max[threadIdx.x];
    for(int i = 8; i >= 1; i >>= 1) {
        data = max(__shfl_down_sync_16(0xffffffffffffffff, data, i), data);
    }
    int local_group_id = threadIdx.x >> 4;
    int local_lane_id = threadIdx.x & 15;
    if(local_lane_id == 0) {
        sm_max2[local_group_id] = data;
    }
    }
    __syncthreads();
    block_absmax_val = max(sm_max2[0], sm_max2[1]);
    OUT_T* ptr_output = (OUT_T*)(output + token_idx * hidden_size);
    if (tid == 0) {
        // block_absmax_val = block_absmax_val_maybe;
        scale[token_idx] = block_absmax_val * (dq_inv_qmax<OUT_T>::value);
    }
    float const tmp_scale = (dq_qmax<OUT_T>::value) * __builtin_mxc_rcpf(block_absmax_val);
    for(int i = tid; i < hidden_size; i += NUM_THREADS) {
        float val0 = static_cast<float>(ptr_input0[i]);
        float val1 = static_cast<float>(ptr_input1[i]);
        float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
        float gate_up = val1 * sigmoid;
        if constexpr(HAS_SCALE) {
          gate_up = gate_up * value_scale;
        }
        if constexpr (dq_is_fp8<OUT_T>::value) {
            float rq = fminf(fmaxf(gate_up * tmp_scale, -448.0f), 448.0f);
            ptr_output[i] = (OUT_T)(__maca_fp8_e4m3)rq;
        } else {
            ptr_output[i] = float_to_int8_rn(gate_up * tmp_scale);
        }
    }
}

template<typename T>
static __device__ __forceinline__ T float_to_dstT(float value) {
  return static_cast<T>(value);
}

template<>
static __device__ __forceinline__ maca_bfloat16 float_to_dstT(float value) {
  return __float2bfloat16(value);
}

template<>
static __device__ __forceinline__ half float_to_dstT(float value) {
  return __float2half(value);
}


template<typename T, typename TYPE_IDS, bool HAS_SCALE, int NUM_THREADS> 
__global__ void silu_and_mul_common_reorder(const T* input, const float* input_scale, T* output, const TYPE_IDS* reorder_topk_ids, int start_expert_id, int end_expert_id, int64_t hidden_size)
{
    int const tid = threadIdx.x;
    TYPE_IDS reorder_tokens = reorder_topk_ids[blockIdx.x];
    if(reorder_tokens < start_expert_id || reorder_tokens > end_expert_id) return;
    int64_t token_idx = blockIdx.x;
    int64_t hidden_size2 = hidden_size << 1;
    const T* ptr_input0 = input + token_idx * hidden_size2;
    const T* ptr_input1 = ptr_input0 + hidden_size;
    T* ptr_output = output + token_idx * hidden_size;
    float value_scale = 1;
    if constexpr(HAS_SCALE) {
      value_scale = input_scale[reorder_tokens - start_expert_id];
      value_scale = 1.0 / value_scale;
    }
    for(int i = tid; i < hidden_size; i += NUM_THREADS) {
        float val0 = static_cast<float>(ptr_input0[i]);
        float val1 = static_cast<float>(ptr_input1[i]);
        float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
        float gate_up = val1 * sigmoid;
        if constexpr(HAS_SCALE) {
          gate_up = gate_up * value_scale;
        }
      ptr_output[i] = float_to_dstT<T>(gate_up);
    }
}

template<typename T, typename TYPE_IDS, bool HAS_SCALE>
void launch_silu_mul_reorder_topk(const T* input, const float* input_scale, T* output, const TYPE_IDS* reorder_topk_ids, int start_expert_id, int end_expert_id, int64_t num_tokens, int64_t hidden_size,cudaStream_t stream) {
  int64_t inner_hidden_size = hidden_size / 2;
  int blocksize = 512;
  silu_and_mul_common_reorder<T, TYPE_IDS, HAS_SCALE, 512><<<num_tokens, blocksize, 0, stream>>>(input, input_scale, output, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
}

template<typename T, typename TYPE_IDS, bool HAS_SCALE, typename OUT_T = int8_t>
void launch_silu_mul_reorder_topk_quant(const T* input, const float* input_scale, OUT_T* output, float* scale, const TYPE_IDS* reorder_topk_ids, int start_expert_id, int end_expert_id, int64_t num_tokens, int64_t hidden_size,cudaStream_t stream) {
    int64_t inner_hidden_size = hidden_size / 2;
    int blocksize = 512;
    int N = sizeof(float4) / sizeof(T);
    bool use_opt = 0;
    if(N == 8&&(inner_hidden_size & (N - 1)) == 0) {
        int base = blocksize * N;
        if(inner_hidden_size <= base) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float2, 1, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        } else if(inner_hidden_size <= base*2) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float2, 2, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        } else if(inner_hidden_size <= base * 3) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float2, 3, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        } else if(inner_hidden_size <= base * 4) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float2, 4, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        } else if(inner_hidden_size <= base*4 + 4096) {
            use_opt = 1;
            silu_and_mul_sm_reorder_quant<T, TYPE_IDS, float4, float2, 4, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size, blocksize);
        }
    } else if(N == 4 && (inner_hidden_size & (N - 1)) == 0) {
        int base = blocksize * N;
        if(inner_hidden_size <= base) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float, 1, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        } else if(inner_hidden_size <= base*2) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float, 2, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        } else if(inner_hidden_size <= base * 3) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float, 3, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        } else if(inner_hidden_size <= base * 4) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float, 4, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        } else if(inner_hidden_size <= base * 8) {
            use_opt = 1;
            silu_and_mul_reorder_quant<T, TYPE_IDS, float4, float, 8, HAS_SCALE, OUT_T><<<num_tokens, blocksize,0,stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
        }
    }
    if(!use_opt) silu_and_mul_common_reorder_quant<T, TYPE_IDS, HAS_SCALE, 512, OUT_T><<<num_tokens, blocksize, 0, stream>>>(input, input_scale, output, scale, reorder_topk_ids, start_expert_id, end_expert_id, inner_hidden_size);
}

void static_scaled_int8_quant(at::Tensor& out,          // [..., hidden_size]
                              at::Tensor const& input,  // [..., hidden_size]
                              at::Tensor const& scale,
                              c10::optional<at::Tensor> const& azp) {
  TORCH_CHECK(input.is_contiguous());
  TORCH_CHECK(out.is_contiguous());
  TORCH_CHECK(scale.numel() == 1);
  TORCH_CHECK(!azp || azp->numel() == 1);

  int const hidden_size = input.size(-1);
  int const num_tokens = input.numel() / hidden_size;
  dim3 const grid(num_tokens);
  dim3 const block(std::min(hidden_size, 1024));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  MOE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "static_scaled_int8_quant_kernel", [&] {
        if (!azp) {
          static_scaled_int8_quant_kernel<scalar_t, float>
              <<<grid, block, 0, stream>>>(
                  input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(),
                  scale.data_ptr<float>(), hidden_size);
        } else {
          static_scaled_int8_azp_quant_kernel<scalar_t, float, int32_t>
              <<<grid, block, 0, stream>>>(
                  input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(),
                  scale.data_ptr<float>(), azp->data_ptr<int32_t>(),
                  hidden_size);
        }
      });
}

void dynamic_scaled_int8_quant(
    at::Tensor& out,          // [..., hidden_size]
    at::Tensor const& input,  // [..., hidden_size]
    at::Tensor& scales, c10::optional<at::Tensor> const& azp) {
  TORCH_CHECK(input.is_contiguous());
  TORCH_CHECK(out.is_contiguous());
  TORCH_CHECK(scales.is_contiguous());
  TORCH_CHECK(!azp || azp->is_contiguous());

  int const hidden_size = input.size(-1);
  int const num_tokens = input.numel() / hidden_size;
  dim3 const grid(num_tokens,1,1);
  dim3 const block(std::min(hidden_size, 1024));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  MOE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "dynamic_scaled_int8_quant_kernel", [&] {
        if (!azp) {
          int n = 16 / sizeof(scalar_t);
          if(hidden_size <= 4096) {
            if (num_tokens <= 32) {
              n = 8 / sizeof(scalar_t);
              if (((hidden_size & (n - 1)) == 0) && n == 4) {
                if(hidden_size > 512 * n) {
                  dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float2, float, 1024, false><<<grid, 1024, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
                } else if(hidden_size > 256 * n) {
                  dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float2, float, 512, false><<<grid, 512, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
                } else if(hidden_size > 128 * n) {
                  dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float2, float, 256, false><<<grid, 256, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
                } else {
                  dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float2, float, 128, false><<<grid, 128, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
                }
              }
            } else if (((hidden_size & (n - 1)) == 0) && n == 8) {
              if(hidden_size > 256 * n) {
                dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float4, float2, 512, false><<<grid, 512, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
              } else if(hidden_size > 128 * n) {
                dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float4, float2, 256, false><<<grid, 256, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
              } else if(hidden_size > 64 * n) {
                dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float4, float2, 128, false><<<grid, 128, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
              } else {
                dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float4, float2, 64, false><<<grid, 64, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
              }
            }
          } else if(hidden_size > 4096 &&hidden_size <= 8192 && ((hidden_size & (2*n - 1)) == 0) && n == 8) {
            int blocksize = 512;
            dynamic_scaled_int8_quant_kernel_reg_opt<scalar_t, float, float4, float4, false><<<grid, blocksize, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize, num_tokens);
          } else if(hidden_size <= 8064 && (hidden_size & (n - 1)) == 0 && n == 8) {
            int blocksize = 512;
            dynamic_scaled_int8_quant_kernel_sm_opt<scalar_t, float, float4, float2,false><<<grid, blocksize, 0, stream>>>(
              input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize,num_tokens);
          } else if(hidden_size >= 16384 && hidden_size <= 18432 && (hidden_size & (n - 1)) == 0 && n == 8) {
            dynamic_scaled_int8_quant_kernel_lh_opt<scalar_t, float, float4, float2, 3,1024, false><<<grid, 1024, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens);
          } else if (hidden_size > 8064 && ((hidden_size & (n - 1)) == 0 && n == 8)) {
            int blocksize = 1024;
            dynamic_scaled_int8_quant_kernel_opt<scalar_t, float,float4,float2, false>
                    <<<grid, blocksize, 0, stream>>>(
                        input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize, num_tokens);
          } else {
              dynamic_scaled_int8_quant_kernel<scalar_t, float, false>
                  <<<grid, block, 0, stream>>>(
                      input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(),
                      scales.data_ptr<float>(), hidden_size, num_tokens);
          }
        } else {
          dynamic_scaled_int8_azp_quant_kernel<scalar_t, float, int32_t, false>
              <<<grid, block, 0, stream>>>(
                  input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(),
                  scales.data_ptr<float>(), azp->data_ptr<int32_t>(),
                  hidden_size, num_tokens);
        }
      });
}

void dynamic_scaled_int8_mask_quant(
    at::Tensor& out,          // [..., hidden_size]
    at::Tensor const& input,  // [..., hidden_size]
    at::Tensor const &mask,
    at::Tensor& scales, c10::optional<at::Tensor> const& azp) {
  TORCH_CHECK(input.is_contiguous());
  TORCH_CHECK(out.is_contiguous());
  TORCH_CHECK(scales.is_contiguous());
  TORCH_CHECK(mask.is_contiguous());
  TORCH_CHECK(!azp || azp->is_contiguous());

  int const hidden_size = input.size(-1);
  int const num_tokens = input.numel() / hidden_size;
  int const mask_size = mask.numel();
  int const num_tokens_batch = num_tokens / mask_size;
  dim3 const grid(num_tokens_batch, mask_size, 1);
  dim3 const block(std::min(hidden_size, 1024));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  MOE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "dynamic_scaled_int8_quant_kernel_mask", [&] {
        if (!azp) {
          int n = 16 / sizeof(scalar_t);
          if(mask_size < 16) {
            int dev = 0;
            cudaGetDevice(&dev);
            int sm_count = 0;
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
            int gridsize = sm_count*4;
            if(hidden_size <= 4096 && ((hidden_size & (n - 1)) == 0) && n == 8) {
              int blocksize = 512;
              dynamic_scaled_int8_quant_mask_kernel_sreg_opt<scalar_t, float, float4, float2><<<gridsize, blocksize, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize,num_tokens_batch,mask_size,gridsize,mask.data_ptr<int>());
            } else if(hidden_size > 4096 &&hidden_size <= 8192 && ((hidden_size & (2*n - 1)) == 0) && n == 8) {
                int blocksize = 512;
              dynamic_scaled_int8_quant_mask_kernel_reg_opt<scalar_t, float, float4, float4><<<gridsize, blocksize, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize,num_tokens_batch,mask_size, gridsize,mask.data_ptr<int>());
            } else if(hidden_size <= 8064 && (hidden_size & (n - 1)) == 0 && n == 8) {
                int blocksize = 512;
                dynamic_scaled_int8_quant_mask_kernel_sm_opt<scalar_t, float, float4, float2><<<gridsize, blocksize, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize,num_tokens_batch,mask_size, gridsize, mask.data_ptr<int>());
            } else if(hidden_size > 8064 && ((hidden_size & (n - 1)) == 0 && n == 8)){
                int blocksize = 1024;
                dynamic_scaled_int8_quant_mask_kernel_opt<scalar_t, float,float4,float2>
                        <<<gridsize, blocksize, 0, stream>>>(
                            input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize,num_tokens_batch,mask_size, gridsize, mask.data_ptr<int>());
            } else {
              dynamic_scaled_int8_quant_mask_kernel<scalar_t, float>
                    <<<gridsize, block, 0, stream>>>(
                        input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(),
                        scales.data_ptr<float>(), hidden_size, num_tokens_batch, mask_size, gridsize, mask.data_ptr<int>());
            }
          } else {
            if(hidden_size <= 4096 && ((hidden_size & (n - 1)) == 0) && n == 8) {
              if(hidden_size > 256*n) {
                dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float4, float2,512,true><<<grid, 512, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens_batch, mask.data_ptr<int>());
              } else if(hidden_size > 128*n) {
                dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float4, float2,256,true><<<grid, 256, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens_batch, mask.data_ptr<int>());
              } else if(hidden_size > 64*n) {
                dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float4, float2,128,true><<<grid, 128, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens_batch, mask.data_ptr<int>());
              } else {
                dynamic_scaled_int8_quant_kernel_sreg_opt<scalar_t, float, float4, float2,64,true><<<grid, 64, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size, num_tokens_batch, mask.data_ptr<int>());
              }
            } else if(hidden_size > 4096 &&hidden_size <= 8192 && ((hidden_size & (2*n - 1)) == 0) && n == 8) {
              int blocksize = 512;
              dynamic_scaled_int8_quant_kernel_reg_opt<scalar_t, float, float4, float4, true><<<grid, blocksize, 0, stream>>>(input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize,num_tokens_batch,mask.data_ptr<int>());
            } else if(hidden_size <= 8064 && (hidden_size & (n - 1)) == 0 && n == 8) {
              int blocksize = 512;
              dynamic_scaled_int8_quant_kernel_sm_opt<scalar_t, float, float4, float2, true><<<grid, blocksize, 0, stream>>>(
                input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize, num_tokens_batch,mask.data_ptr<int>());
            } else if (hidden_size > 8064 && ((hidden_size & (n - 1)) == 0 && n == 8)) {
              int blocksize = 1024;
              dynamic_scaled_int8_quant_kernel_opt<scalar_t, float,float4,float2, true>
                      <<<grid, blocksize, 0, stream>>>(
                          input.data_ptr<scalar_t>(),out.data_ptr<int8_t>(),scales.data_ptr<float>(),hidden_size,blocksize, num_tokens_batch, mask.data_ptr<int>());
            } else {
                dynamic_scaled_int8_quant_kernel<scalar_t, float,true>
                    <<<grid, block, 0, stream>>>(
                        input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(),
                        scales.data_ptr<float>(), hidden_size, num_tokens_batch, mask.data_ptr<int>());
            }
          }
        } else {
          dynamic_scaled_int8_azp_quant_kernel<scalar_t, float, int32_t,true>
              <<<grid, block, 0, stream>>>(
                  input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(),
                  scales.data_ptr<float>(), azp->data_ptr<int32_t>(),
                  hidden_size, num_tokens_batch, mask.data_ptr<int>());
        }
      });
}


void fused_silu_mul_dq_mask_quant_pack(
    at::Tensor& out,          
    at::Tensor const& input, 
    at::Tensor const &mask,
    c10::optional<float> _swiglu_limit,
    c10::optional<at::Tensor> weight,
    float gemm1_alpha,
    float gemm1_limit)
{
  DEBUG_TRACE_PARAMS(out, input, mask, _swiglu_limit, weight, gemm1_alpha, gemm1_limit);
  DEBUG_DUMP_PARAMS(out, input, mask, _swiglu_limit, weight, gemm1_alpha, gemm1_limit);

  TORCH_CHECK(input.is_contiguous());
  TORCH_CHECK(out.is_contiguous());
  TORCH_CHECK(mask.is_contiguous());
  int64_t const hidden_size = input.size(-1);
  int64_t const num_tokens = input.numel() / hidden_size;
  int64_t const mask_size = mask.numel();
  int64_t const num_tokens_batch = num_tokens / mask_size;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int64_t out_stride = ((hidden_size/4 + 2) + 255)/ 256 * 256;

  // A1 packed-buffer capacity guard: every active row is written at `out_stride` elements, so `out` must
  // be a packed buffer covering num_tokens * out_stride elements. A natural
  // [..., hidden/2] allocation is smaller than that whenever hidden < 512, and
  // the kernel would then write past the end of the tensor.
  {
    int64_t const need_elems = num_tokens * out_stride;
    TORCH_CHECK(
        out.numel() >= need_elems,
        "fused_silu_mul_dq_mask_quant_pack: out buffer too small for the packed layout: need ",
        need_elems * out.element_size(), " bytes (", num_tokens, " rows x ",
        out_stride * out.element_size(), " B stride), got ",
        out.numel() * out.element_size(), " bytes. Pass a packed buffer of at least ",
        need_elems, " elements, or use hidden_size >= 512.");
  }
  float swiglu_limit = _swiglu_limit.has_value()?_swiglu_limit.value():0.0;
  TORCH_CHECK(gemm1_limit >= 0.0f, "gemm1_limit must be greater than or equal to zero");
  TORCH_CHECK(!(gemm1_limit > 0.0f && swiglu_limit > 0.0f),
              "swiglu_limit and gemm1_limit cannot both be enabled");
  bool const use_gpt_oss_swiglu = gemm1_limit > 0.0f;
  SwigluConfig const swiglu_config{
      use_gpt_oss_swiglu ? gemm1_alpha : 1.0f,
      use_gpt_oss_swiglu ? 1.0f : 0.0f,
      use_gpt_oss_swiglu ? gemm1_limit : swiglu_limit};
  TORCH_CHECK(mask_size <= 1024 && mask_size >= 0, "mask_size must less than or equal 1024 and must large or equal zero");
  TORCH_CHECK(input.element_size() == 2, "only support fp16 or bf16");
  TORCH_CHECK((hidden_size &1) == 0, "hiddensize must can be divided by 2");
  TORCH_CHECK(((hidden_size /2) & 7) == 0, "half hiddensize must can be diveded by 8");
  TORCH_CHECK(mask.element_size() == 8 || mask.element_size() == 4, "mask tensor only support int/int64_t type");
  TORCH_CHECK(hidden_size <= 32768, "hidden_size only support less than or equal 32768");
  
  if(weight.has_value()) {
    const auto &w = weight.value();
    switch(mask.element_size()) {
      case 8:
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_quant_pack", [&] {
          launch_silu_mul_quant_pack<scalar_t, int64_t, 1>(input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), mask.data_ptr<int64_t>(), num_tokens_batch, hidden_size, out_stride, mask_size, stream, swiglu_config, w.data_ptr<scalar_t>());
        });
      break;
      case 4:
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_quant_pack", [&] {
          launch_silu_mul_quant_pack<scalar_t, int32_t, 1>(input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), mask.data_ptr<int32_t>(), num_tokens_batch, hidden_size, out_stride, mask_size, stream, swiglu_config, w.data_ptr<scalar_t>());
        });
        break;
      default:
        TORCH_CHECK(false, "Unsupported mask element size: expected 4 (int32) or 8 (int64), got ", mask.element_size());
    }
  } else {
    switch(mask.element_size()) {
      case 8:
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_quant_pack", [&] {
          launch_silu_mul_quant_pack<scalar_t, int64_t, 1>(input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), mask.data_ptr<int64_t>(), num_tokens_batch, hidden_size, out_stride, mask_size, stream, swiglu_config, nullptr);
        });
      break;
      case 4:
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_quant_pack", [&] {
          launch_silu_mul_quant_pack<scalar_t, int32_t, 1>(input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), mask.data_ptr<int32_t>(), num_tokens_batch, hidden_size, out_stride, mask_size, stream, swiglu_config, nullptr);
        });
        break;
      default:
        TORCH_CHECK(false, "Unsupported mask element size: expected 4 (int32) or 8 (int64), got ", mask.element_size());
    }
  }
}

void fused_silu_mul_dq_mask_quant_fp8_pack(
    torch::Tensor& out,          
    torch::Tensor const& input, 
    torch::Tensor const &mask)
{
  DEBUG_TRACE_PARAMS(out, input, mask);
  DEBUG_DUMP_PARAMS(out, input, mask);

  TORCH_CHECK(input.is_contiguous());
  TORCH_CHECK(out.is_contiguous());
  TORCH_CHECK(mask.is_contiguous());
  TORCH_CHECK(
      input.dtype() == torch::kBFloat16 ||
      input.dtype() == torch::kFloat16 ||
      input.dtype() == torch::kFloat32,
      "fused_silu_mul_dq_mask_fp8_quant only supports bfloat16, float16 or float32, got ",
      c10::toString(input.dtype())
  );
  TORCH_CHECK(
      mask.dtype() == torch::kInt32 || mask.dtype() == torch::kInt64,
      "fused_silu_mul_dq_mask_fp8_quant only supports int32 or int64 for mask dtype, got ",
      c10::toString(mask.dtype())
  );
  int64_t const hidden_size = input.size(-1);
  int64_t const num_tokens = input.numel() / hidden_size;
  int64_t const mask_size = mask.numel();
  int64_t const num_tokens_batch = num_tokens / mask_size;

  TORCH_CHECK(
      hidden_size % 2 == 0,
      "fused_silu_mul_dq_mask_fp8_quant: hidden_size must be even, got ",
      hidden_size
  );
    
  TORCH_CHECK(
      num_tokens % mask_size == 0,
      "fused_silu_mul_dq_mask_fp8_quant: num_tokens (",
      num_tokens,
      ") must be divisible by mask_size (",
      mask_size,
      ")"
  );
    
  TORCH_CHECK(
      out.size(-1) == hidden_size / 2,
      "fused_silu_mul_dq_mask_fp8_quant: out last dim must be hidden_size/2 (",
      hidden_size / 2,
      "), got ",
      out.size(-1)
  );



  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int64_t out_stride = ((hidden_size/4 + 2) + 255)/ 256 * 256;

  {
    int64_t const need_elems = num_tokens * out_stride;
    TORCH_CHECK(
        out.numel() >= need_elems,
        "fused_silu_mul_dq_mask_quant_fp8_pack: out buffer too small for the packed layout: need ",
        need_elems * out.element_size(), " bytes (", num_tokens, " rows x ",
        out_stride * out.element_size(), " B stride), got ",
        out.numel() * out.element_size(), " bytes. Pass a packed buffer of at least ",
        need_elems, " elements, or use hidden_size >= 512.");
  }
  SwigluConfig const swiglu_config{1.0f, 0.0f, 0.0f};
  
  switch(mask.element_size()) {
    case 8:
      MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_quant_pack", [&] {
        launch_silu_mul_quant_pack<scalar_t, int64_t, 0>(input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), mask.data_ptr<int64_t>(), num_tokens_batch, hidden_size, out_stride, mask_size, stream, swiglu_config, nullptr);
      });
    break;
    case 4:
       MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_quant_pack", [&] {
        launch_silu_mul_quant_pack<scalar_t, int32_t, 0>(input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), mask.data_ptr<int32_t>(), num_tokens_batch, hidden_size, out_stride, mask_size, stream, swiglu_config, nullptr);
      });
      break;
    default:
      TORCH_CHECK(false, "Unsupported mask element size: expected 4 (int32) or 8 (int64), got ", mask.element_size());
  }
}

void fused_silu_mul_dq_quant_interface(
    torch::Tensor& out,
    torch::Tensor& scale,   
    torch::Tensor const& input)
{
  DEBUG_TRACE_PARAMS(out, scale, input);
  DEBUG_DUMP_PARAMS(out, scale, input);

  TORCH_CHECK(input.is_contiguous());
  TORCH_CHECK(scale.is_contiguous());
  TORCH_CHECK(out.is_contiguous());

  TORCH_CHECK(
      input.dim() >= 1 && out.dim() >= 1 && scale.dim() >= 1,
      "input, out and scale must have at least 1 dimension");

  TORCH_CHECK(
      input.size(0) == out.size(0),
      "input and out must have the same first dimension, but got input.size(0)=",
      input.size(0), ", out.size(0)=", out.size(0));

  TORCH_CHECK(
      input.size(0) == scale.size(0),
      "input and scale must have the same first dimension, but got input.size(0)=",
      input.size(0), ", scale.size(0)=", scale.size(0));
  int64_t const hidden_size = input.size(-1);
  int64_t const num_tokens = input.numel() / hidden_size;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if(out.dtype() == torch::kFloat8_e4m3fn) {
      MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_quan_no_mask", [&] {
      launch_silu_mul_quan_no_mask<scalar_t, 0>(input.data_ptr<scalar_t>(), reinterpret_cast<int8_t*>(out.data_ptr()), scale.data_ptr<float>(), num_tokens, hidden_size, stream);
    });
  } else {
    MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_quan_no_mask", [&] {
      launch_silu_mul_quan_no_mask<scalar_t, 1>(input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(), scale.data_ptr<float>(), num_tokens, hidden_size, stream);
    });
  }
}

void fused_silu_mul_dq_quant_smooth_interface(
    torch::Tensor& out,
    torch::Tensor& scale,
    torch::Tensor const& input,
    torch::Tensor& per_token_scale)
{
    DEBUG_TRACE_PARAMS(out, scale, input, per_token_scale);
    DEBUG_DUMP_PARAMS(out, scale, input, per_token_scale);

    TORCH_CHECK(input.is_contiguous());
    TORCH_CHECK(scale.is_contiguous());
    TORCH_CHECK(out.is_contiguous());
    TORCH_CHECK(per_token_scale.is_contiguous());
    TORCH_CHECK(
        input.dim() >= 1 && out.dim() >= 1,
        "input and out must have at least 1 dimension");

    int64_t const hidden_size = input.size(-1);
    int64_t const num_tokens = input.numel() / hidden_size;
    int64_t const inner_hidden_size = hidden_size / 2;
    TORCH_CHECK(hidden_size % 2 == 0,
                "fused_silu_mul_dq_quant: input.size(-1) must be even, got ", hidden_size);

    if (scale.numel() == num_tokens) {
        // per_token mode: reuse the existing 3-arg entry, byte-for-byte.
        fused_silu_mul_dq_quant_interface(out, scale, input);
        return;
    }

    // ---- smooth_scale mode (NEW path, isolated kernel) ----
    TORCH_CHECK(scale.numel() == inner_hidden_size,
                "fused_silu_mul_dq_quant: cannot infer quant mode from scale shape: scale.numel()=",
                scale.numel(), " but num_tokens=", num_tokens, " (per_token) and inner=",
                inner_hidden_size, " (smooth_scale)");
    TORCH_CHECK(scale.scalar_type() == torch::kFloat32,
                "smooth_scale must be float32, got ", scale.scalar_type());
    TORCH_CHECK(out.numel() == num_tokens * inner_hidden_size,
                "smooth mode: out must have num_tokens*inner=", num_tokens * inner_hidden_size,
                " elements, got ", out.numel());
    TORCH_CHECK(per_token_scale.numel() == num_tokens &&
                per_token_scale.scalar_type() == torch::kFloat32,
                "per_token_scale must be float32 with numel == num_tokens == ", num_tokens,
                ", got numel ", per_token_scale.numel(), ", dtype ", per_token_scale.scalar_type());
    TORCH_CHECK(out.scalar_type() == torch::kInt8 || out.scalar_type() == torch::kFloat8_e4m3fn,
                "smooth_scale mode supports int8 / float8_e4m3fn outputs only, got ",
                out.scalar_type());

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (out.scalar_type() == torch::kFloat8_e4m3fn) {
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_smooth_quan_no_mask", [&] {
            launch_silu_mul_smooth_quan_no_mask<scalar_t, 0>(input.data_ptr<scalar_t>(), reinterpret_cast<int8_t*>(out.data_ptr()), per_token_scale.data_ptr<float>(), scale.data_ptr<float>(), num_tokens, hidden_size, stream);
        });
    } else {
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_smooth_quan_no_mask", [&] {
            launch_silu_mul_smooth_quan_no_mask<scalar_t, 1>(input.data_ptr<scalar_t>(), out.data_ptr<int8_t>(), per_token_scale.data_ptr<float>(), scale.data_ptr<float>(), num_tokens, hidden_size, stream);
        });
    }
}

void fused_silu_mul_dq_quant_reordered_topk_interface(
    at::Tensor& out,
    at::Tensor& scale,   
    at::Tensor const& input,
    at::Tensor const& reorder_topk_ids,
    at::Tensor const& w2_scale,
    int64_t start_expert_id,
    int64_t end_expert_id)
{
  DEBUG_TRACE_PARAMS(out, scale, input, reorder_topk_ids, w2_scale, start_expert_id, end_expert_id);
  DEBUG_DUMP_PARAMS(out, scale, input, reorder_topk_ids, w2_scale, start_expert_id, end_expert_id);

  TORCH_CHECK(input.is_contiguous());
  TORCH_CHECK(scale.is_contiguous());
  TORCH_CHECK(out.is_contiguous());
  int64_t const hidden_size = input.size(-1);
  int64_t const num_tokens = input.numel() / hidden_size;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float* w2s_ptr = (w2_scale.numel() == 0) ? nullptr : w2_scale.data_ptr<float>();
  const bool out_is_fp8 = (out.dtype() == torch::kFloat8_e4m3fn);
#define DQ_REORDER_LAUNCH(IDS_T, OUT_T, OUT_PTR)                                                    \
  MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_reorder_topk_quant", [&] {      \
    launch_silu_mul_reorder_topk_quant<scalar_t, IDS_T, false, OUT_T>(                              \
        input.data_ptr<scalar_t>(), w2s_ptr, OUT_PTR, scale.data_ptr<float>(),                      \
        reorder_topk_ids.data_ptr<IDS_T>(), start_expert_id, end_expert_id,                         \
        num_tokens, hidden_size, stream);                                                           \
  })
  switch(reorder_topk_ids.element_size()) {
    case 8:
      if(out_is_fp8) DQ_REORDER_LAUNCH(int64_t, __maca_fp8_e4m3, reinterpret_cast<__maca_fp8_e4m3*>(out.data_ptr()));
      else           DQ_REORDER_LAUNCH(int64_t, int8_t, out.data_ptr<int8_t>());
    break;
    case 4:
      if(out_is_fp8) DQ_REORDER_LAUNCH(int, __maca_fp8_e4m3, reinterpret_cast<__maca_fp8_e4m3*>(out.data_ptr()));
      else           DQ_REORDER_LAUNCH(int, int8_t, out.data_ptr<int8_t>());
    break;
    default:
      TORCH_CHECK(false, "Unsupported reorder_topk_ids element size: expected 4 (int32) or 8 (int64), got ", reorder_topk_ids.element_size());
  }
#undef DQ_REORDER_LAUNCH
  return;
}

void fused_silu_mul_reordered_topk_interface(
    at::Tensor& out,
    at::Tensor const& input,
    at::Tensor const& reorder_topk_ids,
    at::Tensor const& w2_scale,
    int64_t start_expert_id,
    int64_t end_expert_id)
{
  DEBUG_TRACE_PARAMS(out, input, reorder_topk_ids, w2_scale, start_expert_id, end_expert_id);
  DEBUG_DUMP_PARAMS(out, input, reorder_topk_ids, w2_scale, start_expert_id, end_expert_id);

  TORCH_CHECK(input.is_contiguous());
  TORCH_CHECK(out.is_contiguous());
  int64_t const hidden_size = input.size(-1);
  int64_t const num_tokens = input.numel() / hidden_size;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if(w2_scale.numel() == 0) {
    switch(reorder_topk_ids.element_size()) {
      case 8:
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_reorder_topk", [&] {
          launch_silu_mul_reorder_topk<scalar_t, int64_t, false>(input.data_ptr<scalar_t>(), nullptr, out.data_ptr<scalar_t>(), reorder_topk_ids.data_ptr<int64_t>(), start_expert_id, end_expert_id, num_tokens, hidden_size, stream);
        });
      break;
      case 4:
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_reorder_topk", [&] {
          launch_silu_mul_reorder_topk<scalar_t, int, false>(input.data_ptr<scalar_t>(), nullptr, out.data_ptr<scalar_t>(), reorder_topk_ids.data_ptr<int>(), start_expert_id, end_expert_id, num_tokens, hidden_size, stream);
        });
      break;
      default:
        TORCH_CHECK(false, "Unsupported reorder_topk_ids element size: expected 4 (int32) or 8 (int64), got ", reorder_topk_ids.element_size());
    }
  } else {
    switch(reorder_topk_ids.element_size()) {
      case 8:
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_reorder_topk", [&] {
          launch_silu_mul_reorder_topk<scalar_t, int64_t, false>(input.data_ptr<scalar_t>(), w2_scale.data_ptr<float>(), out.data_ptr<scalar_t>(), reorder_topk_ids.data_ptr<int64_t>(), start_expert_id, end_expert_id, num_tokens, hidden_size, stream);
        });
      break;
      case 4:
        MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_reorder_topk", [&] {
          launch_silu_mul_reorder_topk<scalar_t, int, false>(input.data_ptr<scalar_t>(), w2_scale.data_ptr<float>(), out.data_ptr<scalar_t>(), reorder_topk_ids.data_ptr<int>(), start_expert_id, end_expert_id, num_tokens, hidden_size, stream);
        });
      break;
      default:
        TORCH_CHECK(false, "Unsupported reorder_topk_ids element size: expected 4 (int32) or 8 (int64), got ", reorder_topk_ids.element_size());
    }
  }
  return;
}

template<typename T, typename T1, bool has_swiglu_limit, int NUM_THREADS>
__global__ void silu_mul_mask_kernel(T* input, T* output, T1* mask, int mask_size,
    int64_t grid_size, int64_t num_tokens, int64_t hidden_size, float swiglu_limit = 0.0)
{
    constexpr int N = sizeof(float4) / sizeof(T);
    int const tid = threadIdx.x;
    __shared__ T1 sm_mask[1024];
    __shared__ T1 sm_stride[1024];

    for(int i = tid; i < mask_size; i += NUM_THREADS) {
        sm_mask[i] = mask[i];
    }

    int64_t hidden_size2 = hidden_size << 1;
    __syncthreads();
    for(int j = tid; j < mask_size; j += NUM_THREADS) {
        T1 tmp = 0;
        for(int i = 0; i < j; i++) {
            tmp += sm_mask[i];
        }
        sm_stride[j] = tmp;
    }
    int stride = NUM_THREADS * N;
    __syncthreads();
    int64_t total_tokens = sm_stride[mask_size - 1] + sm_mask[mask_size - 1];
    for(int64_t idx = blockIdx.x; idx < total_tokens; idx += grid_size) {
        T reg_i[N];
        int64_t token_id = mask_size - 1;
        while(idx < sm_stride[token_id]) {
            token_id--;
        }
        int64_t const token_idx = token_id * num_tokens + idx - sm_stride[token_id];
        const T* ptr_input0 = input + token_idx * hidden_size2;
        const T* ptr_input1 = ptr_input0 + hidden_size;
	T* ptr_output = (T*)(output + token_idx * hidden_size);
        for(int i = tid*N; i < hidden_size; i += stride) {
            float4 vsrc0, vsrc1;
            vsrc0 = *(float4*)(ptr_input0 + i);
            vsrc1 = *(float4*)(ptr_input1 + i);
	    T* ptr_local0 = (T*)&vsrc0;
            T* ptr_local1 = (T*)&vsrc1;

            #pragma unroll N
            for(int k = 0; k < N; k++) {
                float val0 = static_cast<float>(ptr_local0[k]);
                float val1 = static_cast<float>(ptr_local1[k]);
                if constexpr(has_swiglu_limit) {
                    val0 = min(val0, swiglu_limit);
                    val1 = min(max(val1, -swiglu_limit), swiglu_limit);
                }
                float sigmoid = val0 * __builtin_mxc_rcpf(1.0f + __builtin_expf(-val0));
                float gate_up = val1 * sigmoid;
                reg_i[k] = (T)gate_up;
            }
            *(float4*)(ptr_output + i) = *(float4*)reg_i;
          }
	}
}


template<typename T, typename T1, bool has_swiglu_limit>
void launch_silu_mul_mask(T* input, T* output, T1* mask, int64_t num_tokens, int64_t hidden_size, int64_t mask_size, cudaStream_t stream, float swiglu_limit = 0.0)
{
    int dev = 0;
    cudaGetDevice(&dev);
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    int gridsize = sm_count * 4;
    int64_t inner_hidden_size = hidden_size / 2;
    int blocksize = 512;
    int N = sizeof(float4) / sizeof(T);
    if((inner_hidden_size & (N - 1)) == 0) {
        silu_mul_mask_kernel<T, T1, has_swiglu_limit, 512><<<gridsize, blocksize, 0, stream>>>(input, output, mask, mask_size, gridsize, num_tokens, inner_hidden_size, swiglu_limit);
    } else {
        TORCH_CHECK((inner_hidden_size & (N - 1)) == 0 ,"silu_mul_mask not support this hidden_size");
    }
}

void silu_mul_mask_interface(
    at::Tensor& out,
    at::Tensor const& input,
    at::Tensor const& mask,
    c10::optional<double> _swiglu_limit
)
{
    DEBUG_TRACE_PARAMS(out, input, mask, _swiglu_limit);
    DEBUG_DUMP_PARAMS(out, input, mask, _swiglu_limit);

    TORCH_CHECK(out.is_contiguous(), "output should be contiguous");
    TORCH_CHECK(input.is_contiguous(), "input should be contiguous");
    TORCH_CHECK(mask.is_contiguous(), "mask should be contiguous");
    TORCH_CHECK(mask.element_size() == 8 || mask.element_size() == 4, "mask tensor only support int/int64_t type");

    int64_t const hidden_size = input.size(-1);
    int64_t const num_tokens = input.numel() / hidden_size;
    int64_t half_hidden_size = hidden_size / 2;
    int64_t mask_size = mask.numel();
    int64_t const num_tokens_batch = num_tokens / mask_size;

    TORCH_CHECK((num_tokens % mask_size) == 0, "num_tokens must can be divided by mask_size");
    TORCH_CHECK((hidden_size & 1) == 0, "hidden_size must can be divided by 2");
    TORCH_CHECK((half_hidden_size & (16 / input.element_size() - 1)) == 0, "half_hidden_size must satisfy float4 condition");
    TORCH_CHECK(mask_size <= 1024 && mask_size >= 0, "mask size must less than or equal 1024 and must large or equal zero");

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float swiglu_limit = _swiglu_limit.has_value() ? _swiglu_limit.value() : 0.0;

    if (_swiglu_limit.has_value()) {
        switch(mask.element_size())
        {
            case 8:
                MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_mask", [&] {
                    launch_silu_mul_mask<scalar_t, int64_t, 1>(
                        input.data_ptr<scalar_t>(),
                        out.data_ptr<scalar_t>(),
                        mask.data_ptr<int64_t>(),
                        num_tokens_batch,
                        hidden_size,
                        mask_size,
                        stream,
                        swiglu_limit
                    );
                });
                break;
            case 4:
                MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_mask", [&] {
                    launch_silu_mul_mask<scalar_t, int, 1>(
                        input.data_ptr<scalar_t>(),
                        out.data_ptr<scalar_t>(),
                        mask.data_ptr<int>(),
                        num_tokens_batch,
                        hidden_size,
                        mask_size,
                        stream,
                        swiglu_limit
                    );
                });
                break;
            default:
                return;
        }
    } else {
        switch(mask.element_size())
        {
            case 8:
                MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_mask", [&] {
                    launch_silu_mul_mask<scalar_t, int64_t, 0>(
                        input.data_ptr<scalar_t>(),
                        out.data_ptr<scalar_t>(),
                        mask.data_ptr<int64_t>(),
                        num_tokens_batch,
                        hidden_size,
                        mask_size,
                        stream,
                        swiglu_limit
                    );
                });
                break;
            case 4:
                MOE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "launch_silu_mul_mask", [&] {
                    launch_silu_mul_mask<scalar_t, int, 0>(
                        input.data_ptr<scalar_t>(),
                        out.data_ptr<scalar_t>(),
                        mask.data_ptr<int>(),
                        num_tokens_batch,
                        hidden_size,
                        mask_size,
                        stream,
                        swiglu_limit
                    );
                });
                break;
            default:
                break;
        }
    }
}
