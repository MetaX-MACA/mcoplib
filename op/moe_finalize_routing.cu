#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <type_traits>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/all.h>

#include "utils.h"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

#ifndef MOE_FINALIZE_ROUTING_V2_CUH
#define MOE_FINALIZE_ROUTING_V2_CUH

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

typedef __NATIVE_VECTOR__(4, float)        v4f32;

enum MoeFinDtype { MOE_FIN_FP32 = 0, MOE_FIN_FP16 = 1, MOE_FIN_BF16 = 2 , MOE_FIN_FP8 = 3};

enum MoeFinStatus {
  MOE_FIN_OK         = 0,
  MOE_FIN_ERR_NULL   = 1,  // 必选指针为空
  MOE_FIN_ERR_MODE   = 2,  // drop_pad_mode ∉ [0,3]
  MOE_FIN_ERR_DIM    = 3,  // 维度非法
  MOE_FIN_ERR_DEPEND = 4,  // x2 无 x1 / bias 无 expert_idx
  MOE_FIN_ERR_DTYPE  = 5,  // dtype 编码非法
};

namespace moefin {

#define FP8_E4M3_MAX 448

inline const char* moe_fin_status_str(MoeFinStatus s) {
  switch (s) {
    case MOE_FIN_OK:         return "OK";
    case MOE_FIN_ERR_NULL:   return "ERR_NULL";
    case MOE_FIN_ERR_MODE:   return "ERR_MODE";
    case MOE_FIN_ERR_DIM:    return "ERR_DIM";
    case MOE_FIN_ERR_DEPEND: return "ERR_DEPEND";
    case MOE_FIN_ERR_DTYPE:  return "ERR_DTYPE";
  }
  return "ERR_UNKNOWN";
}

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f(__nv_fp8_e4m3 v) { return static_cast<float>(v); }

__device__ __forceinline__ float2 to_f2(const float* p) {
  return make_float2(p[0], p[1]);
}
__device__ __forceinline__ float2 to_f2(const __half* p) {
  return __half22float2(*reinterpret_cast<const __half2*>(p));
}
__device__ __forceinline__ float2 to_f2(const __nv_bfloat16* p) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}

__device__ __forceinline__ float2 to_f2(const __nv_fp8_e4m3* p) {
  return make_float2(static_cast<float>(p[0]), static_cast<float>(p[1]));
}

__device__ __forceinline__ void fm_f(float v, float* o) { *o = v; }
__device__ __forceinline__ void fm_f(float v, __half* o) { *o = __float2half_rn(v); }
__device__ __forceinline__ void fm_f(float v, __nv_bfloat16* o) { *o = __float2bfloat16_rn(v); }
__device__ __forceinline__ void fm_f(float v, __nv_fp8_e4m3* o) {
  const float c = fmaxf(fminf(v, FP8_E4M3_MAX), -FP8_E4M3_MAX);
  *o = static_cast<__nv_fp8_e4m3>(c);
}

template <typename T, typename TS, int VEC>
__global__ void __launch_bounds__(1024)
moe_finalize_routing_v2_sm_kernel(
    const T* __restrict__ expanded_x,
    const int* __restrict__ expanded_row_idx,
    const T* __restrict__ x1_opt,
    const T* __restrict__ x2_opt,
    const T* __restrict__ bias_opt,
    const TS* __restrict__ scales_opt,
    const int* __restrict__ expert_idx_opt,
    T* __restrict__ out,
    const int64_t num_rows, const int64_t k, const int64_t h,
    const int drop_pad_mode)
{
  const int64_t i = blockIdx.x;
  extern __shared__ int sm_buffer[];
  const bool row_major = (drop_pad_mode & 2) != 0;
  for(int kk = threadIdx.x; kk < k; kk += blockDim.x) {
    const int64_t pos = row_major ? (i * k + kk) : (i + kk * num_rows);
    sm_buffer[kk] = expanded_row_idx[pos];
  }
  __syncthreads();

  const int64_t j =
      (int64_t)blockIdx.y * ((int64_t)blockDim.x * VEC) + (int64_t)threadIdx.x * VEC;
  if (j >= h) return;

  const int kk_end = (int)k;
  const int64_t ik = i * k;

  if (VEC == 1) {
    // 标量兜底（任意 H，无对齐要求）：T 直接装载，转换即时
    float acc = 0.f;
    if (x1_opt != nullptr) {
      acc = to_f(x1_opt[i * h + j]);
      if (x2_opt != nullptr) acc += to_f(x2_opt[i * h + j]);
    } else if (x2_opt != nullptr) {
      acc = to_f(x2_opt[i * h + j]);
    }
    for (int kk = 0; kk < kk_end; ++kk) {
      const int r = sm_buffer[kk];
      if (r < 0) continue;  // 丢弃：整项跳过（含 bias）
      const float s = (scales_opt != nullptr) ? to_f(scales_opt[ik + kk]) : 1.f;
      const float xv = to_f(expanded_x[(int64_t)r * h + j]);
      if (bias_opt != nullptr) {
        const int e = expert_idx_opt[ik + kk];
        acc += s * (xv + to_f(bias_opt[(int64_t)e * h + j]));
      } else {
        acc += s * xv;
      }
    }
    fm_f(acc, out + i * h + j);
    return;
  }

  float acc[VEC];
  
  if (x1_opt != nullptr) {
    const float4 r1 = *(const float4*)(x1_opt + i * h + j);
    if (x2_opt != nullptr) {
      const float4 r2 = *(const float4*)(x2_opt + i * h + j);
      const T* p1 = (const T*)&r1;
      const T* p2 = (const T*)&r2;
#pragma unroll
      for (int t = 0; t < VEC / 2; ++t) {
        const float2 f1 = to_f2(p1 + 2 * t);
        const float2 f2 = to_f2(p2 + 2 * t);
        acc[2 * t] = f1.x + f2.x;
        acc[2 * t + 1] = f1.y + f2.y;
      }
    } else {
      const T* p1 = (const T*)&r1;
#pragma unroll
      for (int t = 0; t < VEC / 2; ++t) {
        const float2 f1 = to_f2(p1 + 2 * t);
        acc[2 * t] = f1.x;
        acc[2 * t + 1] = f1.y;
      }
    }
  } else if (x2_opt != nullptr) {
    const float4 r2 = *(const float4*)(x2_opt + i * h + j);
    const T* p2 = (const T*)&r2;
#pragma unroll
    for (int t = 0; t < VEC / 2; ++t) {
      const float2 f2 = to_f2(p2 + 2 * t);
      acc[2 * t] = f2.x;
      acc[2 * t + 1] = f2.y;
    }
  } else {
#pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.f;
  }

  // 迭代 4：沿 kk 深度-1 软件流水——本轮顶部先发射 kk+1 的 x/bias raw
  // 装载，再消费 kk 的在飞数据；每条装载指令「1 行 × 512B 连续」不变。
  // s/eidx 行段 ~120B，首轮后驻 L1（warp 内均匀广播），无需预取。
  int rn = (kk_end > 0) ? sm_buffer[0] : -1;
  float4 rxn, rbn;  // kk 当前槽（raw）
  if (rn >= 0) {
    rxn = *(const float4*)(expanded_x + (int64_t)rn * h + j);
    if (bias_opt != nullptr) {
      const int e0 = expert_idx_opt[ik];
      rbn = *(const float4*)(bias_opt + (int64_t)e0 * h + j);
    }
  }
  for (int kk = 0; kk < kk_end; ++kk) {
    // 发射 kk+1（丢弃项 r<0 不发射，消费侧同步判空）
    const int rn1 = (kk + 1 < kk_end) ? sm_buffer[kk + 1] : -1;
    float4 rxq, rbq;  // kk+1 预取槽（raw）
    if (rn1 >= 0) {
      rxq = *(const float4*)(expanded_x + (int64_t)rn1 * h + j);
      if (bias_opt != nullptr) {
        const int e1 = expert_idx_opt[ik + kk + 1];
        rbq = *(const float4*)(bias_opt + (int64_t)e1 * h + j);
      }
    }
    // 消费 kk（rxn/rbn 已在飞一轮；成对 packed 转换在使用点）
    if (rn >= 0) {
      const float s = (scales_opt != nullptr) ? to_f(scales_opt[ik + kk]) : 1.f;
      const T* xv = (const T*)&rxn;
      if (bias_opt != nullptr) {
        const T* bv = (const T*)&rbn;
#pragma unroll
        for (int t = 0; t < VEC / 2; ++t) {
          const float2 xf = to_f2(xv + 2 * t);
          const float2 bf = to_f2(bv + 2 * t);
          acc[2 * t] += s * (xf.x + bf.x);
          acc[2 * t + 1] += s * (xf.y + bf.y);
        }
      } else {
#pragma unroll
        for (int t = 0; t < VEC / 2; ++t) {
          const float2 xf = to_f2(xv + 2 * t);
          acc[2 * t] += s * xf.x;
          acc[2 * t + 1] += s * xf.y;
        }
      }
    }
    rn = rn1; rxn = rxq; rbn = rbq;
  }

  // 16B 存储：float4 载体按 T 回填
  float4 ov;
  T* op = (T*)&ov;
  if constexpr (std::is_same_v<T, __nv_fp8_e4m3>){
    uint32_t* q = reinterpret_cast<uint32_t*>(&ov);
     #pragma unroll
     for(int k = 0; k < 4; k++) {
        v4f32 values;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          values[i] = fmaxf(fminf(acc[k * 4 + i], FP8_E4M3_MAX), -FP8_E4M3_MAX);
        }
        q[k] = __builtin_mxc_cvt_pk4_f32tof8(values);
     }
  } else {
    #pragma unroll
    for (int v = 0; v < VEC; ++v) fm_f(acc[v], op + v);
  }
  *(float4*)(out + i * h + j) = ov;
}

template <typename T, typename TS, int VEC>
__global__ void __launch_bounds__(1024)
moe_finalize_routing_v2_kernel(
    const T* __restrict__ expanded_x,
    const int* __restrict__ expanded_row_idx,
    const T* __restrict__ x1_opt,
    const T* __restrict__ x2_opt,
    const T* __restrict__ bias_opt,
    const TS* __restrict__ scales_opt,
    const int* __restrict__ expert_idx_opt,
    T* __restrict__ out,
    const int64_t num_rows, const int64_t k, const int64_t h,
    const int drop_pad_mode)
{
  const int64_t i = blockIdx.x;
  const int64_t j =
      (int64_t)blockIdx.y * ((int64_t)blockDim.x * VEC) + (int64_t)threadIdx.x * VEC;
  if (j >= h) return;

  const bool row_major = (drop_pad_mode & 2) != 0;

  if (VEC == 1) {
    // 标量兜底（任意 H，无对齐要求）：T 直接装载，转换即时
    float acc = 0.f;
    if (x1_opt != nullptr) {
      acc = to_f(x1_opt[i * h + j]);
      if (x2_opt != nullptr) acc += to_f(x2_opt[i * h + j]);
    } else if (x2_opt != nullptr) {
      acc = to_f(x2_opt[i * h + j]);
    }
    for (int64_t kk = 0; kk < k; ++kk) {
      const int64_t pos = row_major ? (i * k + kk) : (i + kk * num_rows);
      const int r = expanded_row_idx[pos];
      if (r < 0) continue;  // 丢弃：整项跳过（含 bias）
      const float s = (scales_opt != nullptr) ? to_f(scales_opt[i * k + kk]) : 1.f;
      const float xv = to_f(expanded_x[(int64_t)r * h + j]);
      if (bias_opt != nullptr) {
        const int e = expert_idx_opt[i * k + kk];
        acc += s * (xv + to_f(bias_opt[(int64_t)e * h + j]));
      } else {
        acc += s * xv;
      }
    }
    fm_f(acc, out + i * h + j);
    return;
  }

  // 向量主路径（H % VEC == 0，16B 对齐）：raw 载体直接用 float4
  float acc[VEC];

  // 基项 x1/x2：两条独立 LDG 背靠背发射，转换在使用点进行
  if (x1_opt != nullptr) {
    const float4 r1 = *(const float4*)(x1_opt + i * h + j);
    if (x2_opt != nullptr) {
      const float4 r2 = *(const float4*)(x2_opt + i * h + j);
      const T* p1 = (const T*)&r1;
      const T* p2 = (const T*)&r2;
#pragma unroll
      for (int t = 0; t < VEC / 2; ++t) {
        const float2 f1 = to_f2(p1 + 2 * t);
        const float2 f2 = to_f2(p2 + 2 * t);
        acc[2 * t] = f1.x + f2.x;
        acc[2 * t + 1] = f1.y + f2.y;
      }
    } else {
      const T* p1 = (const T*)&r1;
#pragma unroll
      for (int t = 0; t < VEC / 2; ++t) {
        const float2 f1 = to_f2(p1 + 2 * t);
        acc[2 * t] = f1.x;
        acc[2 * t + 1] = f1.y;
      }
    }
  } else if (x2_opt != nullptr) {
    const float4 r2 = *(const float4*)(x2_opt + i * h + j);
    const T* p2 = (const T*)&r2;
#pragma unroll
    for (int t = 0; t < VEC / 2; ++t) {
      const float2 f2 = to_f2(p2 + 2 * t);
      acc[2 * t] = f2.x;
      acc[2 * t + 1] = f2.y;
    }
  } else {
#pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.f;
  }

  for (int64_t kk = 0; kk < k; ++kk) {
    const int64_t pos = row_major ? (i * k + kk) : (i + kk * num_rows);
    const int r = expanded_row_idx[pos];
    if (r < 0) continue;  // 丢弃：整项跳过（含 bias）
    const float s = (scales_opt != nullptr) ? to_f(scales_opt[i * k + kk]) : 1.f;
    // x 行段与 bias 行段两次独立 LDG 背靠背发射，转换在使用点进行
    const float4 rx = *(const float4*)(expanded_x + (int64_t)r * h + j);
    if (bias_opt != nullptr) {
      const int e = expert_idx_opt[i * k + kk];
      const float4 rb = *(const float4*)(bias_opt + (int64_t)e * h + j);
      const T* xv = (const T*)&rx;
      const T* bv = (const T*)&rb;
#pragma unroll
      for (int t = 0; t < VEC / 2; ++t) {
        const float2 xf = to_f2(xv + 2 * t);
        const float2 bf = to_f2(bv + 2 * t);
        acc[2 * t] += s * (xf.x + bf.x);
        acc[2 * t + 1] += s * (xf.y + bf.y);
      }
    } else {
      const T* xv = (const T*)&rx;
#pragma unroll
      for (int t = 0; t < VEC / 2; ++t) {
        const float2 xf = to_f2(xv + 2 * t);
        acc[2 * t] += s * xf.x;
        acc[2 * t + 1] += s * xf.y;
      }
    }
  }

  // 16B 存储：float4 载体按 T 回填
  float4 ov;
  T* op = (T*)&ov;
  if constexpr (std::is_same_v<T, __nv_fp8_e4m3>){
    uint32_t* q = reinterpret_cast<uint32_t*>(&ov);
     #pragma unroll
     for(int k = 0; k < 4; k++) {
        v4f32 values;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          values[i] = fmaxf(fminf(acc[k * 4 + i], FP8_E4M3_MAX), -FP8_E4M3_MAX);
        }
        q[k] = __builtin_mxc_cvt_pk4_f32tof8(values);
     }
  } else {
    #pragma unroll
    for (int v = 0; v < VEC; ++v) fm_f(acc[v], op + v);
  }

  *(float4*)(out + i * h + j) = ov;
}

template <typename T, typename TS>
static inline void moe_fin_launch(
    const T* expanded_x, const int* expanded_row_idx, const T* x1, const T* x2, const T* bias,
    const TS* scales, const int* eidx, T* out,
    int64_t num_rows, int64_t k, int64_t h, int mode, cudaStream_t stream) {
  constexpr int TPB = 256;
  constexpr int VMAX = 16 / (int)sizeof(T);
  const dim3 block(TPB);
  if(k <= 4096 && sizeof(T) != 1) {
      if ((h % VMAX) == 0) {
        const int64_t slice = (int64_t)TPB * VMAX;
        const dim3 grid((unsigned)num_rows, (unsigned)((h + slice - 1) / slice));
        moe_finalize_routing_v2_sm_kernel<T, TS, VMAX>
            <<<grid, block, k*sizeof(int), stream>>>(expanded_x, expanded_row_idx, x1, x2, bias, scales, eidx, out,
                                        num_rows, k, h, mode);
      } else {
        const int64_t slice = TPB;  // 标量兜底，支持任意 H
        const dim3 grid((unsigned)num_rows, (unsigned)((h + slice - 1) / slice));
        moe_finalize_routing_v2_sm_kernel<T, TS, 1>
            <<<grid, block, k*sizeof(int), stream>>>(expanded_x, expanded_row_idx, x1, x2, bias, scales, eidx, out,
                                        num_rows, k, h, mode);
      }
  } else {
      if ((h % VMAX) == 0) {
        const int64_t slice = (int64_t)TPB * VMAX;
        const dim3 grid((unsigned)num_rows, (unsigned)((h + slice - 1) / slice));
        moe_finalize_routing_v2_kernel<T, TS, VMAX>
            <<<grid, block, 0, stream>>>(expanded_x, expanded_row_idx, x1, x2, bias, scales, eidx, out,
                                        num_rows, k, h, mode);
      } else {
        const int64_t slice = TPB;  // 标量兜底，支持任意 H
        const dim3 grid((unsigned)num_rows, (unsigned)((h + slice - 1) / slice));
        moe_finalize_routing_v2_kernel<T, TS, 1>
            <<<grid, block, 0, stream>>>(expanded_x, expanded_row_idx, x1, x2, bias, scales, eidx, out,
                                        num_rows, k, h, mode);
      }
  }
}

// 注意：raw 指针接口无法校验 tensor 长度，以下一致性由调用方保证：
//   expanded_x 行数       = (drop_pad_mode&1) ? E*C : num_rows*k
//   expanded_row_idx 长度 = num_rows*k (int32)
//   x1/x2/out             = num_rows*h；bias = E*h；scales/expert_idx = num_rows*k
//   drop-pad 模式 rowIdx ∈ [-1, E*C)；drop-less 模式 rowIdx ∈ [0, num_rows*k)
//   expert_idx ∈ [0, E)
inline MoeFinStatus moe_finalize_routing_v2(
    const void* expanded_x,
    const void* expanded_row_idx,
    const void* x1_optional,        // 可空
    const void* x2_optional,        // 可空，需 x1 非空
    const void* bias_optional,      // 可空，需 expert_idx 非空
    const void* scales_optional,    // 可空，空则 scale≡1（此时 K=k）
    const void* expert_idx_optional,// 可空
    void* out,
    int64_t num_rows, int64_t k, int64_t h,
    int64_t drop_pad_mode,          // 0..3
    int dtype,                      // MoeFinDtype
    int scales_is_fp32,             // scales 是否为 fp32（否则与主 dtype 相同）
    cudaStream_t stream) {
  if (expanded_x == nullptr || expanded_row_idx == nullptr || out == nullptr)
    return MOE_FIN_ERR_NULL;
  if (drop_pad_mode < 0 || drop_pad_mode > 3) return MOE_FIN_ERR_MODE;
  if (num_rows <= 0 || k <= 0 || h <= 0) return MOE_FIN_ERR_DIM;
  if (x2_optional != nullptr && x1_optional == nullptr) return MOE_FIN_ERR_DEPEND;
  if (bias_optional != nullptr && expert_idx_optional == nullptr) return MOE_FIN_ERR_DEPEND;

  const int* eidx = (const int*)expert_idx_optional;
  const int mode = (int)drop_pad_mode;

#define MOE_FIN_CASE(T, TS)                                                     \
  moe_fin_launch<T, TS>((const T*)expanded_x, (const int*)expanded_row_idx, (const T*)x1_optional,      \
                        (const T*)x2_optional, (const T*)bias_optional,         \
                        (const TS*)scales_optional, eidx, (T*)out, num_rows, k, \
                        h, mode, stream)

  if (dtype == MoeFinDtype::MOE_FIN_FP32) {
    MOE_FIN_CASE(float, float);
  } else if (dtype == MoeFinDtype::MOE_FIN_FP16) {
    if (scales_is_fp32 || scales_optional == nullptr)
      MOE_FIN_CASE(__half, float);
    else
      MOE_FIN_CASE(__half, __half);
  } else if (dtype == MoeFinDtype::MOE_FIN_BF16) {
    if (scales_is_fp32 || scales_optional == nullptr)
      MOE_FIN_CASE(__nv_bfloat16, float);
    else
      MOE_FIN_CASE(__nv_bfloat16, __nv_bfloat16);
  } else if (dtype == MoeFinDtype::MOE_FIN_FP8) {
    if (scales_is_fp32 || scales_optional == nullptr)
      MOE_FIN_CASE(__nv_fp8_e4m3, float);
    else
      MOE_FIN_CASE(__nv_fp8_e4m3, __nv_fp8_e4m3);
  } else {
    return MOE_FIN_ERR_DTYPE;
  }
#undef MOE_FIN_CASE
  return MOE_FIN_OK;
}

#undef FP8_E4M3_MAX

}  // namespace moefin

#endif  // MOE_FINALIZE_ROUTING_V2_CUH


void moe_finalize_routing(
    at::Tensor& out,
    const at::Tensor& expanded_x,
    const at::Tensor& expanded_row_idx,
    const c10::optional<at::Tensor>& x1 = c10::nullopt,
    const c10::optional<at::Tensor>& x2 = c10::nullopt,
    const c10::optional<at::Tensor>& bias = c10::nullopt,
    const c10::optional<at::Tensor>& scales = c10::nullopt,
    const c10::optional<at::Tensor>& expert_idx = c10::nullopt,
    int64_t drop_pad_mode = 0,
    int64_t k = 1)
{
  DEBUG_TRACE_PARAMS(out, expanded_x, expanded_row_idx, x1, x2, bias, scales, expert_idx, drop_pad_mode, k);
  DEBUG_DUMP_PARAMS(out, expanded_x, expanded_row_idx, x1, x2, bias, scales, expert_idx, drop_pad_mode, k);

  TORCH_CHECK(expanded_x.is_contiguous(), "expanded_x is not contiguous");
  TORCH_CHECK(expanded_row_idx.is_contiguous(), "expanded_row_idx is not contiguous");
  TORCH_CHECK(out.is_contiguous(), "out is not contiguous");
  TORCH_CHECK(drop_pad_mode >= 0 && drop_pad_mode <= 3, "dropPadMode must be [0,3]");
  const bool drop_pad = (drop_pad_mode & 1) != 0;
  TORCH_CHECK(expanded_x.dim() == (drop_pad ? 3 : 2),
              "expandedX must be (num_rows*K, H) or (E, C, H)");
  TORCH_CHECK(expanded_row_idx.scalar_type() == at::kInt);
  bool has_x1 = x1.has_value();
  bool has_x2 = x2.has_value();
  bool has_bias = bias.has_value();
  bool has_scales = scales.has_value();
  bool has_expert_idx = expert_idx.has_value();
  // K / num_rows 推导：scales 优先；scales 为空时 K = k（属性）
  const int64_t K = has_scales ? scales->size(1) : k;
  TORCH_CHECK(K >= 1);
  if (has_scales && k > 1) TORCH_CHECK(k == K, "k must match scales.shape[1]");
  const int64_t num_rows = has_scales ? scales->size(0)
                                  : expanded_row_idx.numel() / K;
  const int64_t H = expanded_x.size(-1);
  TORCH_CHECK(num_rows > 0 && H > 0);

  TORCH_CHECK(!x2 || x1, "x2 requires x1");
  TORCH_CHECK(!bias || expert_idx, "bias requires expertIdx");

  TORCH_CHECK(expanded_row_idx.numel() == num_rows * K, "expandedRowIdx must be num_rows*K");
  if (has_scales) {
    TORCH_CHECK(scales->is_contiguous(), "scales must be contiguous");
    TORCH_CHECK(scales->dim() == 2 && scales->size(0) == num_rows && scales->size(1) == K);
  }
  if (has_expert_idx)
    TORCH_CHECK(expert_idx->dim() == 2 && expert_idx->size(0) == num_rows && expert_idx->size(1) == K &&
                expert_idx->scalar_type() == at::kInt);
  if (!drop_pad)
    TORCH_CHECK(expanded_x.size(0) == num_rows * K, "expandedX rows must be num_rows*K");
  if (has_x1) TORCH_CHECK(x1->sizes() == (at::IntArrayRef{num_rows, H}));
  if (has_x2) TORCH_CHECK(x2->sizes() == (at::IntArrayRef{num_rows, H}));
  if (has_bias)  TORCH_CHECK(bias->dim() == 2 && bias->size(1) == H);

  const auto sdt = expanded_x.scalar_type();
  TORCH_CHECK(sdt == at::kHalf || sdt == at::kBFloat16 || sdt == at::kFloat || sdt == at::kFloat8_e4m3fn);
  const int dtype = (sdt == at::kFloat) ? MoeFinDtype::MOE_FIN_FP32
                  : (sdt == at::kHalf)  ? MoeFinDtype::MOE_FIN_FP16
                  : (sdt == at::kFloat8_e4m3fn) ? MoeFinDtype::MOE_FIN_FP8 
                                              : MoeFinDtype::MOE_FIN_BF16;
  const bool scales_fp32 = has_scales && scales->scalar_type() == at::kFloat;

  const auto st = moefin::moe_finalize_routing_v2(
      expanded_x.data_ptr(), expanded_row_idx.data_ptr(),
      has_x1 ? x1->data_ptr() : nullptr,
      has_x2 ? x2->data_ptr() : nullptr,
      has_bias  ? bias->data_ptr()  : nullptr,
      has_scales ? scales->data_ptr() : nullptr,
      has_expert_idx ? expert_idx->data_ptr() : nullptr,
      out.data_ptr(), num_rows, K, H, drop_pad_mode, dtype,
      scales_fp32 ? 1 : 0, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == MOE_FIN_OK, "moe_finalize_routing_v2: ",
              moefin::moe_fin_status_str(st));
}

#undef FP8_E4M3_MAX