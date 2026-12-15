#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/BFloat16.h>
#include "torch_utils.h"
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project


#include "../../dispatch_utils.h"
#include "../../cuda_compat.h"
#include "../../torch_utils.h"
#include "quant_conversions.cuh"
#include "../w8a8/fp8/common.cuh"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

// Output dispatch for swiglu_step_and_mul_per_block_quant: fp8, int8, and the
// normalized bf16 path (scale = amax, out in [-1, 1]).
#define SWIGLU_MCOPLIB_CASE_OUT(...)                     \
  THO_DISPATCH_CASE(torch::headeronly::ScalarType::BFloat16, __VA_ARGS__) \
  VLLM_DISPATCH_CASE_QUANT_TYPES(__VA_ARGS__)

#define SWIGLU_MCOPLIB_DISPATCH_OUT(TYPE, NAME, ...) \
  THO_DISPATCH_SWITCH(TYPE, NAME, SWIGLU_MCOPLIB_CASE_OUT(__VA_ARGS__))

namespace vllm {

typedef __NATIVE_VECTOR__(4, _Float16) swiglu_v4f16;


static __device__ __forceinline__ int8_t float_to_int8_rn_local(float const x) {
  int32_t dst;
  dst = __float2int_rn(x);
  dst = min(dst, 127);
  dst = max(dst, -127);
  return reinterpret_cast<const int8_t&>(dst);
}

// sigmoid(x) = 1/(1+exp(-x)). The MACA hardware exp path (__builtin_expf,
// translated to the native EXP instruction) is measurably faster than any
// hand-written ALU polynomial/rational approximation (guide pitfall #6) —
// A/B sweep measured 608 GB/s (expf) vs 483 GB/s (rational). Accuracy of the
// native expf is ~1ulp, easily clearing the fp8/int8/bf16 thresholds.
static __device__ __forceinline__ float fast_sigmoid(float const x) {
  return __builtin_mxc_rcpf(1.0f + __builtin_expf(-x));
}

template <typename scalar_out_t>
static __device__ __forceinline__ float swiglu_qmax() {
  if constexpr (std::is_same_v<scalar_out_t, torch::headeronly::BFloat16>) {
    return 1.0f;
  } else {
    return quant_type_max_v<scalar_out_t>;
  }
}

template <typename scalar_out_t>
static __device__ __forceinline__ float swiglu_min_scale() {
  if constexpr (std::is_same_v<scalar_out_t, torch::headeronly::BFloat16>) {
    return 1.1920928955078125e-7f;
  } else {
    return min_scaling_factor<scalar_out_t>::val();
  }
}


template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t GROUP_SIZE, bool HAS_SCALE_UB, int32_t NUM_THREADS = 256,
          int32_t ELEMS = 32>
__global__ __launch_bounds__(NUM_THREADS, 2) void swiglu_step_fast_kernel(
    scalar_out_t* __restrict__ out,
    float* __restrict__ scales,
    scalar_t const* __restrict__ input,
    float const* __restrict__ scale_ub,
    float const limit,
    float const alpha,
    float const beta,
    int32_t const hidden_size,
    int32_t const groups_per_row,
    int64_t const total_groups,
    int64_t const num_tokens) {

  static_assert(GROUP_SIZE % ELEMS == 0,
                "GROUP_SIZE must be divisible by ELEMS");
  static_assert(ELEMS % 8 == 0,
                "ELEMS must be divisible by 8");
  constexpr int LANES = GROUP_SIZE / ELEMS;
  static_assert((LANES & (LANES - 1)) == 0,
                "LANES must be power of two");
  static_assert(LANES <= 16,
                "Logical group must fit in 16-lane shuffle subgroup");
  static_assert(NUM_THREADS % LANES == 0,
                "NUM_THREADS must be divisible by LANES");
  constexpr int GROUPS_PER_BLOCK = NUM_THREADS / LANES;

  // 128-bit load:
  // float4 = 16 bytes = 8 FP16/BF16 elements.
  constexpr int ELEMS_PER_VEC = sizeof(float4) / sizeof(scalar_t);
  constexpr int NVEC = ELEMS / ELEMS_PER_VEC;
  // Each float4 load is converted into two FP32x4 register vectors.
  constexpr int VEC4_PER_LOAD = ELEMS_PER_VEC / 4;
  constexpr int VEC4_COUNT = ELEMS / 4;
  float const QMAX = swiglu_qmax<scalar_out_t>();
  float const INV_QMAX = 1.0f / QMAX;
  float const MIN_SCALE = swiglu_min_scale<scalar_out_t>();
  using swiglu_v4f32 = float __attribute__((ext_vector_type(4)));
  constexpr uint64_t FULL_MASK = 0xffffffffffffffffULL;

  int const tid = threadIdx.x;
  int const lane = tid & (LANES - 1);
  int64_t gidx = static_cast<int64_t>(blockIdx.x) * GROUPS_PER_BLOCK + (tid / LANES);

  bool const active = gidx < total_groups;
  // All threads must participate in shuffle operations.
  if (!active) {
    gidx = total_groups - 1;
  }

  int64_t token;
  int32_t group;

  // Most practical serving workloads have total_groups within uint32 range.
  // Use 32-bit integer arithmetic to avoid expensive 64-bit div/mod.
  if (total_groups <= static_cast<int64_t>(0x7fffffff)) {

    uint32_t const idx = static_cast<uint32_t>(gidx);
    uint32_t q;
    uint32_t r;
    if (groups_per_row == 12) {
      q = __umulhi(idx, 0xAAAAAAABu) >> 3;
      r = idx - q * 12u;
    } else {
      uint32_t const divisor = static_cast<uint32_t>(groups_per_row);
      q = idx / divisor;
      r = idx - q * divisor;
    }
    token = static_cast<int64_t>(q);
    group = static_cast<int32_t>(r);
  } else {
    // Large-index fallback.
    token = gidx / groups_per_row;
    group = static_cast<int32_t>(gidx - token * groups_per_row);
  }
  int64_t const base = token * static_cast<int64_t>(hidden_size) * 2 + static_cast<int64_t>(group) * GROUP_SIZE + lane * ELEMS;
  scalar_t const* pg = input + base;
  scalar_t const* pu = pg + hidden_size;
  float4 vg[NVEC];
  float4 vu[NVEC];

#pragma unroll
  for (int k = 0; k < NVEC; ++k) {
    vg[k] = *reinterpret_cast<float4 const*>(pg + k * ELEMS_PER_VEC);
    vu[k] = *reinterpret_cast<float4 const*>(pu + k * ELEMS_PER_VEC);
  }
  swiglu_v4f32 reg[VEC4_COUNT];
  float amax = 0.0f;
  float const neg_limit = -limit;

#pragma unroll
  for (int k = 0; k < NVEC; ++k) {
    scalar_t const* gp = reinterpret_cast<scalar_t const*>(&vg[k]);
    scalar_t const* upp = reinterpret_cast<scalar_t const*>(&vu[k]);
#pragma unroll
    for (int v = 0; v < VEC4_PER_LOAD; ++v) {
      swiglu_v4f32 r_vec;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        int const idx = v * 4 + t;
        float const gate = static_cast<float>(gp[idx]);
        float const up = static_cast<float>(upp[idx]);
        float const act = gate * fast_sigmoid(alpha * gate);
        float const g = fminf(act, limit);
        float const u = fminf(fmaxf(up, neg_limit), limit) + beta;
        float const r = g * u;
        r_vec[t] = r;
        amax = fmaxf(amax, fabsf(r));
      }
      reg[k * VEC4_PER_LOAD + v] = r_vec;
    }
  }
#pragma unroll
  for (int off = LANES / 2; off > 0; off >>= 1) {
    amax = fmaxf( amax, __shfl_xor_sync(FULL_MASK, amax, off, 16));
  }
  float scale = amax * INV_QMAX;
  if constexpr (HAS_SCALE_UB) {
    scale = fminf(scale, *scale_ub);
  }
  scale = fmaxf(scale, MIN_SCALE);
  float const inv = __builtin_mxc_rcpf(scale);
  if (lane == 0 && active) {
    float* sp =
        is_scale_transposed
            ? scales + static_cast<int64_t>(group) * num_tokens + token
            : scales + token * groups_per_row + group;
    *sp = scale;
  }

  if (!active) {
    return;
  }
  scalar_out_t* op = out + token * static_cast<int64_t>(hidden_size) + static_cast<int64_t>(group) * GROUP_SIZE + lane * ELEMS;
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
#pragma unroll
    for (int k = 0; k < ELEMS / 16; ++k) {
      alignas(16) int8_t q16[16];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        swiglu_v4f32 const r_vec = reg[k * 4 + v];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          float const r = r_vec[t] * inv;
          int32_t dst = __float2int_rn(r);
          if constexpr (HAS_SCALE_UB) {
            dst = dst > 127 ? 127 : dst;
            dst = dst < -127 ? -127 : dst;
          }
          q16[v * 4 + t] = static_cast<int8_t>(dst);
        }
      }

      // One 128-bit store for 16 INT8 elements.
      __stcg(
          reinterpret_cast<uint4*>(op + k * 16),
          *reinterpret_cast<uint4 const*>(q16));
    }
  }else if constexpr (
      std::is_same_v<scalar_out_t, torch::headeronly::BFloat16>) {
#pragma unroll
    for (int k = 0; k < ELEMS / 8; ++k) {
      alignas(16) torch::headeronly::BFloat16 q8[8];
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        swiglu_v4f32 const r_vec = reg[k * 2 + v];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          float const r = r_vec[t] * inv;
          q8[v * 4 + t] =
              static_cast<torch::headeronly::BFloat16>(
                  fminf(fmaxf(r, -1.0f), 1.0f));
        }
      }
      __stcg(
          reinterpret_cast<uint4*>(op + k * 8),
          *reinterpret_cast<uint4 const*>(q8));
    }
  }else {
#pragma unroll
    for (int k = 0; k < ELEMS / 16; ++k) {
      uint4 pack16;
      uint32_t* packed_ptr = reinterpret_cast<uint32_t*>(&pack16);

#pragma unroll
      for (int v = 0; v < 4; ++v) {
        int const vec_idx = k * 4 + v;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          float r = reg[vec_idx][t] * inv;
          if constexpr (HAS_SCALE_UB) {
            r = fminf(fmaxf(r, -QMAX), QMAX);
          }
          // In-place scaling:
          // no additional FP32 temporary array.
          reg[vec_idx][t] = r;
        }
        packed_ptr[v] = __builtin_mxc_cvt_pk4_f32tof8(reg[vec_idx]);
      }
      __stcg(
          reinterpret_cast<uint4*>(op + k * 16),
          pack16);
    }
  }
}
// ---------------------------------------------------------------------------
// Generic path
template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t GROUP_SIZE>
__global__ void swiglu_step_generic_kernel(
    scalar_out_t* __restrict__ out, float* __restrict__ scales,
    scalar_t const* __restrict__ input, float const* scale_ub,
    float const limit, float const alpha, float const beta,
    int32_t const hidden_size, int64_t const num_tokens) {
  int const token_idx = blockIdx.x;
  int const group_idx = blockIdx.y;
  int const tid = threadIdx.x;
  int const elem = group_idx * GROUP_SIZE + tid;
  bool const valid = elem < hidden_size;
  float const QMAX = swiglu_qmax<scalar_out_t>();

  __shared__ float shared_max[GROUP_SIZE];
  __shared__ float shared_scale;

  float result = 0.0f;
  if (valid) {
    int64_t const off =
        token_idx * (int64_t)hidden_size * 2 + elem;
    float const gate = (float)input[off];
    float const up = (float)input[off + hidden_size];
    float const act =
        gate * fast_sigmoid(alpha * gate);
    result = fminf(act, limit) * (fminf(fmaxf(up, -limit), limit) + beta);
  }
  shared_max[tid] = valid ? fabsf(result) : 0.0f;
  __syncthreads();
#pragma unroll
  for (int stride = GROUP_SIZE / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + stride]);
    __syncthreads();
  }
  if (tid == 0) {
    float scale = shared_max[0] / QMAX;
    if (scale_ub != nullptr) scale = fminf(scale, *scale_ub);
    scale = fmaxf(scale, swiglu_min_scale<scalar_out_t>());
    int const num_groups = gridDim.y;
    float* sp =
        is_scale_transposed
            ? scales + (int64_t)group_idx * num_tokens + token_idx
            : scales + (int64_t)token_idx * num_groups + group_idx;
    *sp = scale;
    shared_scale = scale;
  }
  __syncthreads();
  if (valid) {
    if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
      out[token_idx * (int64_t)hidden_size + elem] =
          float_to_int8_rn_local(result / shared_scale);
    } else if constexpr (std::is_same_v<scalar_out_t, torch::headeronly::BFloat16>) {
      out[token_idx * (int64_t)hidden_size + elem] =
          static_cast<torch::headeronly::BFloat16>(
              fminf(fmaxf(result / shared_scale, -1.0f), 1.0f));
    } else {
      out[token_idx * (int64_t)hidden_size + elem] =
          ScaledQuant<scalar_out_t, false>::quant_fn(result, shared_scale);
    }
  }
}

// Logic: one thread block per (token, group) pair

template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t group_size>
__global__ void silu_and_mul_per_block_quant_kernel(
    scalar_out_t* __restrict__ out,  // Output: [num_tokens, hidden_size] in
                                     // FP8/INT8
    float* __restrict__ scales,      // Output: [num_tokens, hidden_size /
                                 // group_size] or [hidden_size / group_size,
                                 // num_tokens]
    scalar_t const* __restrict__ input,  // Input: [num_tokens, hidden_size * 2]
    float const* scale_ub,               // Optional scale upper bound
    int32_t const hidden_size  // Output hidden size (input is 2x this)
) {
  static_assert((group_size & (group_size - 1)) == 0,
                "group_size must be a power of 2 for correct reduction");

  // Grid: (num_tokens, num_groups)
  int64_t const token_idx = blockIdx.x;
  int const group_idx = blockIdx.y;
  int const tid = threadIdx.x;  // tid in [0, group_size)
  int const num_tokens = gridDim.x;

  // Input layout: [gate || up] concatenated along last dimension
  int const input_stride = hidden_size * 2;
  int const group_start = group_idx * group_size;

  // Pointers to this token's data
  scalar_t const* token_input_gate =
      input + token_idx * input_stride + group_start;
  scalar_t const* token_input_up = token_input_gate + hidden_size;
  scalar_out_t* token_output = out + token_idx * hidden_size + group_start;

  // Scale pointer for this group
  int const num_groups = gridDim.y;
  float* group_scale_ptr = is_scale_transposed
                               ? scales + group_idx * num_tokens + token_idx
                               : scales + token_idx * num_groups + group_idx;

  // Shared memory for reduction (compile-time sized)
  __shared__ float shared_max[group_size];

  // Step 1: Each thread loads one element, computes SiLU, stores in register
  float gate = static_cast<float>(token_input_gate[tid]);
  float up = static_cast<float>(token_input_up[tid]);

  // Compute SiLU(gate) * up
  float sigmoid_gate = 1.0f / (1.0f + expf(-gate));
  float silu_gate = gate * sigmoid_gate;
  float result = silu_gate * up;  // Keep in register

  // Step 2: Reduce to find group max
  shared_max[tid] = fabsf(result);
  __syncthreads();

// Power-of-2 reduction (group_size guaranteed to be power of 2)
#pragma unroll
  for (int stride = group_size / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + stride]);
    }
    __syncthreads();
  }

  // Step 3: Compute scale (thread 0), broadcast via shared memory
  if (tid == 0) {
    float group_max = shared_max[0];

    float const quant_range = quant_type_max_v<scalar_out_t>;
    float group_scale = group_max / quant_range;

    // Apply scale upper bound if provided
    if (scale_ub != nullptr) {
      group_scale = fminf(group_scale, *scale_ub);
    }

    // Use minimum safe scaling factor
    group_scale = fmaxf(group_scale, swiglu_min_scale<scalar_out_t>());

    // Store scale to global memory
    *group_scale_ptr = group_scale;

    // Reuse shared_max[0] to broadcast scale
    shared_max[0] = group_scale;
  }
  __syncthreads();

  float group_scale = shared_max[0];

  // Step 4: Quantize and write output
  token_output[tid] =
      vllm::ScaledQuant<scalar_out_t, false>::quant_fn(result, group_scale);
}

// Vectorized variant (vLLM 0.34): each group is handled by group_size / 8
// lanes of a warp, each loading 8 contiguous 16-bit elements of gate and up
// (16B loads) and storing 8 quantized bytes. The group max is reduced with
// warp shuffles, so there is no shared memory or __syncthreads. Requires
// 16B-aligned input and 8B-aligned output rows. Same arithmetic as the kernel
// above.
template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t group_size>
__global__ void silu_and_mul_per_block_quant_vec_kernel(
    scalar_out_t* __restrict__ out, float* __restrict__ scales,
    scalar_t const* __restrict__ input, float const* scale_ub,
    int32_t const hidden_size, int32_t const num_groups,
    int64_t const num_tokens) {
  constexpr int kVec = 16 / sizeof(scalar_t);
  constexpr int kLanes = group_size / kVec;
  static_assert(kVec == 8, "expects 16-bit input");
  static_assert(kLanes > 0 && kLanes <= 32 && (32 % kLanes) == 0);

  int64_t const gid =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kLanes;
  int const lane = threadIdx.x % kLanes;
  bool const valid = gid < num_tokens * num_groups;
  int64_t const token_idx = valid ? gid / num_groups : 0;
  int const group_idx = valid ? static_cast<int>(gid % num_groups) : 0;

  int64_t const in_off = token_idx * (2 * static_cast<int64_t>(hidden_size)) +
                         group_idx * group_size + lane * kVec;
  alignas(16) scalar_t g[kVec];
  alignas(16) scalar_t u[kVec];
  if (valid) {
    *reinterpret_cast<uint4*>(g) =
        *reinterpret_cast<uint4 const*>(input + in_off);
    *reinterpret_cast<uint4*>(u) =
        *reinterpret_cast<uint4 const*>(input + in_off + hidden_size);
  } else {
    *reinterpret_cast<uint4*>(g) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(u) = make_uint4(0, 0, 0, 0);
  }

  float r[kVec];
  float local_max = 0.f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    float const gate = static_cast<float>(g[i]);
    float const sigmoid_gate = 1.0f / (1.0f + expf(-gate));
    r[i] = gate * sigmoid_gate * static_cast<float>(u[i]);
    local_max = fmaxf(local_max, fabsf(r[i]));
  }
#pragma unroll
  for (int off = kLanes / 2; off > 0; off >>= 1) {
    local_max =
        fmaxf(local_max, VLLM_SHFL_XOR_SYNC_WIDTH(local_max, off, kLanes));
  }

  float group_scale = local_max / quant_type_max_v<scalar_out_t>;
  if (scale_ub != nullptr) {
    group_scale = fminf(group_scale, *scale_ub);
  }
  group_scale = fmaxf(group_scale, min_scaling_factor<scalar_out_t>::val());
  if (!valid) {
    return;
  }

  alignas(8) scalar_out_t q[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    q[i] = vllm::ScaledQuant<scalar_out_t, false>::quant_fn(r[i], group_scale);
  }
  *reinterpret_cast<uint2*>(out + token_idx * hidden_size +
                            group_idx * group_size + lane * kVec) =
      *reinterpret_cast<uint2 const*>(q);
  if (lane == 0) {
    float* scale_ptr = is_scale_transposed
                           ? scales + group_idx * num_tokens + token_idx
                           : scales + token_idx * num_groups + group_idx;
    *scale_ptr = group_scale;
  }
}

}  // namespace vllm

void silu_and_mul_per_block_quant(torch::stable::Tensor& out,
                                  torch::stable::Tensor const& input,
                                  torch::stable::Tensor& scales, int64_t group_size,
                                  std::optional<torch::stable::Tensor> scale_ub,
                                  bool is_scale_transposed) {
  DEBUG_TRACE_PARAMS(out, input, scales, group_size, scale_ub, is_scale_transposed);
  DEBUG_DUMP_PARAMS(out, input, scales, group_size, scale_ub, is_scale_transposed);
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;

  STD_TORCH_CHECK(out.scalar_type() == kFp8Type || out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous() && input.is_contiguous());
  STD_TORCH_CHECK(
      input.scalar_type() == torch::headeronly::ScalarType::Half || input.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "Input must be FP16 or BF16");
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float, "Scales must be FP32");
  STD_TORCH_CHECK(group_size == 128 || group_size == 64,
              "Unsupported group size: ", group_size);

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }

  int32_t hidden_size = out.size(-1);
  auto num_tokens = input.size(0);
  int32_t num_groups = hidden_size / group_size;

  STD_TORCH_CHECK(input.size(-1) == hidden_size * 2,
              "input last dim must be 2x output hidden_size");
  STD_TORCH_CHECK(hidden_size % group_size == 0,
              "hidden_size must be divisible by group_size");

  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(input.get_device_index());

  dim3 grid(num_tokens, num_groups);
  dim3 block(group_size);
  // Below ~3k groups the one-block-per-group kernel has lower latency.
  bool const use_vec =
      static_cast<int64_t>(num_tokens) * num_groups >= 3072 &&
      input.element_size() == 2 &&
      reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0;
  constexpr int kVecBlock = 256;

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "silu_and_mul_per_block_quant", [&] {
        using scalar_in_t = scalar_t;

        VLLM_STABLE_DISPATCH_QUANT_TYPES(
            out.scalar_type(), "silu_and_mul_per_block_quant", [&] {
              using scalar_out_t = scalar_t;

              VLLM_STABLE_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
                VLLM_STABLE_DISPATCH_BOOL(is_scale_transposed, transpose_scale, [&] {
                  if constexpr (sizeof(scalar_in_t) == 2) {
                    if (use_vec) {
                      constexpr int kLanes = gs / 8;
                      int64_t const total =
                          static_cast<int64_t>(num_tokens) * num_groups *
                          kLanes;
                      dim3 vgrid(static_cast<unsigned>(
                          (total + kVecBlock - 1) / kVecBlock));
                      vllm::silu_and_mul_per_block_quant_vec_kernel<
                          scalar_in_t, scalar_out_t, transpose_scale, gs>
                          <<<vgrid, kVecBlock, 0, stream>>>(
                              out.mutable_data_ptr<scalar_out_t>(),
                              scales.mutable_data_ptr<float>(),
                              input.const_data_ptr<scalar_in_t>(),
                              scale_ub.has_value()
                                  ? scale_ub->const_data_ptr<float>()
                                  : nullptr,
                              hidden_size, num_groups, num_tokens);
                      return;
                    }
                  }
                  vllm::silu_and_mul_per_block_quant_kernel<
                      scalar_in_t, scalar_out_t, transpose_scale, gs>
                      <<<grid, block, 0, stream>>>(
                          out.mutable_data_ptr<scalar_out_t>(),
                          scales.mutable_data_ptr<float>(),
                          input.const_data_ptr<scalar_in_t>(),
                          scale_ub.has_value() ? scale_ub->const_data_ptr<float>()
                                               : nullptr,
                          hidden_size);
                });
              });
            });
      });
}

void swiglu_step_and_mul_per_block_quant(
    torch::stable::Tensor& out,  // [M, H], FP8/INT8
    torch::stable::Tensor const& input,  // [M, 2H], FP16/BF16
    double limit,
    torch::stable::Tensor& scales,  // FP32, [M, G] or [G, M]
    int64_t group_size,
    std::optional<torch::stable::Tensor> scale_ub, bool is_scale_transposed,
    double alpha, double beta) {
  DEBUG_TRACE_PARAMS(out, input, limit, scales, group_size, scale_ub, is_scale_transposed, alpha, beta);
  DEBUG_DUMP_PARAMS(out, input, limit, scales, group_size, scale_ub, is_scale_transposed, alpha, beta);
  static torch::headeronly::ScalarType kFp8Type = is_fp8_ocp()
                                        ? torch::headeronly::ScalarType::Float8_e4m3fn
                                        : torch::headeronly::ScalarType::Float8_e4m3fnuz;

  STD_TORCH_CHECK(out.scalar_type() == kFp8Type || out.scalar_type() == torch::headeronly::ScalarType::Char ||
              out.scalar_type() == torch::headeronly::ScalarType::BFloat16);
  STD_TORCH_CHECK(out.is_contiguous() && input.is_contiguous());
  STD_TORCH_CHECK(input.scalar_type() == torch::headeronly::ScalarType::Half ||
                  input.scalar_type() == torch::headeronly::ScalarType::BFloat16,
              "Input must be FP16 or BF16");
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float, "Scales must be FP32");
  STD_TORCH_CHECK(group_size == 128 || group_size == 64,
              "Unsupported group size: ", group_size);
  STD_TORCH_CHECK(std::isfinite(limit) && limit > 0.0,
              "limit must be finite and positive");
  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
    STD_TORCH_CHECK(scale_ub->is_contiguous());
    STD_TORCH_CHECK(scale_ub->numel() == 1, "scale_ub must be a scalar");
  }

  int32_t const hidden_size = out.size(-1);
  int64_t const num_tokens = input.size(0);
  int32_t const num_groups = (hidden_size + group_size - 1) / group_size;

  STD_TORCH_CHECK(input.size(-1) == hidden_size * 2,
              "input last dim must be 2x output hidden_size");
  if (is_scale_transposed) {
    STD_TORCH_CHECK(scales.size(0) == num_groups && scales.size(1) == num_tokens,
                "scales must be [num_groups, num_tokens] when transposed");
  } else {
    STD_TORCH_CHECK(scales.size(0) == num_tokens && scales.size(1) == num_groups,
                "scales must be [num_tokens, num_groups]");
  }

  if (num_tokens == 0 || hidden_size == 0) return;

  const torch::stable::accelerator::DeviceGuard device_guard(input.get_device_index());
  const cudaStream_t stream = ::get_current_cuda_stream();
  // The fast kernel issues 16-byte vector loads/stores. Shape divisibility
  // alone does not guarantee that arbitrary contiguous storage is aligned.
  bool const vector_aligned =
      (reinterpret_cast<uintptr_t>(input.data_ptr()) & 0xF) == 0 &&
      (reinterpret_cast<uintptr_t>(out.data_ptr()) & 0xF) == 0;
  bool const aligned = (hidden_size % group_size == 0) && vector_aligned;

  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "swiglu_step_and_mul_per_block_quant", [&] {
        using scalar_in_t = scalar_t;

        SWIGLU_MCOPLIB_DISPATCH_OUT(
            out.scalar_type(), "swiglu_step_and_mul_per_block_quant", [&] {
              using scalar_out_t = scalar_t;
              float const l = (float)limit;
              float const a = (float)alpha;
              float const b = (float)beta;
              float const* ub_ptr =
                  scale_ub.has_value() ? scale_ub->mutable_data_ptr<float>() : nullptr;

              if (aligned) {
                VLLM_DISPATCH_BOOL(is_scale_transposed, transpose_scale, [&] {
                  VLLM_DISPATCH_BOOL(scale_ub.has_value(), has_ub, [&] {
                    VLLM_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
                      constexpr int NT = 256;
                      // bf16 stores 2 bytes/elem and is store-BW bound: the
                      // 16-elem variant is faster and avoids register spills.
                      // int8/fp8 benefit from the 32-elem variant (one fewer
                      // reduction step + deeper coalescing).
                      constexpr int ELEMS =
                          std::is_same_v<scalar_out_t, torch::headeronly::BFloat16> ? 16 : 32;
                      constexpr int LANES = gs / ELEMS;
                      constexpr int GROUPS_PER_BLOCK = NT / LANES;
                      int64_t const total_groups =
                          (int64_t)num_tokens * num_groups;
                      int const grid =
                          (int)((total_groups + GROUPS_PER_BLOCK - 1) /
                                GROUPS_PER_BLOCK);
                      vllm::swiglu_step_fast_kernel<scalar_in_t, scalar_out_t,
                                              transpose_scale, gs, has_ub, NT,
                                              ELEMS>
                          <<<grid, NT, 0, stream>>>(
                              out.mutable_data_ptr<scalar_out_t>(),
                              scales.mutable_data_ptr<float>(),
                              input.mutable_data_ptr<scalar_in_t>(), ub_ptr, l, a, b,
                              hidden_size, num_groups, total_groups,
                              num_tokens);
                    });
                  });
                });
              } else {
                VLLM_DISPATCH_BOOL(is_scale_transposed, transpose_scale, [&] {
                  VLLM_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
                    dim3 const grid(num_tokens, num_groups);
                    vllm::swiglu_step_generic_kernel<scalar_in_t, scalar_out_t,
                                               transpose_scale, gs>
                        <<<grid, gs, 0, stream>>>(
                            out.mutable_data_ptr<scalar_out_t>(),
                            scales.mutable_data_ptr<float>(),
                            input.mutable_data_ptr<scalar_in_t>(), ub_ptr, l, a, b,
                            hidden_size, num_tokens);
                  });
                });
              }
            });
      });
}