
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <torch/all.h>

#include "../dispatch_utils.h"
#include "layernorm_utils.cuh"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"
// #include "quant_conversions.cuh"



namespace vllm {

template <typename scalar_t, typename scalar_out_t, bool has_residual = false>
__device__ static void rms_norm_dynamic_per_token_quant_vec(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    scalar_t* __restrict__ residual = nullptr) {
  float rms = 0.0f;
  float token_scale = 0.0f;

  // Compute rms
  vllm::vectorized::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, var_epsilon, residual);

  // Compute scale
  vllm::vectorized::compute_dynamic_per_token_scales<scalar_t, scalar_out_t,
                                                     has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      residual);

  // RMS Norm + Quant
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, true,
                                     has_residual>(
        out, input, weight, rms, 1.0f / token_scale, hidden_size, residual);
  } else {
    // FP8 - Do not invert token_scale for exact match with FBGemm
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, false,
                                     has_residual>(
        out, input, weight, rms, token_scale, hidden_size, residual);
  }
}

// RMS norm + quant kernel
template <typename scalar_t, typename scalar_out_t, bool has_residual = false>
__global__ void rms_norm_dynamic_per_token_quant_custom_general_kernel(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    scalar_t* __restrict__ out_bf16,
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    scalar_t* __restrict__ residual = nullptr) {
  // For vectorization, token_input and token_output pointers need to be
  // aligned at 8-byte and 4-byte addresses respectively.
  bool const can_vectorize = hidden_size % 4 == 0;

  if (can_vectorize) {
    return rms_norm_dynamic_per_token_quant_vec<scalar_t, scalar_out_t,
                                                has_residual>(
        out, scales, input, weight, scale_ub, var_epsilon, hidden_size,
        residual);
  }

  float rms = 0.0f;
  float token_scale = 0.0f;

  // Compute RMS
  vllm::compute_rms<scalar_t, has_residual>(&rms, input, hidden_size,
                                            var_epsilon, residual);
  // Compute Scale
  vllm::compute_dynamic_per_token_scales<scalar_t, scalar_out_t, has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      residual);

  // RMS Norm + Quant
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    vllm::norm_and_quant<scalar_t, scalar_out_t, true, has_residual>(
        out_bf16, out, input, weight, rms, 1.0f / token_scale, hidden_size, residual);
  } else {
    // FP8 - Do not invert s_token_scale for exact match with FBGemm
    vllm::norm_and_quant<scalar_t, scalar_out_t, false, has_residual>(
        out_bf16, out, input, weight, rms, token_scale, hidden_size, residual);
  }
}

namespace rms
{

template <
  typename T,
  int N,
  int Alignment = sizeof(T) * N
>
class alignas(Alignment) AlignedArray {
public:
    T data[N];
};

__forceinline__ __device__ float square(float input)
{
  return input * input;
}

} // namespace rms

template <typename scalar_t, typename scalar_out_t, int32_t ELTS_PER_LDG, int32_t VPT, bool has_residual = false>
__global__ void rms_norm_dynamic_per_token_quant_wave_kernel(
  scalar_out_t* __restrict__ out,       // [..., hidden_size]
  float* __restrict__ scales,           // [num_tokens]
  scalar_t const* __restrict__ input,   // [..., hidden_size]
  scalar_t const* __restrict__ weight,  // [hidden_size]
  float const* scale_ub, float const var_epsilon, 
  int32_t const hidden_size, int32_t num_vec_elems, float min_scale,
  scalar_t* __restrict__ residual = nullptr) {
  static constexpr int32_t WARP_SIZE = 64;
  static constexpr int32_t LDG_PER_THREAD = VPT / ELTS_PER_LDG;
  float ss = 0.0f;
  float block_absmax_val_maybe = -9999.9f;
  
  using AccessType = rms::AlignedArray<scalar_t, ELTS_PER_LDG>;
  using OutType = rms::AlignedArray<scalar_out_t, ELTS_PER_LDG>;
  const AccessType* vec_input = reinterpret_cast<const AccessType*>(&input[blockIdx.x * hidden_size]);
  const AccessType* vec_weight = reinterpret_cast<const AccessType*>(weight);

  AccessType* vec_residual = nullptr;
  if constexpr (has_residual) {
    vec_residual = reinterpret_cast<AccessType*>(&residual[blockIdx.x * hidden_size]);
  }
  float row_chunk[VPT];
  #pragma unroll
  for (int32_t ii = threadIdx.x, idx = 0; ii < num_vec_elems; ii += WARP_SIZE, ++idx) {
    AccessType vec_x1 = vec_input[ii];
    AccessType vec_w = vec_weight[ii];
    #pragma unroll
    for (int32_t jj = 0; jj < ELTS_PER_LDG; ++jj) {
      row_chunk[idx * ELTS_PER_LDG + jj] = static_cast<float>(vec_x1.data[jj]);
    }
    if (has_residual) {
      AccessType vec_res = vec_residual[ii];
      #pragma unroll
      for (int jj = 0; jj < ELTS_PER_LDG; ++jj) {
        row_chunk[idx * ELTS_PER_LDG + jj] += static_cast<float>(vec_res.data[jj]);
        vec_x1.data[jj] = static_cast<scalar_t>(row_chunk[idx * ELTS_PER_LDG + jj]);
      }
      vec_residual[ii] = vec_x1;
    }
    #pragma unroll
    for (int32_t jj = 0; jj < ELTS_PER_LDG; ++jj) {
      ss += rms::square(row_chunk[idx * ELTS_PER_LDG + jj]);
      row_chunk[idx * ELTS_PER_LDG + jj] *= static_cast<float>(vec_w.data[jj]);
      block_absmax_val_maybe = fmaxf(block_absmax_val_maybe, fabs(row_chunk[idx * ELTS_PER_LDG + jj]));
    }
  }

  for (int32_t step = 1; step < WARP_SIZE; step <<= 1) {
    block_absmax_val_maybe = max(block_absmax_val_maybe, __shfl_xor_sync(0xffffffffffffffff, block_absmax_val_maybe, step, WARP_SIZE));
    ss += __shfl_xor_sync(0xffffffffffffffff, ss, step, WARP_SIZE);
  }

  float s_rms;
  float s_token_scale;
  if (threadIdx.x == 0) {
    s_rms = rsqrtf(ss / hidden_size + var_epsilon);
    float scale = block_absmax_val_maybe * s_rms;
    scale = max(scale / 127, min_scale);
    s_token_scale = 1.0f / scale;
    scales[blockIdx.x] = scale;
  }
  s_rms = __shfl_sync(0xffffffffffffffff, s_rms, 0, WARP_SIZE);
  s_token_scale = __shfl_sync(0xffffffffffffffff, s_token_scale, 0, WARP_SIZE);

  OutType* vec_output = reinterpret_cast<OutType*>(&out[blockIdx.x * hidden_size]);
  #pragma unroll
  for (int32_t ii = threadIdx.x, idx = 0; ii < num_vec_elems; ii += WARP_SIZE, ++idx){
    OutType out;
    #pragma unroll
    for (int32_t jj = 0; jj < ELTS_PER_LDG; ++jj) {
      out.data[jj] = ScaledQuant<scalar_out_t, true>::quant_fn(static_cast<scalar_t>(row_chunk[idx * ELTS_PER_LDG + jj] * s_rms), s_token_scale);
    }
    vec_output[ii] = out;
  }
}

template <typename scalar_t, typename scalar_out_t, int32_t ELTS_PER_LDG, int32_t VPT, int32_t BLOCK_DIM, bool has_residual = false>
__global__ void rms_norm_dynamic_per_token_quant_custom_kernel(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    scalar_t* __restrict__ out_bf16,
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, 
    int32_t const hidden_size, int32_t num_vec_elems, float min_scale,
    scalar_t* __restrict__ residual = nullptr) {
  static constexpr int32_t LDG_PER_THREAD = VPT / ELTS_PER_LDG;
  float ss = 0.0f;
  float block_absmax_val_maybe = -9999.9f;

  using AccessType = rms::AlignedArray<scalar_t, ELTS_PER_LDG>;
  using OutType = rms::AlignedArray<scalar_out_t, ELTS_PER_LDG>;
  const AccessType* vec_input = reinterpret_cast<const AccessType*>(&input[blockIdx.x * hidden_size]);
  const AccessType* vec_weight = reinterpret_cast<const AccessType*>(weight);
  AccessType* vec_residual = nullptr;
  if constexpr (has_residual) {
    vec_residual = reinterpret_cast<AccessType*>(&residual[blockIdx.x * hidden_size]);
  }
  float row_chunk[VPT];

  #pragma unroll
  for (int32_t ii = threadIdx.x, idx = 0; ii < num_vec_elems ; ii += BLOCK_DIM, ++idx) {
    AccessType vec_x1 = vec_input[ii];
    AccessType vec_w = vec_weight[ii];
    #pragma unroll
    for (int32_t jj = 0; jj < ELTS_PER_LDG; ++jj) {
      row_chunk[idx * ELTS_PER_LDG + jj] = static_cast<float>(vec_x1.data[jj]);
    }
    if (has_residual) {
      AccessType vec_res = vec_residual[ii];
      #pragma unroll
      for (int jj = 0; jj < ELTS_PER_LDG; ++jj) {
        row_chunk[idx * ELTS_PER_LDG + jj] += static_cast<float>(vec_res.data[jj]);
        vec_x1.data[jj] = static_cast<scalar_t>(row_chunk[idx * ELTS_PER_LDG + jj]);
      }
      vec_residual[ii] = vec_x1;
    }
    #pragma unroll
    for (int32_t jj = 0; jj < ELTS_PER_LDG; ++jj) {
      ss += rms::square(row_chunk[idx * ELTS_PER_LDG + jj]);
      row_chunk[idx * ELTS_PER_LDG + jj] *= static_cast<float>(vec_w.data[jj]);
      block_absmax_val_maybe = fmaxf(block_absmax_val_maybe, fabs(row_chunk[idx * ELTS_PER_LDG + jj]));
    }
  }
  reduce_max_sum<float, BLOCK_DIM>(block_absmax_val_maybe, ss);

  __shared__ float s_rms;
  __shared__ float s_token_scale;
  if (threadIdx.x == 0) {
    s_rms = rsqrtf(ss / hidden_size + var_epsilon);
    scalar_t scale_bf16 = static_cast<scalar_t>(block_absmax_val_maybe * s_rms);
    float scale = static_cast<float>(scale_bf16);
    scale = max(scale / 127, min_scale);
    s_token_scale = 1.0f / scale;
    scales[blockIdx.x] = scale;
  }
  __syncthreads();

  OutType* vec_output = reinterpret_cast<OutType*>(&out[blockIdx.x * hidden_size]);
  AccessType* vec_output_bf16 = reinterpret_cast<AccessType*>(&out_bf16[blockIdx.x * hidden_size]);
  #pragma unroll
  for (int32_t ii = threadIdx.x, idx = 0; ii < num_vec_elems; ii += BLOCK_DIM, ++idx){
    OutType out_;
    AccessType out_bf16_;
    #pragma unroll
    for (int32_t jj = 0; jj < ELTS_PER_LDG; ++jj) {
      out_bf16_.data[jj] = static_cast<scalar_t>(row_chunk[idx * ELTS_PER_LDG + jj] * s_rms);
      out_.data[jj] = static_cast<scalar_out_t>(float_to_int8_rn(static_cast<float>(out_bf16_.data[jj]) * s_token_scale));
    }
    vec_output[ii] = out_;
    vec_output_bf16[ii] = out_bf16_;
  }
}

constexpr int WARP = 64;
constexpr int MAX_BLOCK = 512;
constexpr int MAX_NW = MAX_BLOCK / WARP;

template <typename T, int N>
struct alignas(sizeof(T) * N) RVec {
  T val[N];
};

__device__ __forceinline__ void block_reduce_sum_max(float& s, float& m,
                                                     float (&red)[2][2][MAX_NW],
                                                     int& parity, int tid, int nw) {
#pragma unroll
  for (int off = WARP >> 1; off > 0; off >>= 1) {
    s += __shfl_xor_sync(0xffffffffffffffffULL, s, off);
    m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, off));
  }
  if (nw > 1) {
    if ((tid & (WARP - 1)) == 0) {
      red[parity][0][tid / WARP] = s;
      red[parity][1][tid / WARP] = m;
    }
    __syncthreads();
    s = 0.f;
    m = 0.f;
    for (int k = 0; k < nw; ++k) {
      s += red[parity][0][k];
      m = fmaxf(m, red[parity][1][k]);
    }
    parity ^= 1;
  }
}

template <typename scalar_t>
__device__ __forceinline__ void calc_token_scale(float ss, float amax, int hidden_size, float eps,
                                            float min_scale, float& rms, float& scale,
                                            float& inv_scale) {
  rms = rsqrtf(ss / hidden_size + eps);
  const float s = static_cast<float>(static_cast<scalar_t>(amax * rms));
  scale = fmaxf(s / 127.f, min_scale);
  inv_scale = 1.0f / scale;
}

template <typename scalar_t, typename out_t, bool HAS_RES, int ITEMS>
__global__ __launch_bounds__(MAX_BLOCK)
void rmsq_kernel(out_t* __restrict__ out, scalar_t* __restrict__ out_bf16,
                 float* __restrict__ scales,
                 const scalar_t* __restrict__ input, int64_t in_stride,
                 scalar_t* __restrict__ residual, int64_t res_stride,
                 const scalar_t* __restrict__ weight, float eps, float min_scale,
                 int num_tokens, int hidden_size) {
  constexpr int VEC = 16 / sizeof(scalar_t);
  using Vec  = RVec<scalar_t, VEC>;
  using OVec = RVec<out_t, VEC>;

  const int tid = threadIdx.x;
  const int block = blockDim.x;
  const int nw = block / WARP;

  float wreg[ITEMS][VEC];
  {
    const Vec* wv = reinterpret_cast<const Vec*>(weight);
#pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
      const Vec w = wv[tid + it * block];
#pragma unroll
      for (int j = 0; j < VEC; ++j) wreg[it][j] = static_cast<float>(w.val[j]);
    }
  }

  __shared__ float red[2][2][MAX_NW];
  int parity = 0;

  for (int token = blockIdx.x; token < num_tokens; token += gridDim.x) {
    const Vec* in_row = reinterpret_cast<const Vec*>(input + static_cast<int64_t>(token) * in_stride);
    Vec* res_row = nullptr;
    if constexpr (HAS_RES)
      res_row = reinterpret_cast<Vec*>(residual + static_cast<int64_t>(token) * res_stride);

    Vec a[ITEMS];
    Vec r[HAS_RES ? ITEMS : 1];
#pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
      a[it] = in_row[tid + it * block];
      if constexpr (HAS_RES) r[it] = res_row[tid + it * block];
    }

    float x[ITEMS][VEC];
    float ss = 0.f, amax = 0.f;
#pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        float v = static_cast<float>(a[it].val[j]);
        if constexpr (HAS_RES) {
          v += static_cast<float>(r[it].val[j]);
          r[it].val[j] = static_cast<scalar_t>(v);
        }
        ss += v * v;
        v *= wreg[it][j];
        amax = fmaxf(amax, fabsf(v));
        x[it][j] = v;
      }
    }

    if constexpr (HAS_RES) {
#pragma unroll
      for (int it = 0; it < ITEMS; ++it) res_row[tid + it * block] = r[it];
    }

    block_reduce_sum_max(ss, amax, red, parity, tid, nw);

    float rms, scale, inv_scale;
    calc_token_scale<scalar_t>(ss, amax, hidden_size, eps, min_scale, rms, scale, inv_scale);
    if (tid == 0) scales[token] = scale;

    OVec* o_row = reinterpret_cast<OVec*>(out + static_cast<int64_t>(token) * hidden_size);
    Vec* b_row  = reinterpret_cast<Vec*>(out_bf16 + static_cast<int64_t>(token) * hidden_size);
#pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
      Vec b;
      OVec o;
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        b.val[j] = static_cast<scalar_t>(x[it][j] * rms);
        o.val[j] = static_cast<out_t>(
            float_to_int8_rn(static_cast<float>(b.val[j]) * inv_scale));
      }
      b_row[tid + it * block] = b;
      o_row[tid + it * block] = o;
    }
  }
}
}  // namespace vllm

constexpr int BLOCKS_PER_SM = 48;
inline int sm_count() {
  static int cnt[64] = {0};
  int d = 0;
  cudaGetDevice(&d);
  if (cnt[d] == 0) cudaDeviceGetAttribute(&cnt[d], cudaDevAttrMultiProcessorCount, d);
  return cnt[d];
}

inline int pick_items(int vec_count) {
  constexpr int WARP = 64;
  constexpr int MAX_BLOCK = 512;
  for (int items : {8, 6, 4}) {
    const int block = vec_count / items;
    if (vec_count % items == 0 && block % WARP == 0 && block > 0 && block <= MAX_BLOCK)
      return items;
  }
  return 0;
}

template <typename in_t, typename out_t, bool HR>
void launch_rmsq(int items, int vec_count, dim3 grid, cudaStream_t s,
            out_t* out, in_t* ob, float* sc, const in_t* in, int64_t is,
            in_t* res, int64_t rs, const in_t* w, float eps, float mins, int T, int H) {
  switch (items) {
    case 4:
      vllm::rmsq_kernel<in_t, out_t, HR, 4><<<grid, vec_count / 4, 0, s>>>(
          out, ob, sc, in, is, res, rs, w, eps, mins, T, H);
      return;
    case 6:
      vllm::rmsq_kernel<in_t, out_t, HR, 6><<<grid, vec_count / 6, 0, s>>>(
          out, ob, sc, in, is, res, rs, w, eps, mins, T, H);
      return;
    case 8:
      vllm::rmsq_kernel<in_t, out_t, HR, 8><<<grid, vec_count / 8, 0, s>>>(
          out, ob, sc, in, is, res, rs, w, eps, mins, T, H);
      return;
    default:
      return;
  }
}

// Residual add + RMS norm + dynamic per token
template <typename scalar_in_t>
void rms_norm_dynamic_per_token_quant_custom_dispatch(
    torch::Tensor& out,           // [..., hidden_size]
    torch::Tensor& out_bf16,
    torch::Tensor const& input,   // [..., hidden_size]
    torch::Tensor const& weight,  // [hidden_size]
    torch::Tensor& scales,        // [num_tokens]
    double const var_epsilon,     // Variance epsilon used in norm calculation
    std::optional<at::Tensor> const& scale_ub,
    std::optional<at::Tensor>& residual) {
  int32_t hidden_size = input.size(-1);
  int32_t num_tokens = input.numel() / hidden_size;
  static constexpr int ELTS_PER_LDG = 4;

  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int sms = sm_count();
  bool launched = false;
  bool has_res = residual.has_value();
  if (sms < 64) {
    int64_t in_stride  = input.dim() > 1 ? input.stride(-2) : hidden_size;
    int64_t res_stride = has_res ? (residual->dim() > 1 ? residual->stride(-2) : hidden_size) : 0;

    float min_scaling_factor =
        out.dtype() == torch::kInt8
            ? std::numeric_limits<float>::epsilon()
            : 1.0f / (std::numeric_limits<c10::Float8_e4m3fn>::max() * 512.f);
    float eps = static_cast<float>(var_epsilon);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(std::min(num_tokens, sm_count() * BLOCKS_PER_SM));

    VLLM_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rmsq_kernel", [&] {
          using out_t = scalar_t;
          using in_t  = scalar_in_t;
          constexpr int VEC = 16 / sizeof(in_t);

          out_t* op  = out.data_ptr<out_t>();
          in_t*  obp = out_bf16.data_ptr<in_t>();
          float* sp  = scales.data_ptr<float>();
          const in_t* ip = input.data_ptr<in_t>();
          const in_t* wp = weight.data_ptr<in_t>();
          in_t* rp = has_res ? residual->data_ptr<in_t>() : nullptr;

          auto addr = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p); };
          bool aligned =
              hidden_size % VEC == 0 && in_stride % VEC == 0 &&
              (!has_res || res_stride % VEC == 0) &&
              addr(ip) % 16 == 0 && addr(wp) % 16 == 0 && addr(obp) % 16 == 0 &&
              addr(op) % (sizeof(out_t) * VEC) == 0 && (!has_res || addr(rp) % 16 == 0);

          const int vec_count = hidden_size / VEC;
          const int items = aligned ? pick_items(vec_count) : 0;

          if (items != 0) {
            if (has_res)
              launch_rmsq<in_t, out_t, true>(items, vec_count, grid, stream, op, obp, sp, ip, in_stride,
                                        rp, res_stride, wp, eps, min_scaling_factor,
                                        num_tokens, hidden_size);
            else
              launch_rmsq<in_t, out_t, false>(items, vec_count, grid, stream, op, obp, sp, ip, in_stride,
                                        nullptr, 0, wp, eps, min_scaling_factor,
                                        num_tokens, hidden_size);
            launched = true;
          }
        });
  }
  if (launched) return;
  TORCH_CHECK(input.is_contiguous());
  bool can_opt = hidden_size % ELTS_PER_LDG == 0;
  if (can_opt) {
    const int32_t num_vec_elems = hidden_size / ELTS_PER_LDG;
    const float min_scaling_factor =
    out.dtype() == torch::kInt8
        ? std::numeric_limits<float>::epsilon()
        : 1.0f / (std::numeric_limits<c10::Float8_e4m3fn>::max() * 512.f);
    static constexpr int32_t ELTS_PER_LDG = 4;

    if (has_res) {
      if (hidden_size <= 2048) {
        constexpr int32_t BLOCK_DIM = 256;
        constexpr int32_t VPT = 8;
        VLLM_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_kernel", [&] {
          vllm::rms_norm_dynamic_per_token_quant_custom_kernel<scalar_in_t, scalar_t, ELTS_PER_LDG, VPT, BLOCK_DIM,
                                                        true>
              <<<grid, BLOCK_DIM, 0, stream>>>(
                  out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                  input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                  scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                  var_epsilon, hidden_size, num_vec_elems, min_scaling_factor, residual->data_ptr<scalar_in_t>());
        });
      } else if (hidden_size <= 4096) {
        constexpr int32_t BLOCK_DIM = 512;
        constexpr int32_t VPT = 8;
        VLLM_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_kernel", [&] {
          vllm::rms_norm_dynamic_per_token_quant_custom_kernel<scalar_in_t, scalar_t, ELTS_PER_LDG, VPT, BLOCK_DIM,
                                                        true>
              <<<grid, BLOCK_DIM, 0, stream>>>(
                  out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                  input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                  scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                  var_epsilon, hidden_size, num_vec_elems, min_scaling_factor, residual->data_ptr<scalar_in_t>());
        });
      } else if (hidden_size <= 8192) {
        constexpr int32_t BLOCK_DIM = 512;
        constexpr int32_t VPT = 16;
        VLLM_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_kernel", [&] {
          vllm::rms_norm_dynamic_per_token_quant_custom_kernel<scalar_in_t, scalar_t, ELTS_PER_LDG, VPT, BLOCK_DIM,
                                                        true>
              <<<grid, BLOCK_DIM, 0, stream>>>(
                  out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                  input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                  scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                  var_epsilon, hidden_size, num_vec_elems, min_scaling_factor, residual->data_ptr<scalar_in_t>());
        });
      } else {
        VLLM_DISPATCH_QUANT_TYPES(
          out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_general_kernel", [&] {
            vllm::rms_norm_dynamic_per_token_quant_custom_general_kernel<scalar_in_t, scalar_t,
                                                          true>
                <<<grid, block, 0, stream>>>(
                    out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                    input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                    scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                    var_epsilon, hidden_size, residual->data_ptr<scalar_in_t>());
          });
      }
    } else {
      if (hidden_size <= 2048) {
        constexpr int32_t BLOCK_DIM = 256;
        constexpr int32_t VPT = 8;
        VLLM_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_kernel", [&] {
          vllm::rms_norm_dynamic_per_token_quant_custom_kernel<scalar_in_t, scalar_t, ELTS_PER_LDG, VPT, BLOCK_DIM,
                                                        false>
              <<<grid, BLOCK_DIM, 0, stream>>>(
                  out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                  input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                  scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                  var_epsilon, hidden_size, num_vec_elems, min_scaling_factor, nullptr);
        });
      } else if (hidden_size <= 4096) {
        constexpr int32_t BLOCK_DIM = 512;
        constexpr int32_t VPT = 8;
        VLLM_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_kernel", [&] {
          vllm::rms_norm_dynamic_per_token_quant_custom_kernel<scalar_in_t, scalar_t, ELTS_PER_LDG, VPT, BLOCK_DIM,
                                                        false>
              <<<grid, BLOCK_DIM, 0, stream>>>(
                  out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                  input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                  scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                  var_epsilon, hidden_size, num_vec_elems, min_scaling_factor, nullptr);
        });
      } else if (hidden_size <= 8192) {
        constexpr int32_t BLOCK_DIM = 512;
        constexpr int32_t VPT = 16;
        VLLM_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_kernel", [&] {
          vllm::rms_norm_dynamic_per_token_quant_custom_kernel<scalar_in_t, scalar_t, ELTS_PER_LDG, VPT, BLOCK_DIM,
                                                        false>
              <<<grid, BLOCK_DIM, 0, stream>>>(
                  out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                  input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                  scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                  var_epsilon, hidden_size, num_vec_elems, min_scaling_factor, nullptr);
        });
      } else {
        VLLM_DISPATCH_QUANT_TYPES(
          out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_general_kernel", [&] {
            vllm::rms_norm_dynamic_per_token_quant_custom_general_kernel<scalar_in_t, scalar_t,
                                                          false>
                <<<grid, block, 0, stream>>>(
                    out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                    input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                    scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                    var_epsilon, hidden_size, nullptr);
          });
      }

    }
  } else {
    if (has_res) {
      VLLM_DISPATCH_QUANT_TYPES(
          out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_general_kernel", [&] {
            vllm::rms_norm_dynamic_per_token_quant_custom_general_kernel<scalar_in_t, scalar_t,
                                                          true>
                <<<grid, block, 0, stream>>>(
                    out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                    input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                    scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                    var_epsilon, hidden_size, residual->data_ptr<scalar_in_t>());
          });

    } else {
      VLLM_DISPATCH_QUANT_TYPES(
          out.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_general_kernel", [&] {
            vllm::rms_norm_dynamic_per_token_quant_custom_general_kernel<scalar_in_t, scalar_t,
                                                          false>
                <<<grid, block, 0, stream>>>(
                    out.data_ptr<scalar_t>(), out_bf16.data_ptr<scalar_in_t>(), scales.data_ptr<float>(),
                    input.data_ptr<scalar_in_t>(), weight.data_ptr<scalar_in_t>(),
                    scale_ub.has_value() ? scale_ub->data_ptr<float>() : nullptr,
                    var_epsilon, hidden_size, nullptr);
          });
    }
  }
}

void rms_norm_dynamic_per_token_quant_custom(
    torch::Tensor& out,           // [..., hidden_size]
    torch::Tensor& out_bf16,
    torch::Tensor const& input,   // [..., hidden_size]
    torch::Tensor const& weight,  // [hidden_size]
    torch::Tensor& scales,        // [num_tokens]
    double const var_epsilon,     // Variance epsilon used in norm calculation
    std::optional<at::Tensor> scale_ub, std::optional<at::Tensor> residual) {
  DEBUG_TRACE_PARAMS(out, out_bf16, input, weight, scales, var_epsilon, scale_ub, residual);
  DEBUG_DUMP_PARAMS(out, out_bf16, input, weight, scales, var_epsilon, scale_ub, residual);
  static c10::ScalarType kFp8Type = is_fp8_ocp()
                                        ? c10::ScalarType::Float8_e4m3fn
                                        : c10::ScalarType::Float8_e4m3fnuz;
  TORCH_CHECK(out.dtype() == kFp8Type || out.dtype() == torch::kInt8);
  TORCH_CHECK(out.is_contiguous());

  if (scale_ub.has_value()) {
    TORCH_CHECK(out.dtype() == kFp8Type);
  }
  TORCH_CHECK(scales.dtype() == torch::kFloat32);

  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "rms_norm_dynamic_per_token_quant_custom_dispatch", [&] {
        rms_norm_dynamic_per_token_quant_custom_dispatch<scalar_t>(
            out, out_bf16, input, weight, scales, var_epsilon, scale_ub, residual);
      });
}
