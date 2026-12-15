#include <c10/cuda/CUDAGuard.h>
#include <cudaTypedefs.h>
#include <torch/all.h>

#include "vec_dtypes.cuh"
#include <iostream>

template <typename T, int N>
struct alignas(16) AlignedArray {
  T data[N];
  __device__ T& operator[](int index) { return data[index]; }
  __device__ const T& operator[](int index) const { return data[index]; }
};

#include "utils.h"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

// ---------------------------------------------------------------------------
// The three passes below replace a per-expert-block formulation in which every
// one of the `num_experts` blocks re-scanned the whole `topk_ids` array, i.e.
// two O(num_experts * numel) passes, plus a single-threaded prefix sum that
// cost ~0.27us per expert.  They are now:
//   1. moe_count_experts  - one streaming pass, per-block shared histogram
//   2. moe_expert_offsets - one block, parallel prefix sum over the histogram
//   3. moe_scatter_experts- one streaming pass, atomic slot reservation
// so the whole operator is O(numel + num_experts).
// ---------------------------------------------------------------------------

constexpr int MOE_HIST_THREADS = 256;
constexpr int MOE_HIST_ITEMS_PER_THREAD = 8;
// 32 KiB of int32 histogram; larger expert counts take the global-atomic
// fallback below.  unit_test/test_prepare_moe_input.py:LARGE_EXPERT_COUNTS
// covers both sides of this boundary - keep them in sync.
constexpr int MOE_MAX_SMEM_EXPERTS = 8192;
constexpr int MOE_OFFSET_THREADS = 256;
constexpr int MOE_SCATTER_ITEMS_PER_THREAD = 4;

__global__ void moe_count_experts(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ counts,
    const int64_t topk_length,
    const int num_experts,
    const bool use_smem) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (use_smem) {
    extern __shared__ int32_t shist[];
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) shist[e] = 0;
    __syncthreads();

    for (int64_t i = start; i < topk_length; i += stride) {
      atomicAdd(&shist[topk_ids[i]], 1);
    }
    __syncthreads();

    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
      const int32_t c = shist[e];
      if (c != 0) atomicAdd(&counts[e], c);
    }
  } else {
    // Very large expert counts: skip shared memory, still a single pass.
    for (int64_t i = start; i < topk_length; i += stride) {
      atomicAdd(&counts[topk_ids[i]], 1);
    }
  }
}

// Single block: exclusive prefix sum of the per-expert counts.  Writes the
// expert offsets, the blockscale offsets, the problem sizes, and turns the
// count buffer into the slot cursor used by moe_scatter_experts.
__global__ void moe_expert_offsets(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ blockscale_offsets,
    int32_t* __restrict__ problem_sizes1,
    int32_t* __restrict__ problem_sizes2,
    const int num_experts,
    const int64_t n,
    const int64_t k,
    const bool has_blockscale) {
  __shared__ int32_t s_sum[MOE_OFFSET_THREADS];
  __shared__ int32_t s_rsum[MOE_OFFSET_THREADS];
  __shared__ int32_t s_total;
  __shared__ int32_t s_rtotal;

  const int t = threadIdx.x;
  const int chunk = (num_experts + MOE_OFFSET_THREADS - 1) / MOE_OFFSET_THREADS;
  const int lo = t * chunk;
  const int hi = min(num_experts, lo + chunk);

  int32_t sum = 0;
  int32_t rsum = 0;
  for (int e = lo; e < hi; ++e) {
    const int32_t c = counts[e];
    sum += c;
    rsum += (c + (128 - 1)) / 128 * 128;
  }
  s_sum[t] = sum;
  s_rsum[t] = rsum;
  __syncthreads();

#pragma unroll
  for (int step = 1; step < MOE_OFFSET_THREADS; step <<= 1) {
    const int32_t v = (t >= step) ? s_sum[t - step] : 0;
    const int32_t w = (t >= step) ? s_rsum[t - step] : 0;
    __syncthreads();
    s_sum[t] += v;
    s_rsum[t] += w;
    __syncthreads();
  }

  int32_t offset = s_sum[t] - sum;
  int32_t rounded_offset = s_rsum[t] - rsum;
  if (t == MOE_OFFSET_THREADS - 1) {
    s_total = s_sum[t];
    s_rtotal = s_rsum[t];
  }

  for (int e = lo; e < hi; ++e) {
    const int32_t c = counts[e];
    counts[e] = offset;  // becomes the atomic slot cursor
    expert_offsets[e] = offset;
    problem_sizes1[e * 3] = c;
    problem_sizes1[e * 3 + 1] = static_cast<int32_t>(2 * n);
    problem_sizes1[e * 3 + 2] = static_cast<int32_t>(k);
    problem_sizes2[e * 3] = c;
    problem_sizes2[e * 3 + 1] = static_cast<int32_t>(k);
    problem_sizes2[e * 3 + 2] = static_cast<int32_t>(n);
    offset += c;
    if (has_blockscale) {
      blockscale_offsets[e] = rounded_offset;
      rounded_offset += (c + (128 - 1)) / 128 * 128;
    }
  }
  __syncthreads();
  if (t == 0) {
    expert_offsets[num_experts] = s_total;
    if (has_blockscale) blockscale_offsets[num_experts] = s_rtotal;
  }
}

// Within-expert order is implementation defined (the reference simply requires
// each expert's slots to be the contiguous range given by expert_offsets), so
// a plain atomic reservation is enough.
__global__ void moe_scatter_experts(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ input_permutation,
    int32_t* __restrict__ output_permutation,
    int32_t* __restrict__ cursor,
    const int64_t topk_length,
    const int64_t topk) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < topk_length; i += stride) {
    const int slot = atomicAdd(&cursor[topk_ids[i]], 1);
    output_permutation[i] = slot;
    input_permutation[slot] = static_cast<int32_t>(i / topk);
  }
}

void get_moe_prepare_input_caller(
    const torch::Tensor& topk_ids,
    torch::Tensor& expert_offsets,
    const std::optional<torch::Tensor>& blockscale_offsets,
    torch::Tensor& problem_sizes1,
    torch::Tensor& problem_sizes2,
    torch::Tensor& input_permutation,
    torch::Tensor& output_permutation,
    const int64_t num_experts,
    const int64_t n,
    const int64_t k) {
  auto stream = at::cuda::getCurrentCUDAStream(topk_ids.device().index());
  auto options_int32 = torch::TensorOptions().dtype(torch::kInt32).device(topk_ids.device());
  torch::Tensor atomic_buffer = torch::zeros(num_experts, options_int32);

  const int64_t numel = topk_ids.numel();
  const int num_experts_i = static_cast<int>(num_experts);
  const bool use_smem = num_experts_i <= MOE_MAX_SMEM_EXPERTS;

  // Pass 1: histogram of the routing decisions.
  {
    const int64_t items_per_block = MOE_HIST_THREADS * MOE_HIST_ITEMS_PER_THREAD;
    int64_t blocks = (numel + items_per_block - 1) / items_per_block;
    blocks = std::max<int64_t>(1, std::min<int64_t>(blocks, 1024));
    const size_t smem = use_smem ? num_experts_i * sizeof(int32_t) : 0;
    moe_count_experts<<<static_cast<uint32_t>(blocks), MOE_HIST_THREADS, smem, stream>>>(
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        static_cast<int32_t*>(atomic_buffer.data_ptr()),
        numel,
        num_experts_i,
        use_smem);
  }

  // Pass 2: offsets / problem sizes / slot cursors.
  moe_expert_offsets<<<1, MOE_OFFSET_THREADS, 0, stream>>>(
      static_cast<int32_t*>(atomic_buffer.data_ptr()),
      static_cast<int32_t*>(expert_offsets.data_ptr()),
      blockscale_offsets.has_value()
          ? static_cast<int32_t*>(blockscale_offsets.value().data_ptr())
          : nullptr,
      static_cast<int32_t*>(problem_sizes1.data_ptr()),
      static_cast<int32_t*>(problem_sizes2.data_ptr()),
      num_experts_i,
      n,
      k,
      blockscale_offsets.has_value());

  // Pass 3: scatter tokens into their expert-major slots.
  {
    const int64_t items_per_block = MOE_HIST_THREADS * MOE_SCATTER_ITEMS_PER_THREAD;
    int64_t blocks = (numel + items_per_block - 1) / items_per_block;
    blocks = std::max<int64_t>(1, std::min<int64_t>(blocks, 1024));
    moe_scatter_experts<<<static_cast<uint32_t>(blocks), MOE_HIST_THREADS, 0, stream>>>(
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        static_cast<int32_t*>(input_permutation.data_ptr()),
        static_cast<int32_t*>(output_permutation.data_ptr()),
        static_cast<int32_t*>(atomic_buffer.data_ptr()),
        numel,
        topk_ids.size(1));
  }
}

void prepare_moe_input(
    const torch::Tensor& topk_ids,
    torch::Tensor& expert_offsets,
    const std::optional<torch::Tensor>& blockscale_offsets,
    torch::Tensor& problem_sizes1,
    torch::Tensor& problem_sizes2,
    torch::Tensor& input_permutation,
    torch::Tensor& output_permutation,
    const int64_t num_experts,
    const int64_t n,
    const int64_t k) {
  DEBUG_TRACE_PARAMS(topk_ids, expert_offsets, blockscale_offsets, problem_sizes1, problem_sizes2, input_permutation, output_permutation, num_experts, n, k);
  DEBUG_DUMP_PARAMS(topk_ids, expert_offsets, blockscale_offsets, problem_sizes1, problem_sizes2, input_permutation, output_permutation, num_experts, n, k);
  TORCH_CHECK(topk_ids.dtype() == torch::kInt32);
  get_moe_prepare_input_caller(
      topk_ids,
      expert_offsets,
      blockscale_offsets,
      problem_sizes1,
      problem_sizes2,
      input_permutation,
      output_permutation,
      num_experts,
      n,
      k);
  return;
}

template <typename T>
__global__ void shuffleRowsKernel(
    const T* input,
    const int32_t* dst2src_map,
    T* output,
    int64_t num_src_rows,
    int64_t num_dst_rows,
    int64_t num_cols) {
  int64_t dest_row_idx = blockIdx.x;
  int64_t const source_row_idx = dst2src_map[dest_row_idx];

  if (blockIdx.x < num_dst_rows) {
    // Load 128-bits per thread
    constexpr uint64_t ELEM_PER_THREAD = 128 / sizeof(T) / 8;
    using DataElem = AlignedArray<T, ELEM_PER_THREAD>;

    // Duplicate and permute rows
    auto const* source_row_ptr = reinterpret_cast<DataElem const*>(input + source_row_idx * num_cols);
    auto* dest_row_ptr = reinterpret_cast<DataElem*>(output + dest_row_idx * num_cols);

    auto const start_offset = threadIdx.x;
    auto const stride = blockDim.x;
    auto const num_elems_in_col = num_cols / ELEM_PER_THREAD;

    for (auto elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
      dest_row_ptr[elem_index] = source_row_ptr[elem_index];
    }
  }
}

#define DECLARE_SHUFFLE_ROWS(T)      \
  __global__ void shuffleRowsKernel( \
      const T* input,                \
      const int32_t* dst2src_map,    \
      T* output,                     \
      int64_t num_src_rows,          \
      int64_t num_dest_rows,         \
      int64_t num_cols);

DECLARE_SHUFFLE_ROWS(float);
DECLARE_SHUFFLE_ROWS(half);
// DECLARE_SHUFFLE_ROWS(__nv_bfloat16);
// DECLARE_SHUFFLE_ROWS(__nv_fp8_e4m3);
DECLARE_SHUFFLE_ROWS(uint8_t);

#define SHUFFLE_ROWS(T)                                    \
  shuffleRowsKernel<T><<<blocks, threads, 0, stream>>>(    \
      reinterpret_cast<const T*>(input),                   \
      static_cast<const int32_t*>(dst2src_map.data_ptr()), \
      reinterpret_cast<T*>(output),                        \
      num_src_rows,                                        \
      num_dst_rows,                                        \
      num_cols)

#define DTYPE_DISPATCH_CASE(T, CUDA_T) \
  case T:                              \
    SHUFFLE_ROWS(CUDA_T);              \
    break;

void shuffle_rows_caller(
    const torch::Tensor& input_tensor, const torch::Tensor& dst2src_map, torch::Tensor& output_tensor) {
  TORCH_CHECK(
      input_tensor.scalar_type() == output_tensor.scalar_type(),
      "Input and output tensors must have the same data type");
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  uint32_t blocks = static_cast<uint32_t>(output_tensor.size(0));
  uint32_t threads = 256;
  int64_t num_dst_rows = output_tensor.size(0);
  int64_t num_src_rows = input_tensor.size(0);
  int64_t num_cols = input_tensor.size(1);
  const void* input = input_tensor.data_ptr();
  void* output = output_tensor.data_ptr();
  switch (input_tensor.scalar_type()) {
    DTYPE_DISPATCH_CASE(torch::kFloat16, half);
    // DTYPE_DISPATCH_CASE(torch::kBFloat16, __nv_bfloat16);
    DTYPE_DISPATCH_CASE(torch::kFloat32, float);
    // DTYPE_DISPATCH_CASE(torch::kFloat8_e4m3fn, __nv_fp8_e4m3);
    DTYPE_DISPATCH_CASE(torch::kUInt8, uint8_t);
    default:
      TORCH_CHECK(false, "[moe replicate input] data type dispatch fail!");
  }
  return;
}

void shuffle_rows(const torch::Tensor& input_tensor, const torch::Tensor& dst2src_map, torch::Tensor& output_tensor) {
  DEBUG_TRACE_PARAMS(input_tensor, dst2src_map, output_tensor);
  DEBUG_DUMP_PARAMS(input_tensor, dst2src_map, output_tensor);
  shuffle_rows_caller(input_tensor, dst2src_map, output_tensor);
  return;
}

template <typename scalar_t>
__global__ void apply_shuffle_mul_sum_kernel(
    const scalar_t* __restrict__ input_tensor,  // [m * topk, k] (expert-major layout)
    scalar_t* __restrict__ output_tensor,       // [m, k] (token-major layout)
    const int32_t* __restrict__ permutation,    // [m * topk] (c_map: token-major-idx -> expert-major-idx)
    int m,
    int topk,
    int row_stride,
    const scalar_t* __restrict__ factors)  // [m * topk] (topk_weights, token-major layout)
{
  int i = blockIdx.x;
  if (i >= m) {
    return;
  }

  constexpr uint32_t vec_size = 16 / sizeof(scalar_t);
  using t = float;
  using vec_t = mcoplib::vec_t<t, vec_size>;
  int thread_idx = threadIdx.x;
  int stride = blockDim.x;

  for (int d_vec_idx = thread_idx; d_vec_idx < row_stride / vec_size; d_vec_idx += stride) {
    int d = d_vec_idx * vec_size;
    vec_t sum_vec;
    sum_vec.fill(0.0f);

    for (int j = 0; j < topk; ++j) {
      int token_major_idx = i * topk + j;
      int src_row = permutation[token_major_idx];

      vec_t val_vec;
      val_vec.cast_load(input_tensor + src_row * row_stride + d);

      t factor = 1.0;
      if (factors != nullptr) {
        factor = factors[token_major_idx];
      }

#pragma unroll
      for (int k = 0; k < vec_size; ++k) {
        sum_vec[k] += factor * val_vec[k];
      }
    }
    sum_vec.cast_store(output_tensor + i * row_stride + d);
  }

  //  remainder part
  int remainder_start = (row_stride / vec_size) * vec_size;
  for (int d = remainder_start + thread_idx; d < row_stride; d += stride) {
    t sum_val = 0.0;
    for (int j = 0; j < topk; ++j) {
      int token_major_idx = i * topk + j;
      int src_row = permutation[token_major_idx];
      t val = input_tensor[src_row * row_stride + d];

      t factor = 1.0;
      if (factors != nullptr) {
        factor = factors[token_major_idx];
      }
      sum_val += factor * val;
    }
    output_tensor[i * row_stride + d] = sum_val;
  }
}

void get_apply_shuffle_mul_sum_caller(
    const torch::Tensor& input_tensor,                // [m * topk, row_stride], bf16/f16
    torch::Tensor& output_tensor,                     // [m, row_stride], bf16/f16
    const torch::Tensor& permutation,                 // [m * topk], int32
    const std::optional<torch::Tensor>& factors_opt)  // optional [m * topk], bf16/f16
{
  TORCH_CHECK(input_tensor.dim() == 2, "input_tensor must be 2D [m * topk, row_stride]");
  TORCH_CHECK(output_tensor.dim() == 2, "output_tensor must be 2D [m, row_stride]");
  TORCH_CHECK(permutation.dim() == 1, "permutation must be 1D [m * topk]");

  int m = output_tensor.size(0);
  int topk = int(permutation.size(0) / m);
  int row_stride = output_tensor.size(1);

  TORCH_CHECK(permutation.size(0) == m * topk, "permutation size must match m * topk");

  auto scalar_type = output_tensor.scalar_type();
  uint32_t vec_size = 16 / sizeof(scalar_type);
  auto blockDim = std::min(row_stride / vec_size, 1024U);
  dim3 block(blockDim);

  dim3 grid(m);  // blockIdx.x = j, blockIdx.y = i
  auto stream = at::cuda::getCurrentCUDAStream(input_tensor.device().index());

  const int32_t* perm_ptr = permutation.data_ptr<int32_t>();

  void* factors_ptr = nullptr;
  if (factors_opt.has_value()) {
    TORCH_CHECK(factors_opt->dtype() == output_tensor.dtype(), "Factors must match output dtype");
    TORCH_CHECK(factors_opt->numel() == m * topk, "Factors must have shape [m * topk]");
    factors_ptr = factors_opt->data_ptr();
  }

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FLOAT_FP16(output_tensor.scalar_type(), scalar_t, [&] {
    apply_shuffle_mul_sum_kernel<scalar_t><<<grid, block, 0, stream>>>(
        static_cast<const scalar_t*>(input_tensor.data_ptr()),
        static_cast<scalar_t*>(output_tensor.data_ptr()),
        perm_ptr,
        m,
        topk,
        row_stride,
        static_cast<const scalar_t*>(factors_ptr));
    return true;
  });
}

/**
 * @brief Applies a permutation-based shuffle, element-wise multiplication, and reduction over the second dimension.
 *
 * This function performs the equivalent of the following PyTorch expression:
 *
 *     (c2[c_map].view(m, topk, k) * topk_weights.view(m, topk, 1).to(out_dtype)).sum(dim=1)
 *
 * Specifically:
 * - `input` is shuffled using the `permutation` tensor.
 * - The shuffled tensor is reshaped and multiplied element-wise with `factors` (e.g., top-k weights).
 * - The result is summed along dimension 1 (the top-k dimension), and stored in `output`.
 *
 * @param input        Input tensor of shape (m * topk, k), representing c2.
 * @param output       Output tensor of shape (m, k), where the final reduced results are stored.
 * @param permutation  Index tensor (e.g., c_map) that maps positions in `input` to shuffled layout.
 * @param factors      Optional scaling factors (e.g., top-k weights), shape (m * topk) or (m, topk).
 */
void apply_shuffle_mul_sum(
    const torch::Tensor& input,
    torch::Tensor& output,
    const torch::Tensor& permutation,
    const std::optional<torch::Tensor>& factors) {
  DEBUG_TRACE_PARAMS(input, output, permutation, factors);
  DEBUG_DUMP_PARAMS(input, output, permutation, factors);
  get_apply_shuffle_mul_sum_caller(input, output, permutation, factors);
}
