
#include <cub/cub.cuh>

#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>


#include "../cuda_compat.h"
#include "../dispatch_utils.h"
#include "core/math.hpp"
#include "../quantization/vectorization.cuh"
#include "../torch_utils.h"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

#include <cstdlib>

#include <cmath>

#define CEILDIV(x, y) (((x) + (y) - 1) / (y))



namespace vllm {
namespace moe {

namespace batched_moe_align_block_size {

// Note num_threads needs to be 1024 for BlockScan Reduction in the kernel.
static constexpr int32_t num_threads = 1024;
static constexpr int32_t num_blocks = 1;
template <bool cooperative_writes>
__global__ void batched_moe_align_block_size_kernel(
    int32_t const num_batches, int32_t const max_tokens_per_batch,
    int32_t const block_size, int32_t const* __restrict__ batch_num_tokens,
    int32_t* __restrict__ sorted_ids, int32_t* __restrict__ block_ids,
    int32_t* __restrict__ num_tokens_post_pad) {
  size_t const stride = blockDim.x * gridDim.x;
  int32_t const num_blocks_per_batch =
      CEILDIV(max_tokens_per_batch, block_size);
  size_t const sorted_ids_size =
      static_cast<size_t>(num_blocks_per_batch) * num_batches * block_size;
  size_t const block_ids_size = sorted_ids_size / block_size;
  int32_t const SENTINEL =
      num_batches * max_tokens_per_batch;  // To denote invalid entries.
  // Intialize sorted_ids
  for (size_t i = threadIdx.x; i < sorted_ids_size; i += stride) {
    sorted_ids[i] = SENTINEL;
  }
  // Intialize expert_ids with -1
  for (size_t i = threadIdx.x; i < block_ids_size; i += stride) {
    block_ids[i] = -1;
  }

  int32_t b_num_tokens = 0;
  if (threadIdx.x < num_batches) {
    b_num_tokens = batch_num_tokens[threadIdx.x];
  }
  int32_t const ceil_b_num_tokens =
      CEILDIV(b_num_tokens, block_size) * block_size;

  // Compute prefix sum over token counts per expert
  using BlockScan = cub::BlockScan<int32_t, 1024>;
  __shared__ typename BlockScan::TempStorage temp_storage;
  int cumsum_val;
  BlockScan(temp_storage).ExclusiveSum(ceil_b_num_tokens, cumsum_val);
  __syncthreads();

  if (threadIdx.x == num_batches - 1) {
    *num_tokens_post_pad = cumsum_val + ceil_b_num_tokens;
  }

  if constexpr (cooperative_writes) {
    __shared__ int32_t batch_cumsum[num_threads];
    __shared__ int32_t valid_tokens[num_threads];
    __shared__ int32_t batch_num_blocks[num_threads];
    if (threadIdx.x < num_batches) {
      batch_cumsum[threadIdx.x] = cumsum_val;
      valid_tokens[threadIdx.x] = b_num_tokens;
      batch_num_blocks[threadIdx.x] = ceil_b_num_tokens / block_size;
    }
    __syncthreads();

    int32_t const max_num_groups = blockDim.x / WARP_SIZE;
    int32_t num_groups = 1;
    while (num_groups < num_batches && num_groups < max_num_groups) {
      num_groups *= 2;
    }
    int32_t const threads_per_batch = blockDim.x / num_groups;
    int32_t const group_id = threadIdx.x / threads_per_batch;
    int32_t const group_offset = threadIdx.x % threads_per_batch;

    // Assign at least one warp to each batch when possible.
    for (int32_t batch_id = group_id; batch_id < num_batches;
         batch_id += num_groups) {
      size_t const batch_offset =
          static_cast<size_t>(batch_id) * max_tokens_per_batch;
      size_t const cumsum = batch_cumsum[batch_id];
      for (size_t i = group_offset; i < valid_tokens[batch_id];
           i += threads_per_batch) {
        sorted_ids[cumsum + i] = static_cast<int32_t>(batch_offset + i);
      }

      size_t const block_start = cumsum / block_size;
      for (size_t i = group_offset; i < batch_num_blocks[batch_id];
           i += threads_per_batch) {
        block_ids[block_start + i] = batch_id;
      }
    }
  } else if (threadIdx.x < num_batches) {
    size_t const batch_id = threadIdx.x;
    size_t const batch_offset = batch_id * max_tokens_per_batch;
    for (size_t i = 0; i < b_num_tokens; ++i) {
      sorted_ids[cumsum_val + i] = static_cast<int32_t>(batch_offset + i);
    }

    size_t const block_start = cumsum_val / block_size;
    for (size_t i = 0; i < ceil_b_num_tokens / block_size; ++i) {
      block_ids[block_start + i] = batch_id;
    }
  }
}
}  // namespace batched_moe_align_block_size

// Value-level expert lookup (range check + optional expert_map), shared by
// the index-based helper and the int4-vectorized counting loops, which hold
// the loaded value instead of the index.
__device__ __forceinline__ int map_local_expert_id(
    int expert_id, int32_t* __restrict__ expert_map, int32_t num_experts,
    bool has_expert_map) {
  if (expert_id >= num_experts || expert_id < 0) {
    return -1;
  }
  if (has_expert_map) {
    expert_id = expert_map[expert_id];
  }
  return expert_id;
}

template <typename scalar_t>
__device__ __forceinline__ int get_local_expert_id(
    size_t idx, const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_map, int32_t num_experts,
    bool has_expert_map) {
  return map_local_expert_id((int)topk_ids[idx], expert_map, num_experts,
                             has_expert_map);
}

template <typename scalar_t>
__device__ void _moe_align_block_size(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t* __restrict__ expert_map, int32_t num_experts,
    int32_t padded_num_experts, int32_t experts_per_warp, int32_t block_size,
    size_t numel, int32_t* __restrict__ cumsum, int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks, int32_t model_offset, int32_t inactive_expert_id,
    int32_t topk_num, int32_t* token_mask, bool has_expert_map) {
  extern __shared__ int32_t shared_counts[];

  // Compute input buffer offsets. Typically these will all be 0, except when
  // using Multi LoRA.
  int sorted_token_ids_offset = max_num_tokens_padded * model_offset;
  int expert_ids_offset = max_num_m_blocks * model_offset;
  int cumsum_offset = (num_experts + 1) * model_offset;

  // Use separate threadblocks to fill sorted_token_ids.
  // This is safe since the current kernel does not use sorted_token_ids.
  if (blockIdx.x % 2) {
    // Initialize sorted_token_ids with numel
    for (size_t it = threadIdx.x; it < max_num_tokens_padded;
         it += blockDim.x) {
      sorted_token_ids[sorted_token_ids_offset + it] = numel;
    }
    return;
  }

  const int warp_id = threadIdx.x / WARP_SIZE;
  const int my_expert_start = warp_id * experts_per_warp;

  for (int i = 0; i < experts_per_warp; ++i) {
    if (my_expert_start + i < padded_num_experts) {
      shared_counts[warp_id * experts_per_warp + i] = 0;
    }
  }

  __syncthreads();

  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;

  // int4 counting loads (quarter the load instructions, same atomics);
  // nvec collapses to 0 for non-4-byte dtypes or a 16B-unaligned base, so
  // the scalar loop below alone covers those and the numel % 4 tail.
  const size_t nvec =
      (sizeof(scalar_t) == 4 &&
       (reinterpret_cast<uintptr_t>(topk_ids) & 15) == 0)
          ? numel >> 2
          : 0;
  if constexpr (sizeof(scalar_t) == 4) {
    const int4* __restrict__ vec = reinterpret_cast<const int4*>(topk_ids);
    for (size_t vi = tid; vi < nvec; vi += stride) {
      const int4 q = vec[vi];
      const int32_t ids[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int expert_id =
            map_local_expert_id(ids[j], expert_map, num_experts,
                                has_expert_map);
        if (expert_id != -1) {
          const size_t i = (vi << 2) + j;
          const int warp_idx = expert_id / experts_per_warp;
          const int expert_offset = expert_id % experts_per_warp;
          const int mask =
              token_mask == nullptr ? 1 : token_mask[i / topk_num];
          atomicAdd(&shared_counts[warp_idx * experts_per_warp + expert_offset],
                    mask);
        }
      }
    }
  }
  for (size_t i = (nvec << 2) + tid; i < numel; i += stride) {
    if (int expert_id = get_local_expert_id(i, topk_ids, expert_map,
                                            num_experts, has_expert_map);
        expert_id != -1) {
      int warp_idx = expert_id / experts_per_warp;
      int expert_offset = expert_id % experts_per_warp;
      int mask = token_mask == nullptr ? 1 : token_mask[i / topk_num];
      atomicAdd(&shared_counts[warp_idx * experts_per_warp + expert_offset],
                mask);
    }
  }

  __syncthreads();

  // Compute prefix sum over token counts per expert
  using BlockScan = cub::BlockScan<int32_t, 1024>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  int expert_count = 0;
  int expert_id = threadIdx.x;
  if (expert_id < num_experts) {
    int warp_idx = expert_id / experts_per_warp;
    int expert_offset = expert_id % experts_per_warp;
    expert_count = shared_counts[warp_idx * experts_per_warp + expert_offset];
    expert_count = CEILDIV(expert_count, block_size) * block_size;
  }

  int cumsum_val;
  BlockScan(temp_storage).ExclusiveSum(expert_count, cumsum_val);
  if (expert_id <= num_experts) {
    cumsum[cumsum_offset + expert_id] = cumsum_val;
  }

  if (expert_id == num_experts) {
    total_tokens_post_pad[model_offset] = cumsum_val;
  }

  __syncthreads();

  if (threadIdx.x < num_experts) {
    for (int i = cumsum[cumsum_offset + threadIdx.x];
         i < cumsum[cumsum_offset + threadIdx.x + 1]; i += block_size) {
      expert_ids[expert_ids_offset + i / block_size] = threadIdx.x;
    }
  }

  // Fill remaining expert_ids with 0
  const size_t fill_start_idx =
      cumsum[cumsum_offset + num_experts] / block_size + threadIdx.x;
  for (size_t i = fill_start_idx; i < max_num_m_blocks; i += blockDim.x) {
    expert_ids[expert_ids_offset + i] = inactive_expert_id;
  }
}

template <typename scalar_t, int32_t fill_threads>
__device__ void _moe_align_block_size_small_batch_expert(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t* __restrict__ expert_map, int32_t num_experts, int32_t block_size,
    size_t numel, int32_t max_num_tokens_padded, int32_t max_num_m_blocks,
    int32_t inactive_expert_id, int32_t model_offset, int32_t topk_num,
    int32_t* token_mask, bool has_expert_map, int32_t* scatter_idx = nullptr) {
  // Compute input buffer offsets. Typically these will all be 0, except when
  // using Multi LoRA.
  int sorted_token_ids_offset = max_num_tokens_padded * model_offset;
  int expert_ids_offset = max_num_m_blocks * model_offset;

  // Use an additional group of threads to fill sorted_token_ids.
  // Since the current kernel will use sorted_token_ids afterward,
  // we fill sorted_token_ids within the same threadblock to make
  // synchronization easier.
  if (threadIdx.x < fill_threads) {
    // Initialize sorted_token_ids with numel
    for (size_t it = threadIdx.x; it < max_num_tokens_padded;
         it += fill_threads) {
      sorted_token_ids[sorted_token_ids_offset + it] = numel;
    }
    // Three __syncthreads() corresponding to the other threads
    __syncthreads();
    __syncthreads();
    __syncthreads();
    return;
  }

  const size_t tid = threadIdx.x - fill_threads;
  const size_t stride = blockDim.x - fill_threads;

  extern __shared__ int32_t shared_mem[];
  int32_t* cumsum = shared_mem;
  int32_t* tokens_cnts = (int32_t*)(shared_mem + num_experts + 1);

  for (int i = 0; i < num_experts; ++i) {
    tokens_cnts[(tid + 1) * num_experts + i] = 0;
  }

  for (size_t i = tid; i < numel; i += stride) {
    if (int expert_id = get_local_expert_id(i, topk_ids, expert_map,
                                            num_experts, has_expert_map);
        expert_id != -1) {
      int mask = token_mask == nullptr ? 1 : token_mask[i / topk_num];
      tokens_cnts[(tid + 1) * num_experts + expert_id] += mask;
    }
  }

  __syncthreads();

  if (tid < num_experts) {
    tokens_cnts[tid] = 0;
    for (int i = 1; i <= stride; ++i) {
      tokens_cnts[i * num_experts + tid] +=
          tokens_cnts[(i - 1) * num_experts + tid];
    }
  }

  __syncthreads();

  if (tid == 0) {
    cumsum[0] = 0;
    for (int i = 1; i <= num_experts; ++i) {
      cumsum[i] =
          cumsum[i - 1] +
          CEILDIV(tokens_cnts[stride * num_experts + i - 1], block_size) *
              block_size;
    }
    total_tokens_post_pad[model_offset] =
        static_cast<int32_t>(cumsum[num_experts]);
  }

  __syncthreads();

  if (tid < num_experts) {
    for (int i = cumsum[tid]; i < cumsum[tid + 1]; i += block_size) {
      expert_ids[expert_ids_offset + i / block_size] = tid;
    }
  }

  // Fill remaining expert_ids with 0
  const size_t fill_start_idx = cumsum[num_experts] / block_size + tid;
  for (size_t i = fill_start_idx; i < max_num_m_blocks; i += stride) {
    expert_ids[expert_ids_offset + i] = inactive_expert_id;
  }

  for (size_t i = tid; i < numel; i += stride) {
    int expert_id = get_local_expert_id(i, topk_ids, expert_map, num_experts,
                                        has_expert_map);
    bool valid =
        expert_id != -1 && (token_mask == nullptr || token_mask[i / topk_num]);
    if (scatter_idx != nullptr) {
      scatter_idx[i] = valid ? static_cast<int32_t>(i) : -1;
    }
    if (expert_id != -1) {
      int32_t rank_post_pad =
          tokens_cnts[tid * num_experts + expert_id] + cumsum[expert_id];

      if (token_mask == nullptr || token_mask[i / topk_num]) {
        sorted_token_ids[sorted_token_ids_offset + rank_post_pad] = i;
        ++tokens_cnts[tid * num_experts + expert_id];
      }
    }
  }
}

template <typename scalar_t>
__device__ void _count_and_sort_expert_tokens(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ cumsum_buffer,
    int32_t* __restrict__ expert_map, size_t numel, int32_t num_experts,
    int32_t max_num_tokens_padded, int32_t* __restrict__ token_mask,
    int32_t model_offset, int32_t topk_num, bool has_expert_map,
    int32_t* scatter_idx = nullptr) {
  const size_t tid = blockIdx.y * blockDim.x + threadIdx.x;
  const size_t stride = blockDim.x * gridDim.y;

  // int4 loads for the element stream (the atomic and the scattered store
  // stay per-element); nvec == 0 falls back to the scalar loop alone, which
  // also covers the numel % 4 tail and unaligned bases.
  const size_t nvec =
      (sizeof(scalar_t) == 4 &&
       (reinterpret_cast<uintptr_t>(topk_ids) & 15) == 0)
          ? numel >> 2
          : 0;
  if constexpr (sizeof(scalar_t) == 4) {
    const int4* __restrict__ vec = reinterpret_cast<const int4*>(topk_ids);
    for (size_t vi = tid; vi < nvec; vi += stride) {
      const int4 q = vec[vi];
      const int32_t ids[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const size_t i = (vi << 2) + j;
        const int expert_id =
            map_local_expert_id(ids[j], expert_map, num_experts,
                                has_expert_map);
        const bool valid =
            expert_id != -1 &&
            (token_mask == nullptr || token_mask[i / topk_num]);
        if (scatter_idx != nullptr) {
          scatter_idx[i] = valid ? static_cast<int32_t>(i) : -1;
        }
        if (valid) {
          int32_t rank_post_pad = atomicAdd(
              &cumsum_buffer[(model_offset * (num_experts + 1)) + expert_id],
              1);
          sorted_token_ids[max_num_tokens_padded * model_offset +
                           rank_post_pad] = i;
        }
      }
    }
  }
  for (size_t i = (nvec << 2) + tid; i < numel; i += stride) {
    int expert_id = get_local_expert_id(i, topk_ids, expert_map, num_experts,
                                        has_expert_map);
    bool valid =
        expert_id != -1 && (token_mask == nullptr || token_mask[i / topk_num]);
    if (scatter_idx != nullptr) {
      scatter_idx[i] = valid ? static_cast<int32_t>(i) : -1;
    }
    if (expert_id != -1) {
      if (token_mask == nullptr || token_mask[i / topk_num]) {
        int32_t rank_post_pad = atomicAdd(
            &cumsum_buffer[(model_offset * (num_experts + 1)) + expert_id], 1);
        sorted_token_ids[max_num_tokens_padded * model_offset + rank_post_pad] =
            i;
      }
    }
  }
}

// Wide path, kernel 1 of 3: fused counting + sentinel fill. Count blocks
// build a shared-memory histogram over their share of topk_ids, save it to
// block_counts and merge into the global counts (one atomicAdd per
// block x expert); the remaining blocks sentinel-fill sorted_token_ids.
template <typename scalar_t, int VPT>
__global__ void moe_align_block_size_count_fill_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ global_counts,
    int32_t* __restrict__ block_counts,
    int32_t* __restrict__ expert_map, int32_t num_experts, size_t numel,
    int32_t max_num_tokens_padded, size_t num_count_blocks,
    bool has_expert_map) {
  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;

  if (blockIdx.x >= num_count_blocks) {
    const size_t gsize = (gridDim.x - num_count_blocks) * stride;
    const size_t g = (blockIdx.x - num_count_blocks) * stride + tid;
    const size_t num_vec = max_num_tokens_padded / 4;
    int4 vec;
    vec.x = vec.y = vec.z = vec.w = numel;
    int4* __restrict__ out_vec = reinterpret_cast<int4*>(sorted_token_ids);
    for (size_t i = g; i < num_vec; i += gsize) {
      out_vec[i] = vec;
    }
    // Scalar tail: at most 3 elements, a couple of threads cover it.
    for (size_t i = num_vec * 4 + g; i < max_num_tokens_padded; i += gsize) {
      sorted_token_ids[i] = numel;
    }
    return;
  }

  extern __shared__ int32_t sh_counts[];
  for (int32_t e = tid; e < num_experts; e += stride) {
    sh_counts[e] = 0;
  }
  __syncthreads();

  const size_t gsize = num_count_blocks * stride;
  if constexpr (VPT == 4) {
    // batch of 4 loads held in registers so the DRAM latency overlaps
    // before the histogram atomics consume them
    for (size_t i = blockIdx.x * stride + tid; i < numel; i += 4 * gsize) {
      scalar_t vals[4];
      const bool valid[4] = {i < numel, i + gsize < numel,
                          i + 2 * gsize < numel, i + 3 * gsize < numel};
      if (valid[0]) vals[0] = topk_ids[i];
      if (valid[1]) vals[1] = topk_ids[i + gsize];
      if (valid[2]) vals[2] = topk_ids[i + 2 * gsize];
      if (valid[3]) vals[3] = topk_ids[i + 3 * gsize];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (!valid[k]) continue;
        int expert_id = map_local_expert_id((int)vals[k], expert_map,
                                            num_experts, has_expert_map);
        if (expert_id != -1) {
          atomicAdd(&sh_counts[expert_id], 1);
        }
      }
    }
  } else {
    for (size_t i = blockIdx.x * stride + tid; i < numel; i += gsize) {
      if (int expert_id = get_local_expert_id(i, topk_ids, expert_map,
                                              num_experts, has_expert_map);
          expert_id != -1) {
        atomicAdd(&sh_counts[expert_id], 1);
      }
    }
  }
  __syncthreads();

  for (int32_t e = tid; e < num_experts; e += stride) {
    int32_t c = sh_counts[e];
    block_counts[blockIdx.x * num_experts + e] = c;
    if (c) atomicAdd(&global_counts[e], c);
  }
}

// Wide path, kernel 2 of 3: one block; pads the global counts to block_size
// multiples and exclusive-scans them into cumsum. Also seeds the write
// cursors (segment starts) — cumsum stays pristine for the scatter's tile
// binary search, reservations only mutate the cursors.
__global__ void moe_align_block_size_scan_kernel(
    const int32_t* __restrict__ global_counts,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ total_tokens_post_pad, int32_t num_experts,
    int32_t block_size, int32_t* __restrict__ cumsum) {
  using BlockScan = cub::BlockScan<int32_t, 1024>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  const int32_t expert_id = threadIdx.x;
  int32_t expert_count = 0;
  if (expert_id < num_experts) {
    expert_count =
        CEILDIV(global_counts[expert_id], block_size) * block_size;
  }

  int32_t cumsum_val;
  BlockScan(temp_storage).ExclusiveSum(expert_count, cumsum_val);
  if (expert_id <= num_experts) {
    cumsum[expert_id] = cumsum_val;
  }
  if (expert_id < num_experts) {
    cursor[expert_id] = cumsum_val;
  }
  if (expert_id == num_experts) {
    *total_tokens_post_pad = cumsum_val;
  }
}

// In-place exclusive scan of arr[0..n) over the whole block (any blockDim,
// multiple rounds carried). Used by the scatter kernel to lay out its
// per-expert staging regions from the saved histogram row.
__device__ __forceinline__ void block_excl_scan(int32_t* arr, int32_t n) {
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t nwarps = blockDim.x >> 5;
  __shared__ int32_t warp_sums[33];
  __shared__ int32_t carry_sh;
  if (tid == 0) carry_sh = 0;
  __syncthreads();
  for (int32_t base = 0; base < n; base += blockDim.x) {
    const int32_t idx = base + tid;
    const int32_t orig = (idx < n) ? arr[idx] : 0;
    int32_t v = orig;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int32_t t = __shfl_up_sync(0xffffffffu, v, off);
      if (lane >= off) v += t;
    }
    if (lane == 31) warp_sums[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
      int32_t acc = 0;
      for (int32_t w = 0; w < nwarps; ++w) {
        int32_t s = warp_sums[w];
        warp_sums[w] = acc;
        acc += s;
      }
      warp_sums[32] = acc;
    }
    __syncthreads();
    if (idx < n) {
      arr[idx] = v - orig + warp_sums[tid >> 5] + carry_sh;
    }
    __syncthreads();
    if (tid == 0) carry_sh += warp_sums[32];
    __syncthreads();
  }
}

// Wide path, kernel 3 of 3: block-aggregated scatter + wide expert_ids
// fill. Each block reserves its slice of every expert segment with one
// global atomic (via its saved histogram row). Two write modes, chosen by
// the host: direct scatter (one rank atomic + one global store per
// element) or staged coalescing (elements staged into per-expert shared
// runs, then flushed as warp-coalesced copies). Staging pays off only
// the pristine cumsum for their owning expert.
template <typename scalar_t, int VPT>
__global__ void moe_align_block_size_scatter_block_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ cursor,
    const int32_t* __restrict__ block_counts,
    int32_t* __restrict__ expert_map, int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ cumsum, size_t numel, int32_t num_experts,
    int32_t block_size, int32_t max_num_m_blocks, size_t num_count_blocks,
    bool has_expert_map, bool use_staging,
    int32_t* scatter_idx = nullptr) {
  extern __shared__ int32_t sh[];
  const int32_t tid = threadIdx.x;
  const int32_t stride = blockDim.x;
  const int32_t total_rows = cumsum[num_experts];
  const int32_t grid_threads = gridDim.x * stride;
  int32_t* local_base = sh;               // [E] block's start rank/expert
  int32_t* off_run = sh + num_experts;    // [E] running rank or stage off
  int32_t* stage = sh + 2 * num_experts;  // [2*stride] staged element ids

  for (int32_t tile = blockIdx.x * stride + tid;
       tile < max_num_m_blocks; tile += grid_threads) {
    int32_t row = tile * block_size;
    if (row < total_rows) {
      int32_t lo = 0, hi = num_experts - 1;
      while (lo < hi) {
        int32_t mid = (lo + hi + 1) >> 1;
        if (cumsum[mid] <= row) {
          lo = mid;
        } else {
          hi = mid - 1;
        }
      }
      expert_ids[tile] = lo;
    } else {
      expert_ids[tile] = -1;
    }
  }

  // reserve the block's run for each expert
  for (int32_t g = tid; g < num_experts; g += stride) {
    int32_t c = block_counts[blockIdx.x * num_experts + g];
    local_base[g] = c ? atomicAdd(&cursor[g], c) : 0;
    if (use_staging) {
      off_run[g] = c;
    }
  }
  __syncthreads();

  const size_t gsize = num_count_blocks * stride;
  if (use_staging) {
    block_excl_scan(off_run, num_experts);
    __syncthreads();
    if constexpr (VPT == 4) {
      // staging: same element ownership as the counting pass, so the
      // staged total is exactly sum(c) <= 4*stride; loads are batched into
      // registers so the DRAM latency overlaps before the ranking atomics
      for (size_t i = blockIdx.x * stride + tid; i < numel; i += 4 * gsize) {
        scalar_t vals[4];
        const bool valid[4] = {i < numel, i + gsize < numel,
                            i + 2 * gsize < numel, i + 3 * gsize < numel};
        if (valid[0]) vals[0] = topk_ids[i];
        if (valid[1]) vals[1] = topk_ids[i + gsize];
        if (valid[2]) vals[2] = topk_ids[i + 2 * gsize];
        if (valid[3]) vals[3] = topk_ids[i + 3 * gsize];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (!valid[k]) continue;
          const size_t idx = i + (size_t)k * gsize;
          int expert_id = map_local_expert_id((int)vals[k], expert_map,
                                              num_experts, has_expert_map);
          if (scatter_idx != nullptr) {
            scatter_idx[idx] = expert_id != -1 ? (int32_t)idx : -1;
          }
          if (expert_id != -1) {
            int32_t slot = atomicAdd(&off_run[expert_id], 1);
            stage[slot] = (int32_t)idx;
          }
        }
      }
    } else {
      // staging: same element ownership as the counting pass, so the staged
      // total is exactly sum(c) <= 2*stride
      for (size_t i = blockIdx.x * stride + tid; i < numel; i += gsize) {
        int expert_id = get_local_expert_id(i, topk_ids, expert_map,
                                            num_experts, has_expert_map);
        if (scatter_idx != nullptr) {
          scatter_idx[i] = expert_id != -1 ? (int32_t)i : -1;
        }
        if (expert_id != -1) {
          int32_t slot = atomicAdd(&off_run[expert_id], 1);
          stage[slot] = (int32_t)i;
        }
      }
    }
    __syncthreads();
    // flush: one warp per expert run, lanes write consecutive addresses
    const int32_t nwarps = stride >> 5;
    for (int32_t g = tid >> 5; g < num_experts; g += nwarps) {
      const int32_t lane = tid & 31;
      const int32_t c = block_counts[blockIdx.x * num_experts + g];
      if (c == 0) continue;
      const int32_t base = local_base[g];
      const int32_t off = off_run[g] - c;
      for (int32_t j = lane; j < c; j += 32) {
        sorted_token_ids[base + j] = stage[off + j];
      }
    }
  } else {
    for (size_t i = blockIdx.x * stride + tid; i < numel; i += gsize) {
      int expert_id = get_local_expert_id(i, topk_ids, expert_map,
                                          num_experts, has_expert_map);
      if (scatter_idx != nullptr) {
        scatter_idx[i] = expert_id != -1 ? (int32_t)i : -1;
      }
      if (expert_id != -1) {
        int32_t rank = atomicAdd(&local_base[expert_id], 1);
        sorted_token_ids[rank] = i;
      }
    }
  }
}

template <typename scalar_t>
__global__ void moe_align_block_size_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t* __restrict__ expert_map, int32_t num_experts,
    int32_t padded_num_experts, int32_t experts_per_warp, int32_t block_size,
    size_t numel, int32_t* __restrict__ cumsum, int32_t max_num_tokens_padded,
    int32_t topk_num, bool has_expert_map) {
  _moe_align_block_size(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, expert_map,
      num_experts, padded_num_experts, experts_per_warp, block_size, numel,
      cumsum, max_num_tokens_padded, CEILDIV(max_num_tokens_padded, block_size),
      0, -1, topk_num, nullptr, has_expert_map);
}

template <typename scalar_t>
__global__ void count_and_sort_expert_tokens_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ cumsum_buffer,
    int32_t* __restrict__ expert_map, size_t numel, int32_t num_experts,
    int32_t max_num_tokens_padded, int32_t topk_num, bool has_expert_map, int32_t* scatter_idx) {
  _count_and_sort_expert_tokens(
      topk_ids, sorted_token_ids, cumsum_buffer, expert_map, numel, num_experts,
      max_num_tokens_padded, nullptr, 0, topk_num, has_expert_map, scatter_idx);
}

// Reduce the topk expert outputs per token (summed in fp32). The output is
// dense [num_tokens, d]; the input is addressed by its strides so non-
// contiguous inputs work without a copy. A 16B-vectorized path is used when
// the hidden dim is contiguous (innermost stride 1) and aligned; otherwise a
// scalar kernel reads via arbitrary strides. topk is a compile-time constant
// for common values and runtime otherwise.

// Elements per 16-byte vector (8 for bf16/fp16, 4 for fp32).
template <typename scalar_t>
constexpr int MOE_SUM_VEC = 16 / sizeof(scalar_t);

template <typename idx_t>
__device__ __forceinline__ bool moe_sum_pad_aware_skip(
    const idx_t* __restrict__ topk_ids, const int32_t* __restrict__ expert_map,
    int64_t idx) {
  int64_t expert_id = static_cast<int64_t>(topk_ids[idx]);
  if (expert_id < 0) return true;
  if (expert_map != nullptr && expert_map[expert_id] < 0) return true;
  return false;
}

template<typename scalar_t, typename idx_t, int TOPK, bool PAD_AWARE>
__global__ void moe_sum_vec_small_token_kernel(
  scalar_t* __restrict__ out,          // [num_tokens, d], contiguous
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d], d contiguous
    const int64_t num_tokens, const int d, const int64_t stride_token,
    const int64_t stride_topk, const idx_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map, const int64_t stride_tk_token,
    const int64_t stride_tk_k) {
      using vec_t = vllm::vec_n_t<scalar_t, MOE_SUM_VEC<scalar_t>>;  // 16-byte pack
      const int token = blockIdx.x;
      constexpr int VEC = MOE_SUM_VEC<scalar_t>;
      int stride = blockDim.x * VEC;
      const scalar_t* ptr_block_input = input + token * stride_token;
      scalar_t* ptr_output = out + token * d;
      for(int i = threadIdx.x * VEC; i < d; i += stride) {
          const scalar_t* in_tok = ptr_block_input + i;
          const idx_t* tk_tok = nullptr;
          if constexpr (PAD_AWARE) {
            tk_tok = topk_ids + token * stride_tk_token;
          }
          float acc[VEC];
          #pragma unroll
          for (int j = 0; j < VEC; ++j) acc[j] = 0.f;
          #pragma unroll
          for (int k = 0; k < TOPK; ++k) {
            if constexpr (PAD_AWARE) {
              if (moe_sum_pad_aware_skip(tk_tok, expert_map, k * stride_tk_k)) {
                continue;
              }
            }
            vec_t packed = *reinterpret_cast<const vec_t*>(in_tok + k * stride_topk);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) acc[j] += static_cast<float>(packed.val[j]);
          }

          vec_t outp;
          #pragma unroll
          for (int j = 0; j < VEC; ++j) outp.val[j] = static_cast<scalar_t>(acc[j]);
          
          *reinterpret_cast<vec_t*>(ptr_output + i) = outp;
      }
}

// Pad-aware vectorized path with one block per token.  The routing decision is
// shared by every hidden-dimension vector of a token, so compute it once per
// slot and reuse it across the block instead of reloading topk_ids and
// expert_map for every 16-byte input vector.
template <typename scalar_t, typename idx_t, int TOPK>
__global__ void moe_sum_vec_pad_aware_token_kernel(
    scalar_t* __restrict__ out,          // [num_tokens, d], contiguous
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d], d contiguous
    const int d, const int64_t stride_token, const int64_t stride_topk,
    const idx_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map, const int64_t stride_tk_token,
    const int64_t stride_tk_k) {
  using vec_t = vllm::vec_n_t<scalar_t, MOE_SUM_VEC<scalar_t>>;
  constexpr int VEC = MOE_SUM_VEC<scalar_t>;
  __shared__ int32_t slot_is_valid[TOPK];
  const int64_t token = blockIdx.x;

  if (threadIdx.x < TOPK) {
    const int64_t expert_id = static_cast<int64_t>(
        topk_ids[token * stride_tk_token + threadIdx.x * stride_tk_k]);
    slot_is_valid[threadIdx.x] =
        expert_id >= 0 &&
        (expert_map == nullptr || expert_map[expert_id] >= 0);
  }
  __syncthreads();

  const scalar_t* token_input = input + token * stride_token;
  scalar_t* token_output = out + token * d;
  const int64_t n_vec = d / VEC;
  for (int64_t v = threadIdx.x; v < n_vec; v += blockDim.x) {
    const scalar_t* vector_input = token_input + v * VEC;
    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;

#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (!slot_is_valid[k]) {
        continue;
      }
      const vec_t packed = *reinterpret_cast<const vec_t*>(
          vector_input + k * stride_topk);
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        acc[j] += static_cast<float>(packed.val[j]);
      }
    }

    vec_t output;
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      output.val[j] = static_cast<scalar_t>(acc[j]);
    }
    *reinterpret_cast<vec_t*>(token_output + v * VEC) = output;
  }
}

template <typename scalar_t, typename idx_t, int TOPK, bool PAD_AWARE>
__global__ void moe_sum_vec_kernel(
    scalar_t* __restrict__ out,          // [num_tokens, d], contiguous
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d], d contiguous
    const int64_t num_tokens, const int d, const int64_t stride_token,
    const int64_t stride_topk, const idx_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map, const int64_t stride_tk_token,
    const int64_t stride_tk_k) {
  using vec_t = vllm::vec_n_t<scalar_t, MOE_SUM_VEC<scalar_t>>;  // 16-byte pack
  constexpr int VEC = MOE_SUM_VEC<scalar_t>;
  const int64_t n_vec = d / VEC;
  const int64_t total = num_tokens * n_vec;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t token = i / n_vec;
    const int64_t v = i % n_vec;
    const scalar_t* in_tok = input + token * stride_token + v * VEC;
    const idx_t* tk_tok = nullptr;
    if constexpr (PAD_AWARE) {
      tk_tok = topk_ids + token * stride_tk_token;
    }

    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;

#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if constexpr (PAD_AWARE) {
        if (moe_sum_pad_aware_skip(tk_tok, expert_map, k * stride_tk_k)) {
          continue;
        }
      }
      vec_t packed = *reinterpret_cast<const vec_t*>(in_tok + k * stride_topk);
#pragma unroll
      for (int j = 0; j < VEC; ++j) acc[j] += static_cast<float>(packed.val[j]);
    }

    vec_t outp;
#pragma unroll
    for (int j = 0; j < VEC; ++j) outp.val[j] = static_cast<scalar_t>(acc[j]);
    *reinterpret_cast<vec_t*>(out + token * d + v * VEC) = outp;
  }
}


// Runtime-topk variant of the above.
// Runtime-topk variant of the above, for topk values outside the templated
// set.
template <typename scalar_t, typename idx_t, bool PAD_AWARE>
__global__ void moe_sum_vec_dynamic_kernel(
    scalar_t* __restrict__ out,          // [num_tokens, d], contiguous
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d], d contiguous
    const int64_t num_tokens, const int d, const int topk,
    const int64_t stride_token, const int64_t stride_topk,
    const idx_t* __restrict__ topk_ids, const int32_t* __restrict__ expert_map,
    const int64_t stride_tk_token, const int64_t stride_tk_k) {
  using vec_t = vllm::vec_n_t<scalar_t, MOE_SUM_VEC<scalar_t>>;
  constexpr int VEC = MOE_SUM_VEC<scalar_t>;
  const int64_t n_vec = d / VEC;
  const int64_t total = num_tokens * n_vec;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t token = i / n_vec;
    const int64_t v = i % n_vec;
    const scalar_t* in_tok = input + token * stride_token + v * VEC;
    const idx_t* tk_tok = nullptr;
    if constexpr (PAD_AWARE) {
      tk_tok = topk_ids + token * stride_tk_token;
    }

    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;

    for (int k = 0; k < topk; ++k) {
      if constexpr (PAD_AWARE) {
        if (moe_sum_pad_aware_skip(tk_tok, expert_map, k * stride_tk_k)) {
          continue;
        }
      }
      vec_t packed = *reinterpret_cast<const vec_t*>(in_tok + k * stride_topk);
#pragma unroll
      for (int j = 0; j < VEC; ++j) acc[j] += static_cast<float>(packed.val[j]);
    }

    vec_t outp;
#pragma unroll
    for (int j = 0; j < VEC; ++j) outp.val[j] = static_cast<scalar_t>(acc[j]);
    *reinterpret_cast<vec_t*>(out + token * d + v * VEC) = outp;
  }
}


// Stride-aware scalar fallback: handles unaligned/non-vectorizable hidden dims
// (including a non-contiguous hidden stride) via per-element strided reads.
template <typename scalar_t, typename idx_t, bool PAD_AWARE>
__global__ void moe_sum_scalar_kernel(
    scalar_t* __restrict__ out,          // [num_tokens, d], contiguous
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d]
    const int d, const int topk, const int64_t stride_token,
    const int64_t stride_topk, const int64_t stride_hidden,
    const idx_t* __restrict__ topk_ids, const int32_t* __restrict__ expert_map,
    const int64_t stride_tk_token, const int64_t stride_tk_k) {
  const int64_t token_idx = blockIdx.x;
  const scalar_t* in_tok = input + token_idx * stride_token;
  const idx_t* tk_tok = nullptr;
  if constexpr (PAD_AWARE) {
    tk_tok = topk_ids + token_idx * stride_tk_token;
  }
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    float x = 0.f;
    for (int k = 0; k < topk; ++k) {
      if constexpr (PAD_AWARE) {
        if (moe_sum_pad_aware_skip(tk_tok, expert_map, k * stride_tk_k)) {
          continue;
        }
      }
      x += static_cast<float>(
          VLLM_LDG(&in_tok[k * stride_topk + idx * stride_hidden]));
    }
    out[token_idx * d + idx] = static_cast<scalar_t>(x);
  }
}

template <typename scalar_t, int32_t fill_threads>
__global__ void moe_align_block_size_small_batch_expert_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t* __restrict__ expert_map, int32_t num_experts, int32_t block_size,
    size_t numel, int32_t max_num_tokens_padded, int32_t topk_num,
    bool has_expert_map, int32_t* scatter_idx) {
  _moe_align_block_size_small_batch_expert<scalar_t, fill_threads>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, expert_map,
      num_experts, block_size, numel, max_num_tokens_padded,
      CEILDIV(max_num_tokens_padded, block_size), -1, 0, topk_num, nullptr,
      has_expert_map, scatter_idx);
}

__device__ __forceinline__ int32_t ScanWarp(int32_t val) {
  int32_t lane = threadIdx.x & 31;
  int32_t tmp = __shfl_up_sync(0xffffffff, val, 1);
  if (lane >= 1) {
    val += tmp;
  }
  tmp = __shfl_up_sync(0xffffffff, val, 2);
  if (lane >= 2) {
    val += tmp;
  }
  tmp = __shfl_up_sync(0xffffffff, val, 4);
  if (lane >= 4) {
    val += tmp;
  }
  tmp = __shfl_up_sync(0xffffffff, val, 8);
  if (lane >= 8) {
    val += tmp;
  }
  tmp = __shfl_up_sync(0xffffffff, val, 16);
  if (lane >= 16) {
    val += tmp;
  }
  return val;
}

__device__ __forceinline__ int32_t ScanWarp2(int32_t val, int32_t mask = 8) {
  int32_t lane = threadIdx.x & 31;
  int32_t tmp = __shfl_up_sync(0xffffffff, val, 1, mask);
  if (lane >= 1) {
    val += tmp;
  }
  tmp = __shfl_up_sync(0xffffffff, val, 2, mask);
  if (lane >= 2) {
    val += tmp;
  }
  tmp = __shfl_up_sync(0xffffffff, val, 4, mask);
  if (lane >= 4) {
    val += tmp;
  }
  return val;
}


template<typename scalar_t, typename token_cnts_t, int32_t NUM_EXPS, int32_t BLOCK_DIM>
__global__ void moe_align_block_size_opt_128_expert_kernel(scalar_t* __restrict__ topk_ids,
                            int32_t* sorted_token_ids,
                            int32_t* expert_ids,
                            int32_t* total_tokens_post_pad,
                            int32_t* expert_map,
                            int32_t num_experts,
                            int32_t block_size, size_t numel,
                            int32_t max_num_tokens_padded,
                            bool has_expert_map, int32_t* scatter_idx) {
  __shared__ int32_t shared_counts[32][4];
  __shared__ int32_t cumsum[NUM_EXPS + 1];
  __shared__ int32_t blocksum[BLOCK_DIM / WARP_SIZE + 1];

  const size_t tokens_per_thread = CEILDIV(numel, BLOCK_DIM);
  const size_t start_idx = threadIdx.x * tokens_per_thread;
  static constexpr int32_t experts_per_warp = 4;

  const int32_t warp_id = threadIdx.x / 32;
  const int32_t lane_id = threadIdx.x % 32;
  const int32_t my_expert_start = warp_id * experts_per_warp;

  // Initialize sorted_token_ids with numel
  for (size_t it = threadIdx.x; it < max_num_tokens_padded; it += blockDim.x) {
    sorted_token_ids[it] = numel;
  }

  if (threadIdx.x < NUM_EXPS) {
    shared_counts[threadIdx.x / experts_per_warp][threadIdx.x % experts_per_warp] = 0;
    cumsum[0] = 0;
    blocksum[0] = 0;
  }
  __syncthreads();

  for (int32_t i = start_idx; i < numel && i < start_idx + tokens_per_thread; ++i) {
    int32_t expert_id = topk_ids[i];
    if(expert_id < 0 || expert_id >= num_experts){
      continue;
    }
    if(has_expert_map){
      expert_id = expert_map[expert_id];
      if(expert_id == -1) continue;
    }
    int32_t warp_idx = expert_id / experts_per_warp;
    int32_t expert_offset = expert_id % experts_per_warp;
    atomicAdd(&shared_counts[warp_idx][expert_offset], 1);
  }
  __syncthreads();

  int32_t val = 0;
  if (threadIdx.x < NUM_EXPS) {
    int32_t row = threadIdx.x / experts_per_warp;
    int32_t line = threadIdx.x % experts_per_warp;
    val = CEILDIV(shared_counts[row][line], block_size) * block_size;
    val = ScanWarp(val);
    if(lane_id == 31) {
      blocksum[warp_id + 1] = val;
    }
  }
  __syncthreads();

  if(threadIdx.x < BLOCK_DIM / WARP_SIZE) {
    int32_t res = blocksum[lane_id + 1];
    blocksum[lane_id + 1] = ScanWarp2(res, BLOCK_DIM / WARP_SIZE);
  }
  __syncthreads();

  if (threadIdx.x < NUM_EXPS) {
    val += blocksum[warp_id];
    cumsum[threadIdx.x + 1] = val;
  }
  __syncthreads();

  if (threadIdx.x < NUM_EXPS) {
    for (int32_t i = cumsum[threadIdx.x]; i < cumsum[threadIdx.x + 1]; i += block_size) {
      expert_ids[i / block_size] = threadIdx.x;
    }
    if (threadIdx.x == 0) {
      *total_tokens_post_pad = cumsum[NUM_EXPS];
    }
  }

  // Fill remaining expert_ids with -1, matching the other paths (0 is a
  // valid expert id and must not appear in the unused tail)
  const size_t fill_start_idx = cumsum[num_experts] / block_size + threadIdx.x;
  const size_t expert_ids_size = CEILDIV(max_num_tokens_padded, block_size);
  for (size_t i = fill_start_idx; i < expert_ids_size; i += blockDim.x) {
    expert_ids[i] = -1;
  }

  __syncthreads();

  for (int32_t i = start_idx; i < numel && i < start_idx + tokens_per_thread; ++i) {
    int32_t expert_id = topk_ids[i];
    bool valid = expert_id >= 0 && expert_id < num_experts;
    if (valid && has_expert_map) {
        expert_id = expert_map[expert_id];
        valid = expert_id >= 0 && expert_id < num_experts;
    }
    if (scatter_idx != nullptr) {
        scatter_idx[i] = valid ? i : -1;
    }
    if (!valid) {
        continue;
    }
    if (scatter_idx != nullptr) { scatter_idx[i] = i; }
    int32_t rank_post_pad = atomicAdd(&cumsum[expert_id], 1);
    sorted_token_ids[rank_post_pad] = i;
  }
}


template <typename scalar_t>
__global__ void moe_lora_align_block_size_kernel(
    scalar_t* __restrict__ topk_ids, int32_t* __restrict__ token_lora_mapping,
    int64_t block_size, int32_t* __restrict__ expert_map, int num_experts,
    int max_loras, size_t numel, int max_num_tokens_padded,
    int max_num_m_blocks, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids, int32_t topk_num,
    int32_t* total_tokens_post_pad, int32_t* adapter_enabled,
    int32_t* __restrict__ cumsum, int32_t experts_per_warp,
    int32_t padded_num_experts, int32_t* lora_ids,
    int32_t* __restrict__ token_mask, bool has_expert_map) {
  int lora_idx = blockIdx.x / 2;
  int lora_id = lora_ids[lora_idx];
  // Output buffers are indexed by lora_id (in [0, max_loras)). The grid
  // iterates one extra slot to accommodate the "-1" entry that
  // active_lora_ids may hold in position 0 for mixed base + LoRA batches;
  // guard against any other unexpected lora_id >= max_loras to avoid
  // out-of-bounds writes. This mirrors the `lora_id >= max_loras` guard in
  // the Triton _fused_moe_lora_kernel.
  if (lora_id == -1 || lora_id >= max_loras || adapter_enabled[lora_id] == 0) {
    return;
  }

  // Populate the token_mask based on the token-LoRA mapping
  int num_tokens = numel / topk_num;
  // Only the even counting block owns per-LoRA metadata. The odd block only
  // initializes sorted_token_ids and must not race the final count write.
  if (blockIdx.x % 2 == 0 && threadIdx.x == 0) {
    total_tokens_post_pad[lora_id] = 0;

    for (int i = 0; i < num_tokens; i++) {
      token_mask[(lora_id * num_tokens) + i] =
          (int)token_lora_mapping[i] == lora_id;
    }
  }

  __syncthreads();

  _moe_align_block_size(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, expert_map,
      num_experts, padded_num_experts, experts_per_warp, block_size, numel,
      cumsum, max_num_tokens_padded, max_num_m_blocks, lora_id, -1, topk_num,
      &token_mask[(lora_id * num_tokens)], has_expert_map);
}

template <typename scalar_t>
__global__ void lora_count_and_sort_expert_tokens_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ cumsum_buffer,
    int32_t* __restrict__ expert_map, size_t numel, int32_t num_experts,
    int32_t max_num_tokens_padded, int32_t topk_num, int32_t* token_mask,
    int32_t max_loras, int32_t* lora_ids, int32_t* adapter_enabled,
    bool has_expert_map) {
  int lora_idx = blockIdx.x;
  int lora_id = lora_ids[lora_idx];
  // Same guard rationale as moe_lora_align_block_size_kernel. Additionally
  // skip disabled adapter slots: moe_lora_align_block_size_kernel early-returns
  // for them and leaves token_mask[lora_id, :] uninitialized (token_mask is
  // allocated with torch::empty), so running the sort loop here would traverse
  // garbage mask bits and pollute this slot's rows of sorted_token_ids and
  // cumsum_buffer. Downstream consumers already skip disabled slots, so the
  // pollution is dormant today, but the check keeps behavior symmetric with
  // the other two align kernels and avoids O(numel) wasted work per disabled
  // slot. Short-circuit evaluation ensures adapter_enabled is only indexed
  // after lora_id is confirmed to be in [0, max_loras).
  if (lora_id == -1 || lora_id >= max_loras || adapter_enabled[lora_id] == 0) {
    return;
  }

  int num_tokens = numel / topk_num;

  _count_and_sort_expert_tokens(
      topk_ids, sorted_token_ids, cumsum_buffer, expert_map, numel, num_experts,
      max_num_tokens_padded, &token_mask[(lora_id * num_tokens)], lora_id,
      topk_num, has_expert_map);
}

template <typename scalar_t, int32_t fill_threads>
__global__ void moe_lora_align_block_size_small_batch_expert_kernel(
    scalar_t* __restrict__ topk_ids, int32_t* token_lora_mapping,
    int64_t block_size, int32_t* __restrict__ expert_map, int num_experts,
    int max_loras, size_t numel, int max_num_tokens_padded,
    int max_num_m_blocks, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids, int topk_num,
    int32_t* total_tokens_post_pad, int32_t* adapter_enabled, int32_t* lora_ids,
    int32_t* token_mask, bool has_expert_map) {
  int lora_idx = blockIdx.x;
  int lora_id = lora_ids[lora_idx];
  // Same guard rationale as moe_lora_align_block_size_kernel.
  if (lora_id == -1 || lora_id >= max_loras || adapter_enabled[lora_id] == 0) {
    return;
  }

  int num_tokens = numel / topk_num;
  if (threadIdx.x == 0) {
    total_tokens_post_pad[lora_id] = 0;

    for (int i = 0; i < num_tokens; i++) {
      token_mask[(lora_id * num_tokens) + i] =
          (int)token_lora_mapping[i] == lora_id;
    }
  }

  __syncthreads();

  _moe_align_block_size_small_batch_expert<scalar_t, fill_threads>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, expert_map,
      num_experts, block_size, numel, max_num_tokens_padded, max_num_m_blocks,
      -1, lora_id, topk_num, &token_mask[(lora_id * num_tokens)],
      has_expert_map);
}


}  // namespace moe
}  // namespace vllm

namespace {

// SM count queried once per process; the wide-path launch geometry is
// derived from it so nothing is hardcoded per machine
int wide_sm_count() {
  static const int v = [] {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) !=
            cudaSuccess ||
        sms <= 0) {
      sms = 104;  // attribute query failed; assume C500
    }
    return sms;
  }();
  return v;
}

}  // namespace

// taken from
// https://github.com/sgl-project/sglang/blob/8b5f83ed3b7d2a49ad5c5cd5aa61c5d502f47dbc
void moe_align_block_size(torch::stable::Tensor topk_ids, int64_t num_experts,
                          int64_t block_size,
                          torch::stable::Tensor sorted_token_ids,
                          torch::stable::Tensor experts_ids,
                          torch::stable::Tensor num_tokens_post_pad,
                          std::optional<torch::stable::Tensor> maybe_expert_map,
                          std::optional<torch::stable::Tensor> scatter_idx) {
  DEBUG_TRACE_PARAMS(topk_ids, num_experts, block_size, sorted_token_ids, experts_ids, num_tokens_post_pad, maybe_expert_map, scatter_idx);
  DEBUG_DUMP_PARAMS(topk_ids, num_experts, block_size, sorted_token_ids, experts_ids, num_tokens_post_pad, maybe_expert_map, scatter_idx);
  STD_TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");
  const torch::stable::accelerator::DeviceGuard device_guard(
      topk_ids.get_device_index());
  const cudaStream_t stream =
      get_current_cuda_stream(topk_ids.get_device_index());

  int32_t* scatter_ptr = nullptr;
  if (scatter_idx.has_value()) {
    STD_TORCH_CHECK(
        scatter_idx->scalar_type() == torch::headeronly::ScalarType::Int,
        "scatter_idx must be int32");
    STD_TORCH_CHECK(scatter_idx->device() == topk_ids.device() &&
                        scatter_idx->is_contiguous() &&
                        scatter_idx->numel() == topk_ids.numel(),
                    "scatter_idx must be contiguous, on the same device, and "
                    "match topk_ids.numel()");
    scatter_ptr = reinterpret_cast<int32_t*>(scatter_idx->mutable_data_ptr());
  }

  int64_t padded_num_experts =
      ((num_experts + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
  int experts_per_warp = WARP_SIZE;
  int threads = 1024;
  threads = ((threads + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;

  // BlockScan uses 1024 threads and assigns one thread per expert.
  STD_TORCH_CHECK(padded_num_experts < 1024,
              "padded_num_experts must be less than 1024");

  bool has_expert_map = maybe_expert_map.has_value();
  torch::stable::Tensor expert_map;
  if (has_expert_map) {
    expert_map = maybe_expert_map.value();
  } else {
    expert_map = torch::stable::empty({0}, torch::headeronly::ScalarType::Int, std::nullopt, topk_ids.device());
  }

  VLLM_STABLE_DISPATCH_INTEGRAL_AND_UNSIGNED_TYPES(
      topk_ids.scalar_type(), "moe_align_block_size_kernel", [&] {
        bool small_batch_expert_mode =
            (topk_ids.numel() < 1024) && (num_experts <= 64);

        if (small_batch_expert_mode) {
          // 64 counting threads only pay off once the batch is large
          // enough (>= 8 elements per thread); below that the doubled
          // private-row table costs win, so keep the 32-thread floor.
          const int32_t threads = max(
              (int32_t)num_experts,
              topk_ids.numel() >= 512 ? 64 : WARP_SIZE);
          const int32_t shared_mem_size =
              ((threads + 1) * num_experts + (num_experts + 1)) *
              sizeof(int32_t);

          // threadIdx.x >= fill_threads: counting experts and aligning
          // threadIdx.x < fill_threads: filling sorted_token_ids
          constexpr int32_t fill_threads = 256;
          auto small_batch_expert_kernel =
              vllm::moe::moe_align_block_size_small_batch_expert_kernel<
                  scalar_t, fill_threads>;
          small_batch_expert_kernel<<<1, fill_threads + threads,
                                      shared_mem_size, stream>>>(
              topk_ids.mutable_data_ptr<scalar_t>(),
              sorted_token_ids.mutable_data_ptr<int32_t>(),
              experts_ids.mutable_data_ptr<int32_t>(),
              num_tokens_post_pad.mutable_data_ptr<int32_t>(),
              expert_map.mutable_data_ptr<int32_t>(), num_experts, block_size,
              topk_ids.numel(), sorted_token_ids.size(0), topk_ids.size(1),
              has_expert_map, scatter_ptr);
        } else if (num_experts == 128 &&
                   topk_ids.numel() <= 16384) {
            constexpr int32_t threads = 512;
            auto opt_128_expert_kernel =
                vllm::moe::moe_align_block_size_opt_128_expert_kernel<scalar_t, uint16_t,
                    128, threads>;
            opt_128_expert_kernel<<<1, threads, 0, stream>>>(
                topk_ids.mutable_data_ptr<scalar_t>(),
                sorted_token_ids.mutable_data_ptr<int32_t>(),
                experts_ids.mutable_data_ptr<int32_t>(),
                num_tokens_post_pad.mutable_data_ptr<int32_t>(),
                expert_map.mutable_data_ptr<int32_t>(), num_experts, block_size,
                topk_ids.numel(), sorted_token_ids.size(0),
                has_expert_map, scatter_ptr);
        } else if (topk_ids.numel() > 65536) {
          // Wide path (large numel): multi-block count and sentinel fill,
          // block-aggregated scatter (one global atomic per block x
          // expert). Grid = numel / (2 * threads); the scatter reuses the
          // count grid's per-block histogram rows.
          torch::stable::Tensor cumsum_buffer =
              torch::stable::new_zeros(topk_ids, {num_experts + 1}, torch::headeronly::ScalarType::Int);
          const int64_t numel = topk_ids.numel();
          const int64_t max_pad = sorted_token_ids.size(0);
          // block-count based sizing, both SM-derived: 1024-thread blocks
          // batch 4 elements per thread (4096 per block), so take them
          // only once that actual grid still fills the machine at full
          // residency (2 blocks/SM); below that finer blocks win
          const int64_t sm_count = wide_sm_count();
          const int wide_threads =
              CEILDIV(numel, 4 * 1024) >= 2 * sm_count ? 1024 : 256;
          const int vpt = wide_threads == 1024 ? 4 : 2;
          int64_t grid =
              std::max<int64_t>(1, CEILDIV(numel, vpt * wide_threads));

          // count_fill = count_blocks (histograms) + fill_blocks
          // (sentinel prefill); scatter launches count_blocks only.
          const int count_blocks = grid;
          const int fill_blocks = grid;

          torch::stable::Tensor block_counts =
              torch::stable::empty({count_blocks * num_experts}, torch::headeronly::ScalarType::Int, std::nullopt, topk_ids.device());
          torch::stable::Tensor cursor = torch::stable::empty({num_experts}, torch::headeronly::ScalarType::Int, std::nullopt, topk_ids.device());

          auto count_fill_kernel =
              vpt == 4
                  ? vllm::moe::moe_align_block_size_count_fill_kernel<scalar_t,
                                                                      4>
                  : vllm::moe::moe_align_block_size_count_fill_kernel<scalar_t,
                                                                      2>;
          count_fill_kernel<<<count_blocks + fill_blocks, wide_threads,
                              num_experts * sizeof(int32_t), stream>>>(
              topk_ids.mutable_data_ptr<scalar_t>(),
              sorted_token_ids.mutable_data_ptr<int32_t>(),
              cumsum_buffer.mutable_data_ptr<int32_t>(),
              block_counts.mutable_data_ptr<int32_t>(),
              expert_map.mutable_data_ptr<int32_t>(), num_experts, numel, max_pad,
              count_blocks, has_expert_map);

          auto scan_kernel = vllm::moe::moe_align_block_size_scan_kernel;
          scan_kernel<<<1, threads, 0, stream>>>(
              cumsum_buffer.mutable_data_ptr<int32_t>(),
              cursor.mutable_data_ptr<int32_t>(),
              num_tokens_post_pad.mutable_data_ptr<int32_t>(), num_experts,
              block_size, cumsum_buffer.mutable_data_ptr<int32_t>());

          auto scatter_kernel =
              vpt == 4
                  ? vllm::moe::moe_align_block_size_scatter_block_kernel<
                        scalar_t, 4>
                  : vllm::moe::moe_align_block_size_scatter_block_kernel<
                        scalar_t, 2>;
          // staged flush only with long per-(block, expert) runs
          // (>= 8 elements on average)
          const bool use_staging =
              (vpt * wide_threads) / num_experts >= 8;
          // smem: staged mode needs per-expert base + staging offsets +
          // the staged buffer; direct mode only the base ranks — keep it
          // small so L1 carveout is not eaten on the direct path
          const int64_t scatter_smem =
              use_staging
                  ? (2 * num_experts + vpt * wide_threads) *
                        (int64_t)sizeof(int32_t)
                  : num_experts * (int64_t)sizeof(int32_t);
          scatter_kernel<<<count_blocks, wide_threads, scatter_smem,
                           stream>>>(
              topk_ids.mutable_data_ptr<scalar_t>(),
              sorted_token_ids.mutable_data_ptr<int32_t>(),
              cursor.mutable_data_ptr<int32_t>(),
              block_counts.mutable_data_ptr<int32_t>(),
              expert_map.mutable_data_ptr<int32_t>(),
              experts_ids.mutable_data_ptr<int32_t>(),
              cumsum_buffer.mutable_data_ptr<int32_t>(), numel, num_experts,
              block_size, (int32_t)CEILDIV(max_pad, block_size),
              count_blocks, has_expert_map, use_staging,
              scatter_ptr);
        } else {
          torch::stable::Tensor cumsum_buffer =
              torch::stable::empty({num_experts + 1}, torch::headeronly::ScalarType::Int, std::nullopt, topk_ids.device());
          auto align_kernel = vllm::moe::moe_align_block_size_kernel<scalar_t>;

          size_t num_warps = CEILDIV(padded_num_experts, experts_per_warp);
          size_t shared_mem_size =
              num_warps * experts_per_warp * sizeof(int32_t);

          // launch two threadblocks
          // blockIdx.x == 0: counting experts and aligning
          // blockIdx.x == 1: filling sorted_token_ids
          align_kernel<<<2, threads, shared_mem_size, stream>>>(
              topk_ids.mutable_data_ptr<scalar_t>(),
              sorted_token_ids.mutable_data_ptr<int32_t>(),
              experts_ids.mutable_data_ptr<int32_t>(),
              num_tokens_post_pad.mutable_data_ptr<int32_t>(),
              expert_map.mutable_data_ptr<int32_t>(), num_experts, padded_num_experts,
              experts_per_warp, block_size, topk_ids.numel(),
              cumsum_buffer.mutable_data_ptr<int32_t>(), sorted_token_ids.size(0),
              topk_ids.size(1), has_expert_map);

          const int block_threads = std::min(256, (int)threads);
          const int num_blocks =
              (topk_ids.numel() + block_threads - 1) / block_threads;
          const int max_blocks = 65535;
          const int actual_blocks = std::min(num_blocks, max_blocks);
          dim3 gridDims(1, actual_blocks);

          auto sort_kernel =
              vllm::moe::count_and_sort_expert_tokens_kernel<scalar_t>;
          sort_kernel<<<gridDims, block_threads, 0, stream>>>(
              topk_ids.mutable_data_ptr<scalar_t>(),
              sorted_token_ids.mutable_data_ptr<int32_t>(),
              cumsum_buffer.mutable_data_ptr<int32_t>(), expert_map.mutable_data_ptr<int32_t>(),
              topk_ids.numel(), num_experts, sorted_token_ids.size(0),
              topk_ids.size(1), has_expert_map, scatter_ptr);
        }
      });
}


void batched_moe_align_block_size(int64_t max_tokens_per_batch,
                                  int64_t block_size,
                                  torch::stable::Tensor const& batch_num_tokens,
                                  torch::stable::Tensor sorted_ids,
                                  torch::stable::Tensor batch_ids,
                                  torch::stable::Tensor num_tokens_post_pad) {
  DEBUG_TRACE_PARAMS(max_tokens_per_batch, block_size, batch_num_tokens, sorted_ids, batch_ids, num_tokens_post_pad);
  DEBUG_DUMP_PARAMS(max_tokens_per_batch, block_size, batch_num_tokens, sorted_ids, batch_ids, num_tokens_post_pad);
  namespace batched_kernel = vllm::moe::batched_moe_align_block_size;

  OptionalStableDeviceGuard const device_guard(batch_num_tokens.device());

  const cudaStream_t stream = get_current_cuda_stream();
  int32_t const B = batch_num_tokens.size(0);
  int32_t const num_blocks_per_batch =
      round_to_next_multiple_of(max_tokens_per_batch, block_size) / block_size;
  int32_t const num_blocks = num_blocks_per_batch * B;
  int64_t const sorted_ids_size = num_blocks * block_size;

  STD_TORCH_CHECK(sorted_ids.size(0) == sorted_ids_size);
  STD_TORCH_CHECK(batch_ids.size(0) == sorted_ids_size / block_size);
  STD_TORCH_CHECK(num_tokens_post_pad.size(0) == 1);
  STD_TORCH_CHECK(B <= batched_kernel::num_threads);

  // Avoid coordination overhead for small capacities or many batches.
  int64_t const cooperative_threshold = std::max<int64_t>(256, 8 * B);
  bool const use_cooperative_writes =
      max_tokens_per_batch >= cooperative_threshold;
  auto kernel =
      use_cooperative_writes
          ? batched_kernel::batched_moe_align_block_size_kernel<true>
          : batched_kernel::batched_moe_align_block_size_kernel<false>;
  kernel<<<batched_kernel::num_blocks, batched_kernel::num_threads, 0,
           stream>>>(
      B, max_tokens_per_batch, block_size,
      reinterpret_cast<const int32_t*>(batch_num_tokens.const_data_ptr()),
      reinterpret_cast<int32_t*>(sorted_ids.mutable_data_ptr()),
      reinterpret_cast<int32_t*>(batch_ids.mutable_data_ptr()),
      reinterpret_cast<int32_t*>(num_tokens_post_pad.mutable_data_ptr()));
}

void moe_sum(torch::stable::Tensor& input,   // [num_tokens, topk, hidden_size]
             torch::stable::Tensor& output,  // [num_tokens, hidden_size]
             std::optional<torch::stable::Tensor> topk_ids,
             std::optional<torch::stable::Tensor> expert_map) {
  DEBUG_TRACE_PARAMS(input, output, topk_ids, expert_map);
  DEBUG_DUMP_PARAMS(input, output, topk_ids, expert_map);
  // Output is dense and written in place, so it must be contiguous. The input
  // is read by its strides (no copy); only the hidden dim needs to be
  // contiguous to take the vectorized path.
  STD_TORCH_CHECK(output.is_contiguous(),
                  "moe_sum expects a contiguous output");
  const int hidden_size = input.size(-1);
  const int64_t num_tokens = output.numel() / hidden_size;
  const int topk = input.size(1);
  const int64_t stride_token = input.stride(0);
  const int64_t stride_topk = input.stride(1);
  const int64_t stride_hidden = input.stride(2);
  
  if(num_tokens == 0) return;
  const torch::stable::accelerator::DeviceGuard device_guard(
      output.get_device_index());
  
  const cudaStream_t stream = get_current_cuda_stream(output.get_device_index());
  // const OptionalStableDeviceGuard device_guard(output.device());
  // const cudaStream_t stream =
  //     get_current_cuda_stream(output.get_device_index());
  //const cudaStream_t stream = get_current_cuda_stream();
  
  if (topk_ids.has_value()) {
    // Pad-aware reduce path
    const torch::stable::Tensor& tk = topk_ids.value();
    STD_TORCH_CHECK(tk.size(0) == num_tokens && tk.size(1) == topk,
                    "moe_sum: topk_ids must have shape [num_tokens, topk]");
    const int64_t stride_tk_token = tk.stride(0);
    const int64_t stride_tk_k = tk.stride(1);

    const int32_t* expert_map_ptr = nullptr;
    if (expert_map.has_value()) {
      STD_TORCH_CHECK(
          expert_map->scalar_type() == torch::headeronly::ScalarType::Int,
          "moe_sum: expert_map must be int32");
      expert_map_ptr =
          reinterpret_cast<const int32_t*>(expert_map->const_data_ptr());
    }

#define LAUNCH_MOE_SUM_PAD_AWARE_VEC(TOPK)                              \
  vllm::moe::moe_sum_vec_pad_aware_token_kernel<scalar_t, idx_t, TOPK>  \
      <<<num_tokens, dim3(block), 0, stream>>>(                          \
          out_ptr, in_ptr, hidden_size, stride_token, stride_topk,       \
          topk_ids_ptr, expert_map_ptr, stride_tk_token, stride_tk_k)

    VLLM_STABLE_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "moe_sum_pad_aware", [&] {
          constexpr int VEC = vllm::moe::MOE_SUM_VEC<scalar_t>;
          constexpr int WIDTH = VEC * sizeof(scalar_t);
          auto* out_ptr =
              reinterpret_cast<scalar_t*>(output.mutable_data_ptr());
          auto* in_ptr =
              reinterpret_cast<const scalar_t*>(input.const_data_ptr());

          const bool can_vec =
              (stride_hidden == 1) && (hidden_size % VEC == 0) &&
              (stride_token % VEC == 0) && (stride_topk % VEC == 0) &&
              (reinterpret_cast<uintptr_t>(in_ptr) % WIDTH == 0) &&
              (reinterpret_cast<uintptr_t>(out_ptr) % WIDTH == 0);

          VLLM_STABLE_DISPATCH_IDX_TYPES(
              tk.scalar_type(), "moe_sum_pad_aware_idx", [&] {
                
                auto* topk_ids_ptr =
                    reinterpret_cast<const idx_t*>(tk.const_data_ptr());
                if (can_vec) {
                  const int64_t n_vec = hidden_size / VEC;
                  const int64_t total = num_tokens * n_vec;
                  const int block = 256;
                  const dim3 grid(
                      std::min<int64_t>((total + block - 1) / block, 65535));
                  switch (topk) {
                    case 1:
                      LAUNCH_MOE_SUM_PAD_AWARE_VEC(1);
                      break;
                    case 2:
                      LAUNCH_MOE_SUM_PAD_AWARE_VEC(2);
                      break;
                    case 4:
                      LAUNCH_MOE_SUM_PAD_AWARE_VEC(4);
                      break;
                    case 6:
                      LAUNCH_MOE_SUM_PAD_AWARE_VEC(6);
                      break;
                    case 8:
                      LAUNCH_MOE_SUM_PAD_AWARE_VEC(8);
                      break;
                    case 9:
                      LAUNCH_MOE_SUM_PAD_AWARE_VEC(9);
                      break;
                    default:
                      vllm::moe::moe_sum_vec_dynamic_kernel<scalar_t, idx_t,
                                                            true>
                          <<<grid, dim3(block), 0, stream>>>(
                              out_ptr, in_ptr, num_tokens, hidden_size, topk,
                              stride_token, stride_topk, topk_ids_ptr,
                              expert_map_ptr, stride_tk_token, stride_tk_k);
                      break;
                  }
                } else {
                  dim3 grid(num_tokens);
                  dim3 block(std::min(hidden_size, 1024));
                  vllm::moe::moe_sum_scalar_kernel<scalar_t, idx_t, true>
                      <<<grid, block, 0, stream>>>(
                          out_ptr, in_ptr, hidden_size, topk, stride_token,
                          stride_topk, stride_hidden, topk_ids_ptr,
                          expert_map_ptr, stride_tk_token, stride_tk_k);
                }
              });
        });
#undef LAUNCH_MOE_SUM_PAD_AWARE_VEC
    return;
  }

  #define LAUNCH_MOE_SUM_VEC(TOPK)                                      \
  if(num_tokens <= 64) {  \
      vllm::moe::moe_sum_vec_small_token_kernel<scalar_t, int32_t, TOPK, false>       \
      <<<num_tokens, dim3(block), 0, stream>>>(out_ptr, in_ptr, num_tokens, \
                                         hidden_size, stride_token,   \
                                         stride_topk, nullptr, nullptr, 0, 0);\
  } else {\
    vllm::moe::moe_sum_vec_kernel<scalar_t, int32_t, TOPK, false>       \
        <<<grid, dim3(block), 0, stream>>>(out_ptr, in_ptr, num_tokens, \
                                          hidden_size, stride_token,   \
                                          stride_topk, nullptr, nullptr, 0, 0);\
  }


  VLLM_STABLE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "moe_sum", [&] {
    constexpr int VEC = vllm::moe::MOE_SUM_VEC<scalar_t>;
    constexpr int WIDTH = VEC * sizeof(scalar_t);  // 16 bytes
    auto* out_ptr = reinterpret_cast<scalar_t*>(output.mutable_data_ptr());
    auto* in_ptr = reinterpret_cast<const scalar_t*>(input.const_data_ptr());

    // Vectorize along hidden only when it is contiguous (innermost stride 1),
    // a whole number of vectors, and every row offset stays 16B-aligned.
    const bool can_vec = (stride_hidden == 1) && (hidden_size % VEC == 0) &&
                         (stride_token % VEC == 0) &&
                         (stride_topk % VEC == 0) &&
                         (reinterpret_cast<uintptr_t>(in_ptr) % WIDTH == 0) &&
                         (reinterpret_cast<uintptr_t>(out_ptr) % WIDTH == 0);
    if (can_vec) {
      const int64_t n_vec = hidden_size / VEC;
      const int64_t total = num_tokens * n_vec;
      const int block = 256;
      const dim3 grid(std::min<int64_t>((total + block - 1) / block, 65535));
      switch (topk) {
        case 1:
          LAUNCH_MOE_SUM_VEC(1);
          break;
        case 2:
          LAUNCH_MOE_SUM_VEC(2);
          break;
        case 4:
          LAUNCH_MOE_SUM_VEC(4);
          break;
        case 6:
          LAUNCH_MOE_SUM_VEC(6);
          break;
        case 8:
          LAUNCH_MOE_SUM_VEC(8);
          break;
        case 9:
          LAUNCH_MOE_SUM_VEC(9);
          break;
        default:
          vllm::moe::moe_sum_vec_dynamic_kernel<scalar_t, int32_t, false>
              <<<grid, dim3(block), 0, stream>>>(
                  out_ptr, in_ptr, num_tokens, hidden_size, topk, stride_token,
                  stride_topk, nullptr, nullptr, 0, 0);
          break;
      }
    } else {
      dim3 grid(num_tokens);
      dim3 block(std::min(hidden_size, 1024));
      vllm::moe::moe_sum_scalar_kernel<scalar_t, int32_t, false>
          <<<grid, block, 0, stream>>>(out_ptr, in_ptr, hidden_size, topk,
                                       stride_token, stride_topk, stride_hidden,
                                       nullptr, nullptr, 0, 0);
    }
  });
#undef LAUNCH_MOE_SUM_VEC
}


void moe_lora_align_block_size(
    torch::stable::Tensor topk_ids, torch::stable::Tensor token_lora_mapping,
    int64_t num_experts, int64_t block_size, int64_t max_loras,
    int64_t max_num_tokens_padded, int64_t max_num_m_blocks,
    torch::stable::Tensor sorted_token_ids, torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_pad, torch::stable::Tensor adapter_enabled,
    torch::stable::Tensor lora_ids, std::optional<torch::stable::Tensor> maybe_expert_map) {
  DEBUG_TRACE_PARAMS(topk_ids, token_lora_mapping, num_experts, block_size, max_loras, max_num_tokens_padded, max_num_m_blocks, sorted_token_ids, expert_ids, num_tokens_post_pad, adapter_enabled, lora_ids, maybe_expert_map);
  DEBUG_DUMP_PARAMS(topk_ids, token_lora_mapping, num_experts, block_size, max_loras, max_num_tokens_padded, max_num_m_blocks, sorted_token_ids, expert_ids, num_tokens_post_pad, adapter_enabled, lora_ids, maybe_expert_map);
  const int topk_num = topk_ids.size(1);

  STD_TORCH_CHECK(block_size > 0, "block_size should be greater than 0. ");

  int device_max_shared_mem;
  auto dev = topk_ids.get_device_index();
  const OptionalStableDeviceGuard device_guard(topk_ids.device());
  cudaDeviceGetAttribute(&device_max_shared_mem,
                         cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  const cudaStream_t stream = get_current_cuda_stream();

  int64_t padded_num_experts =
      ((num_experts + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;

  // BlockScan uses 1024 threads and assigns one thread per expert.
  STD_TORCH_CHECK(padded_num_experts < 1024,
              "padded_num_experts must be less than 1024");


  torch::stable::Tensor token_mask =
      torch::stable::empty({max_loras * topk_ids.size(0)}, torch::headeronly::ScalarType::Int, std::nullopt, topk_ids.device());
  bool has_expert_map = maybe_expert_map.has_value();
  torch::stable::Tensor expert_map;
  if (has_expert_map) {
    expert_map = maybe_expert_map.value();
  } else {
    expert_map = torch::stable::empty({0}, torch::headeronly::ScalarType::Int, std::nullopt, topk_ids.device());
  }

  VLLM_DISPATCH_INTEGRAL_TYPES(
      topk_ids.scalar_type(), "moe_lora_align_sum_kernel", [&] {
        bool small_batch_expert_mode =
            (topk_ids.numel() < 1024) && (num_experts <= 64);

        if (small_batch_expert_mode) {
          const int32_t num_thread = max((int32_t)num_experts, 128);
          const int32_t shared_mem =
              (num_thread + 1) * num_experts * sizeof(int32_t) +
              (num_experts + 1) * sizeof(int32_t);
          if (shared_mem > device_max_shared_mem) {
            STD_TORCH_CHECK(false, "Shared memory usage exceeds device limit.");
          }

          // threadIdx.x >= fill_threads: counting experts and aligning
          // threadIdx.x < fill_threads: filling sorted_token_ids
          constexpr int32_t fill_threads = 256;

          dim3 blockDim(num_thread + fill_threads);
          auto kernel =
              vllm::moe::moe_lora_align_block_size_small_batch_expert_kernel<
                  scalar_t, fill_threads>;
          STD_CUDA_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
              (void*)kernel, shared_mem));
          // Grid size is (max_loras + 1) because active_lora_ids has length
          // max_loras + 1: sorted-unique values of token_lora_mapping, which
          // can include -1 (base-model tokens) in addition to up to max_loras
          // real LoRA slots. Using max_loras would drop the real LoRA slot
          // when -1 is present at position 0 and leave output buffers
          // uninitialized, causing illegal memory accesses in downstream
          // MoE-LoRA kernels. This mirrors the fix made for the Triton
          // _fused_moe_lora_kernel grid in vllm-project/vllm#32277.
          kernel<<<max_loras + 1, blockDim, shared_mem, stream>>>(
              topk_ids.mutable_data_ptr<scalar_t>(),
              token_lora_mapping.mutable_data_ptr<int32_t>(), block_size,
              expert_map.mutable_data_ptr<int32_t>(), num_experts, max_loras,
              topk_ids.numel(), max_num_tokens_padded, max_num_m_blocks,
              sorted_token_ids.mutable_data_ptr<int32_t>(),
              expert_ids.mutable_data_ptr<int32_t>(), topk_num,
              num_tokens_post_pad.mutable_data_ptr<int32_t>(),
              adapter_enabled.mutable_data_ptr<int32_t>(), lora_ids.mutable_data_ptr<int32_t>(),
              token_mask.mutable_data_ptr<int32_t>(), has_expert_map);
        } else {
          int num_thread = 1024;
          dim3 blockDim(num_thread);
          size_t num_warps = CEILDIV(padded_num_experts, WARP_SIZE);

          size_t shared_mem_size = num_warps * WARP_SIZE * sizeof(int32_t);

          // cumsum buffer
          torch::stable::Tensor cumsum =
              torch::stable::new_zeros(topk_ids, {max_loras * (num_experts + 1)}, torch::headeronly::ScalarType::Int);

          auto align_kernel =
              vllm::moe::moe_lora_align_block_size_kernel<scalar_t>;

          // Launch two threadblocks per LoRA slot, across max_loras + 1 slots
          // to cover the extra "-1" (base-model tokens) entry that
          // active_lora_ids may contain in addition to up to max_loras real
          // LoRA slots. Using max_loras would drop the real LoRA slot when -1
          // occupies position 0 and leave the output buffers uninitialized,
          // causing illegal memory accesses downstream. Mirrors the grid fix
          // applied to _fused_moe_lora_kernel in vllm-project/vllm#32277.
          // blockIdx.x % 2 == 0: counting experts and aligning
          // blockIdx.x % 2 == 1: filling sorted_token_ids
          align_kernel<<<(max_loras + 1) * 2, blockDim, shared_mem_size,
                         stream>>>(
              topk_ids.mutable_data_ptr<scalar_t>(),
              token_lora_mapping.mutable_data_ptr<int32_t>(), block_size,
              expert_map.mutable_data_ptr<int32_t>(), num_experts, max_loras,
              topk_ids.numel(), max_num_tokens_padded, max_num_m_blocks,
              sorted_token_ids.mutable_data_ptr<int32_t>(),
              expert_ids.mutable_data_ptr<int32_t>(), topk_num,
              num_tokens_post_pad.mutable_data_ptr<int32_t>(),
              adapter_enabled.mutable_data_ptr<int32_t>(), cumsum.mutable_data_ptr<int32_t>(),
              WARP_SIZE, padded_num_experts, lora_ids.mutable_data_ptr<int32_t>(),
              token_mask.mutable_data_ptr<int32_t>(), has_expert_map);

          const int block_threads = std::min(256, (int)num_thread);
          const int num_blocks =
              (topk_ids.numel() + block_threads - 1) / block_threads;

          const int max_blocks = 65535;
          const int actual_blocks = std::min(num_blocks, max_blocks);

          // Same rationale as align_kernel above: iterate over max_loras + 1
          // slots so the sort kernel processes the real LoRA slot even when
          // active_lora_ids has -1 at position 0.
          dim3 gridDims(max_loras + 1, actual_blocks);
          auto sort_kernel =
              vllm::moe::lora_count_and_sort_expert_tokens_kernel<scalar_t>;

          sort_kernel<<<gridDims, block_threads, 0, stream>>>(
              topk_ids.mutable_data_ptr<scalar_t>(),
              sorted_token_ids.mutable_data_ptr<int32_t>(), cumsum.mutable_data_ptr<int32_t>(),
              expert_map.mutable_data_ptr<int32_t>(), topk_ids.numel(), num_experts,
              max_num_tokens_padded, topk_num, token_mask.mutable_data_ptr<int32_t>(),
              max_loras, lora_ids.mutable_data_ptr<int32_t>(),
              adapter_enabled.mutable_data_ptr<int32_t>(), has_expert_map);
        }
      });
}
