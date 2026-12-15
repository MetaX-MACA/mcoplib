#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
// Persistent TopK kernel for DeepSeek V3 sparse attention indexer.
// See persistent_topk.cuh for kernel implementation.
#include <cuda_runtime.h>
#include <algorithm>
#include "ops.h"
#include "torch_utils.h"

#ifndef USE_ROCM
  #include "persistent_topk.cuh"
  #include "sampled_topk.cuh"
#endif
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

namespace {

#ifndef USE_ROCM
template <int TopK>
void launch_persistent_topk(const torch::stable::Tensor& logits,
                            const torch::stable::Tensor& lengths, torch::stable::Tensor& output,
                            torch::stable::Tensor& workspace, int64_t max_seq_len) {
  namespace P = vllm::persistent;

  torch::stable::accelerator::DeviceGuard const device_guard(logits.get_device_index());
  const int64_t num_rows = logits.size(0);
  const int64_t stride = logits.stride(0);
  cudaStream_t stream = ::get_current_cuda_stream();

  static int num_sms = 0;
  static int max_smem_per_block = 0;
  if (num_sms == 0) {
    int device;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(&max_smem_per_block,
                           cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  }

  constexpr size_t kFilteredTopKMinSmem = sizeof(int) * 2 * (7 * 1024) + 2048;
  // Allow static fallback storage in addition to the 128 KiB dynamic buffer.
  if (num_rows > 64 &&
      max_seq_len >= vllm::sampled_topk::kMinSampledLength<TopK> &&
      max_smem_per_block >= 144 * 1024) {
    auto kernel = vllm::sampled_topk::sampled_topk_kernel<TopK>;
    constexpr size_t smem_size =
        vllm::filtered_topk::FILTERED_TOPK_SMEM_DYNAMIC;
    cudaError_t status = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    STD_TORCH_CHECK(status == cudaSuccess,
                    "sampled_topk smem failed: ", cudaGetErrorString(status));
    kernel<<<num_rows, vllm::sampled_topk::kThreads, smem_size, stream>>>(
        logits.const_data_ptr<float>(), lengths.const_data_ptr<int32_t>(),
        output.mutable_data_ptr<int32_t>(), stride,
        static_cast<int>(std::min(max_seq_len, logits.size(1))));
  } else if (num_rows > 32 && max_smem_per_block >= kFilteredTopKMinSmem) {
    // 确保即使以后移植到更小显存的卡也能准确报错
    STD_TORCH_CHECK(max_smem_per_block >= kFilteredTopKMinSmem,
                "persistent_topk would oversubscribe and the FilteredTopK "
                "fallback requires >= ", kFilteredTopKMinSmem,
                " bytes smem per block (have ", max_smem_per_block, ").");

    cudaError_t status =
        vllm::FilteredTopKRaggedTransform<float, int32_t, TopK>(
            logits.mutable_data_ptr<float>(), output.mutable_data_ptr<int32_t>(),
            lengths.mutable_data_ptr<int32_t>(), static_cast<uint32_t>(num_rows),
            static_cast<uint32_t>(TopK), static_cast<uint32_t>(stride), stream);
    STD_TORCH_CHECK(status == cudaSuccess,
                "FilteredTopK failed: ", cudaGetErrorString(status));
  } else {
    STD_TORCH_CHECK(workspace.is_cuda(), "workspace must be CUDA tensor");
    STD_TORCH_CHECK(workspace.scalar_type() == torch::headeronly::ScalarType::Byte, "workspace must be uint8");

    int effective_max_smem;
    if (num_rows <= 4) {
      effective_max_smem =
          std::min(max_smem_per_block, static_cast<int>(P::kSmemMedium));
    } else if (num_rows <= 8) {
      constexpr int kSmemCapMedium = 48 * 1024;
      effective_max_smem = std::min(max_smem_per_block, kSmemCapMedium);
    } else {
      effective_max_smem = max_smem_per_block;
    }

    size_t available_for_ordered =
        static_cast<size_t>(effective_max_smem) - P::kFixedSmemLarge;
    uint32_t max_chunk_elements =
        static_cast<uint32_t>(available_for_ordered / sizeof(uint32_t));

    uint32_t vec_size = 1;
    if (stride % 4 == 0)
      vec_size = 4;
    else if (stride % 2 == 0)
      vec_size = 2;

    max_chunk_elements = (max_chunk_elements / vec_size) * vec_size;
    uint32_t min_chunk = vec_size * P::kThreadsPerBlock;
    if (max_chunk_elements < min_chunk) max_chunk_elements = min_chunk;

    uint32_t ctas_per_group =
        (static_cast<uint32_t>(stride) + max_chunk_elements - 1) /
        max_chunk_elements;
    uint32_t chunk_size =
        (static_cast<uint32_t>(stride) + ctas_per_group - 1) / ctas_per_group;
    chunk_size = ((chunk_size + vec_size - 1) / vec_size) * vec_size;
    if (chunk_size > max_chunk_elements) chunk_size = max_chunk_elements;

    size_t smem_size = P::kFixedSmemLarge + chunk_size * sizeof(uint32_t);
    if (smem_size < P::kSmemMedium) smem_size = P::kSmemMedium;

    // Query occupancy for the instantiation that will actually launch;
    // overestimating it deadlocks the cooperative barrier.
    int occupancy = 1;
    cudaError_t occ_err = cudaSuccess;
    if (vec_size == 4) {
      occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &occupancy, P::persistent_topk_kernel<TopK, 4>, P::kThreadsPerBlock,
          smem_size);
    } else if (vec_size == 2) {
      occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &occupancy, P::persistent_topk_kernel<TopK, 2>, P::kThreadsPerBlock,
          smem_size);
    } else {
      occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &occupancy, P::persistent_topk_kernel<TopK, 1>, P::kThreadsPerBlock,
          smem_size);
    }
    STD_TORCH_CHECK(occ_err == cudaSuccess,
                "persistent_topk occupancy query failed: ",
                cudaGetErrorString(occ_err));
    if (occupancy < 1) occupancy = 1;

    // The cooperative spin-wait barrier only runs when at least one row hits
    // the radix path (seq_len > RADIX_THRESHOLD). Below that, non-CTA-0 CTAs
    // early-exit, so oversubscription can't deadlock and headroom is wasted.
    const bool needs_cooperative =
        static_cast<uint32_t>(max_seq_len) > P::RADIX_THRESHOLD;

    const uint32_t hw_resident_cap =
        static_cast<uint32_t>(num_sms) * static_cast<uint32_t>(occupancy);
    uint32_t max_resident_ctas = hw_resident_cap;
    if (needs_cooperative) {
      // Reserve one CTA per SM when occupancy allows; fall back to a single
      // CTA when occupancy == 1 (the most deadlock-prone case — any straggler
      // kernel that takes the only slot on one SM hangs the barrier). Never
      // drop below one full group's worth.
      uint32_t headroom = (occupancy > 1) ? static_cast<uint32_t>(num_sms) : 1u;
      if (max_resident_ctas >= headroom + ctas_per_group) {
        max_resident_ctas -= headroom;
      }
    }
    uint32_t num_groups = std::min(max_resident_ctas / ctas_per_group,
                                   static_cast<uint32_t>(num_rows));
    if (num_groups == 0) num_groups = 1;
    uint32_t total_ctas = num_groups * ctas_per_group;

    // If the cooperative launch wouldn't fit, use the generic decode kernel on
    // low-smem devices or FilteredTopK where its 128 KiB requirement is met.
    if (needs_cooperative && total_ctas > hw_resident_cap) {
      if (max_smem_per_block < 128 * 1024) {
        const int64_t next_n = lengths.dim() == 2 ? lengths.size(1) : 1;
        top_k_per_row_decode(logits, next_n, lengths, output, num_rows,
                             logits.stride(0), logits.stride(1), TopK);
        return;
      }
      cudaError_t status =
          vllm::FilteredTopKRaggedTransform<float, int32_t, TopK>(
              logits.mutable_data_ptr<float>(), output.mutable_data_ptr<int32_t>(),
              lengths.mutable_data_ptr<int32_t>(), static_cast<uint32_t>(num_rows),
              static_cast<uint32_t>(TopK), static_cast<uint32_t>(stride),
              stream);
      STD_TORCH_CHECK(status == cudaSuccess,
                  "FilteredTopK fallback failed: ", cudaGetErrorString(status));
      return;
    }

    size_t state_bytes = num_groups * sizeof(P::RadixRowState);
    STD_TORCH_CHECK(workspace.size(0) >= static_cast<int64_t>(state_bytes),
                "workspace too small, need ", state_bytes, " bytes");

    // Zero the per-group RadixRowState region before launch — only when the
    // radix path will actually run (max_seq_len > RADIX_THRESHOLD). The
    // RadixRowState fields (arrival_counter, histograms) are only touched by
    // radix_topk; the decode/medium paths inside the persistent kernel
    // operate purely in shared memory and never read these globals, so a
    // stale workspace is harmless for them.
    //
    // Why we need the memset (when needs_cooperative is true):
    //   1. arrival_counter accumulates within a launch and is never reset,
    //      so a prior call leaves it at a large positive value. Without this
    //      reset, the very first wait_ge in the next call sees counter >>
    //      target and returns instantly, breaking the barrier.
    //   2. The previous in-kernel init only ran in CTA-0 with intra-CTA
    //      __syncthreads(), so it had no happens-before edge to CTA-1+'s
    //      first red_release. cudaMemsetAsync is stream-ordered: the zero
    //      is globally visible before any CTA runs.
    if (needs_cooperative) {
      cudaError_t mz_err = cudaMemsetAsync(workspace.mutable_data_ptr<uint8_t>(), 0,
                                           state_bytes, stream);
      STD_TORCH_CHECK(mz_err == cudaSuccess,
                  "row_states memset failed: ", cudaGetErrorString(mz_err));
    }

    P::PersistentTopKParams params;
    params.input = logits.mutable_data_ptr<float>();
    params.output = output.mutable_data_ptr<int32_t>();
    params.lengths = lengths.mutable_data_ptr<int32_t>();
    params.num_rows = static_cast<uint32_t>(num_rows);
    params.stride = static_cast<uint32_t>(stride);
    params.top_k = static_cast<uint32_t>(TopK);
    params.chunk_size = chunk_size;
    params.row_states =
        reinterpret_cast<P::RadixRowState*>(workspace.mutable_data_ptr<uint8_t>());
    params.ctas_per_group = ctas_per_group;
    params.max_seq_len = static_cast<uint32_t>(max_seq_len);

  #define LAUNCH_PERSISTENT(TOPK_VAL, VS)                                     \
    do {                                                                      \
      auto kernel = &P::persistent_topk_kernel<TOPK_VAL, VS>;                 \
      cudaError_t err = cudaFuncSetAttribute(                                 \
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);    \
      STD_TORCH_CHECK(err == cudaSuccess,                                         \
                  "Failed to set smem: ", cudaGetErrorString(err));           \
      kernel<<<total_ctas, P::kThreadsPerBlock, smem_size, stream>>>(params); \
    } while (0)

    if (vec_size == 4) {
      LAUNCH_PERSISTENT(TopK, 4);
    } else if (vec_size == 2) {
      LAUNCH_PERSISTENT(TopK, 2);
    } else {
      LAUNCH_PERSISTENT(TopK, 1);
    }
  #undef LAUNCH_PERSISTENT
  }

  cudaError_t err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess,
              "persistent_topk failed: ", cudaGetErrorString(err));
}
#endif

}  // anonymous namespace

void persistent_topk(const torch::stable::Tensor& logits, const torch::stable::Tensor& lengths,
                     torch::stable::Tensor& output, torch::stable::Tensor& workspace, int64_t k,
                     int64_t max_seq_len) {
  DEBUG_TRACE_PARAMS(logits, lengths, output, workspace, k, max_seq_len);
  DEBUG_DUMP_PARAMS(logits, lengths, output, workspace, k, max_seq_len);
#ifndef USE_ROCM
  STD_TORCH_CHECK(logits.is_cuda(), "logits must be CUDA tensor");
  STD_TORCH_CHECK(lengths.is_cuda(), "lengths must be CUDA tensor");
  STD_TORCH_CHECK(output.is_cuda(), "output must be CUDA tensor");
  STD_TORCH_CHECK(logits.scalar_type() == torch::headeronly::ScalarType::Float, "Only float32 supported");
  STD_TORCH_CHECK(lengths.scalar_type() == torch::headeronly::ScalarType::Int, "lengths must be int32");
  STD_TORCH_CHECK(output.scalar_type() == torch::headeronly::ScalarType::Int, "output must be int32");
  STD_TORCH_CHECK(logits.dim() == 2, "logits must be 2D");
  STD_TORCH_CHECK(lengths.dim() == 1 || lengths.dim() == 2,
              "lengths must be 1D or 2D");
  STD_TORCH_CHECK(lengths.is_contiguous(), "lengths must be contiguous");
  STD_TORCH_CHECK(output.dim() == 2, "output must be 2D");

  const int64_t num_rows = logits.size(0);
  const int64_t stride = logits.stride(0);

  STD_TORCH_CHECK(lengths.numel() == num_rows, "lengths size mismatch");
  STD_TORCH_CHECK(output.size(0) == num_rows && output.size(1) == k,
              "output size mismatch");
  STD_TORCH_CHECK(k == 512 || k == 1024 || k == 2048,
              "persistent_topk supports k=512, k=1024, or k=2048, got k=", k);
  STD_TORCH_CHECK(logits.stride(1) == 1, "logits strides[1] must be 1");

  torch::stable::accelerator::DeviceGuard const device_guard(logits.get_device_index());

  if (k == 512) {
    launch_persistent_topk<512>(logits, lengths, output, workspace,
                                max_seq_len);
  } else if (k == 1024) {
    launch_persistent_topk<1024>(logits, lengths, output, workspace,
                                 max_seq_len);
  } else {
    launch_persistent_topk<2048>(logits, lengths, output, workspace,
                                 max_seq_len);
  }
#else
  STD_TORCH_CHECK(false, "persistent_topk is not supported on ROCm");
#endif
}

namespace vllm {
namespace stable_topk_gathered {

void launch_stable_topk_gathered(
    const float* gathered, int* out,
    int num_rows, int num_candidates, int topk,
    cudaStream_t stream) {

  const bool use_global = (num_candidates > MAX_SMEM_CANDIDATES);

  const size_t smem_overhead =
      sizeof(uint64_t)                               // prefix
      + sizeof(uint32_t)                             // committed
      + (size_t)WARPS_PER_BLOCK * sizeof(uint32_t)   // warp_totals
      + (size_t)HIST_BINS * sizeof(uint32_t);        // hist

  const size_t smem_bytes = use_global
      ? smem_overhead
      : (smem_overhead + (size_t)num_candidates * sizeof(uint64_t));

  const size_t buf_bytes = use_global
      ? num_rows * (size_t)num_candidates * sizeof(uint64_t)
      : 0;

  uint64_t* ka = nullptr;
  uint64_t* kb = nullptr;
  if (use_global) {
    cudaMalloc(&ka, buf_bytes);
    cudaMalloc(&kb, buf_bytes);
  }

  dim3 grid(num_rows);
  dim3 block(BLOCK_SIZE);
  stable_topk_gathered_kernel<<<grid, block, smem_bytes, stream>>>(
      gathered, out, num_rows, num_candidates, topk, ka, kb);

  if (use_global) {
    cudaFree(ka);
    cudaFree(kb);
  }
}

}  // namespace stable_topk_gathered
}  // namespace vllm

#ifndef USE_ROCM
void stable_topk_gathered(torch::stable::Tensor gathered, torch::stable::Tensor out,
                          int64_t topk) {
  DEBUG_TRACE_PARAMS(gathered, out, topk);
  DEBUG_DUMP_PARAMS(gathered, out, topk);
  const torch::stable::accelerator::DeviceGuard device_guard(gathered.get_device_index());
  STD_TORCH_CHECK(gathered.is_cuda(), "gathered must be a CUDA tensor");
  STD_TORCH_CHECK(out.is_cuda(), "out must be a CUDA tensor");
  STD_TORCH_CHECK(gathered.dim() == 3, "gathered must be 3D");
  STD_TORCH_CHECK(gathered.size(2) == 2,
              "gathered last dim must be 2 (score, token_id)");
  STD_TORCH_CHECK(topk > 0, "topk must be positive");
  STD_TORCH_CHECK(gathered.scalar_type() == torch::headeronly::ScalarType::Float,
              "gathered must be float32");
  STD_TORCH_CHECK(out.scalar_type() == torch::headeronly::ScalarType::Int, "out must be int32");
  STD_TORCH_CHECK(gathered.is_contiguous(), "gathered must be contiguous");
  const int64_t num_rows = gathered.size(0);
  const int64_t num_candidates = gathered.size(1);
  STD_TORCH_CHECK(out.size(0) == num_rows && out.size(1) == topk,
              "out size mismatch");
  const cudaStream_t stream = ::get_current_cuda_stream();
  // The -1 pre-fill is done inside the kernel (matching the DSL kernel's
  // init), so no host-side memset is needed.
  vllm::stable_topk_gathered::launch_stable_topk_gathered(
      gathered.const_data_ptr<float>(), out.mutable_data_ptr<int32_t>(),
      static_cast<int>(num_rows), static_cast<int>(num_candidates),
      static_cast<int>(topk), stream);
  const cudaError_t err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess,
              "stable_topk_gathered failed: ", cudaGetErrorString(err));
}
#endif
