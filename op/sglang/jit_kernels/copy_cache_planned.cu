// SPDX-License-Identifier: Apache-2.0
// Based on SGLang hisparse.cuh, commit 16bf97b66f96a8ea61fc18c67edc362a532e9d2c.
#include <torch/library.h>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <climits>

namespace {
template <bool Wide = false>
__device__ void copy_bytes(const char* src, char* dst, int64_t n) {
  const int lane = threadIdx.x % warpSize;
#ifndef MCOPLIB_COPY_CACHE_TEST_BASELINE
  // One 16-byte transaction per lane for full waves; preserve the original
  // 8-byte path for smaller rows and byte-safe fallback for unaligned rows.
  if constexpr (Wide) {
    if (n >= warpSize * 16 &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
      for (int64_t i = lane; i < n / 16; i += warpSize)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
      for (int64_t i = n / 16 * 16 + lane; i < n; i += warpSize) dst[i] = src[i];
      return;
    }
  }
#endif
  if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 7) == 0) {
    for (int64_t i = lane; i < n / 8; i += warpSize)
      reinterpret_cast<uint64_t*>(dst)[i] = reinterpret_cast<const uint64_t*>(src)[i];
    for (int64_t i = n / 8 * 8 + lane; i < n; i += warpSize) dst[i] = src[i];
  } else {
    for (int64_t i = lane; i < n; i += warpSize) dst[i] = src[i];
  }
}
template <bool Wide = false>
__global__ void replay(const int64_t* src, const int32_t* dst, const int32_t* counts,
    const int32_t* real, const char* hk, const char* hv, char* dk, char* dv,
    int64_t stride, int64_t bytes, int64_t page, bool skip) {
  const int worker = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  const int workers = gridDim.x * blockDim.x / warpSize;
  int64_t start = 0;
  int64_t next = worker;
  const int active = real[0];
  const int lane = threadIdx.x % warpSize;
  for (int base = 0; base < active; base += warpSize) {
    const int lane_count = base + lane < active ? counts[base + lane] : 0;
#if defined(USE_MACA) || defined(USE_ROCM)
    unsigned long long pending = __ballot(lane_count > 0);
#else
    unsigned long long pending = __ballot_sync(0xffffffffu, lane_count > 0);
#endif
    auto consume = [&](int j) {
      const int r = base + j;
#if defined(USE_MACA) || defined(USE_ROCM)
      const int count = __shfl(lane_count, j);
#else
      const int count = __shfl_sync(0xffffffffu, lane_count, j);
#endif
      for (; next < start + count; next += workers) {
        const int64_t m = next - start;
        if (skip) continue;
        const int64_t s = src[r * stride + m], d = dst[r * stride + m];
        if (page) {
          const int64_t row = ((page * 584 + 575) / 576) * 576;
          copy_bytes<Wide>(hk + s / page * row + s % page * 576,
                     dk + d / page * row + d % page * 576, 576);
          copy_bytes<Wide>(hk + s / page * row + page * 576 + s % page * 8,
                     dk + d / page * row + page * 576 + d % page * 8, 8);
        } else {
          copy_bytes<Wide>(hk + s * bytes, dk + d * bytes, bytes);
          if (hv) copy_bytes<Wide>(hv + s * bytes, dv + d * bytes, bytes);
        }
      }
      start += count;
    };
    const int window = min(warpSize, active - base);
    if (__popcll(pending) * 2 >= window) {
      for (int j = 0; j < window; ++j) consume(j);
    } else {
      for (; pending; pending &= pending - 1) consume(__ffsll(pending) - 1);
    }
  }
}
template <bool Wide = false>
__global__ void replay_small(const int64_t* src, const int32_t* dst, const int32_t* counts,
    const int32_t* real, const char* hk, const char* hv, char* dk, char* dv,
    int64_t stride, int64_t bytes, int64_t page, bool skip) {
  const int worker = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  const int workers = gridDim.x * blockDim.x / warpSize;
  int64_t start = 0;
  for (int r = 0; r < real[0]; ++r) {
    const int count = counts[r];
    int64_t first = (worker - start) % workers;
    if (first < 0) first += workers;
    for (int64_t m = first; m < count; m += workers) {
      if (skip) continue;
      const int64_t s = src[r * stride + m], d = dst[r * stride + m];
      if (page) {
        const int64_t row = ((page * 584 + 575) / 576) * 576;
        copy_bytes<Wide>(hk + s / page * row + s % page * 576,
                   dk + d / page * row + d % page * 576, 576);
        copy_bytes<Wide>(hk + s / page * row + page * 576 + s % page * 8,
                   dk + d / page * row + page * 576 + d % page * 8, 8);
      } else {
        copy_bytes<Wide>(hk + s * bytes, dk + d * bytes, bytes);
        if (hv) copy_bytes<Wide>(hv + s * bytes, dv + d * bytes, bytes);
      }
    }
    start += count;
  }
}

// GLM INT8 MLA uses 656-byte rows: exactly 41 aligned uint4 values. The
// network's one/two-request plan can be flattened without per-request modulo
// or the generic byte/page dispatch. Each wave copies one independent row.
__global__ void replay_mla_656(const int64_t* src, const int32_t* dst,
    const int32_t* counts, const int32_t* real, const char* host, char* device,
    int64_t stride, bool skip) {
  const int active = real[0];
  if (skip || active <= 0) return;
  const int first_count = counts[0];
  const int total = first_count + (active > 1 ? counts[1] : 0);
  const int lane = threadIdx.x % warpSize;
  const int worker = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  const int workers = gridDim.x * blockDim.x / warpSize;
  for (int item = worker; item < total; item += workers) {
    const int request = item < first_count ? 0 : 1;
    const int index = item - (request == 0 ? 0 : first_count);
    const int64_t entry = request * stride + index;
    const auto* source = reinterpret_cast<const uint4*>(host + src[entry] * 656);
    auto* target = reinterpret_cast<uint4*>(device + static_cast<int64_t>(dst[entry]) * 656);
    for (int vector = lane; vector < 41; vector += warpSize)
      target[vector] = source[vector];
  }
}

void copy_cache_planned(const at::Tensor& src, const at::Tensor& dst,
    const at::Tensor& counts, const at::Tensor& real, const at::Tensor& hk,
    const at::Tensor& hv, at::Tensor dk, at::Tensor dv,
    int64_t bytes, bool mla, int64_t page, bool skip) {
  TORCH_CHECK(src.is_cuda(), "miss_src_locs must be on CUDA");
  const auto device = src.device();
  c10::cuda::CUDAGuard guard(device);
  auto check = [&](const at::Tensor& t, at::ScalarType dtype, int rank) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.dim() == rank,
                "invalid plan device, dtype or rank");
  };
  check(src, at::kLong, 2); check(dst, at::kInt, 2);
  check(counts, at::kInt, 1); check(real, at::kInt, 1);
  TORCH_CHECK(src.sizes() == dst.sizes() && src.stride(1) == 1 && dst.stride(1) == 1 &&
      src.stride(0) == dst.stride(0) && src.stride(0) >= src.size(1), "invalid plan shape or row strides");
  TORCH_CHECK(counts.is_contiguous() && counts.numel() == src.size(0) &&
      real.is_contiguous() && real.numel() == 1, "invalid request counts");
  TORCH_CHECK(bytes > 0 && page >= 0 &&
      (page == 0 || (mla && bytes == 584 && page <= INT_MAX / 584)), "invalid copy configuration");
  auto cache = [&](const at::Tensor& h, const at::Tensor& d) {
    TORCH_CHECK(h.device().is_cpu() && h.is_pinned() && h.is_contiguous(),
                "host cache must be contiguous pinned CPU memory");
    TORCH_CHECK(d.device() == device && d.is_contiguous() && d.scalar_type() == h.scalar_type(),
                "device cache must be contiguous with matching dtype");
    int64_t row = page ? ((page * 584 + 575) / 576) * 576 : bytes;
    TORCH_CHECK(h.numel() * h.element_size() % row == 0 &&
                d.numel() * d.element_size() % row == 0, "cache storage must contain whole rows");
  };
  cache(hk, dk); if (!mla) cache(hv, dv);
  if (src.size(0) == 0 || src.size(1) == 0) return;
  // Metadata-only dispatch: never read device counts on the CPU. Tuned in
  // diagnostics/copy_autogrid on C500; other architectures retain four blocks.
  int64_t blocks = 4;
#if defined(USE_MACA)
  const auto* properties = at::cuda::getDeviceProperties(src.get_device());
  if (properties->multiProcessorCount == 104 && properties->warpSize == 64 &&
      src.numel() > 16) {
    if (mla && page == 0 && bytes == 656 && src.size(0) <= 2 && src.size(1) == 8192)
      blocks = 16;
    else if (page == 0 && bytes >= 1024 && bytes % 16 == 0)
      blocks = 32;
    else
      blocks = page ? 208 : 104;
  }
#endif
  // Registered host memory can have a distinct GPU address on MACA/ROCm.
  // Resolve the actual view pointer so nonzero storage offsets are preserved.
  auto mapped_host = [](const at::Tensor& host) -> const char* {
    void* ptr = nullptr;
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&ptr, host.data_ptr(), 0));
    return static_cast<const char*>(ptr);
  };
  const char* host_k = skip ? nullptr : mapped_host(hk);
  const char* host_v = (mla || skip) ? nullptr : mapped_host(hv);
#if defined(USE_MACA) && !defined(MCOPLIB_COPY_CACHE_TEST_BASELINE)
  // Byte width and pointer alignment are sufficient for vector safety; all
  // other layouts, page modes, and request counts retain the general path.
  if (mla && page == 0 && bytes == 656 && src.size(0) <= 2 &&
      src.size(1) == 8192 &&
      at::cuda::getDeviceProperties(src.get_device())->multiProcessorCount == 104 &&
      ((reinterpret_cast<uintptr_t>(host_k) |
        reinterpret_cast<uintptr_t>(dk.data_ptr())) & 15) == 0) {
    if (skip) return;
    // Expose 16 waves per block for independent host reads on C500.
    replay_mla_656<<<blocks, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(
        src.data_ptr<int64_t>(), dst.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
        real.data_ptr<int32_t>(), host_k,
        static_cast<char*>(dk.data_ptr()), src.stride(0), skip);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#endif
  // Small batches retain the baseline: window setup can outweigh metadata savings.
#ifdef MCOPLIB_COPY_CACHE_TEST_BASELINE
  auto kernel = replay_small<false>;  // Only the isolated performance-test extension.
#else
  const bool wide = page == 0 && bytes >= 1024 && bytes % 16 == 0;
  auto kernel = src.size(0) >= 64
      ? (wide ? replay<true> : replay<false>)
      : (wide ? replay_small<true> : replay_small<false>);
#endif
  kernel<<<blocks, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(src.data_ptr<int64_t>(),
      dst.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), real.data_ptr<int32_t>(),
      host_k, host_v,
      static_cast<char*>(dk.data_ptr()), mla ? nullptr : static_cast<char*>(dv.data_ptr()),
      src.stride(0), bytes, page, skip);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("copy_cache_planned(Tensor miss_src_locs, Tensor miss_dst_locs, Tensor miss_counts, Tensor num_real_reqs, Tensor host_cache_k, Tensor host_cache_v, Tensor(a!) device_buffer_k, Tensor(b!) device_buffer_v, int item_size_bytes, bool is_mla=True, int page_size=0, bool skip_io=False) -> ()");
  m.impl("copy_cache_planned", torch::kCUDA, &copy_cache_planned);
}
