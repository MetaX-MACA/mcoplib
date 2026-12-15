#include "assign_extend_cache_locs.h"

#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/warp/warp_scan.cuh>
#include <algorithm>
#include <limits>

namespace {
constexpr int kThreads = 128;

void check_tensor(const at::Tensor& t, at::ScalarType dtype, int dim,
                  const at::Device& device, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA/MACA tensor");
  TORCH_CHECK(t.device() == device, name, " must be on the same device as req_to_token");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has incorrect dtype; expected ", dtype);
  TORCH_CHECK(t.dim() == dim, name, " must have ", dim, " dimensions");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

int64_t check_common(const at::Tensor& req, const at::Tensor& pool,
                     const at::Tensor& start, const at::Tensor& out,
                     int64_t pool_len) {
  check_tensor(pool, at::kInt, 2, pool.device(), "req_to_token");
  check_tensor(req, at::kLong, 1, pool.device(), "req_pool_indices");
  check_tensor(start, at::kLong, 1, pool.device(), "start_offset");
  check_tensor(out, at::kLong, 1, pool.device(), "out_cache_loc");
  TORCH_CHECK(pool_len == pool.size(1), "pool_len must equal req_to_token.shape[1]");
  const int64_t batch = req.numel();
  TORCH_CHECK(start.numel() == batch, "start_offset must have shape [B]");
  TORCH_CHECK(pool_len == 0 || batch <= std::numeric_limits<int64_t>::max() / pool_len,
              "B * pool_len exceeds the int64 indexing range");
  at::assert_no_overlap(out, req);
  at::assert_no_overlap(out, pool);
  at::assert_no_overlap(out, start);
  return batch;
}

// CUDA_KERNEL_ASSERT is a no-op in MACA Torch, even in debug builds. Use an
// explicit trap so invalid device data cannot silently pass in release builds.
// The failure is asynchronous and may invalidate the calling GPU context.
__device__ __forceinline__ void device_check(bool valid, const char* message) {
  if (!valid) {
    printf("assign_extend_cache_locs: %s\n", message);
    __builtin_trap();
  }
}

__device__ __forceinline__ void check_request(int64_t req, int64_t start,
                                             int64_t rows, int64_t pool_len) {
  device_check(req >= 0 && req < rows, "request index out of range");
  device_check(start >= 0 && start <= pool_len, "start_offset out of range");
}

// D=-1 is the runtime-length fallback. All variants are compiled AOT.
template <int D>
__global__ void uniform_kernel(const int64_t* req, const int32_t* pool,
                                const int64_t* start, int64_t* out,
                                int64_t batch, int64_t rows, int64_t pool_len,
                                int64_t runtime_d) {
  if constexpr (D > 0) {
    // Pad the 5/6-token cases to eight lanes so request lookup needs only a
    // shift, not int64 division/modulo by a non-power-of-two constant.
    constexpr int lanes = D == 1 ? 1 : 8;
    const int j = threadIdx.x % lanes;
    for (int64_t i = int64_t(blockIdx.x) * (blockDim.x / lanes) + threadIdx.x / lanes;
         i < batch; i += int64_t(blockDim.x / lanes) * gridDim.x) {
      if (j < D) {
        const int64_t r = req[i], s = start[i];
        check_request(r, s, rows, pool_len);
        device_check(D <= pool_len - s, "uniform interval exceeds pool_len");
        out[i * D + j] = int64_t(pool[r * pool_len + s + j]);
      }
    }
  } else {
    const int64_t d = runtime_d;
    // Zero-length calls still validate the device-resident inputs.
    const int64_t count = d == 0 ? batch : batch * d;
    for (int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count; p += int64_t(blockDim.x) * gridDim.x) {
      const int64_t i = d == 0 ? p : p / d;
      const int64_t r = req[i], s = start[i];
      check_request(r, s, rows, pool_len);
      device_check(d <= pool_len - s, "uniform interval exceeds pool_len");
      if (d != 0) out[p] = int64_t(pool[r * pool_len + s + p % d]);
    }
  }
}

template <int D, int CopyLanes>
__global__ void uniform_small_kernel(
    const int64_t* req, const int32_t* pool, const int64_t* start,
    int64_t* out, int batch, int64_t rows, int64_t pool_len) {
  const int i = blockIdx.x * (64 / CopyLanes) + threadIdx.x / CopyLanes;
  if (i < batch) {
    const int64_t r = req[i], s = start[i];
    check_request(r, s, rows, pool_len);
    device_check(D <= pool_len - s, "uniform interval exceeds pool_len");
#pragma unroll
    for (int j = threadIdx.x % CopyLanes; j < D; j += CopyLanes)
      out[int64_t(i) * D + j] = int64_t(pool[r * pool_len + s + j]);
  }
}

// Small decode: one CTA and one scan, no global workspace. Eight lanes copy
// each request, including non-power-of-two lengths and empty intervals.
template <int Threads>
__global__ void ragged_small_kernel(
    const int64_t* req, const int32_t* pool, const int64_t* start,
    const int64_t* end, int64_t* out, int64_t batch, int64_t rows,
    int64_t pool_len, int64_t out_count) {
  using Scan = cub::BlockScan<int64_t, Threads, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ int64_t offsets[Threads], sources[Threads], lengths[Threads];
  const int t = threadIdx.x;
  int64_t len = 0, src = 0;
  if (t < batch) {
    const int64_t r = req[t], s = start[t], e = end[t];
    check_request(r, s, rows, pool_len);
    device_check(e >= s && e <= pool_len, "invalid end_offset / negative length");
    len = e - s;
    src = r * pool_len + s;
  }
  int64_t inclusive;
  Scan(temp).InclusiveSum(len, inclusive);
  offsets[t] = inclusive - len;
  sources[t] = src;
  lengths[t] = len;
  if (t == batch - 1)
    device_check(inclusive == out_count, "output size must equal sum(end-start)");
  __syncthreads();
  for (int i = t / 8; i < batch; i += Threads / 8) {
    const int64_t base = offsets[i], n = lengths[i], source = sources[i];
    // Protect writes independently of the lane performing the total check.
    if (base <= out_count && n <= out_count - base) {
      for (int64_t j = t % 8; j < n; j += 8)
        out[base + j] = int64_t(pool[source + j]);
    }
  }
}

// One request needs neither a prefix scan nor shared memory.
__global__ void ragged_single_kernel(
    const int64_t* req, const int32_t* pool, const int64_t* start,
    const int64_t* end, int64_t* out, int64_t rows, int64_t pool_len,
    int64_t out_count) {
  const int64_t r = req[0], s = start[0], e = end[0];
  check_request(r, s, rows, pool_len);
  device_check(e >= s && e <= pool_len, "invalid end_offset / negative length");
  device_check(e - s == out_count, "output size must equal sum(end-start)");
  for (int64_t j = threadIdx.x; j < out_count; j += blockDim.x)
    out[j] = int64_t(pool[r * pool_len + s + j]);
}

// Parallelize request copies once a single CTA would have to serialize too
// many groups. Prefixes are recomputed in each warp, but remain register-only.
__global__ void ragged_warp_kernel(
    const int64_t* req, const int32_t* pool, const int64_t* start,
    const int64_t* end, int64_t* out, int64_t batch, int64_t rows,
    int64_t pool_len, int64_t out_count) {
  constexpr int width = CUB_PTX_WARP_THREADS;
  using Scan = cub::WarpScan<int64_t, width>;
  __shared__ typename Scan::TempStorage temp;
  const int lane = threadIdx.x;
  const int64_t i = blockIdx.x;
  int64_t before = 0, total = 0;
  for (int64_t chunk = 0; chunk < batch; chunk += width) {
    const int64_t idx = chunk + lane;
    int64_t n = 0;
    if (idx < batch) {
      const int64_t s = start[idx], e = end[idx];
      device_check(s >= 0 && s <= pool_len && e >= s && e <= pool_len,
                   "invalid interval / negative length");
      n = e - s;
    }
    int64_t inclusive;
    Scan(temp).InclusiveSum(n, inclusive);
    total += __shfl_sync(~0ULL, inclusive, width - 1, width);
    const int last = int(min(max(i - chunk - 1, int64_t(0)), int64_t(width - 1)));
    const int64_t part = __shfl_sync(~0ULL, inclusive, last, width);
    if (i > chunk) before += part;
  }
  device_check(total == out_count, "output size must equal sum(end-start)");
  const int64_t r = req[i], s = start[i], n = end[i] - s;
  check_request(r, s, rows, pool_len);
  for (int64_t j = lane; j < n; j += width)
    out[before + j] = int64_t(pool[r * pool_len + s + j]);
}

#ifdef USE_MACA
// MACA row shuffle exchanges registers within a 16-lane row. These AOT
// buckets never cross a row; masking also isolates the 2/4/8-lane subgroups.
template <int Width, int Step = 1>
__device__ __forceinline__ uint32_t short_prefix_sum(uint32_t value) {
  if constexpr (Step < Width) {
    const uint32_t other = cub::RowShuffleUp<uint32_t, Step, 0xf, 0xf>(value);
    if (int(threadIdx.x) % Width >= Step) value += other;
    return short_prefix_sum<Width, Step * 2>(value);
  } else {
    return value;
  }
}

// Small decode: issue the first pool read before computing its output prefix.
// Only registers carry the prefetched value; output writes wait for validation.
// The host proves B * pool_len <= UINT32_MAX before selecting this path.
template <int Bucket>
__global__ void ragged_pipeline_kernel(
    const int64_t* req, const int32_t* pool, const int64_t* start,
    const int64_t* end, int64_t* out, int batch, int64_t rows,
    int64_t pool_len, uint32_t out_count) {
  static_assert(Bucket == 2 || Bucket == 4 || Bucket == 8 || Bucket == 16,
                "short prefix scan must fit in a MACA row");
  constexpr int CopyLanes = Bucket <= 8 ? 8 : 64;
  const int lane = threadIdx.x;
  const int i = blockIdx.x * (64 / CopyLanes) + lane / CopyLanes;
  const int j = lane % CopyLanes;
  uint32_t meta_length = 0;
  int64_t meta_source = 0;
  if (lane < batch) {
    const int64_t r = req[lane], s = start[lane], e = end[lane];
    // e >= s and e <= pool_len also imply s <= pool_len. Combine the
    // checks into one branch, still validating int64 values before narrowing.
    device_check(r >= 0 && r < rows && s >= 0 && e >= s && e <= pool_len,
                 "invalid request index / interval / negative length");
    meta_length = uint32_t(e - s);
    meta_source = r * pool_len + s;
  }
  const uint32_t n = __shfl_sync(~0ULL, meta_length, i, 64);
  const int64_t source = __shfl_sync(~0ULL, meta_source, i, 64);
  int32_t first = 0;
  if (i < batch && j < n) first = pool[source + j];

  const uint32_t inclusive = short_prefix_sum<Bucket>(meta_length);
  uint32_t total;
  if constexpr (Bucket <= 8) {
    total = cub::READ_LANE(inclusive, Bucket - 1);
  } else {
    total = __shfl_sync(~0ULL, inclusive, Bucket - 1, 64);
  }
  const uint32_t base = __shfl_sync(~0ULL, inclusive - meta_length, i, 64);
  device_check(total == out_count, "output size must equal sum(end-start)");
  // Keep every lane active through the shuffles, including partial batches.
  if (i < batch) {
    if (j < n) out[base + j] = int64_t(first);
    for (uint32_t k = j + CopyLanes; k < n; k += CopyLanes)
      out[base + k] = int64_t(pool[source + k]);
  }
}

// Scan each 16-lane row locally, then add the totals of preceding rows.
// Width is 32 or 64, so only one or two cross-row steps are necessary.
template <int Width>
__device__ __forceinline__ uint32_t wide_prefix_sum(uint32_t value) {
  static_assert(Width == 32 || Width == 64, "expected a wide warp scan");
  const int lane = threadIdx.x;
  const uint32_t local = short_prefix_sum<16>(value);
  const uint32_t row_total = __shfl_sync(~0ULL, local, (lane / 16) * 16 + 15, 64);
  uint32_t totals = row_total;
  const uint32_t previous = __shfl_up_sync(~0ULL, totals, 16, 64);
  if (lane >= 16) totals += previous;
  if constexpr (Width == 64) {
    const uint32_t previous_two = __shfl_up_sync(~0ULL, totals, 32, 64);
    if (lane >= 32) totals += previous_two;
  }
  return local + totals - row_total;
}

// One full warp copies each request, retaining parallelism for long intervals.
// For B > 64, each lane owns adjacent requests 2*lane and 2*lane+1. Scan their
// combined length once, then add the first length for the second request.
// Host dispatch proves B * pool_len <= UINT32_MAX; validation and source
// addresses remain int64. These bucket specializations are compiled AOT.
template <int Bucket>
__global__ void ragged_register_kernel(
    const int64_t* req, const int32_t* pool, const int64_t* start,
    const int64_t* end, int64_t* out, int batch, int64_t rows,
    int64_t pool_len, uint32_t out_count) {
  static_assert(Bucket == 32 || Bucket == 64 || Bucket == 128,
                "expected a large ragged bucket");
  constexpr bool Paired = Bucket == 128;
  constexpr int Width = Paired ? 64 : Bucket;
  constexpr bool Prefetch = !Paired;
  const int lane = threadIdx.x;
  const int i = blockIdx.x;
  const int index = Paired ? 2 * lane : lane;
  uint32_t n0 = 0, n1 = 0;
  int64_t source0 = 0, source1 = 0;
  if (index < batch) {
    const int64_t r = req[index], s = start[index], e = end[index];
    device_check(r >= 0 && r < rows && s >= 0 && e >= s && e <= pool_len,
                 "invalid request index / interval / negative length");
    n0 = uint32_t(e - s);
    source0 = r * pool_len + s;
  }
  if constexpr (Paired) {
    if (index + 1 < batch) {
      const int64_t r = req[index + 1], s = start[index + 1], e = end[index + 1];
      device_check(r >= 0 && r < rows && s >= 0 && e >= s && e <= pool_len,
                   "invalid request index / interval / negative length");
      n1 = uint32_t(e - s);
      source1 = r * pool_len + s;
    }
  }
  const int from = Paired ? i / 2 : i;
  const bool second = Paired && (i & 1);
  const uint32_t n = __shfl_sync(~0ULL, second ? n1 : n0, from, 64);
  const int64_t source = __shfl_sync(~0ULL, second ? source1 : source0, from, 64);
  int32_t first = 0;
  if constexpr (Prefetch) {
    if (uint32_t(lane) < n) first = pool[source + lane];
  }

  const uint32_t inclusive = wide_prefix_sum<Width>(n0 + n1);
  const uint32_t total = __shfl_sync(~0ULL, inclusive, Width - 1, 64);
  const uint32_t meta_base = inclusive - n0 - n1 + (second ? n0 : 0);
  const uint32_t base = __shfl_sync(~0ULL, meta_base, from, 64);
  device_check(total == out_count, "output size must equal sum(end-start)");
  if constexpr (Prefetch) {
    if (uint32_t(lane) < n) out[base + lane] = int64_t(first);
    for (uint32_t j = lane + 64; j < n; j += 64)
      out[base + j] = int64_t(pool[source + j]);
  } else {
    for (uint32_t j = lane; j < n; j += 64)
      out[base + j] = int64_t(pool[source + j]);
  }
}

#endif

struct Sums { int64_t before, total; };
struct AddSums {
  __device__ Sums operator()(Sums a, Sums b) const {
    return {a.before + b.before, a.total + b.total};
  }
};

// General fallback: one CTA per request. Redundant prefixes keep this a single
// launch without global scratch. O(B^2) metadata work; small decode uses the
// bounded register scan above. Grid stride also supports batches beyond grid.x.
__global__ void ragged_general_kernel(
    const int64_t* req, const int32_t* pool, const int64_t* start,
    const int64_t* end, int64_t* out, int64_t batch, int64_t rows,
    int64_t pool_len, int64_t out_count) {
  using Reduce = cub::BlockReduce<Sums, kThreads>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ int64_t base, source, length;
  for (int64_t i = blockIdx.x; i < batch; i += gridDim.x) {
    Sums sums{0, 0};
    for (int64_t j = threadIdx.x; j < batch; j += blockDim.x) {
      const int64_t s = start[j], e = end[j];
      device_check(s >= 0 && s <= pool_len && e >= s && e <= pool_len,
                   "invalid interval / negative length");
      const int64_t n = e - s;
      sums.total += n;
      if (j < i) sums.before += n;
    }
    const Sums result = Reduce(temp).Reduce(sums, AddSums{});
    if (threadIdx.x == 0) {
      device_check(result.total == out_count, "output size must equal sum(end-start)");
      const int64_t r = req[i], s = start[i];
      check_request(r, s, rows, pool_len);
      base = result.before;
      length = end[i] - s;
      source = r * pool_len + s;
    }
    __syncthreads();
    for (int64_t j = threadIdx.x; j < length; j += blockDim.x)
      out[base + j] = int64_t(pool[source + j]);
    __syncthreads();
  }
}
}  // namespace

void assign_extend_cache_locs_uniform(
    const at::Tensor& req, const at::Tensor& pool, const at::Tensor& start,
    at::Tensor out, int64_t pool_len, int64_t draft_token_num) {
  const int64_t batch = check_common(req, pool, start, out, pool_len);
  TORCH_CHECK(draft_token_num >= 0, "draft_token_num must be >= 0");
  TORCH_CHECK(draft_token_num == 0 || batch <= std::numeric_limits<int64_t>::max() / draft_token_num,
              "B * draft_token_num exceeds the int64 indexing range");
  TORCH_CHECK(out.numel() == batch * draft_token_num,
              "out_cache_loc must have shape [B * draft_token_num]");
  if (batch == 0) return;
  const c10::cuda::CUDAGuard guard(pool.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (batch <= 128 && (draft_token_num == 1 || draft_token_num == 5 ||
                       draft_token_num == 6 || draft_token_num == 8)) {
    // A single warp per block avoids a second idle warp for small decode.
    // No grid-stride loop or runtime division is needed in this bounded path.
#define SMALL_UNIFORM(D, LANES) \
    uniform_small_kernel<D, LANES><<<int((batch + 64 / LANES - 1) / (64 / LANES)), 64, 0, stream>>>( \
        req.data_ptr<int64_t>(), pool.data_ptr<int32_t>(), start.data_ptr<int64_t>(), \
        out.data_ptr<int64_t>(), int(batch), pool.size(0), pool_len)
#define DISPATCH_SMALL(D) \
    if (batch <= 16) { SMALL_UNIFORM(D, 8); } else { SMALL_UNIFORM(D, 16); }
    switch (draft_token_num) {
      case 1: DISPATCH_SMALL(1); break;
      case 5: DISPATCH_SMALL(5); break;
      case 6: DISPATCH_SMALL(6); break;
      case 8: DISPATCH_SMALL(8); break;
    }
#undef DISPATCH_SMALL
#undef SMALL_UNIFORM
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const int64_t count = std::max(batch, out.numel());
  const bool padded = draft_token_num == 5 || draft_token_num == 6 || draft_token_num == 8;
  const int64_t needed_blocks = padded ? (batch - 1) / (kThreads / 8) + 1
                                       : (count - 1) / kThreads + 1;
  const int blocks = int(std::min<int64_t>(needed_blocks, 65535));
#define LAUNCH_UNIFORM(D) \
  uniform_kernel<D><<<blocks, kThreads, 0, stream>>>( \
      req.data_ptr<int64_t>(), pool.data_ptr<int32_t>(), start.data_ptr<int64_t>(), \
      out.data_ptr<int64_t>(), batch, pool.size(0), pool_len, draft_token_num)
  switch (draft_token_num) {
    case 1: LAUNCH_UNIFORM(1); break;
    case 5: LAUNCH_UNIFORM(5); break;
    case 6: LAUNCH_UNIFORM(6); break;
    case 8: LAUNCH_UNIFORM(8); break;
    default: LAUNCH_UNIFORM(-1); break;
  }
#undef LAUNCH_UNIFORM
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void assign_extend_cache_locs(
    const at::Tensor& req, const at::Tensor& pool, const at::Tensor& start,
    const at::Tensor& end, at::Tensor out, int64_t pool_len) {
  const int64_t batch = check_common(req, pool, start, out, pool_len);
  check_tensor(end, at::kLong, 1, pool.device(), "end_offset");
  TORCH_CHECK(end.numel() == batch, "end_offset must have shape [B]");
  at::assert_no_overlap(out, end);
  if (batch == 0) {
    TORCH_CHECK(out.numel() == 0, "out_cache_loc must be empty when B=0");
    return;
  }
  const c10::cuda::CUDAGuard guard(pool.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
#ifdef USE_MACA
  if (batch >= 2 && batch <= 128 && out.numel() <= 4096 &&
      pool_len <= int64_t(std::numeric_limits<uint32_t>::max()) / batch) {
#define REGISTER_RAGGED(KERNEL, BUCKET) \
    KERNEL<BUCKET><<<int(batch <= 8 ? (batch + 7) / 8 : batch), 64, 0, stream>>>( \
        req.data_ptr<int64_t>(), pool.data_ptr<int32_t>(), start.data_ptr<int64_t>(), \
        end.data_ptr<int64_t>(), out.data_ptr<int64_t>(), int(batch), pool.size(0), \
        pool_len, uint32_t(out.numel()))
    if (batch <= 2) { REGISTER_RAGGED(ragged_pipeline_kernel, 2); }
    else if (batch <= 4) { REGISTER_RAGGED(ragged_pipeline_kernel, 4); }
    else if (batch <= 8) { REGISTER_RAGGED(ragged_pipeline_kernel, 8); }
    else if (batch <= 16) { REGISTER_RAGGED(ragged_pipeline_kernel, 16); }
    else if (batch <= 32) { REGISTER_RAGGED(ragged_register_kernel, 32); }
    else if (batch <= 64) { REGISTER_RAGGED(ragged_register_kernel, 64); }
    else { REGISTER_RAGGED(ragged_register_kernel, 128); }
#undef REGISTER_RAGGED
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#endif
  if (batch == 1) {
    ragged_single_kernel<<<1, kThreads, 0, stream>>>(
        req.data_ptr<int64_t>(), pool.data_ptr<int32_t>(), start.data_ptr<int64_t>(),
        end.data_ptr<int64_t>(), out.data_ptr<int64_t>(), pool.size(0), pool_len, out.numel());
  } else if (batch >= 16 && batch <= kThreads && out.numel() <= 4096) {
    ragged_warp_kernel<<<int(batch), CUB_PTX_WARP_THREADS, 0, stream>>>(
        req.data_ptr<int64_t>(), pool.data_ptr<int32_t>(), start.data_ptr<int64_t>(),
        end.data_ptr<int64_t>(), out.data_ptr<int64_t>(), batch, pool.size(0), pool_len, out.numel());
  } else if (batch <= 64 && out.numel() <= 4096) {
    ragged_small_kernel<64><<<1, 64, 0, stream>>>(
        req.data_ptr<int64_t>(), pool.data_ptr<int32_t>(), start.data_ptr<int64_t>(),
        end.data_ptr<int64_t>(), out.data_ptr<int64_t>(), batch, pool.size(0), pool_len, out.numel());
  } else {
    ragged_general_kernel<<<int(std::min<int64_t>(batch, 65535)), kThreads, 0, stream>>>(
        req.data_ptr<int64_t>(), pool.data_ptr<int32_t>(), start.data_ptr<int64_t>(),
        end.data_ptr<int64_t>(), out.data_ptr<int64_t>(), batch, pool.size(0), pool_len, out.numel());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
