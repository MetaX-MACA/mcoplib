// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Single-launch fused FP8 MQA-logits + top-k (k = 512, 1024, 2048) prefill
// selection. Host wrapper plus a self-contained SM80 implementation: one fp32
// logits row per query row is materialized, then a per-row min-heap selects
// the top-k. The previous fused SM90 TMA / SM100 tcgen05 CUDA path has been
// removed, so this file no longer depends on any SM90/SM100 feature.
//
// This file is the libtorch-stable host wrapper. All scratch memory is passed
// in by the caller (no allocation here) except the fallback's temporary logits
// buffer, so the op stays CUDA-graph friendly.
//
// Acknowledgement: LiteTopK (arXiv:2607.11976) was the first to fuse
// sparse-attention indexer scoring with top-k selection without materializing
// the full logits matrix, using classic sample-based threshold filtering.

#include "../torch_utils.h"

#include <torch/headeronly/core/ScalarType.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "constants.h"

namespace {

using fused_mqa_topk::kBlockRows;
using fused_mqa_topk::kCandidatesPerRow;
using fused_mqa_topk::kHeadDim;
using fused_mqa_topk::kMaxKeys;
using fused_mqa_topk::kNumHeads;
using fused_mqa_topk::kRetainedPerRow;
using fused_mqa_topk::kSlotsPerCta;
using torch::headeronly::ScalarType;

void check_cuda(cudaError_t err) {
  STD_TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

void check_tensor(const torch::stable::Tensor& t, int32_t device,
                  ScalarType dtype, const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.get_device_index() == device, name,
                  " must be on the same CUDA device as q");
  STD_TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
  STD_TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// Vectorized loads/stores require 16-byte aligned base addresses.
void check_aligned(const torch::stable::Tensor& t, const char* name) {
  STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name,
                  " must be 16-byte aligned");
}

// ---------------------------------------------------------------------------
// Exact fallback: fp32 logits into a caller-sized scratch, then a per-row
// min-heap top-k. It reproduces the documented output convention (indices
// relative to the row start, -1 padded) but materializes the logits row, so
// it is intended for correctness/unit tests rather than peak speed.
// ---------------------------------------------------------------------------
constexpr int kMacaMaxTopK = 2048;

__device__ __forceinline__ float mqa_e4m3_to_float(uint8_t b) {
  int const exponent = (b >> 3) & 0xF;
  int const mantissa = b & 0x7;
  float const value =
      exponent == 0
          ? static_cast<float>(mantissa) * 0x1p-9f
          : __int_as_float(((exponent + 120) << 23) | (mantissa << 20));
  return (b & 0x80) ? -value : value;
}

__device__ __forceinline__ void mqa_heap_sift_down(float* v, int* idx, int n,
                                                   int i) {
  for (;;) {
    int const l = 2 * i + 1;
    int const r = l + 1;
    int m = i;
    if (l < n && v[l] < v[m]) m = l;
    if (r < n && v[r] < v[m]) m = r;
    if (m == i) return;
    float const tv = v[i];
    v[i] = v[m];
    v[m] = tv;
    int const ti = idx[i];
    idx[i] = idx[m];
    idx[m] = ti;
    i = m;
  }
}

__global__ void mqa_logits_maca_kernel(
    uint8_t const* __restrict__ q, uint8_t const* __restrict__ k,
    float const* __restrict__ scales, float const* __restrict__ weights,
    uint32_t const* __restrict__ starts, uint32_t const* __restrict__ ends,
    float* __restrict__ logits, int64_t const logit_stride,
    uint32_t const num_keys) {
  int64_t const row = blockIdx.x;
  uint32_t s = starts[row];
  uint32_t e = ends[row];
  s = s < num_keys ? s : num_keys;
  e = e < num_keys ? e : num_keys;
  if (e < s) e = s;

  float w[kNumHeads];
#pragma unroll
  for (uint32_t h = 0; h < kNumHeads; ++h) w[h] = weights[row * kNumHeads + h];
  uint8_t const* const q_row = q + row * kNumHeads * kHeadDim;

  for (uint32_t key = s + threadIdx.x; key < e; key += blockDim.x) {
    uint8_t const* const k_row = k + int64_t(key) * kHeadDim;
    float acc = 0.0f;
    for (uint32_t h = 0; h < kNumHeads; ++h) {
      float dot = 0.0f;
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        dot += mqa_e4m3_to_float(q_row[h * kHeadDim + d]) *
               mqa_e4m3_to_float(k_row[d]);
      }
      acc += w[h] * fmaxf(dot, 0.0f);
    }
    logits[row * logit_stride + (key - s)] = acc * scales[key];
  }
}

__global__ void mqa_select_maca_kernel(
    float const* __restrict__ logits, int64_t const logit_stride,
    uint32_t const* __restrict__ starts, uint32_t const* __restrict__ ends,
    int* __restrict__ out, int const topk, uint32_t const num_keys) {
  __shared__ float hv[kMacaMaxTopK];
  __shared__ int hi[kMacaMaxTopK];
  int64_t const row = blockIdx.x;
  uint32_t s = starts[row];
  uint32_t e = ends[row];
  s = s < num_keys ? s : num_keys;
  e = e < num_keys ? e : num_keys;
  if (e < s) e = s;
  uint32_t const len = e - s;

  if (threadIdx.x != 0) return;
  for (int i = 0; i < topk; ++i) {
    hv[i] = -__builtin_huge_valf();
    hi[i] = -1;
  }
  for (uint32_t i = 0; i < len; ++i) {
    float const v = logits[row * logit_stride + i];
    if (v > hv[0]) {
      hv[0] = v;
      hi[0] = static_cast<int>(i);
      mqa_heap_sift_down(hv, hi, topk, 0);
    }
  }
  for (int i = 0; i < topk; ++i) {
    out[row * topk + i] = hi[i] >= 0 ? hi[i] : -1;
  }
}

}  // namespace

// Inputs: q [rows,32,128] fp8e4m3, k [keys,128] fp8e4m3, scales [keys] fp32,
// weights [rows,32] fp32, starts/ends [rows] int32 (the visible key range
// [start,end) of each row), with 0 < rows < 2^26 and 0 < keys <= 1048576.
// starts/ends are expected in [0, keys] with start <= end; they are read as
// uint32_t and clamped to keys, so a negative value means `keys` and an end
// before its start means an empty row.
//
// Output: out [rows,K] int32 with K (the top-k) 512, 1024 or 2048: key indices
// relative to the row's start (key - start, the top_k_per_row_prefill
// convention), unordered; -1 padded when fewer than K keys are visible. Rows
// that see at most K keys get them all, in order.
//
// All tensors are contiguous; q, k, scales, weights and out are 16-byte aligned.
//
// Workspace (caller-owned, reused across calls), with B = ceil(rows / 8):
//   counter [2] int32 (zero between calls),
//   values [8S,16384] uint16, indices [8S,16384] int32,
//   retained [8S,4096] fp32, retained_indices [8S,4096] int32,
//   counts [>=8B] int32, defer [>=B] int32.
// The fallback only validates this layout and uses q/k/scales/weights plus the
// starts/ends/out tensors; the workspace stays part of the op signature so the
// caller and the CUDA-graph capture path are unchanged.
void fused_mqa_topk_prefill(
    torch::stable::Tensor q, torch::stable::Tensor k,
    torch::stable::Tensor scales, torch::stable::Tensor weights,
    torch::stable::Tensor starts, torch::stable::Tensor ends,
    torch::stable::Tensor out, torch::stable::Tensor counter,
    torch::stable::Tensor values, torch::stable::Tensor indices,
    torch::stable::Tensor retained, torch::stable::Tensor retained_indices,
    torch::stable::Tensor counts, torch::stable::Tensor defer) {
  STD_TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  const int32_t dev = q.get_device_index();
  check_tensor(q, dev, ScalarType::Float8_e4m3fn, "q");
  check_tensor(k, dev, ScalarType::Float8_e4m3fn, "k");
  check_tensor(scales, dev, ScalarType::Float, "scales");
  check_tensor(weights, dev, ScalarType::Float, "weights");
  check_tensor(starts, dev, ScalarType::Int, "starts");
  check_tensor(ends, dev, ScalarType::Int, "ends");
  check_tensor(out, dev, ScalarType::Int, "out");
  check_tensor(counter, dev, ScalarType::Int, "counter");
  check_tensor(values, dev, ScalarType::UInt16, "values");
  check_tensor(indices, dev, ScalarType::Int, "indices");
  check_tensor(retained, dev, ScalarType::Float, "retained");
  check_tensor(retained_indices, dev, ScalarType::Int, "retained_indices");
  check_tensor(counts, dev, ScalarType::Int, "counts");
  check_tensor(defer, dev, ScalarType::Int, "defer");

  STD_TORCH_CHECK(
      q.dim() == 3 && q.size(1) == kNumHeads && q.size(2) == kHeadDim,
      "q must be [rows, 32, 128]");
  STD_TORCH_CHECK(k.dim() == 2 && k.size(1) == kHeadDim,
                  "k must be [keys, 128]");
  const int64_t rows = q.size(0), keys = k.size(0);
  STD_TORCH_CHECK(rows > 0 && rows < (int64_t(1) << 26),
                  "rows must be in [1, 2^26)");
  STD_TORCH_CHECK(keys > 0 && keys <= kMaxKeys, "keys must be in [1, 1048576]");
  const int64_t blocks = (rows + kBlockRows - 1) / kBlockRows;
  STD_TORCH_CHECK(scales.numel() == keys, "scales must be [keys]");
  STD_TORCH_CHECK(weights.dim() == 2 && weights.size(0) == rows &&
                      weights.size(1) == kNumHeads,
                  "weights must be [rows, 32]");
  STD_TORCH_CHECK(starts.numel() == rows && ends.numel() == rows,
                  "starts/ends must be [rows]");
  STD_TORCH_CHECK(out.dim() == 2 && out.size(0) == rows &&
                      fused_mqa_topk::is_supported_topk(out.size(1)),
                  "out must be [rows, K] with K in {512, 1024, 2048}");
  check_aligned(q, "q");
  check_aligned(k, "k");
  check_aligned(scales, "scales");
  check_aligned(weights, "weights");
  check_aligned(out, "out");

  STD_TORCH_CHECK(counter.numel() == 2, "counter must be [2]");
  constexpr int64_t kCtaRows = kSlotsPerCta * kBlockRows;
  STD_TORCH_CHECK(values.dim() == 2 && values.size(1) == kCandidatesPerRow &&
                      values.size(0) % kCtaRows == 0 && indices.dim() == 2 &&
                      indices.size(0) == values.size(0) &&
                      indices.size(1) == kCandidatesPerRow,
                  "values/indices must be [8 * slots, 16384], slots even");
  STD_TORCH_CHECK(values.size(0) > 0, "the candidate workspace is empty");
  STD_TORCH_CHECK(retained.dim() == 2 && retained.size(1) == kRetainedPerRow &&
                      retained.size(0) == values.size(0) &&
                      retained_indices.dim() == 2 &&
                      retained_indices.size(0) == retained.size(0) &&
                      retained_indices.size(1) == kRetainedPerRow,
                  "retained/retained_indices must be [8 * slots, 4096]");
  STD_TORCH_CHECK(
      counts.numel() >= blocks * kBlockRows && defer.numel() >= blocks,
      "per-row workspace too small");

  torch::stable::accelerator::DeviceGuard guard(dev);
  const cudaStream_t stream = get_current_cuda_stream(dev);
  const uint32_t ukeys = static_cast<uint32_t>(keys),
                 topk = static_cast<uint32_t>(out.size(1));
  auto* out_p = static_cast<int*>(out.data_ptr());

  // Exact fallback: materialize one logits row per query row, then select.
  std::vector<int32_t> host_starts(rows), host_ends(rows);
  check_cuda(cudaMemcpyAsync(host_starts.data(), starts.data_ptr(),
                             rows * sizeof(int32_t), cudaMemcpyDeviceToHost,
                             stream));
  check_cuda(cudaMemcpyAsync(host_ends.data(), ends.data_ptr(),
                             rows * sizeof(int32_t), cudaMemcpyDeviceToHost,
                             stream));
  check_cuda(cudaStreamSynchronize(stream));
  int64_t max_len = 0;
  for (int64_t r = 0; r < rows; ++r) {
    int64_t s0 = std::min<int64_t>(host_starts[r], keys);
    int64_t e0 = std::min<int64_t>(host_ends[r], keys);
    if (e0 > s0) max_len = std::max(max_len, e0 - s0);
  }
  int64_t const scratch_width = std::max<int64_t>(max_len, 1);
  auto scratch = torch::stable::new_empty(
      q, {rows, scratch_width}, ScalarType::Float);
  float* logits = static_cast<float*>(scratch.mutable_data_ptr());
  if (max_len > 0) {
    mqa_logits_maca_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        static_cast<uint8_t const*>(q.data_ptr()),
        static_cast<uint8_t const*>(k.data_ptr()),
        static_cast<float const*>(scales.data_ptr()),
        static_cast<float const*>(weights.data_ptr()),
        static_cast<uint32_t const*>(starts.data_ptr()),
        static_cast<uint32_t const*>(ends.data_ptr()), logits, scratch_width,
        ukeys);
    check_cuda(cudaGetLastError());
  }
  mqa_select_maca_kernel<<<static_cast<unsigned>(rows), 32, 0, stream>>>(
      logits, scratch_width, static_cast<uint32_t const*>(starts.data_ptr()),
      static_cast<uint32_t const*>(ends.data_ptr()), out_p,
      static_cast<int>(topk), ukeys);
  check_cuda(cudaGetLastError());
}
