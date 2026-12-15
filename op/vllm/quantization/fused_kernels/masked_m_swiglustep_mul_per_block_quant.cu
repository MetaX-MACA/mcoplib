#include "ops.h"
#include "torch_utils.h"
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <limits>

namespace {
constexpr int kGroup = 128;
constexpr int kLanes = 16;
constexpr int kThreads = 64;
constexpr int kGroupsPerBlock = kThreads / kLanes;
constexpr int kParts = 16;

__device__ __forceinline__ float reciprocal(float x) {
#ifdef USE_MACA
  return __builtin_mxc_rcpf(x);
#else
  return __frcp_rn(x);
#endif
}

// The usual path packs four groups into a block. For one token, use two
// 32-lane groups per block and reuse token parts 0/1 to cover the same tile.
// Both paths read counts on the device and retain the same fixed launch grid.
template <int Lanes, bool HasShared, bool Vectorized, typename Index>
__device__ __forceinline__ void process_groups(
    const __nv_bfloat16* __restrict__ input,
    __nv_fp8_e4m3* __restrict__ q, float* __restrict__ scales,
    Index capacity, int hidden, Index stride_e, Index stride_t, Index stride_h,
    float limit, int shared_expert, float shared_limit,
    int e, int group_base, int part, Index count, int groups) {
  const int group = group_base + threadIdx.x / Lanes;
  if (group >= groups) return;
  const int lane = threadIdx.x % Lanes;
  const bool shared = HasShared && e == shared_expert;
  const float clamp_limit = shared ? shared_limit : limit;
  for (Index t = part; t < count; t += kParts) {
    float values[kGroup / Lanes];
    float amax = 0.0f;
    const Index base = e * stride_e + t * stride_t;
    const int first_col = group * kGroup + lane * (kGroup / Lanes);
    using InputPack = std::conditional_t<Lanes == 16, float4, float2>;
    InputPack gate_pack, up_pack;
    if constexpr (Vectorized) {
      gate_pack = *reinterpret_cast<const InputPack*>(input + base + first_col);
      up_pack = *reinterpret_cast<const InputPack*>(input + base + hidden + first_col);
    }
#pragma unroll
    for (int i = 0; i < kGroup / Lanes; ++i) {
      const int col = first_col + i;
      float gate, up;
      if constexpr (Vectorized) {
        gate = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&gate_pack)[i]);
        up = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&up_pack)[i]);
      } else {
        gate = __bfloat162float(input[base + Index(col) * stride_h]);
        up = __bfloat162float(input[base + (Index(hidden) + col) * stride_h]);
      }
      // Match tl.exp and separate reciprocal and multiply operations.
      // Ordinary FP32 division preserves subnormal reciprocals. Compiler FMA
      // avoids the per-operation rounding-mode CSR traffic of __fmaf_rn.
      gate = __builtin_fmaf(gate, 1.0f / (1.0f + __builtin_expf(-gate)), 0.0f);
      if (!shared || clamp_limit > 0.0f) {
        gate = fminf(gate, clamp_limit);
        up = fminf(fmaxf(up, -clamp_limit), clamp_limit);
      }
      // Triton MACA lowers these multiplies to packed FMA with +0,
      // including its +0 result for an exact negative-zero product.
      float value = __builtin_fmaf(gate, up, 0.0f);
      if (shared) value = __bfloat162float(__float2bfloat16_rn(value));
      values[i] = value;
      amax = fmaxf(amax, fabsf(value));
    }
#pragma unroll
    for (int delta = Lanes / 2; delta; delta /= 2)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, delta, Lanes));
    const float scale = shared
        ? __fdiv_rn(fmaxf(amax, 1.0f / 512.0f), 448.0f)
        : fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    if (lane == 0) scales[(Index(e) * groups + group) * capacity + t] = scale;
    const float inv_scale = reciprocal(scale);
    using OutputPack = std::conditional_t<Lanes == 16, uint2, uint32_t>;
    OutputPack packed;
#pragma unroll
    for (int v = 0; v < kGroup / Lanes / 4; ++v) {
      float4 out;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float value = shared ? __fdiv_rn(values[v * 4 + i], scale)
            : __builtin_fmaf(values[v * 4 + i], inv_scale, 0.0f);
        reinterpret_cast<float*>(&out)[i] = fminf(fmaxf(value, -448.0f), 448.0f);
      }
#ifdef USE_MACA
      using Float4 = float __attribute__((ext_vector_type(4)));
      const Float4 vec = {out.x, out.y, out.z, out.w};
      reinterpret_cast<uint32_t*>(&packed)[v] = __builtin_mxc_cvt_pk4_f32tof8(vec);
#else
      reinterpret_cast<uint32_t*>(&packed)[v] = __nv_fp8x4_e4m3(out).__x;
#endif
    }
    *reinterpret_cast<OutputPack*>(q + (Index(e) * capacity + t) * hidden + first_col) = packed;
  }
}

template <bool HasShared, bool Vectorized, int Experts = 0, typename Index = int64_t>
__global__ void masked_m_swiglustep_fp8_kernel(
    const __nv_bfloat16* __restrict__ input,
    const int32_t* __restrict__ counts, __nv_fp8_e4m3* __restrict__ q,
    float* __restrict__ scales, Index capacity, int hidden,
    Index stride_e, Index stride_t, Index stride_h,
    Index stride_counts, float limit, int shared_expert, float shared_limit) {
  const int groups = Experts ? 12 : hidden / kGroup;
  int e, group_base, part;
  if constexpr (Experts > 0) {
    constexpr int tiles = 12 / kGroupsPerBlock;
    constexpr int expert_tiles = Experts * tiles;
    part = blockIdx.x / expert_tiles;
    const int tile = blockIdx.x % expert_tiles;
    e = tile / tiles;
    group_base = (tile % tiles) * kGroupsPerBlock;
  } else {
    e = blockIdx.y;
    group_base = blockIdx.x * kGroupsPerBlock;
    part = blockIdx.z;
  }
  const Index count = min(capacity, max(Index(0), Index(counts[e * stride_counts])));
  // Generic T=1 launches only one token part; retain its four-group path.
  if (count == 1 && capacity >= 2) {
    if (part >= 2) return;
    process_groups<32, HasShared, Vectorized>(input, q, scales, capacity, hidden,
        stride_e, stride_t, stride_h, limit, shared_expert, shared_limit,
        e, group_base + part * 2, 0, count, groups);
  } else {
    process_groups<16, HasShared, Vectorized>(input, q, scales, capacity, hidden,
        stride_e, stride_t, stride_h, limit, shared_expert, shared_limit,
        e, group_base, part, count, groups);
  }
}

// Stable-ABI equivalent of the reachable-offset check, with overflow-safe math.
bool can_use_32bit_index_math(const torch::stable::Tensor& tensor) {
  constexpr int64_t bound = std::numeric_limits<int32_t>::max();
  if (tensor.numel() >= bound) return false;
  const auto sizes = tensor.sizes();
  const auto strides = tensor.strides();
  int64_t offset = 0;
  for (size_t d = 0; d < sizes.size(); ++d) {
    if (strides[d] < 0) return false;
    if (sizes[d] > 1) {
      if (strides[d] > (bound - 1 - offset) / (sizes[d] - 1)) return false;
      offset += (sizes[d] - 1) * strides[d];
    }
  }
  return true;
}
}  // namespace

std::tuple<torch::stable::Tensor, torch::stable::Tensor> masked_m_swiglustep_mul_per_block_quant(
    const torch::stable::Tensor& y, const torch::stable::Tensor& counts, double limit,
    int64_t group_size, int64_t shared_expert,
    std::optional<double> shared_limit) {
  STD_TORCH_CHECK(y.is_cuda() && counts.is_cuda(), "y and counts must be CUDA tensors");
  STD_TORCH_CHECK(y.device() == counts.device(), "y and counts must be on the same device");
  STD_TORCH_CHECK(y.scalar_type() == torch::headeronly::ScalarType::BFloat16, "y must be BF16");
  STD_TORCH_CHECK(y.dim() == 3, "y must have shape (E, T, 2H)");
  STD_TORCH_CHECK(counts.scalar_type() == torch::headeronly::ScalarType::Int && counts.dim() == 1 &&
              counts.size(0) == y.size(0), "counts must be INT32 with shape (E,)");
  STD_TORCH_CHECK(group_size == kGroup, "group_size must be 128");
  STD_TORCH_CHECK(y.size(2) > 0 && y.size(2) % (2 * kGroup) == 0,
              "input width must be a positive multiple of 256");
  STD_TORCH_CHECK(y.size(2) <= std::numeric_limits<int>::max(), "hidden dimension too large");
  STD_TORCH_CHECK(y.size(0) <= 65535, "too many experts for launch grid");
  STD_TORCH_CHECK(shared_expert >= -1 && shared_expert < y.size(0),
              "shared_expert must be -1 or a valid expert index");
  const double shared_lim = shared_limit.value_or(7.0);
  STD_TORCH_CHECK(std::isfinite(limit) && limit >= 0 &&
              limit <= std::numeric_limits<float>::max(), "limit must be finite and nonnegative");
  STD_TORCH_CHECK(std::isfinite(shared_lim) && std::abs(shared_lim) <= std::numeric_limits<float>::max(),
              "shared_limit must be finite");
  const torch::stable::accelerator::DeviceGuard guard(y.get_device_index());
  const int64_t experts = y.size(0), capacity = y.size(1), hidden = y.size(2) / 2;
  const int64_t groups = hidden / kGroup;
  auto q = torch::stable::empty({experts, capacity, hidden},
      torch::headeronly::ScalarType::Float8_e4m3fn, std::nullopt, y.device());
  const int64_t scale_sizes[] = {experts, capacity, groups};
  const int64_t scale_strides[] = {capacity * groups, 1, capacity};
  AtenTensorHandle scale_handle = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(
      3, scale_sizes, scale_strides, aoti_torch_dtype_float32(),
      aoti_torch_device_type_cuda(), y.get_device_index(), &scale_handle));
  torch::stable::Tensor scales(scale_handle);
  if (experts == 0 || capacity == 0) return {q, scales};
  // Check reachable offsets as well as sizes: strided views can exceed INT32.
  // The generic kernel keeps 64-bit indexing when any tensor fails the check.
  const bool index32 = can_use_32bit_index_math(y) &&
      can_use_32bit_index_math(counts) &&
      can_use_32bit_index_math(q) && can_use_32bit_index_math(scales);
  const bool specialized = hidden == 1536 && (experts == 11 || experts == 12) && index32;
  const dim3 grid = specialized
      ? dim3(experts * (12 / kGroupsPerBlock) * kParts)
      : dim3((groups + kGroupsPerBlock - 1) / kGroupsPerBlock, experts,
             std::min(int64_t(kParts), capacity));
  const auto stream = get_current_cuda_stream(y.get_device_index());
  const bool vectorized = y.stride(2) == 1 && y.stride(0) % 8 == 0 &&
      y.stride(1) % 8 == 0 && reinterpret_cast<uintptr_t>(y.const_data_ptr()) % 16 == 0;
#define KERNEL(SHARED, VEC, E) \
  masked_m_swiglustep_fp8_kernel<SHARED, VEC, E, std::conditional_t<(E > 0), int32_t, int64_t>><<<grid, kThreads, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(y.const_data_ptr()), counts.const_data_ptr<int32_t>(), \
      reinterpret_cast<__nv_fp8_e4m3*>(q.mutable_data_ptr()), scales.mutable_data_ptr<float>(), \
      capacity, hidden, y.stride(0), y.stride(1), y.stride(2), counts.stride(0), \
      float(limit), int(shared_expert), float(shared_lim))
#define LAUNCH(SHARED, VEC) \
  if (specialized && experts == 11) { KERNEL(SHARED, VEC, 11); } \
  else if (specialized && experts == 12) { KERNEL(SHARED, VEC, 12); } \
  else { KERNEL(SHARED, VEC, 0); }
  if (shared_expert >= 0) {
    if (vectorized) { LAUNCH(true, true); } else { LAUNCH(true, false); }
  } else {
    if (vectorized) { LAUNCH(false, true); } else { LAUNCH(false, false); }
  }
#undef LAUNCH
#undef KERNEL
  const cudaError_t error = cudaGetLastError();
  STD_TORCH_CHECK(error == cudaSuccess, "masked_m_swiglustep kernel launch failed: ",
                  cudaGetErrorString(error));
  return {q, scales};
}
