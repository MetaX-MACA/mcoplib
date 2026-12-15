// SPDX-License-Identifier: Apache-2.0
// Native Step5 fusion, adapted from the Jira MACA prototype.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <limits>
#include "ops.h"
#include <torch/csrc/stable/library.h>
#include "torch_utils.h"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

using bf16 = __nv_bfloat16;

namespace step5_fp8_cache {

constexpr int kHeadDim = 192;
constexpr int kVecElems = 8;
constexpr int kThreadsPerHead = 4;
constexpr int kVPT = kHeadDim / kVecElems / kThreadsPerHead;  // 6

struct Params {
  const bf16* qkv;
  const float* q_weight;
  const float* k_weight;
  const bf16* cos;
  const bf16* sin;
  const int64_t* positions;
  const int64_t* slots;
  uint8_t* q_out;
  uint8_t* cache;
  int64_t max_slots;
  int num_tokens;
  int total_units;
  const float* q_scale;
  const float* k_scale;
  const float* v_scale;
  float eps;
  float norm_bias;
};

template <int Width>
__device__ __forceinline__ float subgroup_reduce_sum(float v) {
#pragma unroll
  for (int off = Width / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, off, Width);
  }
  return v;
}

// Convert all four lanes of the C600 native FP8 instruction. The prototype
// used its two-value wrapper, leaving half of each instruction unused.
__device__ __forceinline__ uint32_t cvt_e4m3x4(float2 a, float2 b, float inv) {
#if defined(__MACA_ARCH__)
  using v4f32 = float __attribute__((ext_vector_type(4)));
  v4f32 v = {a.x * inv, a.y * inv, b.x * inv, b.y * inv};
#if __MACA_ARCH__ >= 1600 && __MACA_ARCH__ < 1700
  return __builtin_mxc_cvt_pk4_f32tof8_cfg(
      v, _MACA_FROUND_TO_NEAREST_EVEN, _MACA_DENORMAL_FLUSH_NONE,
      _MACA_SRC_NO_MODIFIER, false, true);
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (v[i] > 448.f) v[i] = 448.f;
    else if (v[i] < -448.f) v[i] = -448.f;
  }
  return __builtin_mxc_cvt_pk4_f32tof8(v);
#endif
#else
  const auto lo = __nv_cvt_float2_to_fp8x2(
      make_float2(a.x * inv, a.y * inv), __NV_SATFINITE, __NV_E4M3);
  const auto hi = __nv_cvt_float2_to_fp8x2(
      make_float2(b.x * inv, b.y * inv), __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#endif
}

__device__ __forceinline__ uint2 quant_vec(const uint4& v, float inv) {
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
  return make_uint2(cvt_e4m3x4(__bfloat1622float2(pairs[0]),
                             __bfloat1622float2(pairs[1]), inv),
                    cvt_e4m3x4(__bfloat1622float2(pairs[2]),
                             __bfloat1622float2(pairs[3]), inv));
}

__device__ __forceinline__ void rotate_vec_pair(uint4& a, uint4& b,
                                                const uint4& cs,
                                                const uint4& sn) {
  unsigned int* aw = reinterpret_cast<unsigned int*>(&a);
  unsigned int* bw = reinterpret_cast<unsigned int*>(&b);
  const unsigned int* cw = reinterpret_cast<const unsigned int*>(&cs);
  const unsigned int* sw = reinterpret_cast<const unsigned int*>(&sn);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float2 y0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(aw + w));
    const float2 y1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bw + w));
    const float2 cf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cw + w));
    const float2 sf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sw + w));
    const float2 r0 =
        make_float2(y0.x * cf.x - y1.x * sf.x, y0.y * cf.y - y1.y * sf.y);
    const float2 r1 =
        make_float2(y0.x * sf.x + y1.x * cf.x, y0.y * sf.y + y1.y * cf.y);
    *reinterpret_cast<__nv_bfloat162*>(aw + w) = __float22bfloat162_rn(r0);
    *reinterpret_cast<__nv_bfloat162*>(bw + w) = __float22bfloat162_rn(r1);
  }
}

template <int RP, int HPT, int BLOCK_THREADS, bool STAGE_W>
__global__ __launch_bounds__(BLOCK_THREADS) void step5_kernel(const Params p) {
  constexpr int kUnitsPerBlock = BLOCK_THREADS / kThreadsPerHead;
  constexpr int kPPT = RP / 8 / kThreadsPerHead;

  __shared__ uint4 s_qw4[48];
  __shared__ uint4 s_kw4[48];

  const int unit = blockIdx.x * kUnitsPerBlock + (threadIdx.x >> 2);
  const int lane = static_cast<int>(threadIdx.x) & (kThreadsPerHead - 1);

  if constexpr (STAGE_W) {
    const uint4* g_qw4 = reinterpret_cast<const uint4*>(p.q_weight);
    const uint4* g_kw4 = reinterpret_cast<const uint4*>(p.k_weight);
    for (int i = static_cast<int>(threadIdx.x); i < 48;
         i += BLOCK_THREADS) {
      s_qw4[i] = g_qw4[i];
      s_kw4[i] = g_kw4[i];
    }
    __syncthreads();
  }

  if (unit >= p.total_units) return;
  // Schedule all Q heads first, then all K heads, then all V heads. Packed
  // input rows are unchanged. Unlike token-major scheduling, most blocks now
  // follow a single Q/K/V branch and do not mix V stores with Norm/RoPE work.
  constexpr int KVH = HPT / 18;
  constexpr int QH = HPT - 2 * KVH;
  const int q_units = p.num_tokens * QH;
  const int kv_units = p.num_tokens * KVH;
  const bool is_q = unit < q_units;
  const bool is_v = unit >= q_units + kv_units;
  const int head_unit = is_q ? unit : unit - q_units - (is_v ? kv_units : 0);
  const int token = is_q ? head_unit / QH : head_unit / KVH;
  const int local_head = is_q ? head_unit % QH : QH + (is_v ? KVH : 0) + head_unit % KVH;

  const bf16* head_in =
      p.qkv + static_cast<int64_t>(token) * HPT * kHeadDim + local_head * kHeadDim;
  const uint4* in4 = reinterpret_cast<const uint4*>(head_in);

  uint4 vin[kVPT];
#pragma unroll
  for (int r = 0; r < kVPT; ++r) {
    vin[r] = in4[lane + r * kThreadsPerHead];
  }

  uint8_t* dst = nullptr;
  if (is_q) {
    dst = p.q_out + static_cast<int64_t>(token) * QH * kHeadDim + local_head * kHeadDim;
  } else {
    const int64_t slot = p.slots[token];
    if (slot >= 0 && slot < p.max_slots) {
      // Contiguity makes (slot/page, slot%page) exactly slot in the
      // flattened [blocks,page] axis, including non-power-of-two pages.
      const int kv_head = head_unit % KVH;
      dst = p.cache + ((is_v ? p.max_slots : 0) + slot) * KVH * kHeadDim +
            kv_head * kHeadDim;
    }
  }

  // Invalid KV slots do not suppress Q output. Entire four-lane groups exit.
  if (!is_q && dst == nullptr) return;

  if (is_v) {
    if (dst != nullptr) {
      const float inv = 1.0f / *p.v_scale;
#pragma unroll
      for (int r = 0; r < kVPT; ++r) {
        const uint2 packed = quant_vec(vin[r], inv);
        *reinterpret_cast<uint2*>(dst + (lane + r * kThreadsPerHead) * kVecElems) =
            packed;
      }
    }
    return;
  }

  float ss = 0.0f;
#pragma unroll
  for (int r = 0; r < kVPT; ++r) {
    const unsigned int* vw = reinterpret_cast<const unsigned int*>(&vin[r]);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float2 f =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vw + w));
      ss += f.x * f.x + f.y * f.y;
    }
  }
  ss = subgroup_reduce_sum<kThreadsPerHead>(ss);
  const float inv_rms = rsqrtf(ss / static_cast<float>(kHeadDim) + p.eps);

  const int64_t pos = p.positions[token];
  uint4 cs[kPPT > 0 ? kPPT : 1];
  uint4 sn[kPPT > 0 ? kPPT : 1];
  if constexpr (kPPT > 0) {
    const bf16* cos_row = p.cos + pos * RP;
    const bf16* sin_row = p.sin + pos * RP;
#pragma unroll
    for (int i = 0; i < kPPT; ++i) {
      const int v0 = lane + i * kThreadsPerHead;
      cs[i] = *reinterpret_cast<const uint4*>(cos_row + v0 * kVecElems);
      sn[i] = *reinterpret_cast<const uint4*>(sin_row + v0 * kVecElems);
    }
  }

  const uint4* w4;
  if constexpr (STAGE_W) {
    w4 = is_q ? s_qw4 : s_kw4;
  } else {
    w4 = is_q ? reinterpret_cast<const uint4*>(p.q_weight)
              : reinterpret_cast<const uint4*>(p.k_weight);
  }

#pragma unroll
  for (int r = 0; r < kVPT; ++r) {
    const int widx = (lane + r * kThreadsPerHead) * 2;
    const uint4 wa = w4[widx];
    const uint4 wb = w4[widx + 1];
    const float* fa = reinterpret_cast<const float*>(&wa);
    const float* fb = reinterpret_cast<const float*>(&wb);
    float w[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = fa[i];
      w[i + 4] = fb[i];
    }
    unsigned int* vw = reinterpret_cast<unsigned int*>(&vin[r]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 x =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vw + i));
      const float2 yv =
          make_float2(x.x * inv_rms * (w[2 * i] + p.norm_bias),
                      x.y * inv_rms * (w[2 * i + 1] + p.norm_bias));
      *reinterpret_cast<__nv_bfloat162*>(vw + i) = __float22bfloat162_rn(yv);
    }
  }

  if constexpr (kPPT > 0) {
#pragma unroll
    for (int i = 0; i < kPPT; ++i) {
      rotate_vec_pair(vin[i], vin[i + kPPT], cs[i], sn[i]);
    }
  }

  if (dst == nullptr) return;
  const float inv = 1.0f / *(is_q ? p.q_scale : p.k_scale);
#pragma unroll
  for (int r = 0; r < kVPT; ++r) {
    const uint2 packed = quant_vec(vin[r], inv);
    *reinterpret_cast<uint2*>(dst + (lane + r * kThreadsPerHead) * kVecElems) =
        packed;
  }
}

}  // namespace step5_fp8_cache

namespace step5_fp8_cache {
// The boxed frame owns the input handles, including on validation errors.
struct OwnedTensorHandle {
  explicit OwnedTensorHandle(AtenTensorHandle value = nullptr) : handle(value) {}
  OwnedTensorHandle(const OwnedTensorHandle&) = delete;
  OwnedTensorHandle& operator=(const OwnedTensorHandle&) = delete;
  ~OwnedTensorHandle() {
    if (handle) aoti_torch_delete_tensor_object(handle);
  }
  AtenTensorHandle release() {
    const auto result = handle;
    handle = nullptr;
    return result;
  }
  AtenTensorHandle handle;
};

// Borrowed views use the stable C ABI without per-input shared_ptr allocation.
struct TensorView {
  AtenTensorHandle handle;
  AtenTensorHandle get() const { return handle; }
  bool is_cuda() const {
    int32_t value;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_type(handle, &value));
    return value == aoti_torch_device_type_cuda();
  }
  int get_device_index() const {
    int32_t value;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_index(handle, &value));
    return value;
  }
  bool is_contiguous() const {
    bool value;
    TORCH_ERROR_CODE_CHECK(aoti_torch_is_contiguous(handle, &value));
    return value;
  }
  int64_t numel() const {
    int64_t value;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_numel(handle, &value));
    return value;
  }
  int64_t dim() const {
    int64_t value;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_dim(handle, &value));
    return value;
  }
  int64_t size(int64_t index) const {
    int64_t value;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_size(handle, index, &value));
    return value;
  }
  void* mutable_data_ptr() const {
    void* value;
    TORCH_ERROR_CODE_CHECK(torch_get_mutable_data_ptr(handle, &value));
    return value;
  }
};

using Tensor = TensorView;
using DType = torch::headeronly::ScalarType;

struct TensorInfo {
  void* data;
  int64_t count;
  size_t bytes;
};

TensorInfo check_tensor(const Tensor& t, const char* name, DType dtype,
                        int device, size_t alignment) {
  STD_TORCH_CHECK(t.is_cuda() && t.get_device_index() == device,
                  "step5_fp8_cache: ", name, " must be on the qkv CUDA device");
  // Compare stable ABI dtype codes directly. Tensor::scalar_type() converts
  // back to the header enum by querying every preceding dtype in sequence.
  int32_t actual_dtype;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype(t.get(), &actual_dtype));
  const int32_t expected_dtype = dtype == DType::Float ? aoti_torch_dtype_float32() :
      dtype == DType::Long ? aoti_torch_dtype_int64() :
      dtype == DType::BFloat16 ? aoti_torch_dtype_bfloat16() : aoti_torch_dtype_float8_e4m3fn();
  STD_TORCH_CHECK(actual_dtype == expected_dtype,
                  "step5_fp8_cache: ", name, " has incorrect dtype");
  STD_TORCH_CHECK(t.is_contiguous(),
                  "step5_fp8_cache: ", name, " must be contiguous");
  const auto count = t.numel();
  void* data = t.mutable_data_ptr();
  STD_TORCH_CHECK(count == 0 || reinterpret_cast<uintptr_t>(data) % alignment == 0,
                  "step5_fp8_cache: ", name, " must be ", alignment, "-byte aligned");
  const size_t elem_size = dtype == DType::Float ? 4 : dtype == DType::Long ? 8 :
                           dtype == DType::BFloat16 ? 2 : 1;
  return {data, count, count * elem_size};
}

// Cache metadata once per call: repeated stable-ABI queries in overlap checks
// otherwise become noticeable in the small-token decode path.
void check_disjoint(const TensorInfo& a, const TensorInfo& b) {
  if (a.bytes == 0 || b.bytes == 0) return;
  const auto a_ptr = reinterpret_cast<uintptr_t>(a.data);
  const auto b_ptr = reinterpret_cast<uintptr_t>(b.data);
  STD_TORCH_CHECK(a_ptr + a.bytes <= b_ptr || b_ptr + b.bytes <= a_ptr,
                  "step5_fp8_cache: outputs must not overlap inputs or each other");
}

template <int RP, int HPT>
void launch(const Params& p, bool prefill, cudaStream_t stream) {
  // Re-tuned for type-grouped scheduling. Decode now also benefits from
  // staging weights; large full-RoPE prefills amortize staging over 64 heads.
  if (prefill && RP == 96) {
    const int blocks = (p.total_units + 63) / 64;
    step5_kernel<RP, HPT, 256, true><<<blocks, 256, 0, stream>>>(p);
  } else {
    const int blocks = (p.total_units + 15) / 16;
    step5_kernel<RP, HPT, 64, true><<<blocks, 64, 0, stream>>>(p);
  }
}
}  // namespace step5_fp8_cache

static AtenTensorHandle step5_fp8_cache_execute(
    const step5_fp8_cache::TensorView& qkv, const step5_fp8_cache::TensorView& q_weight,
    const step5_fp8_cache::TensorView& k_weight, const step5_fp8_cache::TensorView& cos,
    const step5_fp8_cache::TensorView& sin, const step5_fp8_cache::TensorView& positions,
    const step5_fp8_cache::TensorView& slot_mapping,
    const step5_fp8_cache::TensorView& q_scale, const step5_fp8_cache::TensorView& k_scale,
    const step5_fp8_cache::TensorView& v_scale, const step5_fp8_cache::TensorView& q_out,
    const step5_fp8_cache::TensorView& kv_cache, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t rotary_pairs, bool prefill, double eps, double norm_weight_bias) {
  using namespace step5_fp8_cache;
  STD_TORCH_CHECK(qkv.is_cuda(), "step5_fp8_cache: qkv must be a CUDA tensor");
  const int device = qkv.get_device_index();
  const auto qkv_info = check_tensor(qkv, "qkv", DType::BFloat16, device, 16);
  const auto q_weight_info = check_tensor(q_weight, "q_weight", DType::Float, device, 16);
  const auto k_weight_info = check_tensor(k_weight, "k_weight", DType::Float, device, 16);
  const auto cos_info = check_tensor(cos, "cos", DType::BFloat16, device, 16);
  const auto sin_info = check_tensor(sin, "sin", DType::BFloat16, device, 16);
  const auto positions_info = check_tensor(positions, "positions", DType::Long, device, 8);
  const auto slot_mapping_info = check_tensor(slot_mapping, "slot_mapping", DType::Long, device, 8);
  const auto q_scale_info = check_tensor(q_scale, "q_scale", DType::Float, device, 4);
  const auto k_scale_info = check_tensor(k_scale, "k_scale", DType::Float, device, 4);
  const auto v_scale_info = check_tensor(v_scale, "v_scale", DType::Float, device, 4);
  const auto q_out_info = check_tensor(q_out, "q_out", DType::Float8_e4m3fn, device, 8);
  const auto kv_cache_info = check_tensor(kv_cache, "kv_cache", DType::Float8_e4m3fn, device, 8);

  STD_TORCH_CHECK((num_q_heads == 16 && num_kv_heads == 1) ||
                      (num_q_heads == 32 && num_kv_heads == 2),
                  "step5_fp8_cache: supports QH/KVH = 16/1 or 32/2");
  STD_TORCH_CHECK(rotary_pairs == 32 || rotary_pairs == 96,
                  "step5_fp8_cache: rotary_pairs must be 32 or 96");
  STD_TORCH_CHECK(std::isfinite(eps) && eps >= 0 &&
                      eps <= std::numeric_limits<float>::max() &&
                      std::isfinite(norm_weight_bias) &&
                      std::abs(norm_weight_bias) <= std::numeric_limits<float>::max(),
                  "step5_fp8_cache: eps must be nonnegative and eps/bias finite FP32");
  const int hpt = num_q_heads + 2 * num_kv_heads;
  STD_TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) == hpt * kHeadDim,
                  "step5_fp8_cache: qkv must be [T, (QH+2*KVH)*192]");
  const int64_t tokens = qkv.size(0);
  STD_TORCH_CHECK(tokens <= (std::numeric_limits<int>::max() - 31) / hpt,
                  "step5_fp8_cache: too many tokens");
  STD_TORCH_CHECK(q_weight.dim() == 1 && q_weight_info.count == kHeadDim &&
                      k_weight.dim() == 1 && k_weight_info.count == kHeadDim,
                  "step5_fp8_cache: norm weights must be [192]");
  STD_TORCH_CHECK(cos.dim() == 2 && sin.dim() == 2 && cos.size(0) > 0 &&
                      cos.size(0) == sin.size(0) && cos.size(1) == rotary_pairs &&
                      sin.size(1) == rotary_pairs,
                  "step5_fp8_cache: cos/sin must be [max_pos, rotary_pairs]");
  STD_TORCH_CHECK(positions.dim() == 1 && positions_info.count == tokens &&
                      slot_mapping.dim() == 1 && slot_mapping_info.count == tokens,
                  "step5_fp8_cache: positions/slot_mapping must be [T]");
  STD_TORCH_CHECK(q_scale_info.count == 1 && k_scale_info.count == 1 && v_scale_info.count == 1,
                  "step5_fp8_cache: scales must each contain one FP32 value");
  STD_TORCH_CHECK(q_out.dim() == 2 && q_out.size(0) == tokens &&
                      q_out.size(1) == num_q_heads * kHeadDim,
                  "step5_fp8_cache: q_out must be [T, QH*192]");
  STD_TORCH_CHECK(kv_cache.dim() == 5 && kv_cache.size(0) == 2 &&
                      kv_cache.size(1) > 0 && kv_cache.size(2) > 0 &&
                      kv_cache.size(2) <= std::numeric_limits<int>::max() &&
                      kv_cache.size(3) == num_kv_heads && kv_cache.size(4) == kHeadDim,
                  "step5_fp8_cache: kv_cache must be [2, blocks, page, KVH, 192]");
  for (const auto& input : {qkv_info, q_weight_info, k_weight_info, cos_info,
                            sin_info, positions_info, slot_mapping_info,
                            q_scale_info, k_scale_info, v_scale_info}) {
    check_disjoint(q_out_info, input);
    check_disjoint(kv_cache_info, input);
  }
  check_disjoint(q_out_info, kv_cache_info);

  // Values are caller preconditions: positions in [0,max_pos), finite positive
  // scales, and unique valid slots. Do not copy device data to the host here.
  const OptionalStableDeviceGuard guard(
      torch::stable::accelerator::getCurrentDeviceIndex() == device ? -1 : device);
  // A fresh zero-sized tensor carries the graph dependency without any data.
  // Each call owns distinct tensor/storage metadata and has no input aliases.
  // The stable shim may use empty_strided internally for a null buffer.
  // This ordering-only output is not intended to be resized or hold data.
  const int64_t dep_size = 0, dep_stride = 1;
  AtenTensorHandle dependency_handle = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
      nullptr, 1, &dep_size, &dep_stride, 0, aoti_torch_dtype_float8_e4m3fn(),
      aoti_torch_device_type_cuda(), device, &dependency_handle));
  OwnedTensorHandle dependency{dependency_handle};
  if (tokens == 0) return dependency.release();

  Params p{};
  p.qkv = reinterpret_cast<const bf16*>(qkv_info.data);
  p.q_weight = static_cast<const float*>(q_weight_info.data);
  p.k_weight = static_cast<const float*>(k_weight_info.data);
  p.cos = reinterpret_cast<const bf16*>(cos_info.data);
  p.sin = reinterpret_cast<const bf16*>(sin_info.data);
  p.positions = static_cast<const int64_t*>(positions_info.data);
  p.slots = static_cast<const int64_t*>(slot_mapping_info.data);
  p.q_out = static_cast<uint8_t*>(q_out_info.data);
  p.cache = static_cast<uint8_t*>(kv_cache_info.data);
  p.max_slots = kv_cache.size(1) * kv_cache.size(2);
  p.num_tokens = tokens;
  p.total_units = tokens * hpt;
  p.q_scale = static_cast<const float*>(q_scale_info.data);
  p.k_scale = static_cast<const float*>(k_scale_info.data);
  p.v_scale = static_cast<const float*>(v_scale_info.data);
  p.eps = eps;
  p.norm_bias = norm_weight_bias;
  const auto stream = get_current_cuda_stream(device);
  if (hpt == 18) {
    if (rotary_pairs == 96) launch<96, 18>(p, prefill, stream);
    else launch<32, 18>(p, prefill, stream);
  } else {
    if (rotary_pairs == 96) launch<96, 36>(p, prefill, stream);
    else launch<32, 36>(p, prefill, stream);
  }
  const auto err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess, "step5_fp8_cache launch failed: ",
                  cudaGetErrorString(err));
  return dependency.release();
}


torch::stable::Tensor step5_fused_qk_norm_rope_fp8_cache(
    const torch::stable::Tensor& qkv, const torch::stable::Tensor& q_weight,
    const torch::stable::Tensor& k_weight, const torch::stable::Tensor& cos,
    const torch::stable::Tensor& sin, const torch::stable::Tensor& positions,
    const torch::stable::Tensor& slot_mapping,
    const torch::stable::Tensor& q_scale, const torch::stable::Tensor& k_scale,
    const torch::stable::Tensor& v_scale, torch::stable::Tensor& q_out,
    torch::stable::Tensor& kv_cache, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t rotary_pairs, bool prefill, double eps, double norm_weight_bias) {
  DEBUG_TRACE_PARAMS(qkv, q_weight, k_weight, cos, sin, positions, slot_mapping,
                     q_scale, k_scale, v_scale, q_out, kv_cache, num_q_heads,
                     num_kv_heads, rotary_pairs, prefill, eps, norm_weight_bias);
  DEBUG_DUMP_PARAMS(qkv, q_weight, k_weight, cos, sin, positions, slot_mapping,
                    q_scale, k_scale, v_scale, q_out, kv_cache, num_q_heads,
                    num_kv_heads, rotary_pairs, prefill, eps, norm_weight_bias);
  return torch::stable::Tensor(step5_fp8_cache_execute(
      {qkv.get()}, {q_weight.get()}, {k_weight.get()}, {cos.get()}, {sin.get()},
      {positions.get()}, {slot_mapping.get()}, {q_scale.get()}, {k_scale.get()},
      {v_scale.get()}, {q_out.get()}, {kv_cache.get()}, num_q_heads, num_kv_heads,
      rotary_pairs, prefill, eps, norm_weight_bias));
}

// ABI 2.10 transfers ownership of input tensor handles into this frame.
// Return the newly-created output handle directly instead of cloning it.
void step5_fp8_cache_boxed(StableIValue* stack, uint64_t n, uint64_t outputs) {
  if (debug_utils::is_trace_enabled() || mcoplib::debug::is_debug_enabled()) {
    TORCH_BOX(&step5_fused_qk_norm_rope_fp8_cache)(stack, n, outputs);
    return;
  }
  STD_TORCH_CHECK(n == 18 && outputs == 1, "step5_fp8_cache: invalid boxed schema");
  step5_fp8_cache::OwnedTensorHandle owners[12];
  step5_fp8_cache::TensorView t[12];
  for (int i = 0; i < 12; ++i) {
    owners[i].handle = torch::stable::detail::to<AtenTensorHandle>(stack[i]);
    t[i].handle = owners[i].handle;
  }
  auto result = step5_fp8_cache_execute(
      t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11],
      torch::stable::detail::to<int64_t>(stack[12]),
      torch::stable::detail::to<int64_t>(stack[13]),
      torch::stable::detail::to<int64_t>(stack[14]),
      torch::stable::detail::to<bool>(stack[15]),
      torch::stable::detail::to<double>(stack[16]),
      torch::stable::detail::to<double>(stack[17]));
  stack[0] = torch::stable::detail::from(result);
}
