// Adapted from
// https://github.com/vllm-project/vllm/blob/014ece97c7aa49084a1119dca792af081a18dbc1/csrc/pos_encoding_kernels.cu

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include <cstdint>

#include "utils.h"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

template <typename scalar_t>
struct alignas(16) RotaryVec {
  scalar_t v[16 / sizeof(scalar_t)];
};

struct RotaryVecCfg {
  int warp;           // threads per warp on this device
  int max_block;      // device limit on threads per block
  int64_t min_tokens; // token-grid size at which the vectorised path wins
  int nq_min;         // chunks per token needed to take the vectorised path
};

inline const RotaryVecCfg& rotary_vec_cfg() {
  static const RotaryVecCfg cfg = []() {
    int dev = 0, sms = 0, warp = 0, max_block = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, dev);
    cudaDeviceGetAttribute(&max_block, cudaDevAttrMaxThreadsPerBlock, dev);
    if (sms <= 0) sms = 104;
    if (warp <= 0) warp = 64;
    if (max_block <= 0) max_block = 1024;
    RotaryVecCfg c;
    c.warp = warp;
    c.max_block = max_block;
    c.min_tokens = sms;
    c.nq_min = warp;

    return c;
  }();
  return cfg;
}

template <typename scalar_t, bool IS_NEOX>
inline __device__ void apply_token_rotary_embedding(
    scalar_t* __restrict__ arr,
    const scalar_t* __restrict__ cos_ptr,
    const scalar_t* __restrict__ sin_ptr,
    int rot_offset,
    int embed_dim) {
  int x_index, y_index;
  scalar_t cos, sin;
  if (IS_NEOX) {
    // GPT-NeoX style rotary embedding.
    x_index = rot_offset;
    y_index = embed_dim + rot_offset;
    cos = SGLANG_LDG(cos_ptr + x_index);
    sin = SGLANG_LDG(sin_ptr + x_index);
  } else {
    // GPT-J style rotary embedding.
    x_index = 2 * rot_offset;
    y_index = 2 * rot_offset + 1;
    cos = SGLANG_LDG(cos_ptr + x_index / 2);
    sin = SGLANG_LDG(sin_ptr + x_index / 2);
  }

  if constexpr (std::is_same_v<scalar_t, c10::BFloat16>) {
    const float xf = static_cast<float>(arr[x_index]);
    const float yf = static_cast<float>(arr[y_index]);
    const float cf = static_cast<float>(cos);
    const float sf = static_cast<float>(sin);
    arr[x_index] = static_cast<scalar_t>(xf * cf - yf * sf);
    arr[y_index] = static_cast<scalar_t>(yf * cf + xf * sf);
  } else {
    const scalar_t x = arr[x_index];
    const scalar_t y = arr[y_index];
    arr[x_index] = x * cos - y * sin;
    arr[y_index] = y * cos + x * sin;
  }
}

template <typename scalar_t, bool IS_NEOX>
inline __device__ void apply_rotary_embedding(
    scalar_t* __restrict__ query,  // [batch_size, seq_len, num_heads,
                                   // head_size] or [num_tokens, num_heads,
                                   // head_size]
    scalar_t* __restrict__ key,    // nullptr or
                                   // [batch_size, seq_len, num_kv_heads,
                                   // head_size] or [num_tokens, num_kv_heads,
                                   // head_size]
    const scalar_t* cache_ptr,
    const int head_size,
    const int num_heads,
    const int num_kv_heads,
    const int rot_dim,
    const int token_idx,
    const int64_t query_stride,
    const int64_t key_stride,
    const int64_t head_stride) {
  const int embed_dim = rot_dim / 2;
  const scalar_t* cos_ptr = cache_ptr;
  const scalar_t* sin_ptr = cache_ptr + embed_dim;

  const int nq = num_heads * embed_dim;
  for (int i = threadIdx.x; i < nq; i += blockDim.x) {
    const int head_idx = i / embed_dim;
    const int64_t token_head = token_idx * query_stride + head_idx * head_stride;
    const int rot_offset = i % embed_dim;
    apply_token_rotary_embedding<scalar_t, IS_NEOX>(query + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim);
  }

  if (key != nullptr) {
    const int nk = num_kv_heads * embed_dim;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
      const int head_idx = i / embed_dim;
      const int64_t token_head = token_idx * key_stride + head_idx * head_stride;
      const int rot_offset = i % embed_dim;
      apply_token_rotary_embedding<scalar_t, IS_NEOX>(key + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim);
    }
  }
}

template <typename scalar_t, bool IS_NEOX>
__global__ void rotary_embedding_kernel(
    const int64_t* __restrict__ positions,       // [batch_size, seq_len] or
                                                 // [num_tokens]
    scalar_t* __restrict__ query,                // [batch_size, seq_len, num_heads,
                                                 // head_size] or [num_tokens, num_heads,
                                                 // head_size]
    scalar_t* __restrict__ key,                  // nullptr or
                                                 // [batch_size, seq_len, num_kv_heads,
                                                 // head_size] or [num_tokens, num_kv_heads,
                                                 // head_size]
    const scalar_t* __restrict__ cos_sin_cache,  // [max_position, 2, rot_dim //
                                                 // 2]
    const int rot_dim,
    const int64_t query_stride,
    const int64_t key_stride,
    const int64_t head_stride,
    const int num_heads,
    const int num_kv_heads,
    const int head_size) {
  // Each thread block is responsible for one token.
  const int token_idx = blockIdx.x;
  int64_t pos = positions[token_idx];
  const scalar_t* cache_ptr = cos_sin_cache + pos * rot_dim;

  apply_rotary_embedding<scalar_t, IS_NEOX>(
      query,
      key,
      cache_ptr,
      head_size,
      num_heads,
      num_kv_heads,
      rot_dim,
      token_idx,
      query_stride,
      key_stride,
      head_stride);
}

// Vectorised path
template <typename scalar_t, bool IS_NEOX>
inline __device__ void apply_rotary_vec16(
    scalar_t* __restrict__ base,
    const scalar_t* __restrict__ cos_ptr,
    const scalar_t* __restrict__ sin_ptr,
    const int embed_dim,
    int k) {
  constexpr int vec = 16 / sizeof(scalar_t);
  using vec_t = RotaryVec<scalar_t>;
  if (IS_NEOX) {
    vec_t a = *reinterpret_cast<const vec_t*>(base + k);
    vec_t b = *reinterpret_cast<const vec_t*>(base + k + embed_dim);
    const vec_t c = *reinterpret_cast<const vec_t*>(cos_ptr + k);
    const vec_t s = *reinterpret_cast<const vec_t*>(sin_ptr + k);
#pragma unroll
    for (int j = 0; j < vec; ++j) {
      if constexpr (std::is_same_v<scalar_t, c10::BFloat16>) {
        const float xf = static_cast<float>(a.v[j]);
        const float yf = static_cast<float>(b.v[j]);
        const float cf = static_cast<float>(c.v[j]);
        const float sf = static_cast<float>(s.v[j]);
        a.v[j] = static_cast<scalar_t>(xf * cf - yf * sf);
        b.v[j] = static_cast<scalar_t>(yf * cf + xf * sf);
      } else {
        const scalar_t x = a.v[j];
        const scalar_t y = b.v[j];
        a.v[j] = x * c.v[j] - y * s.v[j];
        b.v[j] = y * c.v[j] + x * s.v[j];
      }
    }
    *reinterpret_cast<vec_t*>(base + k) = a;
    *reinterpret_cast<vec_t*>(base + k + embed_dim) = b;
  } else {
    vec_t a = *reinterpret_cast<const vec_t*>(base + k);
#pragma unroll
    for (int j = 0; j < vec; j += 2) {
      const int pair = (k + j) >> 1;
      if constexpr (std::is_same_v<scalar_t, c10::BFloat16>) {
        const float cf = static_cast<float>(cos_ptr[pair]);
        const float sf = static_cast<float>(sin_ptr[pair]);
        const float xf = static_cast<float>(a.v[j]);
        const float yf = static_cast<float>(a.v[j + 1]);
        a.v[j] = static_cast<scalar_t>(xf * cf - yf * sf);
        a.v[j + 1] = static_cast<scalar_t>(yf * cf + xf * sf);
      } else {
        const scalar_t c = SGLANG_LDG(cos_ptr + pair);
        const scalar_t s = SGLANG_LDG(sin_ptr + pair);
        const scalar_t x = a.v[j];
        const scalar_t y = a.v[j + 1];
        a.v[j] = x * c - y * s;
        a.v[j + 1] = y * c + x * s;
      }
    }
    *reinterpret_cast<vec_t*>(base + k) = a;
  }
}
template <typename scalar_t, bool IS_NEOX>
__global__ void rotary_embedding_vec_kernel(
    const int64_t* __restrict__ positions,
    scalar_t* __restrict__ query,
    scalar_t* __restrict__ key,
    const scalar_t* __restrict__ cos_sin_cache,
    const int rot_dim,
    const int64_t query_stride,
    const int64_t key_stride,
    const int64_t head_stride,
    const int num_heads,
    const int num_kv_heads) {
  constexpr int vec = 16 / sizeof(scalar_t);
  const int token_idx = blockIdx.x;
  const int64_t pos = positions[token_idx];
  const int embed_dim = rot_dim / 2;
  const scalar_t* cache_ptr = cos_sin_cache + pos * rot_dim;
  const scalar_t* cos_ptr = cache_ptr;
  const scalar_t* sin_ptr = cache_ptr + embed_dim;
  // chunks per head: NEOX covers vec pairs (vec elements of each half), GPT-J
  // covers vec elements (vec / 2 pairs).
  const int chunks_per_head = IS_NEOX ? (embed_dim / vec) : (rot_dim / vec);
  const int nq = num_heads * chunks_per_head;
  const int nk = num_kv_heads * chunks_per_head;
  for (int i = threadIdx.x; i < nq; i += blockDim.x) {
    const int head_idx = i / chunks_per_head;
    const int k = (i % chunks_per_head) * vec;
    apply_rotary_vec16<scalar_t, IS_NEOX>(
        query + token_idx * query_stride + head_idx * head_stride, cos_ptr, sin_ptr, embed_dim, k);
    if (key != nullptr && i < nk) {
      apply_rotary_vec16<scalar_t, IS_NEOX>(
          key + token_idx * key_stride + head_idx * head_stride, cos_ptr, sin_ptr, embed_dim, k);
    }
  }
}

void rotary_embedding(
    torch::Tensor& positions,  // [batch_size, seq_len] or [num_tokens]
    torch::Tensor& query,      // [batch_size, seq_len, num_heads * head_size] or
                               // [num_tokens, num_heads * head_size] or
                               // [batch_size, seq_len, num_heads, head_size] or
                               // [num_tokens, num_heads, head_size]
    std::optional<torch::Tensor> key,
    // null or
    // [batch_size, seq_len, num_kv_heads * head_size] or
    // [num_tokens, num_kv_heads * head_size] or
    // [batch_size, seq_len, num_heads, head_size] or
    // [num_tokens, num_heads, head_size]
    int64_t head_size,
    torch::Tensor& cos_sin_cache,  // [max_position, rot_dim]
    bool is_neox) {
  DEBUG_TRACE_PARAMS(positions, query, key, head_size, cos_sin_cache, is_neox);
  DEBUG_DUMP_PARAMS(positions, query, key, head_size, cos_sin_cache, is_neox);
  // num_tokens = batch_size * seq_len
  int64_t num_tokens = positions.numel();
  int positions_ndim = positions.dim();

  // Make sure num_tokens dim is consistent across positions, query, and key
  TORCH_CHECK(
      positions_ndim == 1 || positions_ndim == 2, "positions must have shape [num_tokens] or [batch_size, seq_len]");
  if (positions_ndim == 1) {
    TORCH_CHECK(
        query.size(0) == positions.size(0) && (!key.has_value() || key->size(0) == positions.size(0)),
        "query, key and positions must have the same number of tokens");
  }
  if (positions_ndim == 2) {
    TORCH_CHECK(
        query.size(0) == positions.size(0) && (!key.has_value() || key->size(0) == positions.size(0)) &&
            query.size(1) == positions.size(1) && (!key.has_value() || key->size(1) == positions.size(1)),
        "query, key and positions must have the same batch_size and seq_len");
  }

  // Make sure head_size is valid for query and key
  // hidden_size = num_heads * head_size
  int query_hidden_size = query.numel() / num_tokens;
  int key_hidden_size = key.has_value() ? key->numel() / num_tokens : 0;
  TORCH_CHECK(query_hidden_size % head_size == 0);
  TORCH_CHECK(key_hidden_size % head_size == 0);

  // Make sure query and key have consistent number of heads
  int num_heads = query_hidden_size / head_size;
  int num_kv_heads = key.has_value() ? key_hidden_size / head_size : num_heads;
  TORCH_CHECK(num_heads % num_kv_heads == 0);

  int rot_dim = cos_sin_cache.size(1);
  int seq_dim_idx = positions_ndim - 1;
  int64_t query_stride = query.stride(seq_dim_idx);
  int64_t key_stride = key.has_value() ? key->stride(seq_dim_idx) : 0;
  // Determine head stride: for [*, heads, head_size] use stride of last dim;
  // for flat [*, heads*head_size], heads blocks are contiguous of size
  // head_size
  int query_ndim = query.dim();
  int64_t head_stride = (query_ndim == positions_ndim + 2) ? query.stride(-2) : head_size;

  dim3 grid(num_tokens);
  dim3 block(std::min<int64_t>(num_heads * rot_dim / 2, 512));
  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_FLOAT_TYPES(query.scalar_type(), "rotary_embedding", [&] {
    constexpr int vec = 16 / sizeof(scalar_t);
    // The vectorised kernel needs 16 B aligned operands and an even number of
    // 16 B chunks per half, otherwise fall back to the scalar kernel.
    const bool use_vec =
        rot_dim % (2 * vec) == 0 && head_stride % vec == 0 && query_stride % vec == 0 &&
        reinterpret_cast<uintptr_t>(query.data_ptr<scalar_t>()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(cos_sin_cache.data_ptr<scalar_t>()) % 16 == 0 &&
        (!key.has_value() ||
         (key_stride % vec == 0 && reinterpret_cast<uintptr_t>(key->data_ptr<scalar_t>()) % 16 == 0));
    if (use_vec) {
      const int chunks_per_head = is_neox ? (rot_dim / 2 / vec) : (rot_dim / vec);
      const int64_t nq = static_cast<int64_t>(num_heads) * chunks_per_head;

      const RotaryVecCfg& cfg = rotary_vec_cfg();
      const bool vec_ok = num_tokens >= cfg.min_tokens && nq >= cfg.nq_min;
      if (vec_ok) {
        const int64_t warps = (nq + cfg.warp - 1) / cfg.warp;
        const int64_t blk = std::min<int64_t>(warps * cfg.warp, cfg.max_block);
        const dim3 vec_block(static_cast<unsigned>(blk));
          if (is_neox) {
            rotary_embedding_vec_kernel<scalar_t, true><<<grid, vec_block, 0, stream>>>(
                positions.data_ptr<int64_t>(),
                query.data_ptr<scalar_t>(),
                key.has_value() ? key->data_ptr<scalar_t>() : nullptr,
                cos_sin_cache.data_ptr<scalar_t>(),
                rot_dim,
                query_stride,
                key_stride,
                head_stride,
                num_heads,
                num_kv_heads);
          } else {
            rotary_embedding_vec_kernel<scalar_t, false><<<grid, vec_block, 0, stream>>>(
                positions.data_ptr<int64_t>(),
                query.data_ptr<scalar_t>(),
                key.has_value() ? key->data_ptr<scalar_t>() : nullptr,
                cos_sin_cache.data_ptr<scalar_t>(),
                rot_dim,
                query_stride,
                key_stride,
                head_stride,
                num_heads,
                num_kv_heads);
          }
        return;
      }
    }
    if (is_neox) {
      rotary_embedding_kernel<scalar_t, true><<<grid, block, 0, stream>>>(
          positions.data_ptr<int64_t>(),
          query.data_ptr<scalar_t>(),
          key.has_value() ? key->data_ptr<scalar_t>() : nullptr,
          cos_sin_cache.data_ptr<scalar_t>(),
          rot_dim,
          query_stride,
          key_stride,
          head_stride,
          num_heads,
          num_kv_heads,
          head_size);
    } else {
      rotary_embedding_kernel<scalar_t, false><<<grid, block, 0, stream>>>(
          positions.data_ptr<int64_t>(),
          query.data_ptr<scalar_t>(),
          key.has_value() ? key->data_ptr<scalar_t>() : nullptr,
          cos_sin_cache.data_ptr<scalar_t>(),
          rot_dim,
          query_stride,
          key_stride,
          head_stride,
          num_heads,
          num_kv_heads,
          head_size);
    }
  });
}
