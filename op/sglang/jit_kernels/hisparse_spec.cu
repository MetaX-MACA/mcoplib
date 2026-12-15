// SPDX-License-Identifier: Apache-2.0
// Adapted from sgl-project/sglang PR #32162, head 16bf97b66f96a8ea61fc18c67edc362a532e9d2c.
// Copyright 2026 SGLang contributors. C500 ATen port.
#include <torch/library.h>
#include <torch/all.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

// Production builds always select the validated optimized implementation.
// Only the isolated unit-test extension enables the original baseline.
#ifdef MCOPLIB_HISPARSE_TEST_BASELINE
#define HISPARSE_GATHER_BLOCK_SIZE 256
#define HISPARSE_COPY_ALIGNMENT 0
#define HISPARSE_OPTIMIZE_HITS 0
#define HISPARSE_COPY_GROUP_SIZE 64
#else
#define HISPARSE_GATHER_BLOCK_SIZE 64
#define HISPARSE_COPY_ALIGNMENT 8
#define HISPARSE_OPTIMIZE_HITS 1
#define HISPARSE_COPY_GROUP_SIZE 16
#endif

namespace mcop_hisparse {

#if defined(USE_MACA) || defined(__MACA_ARCH__) || defined(USE_ROCM)
constexpr int WARP_SIZE = 64;
using BallotMask = uint64_t;
constexpr BallotMask FULL_WARP_MASK = 0xFFFFFFFFFFFFFFFFull;
#else
constexpr int WARP_SIZE = 32;
using BallotMask = unsigned int;
constexpr BallotMask FULL_WARP_MASK = 0xFFFFFFFFu;
#endif
constexpr int64_t HASH_DELETED = -2;
constexpr int32_t COMPACT_HASH_BITS = 13;
constexpr int32_t COMPACT_HASH_MASK = (1 << COMPACT_HASH_BITS) - 1;
constexpr int32_t COMPACT_APPROX_CLAIM_FLAG = int32_t{1} << 29;
constexpr int32_t COMPACT_APPROX_ADMIT_FLAG = int32_t{1} << 30;
constexpr int32_t APPROX_ADMISSION_STEPS = 1;
constexpr int32_t CLOCK_VICTIM_SAMPLES = 6;
constexpr uint32_t HASH_DEGRADED_FLAG = uint32_t{1} << 31;
constexpr uint32_t SCRATCH_EPOCH_MASK = HASH_DEGRADED_FLAG - 1;

struct SpecCacheState {
  int64_t* __restrict__ hash_primary;
  int64_t* __restrict__ hash_secondary;
  int32_t* __restrict__ ring_state;
  int32_t* __restrict__ ref_epochs;
  int64_t hash_stride;
  int64_t hash_size;
  int64_t ref_epoch_stride;
};

struct SpecMissWorkspace {
  int32_t* __restrict__ locs;
  int32_t* __restrict__ metadata;
  int32_t* __restrict__ counters;
  int64_t loc_stride;
  int64_t metadata_stride;
  int64_t counter_capacity;
};

constexpr int32_t ceil_log2_constexpr(int32_t value) {
  int32_t bits = 0;
  int32_t capacity = 1;
  while (capacity < value) {
    capacity <<= 1;
    ++bits;
  }
  return bits;
}

template <int32_t HOT_BUFFER_SIZE>
struct PackedRingState {
  static constexpr int32_t CURSOR_BITS = ceil_log2_constexpr(HOT_BUFFER_SIZE);
  static constexpr int32_t EPOCH_BITS = 32 - CURSOR_BITS < 23 ? 32 - CURSOR_BITS : 23;
  static constexpr uint32_t CURSOR_MASK = (uint32_t{1} << CURSOR_BITS) - 1;
  static constexpr uint32_t EPOCH_MASK = (uint32_t{1} << EPOCH_BITS) - 1;

  static_assert(HOT_BUFFER_SIZE > 1, "speculative hot buffer must contain at least two slots.");
  static_assert(CURSOR_BITS <= 15, "speculative CLOCK cursor requires hot_buffer_size <= 32768.");

  __device__ static int32_t next_epoch(int32_t packed_state) {
    int32_t epoch = static_cast<int32_t>((static_cast<uint32_t>(packed_state) >> CURSOR_BITS) + 1) & EPOCH_MASK;
    return epoch == 0 ? 1 : epoch;
  }

  __device__ static int32_t cursor(int32_t packed_state) {
    return static_cast<int32_t>(static_cast<uint32_t>(packed_state) & CURSOR_MASK) % HOT_BUFFER_SIZE;
  }

  __device__ static int32_t pack(int32_t epoch, int32_t cursor) {
    return static_cast<int32_t>(
        (static_cast<uint32_t>(epoch) << CURSOR_BITS) | (static_cast<uint32_t>(cursor) & CURSOR_MASK));
  }
};

template <int32_t HOT_BUFFER_SIZE>
struct PackedRingEntry {
  static constexpr int64_t TOKEN_CAPACITY = int64_t{1} << 31;

  // Keep the token in the low word so the common lookup path can compare it
  // without a 64-bit shift; the slot is decoded only after a token match.
  __device__ static int64_t pack(int32_t token, int32_t slot) {
    return static_cast<int64_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(slot)) << 32) | static_cast<uint32_t>(token));
  }

  __device__ static int32_t token(int64_t packed) {
    return static_cast<int32_t>(static_cast<uint32_t>(packed));
  }

  __device__ static int32_t slot(int64_t packed) {
    return static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32);
  }
};

__device__ __forceinline__ int64_t atomic_cas_i64(int64_t* address, int64_t expected, int64_t desired) {
  return static_cast<int64_t>(atomicCAS(
      reinterpret_cast<unsigned long long*>(address),
      static_cast<unsigned long long>(expected),
      static_cast<unsigned long long>(desired)));
}

__device__ __forceinline__ int64_t atomic_exch_i64(int64_t* address, int64_t value) {
  return static_cast<int64_t>(
      atomicExch(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value)));
}

// Knuth multiplicative hash for open-addressing table of size hash_size.
__device__ __forceinline__ int hash_slot(int32_t key, int hash_size) {
  const uint32_t size = static_cast<uint32_t>(hash_size);
  const uint32_t hash = static_cast<uint32_t>(key) * 2654435761u;
  return static_cast<int>((size & (size - 1)) == 0 ? hash & (size - 1) : hash % size);
}

__device__ __forceinline__ int next_hash_slot(int slot, int hash_size) {
  const uint32_t size = static_cast<uint32_t>(hash_size);
  const uint32_t next = static_cast<uint32_t>(slot + 1);
  return static_cast<int>((size & (size - 1)) == 0 ? next & (size - 1) : next % size);
}

__device__ __forceinline__ int ring_hash_slot(int32_t key, int64_t hash_size) {
  return static_cast<int>((static_cast<uint32_t>(key) * 2654435761u) & static_cast<uint32_t>(hash_size - 1));
}

__device__ __forceinline__ int ring_hash_slot_secondary(int32_t key, int64_t hash_size) {
  uint32_t hash = static_cast<uint32_t>(key);
  hash ^= hash >> 16;
  hash *= 0x7FEB352Du;
  hash ^= hash >> 15;
  hash *= 0x846CA68Bu;
  hash ^= hash >> 16;
  return static_cast<int>(hash & static_cast<uint32_t>(hash_size - 1));
}

__device__ __forceinline__ bool mark_cache_epoch(int32_t* __restrict__ cache_ref, int32_t cache_epoch) {
  return atomicExch(cache_ref, cache_epoch) != cache_epoch;
}

__device__ __forceinline__ int32_t scratch_union_lookup(
    const unsigned long long* __restrict__ table,
    const unsigned long long* __restrict__ indices,
    int32_t table_size,
    uint32_t scratch_epoch,
    int32_t token) {
  int32_t hash_pos = hash_slot(token, table_size);
  for (int32_t attempt = 0; attempt < table_size; ++attempt) {
    const auto packed = table[hash_pos];
    if (static_cast<uint32_t>(packed >> 32) != scratch_epoch) {
      return -1;
    }
    if (static_cast<int32_t>(static_cast<uint32_t>(packed)) == token) {
      const auto index_entry = indices[hash_pos];
      return static_cast<uint32_t>(index_entry >> 32) == scratch_epoch
                 ? static_cast<int32_t>(static_cast<uint32_t>(index_entry))
                 : -1;
    }
    hash_pos = next_hash_slot(hash_pos, table_size);
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t ring_hash_lookup(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ vals,
    int64_t hash_size,
    int32_t token,
    const int32_t* __restrict__ req_device_buffer_tokens,
    bool hash_degraded) {
  if (token < 0) {
    return -1;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t primary = keys[ring_hash_slot(token, hash_size)];
  if (primary >= 0 && Entry::token(primary) == token) {
    const int32_t slot = Entry::slot(primary);
    if (slot < HOT_BUFFER_SIZE && req_device_buffer_tokens[slot] == token) {
      return slot;
    }
  }
  const int64_t secondary = vals[ring_hash_slot_secondary(token, hash_size)];
  if (secondary >= 0 && Entry::token(secondary) == token) {
    const int32_t slot = Entry::slot(secondary);
    if (slot < HOT_BUFFER_SIZE && req_device_buffer_tokens[slot] == token) {
      return slot;
    }
  }
  if (hash_degraded) {
    for (int32_t slot = 0; slot < HOT_BUFFER_SIZE; ++slot) {
      if (req_device_buffer_tokens[slot] == token) {
        return slot;
      }
    }
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t hot_cache_lookup(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ vals,
    int64_t hash_size,
    int32_t token,
    const int32_t* __restrict__ req_device_buffer_tokens,
    bool hash_degraded) {
  if (token >= 0 && token < HOT_BUFFER_SIZE && req_device_buffer_tokens[token] == token) {
    return token;
  }
  return ring_hash_lookup<HOT_BUFFER_SIZE>(keys, vals, hash_size, token, req_device_buffer_tokens, hash_degraded);
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t ring_hash_insert_atomic(
    int64_t* __restrict__ keys, int64_t* __restrict__ vals, int64_t hash_size, int32_t token, int32_t buf_slot) {
  if (token < 0) {
    return -1;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t packed = Entry::pack(token, buf_slot);
  const int32_t primary_slot = ring_hash_slot(token, hash_size);
  const int32_t secondary_slot = ring_hash_slot_secondary(token, hash_size);
  int64_t old = keys[primary_slot];
  if (old >= 0 && Entry::token(old) == token) {
    atomic_exch_i64(keys + primary_slot, packed);
    return primary_slot;
  }
  if (old < 0 && atomic_cas_i64(keys + primary_slot, old, packed) == old) {
    return primary_slot;
  }
  old = vals[secondary_slot];
  if (old >= 0 && Entry::token(old) == token) {
    atomic_exch_i64(vals + secondary_slot, packed);
    return secondary_slot;
  }
  if (old < 0 && atomic_cas_i64(vals + secondary_slot, old, packed) == old) {
    return secondary_slot;
  }

  int64_t current = packed;
  bool use_secondary = false;
  for (int32_t kick = 0; kick < 64; ++kick) {
    const int32_t current_token = Entry::token(current);
    int64_t* table = use_secondary ? vals : keys;
    const int32_t slot =
        use_secondary ? ring_hash_slot_secondary(current_token, hash_size) : ring_hash_slot(current_token, hash_size);
    const int64_t displaced = atomic_exch_i64(table + slot, current);
    if (displaced < 0 || Entry::token(displaced) == current_token) {
      return slot;
    }
    current = displaced;
    use_secondary = !use_secondary;
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ void ring_hash_erase_atomic(
    int64_t* __restrict__ keys, int64_t* __restrict__ vals, int64_t hash_size, int32_t token, int32_t buf_slot) {
  if (token < 0) {
    return;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t expected = Entry::pack(token, buf_slot);
  const int32_t primary_slot = ring_hash_slot(token, hash_size);
  if (atomic_cas_i64(keys + primary_slot, expected, HASH_DELETED) == expected) {
    return;
  }
  const int32_t secondary_slot = ring_hash_slot_secondary(token, hash_size);
  atomic_cas_i64(vals + secondary_slot, expected, HASH_DELETED);
}

// Coalesced 16-byte transfers for aligned rows, with a byte-safe fallback.
__device__ __forceinline__ void transfer_item_warp(
    int lane_id, const void* src_addr, void* dst_addr, int ITEM_SIZE_BYTES, int lanes = WARP_SIZE) {
  const auto* src = static_cast<const unsigned char*>(src_addr);
  auto* dst = static_cast<unsigned char*>(dst_addr);
#if HISPARSE_COPY_ALIGNMENT != 0
  if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
    const int vectors = ITEM_SIZE_BYTES / 16;
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = lane_id; i < vectors; i += lanes) dst4[i] = src4[i];
    for (int i = vectors * 16 + lane_id; i < ITEM_SIZE_BYTES; i += lanes) dst[i] = src[i];
    return;
  }
#if HISPARSE_COPY_ALIGNMENT <= 8
  if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 7) == 0) {
    const int vectors = ITEM_SIZE_BYTES / 8;
    const auto* src2 = reinterpret_cast<const uint2*>(src);
    auto* dst2 = reinterpret_cast<uint2*>(dst);
    for (int i = lane_id; i < vectors; i += lanes) dst2[i] = src2[i];
    for (int i = vectors * 8 + lane_id; i < ITEM_SIZE_BYTES; i += lanes) dst[i] = src[i];
    return;
  }
#endif
#endif
  for (int i = lane_id; i < ITEM_SIZE_BYTES; i += lanes) dst[i] = src[i];
}

__device__ __forceinline__ int first_set_lane(BallotMask mask) {
#if defined(USE_MACA) || defined(__MACA_ARCH__) || defined(USE_ROCM)
  return __ffsll(mask) - 1;
#else
  return __ffs(mask) - 1;
#endif
}

template <bool RecordMissPlan>
__device__ __forceinline__ void transfer_misses_grouped(
    BallotMask mask, int lane_id, int64_t src_loc, int32_t dst_loc, int32_t miss_idx,
    const void* host, void* device, int bytes, int64_t* plan_src, int32_t* plan_dst,
    int64_t plan_offset) {
  constexpr int GROUP = HISPARSE_COPY_GROUP_SIZE < WARP_SIZE ? HISPARSE_COPY_GROUP_SIZE : WARP_SIZE;
  while (mask != 0) {
    int owner = -1;
#pragma unroll
    for (int group = 0; group < WARP_SIZE / GROUP; ++group) {
      if (mask != 0) {
        if (lane_id / GROUP == group) owner = first_set_lane(mask);
        mask &= mask - 1;
      }
    }
    // Every lane participates in shuffles, including unused final groups.
    const int source_lane = owner < 0 ? 0 : owner;
    const int64_t src = __shfl_sync(FULL_WARP_MASK, src_loc, source_lane, WARP_SIZE);
    const int32_t dst = __shfl_sync(FULL_WARP_MASK, dst_loc, source_lane, WARP_SIZE);
    const int32_t index = __shfl_sync(FULL_WARP_MASK, miss_idx, source_lane, WARP_SIZE);
    if (owner >= 0 && src >= 0 && dst >= 0) {
      if constexpr (RecordMissPlan) {
        if (lane_id % GROUP == 0) {
          plan_src[plan_offset + index] = src;
          plan_dst[plan_offset + index] = dst;
        }
      }
      transfer_item_warp(lane_id % GROUP,
          static_cast<const char*>(host) + src * bytes,
          static_cast<char*>(device) + static_cast<int64_t>(dst) * bytes, bytes, GROUP);
    }
  }
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ bool try_get_extra_page_device_loc(
    int32_t token_idx,
    int64_t seq_len,
    const int32_t* __restrict__ req_device_buffer_tokens,
    const int32_t* __restrict__ req_device_buffer_locs,
    int64_t page_size,
    int32_t* __restrict__ out_loc) {
  int64_t slot = -1;
  if (static_cast<int64_t>(token_idx) >= seq_len - page_size) {
    if (page_size == 4) {
      const int4 page_tokens = *reinterpret_cast<const int4*>(req_device_buffer_tokens + HOT_BUFFER_SIZE);
      if (page_tokens.x == token_idx) {
        slot = HOT_BUFFER_SIZE;
      } else if (page_tokens.y == token_idx) {
        slot = HOT_BUFFER_SIZE + 1;
      } else if (page_tokens.z == token_idx) {
        slot = HOT_BUFFER_SIZE + 2;
      } else if (page_tokens.w == token_idx) {
        slot = HOT_BUFFER_SIZE + 3;
      }
    }
#if HISPARSE_OPTIMIZE_HITS
    else if (page_size == 64) {
      // H and H+64 are multiples of four, so each request's page is aligned.
      for (int candidate = HOT_BUFFER_SIZE; candidate < HOT_BUFFER_SIZE + 64; candidate += 4) {
        const int4 page_tokens = *reinterpret_cast<const int4*>(req_device_buffer_tokens + candidate);
        if (page_tokens.x == token_idx) slot = candidate;
        else if (page_tokens.y == token_idx) slot = candidate + 1;
        else if (page_tokens.z == token_idx) slot = candidate + 2;
        else if (page_tokens.w == token_idx) slot = candidate + 3;
        if (slot >= 0) break;
      }
    }
#endif
    else {
      for (int64_t candidate_slot = HOT_BUFFER_SIZE; candidate_slot < HOT_BUFFER_SIZE + page_size; candidate_slot++) {
        if (req_device_buffer_tokens[candidate_slot] == token_idx) {
          slot = candidate_slot;
          break;
        }
      }
    }
  }

  if (slot < HOT_BUFFER_SIZE || slot >= HOT_BUFFER_SIZE + page_size) {
    return false;
  }
  const int32_t loc = req_device_buffer_locs[slot];
  if (loc < 0) {
    return false;
  }
  *out_loc = loc;
  return true;
}

// Flatten all speculative steps. Each lane resolves one occurrence; the warp
// cooperatively copies only lanes that won a unique-miss claim.
template <int BLOCK_SIZE, int HOT_BUFFER_SIZE, bool RecordMissPlan>
__global__ void load_cache_to_device_buffer_spec_gather_kernel(
    const int32_t* __restrict__ top_k_tokens,
    int32_t* __restrict__ device_buffer_tokens,
    const int64_t* __restrict__ host_cache_locs,
    int32_t* __restrict__ device_buffer_locs,
    const void* __restrict__ host_cache_k,
    void* __restrict__ device_buffer_k,
    int32_t* __restrict__ top_k_device_locs,
    const int64_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ seq_lens,
    SpecCacheState cache_state,
    SpecMissWorkspace miss_workspace,
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ miss_src_out,
    int32_t* __restrict__ miss_dst_out,
    int32_t* __restrict__ miss_count_out,
    int64_t buffer_stride_0,
    int64_t host_stride,
    int64_t top_k_tokens_stride,
    int64_t top_k_device_locs_stride,
    int64_t plan_stride,
    int64_t page_size, int NUM_TOP_K, int NUM_STEPS, int ITEM_SIZE_BYTES) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
  int32_t* req_top_k_device_locs = top_k_device_locs + bid * top_k_device_locs_stride;
  if (bid >= num_real_reqs[0]) {
    if constexpr (RecordMissPlan) {
      if (blockIdx.y == 0 && tid == 0) {
        miss_count_out[bid] = 0;
      }
    }
    for (int64_t i = blockIdx.y * BLOCK_SIZE + tid; i < total_occurrences; i += gridDim.y * BLOCK_SIZE)
      req_top_k_device_locs[i] = 0;
    return;
  }

  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
  const int64_t total_warps = static_cast<int64_t>(gridDim.y) * NUM_WARPS;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.y) * NUM_WARPS + warp_id;
  const int64_t occ = static_cast<int64_t>(lane_id) * total_warps + global_warp;
  const int64_t rid = req_pool_indices[bid];
  const int64_t buffer_offset = rid * buffer_stride_0;

  int32_t* req_device_buffer_tokens = device_buffer_tokens + buffer_offset;
  int32_t* req_device_buffer_locs = device_buffer_locs + buffer_offset;
  const int64_t* req_host_cache_locs = host_cache_locs + rid * host_stride;
  int64_t* req_ring_hash_keys = cache_state.hash_primary + rid * cache_state.hash_stride;
  int64_t* req_ring_hash_vals = cache_state.hash_secondary + rid * cache_state.hash_stride;
  int32_t* req_cache_ref_bits = cache_state.ref_epochs + rid * cache_state.ref_epoch_stride;
  int32_t* req_scratch_locs = miss_workspace.locs + rid * miss_workspace.loc_stride;
  int32_t* req_scratch_tokens = miss_workspace.metadata + rid * miss_workspace.metadata_stride;
  auto* req_scratch_table = reinterpret_cast<unsigned long long*>(req_scratch_tokens);
  auto* req_scratch_indices = req_scratch_table + total_occurrences;
  int32_t* req_compact_hash_positions = req_scratch_tokens + 4 * total_occurrences;
  int32_t* req_work_count = miss_workspace.counters + miss_workspace.counter_capacity + rid;
  int32_t* req_union_hit_count = miss_workspace.counters + 2 * miss_workspace.counter_capacity + rid;
  int32_t* req_scratch_generation = miss_workspace.counters + 3 * miss_workspace.counter_capacity + rid;
  using RingState = PackedRingState<HOT_BUFFER_SIZE>;
  const int32_t cache_epoch = RingState::next_epoch(cache_state.ring_state[rid]);
  const uint32_t packed_scratch_generation = static_cast<uint32_t>(*req_scratch_generation);
  const bool hash_degraded = (packed_scratch_generation & HASH_DEGRADED_FLAG) != 0;
  uint32_t next_scratch_epoch = (packed_scratch_generation & SCRATCH_EPOCH_MASK) + 1;
  next_scratch_epoch = next_scratch_epoch > SCRATCH_EPOCH_MASK ? 1 : next_scratch_epoch;
  const int32_t scratch_epoch = static_cast<int32_t>(next_scratch_epoch);
  const int32_t* req_top_k_tokens = top_k_tokens + bid * top_k_tokens_stride;

  int32_t token = -1;
  int32_t loc = -1;
  int32_t cache_slot = -1;
  bool copy_owner = false;
  int32_t miss_idx = -1;
  int64_t src_loc = -1;
  bool needs_cache_lookup = false;
  if (occ < total_occurrences) {
    const int64_t step = occ / NUM_TOP_K;
    token = req_top_k_tokens[occ];
    const int64_t seq_len = static_cast<int64_t>(seq_lens[bid * NUM_STEPS + step]);
    if (token >= 0 && token < seq_len) {
      int32_t direct_loc = -1;
      if (try_get_extra_page_device_loc<HOT_BUFFER_SIZE>(
              token, seq_len, req_device_buffer_tokens, req_device_buffer_locs, page_size, &direct_loc)) {
        loc = direct_loc;
      } else {
        needs_cache_lookup = true;
      }
    }
  }

  // The flattened occurrence mapping places the same top-k position from
  // different speculative steps in one warp. Stable hits only need one Ring lookup.
  int32_t lookup_owner_lane = lane_id;
  bool reuse_owner_loc = false;
  if (total_warps <= NUM_TOP_K && NUM_TOP_K % total_warps == 0) {
    const int32_t lanes_per_step = static_cast<int32_t>(NUM_TOP_K / total_warps);
    if (lanes_per_step > 0 && NUM_STEPS * lanes_per_step <= WARP_SIZE) {
      lookup_owner_lane = lane_id % lanes_per_step;
      const int32_t owner_token = __shfl_sync(FULL_WARP_MASK, token, lookup_owner_lane, WARP_SIZE);
      const int32_t owner_needs_lookup = __shfl_sync(FULL_WARP_MASK, needs_cache_lookup ? 1 : 0, lookup_owner_lane, WARP_SIZE);
      reuse_owner_loc =
          needs_cache_lookup && lane_id != lookup_owner_lane && owner_needs_lookup != 0 && owner_token == token;
    }
  }

  if (needs_cache_lookup && !reuse_owner_loc) {
    cache_slot = hot_cache_lookup<HOT_BUFFER_SIZE>(
        req_ring_hash_keys, req_ring_hash_vals, cache_state.hash_size, token, req_device_buffer_tokens, hash_degraded);
    if (cache_slot >= 0) {
      loc = req_device_buffer_locs[cache_slot];
    } else {
      src_loc = req_host_cache_locs[token];
      if (src_loc >= 0) {
        int32_t hash_pos = hash_slot(token, static_cast<int>(total_occurrences));
        const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
        const auto token_bits = static_cast<uint32_t>(token);
        const auto packed = epoch_bits | token_bits;
        for (int64_t attempt = 0; attempt < total_occurrences; ++attempt) {
          auto old = atomicCAS(req_scratch_table + hash_pos, 0ull, 0ull);
          if (static_cast<uint32_t>(old >> 32) != static_cast<uint32_t>(scratch_epoch)) {
            const auto claimed = atomicCAS(req_scratch_table + hash_pos, old, packed);
            if (claimed == old) {
              const int32_t unique_idx = atomicAdd(req_work_count, 1);
              if constexpr (RecordMissPlan) {
                miss_idx = unique_idx;
              }
              req_compact_hash_positions[unique_idx] = hash_pos;
              __threadfence();
              atomicExch(req_scratch_indices + hash_pos, epoch_bits | static_cast<uint32_t>(unique_idx));
              if (unique_idx < miss_workspace.loc_stride) {
                loc = req_scratch_locs[unique_idx];
                copy_owner = loc >= 0;
              }
              break;
            }
            continue;
          }
          if (static_cast<uint32_t>(old) == token_bits) {
            auto index_entry = atomicCAS(req_scratch_indices + hash_pos, 0ull, 0ull);
            while (static_cast<uint32_t>(index_entry >> 32) != static_cast<uint32_t>(scratch_epoch)) {
              index_entry = atomicCAS(req_scratch_indices + hash_pos, 0ull, 0ull);
            }
            const int32_t unique_idx = static_cast<int32_t>(static_cast<uint32_t>(index_entry));
            if (unique_idx < miss_workspace.loc_stride) {
              loc = req_scratch_locs[unique_idx];
            }
            break;
          }
          hash_pos = next_hash_slot(hash_pos, static_cast<int>(total_occurrences));
        }
      }
    }
  }

  const int32_t owner_loc = __shfl_sync(FULL_WARP_MASK, loc, lookup_owner_lane, WARP_SIZE);
  const int32_t owner_cache_slot = __shfl_sync(FULL_WARP_MASK, cache_slot, lookup_owner_lane, WARP_SIZE);
  if (reuse_owner_loc) {
    loc = owner_loc;
    cache_slot = owner_cache_slot;
  }
#if HISPARSE_OPTIMIZE_HITS
  // Reused cross-step hits are marked by their owner lane. Aggregate newly
  // marked slots before touching the request-wide counter.
  const bool new_hit = cache_slot >= 0 && !reuse_owner_loc &&
      mark_cache_epoch(req_cache_ref_bits + cache_slot, cache_epoch);
  const BallotMask new_hits = __ballot_sync(FULL_WARP_MASK, new_hit);
  if (lane_id == 0 && new_hits != 0) {
    atomicAdd(req_union_hit_count, __popcll(static_cast<unsigned long long>(new_hits)));
  }
#else
  if (cache_slot >= 0) {
    if (mark_cache_epoch(req_cache_ref_bits + cache_slot, cache_epoch)) {
      atomicAdd(req_union_hit_count, 1);
    }
  }
#endif
  if (occ < total_occurrences) {
    req_top_k_device_locs[occ] = loc;
  }

  BallotMask copy_mask = __ballot_sync(FULL_WARP_MASK, copy_owner);
#if HISPARSE_COPY_GROUP_SIZE < 64
  // Small aligned rows benefit from concurrent copies. Large or unaligned
  // gather rows retain full-warp coalescing (measured on C500).
  if (ITEM_SIZE_BYTES <= 128 && (ITEM_SIZE_BYTES % 8 == 0 || ITEM_SIZE_BYTES == 1)) {
    transfer_misses_grouped<RecordMissPlan>(copy_mask, lane_id, src_loc, loc, miss_idx,
        host_cache_k, device_buffer_k, ITEM_SIZE_BYTES, miss_src_out, miss_dst_out, bid * plan_stride);
  } else
#endif
  {
    while (copy_mask != 0) {
      const int owner_lane = first_set_lane(copy_mask);
      const int32_t copy_token = __shfl_sync(FULL_WARP_MASK, token, owner_lane, WARP_SIZE);
      const int32_t copy_loc = __shfl_sync(FULL_WARP_MASK, loc, owner_lane, WARP_SIZE);
      const int64_t copy_src_loc = __shfl_sync(FULL_WARP_MASK, src_loc, owner_lane, WARP_SIZE);
      if (copy_token >= 0 && copy_loc >= 0 && copy_src_loc >= 0) {
        if constexpr (RecordMissPlan) {
          const int32_t copy_miss_idx = __shfl_sync(FULL_WARP_MASK, miss_idx, owner_lane, WARP_SIZE);
          if (lane_id == owner_lane) {
            miss_src_out[bid * plan_stride + copy_miss_idx] = copy_src_loc;
            miss_dst_out[bid * plan_stride + copy_miss_idx] = copy_loc;
          }
        }
        const auto src_k = static_cast<const char*>(host_cache_k) + copy_src_loc * ITEM_SIZE_BYTES;
        auto dst_k = static_cast<char*>(device_buffer_k) + static_cast<int64_t>(copy_loc) * ITEM_SIZE_BYTES;
        transfer_item_warp(lane_id, src_k, dst_k, ITEM_SIZE_BYTES);
      }
      copy_mask &= ~(static_cast<BallotMask>(1) << owner_lane);
    }
  }
}

template <int HOT_BUFFER_SIZE, bool RecordMissPlan>
__global__ void load_cache_to_device_buffer_spec_commit_kernel(
    const int32_t* __restrict__ top_k_tokens,
    int32_t* __restrict__ top_k_device_locs,
    int32_t* __restrict__ device_buffer_tokens,
    int32_t* __restrict__ device_buffer_locs,
    const int64_t* __restrict__ host_cache_locs,
    const void* __restrict__ host_cache_k,
    void* __restrict__ device_buffer_k,
    const int64_t* __restrict__ req_pool_indices,
    SpecCacheState cache_state,
    SpecMissWorkspace miss_workspace,
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ miss_src_out,
    int32_t* __restrict__ miss_dst_out,
    int32_t* __restrict__ miss_count_out,
    int64_t top_k_tokens_stride,
    int64_t top_k_device_locs_stride,
    int64_t buffer_stride_0,
    int64_t host_stride,
    int64_t plan_stride, int NUM_TOP_K, int NUM_STEPS, int ITEM_SIZE_BYTES,
    const int32_t* seq_lens) {
  // Same-stream launch order supplies the grid-wide dependency on C500.
  const int bid = blockIdx.x;
  if (bid >= num_real_reqs[0]) return;

  const int lane_id = threadIdx.x % WARP_SIZE;
  const int64_t rid = req_pool_indices[bid];
  const int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
  using RingState = PackedRingState<HOT_BUFFER_SIZE>;
  const int32_t packed_ring_state = cache_state.ring_state[rid];
  const int32_t cache_epoch = RingState::next_epoch(packed_ring_state);
  const int32_t clock_cursor = RingState::cursor(packed_ring_state);
  const int64_t buffer_offset = rid * buffer_stride_0;
  int32_t* req_device_buffer_tokens = device_buffer_tokens + buffer_offset;
  int32_t* req_device_buffer_locs = device_buffer_locs + buffer_offset;
  int64_t* req_ring_hash_keys = cache_state.hash_primary + rid * cache_state.hash_stride;
  int64_t* req_ring_hash_vals = cache_state.hash_secondary + rid * cache_state.hash_stride;
  int32_t* req_cache_ref_bits = cache_state.ref_epochs + rid * cache_state.ref_epoch_stride;
  int32_t* req_scratch_locs = miss_workspace.locs + rid * miss_workspace.loc_stride;
  int32_t* req_scratch_tokens = miss_workspace.metadata + rid * miss_workspace.metadata_stride;
  const auto* req_scratch_table = reinterpret_cast<const unsigned long long*>(req_scratch_tokens);
  auto* req_scratch_indices = reinterpret_cast<unsigned long long*>(req_scratch_tokens) + total_occurrences;
  int32_t* req_compact_hash_positions = req_scratch_tokens + 4 * total_occurrences;
  const int64_t* req_host_cache_locs = host_cache_locs + rid * host_stride;
  const int32_t* req_top_k_tokens = top_k_tokens + bid * top_k_tokens_stride;
  int32_t* req_top_k_device_locs = top_k_device_locs + bid * top_k_device_locs_stride;
  int32_t* req_work_count = miss_workspace.counters + miss_workspace.counter_capacity + rid;
  int32_t* req_union_hit_count = miss_workspace.counters + 2 * miss_workspace.counter_capacity + rid;
  int32_t* req_scratch_generation = miss_workspace.counters + 3 * miss_workspace.counter_capacity + rid;
  const uint32_t packed_scratch_generation = static_cast<uint32_t>(*req_scratch_generation);
  const bool hash_degraded = (packed_scratch_generation & HASH_DEGRADED_FLAG) != 0;
  uint32_t next_scratch_epoch = (packed_scratch_generation & SCRATCH_EPOCH_MASK) + 1;
  next_scratch_epoch = next_scratch_epoch > SCRATCH_EPOCH_MASK ? 1 : next_scratch_epoch;
  const int32_t scratch_epoch = static_cast<int32_t>(next_scratch_epoch);
  const int32_t miss_count = *req_work_count;
  const int32_t union_hit_count = *req_union_hit_count;
#if HISPARSE_OPTIMIZE_HITS
  // All threads observe the same completed gather counters. No cache eviction
  // or block barriers are needed when there are no misses.
  if (miss_count == 0) {
    if (threadIdx.x == 0) {
      miss_workspace.counters[rid] = 0;
      if constexpr (RecordMissPlan) miss_count_out[bid] = 0;
      *req_work_count = 0;
      *req_union_hit_count = 0;
      *req_scratch_generation = static_cast<int32_t>(
          static_cast<uint32_t>(scratch_epoch) | (hash_degraded ? HASH_DEGRADED_FLAG : 0));
      cache_state.ring_state[rid] = RingState::pack(cache_epoch, clock_cursor);
    }
    return;
  }
#endif
  const bool scratch_overflow = miss_count > miss_workspace.loc_stride;
  const int64_t compact_iterations = (miss_count + blockDim.x - 1) / blockDim.x;
  const bool lock_free_single_pass = compact_iterations == 1;

  // The union fast path can preserve every token needed by this speculative group.
  // Its victim selection below partitions the ring by miss ordinal, avoiding
  // a full hot-cache scan while keeping all current union hits protected.
  __shared__ int32_t s_use_union_clock;
  __shared__ int32_t s_approx_admission_budget;
  __shared__ int32_t s_hash_degraded;
  if (threadIdx.x == 0) {
    s_use_union_clock = miss_count + union_hit_count <= HOT_BUFFER_SIZE;
    const int32_t mandatory_direct_misses =
        scratch_overflow ? miss_count - static_cast<int32_t>(miss_workspace.loc_stride) : 0;
    s_approx_admission_budget =
        s_use_union_clock ? 0
                          : (scratch_overflow ? max(0, HOT_BUFFER_SIZE - union_hit_count - mandatory_direct_misses)
                                              : HOT_BUFFER_SIZE);
    s_hash_degraded = hash_degraded;
  }
  __syncthreads();
#if defined(MCOPLIB_HISPARSE_TEST_BASELINE) || defined(MCOPLIB_HISPARSE_TEST_NETWORK_BASELINE)
  if (!s_use_union_clock) {
#else
  // Zero admission budget implies overflow; gather already protected all hits.
  if (!s_use_union_clock && s_approx_admission_budget > 0) {
#endif
    // The complete union is already available from hot + scratch for this
    // attention call. Only the cache update is approximate: keep the most
    // recent speculative working set and avoid replaying four LRU passes.
    if (!scratch_overflow) {
      for (int32_t slot = threadIdx.x; slot < HOT_BUFFER_SIZE; slot += blockDim.x) {
        req_cache_ref_bits[slot] = 0;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      *req_union_hit_count = 0;
    }
    __syncthreads();
    const int64_t admission_step = NUM_STEPS > APPROX_ADMISSION_STEPS ? NUM_STEPS - APPROX_ADMISSION_STEPS : 0;
    const int64_t admission_start = admission_step * NUM_TOP_K;
    for (int64_t occ = admission_start + threadIdx.x; occ < total_occurrences; occ += blockDim.x) {
      const int32_t token = req_top_k_tokens[occ];
      if (token < 0 || token >= seq_lens[bid * NUM_STEPS + occ / NUM_TOP_K]) {
        continue;
      }
      const int32_t slot = hot_cache_lookup<HOT_BUFFER_SIZE>(
          req_ring_hash_keys,
          req_ring_hash_vals,
          cache_state.hash_size,
          token,
          req_device_buffer_tokens,
          s_hash_degraded != 0);
      if (slot >= 0) {
        mark_cache_epoch(req_cache_ref_bits + slot, cache_epoch);
        continue;
      }
      const int32_t unique_idx = scratch_union_lookup(
          req_scratch_table,
          req_scratch_indices,
          static_cast<int32_t>(total_occurrences),
          static_cast<uint32_t>(scratch_epoch),
          token);
      if (unique_idx >= 0 && unique_idx < miss_workspace.loc_stride) {
        const int32_t old_metadata = atomicOr(req_compact_hash_positions + unique_idx, COMPACT_APPROX_CLAIM_FLAG);
        if ((old_metadata & COMPACT_APPROX_CLAIM_FLAG) == 0) {
          const int32_t admission_ordinal = atomicAdd(req_union_hit_count, 1);
          if (admission_ordinal < s_approx_admission_budget) {
            atomicOr(req_compact_hash_positions + unique_idx, COMPACT_APPROX_ADMIT_FLAG);
          }
        }
      }
    }
    __syncthreads();
  }

  for (int64_t iteration = 0; iteration < compact_iterations; ++iteration) {
    const int64_t compact_idx = threadIdx.x + iteration * blockDim.x;
    bool copy_owner = false;
    int64_t copy_src_loc = -1;
    int32_t copy_dst_loc = -1;
    int64_t hash_pos = -1;
    int32_t token = -1;
    int32_t unique_idx = -1;
    int32_t victim = -1;
    bool direct_overflow = false;
    bool rotate_compact = false;

    if (compact_idx < miss_count) {
      const int32_t compact_entry = req_compact_hash_positions[compact_idx];
      hash_pos = compact_entry & COMPACT_HASH_MASK;
      const auto packed = req_scratch_table[hash_pos];
      const auto index_entry = req_scratch_indices[hash_pos];
      if (static_cast<uint32_t>(packed >> 32) == static_cast<uint32_t>(scratch_epoch) &&
          static_cast<uint32_t>(index_entry >> 32) == static_cast<uint32_t>(scratch_epoch)) {
        token = static_cast<int32_t>(static_cast<uint32_t>(packed));
        unique_idx = static_cast<int32_t>(static_cast<uint32_t>(index_entry));
        direct_overflow = scratch_overflow && unique_idx >= miss_workspace.loc_stride;
        const bool approximate_admission = !s_use_union_clock && (compact_entry & COMPACT_APPROX_ADMIT_FLAG) != 0;
        rotate_compact = unique_idx < miss_workspace.loc_stride && (s_use_union_clock || approximate_admission);

        if ((direct_overflow || rotate_compact) && s_use_union_clock) {
          uint32_t oldest_age = 0;
          const int32_t partition_size = (HOT_BUFFER_SIZE - 1 - compact_idx) / miss_count + 1;
          const int32_t sample_count = min(partition_size, CLOCK_VICTIM_SAMPLES);
          for (int32_t sample = 0; sample < sample_count; ++sample) {
            const int32_t partition_offset = sample * partition_size / sample_count;
            const int32_t linear = compact_idx + partition_offset * miss_count;
            const int32_t candidate = (clock_cursor + linear) % HOT_BUFFER_SIZE;
            const int32_t ref_epoch = req_cache_ref_bits[candidate];
            if (ref_epoch == cache_epoch) {
              continue;
            }
            const uint32_t age =
                (static_cast<uint32_t>(cache_epoch) - static_cast<uint32_t>(ref_epoch)) & RingState::EPOCH_MASK;
            if (victim < 0 || age > oldest_age) {
              victim = candidate;
              oldest_age = age;
            }
          }
          if (victim >= 0) {
            req_cache_ref_bits[victim] = cache_epoch;
          }
        } else if (direct_overflow || rotate_compact) {
          const int32_t scratch_capacity = static_cast<int32_t>(miss_workspace.loc_stride);
          const int32_t victim_count = direct_overflow ? miss_count - scratch_capacity : miss_count;
          const int32_t victim_ordinal = direct_overflow ? unique_idx - scratch_capacity : unique_idx;
          for (int32_t linear = victim_ordinal; linear < HOT_BUFFER_SIZE; linear += victim_count) {
            const int32_t candidate = static_cast<int32_t>(
                (static_cast<uint32_t>(linear) * 2654435761u + static_cast<uint32_t>(cache_epoch)) % HOT_BUFFER_SIZE);
            const int32_t observed = req_cache_ref_bits[candidate];
            if (observed == cache_epoch) {
              continue;
            }
            if (lock_free_single_pass) {
              req_cache_ref_bits[candidate] = cache_epoch;
              victim = candidate;
              break;
            }
            if (atomicCAS(req_cache_ref_bits + candidate, observed, cache_epoch) == observed) {
              victim = candidate;
              break;
            }
          }
        }
      }
    }

    // Ring partitions are disjoint. Mark their direct choices before the rare
    // fallback probes globally for a partition that had no available slot.
    __syncthreads();

    if ((direct_overflow || rotate_compact) && victim < 0) {
      const uint32_t start =
          (static_cast<uint32_t>(clock_cursor) + static_cast<uint32_t>(compact_idx) * 2654435761u) % HOT_BUFFER_SIZE;
      for (int32_t attempt = 0; attempt < HOT_BUFFER_SIZE; ++attempt) {
        const int32_t candidate =
            static_cast<int32_t>((start + static_cast<uint32_t>(attempt) * 2654435761u) % HOT_BUFFER_SIZE);
        const int32_t observed = req_cache_ref_bits[candidate];
        if (observed == cache_epoch) {
          continue;
        }
        if (atomicCAS(req_cache_ref_bits + candidate, observed, cache_epoch) == observed) {
          victim = candidate;
          break;
        }
      }
    }

    if (direct_overflow || rotate_compact) {
      if (victim >= 0) {
        const int32_t old_loc = req_device_buffer_locs[victim];
        const int32_t new_loc = direct_overflow ? old_loc : req_scratch_locs[unique_idx];
        if (new_loc >= 0 && old_loc >= 0) {
          const int32_t old_token = req_device_buffer_tokens[victim];
          req_device_buffer_tokens[victim] = token;
          req_cache_ref_bits[victim] = cache_epoch;
          if (rotate_compact) {
            req_device_buffer_locs[victim] = new_loc;
            req_scratch_locs[unique_idx] = old_loc;
          } else {
            const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
            atomicExch(req_scratch_indices + hash_pos, epoch_bits | static_cast<uint32_t>(old_loc));
            copy_src_loc = req_host_cache_locs[token];
            copy_dst_loc = old_loc;
            copy_owner = copy_src_loc >= 0;
          }
          ring_hash_erase_atomic<HOT_BUFFER_SIZE>(
              req_ring_hash_keys, req_ring_hash_vals, cache_state.hash_size, old_token, victim);
          const int32_t inserted_slot = ring_hash_insert_atomic<HOT_BUFFER_SIZE>(
              req_ring_hash_keys, req_ring_hash_vals, cache_state.hash_size, token, victim);
          if (inserted_slot < 0) {
            atomicExch(&s_hash_degraded, 1);
          }
        }
      } else if (direct_overflow) {
        const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
        atomicExch(req_scratch_indices + hash_pos, epoch_bits | UINT32_MAX);
      }
    }

    BallotMask copy_mask = __ballot_sync(FULL_WARP_MASK, copy_owner);
#if HISPARSE_COPY_GROUP_SIZE < 64
    // Overflow copies run in only one block per request: use independent
    // groups to expose more outstanding host reads, retaining byte fallback.
    if (ITEM_SIZE_BYTES % 8 == 0 || ITEM_SIZE_BYTES == 1) {
      transfer_misses_grouped<RecordMissPlan>(copy_mask, lane_id, copy_src_loc, copy_dst_loc, unique_idx,
          host_cache_k, device_buffer_k, ITEM_SIZE_BYTES, miss_src_out, miss_dst_out, bid * plan_stride);
    } else
#endif
    {
      while (copy_mask != 0) {
        const int owner_lane = first_set_lane(copy_mask);
        const int64_t src_loc = __shfl_sync(FULL_WARP_MASK, copy_src_loc, owner_lane, WARP_SIZE);
        const int32_t dst_loc = __shfl_sync(FULL_WARP_MASK, copy_dst_loc, owner_lane, WARP_SIZE);
        if (src_loc >= 0 && dst_loc >= 0) {
          if constexpr (RecordMissPlan) {
            const int32_t miss_idx = __shfl_sync(FULL_WARP_MASK, unique_idx, owner_lane, WARP_SIZE);
            if (lane_id == owner_lane) {
              miss_src_out[bid * plan_stride + miss_idx] = src_loc;
              miss_dst_out[bid * plan_stride + miss_idx] = dst_loc;
            }
          }
          const auto src_k = static_cast<const char*>(host_cache_k) + src_loc * ITEM_SIZE_BYTES;
          auto dst_k = static_cast<char*>(device_buffer_k) + static_cast<int64_t>(dst_loc) * ITEM_SIZE_BYTES;
          transfer_item_warp(lane_id, src_k, dst_k, ITEM_SIZE_BYTES);
        }
        copy_mask &= ~(static_cast<BallotMask>(1) << owner_lane);
      }
    }
  }

  __syncthreads();
  if (scratch_overflow) {
    for (int64_t occ = threadIdx.x; occ < total_occurrences; occ += blockDim.x) {
      if (req_top_k_device_locs[occ] >= 0) {
        continue;
      }
      const int32_t token = req_top_k_tokens[occ];
      if (token < 0 || token >= seq_lens[bid * NUM_STEPS + occ / NUM_TOP_K]) {
        continue;
      }

      int32_t hash_pos = hash_slot(token, static_cast<int>(total_occurrences));
      for (int64_t attempt = 0; attempt < total_occurrences; ++attempt) {
        const auto packed = req_scratch_table[hash_pos];
        if (static_cast<uint32_t>(packed >> 32) != static_cast<uint32_t>(scratch_epoch)) {
          break;
        }
        if (static_cast<uint32_t>(packed) == static_cast<uint32_t>(token)) {
          const auto index_entry = req_scratch_indices[hash_pos];
          if (static_cast<uint32_t>(index_entry >> 32) == static_cast<uint32_t>(scratch_epoch)) {
            const uint32_t resolved_loc = static_cast<uint32_t>(index_entry);
            if (resolved_loc != UINT32_MAX) {
              req_top_k_device_locs[occ] = static_cast<int32_t>(resolved_loc);
            }
          }
          break;
        }
        hash_pos = next_hash_slot(hash_pos, static_cast<int>(total_occurrences));
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    miss_workspace.counters[rid] = miss_count;
    if constexpr (RecordMissPlan) {
      miss_count_out[bid] = miss_count;
    }
    *req_work_count = 0;
    *req_union_hit_count = 0;
    *req_scratch_generation =
        static_cast<int32_t>(static_cast<uint32_t>(scratch_epoch) | (s_hash_degraded != 0 ? HASH_DEGRADED_FLAG : 0));
    const int32_t next_cursor =
        miss_count > 0 ? (clock_cursor + min(miss_count, HOT_BUFFER_SIZE)) % HOT_BUFFER_SIZE : clock_cursor;
    cache_state.ring_state[rid] = RingState::pack(cache_epoch, next_cursor);
  }
}

template <int HOT_BUFFER_SIZE, bool RecordMissPlan>
void load_cache_to_device_buffer_spec(
    const at::Tensor& top_k_tokens,
    const at::Tensor& device_buffer_tokens,
    const at::Tensor& host_cache_locs,
    const at::Tensor& device_buffer_locs,
    const at::Tensor& host_cache_k,
    const at::Tensor& device_buffer_k,
    const at::Tensor& top_k_device_locs,
    const at::Tensor& req_pool_indices,
    const at::Tensor& seq_lens,
    const at::Tensor& cache_index,
    const at::Tensor& cache_policy,
    const at::Tensor& scratch_locs,
    const at::Tensor& scratch_state,
    const at::Tensor& num_real_reqs,
    int64_t page_size,
    const at::Tensor& miss_src_out,
    const at::Tensor& miss_dst_out,
    const at::Tensor& miss_count_out) {


  constexpr int BLOCK_SIZE = HISPARSE_GATHER_BLOCK_SIZE;
  const int NUM_STEPS = top_k_tokens.size(1);
  const int NUM_TOP_K = top_k_tokens.size(2);
  const int ITEM_SIZE_BYTES = host_cache_k.size(1) * host_cache_k.element_size();

  const int64_t bs = top_k_tokens.sizes()[0];
  const int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
  TORCH_CHECK(top_k_tokens.dim() == 3, "speculative top_k_tokens must have shape [batch, steps, top_k].");
  TORCH_CHECK(top_k_device_locs.dim() == 3, "speculative output must have shape [batch, steps, top_k].");
  TORCH_CHECK(top_k_tokens.sizes()[1] == NUM_STEPS, "top_k_tokens step dimension mismatch.");
  TORCH_CHECK(top_k_tokens.sizes()[2] == NUM_TOP_K, "top_k_tokens top-k dimension mismatch.");
  TORCH_CHECK(
      cache_index.dim() == 3 && cache_index.sizes()[1] == 2,
      "speculative cache_index must have shape [num_requests, 2, hash_size].");
  const int64_t ring_hash_size = cache_index.sizes()[2];
  TORCH_CHECK(
      ring_hash_size > 0 && (ring_hash_size & (ring_hash_size - 1)) == 0, "ring hash capacity must be a power of two.");
  TORCH_CHECK(
      scratch_locs.dim() == 2 && scratch_locs.sizes()[1] > 0,
      "speculative scratch_locs must have shape [num_requests, scratch_capacity].");
  const int64_t num_request_slots = scratch_locs.sizes()[0];
  TORCH_CHECK(
      cache_index.sizes()[0] >= num_request_slots,
      "speculative cache_index request capacity is smaller than scratch_locs.");
  TORCH_CHECK(
      cache_policy.dim() == 2 && cache_policy.sizes()[0] >= num_request_slots + 1 &&
          cache_policy.sizes()[1] >= HOT_BUFFER_SIZE,
      "speculative cache_policy must contain one CLOCK control row and one reference-epoch row per request.");
  TORCH_CHECK(
      scratch_state.dim() == 2 && scratch_state.sizes()[0] >= num_request_slots + 1 &&
          scratch_state.sizes()[1] >= 4 * num_request_slots && scratch_state.sizes()[1] >= 5 * total_occurrences,
      "speculative scratch_state must contain one counter row and one miss-metadata row per request.");
  TORCH_CHECK(scratch_state.strides()[0] % 2 == 0, "speculative scratch metadata stride must be 64-bit aligned.");

  const int64_t host_stride = host_cache_locs.sizes()[1];
  TORCH_CHECK(
      host_stride <= PackedRingEntry<HOT_BUFFER_SIZE>::TOKEN_CAPACITY,
      "speculative packed ring metadata supports sequence lengths up to ",
      PackedRingEntry<HOT_BUFFER_SIZE>::TOKEN_CAPACITY,
      ", got ",
      host_stride);
  const int64_t buffer_stride_0 = device_buffer_tokens.strides()[0];
  const int64_t top_k_tokens_stride = top_k_tokens.strides()[0];
  const int64_t top_k_device_locs_stride = top_k_device_locs.strides()[0];
  const int64_t cache_index_stride_0 = cache_index.strides()[0];
  const int64_t cache_index_stride_1 = cache_index.strides()[1];
  const int64_t cache_policy_stride_0 = cache_policy.strides()[0];
  const int64_t scratch_stride_0 = scratch_locs.strides()[0];
  const int64_t scratch_state_stride_0 = scratch_state.strides()[0];
  int64_t* const miss_src_ptr = RecordMissPlan ? static_cast<int64_t*>(miss_src_out.data_ptr()) : nullptr;
  int32_t* const miss_dst_ptr = RecordMissPlan ? static_cast<int32_t*>(miss_dst_out.data_ptr()) : nullptr;
  int32_t* const miss_count_ptr = RecordMissPlan ? static_cast<int32_t*>(miss_count_out.data_ptr()) : nullptr;
  const int64_t plan_stride = RecordMissPlan ? miss_src_out.strides()[0] : 0;
  if constexpr (RecordMissPlan) {
    TORCH_CHECK(
        miss_src_out.dim() == 2 && miss_src_out.sizes()[0] >= bs && miss_src_out.sizes()[1] >= total_occurrences,
        "speculative miss_src must have shape [batch, >= steps * top_k].");
    TORCH_CHECK(
        miss_dst_out.dim() == 2 && miss_dst_out.sizes()[0] >= bs && miss_dst_out.sizes()[1] >= total_occurrences,
        "speculative miss_dst must have shape [batch, >= steps * top_k].");
    TORCH_CHECK(
        miss_count_out.dim() == 1 && miss_count_out.sizes()[0] >= bs,
        "speculative miss_count must have shape [batch].");
    TORCH_CHECK(miss_dst_out.strides()[0] == plan_stride, "speculative miss_src/miss_dst row strides differ.");
  }

  // Preserve the device kernels' independent restrict-qualified views while
  // exposing only four packed tensors through FFI. Row 0 is the control
  // plane; request-owned rows begin at row 1.
  auto* cache_index_ptr = static_cast<int64_t*>(cache_index.data_ptr());
  auto* cache_policy_ptr = static_cast<int32_t*>(cache_policy.data_ptr());
  auto* scratch_state_ptr = static_cast<int32_t*>(scratch_state.data_ptr());
  const SpecCacheState cache_state{
      cache_index_ptr,
      cache_index_ptr + cache_index_stride_1,
      cache_policy_ptr,
      cache_policy_ptr + cache_policy_stride_0,
      cache_index_stride_0,
      ring_hash_size,
      cache_policy_stride_0};
  const SpecMissWorkspace miss_workspace{
      static_cast<int32_t*>(scratch_locs.data_ptr()),
      scratch_state_ptr + scratch_state_stride_0,
      scratch_state_ptr,
      scratch_stride_0,
      scratch_state_stride_0,
      num_request_slots};
  const c10::cuda::CUDAGuard guard(top_k_tokens.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(top_k_tokens.get_device());
  if (bs == 0) return;
  cudaPointerAttributes host_attributes{};
  C10_CUDA_CHECK(cudaPointerGetAttributes(&host_attributes, host_cache_k.data_ptr()));
  TORCH_CHECK(host_attributes.type == cudaMemoryTypeHost && host_attributes.devicePointer,
              "host cache must have a device-accessible pinned mapping");
  const void* mapped_host_cache = host_attributes.devicePointer;

  int commit_threads = 512;
#if defined(USE_MACA) && !defined(MCOPLIB_HISPARSE_TEST_BASELINE) && !defined(MCOPLIB_HISPARSE_TEST_NETWORK_BASELINE)
  if constexpr (HOT_BUFFER_SIZE == 4096) {
    // The logged C500 shape benefits from twice as many commit copy workers.
    // Keep runtime dimensions in the kernels and the general launch unchanged.
    if (bs <= 2 && NUM_STEPS == 4 && NUM_TOP_K == 2048 && ITEM_SIZE_BYTES == 656 &&
        page_size == 64 && scratch_stride_0 == 4096 &&
        at::cuda::getDeviceProperties(top_k_tokens.get_device())->multiProcessorCount == 104) {
      commit_threads = 1024;
    }
  }
#endif
  const uint32_t tiles = static_cast<uint32_t>((total_occurrences + BLOCK_SIZE - 1) / BLOCK_SIZE);
  load_cache_to_device_buffer_spec_gather_kernel<BLOCK_SIZE, HOT_BUFFER_SIZE, RecordMissPlan>
      <<<dim3(bs, tiles), BLOCK_SIZE, 0, stream>>>(
      static_cast<const int32_t*>(top_k_tokens.data_ptr()),
      static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
      static_cast<const int64_t*>(host_cache_locs.data_ptr()),
      static_cast<int32_t*>(device_buffer_locs.data_ptr()),
      mapped_host_cache,
      device_buffer_k.data_ptr(),
      static_cast<int32_t*>(top_k_device_locs.data_ptr()),
      static_cast<const int64_t*>(req_pool_indices.data_ptr()),
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      cache_state,
      miss_workspace,
      static_cast<const int32_t*>(num_real_reqs.data_ptr()),
      miss_src_ptr,
      miss_dst_ptr,
      miss_count_ptr,
      buffer_stride_0,
      host_stride,
      top_k_tokens_stride,
      top_k_device_locs_stride,
      plan_stride,
      page_size, NUM_TOP_K, NUM_STEPS, ITEM_SIZE_BYTES);

  load_cache_to_device_buffer_spec_commit_kernel<HOT_BUFFER_SIZE, RecordMissPlan>
      <<<bs, commit_threads, 0, stream>>>(
          static_cast<const int32_t*>(top_k_tokens.data_ptr()),
          static_cast<int32_t*>(top_k_device_locs.data_ptr()),
          static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
          static_cast<int32_t*>(device_buffer_locs.data_ptr()),
          static_cast<const int64_t*>(host_cache_locs.data_ptr()),
          mapped_host_cache,
          device_buffer_k.data_ptr(),
          static_cast<const int64_t*>(req_pool_indices.data_ptr()),
          cache_state,
          miss_workspace,
          static_cast<const int32_t*>(num_real_reqs.data_ptr()),
          miss_src_ptr,
          miss_dst_ptr,
          miss_count_ptr,
          top_k_tokens_stride,
          top_k_device_locs_stride,
          buffer_stride_0,
          host_stride,
          plan_stride, NUM_TOP_K, NUM_STEPS, ITEM_SIZE_BYTES, seq_lens.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace mcop_hisparse

namespace mcop_hisparse {
void hisparse_spec(
    const at::Tensor& top_k_tokens,
    const at::Tensor& device_buffer_tokens,
    const at::Tensor& host_cache_locs,
    const at::Tensor& device_buffer_locs,
    const at::Tensor& host_cache_k,
    const at::Tensor& device_buffer_k,
    const at::Tensor& top_k_device_locs,
    const at::Tensor& req_pool_indices,
    const at::Tensor& seq_lens,
    const at::Tensor& cache_index,
    const at::Tensor& cache_policy,
    const at::Tensor& scratch_locs,
    const at::Tensor& scratch_state,
    const at::Tensor& num_real_reqs,
    int64_t page_size,
    const at::Tensor& miss_src_out,
    const at::Tensor& miss_dst_out,
    const at::Tensor& miss_count_out) {
  TORCH_CHECK(top_k_tokens.is_cuda() && top_k_tokens.dim() == 3, "top_k_tokens must be CUDA [batch, steps, top_k]");
  const auto device = top_k_tokens.device();
  const auto check = [&](const at::Tensor& t, at::ScalarType dtype, int rank, const char* name) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == dtype &&
                t.dim() == rank && t.is_contiguous(), name, ": invalid device, dtype, rank or layout");
  };
  check(top_k_tokens, at::kInt, 3, "top_k_tokens");
  check(device_buffer_tokens, at::kInt, 2, "device_buffer_tokens");
  check(host_cache_locs, at::kLong, 2, "host_cache_locs");
  check(device_buffer_locs, at::kInt, 2, "device_buffer_locs");
  check(top_k_device_locs, at::kInt, 3, "top_k_device_locs");
  check(req_pool_indices, at::kLong, 1, "req_pool_indices");
  check(seq_lens, at::kInt, 1, "seq_lens");
  check(cache_index, at::kLong, 3, "cache_index");
  check(cache_policy, at::kInt, 2, "cache_policy");
  check(scratch_locs, at::kInt, 2, "scratch_locs");
  check(scratch_state, at::kInt, 2, "scratch_state");
  check(num_real_reqs, at::kInt, 1, "num_real_reqs");
  const int64_t batch = top_k_tokens.size(0), steps = top_k_tokens.size(1), k = top_k_tokens.size(2);
  const int64_t requests = scratch_locs.size(0), hot = cache_policy.size(1);
  TORCH_CHECK(steps >= 2 && steps <= 4 && k >= 1024 && steps * k <= 8192, "requires 2-4 steps, top_k >= 1024, steps * top_k <= 8192");
  TORCH_CHECK(requests <= hot && batch <= requests, "request capacity exceeds control row");
  TORCH_CHECK(top_k_device_locs.sizes() == top_k_tokens.sizes(), "output shape mismatch");
  TORCH_CHECK(req_pool_indices.numel() == batch && seq_lens.numel() == batch * steps &&
              num_real_reqs.numel() == 1, "invalid request metadata");
  TORCH_CHECK(device_buffer_tokens.size(0) == requests &&
              device_buffer_locs.sizes() == device_buffer_tokens.sizes() &&
              host_cache_locs.size(0) == requests &&
              device_buffer_tokens.size(1) == hot + page_size && page_size >= 0, "invalid cache layout");
  TORCH_CHECK(host_cache_k.device().is_cpu() && host_cache_k.is_pinned() &&
              host_cache_k.dim() == 2 && host_cache_k.is_contiguous(), "host_cache must be contiguous pinned CPU memory");
  TORCH_CHECK(device_buffer_k.device() == device && device_buffer_k.dim() == 2 &&
              device_buffer_k.is_contiguous() && device_buffer_k.scalar_type() == host_cache_k.scalar_type() &&
              device_buffer_k.size(1) == host_cache_k.size(1), "device cache layout mismatch");
  TORCH_CHECK(host_cache_k.size(1) > 0 &&
              host_cache_k.size(1) * host_cache_k.element_size() <= INT32_MAX, "invalid cache item bytes");
  const bool plan = miss_src_out.numel() != 0;
  TORCH_CHECK(plan == (miss_dst_out.numel() != 0) && plan == (miss_count_out.numel() != 0),
              "all miss-plan outputs must be provided together");
  if (plan) {
    check(miss_src_out, at::kLong, 2, "miss_src");
    check(miss_dst_out, at::kInt, 2, "miss_dst");
    check(miss_count_out, at::kInt, 1, "miss_count");
  }
  // Caller owns non-overlapping hot/extra/scratch locations, valid request IDs,
  // valid host indices, initialized packed state and sufficient union capacity.
  // One request slot may occur at most once per launch.
  switch (hot) {
    case 128:
      if (plan) load_cache_to_device_buffer_spec<128, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<128, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    case 256:
      if (plan) load_cache_to_device_buffer_spec<256, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<256, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    case 512:
      if (plan) load_cache_to_device_buffer_spec<512, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<512, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    case 1024:
      if (plan) load_cache_to_device_buffer_spec<1024, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<1024, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    case 2048:
      if (plan) load_cache_to_device_buffer_spec<2048, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<2048, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    case 4096:
      if (plan) load_cache_to_device_buffer_spec<4096, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<4096, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    case 8192:
      if (plan) load_cache_to_device_buffer_spec<8192, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<8192, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    case 16384:
      if (plan) load_cache_to_device_buffer_spec<16384, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<16384, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    case 32768:
      if (plan) load_cache_to_device_buffer_spec<32768, true>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      else load_cache_to_device_buffer_spec<32768, false>(top_k_tokens, device_buffer_tokens, host_cache_locs, device_buffer_locs, host_cache_k, device_buffer_k, top_k_device_locs, req_pool_indices, seq_lens, cache_index, cache_policy, scratch_locs, scratch_state, num_real_reqs, page_size, miss_src_out, miss_dst_out, miss_count_out);
      break;
    default: TORCH_CHECK(false, "hot cache size must be a power of two from 128 to 32768");
  }
}

}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("hisparse_spec(Tensor top_k_tokens, Tensor(device_buffer_tokens!) device_buffer_tokens, Tensor host_cache_locs, Tensor(device_buffer_locs!) device_buffer_locs, Tensor host_cache_k, Tensor(device_buffer_k!) device_buffer_k, Tensor(top_k_device_locs!) top_k_device_locs, Tensor req_pool_indices, Tensor seq_lens, Tensor(cache_index!) cache_index, Tensor(cache_policy!) cache_policy, Tensor(scratch_locs!) scratch_locs, Tensor(scratch_state!) scratch_state, Tensor num_real_reqs, int page_size, Tensor(miss_src_out!) miss_src_out, Tensor(miss_dst_out!) miss_dst_out, Tensor(miss_count_out!) miss_count_out) -> ()");
  m.impl("hisparse_spec", torch::kCUDA, &mcop_hisparse::hisparse_spec);
}

