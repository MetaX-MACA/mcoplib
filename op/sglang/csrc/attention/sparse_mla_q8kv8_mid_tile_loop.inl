// Copyright 2025 SGLang Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Shared steady-state loop for the fixed-contract medium-Sq kernels.
// skip_empty_qk is a constexpr that controls QK for all-masked tiles.

  for (int base = first_tile; base < topk; base += kTile) {
    const int slot = (base / kTile) & 1;
    auto& fp8_panels = kv_slots[slot];
    const bool has_next_tile = base + kTile < topk;
    const uint32_t valid_keys = uint32_t(__ballot_sync(kWave, uint32_t(next_id) < uint32_t(rows)));
    next_id = has_next_tile ? indices[base + kTile + lane_key] : -1;

    F4 scores[2] = {};
    // The score mask below overwrites every QK result for an empty tile.
    if (!skip_empty_qk || valid_keys != 0) {
      constexpr int kStepsPerPanel = kFp8Panel / 32;
      #pragma unroll
      for (int panel = 0; panel < D / kFp8Panel; ++panel) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
          #pragma unroll
          for (int step = 0; step < kStepsPerPanel; ++step) {
            const int dim = step * 32 + col * 2;
            const int key = k * 16 + row;
            const int offset = key * kFp8Panel + (dim ^ main_fp8_kv_row_swizzle(key));
            const auto kval = *reinterpret_cast<const U2*>(&fp8_panels[panel][offset]);
            scores[k] = __builtin_mxc_mma_16x16x32f8(kval, qreg[panel * kStepsPerPanel + step], scores[k]);
          }
        }
      }
    }
    float new_m = m;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x = scores[k][j] * scale;
        scores[k][j] = ((valid_keys >> (k * 16 + col + j)) & 1) ? x : -INFINITY;
        new_m = fmaxf(new_m, scores[k][j]);
      }
    }
    const auto local = __float_as_uint(new_m);
    uint32_t peer16 = __builtin_mxc_bsm_bpermute((lane ^ 16) * 4, local);
    uint32_t peer32 = __builtin_mxc_bsm_bpermute((lane ^ 32) * 4, local);
    uint32_t peer48 = __builtin_mxc_bsm_bpermute((lane ^ 48) * 4, local);
    asm volatile("" : "+r"(peer16), "+r"(peer32), "+r"(peer48));
    const float first = fmaxf(new_m, __uint_as_float(peer16));
    const float second = fmaxf(__uint_as_float(peer32), __uint_as_float(peer48));
    new_m = fmaxf(first, second);
    const float probability_max = new_m == -INFINITY ? 0.f : new_m;
    const float prev = __expf(m - probability_max);
    if constexpr (OverlapP) {
      float partial = 0.f;
      const auto make_probability = [&](int k) {
        F4 probability;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float w = __expf(scores[k][j] - probability_max);
          partial += w;
          probability[j] = w;
        }
        return probability;
      };
      const auto pack = [&](int k, F4 probability) {
        const F4 scaled = probability * kProbScale;
        const uint32_t main = __builtin_mxc_cvt_pk4_f32tof8(scaled);
        const int word = k * 4 + col / 4;
        p_packed[word / 2][sh].words[word % 2] = {main, pack_probability_residual(scaled, main)};
      };
      pack(0, make_probability(0));
      const F4 last_probability = make_probability(1);
      // Exchange the partial sums while the final P fragment becomes visible.
      const uint32_t local_sum = __float_as_uint(partial);
      uint32_t sum16 = __builtin_mxc_bsm_bpermute((lane ^ 16) * 4, local_sum);
      uint32_t sum32 = __builtin_mxc_bsm_bpermute((lane ^ 32) * 4, local_sum);
      uint32_t sum48 = __builtin_mxc_bsm_bpermute((lane ^ 48) * 4, local_sum);
      pack(1, last_probability);
      m = new_m;
      __syncthreads();
      // The P publication barrier also completes the shared-memory exchanges.
      asm volatile("" : "+r"(sum16), "+r"(sum32), "+r"(sum48));
      const float lower_pair = partial + __uint_as_float(sum16);
      const float upper_pair = __uint_as_float(sum32) + __uint_as_float(sum48);
      partial = lower_pair + upper_pair;
      sum = sum * prev + partial;
    } else {
      float partial = 0.f;
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        F4 probability;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float w = __expf(scores[k][j] - probability_max);
          partial += w;
          probability[j] = w;
        }
        const F4 scaled = probability * kProbScale;
        const uint32_t main = __builtin_mxc_cvt_pk4_f32tof8(scaled);
        const int word = k * 4 + col / 4;
        p_packed[word / 2][sh].words[word % 2] = {main, pack_probability_residual(scaled, main)};
      }
      partial += __shfl_xor_sync(kWave, partial, 16);
      partial += __shfl_xor_sync(kWave, partial, 32);
      sum = sum * prev + partial;
      m = new_m;
      __syncthreads();
    }

    using U4 = uint32_t __attribute__((vector_size(16)));
    U4 packed;
    // Read published P while issuing the next copy, preserving the V load schedule.
    if constexpr (PrefetchP) {
      __builtin_memcpy(&packed, &p_packed[col / 4][sh], sizeof(packed));
    }
    if (has_next_tile) copy_kv_tile(kv_slots[slot ^ 1], next_id);
    if constexpr (!PrefetchP) {
      __builtin_memcpy(&packed, &p_packed[col / 4][sh], sizeof(packed));
    }
    const U2 main = {packed[0], packed[2]};
    const U2 residual = {packed[1], packed[3]};
    constexpr int kDimTilesPerPanel = kFp8Panel / 16;
    if constexpr (OutputPartitions != 1) {
      auto* output_panels = fp8_panels + output_partition * (kOutputWidth / kFp8Panel);
      #pragma unroll
      for (int d = 0; d < kOutputWidth / 16; ++d) {
        const auto v = load_v_fp8_direct(output_panels[d / kDimTilesPerPanel], lane, d % kDimTilesPerPanel);
        output[d] = accumulate_pv_fp8(v, main, residual, output[d] * prev);
      }
    } else {
      const auto read_v = [&](int d) {
        return load_v_fp8_direct(fp8_panels[d / kDimTilesPerPanel], lane, d % kDimTilesPerPanel);
      };
      if constexpr (!InterleavePV) {
        output[0] = accumulate_pv_fp8(read_v(0), main, residual, output[0] * prev);
        output[1] = accumulate_pv_fp8(read_v(1), main, residual, output[1] * prev);
        output[2] = accumulate_pv_fp8(read_v(2), main, residual, output[2] * prev);
        output[3] = accumulate_pv_fp8(read_v(3), main, residual, output[3] * prev);
        output[4] = accumulate_pv_fp8(read_v(4), main, residual, output[4] * prev);
        output[5] = accumulate_pv_fp8(read_v(5), main, residual, output[5] * prev);
        const U2 next_v8 = read_v(8);
        const U2 next_v9 = read_v(9);
        output[6] = accumulate_pv_fp8(read_v(6), main, residual, output[6] * prev);
        output[7] = accumulate_pv_fp8(read_v(7), main, residual, output[7] * prev);
        output[8] = accumulate_pv_fp8(next_v8, main, residual, output[8] * prev);
        output[9] = accumulate_pv_fp8(next_v9, main, residual, output[9] * prev);
        output[10] = accumulate_pv_fp8(read_v(10), main, residual, output[10] * prev);
        output[11] = accumulate_pv_fp8(read_v(11), main, residual, output[11] * prev);
        output[12] = accumulate_pv_fp8(read_v(12), main, residual, output[12] * prev);
        output[13] = accumulate_pv_fp8(read_v(13), main, residual, output[13] * prev);
        const U2 next_v16 = read_v(16);
        const U2 next_v17 = read_v(17);
        output[14] = accumulate_pv_fp8(read_v(14), main, residual, output[14] * prev);
        output[15] = accumulate_pv_fp8(read_v(15), main, residual, output[15] * prev);
        output[16] = accumulate_pv_fp8(next_v16, main, residual, output[16] * prev);
        output[17] = accumulate_pv_fp8(next_v17, main, residual, output[17] * prev);
        output[18] = accumulate_pv_fp8(read_v(18), main, residual, output[18] * prev);
        output[19] = accumulate_pv_fp8(read_v(19), main, residual, output[19] * prev);
        output[20] = accumulate_pv_fp8(read_v(20), main, residual, output[20] * prev);
        output[21] = accumulate_pv_fp8(read_v(21), main, residual, output[21] * prev);
        const U2 next_v24 = read_v(24);
        const U2 next_v25 = read_v(25);
        output[22] = accumulate_pv_fp8(read_v(22), main, residual, output[22] * prev);
        output[23] = accumulate_pv_fp8(read_v(23), main, residual, output[23] * prev);
        output[24] = accumulate_pv_fp8(next_v24, main, residual, output[24] * prev);
        output[25] = accumulate_pv_fp8(next_v25, main, residual, output[25] * prev);
        output[26] = accumulate_pv_fp8(read_v(26), main, residual, output[26] * prev);
        output[27] = accumulate_pv_fp8(read_v(27), main, residual, output[27] * prev);
        output[28] = accumulate_pv_fp8(read_v(28), main, residual, output[28] * prev);
        output[29] = accumulate_pv_fp8(read_v(29), main, residual, output[29] * prev);
        output[30] = accumulate_pv_fp8(read_v(30), main, residual, output[30] * prev);
        output[31] = accumulate_pv_fp8(read_v(31), main, residual, output[31] * prev);
      } else {
        const auto consume_pair = [&](int d, U2 v0, U2 v1) {
          const F4 y0 = output[d] * prev;
          const F4 y1 = output[d + 1] * prev;
          const F4 hi0 = __builtin_mxc_mma_16x16x32f8(v0, main, y0);
          const F4 lo1 = __builtin_mxc_mma_16x16x32f8(v1, residual, F4{});
          const F4 lo0 = __builtin_mxc_mma_16x16x32f8(v0, residual, F4{});
          const F4 hi1 = __builtin_mxc_mma_16x16x32f8(v1, main, y1);
          output[d] = hi0 + lo0 * (1.f / kResidualScale);
          output[d + 1] = hi1 + lo1 * (1.f / kResidualScale);
        };
        consume_pair(0, read_v(0), read_v(1));
        consume_pair(2, read_v(2), read_v(3));
        consume_pair(4, read_v(4), read_v(5));
        const U2 next_v8 = read_v(8);
        const U2 next_v9 = read_v(9);
        consume_pair(6, read_v(6), read_v(7));
        consume_pair(8, next_v8, next_v9);
        consume_pair(10, read_v(10), read_v(11));
        consume_pair(12, read_v(12), read_v(13));
        const U2 next_v16 = read_v(16);
        const U2 next_v17 = read_v(17);
        consume_pair(14, read_v(14), read_v(15));
        consume_pair(16, next_v16, next_v17);
        consume_pair(18, read_v(18), read_v(19));
        consume_pair(20, read_v(20), read_v(21));
        const U2 next_v24 = read_v(24);
        const U2 next_v25 = read_v(25);
        consume_pair(22, read_v(22), read_v(23));
        consume_pair(24, next_v24, next_v25);
        consume_pair(26, read_v(26), read_v(27));
        consume_pair(28, read_v(28), read_v(29));
        consume_pair(30, read_v(30), read_v(31));
      }
    }

    if (has_next_tile) {
      // Complete the next tile writes and finish reads of the slot being reused.
      __builtin_mxc_arrive(64 | 4096);
      __builtin_mxc_barrier_inst();
    }
  }
