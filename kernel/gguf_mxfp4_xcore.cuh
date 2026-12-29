#pragma once

/**
 * MetaX Wave64 GGUF MXFP4 (GGML_TYPE_MXFP4 = 39) Kernels for mcoplib.
 *
 * Key optimizations for xcore1000 / xcore1020 / xcore1500+ (64-lane Wave64):
 * 1. 17-byte unaligned block_mxfp4 ({uint8_t e; uint8_t qs[16];}) coalesced 128-bit
 *    (addr & ~15ULL) uint4 staging into LDS + __builtin_mxc_byte_perm byte-shift
 *    extraction across arbitrary row alignments (mis = 0..15) and K % 32 == 0 shapes.
 * 2. Wave64 INT8 Matrix Core (mma_16x16x16i8: __builtin_mxc_mma_16x16x16i8 on xcore1000/1020,
 *    __builtin_mxc_mma_16x16x32i8 zero-padded on xcore1500+) for MXFP4 x Q8_1 batched GEMM
 *    and routed MoE (BM = 16, BN = 64), exploiting the direct bit isomorphism between
 *    unpacked low/high MXFP4 nibbles and Wave64 (Thr=(16,4), Val=4) Matrix Core fragments.
 * 3. Wave64 FP16 Matrix Core (__builtin_mxc_mma_16x16x16f16, BM = 16, BN = 64) for direct
 *    MXFP4 x FP16 batched GEMM without intermediate Q8_1 activation quantization, applying
 *    full-range E8M0 (2^(e-128)) scaling in FP32 after the exact [-12, +12] FP16 MMA.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifndef GGML_TYPE_MXFP4
#define GGML_TYPE_MXFP4 39
#endif

#ifndef QK_MXFP4
#define QK_MXFP4 32
typedef struct {
    uint8_t e;                 // E8M0 shared exponent
    uint8_t qs[QK_MXFP4 / 2];  // 32 packed 4-bit E2M1 values (low nibbles 0..15, high nibbles 16..31)
} block_mxfp4;
static_assert(sizeof(block_mxfp4) == 17, "wrong block_mxfp4 size");
#endif

#ifndef MOE_X_MXFP4
#define MOE_X_MXFP4 16
#endif

namespace mcoplib_mxfp4 {

static constexpr __device__ int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

static __device__ __forceinline__ float e8m0_to_fp32(uint8_t x) {
    const uint32_t bits = (x == 0) ? 0x00400000u : (static_cast<uint32_t>(x) << 23);
    float res;
    memcpy(&res, &bits, sizeof(res));
    return res;
}

static __device__ __forceinline__ uint32_t byte_perm_unaligned(uint32_t lo, uint32_t hi, int rem) {
#if defined(__MACA_ARCH__)
    const uint32_t perm = (rem == 1) ? 0x04030201u : (rem == 2) ? 0x05040302u : 0x06050403u;
    return __builtin_mxc_byte_perm(hi, lo, perm);
#else
    const uint64_t comb = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(comb >> (rem * 8));
#endif
}

static __device__ __forceinline__ int2 unpack_mxfp4_x8(uint32_t q4) {
    int2 res;
    uint32_t aux = q4 & 0x0f0f0f0fu;
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&aux);
    const uint16_t lo0 = static_cast<uint8_t>(kvalues_mxfp4[b[0]]) |
                         (static_cast<uint16_t>(static_cast<uint8_t>(kvalues_mxfp4[b[1]])) << 8);
    const uint16_t lo1 = static_cast<uint8_t>(kvalues_mxfp4[b[2]]) |
                         (static_cast<uint16_t>(static_cast<uint8_t>(kvalues_mxfp4[b[3]])) << 8);
    res.x = static_cast<int>(static_cast<uint32_t>(lo0) | (static_cast<uint32_t>(lo1) << 16));

    aux = (q4 >> 4) & 0x0f0f0f0fu;
    const uint16_t hi0 = static_cast<uint8_t>(kvalues_mxfp4[b[0]]) |
                         (static_cast<uint16_t>(static_cast<uint8_t>(kvalues_mxfp4[b[1]])) << 8);
    const uint16_t hi1 = static_cast<uint8_t>(kvalues_mxfp4[b[2]]) |
                         (static_cast<uint16_t>(static_cast<uint8_t>(kvalues_mxfp4[b[3]])) << 8);
    res.y = static_cast<int>(static_cast<uint32_t>(hi0) | (static_cast<uint32_t>(hi1) << 16));
    return res;
}

static __device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__MACA_ARCH__) && defined(__MACACC__)
    return __mckl_sdot4(*reinterpret_cast<const char4*>(&a), *reinterpret_cast<const char4*>(&b), c, false);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && !defined(__MACA_ARCH__)
    return __dp4a(a, b, c);
#else
    const int8_t* va = reinterpret_cast<const int8_t*>(&a);
    const int8_t* vb = reinterpret_cast<const int8_t*>(&b);
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
}

template <typename dst_t>
static __device__ __forceinline__ dst_t f32_to_dst(float v) {
    if constexpr (std::is_same_v<dst_t, float>) {
        return v;
    } else if constexpr (std::is_same_v<dst_t, half>) {
        return __float2half_rn(v);
    } else if constexpr (std::is_same_v<dst_t, __nv_bfloat16>) {
        return __float2bfloat16_rn(v);
    } else {
        return static_cast<dst_t>(v);
    }
}

template <typename dst_t>
static __device__ __forceinline__ constexpr bool is_fp16_like() {
    return sizeof(dst_t) == 2 && !std::is_same_v<dst_t, __nv_bfloat16>
#if defined(TORCH_API_INCLUDE_EXTENSION_H) || defined(AT_CORE_SCALAR_TYPE_H) || defined(C10_UTIL_BFLOAT16_H_)
           && !std::is_same_v<dst_t, c10::BFloat16>
#endif
        ;
}

template <typename dst_t>
static __device__ __forceinline__ constexpr bool is_bf16_like() {
    return sizeof(dst_t) == 2 && !is_fp16_like<dst_t>();
}

static __device__ __forceinline__ float reduce_half_wave32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ============================================================================
// 1. Wave64 17B Coalesced uint4 + __builtin_mxc_byte_perm Dequantize Kernel
// ============================================================================
template <typename dst_t>
static __global__ __launch_bounds__(256) void dequantize_mxfp4_wave64_kernel(
    const void* __restrict__ vx,
    dst_t* __restrict__ yy,
    const int64_t n_blocks) {
    constexpr int NWAVES = 4;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int64_t ib0 = (static_cast<int64_t>(blockIdx.x) * NWAVES + wave) * 16;
    if (ib0 >= n_blocks) {
        return;
    }

    __shared__ uint32_t sm[NWAVES][76];  // 18 uint4 = 72 uint32_t (+4 pad) covers 272B + <=15B misalign

    const block_mxfp4* bx0 = static_cast<const block_mxfp4*>(vx) + ib0;
    dst_t* out0 = yy + ib0 * QK_MXFP4;

    if (ib0 + 17 <= n_blocks && ((reinterpret_cast<uintptr_t>(out0) & 15u) == 0u) && sizeof(dst_t) == 2) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(bx0);
        const int mis = static_cast<int>(addr & 15u);
        if (lane < 18) {
            reinterpret_cast<uint4*>(sm[wave])[lane] =
                reinterpret_cast<const uint4*>(addr & ~static_cast<uintptr_t>(15))[lane];
        }
        __syncwarp();

        const int b = lane >> 2;            // 0..15 block within 16-block wave tile
        const int c = lane & 3;             // 0..3 chunk of 8 elements
        const int is_hi = c >> 1;           // 0 = low nibbles (0..15), 1 = high nibbles (16..31)
        const int q_byte_off = (c & 1) * 8; // 0 = qs[0..7], 8 = qs[8..15]
        const int base_b = mis + b * 17;
        const uint8_t e_byte = reinterpret_cast<const uint8_t*>(sm[wave])[base_b];
        const float d = e8m0_to_fp32(e_byte) * 0.5f;

        const int qs_b = base_b + 1 + q_byte_off;
        const int widx = qs_b >> 2;
        const int rem = qs_b & 3;
        const uint32_t w0 = sm[wave][widx + 0];
        const uint32_t w1 = sm[wave][widx + 1];
        uint32_t a0, a1;
        if (rem == 0) {
            a0 = w0;
            a1 = w1;
        } else {
            const uint32_t w2 = sm[wave][widx + 2];
            a0 = byte_perm_unaligned(w0, w1, rem);
            a1 = byte_perm_unaligned(w1, w2, rem);
        }

        const int2 t0 = unpack_mxfp4_x8(a0);
        const int2 t1 = unpack_mxfp4_x8(a1);
        const int p0 = is_hi ? t0.y : t0.x;
        const int p1 = is_hi ? t1.y : t1.x;
        const int8_t* s0 = reinterpret_cast<const int8_t*>(&p0);
        const int8_t* s1 = reinterpret_cast<const int8_t*>(&p1);

        uint4 u_out;
        if constexpr (is_fp16_like<dst_t>()) {
            const half2 h0 = __floats2half2_rn(d * float(s0[0]), d * float(s0[1]));
            const half2 h1 = __floats2half2_rn(d * float(s0[2]), d * float(s0[3]));
            const half2 h2 = __floats2half2_rn(d * float(s1[0]), d * float(s1[1]));
            const half2 h3 = __floats2half2_rn(d * float(s1[2]), d * float(s1[3]));
            memcpy(&u_out.x, &h0, 4);
            memcpy(&u_out.y, &h1, 4);
            memcpy(&u_out.z, &h2, 4);
            memcpy(&u_out.w, &h3, 4);
        } else {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(d * float(s0[0]), d * float(s0[1]));
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(d * float(s0[2]), d * float(s0[3]));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(d * float(s1[0]), d * float(s1[1]));
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(d * float(s1[2]), d * float(s1[3]));
            memcpy(&u_out.x, &b0, 4);
            memcpy(&u_out.y, &b1, 4);
            memcpy(&u_out.z, &b2, 4);
            memcpy(&u_out.w, &b3, 4);
        }
        reinterpret_cast<uint4*>(out0)[lane] = u_out;
    } else if (lane < 16 && ib0 + lane < n_blocks) {
        const block_mxfp4* bx = bx0 + lane;
        const float d = e8m0_to_fp32(bx->e) * 0.5f;
        dst_t* out = out0 + lane * QK_MXFP4;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = bx->qs[j];
            out[j + 0] = f32_to_dst<dst_t>(d * float(kvalues_mxfp4[q & 0x0fu]));
            out[j + 16] = f32_to_dst<dst_t>(d * float(kvalues_mxfp4[q >> 4]));
        }
    }
}

template <typename dst_t>
static void dequantize_row_mxfp4_cuda(const void* vx, dst_t* y, const int k, cudaStream_t stream) {
    const int64_t n_blocks = static_cast<int64_t>(k) / QK_MXFP4;
    if (n_blocks <= 0) {
        return;
    }
    const uint32_t grid = static_cast<uint32_t>((n_blocks + 63) / 64);
    dequantize_mxfp4_wave64_kernel<dst_t><<<grid, 256, 0, stream>>>(vx, y, n_blocks);
}

// ============================================================================
// 2. Wave64 17B Coalesced uint4 + byte_perm + dp4a MMVQ & Routed MoE-Vec
// ============================================================================
template <typename scalar_t, typename block_q8_1_t>
static __global__ __launch_bounds__(256) void mul_mat_vec_mxfp4_q8_1_wave64_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const block_q8_1_t* __restrict__ vy_q8,
    scalar_t* __restrict__ dst,
    const int ncols,
    const int nrows,
    const int nvecs) {
    constexpr int NWAVES = 4;
    constexpr int MAX_V = 8;

    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int row = static_cast<int>(blockIdx.x) * NWAVES + wave;
    const int v0 = static_cast<int>(blockIdx.y) * MAX_V;
    const int v_cnt = (nvecs - v0 < MAX_V) ? (nvecs - v0) : MAX_V;
    if (row >= nrows || v_cnt <= 0) {
        return;
    }

    __shared__ uint4 sm_u4[NWAVES][70];
    __shared__ float s2[NWAVES][MAX_V][2];

    const int nb = ncols / QK_MXFP4;
    const int blocks_per_vec_y = ((ncols + 511) / 512 * 512) / QK_MXFP4;
    const uint8_t* rb = vx_bytes + static_cast<size_t>(row) * static_cast<size_t>(nb) * 17u;
    const bool safe_next_row = (row + 1 < nrows);

    float sum[MAX_V];
#pragma unroll
    for (int v = 0; v < MAX_V; ++v) {
        sum[v] = 0.0f;
    }

    for (int k0 = 0; k0 < nb; k0 += 64) {
        const int cur_nb = (nb - k0 < 64) ? (nb - k0) : 64;
        const uint8_t* p = rb + static_cast<size_t>(k0) * 17u;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const int cur_mis = static_cast<int>(addr & 15u);

        if (safe_next_row || (k0 + cur_nb + 1 <= nb)) {
            const uint4* s4 = reinterpret_cast<const uint4*>(addr & ~static_cast<uintptr_t>(15));
            const int n_u4 = (cur_mis + cur_nb * 17 + 15) >> 4;
            if (lane < n_u4) {
                sm_u4[wave][lane] = s4[lane];
            }
            if (lane + 64 < n_u4) {
                sm_u4[wave][lane + 64] = s4[lane + 64];
            }
        } else {
            uint8_t* dst8 = reinterpret_cast<uint8_t*>(sm_u4[wave]) + cur_mis;
            const int nbytes = cur_nb * 17;
            for (int i = lane; i < nbytes; i += 64) {
                dst8[i] = p[i];
            }
        }
        __syncwarp();

        if (lane < cur_nb) {
            const uint32_t* sr = reinterpret_cast<const uint32_t*>(sm_u4[wave]);
            const int base_b = cur_mis + lane * 17;
            const float dw = e8m0_to_fp32(reinterpret_cast<const uint8_t*>(sr)[base_b]) * 0.5f;
            const int qs_b = base_b + 1;
            const int widx = qs_b >> 2;
            const int rem = qs_b & 3;
            const uint32_t u0 = sr[widx + 0], u1 = sr[widx + 1], u2 = sr[widx + 2], u3 = sr[widx + 3];
            uint32_t a0, a1, a2, a3;
            if (rem == 0) {
                a0 = u0; a1 = u1; a2 = u2; a3 = u3;
            } else {
                const uint32_t u4 = sr[widx + 4];
                a0 = byte_perm_unaligned(u0, u1, rem);
                a1 = byte_perm_unaligned(u1, u2, rem);
                a2 = byte_perm_unaligned(u2, u3, rem);
                a3 = byte_perm_unaligned(u3, u4, rem);
            }
            const int2 w0 = unpack_mxfp4_x8(a0);
            const int2 w1 = unpack_mxfp4_x8(a1);
            const int2 w2 = unpack_mxfp4_x8(a2);
            const int2 w3 = unpack_mxfp4_x8(a3);

            for (int v = 0; v < v_cnt; ++v) {
                const block_q8_1_t& by = vy_q8[static_cast<size_t>(v0 + v) * blocks_per_vec_y + k0 + lane];
                const int4 q_lo = *reinterpret_cast<const int4*>(by.qs + 0);
                const int4 q_hi = *reinterpret_cast<const int4*>(by.qs + 16);
                const float d = dw * __low2float(by.ds);
                int s = dp4a_s8(w0.x, q_lo.x, 0);
                s = dp4a_s8(w0.y, q_hi.x, s);
                s = dp4a_s8(w1.x, q_lo.y, s);
                s = dp4a_s8(w1.y, q_hi.y, s);
                s = dp4a_s8(w2.x, q_lo.z, s);
                s = dp4a_s8(w2.y, q_hi.z, s);
                s = dp4a_s8(w3.x, q_lo.w, s);
                s = dp4a_s8(w3.y, q_hi.w, s);
                sum[v] = fmaf(d, static_cast<float>(s), sum[v]);
            }
        }
        __syncwarp();
    }

    for (int v = 0; v < v_cnt; ++v) {
        const float red = reduce_half_wave32(sum[v]);
        if (lane == 0) {
            s2[wave][v][0] = red;
        }
        if (lane == 32) {
            s2[wave][v][1] = red;
        }
    }
    __syncwarp();

    if (lane < v_cnt) {
        dst[static_cast<size_t>(v0 + lane) * nrows + row] =
            f32_to_dst<scalar_t>(s2[wave][lane][0] + s2[wave][lane][1]);
    }
}

template <typename scalar_t, typename block_q8_1_t>
static void mul_mat_vec_mxfp4_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int ncols,
    const int nrows,
    const int nvecs,
    cudaStream_t stream) {
    if (nrows <= 0 || ncols <= 0 || nvecs <= 0) {
        return;
    }
    const dim3 grid(static_cast<uint32_t>((nrows + 3) / 4), static_cast<uint32_t>((nvecs + 7) / 8), 1);
    mul_mat_vec_mxfp4_q8_1_wave64_kernel<scalar_t, block_q8_1_t><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(vx), static_cast<const block_q8_1_t*>(vy), dst, ncols, nrows, nvecs);
}

template <typename scalar_t, typename block_q8_1_t>
static __global__ __launch_bounds__(256) void moe_vec_mxfp4_q8_1_wave64_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const int32_t* __restrict__ vy_i32,
    scalar_t* __restrict__ dst,
    const int* __restrict__ topk_ids,
    const int top_k,
    const int ncols,
    const int nrows,
    const int num_experts,
    const size_t exp_stride_bytes,
    const int token_stride_i32) {
    constexpr int NWAVES = 4;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = static_cast<int>(blockIdx.x) * NWAVES + wave;
    const int slot_idx = static_cast<int>(blockIdx.z);
    if (row >= nrows) {
        return;
    }

    const int expert = topk_ids[slot_idx];
    if (expert < 0 || expert >= num_experts) {
        return;
    }

    __shared__ uint4 sm_u4[NWAVES][70];
    __shared__ float s2[NWAVES][2];

    const int token = slot_idx / top_k;
    const block_q8_1_t* by_row =
        reinterpret_cast<const block_q8_1_t*>(vy_i32 + static_cast<size_t>(token) * token_stride_i32);
    const int nb = ncols / QK_MXFP4;
    const uint8_t* rb = vx_bytes + static_cast<size_t>(expert) * exp_stride_bytes +
                        static_cast<size_t>(row) * static_cast<size_t>(nb) * 17u;
    const bool safe_after = (expert + 1 < num_experts) || (row + 1 < nrows);

    float acc = 0.0f;
    for (int k0 = 0; k0 < nb; k0 += 64) {
        const int cur_nb = (nb - k0 < 64) ? (nb - k0) : 64;
        const uint8_t* p = rb + static_cast<size_t>(k0) * 17u;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const int cur_mis = static_cast<int>(addr & 15u);

        if (safe_after || (k0 + cur_nb + 1 <= nb)) {
            const uint4* s4 = reinterpret_cast<const uint4*>(addr & ~static_cast<uintptr_t>(15));
            const int n_u4 = (cur_mis + cur_nb * 17 + 15) >> 4;
            if (lane < n_u4) {
                sm_u4[wave][lane] = s4[lane];
            }
            if (lane + 64 < n_u4) {
                sm_u4[wave][lane + 64] = s4[lane + 64];
            }
        } else {
            uint8_t* dst8 = reinterpret_cast<uint8_t*>(sm_u4[wave]) + cur_mis;
            const int nbytes = cur_nb * 17;
            for (int i = lane; i < nbytes; i += 64) {
                dst8[i] = p[i];
            }
        }
        __syncwarp();

        if (lane < cur_nb) {
            const uint32_t* sr = reinterpret_cast<const uint32_t*>(sm_u4[wave]);
            const int base_b = cur_mis + lane * 17;
            const float dw = e8m0_to_fp32(reinterpret_cast<const uint8_t*>(sr)[base_b]) * 0.5f;
            const int qs_b = base_b + 1;
            const int widx = qs_b >> 2;
            const int rem = qs_b & 3;
            const uint32_t u0 = sr[widx + 0], u1 = sr[widx + 1], u2 = sr[widx + 2], u3 = sr[widx + 3];
            uint32_t a0, a1, a2, a3;
            if (rem == 0) {
                a0 = u0; a1 = u1; a2 = u2; a3 = u3;
            } else {
                const uint32_t u4 = sr[widx + 4];
                a0 = byte_perm_unaligned(u0, u1, rem);
                a1 = byte_perm_unaligned(u1, u2, rem);
                a2 = byte_perm_unaligned(u2, u3, rem);
                a3 = byte_perm_unaligned(u3, u4, rem);
            }
            const int2 w0 = unpack_mxfp4_x8(a0);
            const int2 w1 = unpack_mxfp4_x8(a1);
            const int2 w2 = unpack_mxfp4_x8(a2);
            const int2 w3 = unpack_mxfp4_x8(a3);

            const block_q8_1_t& by = by_row[k0 + lane];
            const int4 q_lo = *reinterpret_cast<const int4*>(by.qs + 0);
            const int4 q_hi = *reinterpret_cast<const int4*>(by.qs + 16);
            const float d = dw * __low2float(by.ds);
            int s = dp4a_s8(w0.x, q_lo.x, 0);
            s = dp4a_s8(w0.y, q_hi.x, s);
            s = dp4a_s8(w1.x, q_lo.y, s);
            s = dp4a_s8(w1.y, q_hi.y, s);
            s = dp4a_s8(w2.x, q_lo.z, s);
            s = dp4a_s8(w2.y, q_hi.z, s);
            s = dp4a_s8(w3.x, q_lo.w, s);
            s = dp4a_s8(w3.y, q_hi.w, s);
            acc = fmaf(d, static_cast<float>(s), acc);
        }
        __syncwarp();
    }

    const float red = reduce_half_wave32(acc);
    if (lane == 0) {
        s2[wave][0] = red;
    }
    if (lane == 32) {
        s2[wave][1] = red;
    }
    __syncwarp();

    if (lane == 0) {
        dst[static_cast<size_t>(slot_idx) * nrows + row] =
            f32_to_dst<scalar_t>(s2[wave][0] + s2[wave][1]);
    }
}

template <typename scalar_t, typename block_q8_1_t>
static void moe_vec_mxfp4_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int* topk_ids,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    const int num_experts,
    const size_t exp_stride_bytes,
    const int token_stride_i32,
    cudaStream_t stream) {
    if (tokens <= 0 || top_k <= 0 || nrows <= 0 || ncols <= 0) {
        return;
    }
    const dim3 grid(static_cast<uint32_t>((nrows + 3) / 4), 1, static_cast<uint32_t>(tokens * top_k));
    moe_vec_mxfp4_q8_1_wave64_kernel<scalar_t, block_q8_1_t><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(vx), static_cast<const int32_t*>(vy), dst, topk_ids, top_k,
        ncols, nrows, num_experts, exp_stride_bytes, token_stride_i32);
}

// ============================================================================
// 3. Wave64 INT8 Matrix Core (mma_16x16x16i8) MXFP4 x Q8_1 GEMM & Routed MoE
// ============================================================================
template <typename scalar_t, typename block_q8_1_t, bool IS_MOE>
static __global__ __launch_bounds__(256) void mxfp4_q8_1_i8mma_bm16_bn64_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const block_q8_1_t* __restrict__ vy_q8,
    scalar_t* __restrict__ dst,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_tokens_post_padded,
    const size_t exp_stride_bytes,
    const int num_experts,
    const int ncols_x,
    const int nrows_x,
    const int ncols_y,
    const int nrows_y,
    const int nrows_dst,
    const int top_k) {
    constexpr int BM = 16;
    constexpr int BN = 64;

    const int tid = threadIdx.x;
    const int row_base = static_cast<int>(blockIdx.x) * BN;
    const int m_tile0 = static_cast<int>(blockIdx.y) * BM;

    int exp_idx = 0;
    if constexpr (IS_MOE) {
        if (m_tile0 >= num_tokens_post_padded[0]) {
            return;
        }
        exp_idx = expert_ids[blockIdx.y];
        if (exp_idx < 0 || exp_idx >= num_experts) {
            return;
        }
    } else {
        if (m_tile0 >= ncols_y) {
            return;
        }
    }

    __shared__ const block_q8_1_t* s_yptr[BM];
    __shared__ scalar_t* s_dptr[BM];
    __shared__ uint4 sm_w_u4[BN][6];  // 4 * 17B = 68B + <=15B misalign <= 83B <= 6 uint4 (96B)
    __shared__ uint8_t sm_w_mis[BN];
    __shared__ int32_t sm_y_qs[4][BM][8];
    __shared__ float sm_y_d[4][BM];

    const int blocks_per_col_y = nrows_y / QK_MXFP4;
    const int ncols_dst = IS_MOE ? (ncols_y * top_k) : ncols_y;

    if (tid < BM) {
        int out_col = m_tile0 + tid;
        int in_col = out_col;
        if constexpr (IS_MOE) {
            out_col = sorted_token_ids[m_tile0 + tid];
            in_col = (out_col >= 0 && out_col < ncols_dst) ? (out_col / top_k) : -1;
        }
        if (out_col >= 0 && out_col < ncols_dst && in_col >= 0 && in_col < ncols_y) {
            s_yptr[tid] = vy_q8 + static_cast<size_t>(in_col) * blocks_per_col_y;
            s_dptr[tid] = dst + static_cast<size_t>(out_col) * nrows_dst;
        } else {
            s_yptr[tid] = nullptr;
            s_dptr[tid] = nullptr;
        }
    }
    __syncthreads();

    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int m_sub = lane & 15;
    const int i32 = lane >> 4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int nb = ncols_x / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * 17u;
    const uint8_t* w_base =
        vx_bytes + (IS_MOE ? (static_cast<size_t>(exp_idx) * exp_stride_bytes) : 0u);
    const int w_r = tid >> 2;  // 0..63
    const int w_t = tid & 3;   // 0..3
    const int row_ld = row_base + w_r;
    const bool safe_exp = IS_MOE && (exp_idx + 1 < num_experts);

    for (int kb = 0; kb < nb; kb += 4) {
        const int cur_b = (nb - kb < 4) ? (nb - kb) : 4;
        if (row_ld < nrows_x) {
            const uint8_t* rp = w_base + static_cast<size_t>(row_ld) * row_bytes + static_cast<size_t>(kb) * 17u;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(rp);
            const uint8_t mis = static_cast<uint8_t>(addr & 15u);
            if (w_t == 0) {
                sm_w_mis[w_r] = mis;
            }
            if (safe_exp || (row_ld + 1 < nrows_x) || (kb + 5 <= nb)) {
                const uint4* src4 = reinterpret_cast<const uint4*>(addr & ~static_cast<uintptr_t>(15));
                sm_w_u4[w_r][w_t] = src4[w_t];
                if (w_t < 2) {
                    sm_w_u4[w_r][4 + w_t] = src4[4 + w_t];
                }
            } else {
                uint8_t* dst8 = reinterpret_cast<uint8_t*>(sm_w_u4[w_r]) + mis;
                const int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) {
                    dst8[i] = rp[i];
                }
            }
        }

        if (tid < BM * 4) {
            const int b_loc = tid & 3;
            const int m_loc = tid >> 2;
            const block_q8_1_t* yp = s_yptr[m_loc];
            if (b_loc < cur_b && yp != nullptr) {
                const block_q8_1_t& by = yp[kb + b_loc];
                sm_y_d[b_loc][m_loc] = __low2float(by.ds);
                const int4* q4 = reinterpret_cast<const int4*>(by.qs);
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[0] = q4[0];
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[1] = q4[1];
            } else {
                sm_y_d[b_loc][m_loc] = 0.0f;
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[0] = make_int4(0, 0, 0, 0);
                reinterpret_cast<int4*>(sm_y_qs[b_loc][m_loc])[1] = make_int4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int my_r = wave * 16 + m_sub;
        const bool r_ok = (row_base + my_r < nrows_x);
        const uint32_t* r_sm32 = reinterpret_cast<const uint32_t*>(sm_w_u4[my_r]);
        const int r_mis = r_ok ? static_cast<int>(sm_w_mis[my_r]) : 0;

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < cur_b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    const int base_b = r_mis + b * 17;
                    dw = e8m0_to_fp32(reinterpret_cast<const uint8_t*>(r_sm32)[base_b]) * 0.5f;
                    const int qs_b = base_b + 1 + i32 * 4;
                    const int widx = qs_b >> 2;
                    const int rem = qs_b & 3;
                    aux_q4 = (rem == 0) ? r_sm32[widx]
                                        : byte_perm_unaligned(r_sm32[widx], r_sm32[widx + 1], rem);
                }
                const int2 w_unp = unpack_mxfp4_x8(aux_q4);
                const float4 dy4 = reinterpret_cast<const float4*>(&sm_y_d[b][0])[i32];

#if defined(__MACA_ARCH__)
                using i32x4 = __NATIVE_VECTOR__(4, int32_t);
                const int32_t b_lo = sm_y_qs[b][m_sub][i32];
                const int32_t b_hi = sm_y_qs[b][m_sub][4 + i32];
                i32x4 s = {0, 0, 0, 0};
#if __MACA_ARCH__ >= 1500
                s = __builtin_mxc_mma_16x16x32i8({b_lo, 0}, {w_unp.x, 0}, s);
                s = __builtin_mxc_mma_16x16x32i8({b_hi, 0}, {w_unp.y, 0}, s);
#else
                s = __builtin_mxc_mma_16x16x16i8(b_lo, w_unp.x, s);
                s = __builtin_mxc_mma_16x16x16i8(b_hi, w_unp.y, s);
#endif
                acc0 = fmaf(dw * dy4.x, static_cast<float>(s[0]), acc0);
                acc1 = fmaf(dw * dy4.y, static_cast<float>(s[1]), acc1);
                acc2 = fmaf(dw * dy4.z, static_cast<float>(s[2]), acc2);
                acc3 = fmaf(dw * dy4.w, static_cast<float>(s[3]), acc3);
#else
                // Portable fallback when compiled without MetaX Matrix Core intrinsics
                if (r_ok) {
                    const uint8_t* blk = reinterpret_cast<const uint8_t*>(r_sm32) + r_mis + b * 17;
                    int2 wu[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t qw;
                        memcpy(&qw, blk + 1 + q * 4, 4);
                        wu[q] = unpack_mxfp4_x8(qw);
                    }
                    const int m0 = i32 * 4;
                    float s_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        int si = 0;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            si = dp4a_s8(wu[q].x, sm_y_qs[b][m0 + mi][q], si);
                            si = dp4a_s8(wu[q].y, sm_y_qs[b][m0 + mi][4 + q], si);
                        }
                        s_f[mi] = static_cast<float>(si);
                    }
                    acc0 = fmaf(dw * dy4.x, s_f[0], acc0);
                    acc1 = fmaf(dw * dy4.y, s_f[1], acc1);
                    acc2 = fmaf(dw * dy4.z, s_f[2], acc2);
                    acc3 = fmaf(dw * dy4.w, s_f[3], acc3);
                }
#endif
            }
        }
        __syncthreads();
    }

    const int out_row = row_base + wave * 16 + m_sub;
    if (out_row < nrows_dst) {
        const int m0 = i32 * 4;
        if (s_dptr[m0 + 0] != nullptr) s_dptr[m0 + 0][out_row] = f32_to_dst<scalar_t>(acc0);
        if (s_dptr[m0 + 1] != nullptr) s_dptr[m0 + 1][out_row] = f32_to_dst<scalar_t>(acc1);
        if (s_dptr[m0 + 2] != nullptr) s_dptr[m0 + 2][out_row] = f32_to_dst<scalar_t>(acc2);
        if (s_dptr[m0 + 3] != nullptr) s_dptr[m0 + 3][out_row] = f32_to_dst<scalar_t>(acc3);
    }
}

// ============================================================================
// 4. Wave64 FP16 Matrix Core (__builtin_mxc_mma_16x16x16f16) Fused MXFP4 x FP16
// ============================================================================
template <typename scalar_t>
static __global__ __launch_bounds__(256) void mxfp4_f16_mma_bm16_bn64_kernel(
    const uint8_t* __restrict__ vx_bytes,
    const half* __restrict__ vy_f16,
    scalar_t* __restrict__ dst,
    const int ncols_x,
    const int nrows_x,
    const int batch_m,
    const int nrows_dst) {
    constexpr int BM = 16;
    constexpr int BN = 64;

    const int tid = threadIdx.x;
    const int row_base = static_cast<int>(blockIdx.x) * BN;
    const int m_tile0 = static_cast<int>(blockIdx.y) * BM;
    if (m_tile0 >= batch_m) {
        return;
    }

    __shared__ uint4 sm_w_u4[BN][6];
    __shared__ uint8_t sm_w_mis[BN];
    __shared__ uint32_t sm_x_h2[2][BM][18];  // 2 blocks * 32 halfs = 16 uint32_t (+2 bank-conflict pad)

    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int m_sub = lane & 15;
    const int i32 = lane >> 4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int nb = ncols_x / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * 17u;
    const int w_r = tid >> 2;
    const int w_t = tid & 3;
    const int row_ld = row_base + w_r;

    for (int kb = 0; kb < nb; kb += 2) {
        const int cur_b = (nb - kb < 2) ? (nb - kb) : 2;
        if (row_ld < nrows_x) {
            const uint8_t* rp = vx_bytes + static_cast<size_t>(row_ld) * row_bytes + static_cast<size_t>(kb) * 17u;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(rp);
            const uint8_t mis = static_cast<uint8_t>(addr & 15u);
            if (w_t == 0) {
                sm_w_mis[w_r] = mis;
            }
            if ((row_ld + 1 < nrows_x) || (kb + 4 <= nb)) {
                const uint4* src4 = reinterpret_cast<const uint4*>(addr & ~static_cast<uintptr_t>(15));
                sm_w_u4[w_r][w_t] = src4[w_t];
            } else {
                uint8_t* dst8 = reinterpret_cast<uint8_t*>(sm_w_u4[w_r]) + mis;
                const int nbytes = cur_b * 17;
                for (int i = w_t; i < nbytes; i += 4) {
                    dst8[i] = rp[i];
                }
            }
        }

        // Load [BM, cur_b * 32] FP16 activations into sm_x_h2 (256 threads -> 16 rows x 16 half2s per block)
        {
            const int m_loc = tid >> 4;   // 0..15
            const int h2_idx = tid & 15;  // 0..15 (32 halfs)
#pragma unroll
            for (int b_loc = 0; b_loc < 2; ++b_loc) {
                uint32_t v_h2 = 0u;
                if (b_loc < cur_b && (m_tile0 + m_loc) < batch_m) {
                    const half* xp = vy_f16 + static_cast<size_t>(m_tile0 + m_loc) * ncols_x +
                                     static_cast<size_t>(kb + b_loc) * QK_MXFP4 + h2_idx * 2;
                    memcpy(&v_h2, xp, sizeof(uint32_t));
                }
                sm_x_h2[b_loc][m_loc][h2_idx] = v_h2;
            }
        }
        __syncthreads();

        const int my_r = wave * 16 + m_sub;
        const bool r_ok = (row_base + my_r < nrows_x);
        const uint32_t* r_sm32 = reinterpret_cast<const uint32_t*>(sm_w_u4[my_r]);
        const int r_mis = r_ok ? static_cast<int>(sm_w_mis[my_r]) : 0;

#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (b < cur_b) {
                uint32_t aux_q4 = 0u;
                float dw = 0.0f;
                if (r_ok) {
                    const int base_b = r_mis + b * 17;
                    dw = e8m0_to_fp32(reinterpret_cast<const uint8_t*>(r_sm32)[base_b]) * 0.5f;
                    const int qs_b = base_b + 1 + i32 * 4;
                    const int widx = qs_b >> 2;
                    const int rem = qs_b & 3;
                    aux_q4 = (rem == 0) ? r_sm32[widx]
                                        : byte_perm_unaligned(r_sm32[widx], r_sm32[widx + 1], rem);
                }
                const int2 w_unp = unpack_mxfp4_x8(aux_q4);
                const int8_t* w_lo8 = reinterpret_cast<const int8_t*>(&w_unp.x);
                const int8_t* w_hi8 = reinterpret_cast<const int8_t*>(&w_unp.y);

#if defined(__MACA_ARCH__)
                using u32x2 = __NATIVE_VECTOR__(2, uint32_t);
                using f32x4 = __NATIVE_VECTOR__(4, float);

                const half2 wl0 = __floats2half2_rn(float(w_lo8[0]), float(w_lo8[1]));
                const half2 wl1 = __floats2half2_rn(float(w_lo8[2]), float(w_lo8[3]));
                const half2 wh0 = __floats2half2_rn(float(w_hi8[0]), float(w_hi8[1]));
                const half2 wh1 = __floats2half2_rn(float(w_hi8[2]), float(w_hi8[3]));

                uint32_t wl_u0, wl_u1, wh_u0, wh_u1;
                memcpy(&wl_u0, &wl0, 4);
                memcpy(&wl_u1, &wl1, 4);
                memcpy(&wh_u0, &wh0, 4);
                memcpy(&wh_u1, &wh1, 4);

                const u32x2 b_lo_f16 = {wl_u0, wl_u1};
                const u32x2 b_hi_f16 = {wh_u0, wh_u1};
                const u32x2 a_lo_f16 = {sm_x_h2[b][m_sub][i32 * 2 + 0], sm_x_h2[b][m_sub][i32 * 2 + 1]};
                const u32x2 a_hi_f16 = {sm_x_h2[b][m_sub][8 + i32 * 2 + 0], sm_x_h2[b][m_sub][8 + i32 * 2 + 1]};

                f32x4 s = {0.0f, 0.0f, 0.0f, 0.0f};
                s = __builtin_mxc_mma_16x16x16f16(a_lo_f16, b_lo_f16, s);
                s = __builtin_mxc_mma_16x16x16f16(a_hi_f16, b_hi_f16, s);

                acc0 = fmaf(dw, s[0], acc0);
                acc1 = fmaf(dw, s[1], acc1);
                acc2 = fmaf(dw, s[2], acc2);
                acc3 = fmaf(dw, s[3], acc3);
#else
                (void)w_lo8;
                (void)w_hi8;
                if (r_ok) {
                    const uint8_t* blk = reinterpret_cast<const uint8_t*>(r_sm32) + r_mis + b * 17;
                    const int m0 = i32 * 4;
                    float s_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int mi = 0; mi < 4; ++mi) {
                        const half* xh = reinterpret_cast<const half*>(&sm_x_h2[b][m0 + mi][0]);
                        float sf = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            const uint8_t q = blk[1 + j];
                            sf += __half2float(xh[j + 0]) * float(kvalues_mxfp4[q & 0x0fu]);
                            sf += __half2float(xh[j + 16]) * float(kvalues_mxfp4[q >> 4]);
                        }
                        s_f[mi] = sf;
                    }
                    acc0 = fmaf(dw, s_f[0], acc0);
                    acc1 = fmaf(dw, s_f[1], acc1);
                    acc2 = fmaf(dw, s_f[2], acc2);
                    acc3 = fmaf(dw, s_f[3], acc3);
                }
#endif
            }
        }
        __syncthreads();
    }

    const int out_row = row_base + wave * 16 + m_sub;
    if (out_row < nrows_dst) {
        const int m0 = m_tile0 + i32 * 4;
        if (m0 + 0 < batch_m) dst[static_cast<size_t>(m0 + 0) * nrows_dst + out_row] = f32_to_dst<scalar_t>(acc0);
        if (m0 + 1 < batch_m) dst[static_cast<size_t>(m0 + 1) * nrows_dst + out_row] = f32_to_dst<scalar_t>(acc1);
        if (m0 + 2 < batch_m) dst[static_cast<size_t>(m0 + 2) * nrows_dst + out_row] = f32_to_dst<scalar_t>(acc2);
        if (m0 + 3 < batch_m) dst[static_cast<size_t>(m0 + 3) * nrows_dst + out_row] = f32_to_dst<scalar_t>(acc3);
    }
}

template <typename scalar_t, typename block_q8_1_t>
static void ggml_mul_mat_mxfp4_q8_1_cuda(
    const void* vx,
    const void* vy,
    scalar_t* dst,
    const int ncols_x,
    const int nrows_x,
    const int ncols_y,
    const int nrows_y,
    const int nrows_dst,
    cudaStream_t stream) {
    if (nrows_x <= 0 || ncols_x <= 0 || ncols_y <= 0) {
        return;
    }
    const dim3 grid(static_cast<uint32_t>((nrows_x + 63) / 64), static_cast<uint32_t>((ncols_y + 15) / 16), 1);
    mxfp4_q8_1_i8mma_bm16_bn64_kernel<scalar_t, block_q8_1_t, false><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(vx), static_cast<const block_q8_1_t*>(vy), dst,
        nullptr, nullptr, nullptr, 0, 1, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, 1);
}

template <typename scalar_t>
static void ggml_mul_mat_mxfp4_f16_mma_cuda(
    const void* vx,
    const void* vy_f16,
    scalar_t* dst,
    const int ncols_x,
    const int nrows_x,
    const int batch_m,
    const int nrows_dst,
    cudaStream_t stream) {
    if (nrows_x <= 0 || ncols_x <= 0 || batch_m <= 0) {
        return;
    }
    const dim3 grid(static_cast<uint32_t>((nrows_x + 63) / 64), static_cast<uint32_t>((batch_m + 15) / 16), 1);
    mxfp4_f16_mma_bm16_bn64_kernel<scalar_t><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(vx), static_cast<const half*>(vy_f16), dst,
        ncols_x, nrows_x, batch_m, nrows_dst);
}

template <typename scalar_t, typename block_q8_1_t>
static void ggml_moe_mxfp4_q8_1_cuda(
    const void* inp,
    const void* w,
    scalar_t* dst,
    const int* sorted_token_ids,
    const int* expert_ids,
    const int* num_tokens_post_padded,
    const size_t exp_stride_bytes,
    const int num_experts,
    const int ncols_x,
    const int nrows_x,
    const int ncols_y,
    const int nrows_y,
    const int nrows_dst,
    const int top_k,
    const int tokens_post_padded,
    cudaStream_t stream) {
    if (nrows_x <= 0 || ncols_x <= 0 || ncols_y <= 0 || tokens_post_padded <= 0) {
        return;
    }
    const dim3 grid(static_cast<uint32_t>((nrows_x + 63) / 64),
                    static_cast<uint32_t>((tokens_post_padded + MOE_X_MXFP4 - 1) / MOE_X_MXFP4), 1);
    mxfp4_q8_1_i8mma_bm16_bn64_kernel<scalar_t, block_q8_1_t, true><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), static_cast<const block_q8_1_t*>(inp), dst,
        sorted_token_ids, expert_ids, num_tokens_post_padded, exp_stride_bytes, num_experts,
        ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

}  // namespace mcoplib_mxfp4
