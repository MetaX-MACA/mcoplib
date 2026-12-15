#include "../include/fused_silu_mul_clamp_quant_int8.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
#include <limits>
#include <cstdint>
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

using BF = at::BFloat16;

static __device__ float activation(const BF* x, int64_t row, int col, int n, float limit) {
    limit = float(BF(limit)); // Original CUDA implementation clamps in BF16.
    float g = fminf(float(x[row * (2LL*n) + col]), limit);
    float u = fminf(fmaxf(float(x[row * (2LL*n) + n + col]), -limit), limit);
    // Preserve the materialized BF16 intermediate even in the fused path.
    // Match SGLang JIT (-use_fast_math): approximate exponential AND
    // division before the BF16 rounding. Using precise division changes
    // rare BF16 midpoint cases and can change the per-row maximum/scale.
    return float(BF(__fdividef(g, 1.0f + __expf(-g)) * u));
}

// Width-bucketed register-resident intermediates and warp reduction.
// Use explicit logical 32-lane groups on physical 32- and 64-lane warps.
template<int NT, int ITEMS, int FIXED_N=0>
__global__ void fused_silu_mul_clamp_quant_int8_per_row(const BF* __restrict__ x, int8_t* __restrict__ q,
                          float* __restrict__ scales, int runtime_n, float limit) {
    const int N=FIXED_N ? FIXED_N : runtime_n;
    float values[ITEMS];
    float vmax=0;
    int64_t row=blockIdx.x;
    #pragma unroll
    for(int i=0;i<ITEMS;++i) {
        int col=threadIdx.x+i*NT;
        float v=col<N ? activation(x,row,col,N,limit) : 0;
        values[i]=v;
        vmax=fmaxf(vmax,fabsf(v));
    }
    constexpr int GROUP=32;
    int lane=threadIdx.x%GROUP;
    int warp=threadIdx.x/GROUP;
    for(int offset=GROUP/2;offset;offset/=2)
        vmax=fmaxf(vmax,__shfl_down_sync(0xffffffff,vmax,offset,GROUP));
    __shared__ float partial[NT/32];
    if(lane==0) partial[warp]=vmax;
    __syncthreads();
    if(warp==0) {
        vmax=lane<NT/GROUP ? partial[lane] : 0;
        for(int offset=GROUP/2;offset;offset/=2)
            vmax=fmaxf(vmax,__shfl_down_sync(0xffffffff,vmax,offset,GROUP));
        if(lane==0) partial[0]=fmaxf(vmax,1e-10f);
    }
    __syncthreads();
    float a=partial[0];
    if(threadIdx.x==0) scales[row]=__fdiv_rn(a,127.0f);
    float inv=__fdiv_rn(127.0f,a);
    #pragma unroll
    for(int i=0;i<ITEMS;++i) {
        int col=threadIdx.x+i*NT;
        if(col<N) {
            float z=values[i]*inv;
            float az=fabsf(z);
            int base=int(az);
            int rounded=base+int(az-float(base)>=0.5f);
            q[row*N+col]=int8_t(z<0 ? -rounded : rounded);
        }
    }
}



template<int NT>
static void launch_register(const BF* x, int8_t* q, float* s, int64_t m, int n,
                     float limit, cudaStream_t stream) {
    int items=(n+NT-1)/NT;
    #define LAUNCH_BUCKET(K) fused_silu_mul_clamp_quant_int8_per_row<NT,K><<<m,NT,0,stream>>>(x,q,s,n,limit)
    if(items<=8) { LAUNCH_BUCKET(8); }
    else if(items<=16) { LAUNCH_BUCKET(16); }
    else if(items<=24) { LAUNCH_BUCKET(24); }
    else if(items<=32) { LAUNCH_BUCKET(32); }
    else if(items<=48) { LAUNCH_BUCKET(48); }
    else if(items<=64) { LAUNCH_BUCKET(64); }
    else { LAUNCH_BUCKET(96); }
    #undef LAUNCH_BUCKET
}

// Each logical subgroup owns a complete row: no shared memory or CTA barriers.
// Explicit subgroup width avoids relying on physical warpSize compatibility.
template<int NT, int GROUP, int ITEMS>
__global__ void fused_silu_mul_clamp_quant_int8_multi_row(const BF* __restrict__ x, int8_t* __restrict__ q,
                              float* __restrict__ scales, int64_t m, int n, float limit) {
    constexpr int ROWS=NT/GROUP;
    const int N=n;
    int lane=threadIdx.x%GROUP;
    int64_t row=int64_t(blockIdx.x)*ROWS+threadIdx.x/GROUP;
    // Do not return inactive tail rows before shuffle: all lanes execute it.
    float v[ITEMS];
    float a=0;
    #pragma unroll
    for(int i=0;i<ITEMS;++i) {
        int col=lane+i*GROUP;
        v[i]=(row<m && col<N) ? activation(x,row,col,N,limit) : 0.f;
        a=fmaxf(a,fabsf(v[i]));
    }
    #pragma unroll
    for(int offset=GROUP/2;offset;offset/=2)
        a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,offset,GROUP));
    a=fmaxf(a,1e-10f);
    if(row<m && lane==0) scales[row]=__fdiv_rn(a,127.f);
    float inv=__fdiv_rn(127.f,a);
    #pragma unroll
    for(int i=0;i<ITEMS;++i) {
        int col=lane+i*GROUP;
        if(row<m && col<N) {
            float z=v[i]*inv,az=fabsf(z);
            int base=int(az),rounded=base+int(az-base>=.5f);
            q[row*N+col]=int8_t(z<0?-rounded:rounded);
        }
    }
}

static __device__ __forceinline__ float activate_pair_value(float g, float u, float limit){
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    return float(BF(__fdividef(g, 1.f + __expf(-g)) * u));
}
static __device__ __forceinline__ int8_t quant_value(float v, float inv){
    float z = v * inv, az = fabsf(z);
    int base = int(az), q = base + int(az - base >= .5f);
    return int8_t(z < 0 ? -q : q);
}
// Dispatch guarantees even N and aligned input; mask incomplete capacity buckets.
template <int NT, int GROUP, int PAIRS>
__global__ void fused_silu_mul_clamp_quant_int8_paired(const BF *__restrict__ x, int8_t *__restrict__ q,
                                                       float *__restrict__ scales, int64_t m, int n, float limit){
    constexpr int ROWS = NT / GROUP;
    const int N = n;
    int lane = threadIdx.x % GROUP;
    int64_t row = int64_t(blockIdx.x) * ROWS + threadIdx.x / GROUP;
    float lo[PAIRS], hi[PAIRS];
    float a = 0;
    limit = float(BF(limit));
#pragma unroll
    for (int i = 0; i < PAIRS; ++i){
        int pair = lane + i * GROUP;
        uint32_t g = 0, u = 0;
        if (row < m && pair < N / 2){
            const auto *ptr = reinterpret_cast<const uint32_t *>(x) + row * N + pair;
            g = *ptr;
            u = ptr[N / 2];
        }
        lo[i] = activate_pair_value(__uint_as_float(g << 16), __uint_as_float(u << 16), limit);
        hi[i] = activate_pair_value(__uint_as_float(g & 0xffff0000u), __uint_as_float(u & 0xffff0000u), limit);
        a = fmaxf(a, fmaxf(fabsf(lo[i]), fabsf(hi[i])));
    }
#pragma unroll
    for (int off = GROUP / 2; off; off /= 2)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off, GROUP));
    a = fmaxf(a, 1e-10f);
    if (row < m && lane == 0)
        scales[row] = __fdiv_rn(a, 127.f);
    float inv = __fdiv_rn(127.f, a);
#pragma unroll
    for (int i = 0; i < PAIRS; ++i){
        if (row < m && lane + i * GROUP < N / 2){
            uint16_t packed = uint8_t(quant_value(lo[i], inv)) | (uint16_t(uint8_t(quant_value(hi[i], inv))) << 8);
            reinterpret_cast<uint16_t *>(q)[row * (N / 2) + lane + i * GROUP] = packed;
        }
    }
}

template<int NT, int GROUP>
static void launch_scalar_rows(const BF* x, int8_t* q, float* sf,
                               int64_t m, int n, float limit, cudaStream_t stream) {
    constexpr int ROWS=NT/GROUP;
    const int count=(n+GROUP-1)/GROUP;
    #define LAUNCH_SCALAR(K) fused_silu_mul_clamp_quant_int8_multi_row<NT,GROUP,K><<<(m+ROWS-1)/ROWS,NT,0,stream>>>(x,q,sf,m,n,limit)
    if(count<=4) { LAUNCH_SCALAR(4); }
    else if(count<=8) { LAUNCH_SCALAR(8); }
    else if(count<=9) { LAUNCH_SCALAR(9); }
    else if(count<=16) { LAUNCH_SCALAR(16); }
    else { LAUNCH_SCALAR(32); }
    #undef LAUNCH_SCALAR
}

template<int NT, int GROUP>
static void launch_paired_rows(const BF* x, int8_t* q, float* sf,
                               int64_t m, int n, float limit, cudaStream_t stream) {
    constexpr int ROWS=NT/GROUP;
    const int count=(n/2+GROUP-1)/GROUP;
    #define LAUNCH_PAIRED(K) fused_silu_mul_clamp_quant_int8_paired<NT,GROUP,K><<<(m+ROWS-1)/ROWS,NT,0,stream>>>(x,q,sf,m,n,limit)
    if(count<=4) { LAUNCH_PAIRED(4); }
    else if(count<=8) { LAUNCH_PAIRED(8); }
    else if(count<=9) { LAUNCH_PAIRED(9); }
    else { LAUNCH_PAIRED(16); }
    #undef LAUNCH_PAIRED
}

std::tuple<at::Tensor, at::Tensor> fused_silu_mul_clamp_quant_int8(
    const at::Tensor& gate_up, double swiglu_limit) {
    DEBUG_TRACE_PARAMS(gate_up, swiglu_limit);
    DEBUG_DUMP_PARAMS(gate_up, swiglu_limit);
    TORCH_CHECK(gate_up.is_cuda(), "gate_up must be a GPU tensor");
    TORCH_CHECK(gate_up.scalar_type() == at::kBFloat16, "gate_up must be BF16");
    TORCH_CHECK(gate_up.dim() == 2 && gate_up.is_contiguous(),
                "gate_up must be contiguous [M, 2*N]");
    TORCH_CHECK(gate_up.size(1) > 0 && gate_up.size(1) % 2 == 0,
                "gate_up last dimension must be positive and even");
    const int64_t m = gate_up.size(0);
    const int64_t width = gate_up.size(1) / 2;
    TORCH_CHECK(width <= 24576, "N must be <=24576");
    TORCH_CHECK(m <= INT_MAX, "too many rows for grid.x");
    TORCH_CHECK(std::isfinite(swiglu_limit) && swiglu_limit >= 0 &&
                    swiglu_limit <= std::numeric_limits<float>::max(),
                "swiglu_limit must be finite, nonnegative and representable in FP32");
    c10::cuda::CUDAGuard guard(gate_up.device());
    auto q = at::empty({m, width}, gate_up.options().dtype(at::kChar));
    auto scales = at::empty({m, 1}, gate_up.options().dtype(at::kFloat));
    if (m == 0) return {q, scales};
    const int n = static_cast<int>(width);
    const float limit = static_cast<float>(swiglu_limit);
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto* input = gate_up.data_ptr<BF>();
    auto* output = q.data_ptr<int8_t>();
    auto* sf = scales.data_ptr<float>();
    // Device-resource and shape policy, not a model/device-name whitelist.
    // Bound register storage in multi-row kernels to 32 FP32 values per lane.
    const auto* props = at::cuda::getDeviceProperties(gate_up.get_device());
    const int64_t sms = props->multiProcessorCount > 0 ? props->multiProcessorCount : 1;
    const bool subgroup_supported = props->warpSize >= 32 && props->warpSize % 32 == 0;
    const bool use_multirow = subgroup_supported && n <= 32 * 32 && m >= sms * 8;
    const bool aligned_pairs = n % 2 == 0 &&
        reinterpret_cast<std::uintptr_t>(input) % alignof(uint32_t) == 0;
    if (use_multirow && aligned_pairs && m >= sms * 64) {
        if (n <= 16 * 32) {
            launch_paired_rows<128,16>(input,output,sf,m,n,limit,stream);
        } else {
            launch_paired_rows<256,32>(input,output,sf,m,n,limit,stream);
        }
    } else if (use_multirow) {
        launch_scalar_rows<256,32>(input,output,sf,m,n,limit,stream);
    } else if (n == 2304) {
        fused_silu_mul_clamp_quant_int8_per_row<128,18,2304><<<m,128,0,stream>>>(input,output,sf,n,limit);
    } else if (n < 4096) {
        launch_register<128>(input,output,sf,m,n,limit,stream);
    } else if (n <= 8192) {
        launch_register<256>(input,output,sf,m,n,limit,stream);
    } else {
        launch_register<512>(input,output,sf,m,n,limit,stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, scales};
}
