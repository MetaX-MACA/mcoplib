// C500 T3..8 WO-A + INT8 from frozen G0 54de4551 native-W half banks.
// BF16 outputs stay in shared for quantization.
#pragma once
#include "wo_a_invrope_inplace.cuh"
#include "wo_a_bf16_native_small.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cooperative_groups.h>
#if defined(__MACACC__)
namespace wo_a_int8_native_small_c500 {
using wo_a_bf16_native_small_c500::kGroups;
using wo_a_bf16_native_small_c500::kRank;
using wo_a_bf16_native_small_c500::kDim;
using wo_a_bf16_native_small_c500::kRows;
using wo_a_bf16_native_small_c500::kK;
using wo_a_bf16_native_small_c500::kThreads;
using wo_a_bf16_native_small_c500::kGemvBlocks;
using wo_a_bf16_native_small_c500::kTilesPerGroup;
using wo_a_bf16_native_small_c500::kBlocks;
using wo_a_bf16_native_small_c500::Bf16x4;
using wo_a_bf16_native_small_c500::Bf16x8;
using wo_a_bf16_native_small_c500::Float2;
using wo_a_bf16_native_small_c500::Float4;
using wo_a_bf16_native_small_c500::Word4;
using wo_a_bf16_native_small_c500::weight_offset;
using wo_a_bf16_native_small_c500::input_offset;
using wo_a_bf16_native_small_c500::native_weight_half;
using wo_a_bf16_native_small_c500::issue_boundary;
using wo_a_bf16_native_small_c500::global_window;
using wo_a_bf16_native_small_c500::shared_release;
using wo_a_bf16_native_small_c500::input_async;

template <int Parts, bool FuseRoPE>
__device__ __forceinline__ void native_quant_body(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q,float* __restrict__ scales,float* __restrict__ maxima,
    int tokens,int64_t stride_t,int64_t stride_g,
    const float* freqs_real,const int64_t* positions) {
  static_assert(Parts==1 || Parts==4);
  constexpr int Tokens=8,kRows=Parts==1?96:80,kK=256,kThreads=Parts==1?384:320;
  constexpr bool VectorLds=true,LocalAmax=true;
  constexpr int kTilesPerGroup=(kRank+kRows-1)/kRows;
  constexpr int kBlocks=kGroups*kTilesPerGroup,kOutputStride=kRows+2;
  constexpr int kStageBytes=(kRows+Tokens)*kK*sizeof(__nv_bfloat16);
  static_assert(Tokens*kOutputStride*sizeof(__nv_bfloat16)<=kStageBytes);
  static_assert((kOutputStride*sizeof(__nv_bfloat16))%alignof(float)==0);
  constexpr int kFrequencyBytes = FuseRoPE ? Tokens * 64 * sizeof(float) : 0;
  static_assert(!FuseRoPE || (Tokens == 8 && kK == 256));
  __shared__ __align__(32) unsigned char storage[kStageBytes + kFrequencyBytes];
  const int tid=threadIdx.x,lane=tid&63,wave=tid>>6;
  const int group=blockIdx.x/kTilesPerGroup,first_row=(blockIdx.x%kTilesPerGroup)*kRows;
  Float4 accum[Parts][1];
#pragma unroll
  for(int p=0;p<Parts;++p)accum[p][0]=Float4{0,0,0,0};
    auto* sw = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* sx = sw + kRows * kK;
    auto* cached_freqs = reinterpret_cast<float*>(storage + kStageBytes);
    if constexpr (FuseRoPE) {
      wo_a_invrope_inplace_c500::stage_frequencies<kThreads>(
          cached_freqs, freqs_real, positions, tokens);
      issue_boundary();
    }

    static_assert(Tokens==8 && (Parts==1 || Parts==4) && VectorLds,"small-T native diagnostic only");
    Word4 next_x=input_async(x,group,0,stride_t,stride_g,tokens);
    issue_boundary();
    native_weight_half<0,kRows,kThreads>(sw,weight,group,first_row,0);
    native_weight_half<1,kRows,kThreads>(sw,weight,group,first_row,0);
#pragma nounroll
    for(int stage=0;stage<kDim/kK;++stage){
      // Queue suffix: four full-wave upper-half native requests. This protects
      // both X and lower W; upper W can overlap the following lower-half MMA.
      global_window<4>();
      if(tid<256){
        const int token=tid/32,col=(tid%32)*8;
        if constexpr (FuseRoPE) {
          // K256 panels alternate NoPE-only and a final 64-value RoPE tail.
          // Panel0 published cached frequencies; no global reads in rotation.
          if (token < tokens && (stage & 1) && col >= 192)
            next_x = wo_a_invrope_inplace_c500::rotate_input_pack(
                next_x, cached_freqs + token * 64 + (col & 63));
        }
        *reinterpret_cast<Word4*>(sx+input_offset<Tokens,Parts>(token,col))=next_x;
      }
      shared_release();
#pragma unroll
      for(int chunk=0;chunk<4;++chunk){
        const int row=(lane&15)*(kRows/16)+wave,kf=chunk*32+(lane>>4)*8;
        const Bf16x8 w=*reinterpret_cast<const Bf16x8*>(sw+weight_offset<Tokens,Parts>(row,kf));
        const Bf16x8 in=*reinterpret_cast<const Bf16x8*>(sx+input_offset<Tokens,Parts>(lane&7,kf));
        accum[chunk%Parts][0]=__builtin_mxc_mma_16x16x16bf16(
          __builtin_shufflevector(in,in,0,1,2,3),__builtin_shufflevector(w,w,0,1,2,3),accum[chunk%Parts][0]);
        accum[chunk%Parts][0]=__builtin_mxc_mma_16x16x16bf16(
          __builtin_shufflevector(in,in,4,5,6,7),__builtin_shufflevector(w,w,4,5,6,7),accum[chunk%Parts][0]);
      }
      // Complete current upper W and retire every wave's lower-half LDS.
      global_window<0>();shared_release();
      if(stage+1<kDim/kK){
        next_x=input_async(x,group,stage+1,stride_t,stride_g,tokens);
        issue_boundary();
        native_weight_half<0,kRows,kThreads>(sw,weight,group,first_row,stage+1);
      }
#pragma unroll
      for(int chunk=4;chunk<8;++chunk){
        const int row=(lane&15)*(kRows/16)+wave,kf=chunk*32+(lane>>4)*8;
        const Bf16x8 w=*reinterpret_cast<const Bf16x8*>(sw+weight_offset<Tokens,Parts>(row,kf));
        const Bf16x8 in=*reinterpret_cast<const Bf16x8*>(sx+input_offset<Tokens,Parts>(lane&7,kf));
        const Bf16x4 x0=__builtin_shufflevector(in,in,0,1,2,3),x1=__builtin_shufflevector(in,in,4,5,6,7);
        const Bf16x4 w0=__builtin_shufflevector(w,w,0,1,2,3),w1=__builtin_shufflevector(w,w,4,5,6,7);
        // Match actual MC2m odd-R drain: only its final two K16 consumes reverse.
        const bool reverse=Parts==1 && (row&1) && stage==kDim/kK-1 && chunk==7;
        accum[chunk%Parts][0]=__builtin_mxc_mma_16x16x16bf16(reverse?x1:x0,reverse?w1:w0,accum[chunk%Parts][0]);
        accum[chunk%Parts][0]=__builtin_mxc_mma_16x16x16bf16(reverse?x0:x1,reverse?w0:w1,accum[chunk%Parts][0]);
      }
      // All upper W and current X have retired before the next publication.
      shared_release();
      if(stage+1<kDim/kK)native_weight_half<1,kRows,kThreads>(sw,weight,group,first_row,stage+1);
    }

  // The final shared_release retired all W/X readers. Alias the buffer now,
  // preserving BF16 RN before amax and quantization.
  auto* values=reinterpret_cast<__nv_bfloat16*>(storage);
#pragma unroll
  for(int e=0;e<4;++e) {
    const int token=(lane>>4)*4+e,row=(lane&15)*(kRows/16)+wave;
    float result;
    if constexpr(Parts==1)result=accum[0][0][e];
    else {
      const float even_part=__fadd_rn(accum[0][0][e],accum[2][0][e]);
      const float odd_part=__fadd_rn(accum[1][0][e],accum[3][0][e]);
      result=__fadd_rn(even_part,odd_part);
    }
    // Native W copies duplicate a valid row for padded R. Zero its output
    // before local amax so those duplicate values never affect the scale.
    if(token<tokens)values[token*kOutputStride+row]=first_row+row<kRank
        ?__float2bfloat16_rn(result):__ushort_as_bfloat16(0);
  }
  __syncthreads();
  if (tid < tokens) {
    float maximum = 1e-10f;
    for (int r = 0; r < kRows; ++r)
      maximum = fmaxf(maximum, fabsf(__bfloat162float(values[tid * kOutputStride + r])));
    maxima[int(blockIdx.x) * tokens + tid] = maximum;
  }

  // The host MUST use cooperative launch and enforce its residency bound.
  // SDK grid sync fences publishing writes and synchronizes all CTA threads.
  const auto grid = cooperative_groups::this_grid();
  grid.sync();
  if constexpr (LocalAmax) {
    // Small T only: one wave per CTA reads the published tile maxima.
    // Adjacent lanes address adjacent tokens; XOR partners retain the same
    // token bits. Extra work is bounded to 2..8 tokens, with no full BF16
    // intermediate and no dependency on another CTA's inverse-scale store.
    if (wave == 0) {
      const int token_shift = tokens <= 2 ? 1 : tokens <= 4 ? 2 : 3;
      const int token_slots = 1 << token_shift;
      const int token = lane & (token_slots - 1);
      const int partition = lane >> token_shift;
      const int partitions = 64 >> token_shift;
      float maximum = 1e-10f;
      if (token < tokens) {
        for (int tile = partition; tile < kBlocks; tile += partitions)
          maximum = fmaxf(maximum, maxima[tile * tokens + token]);
      }
#pragma unroll
      for (int delta = 32; delta >= 2; delta >>= 1) {
        if (delta >= token_slots)
          maximum = fmaxf(maximum, __shfl_xor_sync(
              uint64_t(-1), maximum, delta, 64));
      }
      if (partition == 0 && token < tokens) {
        // Two BF16 padding entries form a disjoint, aligned FP32 slot.
        auto* inverse = reinterpret_cast<float*>(
            values + token * kOutputStride + kRows);
        *inverse = __fdiv_rn(127.0f, maximum);
        if (blockIdx.x == 0) scales[token] = __fdiv_rn(maximum, 127.0f);
      }
    }
    __syncthreads();
  } else {
    if (blockIdx.x == 0 && tid < tokens) {
      float maximum = 1e-10f;
      for (int tile = 0; tile < kBlocks; ++tile)
        maximum = fmaxf(maximum, maxima[tile * tokens + tid]);
      // Production Triton uses ordinary FP32 division. Explicit RN division
      // preserves that contract under the extension's --use_fast_math flags.
      // Compute once per token; the last scratch row publishes inverse scales.
      maxima[kBlocks * tokens + tid] = __fdiv_rn(127.0f, maximum);
      scales[tid] = __fdiv_rn(maximum, 127.0f);
    }
    grid.sync();
  }
  for (int i = tid; i < tokens * kRows; i += kThreads) {
    const int token = i / kRows;
    const int row = i % kRows;
    const float inv_scale = LocalAmax
        ? *reinterpret_cast<const float*>(values + token * kOutputStride + kRows)
        : maxima[kBlocks * tokens + token];
    const float value = __bfloat162float(values[token * kOutputStride + row]);
    // Decode the rounded FP32 product to preserve the production multiply
    // boundary. Inlining roundf otherwise contracts its fractional subtraction
    // with this multiply. Normalized finite values are within [-127, 127],
    // so magnitudes >= 0.5 have a significand shift in [17, 24]. Integer
    // rounding below is half-away-from-zero, matching production libdevice.
    const uint32_t bits = __float_as_uint(value * inv_scale);
    const uint32_t magnitude = bits & 0x7fffffffu;
    int quantized = 0;
    if (magnitude >= 0x3f000000u) {
      const uint32_t shift = 150u - (magnitude >> 23);
      const uint32_t significand = (magnitude & 0x7fffffu) | 0x800000u;
      quantized = int((significand + (1u << (shift - 1))) >> shift);
      if (bits >> 31) quantized = -quantized;
    }
    if (first_row + row < kRank)
      q[int64_t(token) * (kGroups * kRank) + group * kRank + first_row + row] =
          static_cast<int8_t>(quantized);
  }
}


template <int Parts>
__global__ __launch_bounds__(Parts==1?384:320) void native_quant_kernel(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q,float* __restrict__ scales,float* __restrict__ maxima,
    int tokens,int64_t stride_t,int64_t stride_g) {
  native_quant_body<Parts, false>(
      x,weight,q,scales,maxima,tokens,stride_t,stride_g,nullptr,nullptr);
}

template <int Parts>
__global__ __launch_bounds__(Parts==1?384:320) void invrope_native_quant_kernel(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q,float* __restrict__ scales,float* __restrict__ maxima,
    int tokens,int64_t stride_t,int64_t stride_g,
    const float* freqs_real,const int64_t* positions) {
  native_quant_body<Parts, true>(
      x,weight,q,scales,maxima,tokens,stride_t,stride_g,freqs_real,positions);
}

template<int Parts>
void launch_native_quant(const at::Tensor& x,const at::Tensor& weight,
    at::Tensor& q,at::Tensor& scales,at::Tensor& maxima,const cudaDeviceProp& properties) {
  constexpr int rows=Parts==1?96:80,threads=Parts==1?384:320;
  constexpr int blocks=kGroups*((kRank+rows-1)/rows);
  const void* function=reinterpret_cast<const void*>(native_quant_kernel<Parts>);
  int active=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,function,threads,0));
  TORCH_CHECK(active>0 && int64_t(active)*properties.multiProcessorCount>=blocks,
      "native WO-A INT8: cooperative grid exceeds residency capacity");
  const auto* xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* wp=reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
  int8_t* qp=q.data_ptr<int8_t>();float* sp=scales.data_ptr<float>();
  float* mp=maxima.data_ptr<float>();int tokens=x.size(0);
  int64_t st=x.stride(0),sg=x.stride(1);
  void* args[]={&xp,&wp,&qp,&sp,&mp,&tokens,&st,&sg};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(function,dim3(blocks),dim3(threads),args,0,
      at::cuda::getCurrentCUDAStream(x.get_device())));
}

template<int Parts>
void launch_invrope_quant(const at::Tensor& x,const at::Tensor& weight,
    const at::Tensor& freqs_real,const at::Tensor& positions,
    at::Tensor& q,at::Tensor& scales,at::Tensor& maxima,const cudaDeviceProp& properties) {
  constexpr int rows=Parts==1?96:80,threads=Parts==1?384:320;
  constexpr int blocks=kGroups*((kRank+rows-1)/rows);
  const void* function=reinterpret_cast<const void*>(invrope_native_quant_kernel<Parts>);
  int active=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,function,threads,0));
  TORCH_CHECK(active>0 && int64_t(active)*properties.multiProcessorCount>=blocks,
      "inverse RoPE WO-A INT8: cooperative grid exceeds residency capacity");
  const auto* xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* wp=reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
  int8_t* qp=q.data_ptr<int8_t>();float* sp=scales.data_ptr<float>();
  float* mp=maxima.data_ptr<float>();int tokens=x.size(0);
  int64_t st=x.stride(0),sg=x.stride(1);
  const float* fp=freqs_real.data_ptr<float>();const int64_t* pp=positions.data_ptr<int64_t>();
  void* args[]={&xp,&wp,&qp,&sp,&mp,&tokens,&st,&sg,&fp,&pp};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(function,dim3(blocks),dim3(threads),args,0,
      at::cuda::getCurrentCUDAStream(x.get_device())));
}

} // namespace wo_a_int8_native_small_c500
#endif
