// Exact-capacity T8 GEMM core plus the unchanged native-small quant epilogue.
#pragma once
#include "wo_a_invrope_inplace.cuh"
#include "wo_a_bf16_native_t8.cuh"
#if defined(__MACACC__)
namespace wo_a_int8_native_t8_c500 {
using namespace wo_a_bf16_native_t8_c500;
template <bool FuseRoPE>
__device__ __forceinline__ void native_quant_body(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q,float* __restrict__ scales,float* __restrict__ maxima,
    int tokens,int64_t stride_t,int64_t stride_g,
    const float* freqs_real,const int64_t* positions) {
  constexpr int Tokens=8,Parts=4;
  constexpr bool VectorLds=true;
  static_assert(Tokens == 1 || Tokens == 8 || Tokens == 16 || Tokens == 32);
  static_assert(Parts == 1 || Parts == 2 || Parts == 4);
  static_assert(Tokens != 1 || Parts == 1);
  constexpr int kRows = Tokens == 1 ? 64 : wo_a_bf16_native_t8_c500::kRows;
  constexpr int kK = Tokens == 1 ? 128 : wo_a_bf16_native_t8_c500::kK;
  constexpr int kThreads = Tokens == 1 ? 512 : wo_a_bf16_native_t8_c500::kThreads;
  constexpr int kTilesPerGroup = (kRank + kRows - 1) / kRows;
  constexpr int kNTiles = Tokens <= 16 ? 1 : Tokens / 16;
  constexpr int kGemvRows = Tokens == 1 ? kRows / (kThreads / 64) : 1;
  constexpr int kStageBytes = Tokens == 1 ? kDim * sizeof(__nv_bfloat16)
                                        : (kRows + Tokens) * kK * sizeof(__nv_bfloat16);
  constexpr int kOutputStride=kRows+2;
  constexpr bool LocalAmax=true;
  constexpr int kFrequencyBytes = FuseRoPE ? Tokens * 64 * sizeof(float) : 0;
  static_assert(!FuseRoPE || (Tokens == 8 && kK == 256));
  __shared__ __align__(32) unsigned char storage[kStageBytes + kFrequencyBytes];
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int group = blockIdx.x / kTilesPerGroup;
  const int first_row = (blockIdx.x % kTilesPerGroup) * kRows;
  Float4 accum[Parts][kNTiles];
#pragma unroll
  for (int p = 0; p < Parts; ++p) {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) accum[p][n] = Float4{0, 0, 0, 0};
  }
  auto* sw = reinterpret_cast<__nv_bfloat16*>(storage);
  auto* sx = sw + kRows * kK;
  auto* cached_freqs = reinterpret_cast<float*>(storage + kStageBytes);
  if constexpr (FuseRoPE) {
    wo_a_invrope_inplace_c500::stage_frequencies<kThreads>(
        cached_freqs, freqs_real, positions, tokens);
    issue_boundary();
  }

  static_assert(Tokens==8 && Parts==4 && VectorLds,"T8 native diagnostic only");
  Word4 next_x=input_async(x,group,0,stride_t,stride_g);
  issue_boundary();
  native_weight_half<0>(sw,weight,group,first_row,0);
  native_weight_half<1>(sw,weight,group,first_row,0);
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
      const int row=(lane&15)*5+wave,kf=chunk*32+(lane>>4)*8;
      const Bf16x8 w=*reinterpret_cast<const Bf16x8*>(sw+weight_offset<Tokens,Parts>(row,kf));
      const Bf16x8 in=*reinterpret_cast<const Bf16x8*>(sx+input_offset<Tokens,Parts>(lane&7,kf));
      accum[chunk][0]=__builtin_mxc_mma_16x16x16bf16(
        __builtin_shufflevector(in,in,0,1,2,3),__builtin_shufflevector(w,w,0,1,2,3),accum[chunk][0]);
      accum[chunk][0]=__builtin_mxc_mma_16x16x16bf16(
        __builtin_shufflevector(in,in,4,5,6,7),__builtin_shufflevector(w,w,4,5,6,7),accum[chunk][0]);
    }
    // Complete current upper W and retire every wave's lower-half LDS.
    global_window<0>();shared_release();
    if(stage+1<kDim/kK){
      next_x=input_async(x,group,stage+1,stride_t,stride_g);
      issue_boundary();
      native_weight_half<0>(sw,weight,group,first_row,stage+1);
    }
#pragma unroll
    for(int chunk=4;chunk<8;++chunk){
      const int row=(lane&15)*5+wave,kf=chunk*32+(lane>>4)*8;
      const Bf16x8 w=*reinterpret_cast<const Bf16x8*>(sw+weight_offset<Tokens,Parts>(row,kf));
      const Bf16x8 in=*reinterpret_cast<const Bf16x8*>(sx+input_offset<Tokens,Parts>(lane&7,kf));
      accum[chunk%4][0]=__builtin_mxc_mma_16x16x16bf16(
        __builtin_shufflevector(in,in,0,1,2,3),__builtin_shufflevector(w,w,0,1,2,3),accum[chunk%4][0]);
      accum[chunk%4][0]=__builtin_mxc_mma_16x16x16bf16(
        __builtin_shufflevector(in,in,4,5,6,7),__builtin_shufflevector(w,w,4,5,6,7),accum[chunk%4][0]);
    }
    // All upper W and current X have retired before the next publication.
    shared_release();
    if(stage+1<kDim/kK)native_weight_half<1>(sw,weight,group,first_row,stage+1);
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


__global__ __launch_bounds__(320) void native_quant_kernel(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q,float* __restrict__ scales,float* __restrict__ maxima,
    int tokens,int64_t stride_t,int64_t stride_g) {
  native_quant_body<false>(
      x,weight,q,scales,maxima,tokens,stride_t,stride_g,nullptr,nullptr);
}

__global__ __launch_bounds__(320) void invrope_native_quant_kernel(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ q,float* __restrict__ scales,float* __restrict__ maxima,
    int tokens,int64_t stride_t,int64_t stride_g,
    const float* freqs_real,const int64_t* positions) {
  native_quant_body<true>(
      x,weight,q,scales,maxima,tokens,stride_t,stride_g,freqs_real,positions);
}

void launch_native_quant(const at::Tensor& x,const at::Tensor& weight,
    at::Tensor& q,at::Tensor& scales,at::Tensor& maxima,const cudaDeviceProp& properties) {
  constexpr int rows=80,threads=320;
  constexpr int blocks=kGroups*((kRank+rows-1)/rows);
  const void* function=reinterpret_cast<const void*>(native_quant_kernel);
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
void launch_invrope_quant(const at::Tensor& x,const at::Tensor& weight,
    const at::Tensor& freqs_real,const at::Tensor& positions,
    at::Tensor& q,at::Tensor& scales,at::Tensor& maxima,const cudaDeviceProp& properties) {
  constexpr int rows=80,threads=320;
  constexpr int blocks=kGroups*((kRank+rows-1)/rows);
  const void* function=reinterpret_cast<const void*>(invrope_native_quant_kernel);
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


}
#endif
