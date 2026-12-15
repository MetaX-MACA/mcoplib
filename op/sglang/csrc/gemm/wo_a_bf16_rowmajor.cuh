// Experimental C500 ordinary-launch WO-A, row-major BF16 for original quant.
#pragma once
#include "fused_wo_a_int8_native_mid.cuh"
#include "fused_wo_a_int8_mc8.cuh"
#include "wo_a_bf16_mc8_tail.cuh"
#include "wo_a_bf16_native_small.cuh"
#include "wo_a_bf16_native_t8.cuh"
#include "wo_a_bf16_baseline.cuh"
#include "wo_a_invrope_inplace.cuh"
#if defined(__MACACC__)
namespace wo_a_bf16_mid_c500 {
using namespace wo_a_int8_native_mid_c500;
template<bool FuseRoPE>
__device__ __forceinline__ void gemm_body(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,int tokens,int64_t stride_t,int64_t stride_g,
    const float* freqs_real,const int64_t* positions) {
  constexpr int Tokens=16,Parts=4,kTilesPerGroup=(kRank+kRows-1)/kRows;
  constexpr bool VectorLds=true,LocalAmax=false;
  constexpr int kBlocks=kGroups*kTilesPerGroup,kOutputStride=kRows+2;
  constexpr int kStageBytes=(kRows+Tokens)*kK*sizeof(__nv_bfloat16);
  static_assert(Tokens*kOutputStride*sizeof(__nv_bfloat16)<=kStageBytes);
  static_assert((kOutputStride*sizeof(__nv_bfloat16))%alignof(float)==0);
  constexpr int kFrequencyBytes=FuseRoPE?Tokens*64*sizeof(float):0;
  static_assert(!FuseRoPE || kStageBytes+kFrequencyBytes==53248);
  __shared__ __align__(32) unsigned char storage[kStageBytes+kFrequencyBytes];
  const int tid=threadIdx.x,lane=tid&63,wave=tid>>6;
  const int group=blockIdx.x/kTilesPerGroup,first_row=(blockIdx.x%kTilesPerGroup)*kRows;
  Float4 accum[Parts][1];
#pragma unroll
  for(int p=0;p<Parts;++p)accum[p][0]=Float4{0,0,0,0};
    auto* sw = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* sx = sw + kRows * kK;
    auto* cached_freqs = reinterpret_cast<float*>(storage + kStageBytes);
    if constexpr (FuseRoPE) {
      // Panel0 contains only NoPE. Its existing BSM/CTA publishes this cache
      // before panel1's first rotation, without a new main-loop GVM request.
      wo_a_invrope_inplace_c500::stage_frequencies<kThreads>(
          cached_freqs, freqs_real, positions, tokens);
      issue_boundary();
    }

    static_assert(Tokens==16 && Parts==4 && VectorLds,"T9..16 native diagnostic only");
    Word4 next_x0=input_async<0>(x,group,0,stride_t,stride_g,tokens);
    Word4 next_x1=input_async<1>(x,group,0,stride_t,stride_g,tokens);
    issue_boundary();
    native_weight_half<0,kRows,kThreads>(sw,weight,group,first_row,0);
    native_weight_half<1,kRows,kThreads>(sw,weight,group,first_row,0);
#pragma nounroll
    for(int stage=0;stage<kDim/kK;++stage){
      // Queue suffix: four full-wave upper-half native requests. This protects
      // both X and lower W; upper W can overlap the following lower-half MMA.
      global_window<4>();
#pragma unroll
      for(int i=0;i<2;++i){
        const int pack=tid+i*kThreads;
        if(pack<Tokens*32){
          const int token=pack/32,col=(pack%32)*8;
          Word4 value=i==0?next_x0:next_x1;
          if constexpr (FuseRoPE) {
            // Raw X is retired by global_window<4>(); keep the production
            // BF16 RN boundary before shared publication and MMA consumption.
            if (token < tokens && (stage & 1) && col >= 192)
              value=wo_a_invrope_inplace_c500::rotate_input_pack(
                  value,cached_freqs+token*64+(col&63));
          }
          *reinterpret_cast<Word4*>(sx+input_offset<Tokens,Parts>(token,col))=value;
        }
      }
      shared_release();
#pragma unroll
      for(int chunk=0;chunk<4;++chunk){
        const int row=(lane&15)*(kRows/16)+wave,kf=chunk*32+(lane>>4)*8;
        const Bf16x8 w=*reinterpret_cast<const Bf16x8*>(sw+weight_offset<Tokens,Parts>(row,kf));
        const Bf16x8 in=*reinterpret_cast<const Bf16x8*>(sx+input_offset<Tokens,Parts>(lane&15,kf));
        accum[chunk%Parts][0]=__builtin_mxc_mma_16x16x16bf16(
          __builtin_shufflevector(in,in,0,1,2,3),__builtin_shufflevector(w,w,0,1,2,3),accum[chunk%Parts][0]);
        accum[chunk%Parts][0]=__builtin_mxc_mma_16x16x16bf16(
          __builtin_shufflevector(in,in,4,5,6,7),__builtin_shufflevector(w,w,4,5,6,7),accum[chunk%Parts][0]);
      }
      // Complete current upper W and retire every wave's lower-half LDS.
      global_window<0>();shared_release();
      if(stage+1<kDim/kK){
        next_x0=input_async<0>(x,group,stage+1,stride_t,stride_g,tokens);
        next_x1=input_async<1>(x,group,stage+1,stride_t,stride_g,tokens);
        issue_boundary();
        native_weight_half<0,kRows,kThreads>(sw,weight,group,first_row,stage+1);
      }
#pragma unroll
      for(int chunk=4;chunk<8;++chunk){
        const int row=(lane&15)*(kRows/16)+wave,kf=chunk*32+(lane>>4)*8;
        const Bf16x8 w=*reinterpret_cast<const Bf16x8*>(sw+weight_offset<Tokens,Parts>(row,kf));
        const Bf16x8 in=*reinterpret_cast<const Bf16x8*>(sx+input_offset<Tokens,Parts>(lane&15,kf));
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


#pragma unroll
  for(int e=0;e<4;++e) {
    const int token=(lane>>4)*4+e,row=(lane&15)*(kRows/16)+wave;
    const float even_part=__fadd_rn(accum[0][0][e],accum[2][0][e]);
    const float odd_part=__fadd_rn(accum[1][0][e],accum[3][0][e]);
    const float result=__fadd_rn(even_part,odd_part);
    if(token<tokens && first_row+row<kRank)
      y[int64_t(token)*8192+group*1024+first_row+row]=__float2bfloat16_rn(result);
  }
}
// Keep the ordinary GEMM ABI for existing native drivers and control kernels.
__global__ __launch_bounds__(kThreads) void kernel(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,int tokens,int64_t stride_t,int64_t stride_g) {
  gemm_body<false>(x,weight,y,tokens,stride_t,stride_g,nullptr,nullptr);
}
__global__ __launch_bounds__(kThreads) void invrope_kernel(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,int tokens,int64_t stride_t,int64_t stride_g,
    const float* __restrict__ freqs_real,const int64_t* __restrict__ positions) {
  gemm_body<true>(x,weight,y,tokens,stride_t,stride_g,freqs_real,positions);
}
inline void launch_invrope(const at::Tensor& x,const at::Tensor& weight,
    const at::Tensor& freqs_real,const at::Tensor& positions,at::Tensor& y) {
  // The sole caller has checked the shape, stride and alias contract.
  invrope_kernel<<<104,kThreads,0,at::cuda::getCurrentCUDAStream(x.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
      x.size(0),x.stride(0),x.stride(1),freqs_real.data_ptr<float>(),
      positions.data_ptr<int64_t>());
  C10_CUDA_CHECK(cudaGetLastError());
}
} // namespace wo_a_bf16_mid_c500
namespace wo_a_bf16_mc8_c500 {
using namespace wo_a_int8_mc8_c500;
__global__ __launch_bounds__(256) void kernel(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ y,int64_t st,int64_t sg) {
  constexpr bool Windowed=true,AsyncLoad=true;
  __shared__ __align__(32) __nv_bfloat16 shared[kR*kK];
  const int group=blockIdx.z,first_row=blockIdx.y*kR;
  x+=int64_t(group)*sg;
  weights+=(int64_t(group)*kRank+first_row)*kD;
  const WeightRaw first = {weight_register<0,AsyncLoad>(weights,0),weight_register<1,AsyncLoad>(weights,0),
                           weight_register<2,AsyncLoad>(weights,0),weight_register<3,AsyncLoad>(weights,0)};
  InputRaw raw = {};
  if constexpr (Windowed) {
    // Exactly20 active requests/wave: W0(4),X0(2),W1(4),X1(2),W2(4),W3(4).
    // The aligned-entry guard and compile-time load path exclude scalar/masked
    // request-count variants. Final ISA must prove this prefix before GPU use.
    issue_boundary();
    raw.p0=input_register<0,true,AsyncLoad>(x,0,st); raw.p1=input_register<1,true,AsyncLoad>(x,0,st);
    issue_boundary();
    weight_native<1>(shared,weights,0);
    issue_boundary();
    raw.p2=input_register<2,true,AsyncLoad>(x,0,st); raw.p3=input_register<3,true,AsyncLoad>(x,0,st);
    issue_boundary();
    weight_native<2>(shared,weights,0);
    issue_boundary();
    weight_native<3>(shared,weights,0);
    window_ready<16>();
  } else {
    weight_native<1>(shared,weights,0);
    weight_native<2>(shared,weights,0);
    weight_native<3>(shared,weights,0);
    raw = InputRaw{input_register<0>(x,0,st),input_register<1>(x,0,st),
                   input_register<2>(x,0,st),input_register<3>(x,0,st),
                   input_register<4>(x,0,st),input_register<5>(x,0,st),
                   input_register<6>(x,0,st),input_register<7>(x,0,st)};
    global_ready();
  }
  publish_weight0(shared,first);
  shared_boundary();
  Fragment w0 = capture<true,0>(shared);
  shared_boundary();
  if constexpr (Windowed) window_ready<14>();
  publish_input<0>(shared,raw.p0,raw.p1);
  if constexpr (Windowed) window_ready<10>();
  shared_boundary();
  Fragment x0 = capture<false,0>(shared);
  Accum a = {};
#pragma nounroll
  for (int p=0;p<kPanels-1;++p) quant_panel<true,Windowed,AsyncLoad>(shared,x,weights,p,st,w0,x0,raw,a);
  quant_panel<false,Windowed,AsyncLoad>(shared,x,weights,kPanels-1,st,w0,x0,raw,a);
  shared_boundary(); // No outstanding old W/X LDS before epilogue aliases them.
  auto* partial = reinterpret_cast<float*>(shared);
  // Reference wave^64 partial merge. Store only the odd K partition, then
  // even waves sum and pack four adjacent R outputs; no BF16 global scratch.
  // N>=32 has no valid outputs in this explicitly T32 diagnostic entry.
  publish_partial<0,0>(partial,a.m0n0); publish_partial<0,1>(partial,a.m0n1);
  publish_partial<1,0>(partial,a.m1n0); publish_partial<1,1>(partial,a.m1n1);
  publish_partial<2,0>(partial,a.m2n0); publish_partial<2,1>(partial,a.m2n1);
  publish_partial<3,0>(partial,a.m3n0); publish_partial<3,1>(partial,a.m3n1);
  shared_boundary();

  if(((threadIdx.x>>6)&1)==0) {
    auto* out=y+group*1024+first_row;
    store_output<true,0>(partial,out,8192,a.m0n0,a.m1n0,a.m2n0,a.m3n0);
    store_output<true,1>(partial,out,8192,a.m0n1,a.m1n1,a.m2n1,a.m3n1);
  }
}
} // namespace wo_a_bf16_mc8_c500
namespace wo_a_bf16_rowmajor_c500 {
template<int Tokens>
void launch_tail(const __nv_bfloat16* x,const __nv_bfloat16* w,__nv_bfloat16* y,
    int64_t st,int64_t sg,cudaStream_t stream) {
  wo_a_bf16_mc8_tail_c500::kernel<true,true,true,Tokens><<<dim3(1,8,8),256,0,stream>>>(
      x,w,y,st,sg,8192,1024);
}
inline void launch(const at::Tensor& x,const at::Tensor& weight,at::Tensor& y) {
  const int tokens=x.size(0);int64_t st=x.stride(0),sg=x.stride(1);
  const auto* xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* wp=reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
  auto* yp=reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  const auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
  if(tokens==1)wo_a_bf16_baseline_c500::kernel<1><<<128,512,0,stream>>>(xp,wp,yp,tokens,st,sg,8192,1024);
  else if(tokens==2 || tokens==5)wo_a_bf16_native_small_c500::kernel<8,1,true><<<88,384,0,stream>>>(xp,wp,yp,tokens,st,sg,8192,1024);
  else if(tokens==8)wo_a_bf16_native_t8_c500::kernel<8,4,true><<<104,320,0,stream>>>(xp,wp,yp,tokens,st,sg,8192,1024);
  else if(tokens<=8)wo_a_bf16_native_small_c500::kernel<8,4,true><<<104,320,0,stream>>>(xp,wp,yp,tokens,st,sg,8192,1024);
  else if(tokens<=16)wo_a_bf16_mid_c500::kernel<<<104,320,0,stream>>>(xp,wp,yp,tokens,st,sg);
  else if(tokens<=24)wo_a_bf16_baseline_c500::kernel<32,4,false><<<88,384,0,stream>>>(xp,wp,yp,tokens,st,sg,8192,1024);
  else if(tokens==32)wo_a_bf16_mc8_c500::kernel<<<dim3(1,8,8),256,0,stream>>>(xp,wp,yp,st,sg);
  else switch(tokens) {
    case 25:launch_tail<25>(xp,wp,yp,st,sg,stream);break;
    case 26:launch_tail<26>(xp,wp,yp,st,sg,stream);break;
    case 27:launch_tail<27>(xp,wp,yp,st,sg,stream);break;
    case 28:launch_tail<28>(xp,wp,yp,st,sg,stream);break;
    case 29:launch_tail<29>(xp,wp,yp,st,sg,stream);break;
    case 30:launch_tail<30>(xp,wp,yp,st,sg,stream);break;
    case 31:launch_tail<31>(xp,wp,yp,st,sg,stream);break;

    default:TORCH_CHECK(false,"unsupported row-major WO-A token count");
  }
  C10_CUDA_CHECK(cudaGetLastError());
}
} // namespace wo_a_bf16_rowmajor_c500
#endif
