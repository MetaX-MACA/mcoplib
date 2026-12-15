// T25..31: verified W2-tail GEMM + existing BF16/amax/INT8 epilogue.
#pragma once
#include "wo_a_bf16_mc8_tail.cuh"
#include "fused_wo_a_int8_mc8.cuh"
#if defined(__MACACC__)
namespace wo_a_int8_mc8_tail_c500 {
using namespace wo_a_bf16_mc8_tail_c500;
using wo_a_int8_mc8_common_c500::TokenPack;
using wo_a_int8_mc8_common_c500::pack_output;
using wo_a_int8_mc8_common_c500::publish_amax;
template<int Tokens,int N,int E>
__device__ __forceinline__ void store_tail_quantized(int8_t* out,const float* inverse,U2 value) {
  const int token=N*16+((threadIdx.x&63)>>4)*4+E;
  // Both the scale load and q store stay inside the real token extent.
  if(token<Tokens) wo_a_int8_mc8_common_c500::store_quantized<N,E>(out,inverse,value);
}
template<int Tokens,int N>
__device__ __forceinline__ void store_tail_quantized(int8_t* out,const float* inverse,const TokenPack& p) {
  store_tail_quantized<Tokens,N,0>(out,inverse,p.e0);
  store_tail_quantized<Tokens,N,1>(out,inverse,p.e1);
  store_tail_quantized<Tokens,N,2>(out,inverse,p.e2);
  store_tail_quantized<Tokens,N,3>(out,inverse,p.e3);
}
template<int Tokens>
__global__ __launch_bounds__(256) void kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weights,
    int8_t* __restrict__ q,float* __restrict__ scales,float* __restrict__ maxima,
    int64_t st,int64_t sg) {
  static_assert(Tokens>=25 && Tokens<=31);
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
    raw.p0=input_register<0,true,AsyncLoad,Tokens>(x,0,st); raw.p1=input_register<1,true,AsyncLoad,Tokens>(x,0,st);
    issue_boundary();
    weight_native<1>(shared,weights,0);
    issue_boundary();
    raw.p2=input_register<2,true,AsyncLoad,Tokens>(x,0,st); raw.p3=input_register<3,true,AsyncLoad,Tokens>(x,0,st);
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
  for (int p=0;p<kPanels-1;++p) panel<true,Windowed,AsyncLoad,Tokens>(shared,x,weights,p,st,w0,x0,raw,a);
  panel<false,Windowed,AsyncLoad,Tokens>(shared,x,weights,kPanels-1,st,w0,x0,raw,a);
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

  {
    TokenPack n0={},n1={};
    const bool even=((threadIdx.x>>6)&1)==0;
    if(even) {
      n0=pack_output<0>(partial,a.m0n0,a.m1n0,a.m2n0,a.m3n0);
      n1=pack_output<1>(partial,a.m0n1,a.m1n1,a.m2n1,a.m3n1);
    }
    shared_boundary(); // All partial reads retire before shared amax reuse.
    if(even) {publish_amax<0>(partial,n0);publish_amax<1>(partial,n1);}
    shared_boundary();
    const int tid=threadIdx.x,tile=group*8+blockIdx.y;
    if(tid<32) maxima[tile*32+tid]=fmaxf(partial[tid],partial[32+tid]);
    cooperative_groups::this_grid().sync();
    // Each CTA reads the small partial table after one global barrier. This
    // avoids a second grid sync and never publishes the BF16 WO-A tensor.
    if(tid<128) {
      // Four lanes cooperate on each token. Two full waves read the same
      // 64x32 partial table; no extra global scratch or grid sync is needed.
      const int token=tid>>2;
      const int slot=tid&3;
      float m0=1e-10f,m1=1e-10f,m2=1e-10f,m3=1e-10f;
#pragma nounroll
      for(int b=slot;b<64;b+=16) {
        const float v0=maxima[(b+0)*32+token];
        const float v1=maxima[(b+4)*32+token];
        const float v2=maxima[(b+8)*32+token];
        const float v3=maxima[(b+12)*32+token];
        m0=fmaxf(m0,v0);
        m1=fmaxf(m1,v1);
        m2=fmaxf(m2,v2);
        m3=fmaxf(m3,v3);
      }
      float m=fmaxf(fmaxf(m0,m1),fmaxf(m2,m3));
      // Whole waves participate; width4 keeps each token's four lanes apart.
      m=fmaxf(m,__shfl_xor_sync(uint64_t(-1),m,2,4));
      m=fmaxf(m,__shfl_xor_sync(uint64_t(-1),m,1,4));
      if(slot==0) {
        partial[token]=__fdiv_rn(127.0f,m);
        if(tile==0 && token<Tokens) scales[token]=__fdiv_rn(m,127.0f);
      }
    }
    shared_boundary();
    if(even) {
      auto* out=q+group*1024+first_row;
      store_tail_quantized<Tokens,0>(out,partial,n0);store_tail_quantized<Tokens,1>(out,partial,n1);
    }
  }
}
template<int Tokens>
void launch(const at::Tensor& x,const at::Tensor& weight,at::Tensor& q,
    at::Tensor& scales,at::Tensor& maxima,const cudaDeviceProp& properties) {
  const void* function=reinterpret_cast<const void*>(kernel<Tokens>);
  int active=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,function,256,0));
  TORCH_CHECK(active>0 && int64_t(active)*properties.multiProcessorCount>=64,
      "tail WO-A INT8: cooperative grid exceeds residency capacity");
  const auto* xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* wp=reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
  int8_t* qp=q.data_ptr<int8_t>();float* sp=scales.data_ptr<float>();float* mp=maxima.data_ptr<float>();
  int64_t st=x.stride(0),sg=x.stride(1);
  void* args[]={&xp,&wp,&qp,&sp,&mp,&st,&sg};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(function,dim3(1,8,8),dim3(256),args,0,
      at::cuda::getCurrentCUDAStream(x.get_device())));
}
inline void launch(const at::Tensor& x,const at::Tensor& weight,at::Tensor& q,
    at::Tensor& scales,at::Tensor& maxima,const cudaDeviceProp& properties) {
  switch(x.size(0)) {
    case 25:launch<25>(x,weight,q,scales,maxima,properties);break;
    case 26:launch<26>(x,weight,q,scales,maxima,properties);break;
    case 27:launch<27>(x,weight,q,scales,maxima,properties);break;
    case 28:launch<28>(x,weight,q,scales,maxima,properties);break;
    case 29:launch<29>(x,weight,q,scales,maxima,properties);break;
    case 30:launch<30>(x,weight,q,scales,maxima,properties);break;
    case 31:launch<31>(x,weight,q,scales,maxima,properties);break;
    default:TORCH_CHECK(false,"tail WO-A INT8 expects25<=T<=31");
  }
}
}
#endif
