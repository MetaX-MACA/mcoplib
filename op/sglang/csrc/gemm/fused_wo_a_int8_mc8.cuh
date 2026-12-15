// Experimental C500 T32 grouped BF16 WO-A + per-token INT8.
// Input has already passed external inverse RoPE. No BF16 WO-A global tensor.
#pragma once
#include "wo_a_bf16_mc8_tail.cuh"
#include <cooperative_groups.h>
#if defined(__MACACC__)
namespace wo_a_int8_mc8_common_c500 {
using namespace wo_a_bf16_mc8_tail_c500;
// Four adjacent R outputs for each of four tokens, packed only after the
// two K partitions merge. These sixteen words survive the global amax sync;
// the much larger W/raw/fragment banks are dead before this phase.
struct TokenPack { U2 e0,e1,e2,e3; };
template<int N>
__device__ __forceinline__ TokenPack pack_output(const float* shared,
    F4 a0,F4 a1,F4 a2,F4 a3) {
  const F4 c0=merge_partial<true,0,N>(shared,a0);
  const F4 c1=merge_partial<true,1,N>(shared,a1);
  const F4 c2=merge_partial<true,2,N>(shared,a2);
  const F4 c3=merge_partial<true,3,N>(shared,a3);
  TokenPack result;
#pragma unroll
  for(int e=0;e<4;++e) {
    const unsigned b0=__bfloat16_as_ushort(__float2bfloat16_rn(c0[e]));
    const unsigned b1=__bfloat16_as_ushort(__float2bfloat16_rn(c1[e]));
    const unsigned b2=__bfloat16_as_ushort(__float2bfloat16_rn(c2[e]));
    const unsigned b3=__bfloat16_as_ushort(__float2bfloat16_rn(c3[e]));
    const U2 value={b0|(b1<<16),b2|(b3<<16)};
    if(e==0) result.e0=value;
    if(e==1) result.e1=value;
    if(e==2) result.e2=value;
    if(e==3) result.e3=value;
  }
  return result;
}
__device__ __forceinline__ float packed_amax(U2 value) {
  float m=0;
#pragma unroll
  for(int i=0;i<2;++i) {
    m=fmaxf(m,fabsf(__uint_as_float(value[i]<<16)));
    m=fmaxf(m,fabsf(__uint_as_float(value[i]&0xffff0000u)));
  }
#pragma unroll
  for(int delta=8;delta;delta>>=1)
    m=fmaxf(m,__shfl_xor_sync(uint64_t(-1),m,delta,16));
  return m;
}
template<int N,int E>
__device__ __forceinline__ void publish_amax(float* shared,U2 value) {
  const float m=packed_amax(value);
  const int lane=threadIdx.x&63;
  const int token=N*16+(lane>>4)*4+E;
  if((lane&15)==0) shared[(threadIdx.x>>7)*32+token]=m;
}
template<int N>
__device__ __forceinline__ void publish_amax(float* shared,const TokenPack& p) {
  publish_amax<N,0>(shared,p.e0);publish_amax<N,1>(shared,p.e1);
  publish_amax<N,2>(shared,p.e2);publish_amax<N,3>(shared,p.e3);
}
__device__ __forceinline__ unsigned quantize(float value,float inverse) {
  const unsigned bits=__float_as_uint(value*inverse);
  const unsigned magnitude=bits&0x7fffffffu;
  int q=0;
  if(magnitude>=0x3f000000u) {
    const unsigned shift=150u-(magnitude>>23);
    const unsigned significand=(magnitude&0x7fffffu)|0x800000u;
    q=int((significand+(1u<<(shift-1)))>>shift);
    if(bits>>31) q=-q;
  }
  return unsigned(q)&255u;
}
template<int N,int E>
__device__ __forceinline__ void store_quantized(int8_t* q,const float* inverse,U2 value) {
  const int tid=threadIdx.x,lane=tid&63;
  const int token=N*16+(lane>>4)*4+E;
  const float scale=inverse[token];
  unsigned word=0;
#pragma unroll
  for(int i=0;i<2;++i) {
    word|=quantize(__uint_as_float(value[i]<<16),scale)<<(i*16);
    word|=quantize(__uint_as_float(value[i]&0xffff0000u),scale)<<(i*16+8);
  }
  const int row=(tid>>7)*64+(lane&15)*4;
  *reinterpret_cast<unsigned*>(q+int64_t(token)*8192+row)=word;
}
template<int N>
__device__ __forceinline__ void store_quantized(int8_t* q,const float* inverse,const TokenPack& p) {
  store_quantized<N,0>(q,inverse,p.e0);store_quantized<N,1>(q,inverse,p.e1);
  store_quantized<N,2>(q,inverse,p.e2);store_quantized<N,3>(q,inverse,p.e3);
}

}

namespace wo_a_int8_mc8_c500 {
using namespace wo_a_bf16_mc8_tail_c500;
// Reuse the exact BF16 merge/amax/quant helpers; this kernel has no RoPE path.
using wo_a_int8_mc8_common_c500::TokenPack;
using wo_a_int8_mc8_common_c500::pack_output;
using wo_a_int8_mc8_common_c500::publish_amax;
using wo_a_int8_mc8_common_c500::store_quantized;

// Frozen native 3c0458bf T32 panel: W2xX0 eight-MMA LDS overlap and W0/X0
// capture overlap. Only the redundant fixed-T32 template parameter is removed.
template <bool Refill, bool Windowed, bool AsyncLoad = false>
__device__ __forceinline__ void quant_panel(
    __nv_bfloat16* shared, const __nv_bfloat16* x,
    const __nv_bfloat16* weights, int p, int64_t st,
    Fragment& w0, Fragment& x0, InputRaw& raw, Accum& a) {
  WeightRaw next = {};
  const Fragment w1 = capture<true,1>(shared);
  if constexpr (Windowed) window_ready<8>(); // Current X1 register prefix complete.
  publish_input<1>(shared,raw.p2,raw.p3);
  if constexpr (Refill) next.p0 = weight_register<0,AsyncLoad>(weights,p+1);
  consume(w0,x0,a.m0n0);
  if constexpr (Refill) next.p1 = weight_register<1,AsyncLoad>(weights,p+1);
  if constexpr (Windowed) window_ready<4>(); // Current W2 before this publication CTA.
  shared_boundary();
  const Fragment x1 = capture<false,1>(shared);
  consume(w0,x1,a.m0n1);
  if constexpr (Refill) next.p2 = weight_register<2,AsyncLoad>(weights,p+1);
  const Fragment w2 = capture<true,2>(shared);
  consume(w1,x0,a.m1n0);
  if constexpr (Refill) next.p3 = weight_register<3,AsyncLoad>(weights,p+1);
  consume(w1,x1,a.m1n1);
  if constexpr (Refill) {
    if constexpr (Windowed) issue_boundary(); // Next W0 four requests precede X0.
    raw.p0 = input_register<0,Windowed,AsyncLoad>(x,p+1,st);
    raw.p1 = input_register<1,Windowed,AsyncLoad>(x,p+1,st);
    if constexpr (Windowed) issue_boundary();
  }
  shared_boundary(); // Old W1/W2 and X0/X1 LDS have completed across waves.
  if constexpr (Refill) weight_native<1>(shared,weights,p+1);
  if constexpr (Refill && Windowed) issue_boundary();
  publish_input<2>(shared,raw.p4,raw.p5);
  if constexpr (Windowed) window_ready<Refill ? 10 : 0>(); // Old W3; next W0/X0/W1 may fly.
  shared_boundary();
  const Fragment x2 = capture<false,2>(shared);
  const Fragment w3 = capture<true,3>(shared);
  consume(w0,x2,a.m0n2);
  consume(w1,x2,a.m1n2);
  if constexpr (Refill) {
    raw.p2 = input_register<2,Windowed,AsyncLoad>(x,p+1,st);
    raw.p3 = input_register<3,Windowed,AsyncLoad>(x,p+1,st);
    if constexpr (Windowed) issue_boundary();
  }
  // W2/X0 are already captured; consume them while old W3 LDS is in flight.
  consume(w2,x0,a.m2n0);
  // Compiler ordering only: bind this one F4, not all accumulators.
  // Hardware LDS completion still uses the following BSM0/CTA.
  asm volatile("" : "+r"(a.m2n0) : : "memory");
  shared_boundary(); // Old W2/W3 and X2 are captured before slot reuse.
  if constexpr (Refill) weight_native<2>(shared,weights,p+1);
  if constexpr (Refill && Windowed) issue_boundary();
  publish_input<3>(shared,raw.p6,raw.p7);
  consume(w2,x1,a.m2n1);
  consume(w2,x2,a.m2n2);
  shared_boundary();
  const Fragment x3 = capture<false,3>(shared);
  consume(w0,x3,a.m0n3);
  consume(w1,x3,a.m1n3);
  consume(w2,x3,a.m2n3);
  shared_boundary(); // W3 readers complete before next W3 can be issued.
  if constexpr (Refill) weight_native<3>(shared,weights,p+1);
  if constexpr (Refill) {
    // Keep MC8's early W0 register prefetch. Old X0/X1 captures and all
    // later zero STS were released by the full BSM0/CTA preceding W3 refill.
    // Publish/capture next W0 now; current W3 still consumes register X0/X1.
    window_ready<16>();
    publish_weight0(shared,next);
    shared_boundary();
    w0 = capture<true,0>(shared);
    // Current W3 and X0 are already captured register operands. Finish their
    // eight MMA while next W0 LDS is in flight, before its release barrier.
    consume(w3,x0,a.m3n0);
    shared_boundary(); // All waves release W0 before X aliases it.
    window_ready<14>();
    publish_input<0>(shared,raw.p0,raw.p1);
    window_ready<10>();
    shared_boundary(); // Next X0/W1 publication precedes cross-wave reads.
  }
  if constexpr (!Refill) consume(w3,x0,a.m3n0); // Drain uses old X0 once.
  if constexpr (Refill) x0 = capture<false,0>(shared);
  consume(w3,x1,a.m3n1); // LDS next X0 can overlap this independent group.
  consume(w3,x2,a.m3n2);
  consume(w3,x3,a.m3n3);
}

__global__ __launch_bounds__(256) void kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weights,
    int8_t* __restrict__ q,float* __restrict__ scales,float* __restrict__ maxima,
    int64_t st,int64_t sg) {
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
        if(tile==0) scales[token]=__fdiv_rn(m,127.0f);
      }
    }
    shared_boundary();
    if(even) {
      auto* out=q+group*1024+first_row;
      store_quantized<0>(out,partial,n0);store_quantized<1>(out,partial,n1);
    }
  }
}
} // namespace wo_a_int8_mc8_c500
#endif
