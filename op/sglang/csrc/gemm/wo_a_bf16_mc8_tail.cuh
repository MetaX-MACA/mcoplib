// C500 production copy of the verified independent GEMM family.
#if defined(__MACACC__)
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace wo_a_bf16_mc8_tail_c500 {
constexpr int kThreads = 256, kK = 256, kR = 128, kN = 64;
constexpr int kD = 4096, kRank = 1024, kGroups = 8, kTokens = 32;
constexpr int kPanels = kD / kK;
using U4 = __NATIVE_VECTOR__(4, unsigned);
using U2 = unsigned __attribute__((ext_vector_type(2)));
using B8 = short __attribute__((ext_vector_type(8)));
using B4 = short __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using F2 = float __attribute__((ext_vector_type(2)));

// Named raw banks avoid dynamically indexed local arrays. Each fragment bank
// is four LDS128 operands at K = part*32 + {0,64,128,192} + lane_group*8.
struct Fragment { B8 p0, p1, p2, p3; };
struct WeightRaw { U4 p0, p1, p2, p3; };
struct InputRaw { U4 p0, p1, p2, p3, p4, p5, p6, p7; };
struct Accum {
  F4 m0n0, m0n1, m0n2, m0n3;
  F4 m1n0, m1n1, m1n2, m1n3;
  F4 m2n0, m2n1, m2n2, m2n3;
  F4 m3n0, m3n1, m3n2, m3n3;
};

__device__ __forceinline__ void shared_boundary() {
  // Complete LDS/STS before a cross-wave publication or slot overwrite.
  __builtin_mxc_arrive(4096);
  __builtin_mxc_barrier_inst();
}
__device__ __forceinline__ void global_ready() {
  // First reconstruction deliberately uses GVM0. MC's positive FIFO windows
  // cannot be copied until this candidate's final issue order is available.
  __builtin_mxc_arrive(64);
}
// Zero device instructions: preserve the documented global issue prefix in
// C++. This is a compiler boundary, not a hardware completion primitive.
__device__ __forceinline__ void issue_boundary() {
  asm volatile("" ::: "memory");
}
template <int Remaining>
__device__ __forceinline__ void window_ready() {
  issue_boundary();
  __builtin_mxc_arrive(64 + Remaining);
  issue_boundary();
}
__device__ __forceinline__ int source_column() {
  const int tid = threadIdx.x;
  return ((tid & 31) ^ (tid >> 5)) * 8;
}

// C500 GEMM nt128x64_builtin.hpp: use the final async control to keep
// explicit partial GVM waits. The non-async SDK form adds completion waits.
// Only the native diagnostic fourth peer enables this policy.
template <int I, bool AsyncLoad = false>
__device__ __forceinline__ U4 weight_register(
    const __nv_bfloat16* weights, int panel) {
  // Reference r244..247: four rows separated by 32, row minor zero.
  const int row = 4 * (threadIdx.x >> 5) + I * 32;
  const auto* src = weights + row*kD + panel*kK + source_column();
  if constexpr (AsyncLoad)
    return __builtin_mxc_ldg_b128(const_cast<__nv_bfloat16*>(src),0,-1,true,true,false,true);
  return *reinterpret_cast<const U4*>(src);
}

template <int M>
__device__ __forceinline__ void weight_native(
    __nv_bfloat16* shared, const __nv_bfloat16* weights, int panel) {
  static_assert(M >= 1 && M <= 3);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int tid = threadIdx.x;
    const int row = 4 * (tid >> 5) + i * 32 + M;
    auto* dst = reinterpret_cast<U4*>(shared) + M*1024 + i*256 + tid;
    auto* src = reinterpret_cast<U4*>(const_cast<__nv_bfloat16*>(weights)
        + row*kD + panel*kK + source_column());
    // All W rows/packs are live. Reuse the previously validated typed per-lane
    // native-copy ABI/flags, with a true predicate; no guessed MD base ABI.
    __builtin_mxc_ldg_b128_bsm_predicator(
        dst, src, 0, true, true, false, true, 1, 1, MACA_ICMP_EQ);
  }
}

template <int I, bool Aligned = false, bool AsyncLoad = false, int Tokens = 32>
__device__ __forceinline__ U4 input_register(
    const __nv_bfloat16* x, int panel, int64_t st) {
  // MC stages 64 token rows. The T32 target's upper 32 rows are zero.
  if constexpr (I >= 4) return U4{};
  const int logical_token = (threadIdx.x >> 5) + I*8;
  // Keep all four X instructions active in every wave. The virtual tail
  // duplicates the last valid token; GEMM columns are independent and stores
  // are masked below. This does not inherit masked-request count assumptions.
  int token = logical_token;
  if constexpr (I*8+7 >= Tokens)
    token = logical_token < Tokens ? logical_token : Tokens-1;
  const auto* src = x + int64_t(token)*st + panel*kK + source_column();
  if constexpr (AsyncLoad) {
    static_assert(Aligned,"explicit LDG diagnostic requires aligned input");
    return __builtin_mxc_ldg_b128(const_cast<__nv_bfloat16*>(src),0,-1,true,true,false,true);
  }
  if constexpr (Aligned) return *reinterpret_cast<const U4*>(src);
  if ((reinterpret_cast<uintptr_t>(src) & 15) == 0)
    return *reinterpret_cast<const U4*>(src);
  U4 value = {};
#pragma unroll
  for (int j = 0; j < 4; ++j)
    value[j] = uint32_t(__bfloat16_as_ushort(src[2*j]))
        | (uint32_t(__bfloat16_as_ushort(src[2*j+1])) << 16);
  return value;
}

__device__ __forceinline__ void publish_weight0(
    __nv_bfloat16* shared, const WeightRaw& raw) {
  auto* dst = reinterpret_cast<U4*>(shared) + threadIdx.x;
  dst[0] = raw.p0; dst[256] = raw.p1;
  dst[512] = raw.p2; dst[768] = raw.p3;
}

template <int N>
__device__ __forceinline__ void publish_input(
    __nv_bfloat16* shared, U4 lo, U4 hi) {
  // Alternate two 8KiB halves of the first 16KiB. These alias W row minor0
  // only after all waves have captured that W fragment into registers.
  auto* dst = reinterpret_cast<U4*>(shared) + (N & 1)*512 + threadIdx.x;
  dst[0] = lo; dst[256] = hi;
}

template <bool Weight, int Tile>
__device__ __forceinline__ Fragment capture(const __nv_bfloat16* shared) {
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int part = (tid & 127) >> 4;
  // Reference r248..251 (W) and r252..255 (X), in BF16 element units.
  const int base = (lane & 15)*256
      + (Weight ? (tid >> 7)*4096 + Tile*8192 : (Tile & 1)*4096);
  return {
    *reinterpret_cast<const B8*>(shared + base + ((part     ) ^ (tid & 7))*8),
    *reinterpret_cast<const B8*>(shared + base + ((part +  8) ^ (tid & 7))*8),
    *reinterpret_cast<const B8*>(shared + base + ((part + 16) ^ (tid & 7))*8),
    *reinterpret_cast<const B8*>(shared + base + ((part + 24) ^ (tid & 7))*8)
  };
}

__device__ __forceinline__ F4 mma_pair(B8 x, B8 w, F4 acc) {
  const B4 x0 = __builtin_shufflevector(x,x,0,1,2,3);
  const B4 x1 = __builtin_shufflevector(x,x,4,5,6,7);
  const B4 w0 = __builtin_shufflevector(w,w,0,1,2,3);
  const B4 w1 = __builtin_shufflevector(w,w,4,5,6,7);
  acc = __builtin_mxc_mma_16x16x16bf16(x0,w0,acc);
  return __builtin_mxc_mma_16x16x16bf16(x1,w1,acc);
}
__device__ __forceinline__ void consume(const Fragment& w, const Fragment& x, F4& acc) {
  acc = mma_pair(x.p0,w.p0,acc);
  acc = mma_pair(x.p1,w.p1,acc);
  acc = mma_pair(x.p2,w.p2,acc);
  acc = mma_pair(x.p3,w.p3,acc);
}

// One panel follows the reference's expanding 4x4 fragment frontier:
// W0/X0 -> X1 -> W1 -> X2 -> W2 -> X3 -> W3.
// The next panel reuses W1/2/3 only after those old operands are captured.
// Steady and final drain are compile-time distinct; drain issues no new LDG.
template <bool Refill, bool Windowed, bool AsyncLoad = false, int Tokens = 32>
__device__ __forceinline__ void panel(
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
    raw.p0 = input_register<0,Windowed,AsyncLoad,Tokens>(x,p+1,st);
    raw.p1 = input_register<1,Windowed,AsyncLoad,Tokens>(x,p+1,st);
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
    raw.p2 = input_register<2,Windowed,AsyncLoad,Tokens>(x,p+1,st);
    raw.p3 = input_register<3,Windowed,AsyncLoad,Tokens>(x,p+1,st);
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

template <int M, int N>
__device__ __forceinline__ void publish_partial(float* shared, F4 value) {
  const int tid = threadIdx.x;
  if ((tid >> 6) & 1) {
    const int index = ((M*2+N)*128 + (tid >> 7)*64 + (tid & 63))*4;
    *reinterpret_cast<F4*>(shared+index) = value;
  }
}

template <bool PackedMerge, int M, int N>
__device__ __forceinline__ F4 merge_partial(const float* shared, F4 own) {
  const int tid = threadIdx.x;
  const int index = ((M*2+N)*128 + (tid >> 7)*64 + (tid & 63))*4;
  const F4 other = *reinterpret_cast<const F4*>(shared+index);
  if constexpr (PackedMerge) {
    // MC uses packed FMA(1) for this two-way FP32 partial sum. Multiplication
    // by one is exact; the sum still has a single FP32 rounding boundary.
    // Keep the explicit RN version as a co-built control until final ISA and
    // same-artifact correctness/timings qualify this optional epilogue.
    const F2 lo = __builtin_mxc_pk_fma_f32(
        F2{own[0],own[1]},F2{1.0f,1.0f},F2{other[0],other[1]});
    const F2 hi = __builtin_mxc_pk_fma_f32(
        F2{own[2],own[3]},F2{1.0f,1.0f},F2{other[2],other[3]});
    return {lo[0],lo[1],hi[0],hi[1]};
  } else {
    return {__fadd_rn(own[0],other[0]),__fadd_rn(own[1],other[1]),
            __fadd_rn(own[2],other[2]),__fadd_rn(own[3],other[3])};
  }
}

template <bool PackedMerge, int N, int Tokens = 32>
__device__ __forceinline__ void store_output(
    const float* shared, __nv_bfloat16* out, int64_t yt,
    const F4& a0, const F4& a1, const F4& a2, const F4& a3) {
  const F4 c0 = merge_partial<PackedMerge,0,N>(shared,a0);
  const F4 c1 = merge_partial<PackedMerge,1,N>(shared,a1);
  const F4 c2 = merge_partial<PackedMerge,2,N>(shared,a2);
  const F4 c3 = merge_partial<PackedMerge,3,N>(shared,a3);
  const int tid = threadIdx.x, lane = tid & 63;
  const int row = (tid >> 7)*64 + (lane & 15)*4;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int token = N*16 + (lane >> 4)*4 + e;
    const uint32_t b0=__bfloat16_as_ushort(__float2bfloat16_rn(c0[e]));
    const uint32_t b1=__bfloat16_as_ushort(__float2bfloat16_rn(c1[e]));
    const uint32_t b2=__bfloat16_as_ushort(__float2bfloat16_rn(c2[e]));
    const uint32_t b3=__bfloat16_as_ushort(__float2bfloat16_rn(c3[e]));
    if constexpr (Tokens == 32) {
      *reinterpret_cast<U2*>(out+int64_t(token)*yt+row) = U2{b0|(b1<<16),b2|(b3<<16)};
    } else if (token < Tokens) {
      *reinterpret_cast<U2*>(out+int64_t(token)*yt+row) = U2{b0|(b1<<16),b2|(b3<<16)};
    }
  }
}

template <bool PackedMerge, bool Windowed, bool AsyncLoad = false, int Tokens = 32>
__global__ __launch_bounds__(kThreads) void kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weights, __nv_bfloat16* __restrict__ out,
    int64_t st, int64_t sg, int64_t yt, int64_t yg) {
  static_assert(Tokens >= 25 && Tokens <= 32 && Windowed && AsyncLoad);
  static_assert(!AsyncLoad || (PackedMerge && Windowed));
  // Full W panel is 64KiB. X aliases its first 16KiB after the W0 LDS.
  // There is no second full panel or extra X shared allocation.
  __shared__ __align__(32) __nv_bfloat16 shared[kR*kK];
  const int group=blockIdx.z, first_row=blockIdx.y*kR;
  x += int64_t(group)*sg;
  weights += (int64_t(group)*kRank+first_row)*kD;
  out += int64_t(group)*yg+first_row;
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
    raw = InputRaw{input_register<0,false,false,Tokens>(x,0,st),input_register<1,false,false,Tokens>(x,0,st),
                   input_register<2,false,false,Tokens>(x,0,st),input_register<3,false,false,Tokens>(x,0,st),
                   input_register<4,false,false,Tokens>(x,0,st),input_register<5,false,false,Tokens>(x,0,st),
                   input_register<6,false,false,Tokens>(x,0,st),input_register<7,false,false,Tokens>(x,0,st)};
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
  if (((threadIdx.x >> 6) & 1) == 0) {
    store_output<PackedMerge,0,Tokens>(partial,out,yt,a.m0n0,a.m1n0,a.m2n0,a.m3n0);
    store_output<PackedMerge,1,Tokens>(partial,out,yt,a.m0n1,a.m1n1,a.m2n1,a.m3n1);
  }
}
} // namespace wo_a_bf16_mc8_tail_c500

#endif
