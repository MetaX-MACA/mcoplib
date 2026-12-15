// C500 production copy of the verified independent GEMM family.
#if defined(__MACACC__)
// Small-T native half-bank diagnostic: runtime input guard; MC2m/4m math retained.
// Independent experiment only; production dispatch is unchanged.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace wo_a_bf16_native_small_c500 {

constexpr int kGroups = 8;
constexpr int kRank = 1024;
constexpr int kDim = 4096;
// Candidate geometry: R80/K256/320 threads; T1/T2 use baseline kernels in the bridge.
// Ordinary launch has no global residency limit. This is not an optimized
// replacement for the matching mcBLAS family; first measure the core gap.
constexpr int kRows = 80;
constexpr int kK = 256;
constexpr int kThreads = 320;
constexpr int kGemvBlocks = 128;
constexpr int kTilesPerGroup = (kRank + kRows - 1) / kRows;
constexpr int kBlocks = kGroups * kTilesPerGroup;

// Raw BF16 bits, using the same builtin operand ABI as the existing generated
// BF16 attention kernels. These vectors never convert BF16 values to FP16.
using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Word4 = uint32_t __attribute__((ext_vector_type(4)));

template <int Tokens, int Parts>
__device__ __forceinline__ int weight_offset(int row, int column) {
  // Five 16-row wave tiles; rotate each row's 8-element K packs by its
  // fragment lane. This is a bijective extension of the 4m XOR layout.
  constexpr int Waves=Parts==1?6:5;
  constexpr int Rows=Waves*16;
  const int physical_row=(row%Waves)*16+row/Waves;
  return (column/128)*Rows*128+physical_row*128
      +((column&127)^(((row/Waves)&7)*8));
}

template <int Tokens, int Parts>
__device__ __forceinline__ int input_offset(int token, int column) {
  return token * kK + (column ^ ((token & 7) * 8));
}

__device__ __forceinline__ Word4 load_weight_pack(
    const __nv_bfloat16* weight, int group, int first_row,
    int row, int base, int column) {
  Word4 value = {};
  if (first_row + row < kRank) {
    const auto* src = weight + (int64_t(group) * kRank + first_row + row) * kDim + base + column;
    value = *reinterpret_cast<const Word4*>(src);
  }
  return value;
}

// Prefetch already-rotated raw BF16 without changing the source layout.
__device__ __forceinline__ Word4 load_input_pack(
    const __nv_bfloat16* x, int tokens, int group, int base, int pack,
    int64_t stride_t, int64_t stride_g) {
  const int token = pack / (kK / 8);
  const int column = (pack % (kK / 8)) * 8;
  Word4 value = {};
  if (token < tokens) {
    const auto* src = x + int64_t(token) * stride_t + int64_t(group) * stride_g + base + column;
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
      value = *reinterpret_cast<const Word4*>(src);
    } else {
#pragma unroll
      for (int pair = 0; pair < 4; ++pair)
        value[pair] = uint32_t(__bfloat16_as_ushort(src[2 * pair]))
            | (uint32_t(__bfloat16_as_ushort(src[2 * pair + 1])) << 16);
    }
  }
  return value;
}

// Native W destinations are contiguous 16-byte packs within each K128 bank.
// Source ownership inverts the existing row/XOR swizzle. Invalid R outputs
// duplicate the last valid global row so every wave issues all four requests.
template<int Bank,int Rows,int Threads>
__device__ __forceinline__ void native_weight_half(__nv_bfloat16* sw,
    const __nv_bfloat16* weights,int group,int first_row,int panel) {
#pragma unroll
  for(int i=0;i<4;++i) {
    const int pack=threadIdx.x+i*Threads;
    const int physical_row=pack/16;
    const int row=(physical_row%16)*(Rows/16)+physical_row/16;
    const int col=(pack%16)*8 ^ (((row/(Rows/16))&7)*8);
    const int global_row=first_row+row<kRank?first_row+row:kRank-1;
    auto* dst=reinterpret_cast<Word4*>(sw+Bank*Rows*128)+pack;
    auto* source=reinterpret_cast<Word4*>(const_cast<__nv_bfloat16*>(weights)
        +(int64_t(group)*kRank+global_row)*kDim+panel*kK+Bank*128+col);
    __builtin_mxc_ldg_b128_bsm_predicator(dst,source,0,true,true,false,true,1,1,MACA_ICMP_EQ);
  }
}
__device__ __forceinline__ void issue_boundary(){asm volatile("" ::: "memory");}
template<int N> __device__ __forceinline__ void global_window(){
  issue_boundary();__builtin_mxc_arrive(64+N);issue_boundary();
}
__device__ __forceinline__ void shared_release(){
  __builtin_mxc_arrive(4096);__builtin_mxc_barrier_inst();
}
__device__ __forceinline__ Word4 input_async(const __nv_bfloat16* x,
    int group,int panel,int64_t st,int64_t sg,int tokens) {
  Word4 value={};
  if(threadIdx.x<uint32_t(tokens)*32){
    const int token=threadIdx.x/32,col=(threadIdx.x%32)*8;
    auto raw=__builtin_mxc_ldg_b128(const_cast<__nv_bfloat16*>(x)
        +int64_t(token)*st+int64_t(group)*sg+panel*kK+col,
        0,-1,true,true,false,true);
    value=Word4{raw[0],raw[1],raw[2],raw[3]};
  }
  return value;
}
template <int Tokens, int Parts = 1, bool VectorLds = false>
__global__ __launch_bounds__(Tokens == 1 ? 512 : (Parts==1?384:kThreads)) void kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int tokens,
    int64_t stride_t,
    int64_t stride_g,
    int64_t stride_y_t,
    int64_t stride_y_g) {
  static_assert(Tokens == 1 || Tokens == 8 || Tokens == 16 || Tokens == 32);
  static_assert(Parts == 1 || Parts == 2 || Parts == 4);
  static_assert(Tokens != 1 || Parts == 1);
  constexpr int kRows = Tokens == 1 ? 64 : (Parts==1?96:wo_a_bf16_native_small_c500::kRows);
  constexpr int kK = Tokens == 1 ? 128 : wo_a_bf16_native_small_c500::kK;
  constexpr int kThreads = Tokens == 1 ? 512 : (Parts==1?384:wo_a_bf16_native_small_c500::kThreads);
  constexpr int kTilesPerGroup = (kRank + kRows - 1) / kRows;
  constexpr int kNTiles = Tokens <= 16 ? 1 : Tokens / 16;
  constexpr int kGemvRows = Tokens == 1 ? kRows / (kThreads / 64) : 1;
  constexpr int kStageBytes = Tokens == 1 ? kDim * sizeof(__nv_bfloat16)
                                        : (kRows + Tokens) * kK * sizeof(__nv_bfloat16);
  __shared__ __align__(32) unsigned char storage[kStageBytes];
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
  float even[kGemvRows] = {};
  float odd[kGemvRows] = {};

  if constexpr (Tokens == 1) {
    // Native T=1 loads weights directly into registers. Input is shared
    // once per CTA, avoiding shared weight staging and K-loop barriers.
    // Keep the original descending panels, independent even/odd FMA chains,
    // and the input BF16 bits.
    const auto* input = x + int64_t(group) * stride_g;
    const auto* weights = weight + (int64_t(group) * kRank + first_row) * kDim;
    const bool packed_weight = (reinterpret_cast<uintptr_t>(weight) & 3) == 0;
    // Publish each input value once per CTA, then reuse its BF16 bits
    // across all eight GEMV waves. No CTA barrier is needed inside K.
    static_assert(kThreads * 8 == kDim);
    auto* shared_input = reinterpret_cast<__nv_bfloat16*>(storage);
    const int input_column = tid * 8;
    const auto* src = input + input_column;
    Word4 input_pack = {};
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
      input_pack = *reinterpret_cast<const Word4*>(src);
    } else {
#pragma unroll
      for (int pair = 0; pair < 4; ++pair)
        input_pack[pair] = uint32_t(__bfloat16_as_ushort(src[2 * pair]))
            | (uint32_t(__bfloat16_as_ushort(src[2 * pair + 1])) << 16);
    }
    *reinterpret_cast<Word4*>(shared_input + input_column) = input_pack;
    __syncthreads();
    for (int stage = 0; stage < kDim / kK; ++stage) {
      const int column = kDim - (stage + 1) * kK + lane * 2;
      const uint32_t input_pair = *reinterpret_cast<const uint32_t*>(shared_input + column);
      const float x_even = __uint_as_float(input_pair << 16);
      const float x_odd = __uint_as_float(input_pair & 0xffff0000u);
#pragma unroll
      for (int r = 0; r < kGemvRows; ++r) {
        const auto* w = weights + (wave * kGemvRows + r) * kDim + column;
        float w_even, w_odd;
        if (packed_weight) {
          const uint32_t bits = *reinterpret_cast<const uint32_t*>(w);
          w_even = __uint_as_float(bits << 16);
          w_odd = __uint_as_float(bits & 0xffff0000u);
        } else {
          w_even = __bfloat162float(w[0]);
          w_odd = __bfloat162float(w[1]);
        }
        // Pack the two independent FP32 FMA chains without merging them.
        const Float2 sums = __builtin_mxc_pk_fma_f32(
            Float2{w_even, w_odd}, Float2{x_even, x_odd},
            Float2{even[r], odd[r]});
        even[r] = sums[0];
        odd[r] = sums[1];
      }
    }
  } else {
    auto* sw = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* sx = sw + kRows * kK;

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
  }

  // Direct BF16 diagnostic output in the reference GEMM output strides.
  if constexpr (Tokens == 1) {
    constexpr uint64_t mask = 0xffffffffffffffffull;
#pragma unroll
    for (int r = 0; r < kGemvRows; ++r) {
      float sum = even[r] + odd[r];
#pragma unroll
      for (int delta = 8; delta > 0; delta >>= 1)
        sum = sum + __shfl_down_sync_16(mask, sum, delta);
      const float p16 = __shfl_sync(mask, sum, 16, 64);
      const float p32 = __shfl_sync(mask, sum, 32, 64);
      const float p48 = __shfl_sync(mask, sum, 48, 64);
      // Original GEMV: group0 + ((group48 + group32) + group16).
      const float other = (p48 + p32) + p16;
      const float result = sum + other;
      if (lane == 0)
        y[int64_t(group) * stride_y_g + first_row + wave * kGemvRows + r] = __float2bfloat16_rn(result);
    }
  } else {
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int token = n * 16 + (lane >> 4) * 4 + e;
        const int row = (lane & 15) * (kRows/16) + wave;
        float result;
        if constexpr (Parts == 1) {
          result = accum[0][n][e];
        } else if constexpr (Parts == 4) {
          // MC first exchanges wave^128, then wave^64: (p0+p2)+(p1+p3).
          const float even_part = __fadd_rn(accum[0][n][e], accum[2][n][e]);
          const float odd_part = __fadd_rn(accum[1][n][e], accum[3][n][e]);
          result = __fadd_rn(even_part, odd_part);
        } else {
          result = __fadd_rn(accum[0][n][e], accum[1][n][e]);
        }
        if (token < tokens && first_row + row < kRank)
          y[int64_t(token) * stride_y_t + int64_t(group) * stride_y_g + first_row + row]
              = __float2bfloat16_rn(result);
      }
    }
  }
}

} // namespace wo_a_bf16_native_small_c500

#endif
