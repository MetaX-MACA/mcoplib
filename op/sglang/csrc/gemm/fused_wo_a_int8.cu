// MACA inverse RoPE + grouped BF16 WO-A + INT8 through one public entry.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/all.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <tuple>

#if defined(__MACACC__)
#include <cooperative_groups.h>
#include "fused_wo_a_int8_small.cuh"
#include "fused_wo_a_int8_native_small.cuh"
#include "fused_wo_a_int8_native_mid.cuh"
#include "fused_wo_a_int8_mc8.cuh"
#include "fused_wo_a_int8_mc8_tail.cuh"
#include "fused_wo_a_int8_native_t8.cuh"
#include "wo_a_bf16_rowmajor.cuh"
#include "wo_a_per_token_quant_int8.cuh"
#include "wo_a_invrope_inplace.cuh"
#endif

namespace {

std::tuple<at::Tensor, at::Tensor> fused_wo_a_bf16_int8_cuda(
    const at::Tensor& x, const at::Tensor& weight) {
#if !defined(__MACACC__)
  TORCH_CHECK(false, "fused WO-A INT8 requires a MACA build");
  return {};
#else
  TORCH_CHECK(x.is_cuda() && weight.device() == x.device(),
              "x and weight must be on the same CUDA/MACA device");
  TORCH_CHECK(x.dim() == 3 && x.size(0) >= 1 && x.size(0) <= 32 && x.size(1) == 8 && x.size(2) == 4096,
              "expected x [T,8,4096], 1<=T<=32");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
              "x and weight must be BF16");
  TORCH_CHECK(weight.dim() == 3 && weight.size(0) == 8 && weight.size(1) == 1024
                  && weight.size(2) == 4096 && weight.is_contiguous(),
              "expected contiguous weight [8,1024,4096]");
  TORCH_CHECK(x.stride(2) == 1 && x.stride(1) >= 4096 && x.stride(0) > 0
                  && (x.size(0) == 1 || x.stride(0) >= 7 * x.stride(1) + 4096),
              "x requires stride_d=1 and non-overlapping positive token/group strides");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0
                  && (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15) == 0
                  && (x.stride(0) & 7) == 0 && (x.stride(1) & 7) == 0,
              "fused WO-A INT8 requires 16-byte aligned x/weight and BF16 strides divisible by 8");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getDeviceProperties(x.get_device());
  TORCH_CHECK(properties->cooperativeLaunch, "device must support cooperative launch");
  const int tokens=x.size(0);
  const bool use_mc8=tokens>=25;
  const bool use_native_half=tokens>=2 && tokens<=16;
  const int blocks=use_mc8?64:use_native_half?((tokens==2 || tokens==5)?88:104)
      :tokens==1?wo_a_bf16_baseline_c500::kGemvBlocks:wo_a_bf16_baseline_c500::kBlocks;
  auto q=at::empty({tokens,8192},x.options().dtype(at::kChar));
  auto scales=at::empty({tokens,1},x.options().dtype(at::kFloat));
  auto maxima=at::empty({use_mc8?64*32:(blocks+1)*tokens},x.options().dtype(at::kFloat));
  if (use_mc8 && tokens!=32) {
    wo_a_int8_mc8_tail_c500::launch(x,weight,q,scales,maxima,*properties);
  } else if (use_mc8) {
    const void* function=reinterpret_cast<const void*>(wo_a_int8_mc8_c500::kernel);
    int active=0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,function,256,0));
    TORCH_CHECK(active>0 && int64_t(active)*properties->multiProcessorCount>=64,
                "fused WO-A INT8: cooperative grid exceeds residency capacity");
    const auto* xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const auto* wp=reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
    int8_t* qp=q.data_ptr<int8_t>();float* sp=scales.data_ptr<float>();
    float* mp=maxima.data_ptr<float>();int64_t st=x.stride(0),sg=x.stride(1);
    void* args[]={&xp,&wp,&qp,&sp,&mp,&st,&sg};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(function,dim3(1,8,8),dim3(256),args,0,
        at::cuda::getCurrentCUDAStream(x.get_device())));
  } else if (tokens==8) {
    wo_a_int8_native_t8_c500::launch_native_quant(x,weight,q,scales,maxima,*properties);
  } else if (use_native_half) {
    // T2 reuses the capacity-8 Parts1 family; T9..16 has two X vectors.
    if(tokens>=9)wo_a_int8_native_mid_c500::launch_native_quant(x,weight,q,scales,maxima,*properties);
    else if(tokens==2 || tokens==5)wo_a_int8_native_small_c500::launch_native_quant<1>(x,weight,q,scales,maxima,*properties);
    else wo_a_int8_native_small_c500::launch_native_quant<4>(x,weight,q,scales,maxima,*properties);
  } else if (tokens==1) {
    wo_a_int8_c500::launch_quant<1>(x,weight,q,scales,maxima,*properties);
  } else {
    // Remaining valid tokens are17..24, using the retained four-part R96 core.
    wo_a_int8_c500::launch_quant<32,4>(x,weight,q,scales,maxima,*properties);
  }
  return {q, scales};
#endif
}

// Internal ordinary GEMM stage for the independent CUDA INT8 path.
at::Tensor wo_a_bf16_rowmajor_cuda(const at::Tensor& x,const at::Tensor& weight) {
#if !defined(__MACACC__)
  TORCH_CHECK(false,"row-major BF16 WO-A requires a MACA build");
  return {};
#else
  TORCH_CHECK(x.is_cuda() && weight.device() == x.device(),
              "x and weight must be on the same CUDA/MACA device");
  TORCH_CHECK(x.dim() == 3 && (x.size(0)>=1 && x.size(0)<=32) && x.size(1) == 8 && x.size(2) == 4096,
              "expected x [T,8,4096], 1<=T<=32");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
              "x and weight must be BF16");
  TORCH_CHECK(weight.dim() == 3 && weight.size(0) == 8 && weight.size(1) == 1024
                  && weight.size(2) == 4096 && weight.is_contiguous(),
              "expected contiguous weight [8,1024,4096]");
  TORCH_CHECK(x.stride(2) == 1 && x.stride(1) >= 4096 && x.stride(0) > 0
                  && (x.size(0) == 1 || x.stride(0) >= 7 * x.stride(1) + 4096),
              "x requires stride_d=1 and non-overlapping positive token/group strides");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0
                  && (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15) == 0
                  && (x.stride(0) & 7) == 0 && (x.stride(1) & 7) == 0,
              "row-major BF16 WO-A requires 16-byte aligned x/weight and BF16 strides divisible by 8");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y=at::empty({x.size(0),8192},x.options());
  wo_a_bf16_rowmajor_c500::launch(x,weight,y);
  return y;
#endif
}

// Standalone CUDA/MACA quantizer; ordinary launch, one CTA per complete token.
std::tuple<at::Tensor, at::Tensor> wo_a_per_token_quant_int8_cuda(
    const at::Tensor& x) {
#if !defined(__MACACC__)
  TORCH_CHECK(false, "WO-A INT8 quantization requires a MACA build");
  return {};
#else
  TORCH_CHECK(x.is_cuda(), "WO-A INT8 quantization requires a CUDA/MACA tensor");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16,
              "WO-A INT8 quantization requires BF16 input");
  TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 32 && x.size(1) == 8192,
              "expected BF16 x [T,8192], 1<=T<=32");
  TORCH_CHECK(x.is_contiguous() && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0,
              "WO-A INT8 quantization requires contiguous, 16-byte aligned input");
  const c10::cuda::CUDAGuard guard(x.device());
  auto q = at::empty({x.size(0), 8192}, x.options().dtype(at::kChar));
  auto scales = at::empty({x.size(0), 1}, x.options().dtype(at::kFloat));
  wo_a_quant_int8_c500::kernel<<<x.size(0), wo_a_quant_int8_c500::kThreads, 0,
      at::cuda::getCurrentCUDAStream(x.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      q.data_ptr<int8_t>(), scales.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, scales};
#endif
}

} // namespace

std::tuple<at::Tensor, at::Tensor> fused_invrope_wo_a_bf16_int8_cuda(
    const at::Tensor& x, const at::Tensor& weight,
    const at::Tensor& freqs_real, const at::Tensor& positions) {
#if !defined(__MACACC__)
  TORCH_CHECK(false, "inverse RoPE WO-A INT8 requires a MACA build");
  return {};
#else
  TORCH_CHECK(x.is_cuda() && weight.device() == x.device()
                  && freqs_real.device() == x.device() && positions.device() == x.device(),
              "all inputs must be on the same CUDA/MACA device");
  TORCH_CHECK(x.dim() == 3 && x.size(0) >= 1 && x.size(0) <= 32
                  && x.size(1) == 8 && x.size(2) == 4096,
              "expected x [T,8,4096], 1<=T<=32");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
              "x and weight must be BF16");
  TORCH_CHECK(weight.dim() == 3 && weight.size(0) == 8 && weight.size(1) == 1024
                  && weight.size(2) == 4096 && weight.is_contiguous(),
              "expected contiguous weight [8,1024,4096]");
  TORCH_CHECK(x.stride(2) == 1 && x.stride(1) >= 4096 && x.stride(0) > 0
                  && (x.size(0) == 1 || x.stride(0) >= 7 * x.stride(1) + 4096),
              "x requires stride_d=1 and non-overlapping positive token/group strides");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0
                  && (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15) == 0
                  && (x.stride(0) & 7) == 0 && (x.stride(1) & 7) == 0,
              "WO-A requires 16-byte aligned x/weight and BF16 strides divisible by 8");
  TORCH_CHECK(freqs_real.scalar_type() == at::kFloat && freqs_real.dim() == 2
                  && freqs_real.size(0) > 0 && freqs_real.size(1) == 64
                  && freqs_real.is_contiguous(),
              "expected contiguous FP32 freqs_real [max_positions,64]");
  TORCH_CHECK(positions.scalar_type() == at::kLong && positions.dim() == 1
                  && positions.size(0) == x.size(0) && positions.is_contiguous(),
              "expected contiguous INT64 positions [T]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getDeviceProperties(x.get_device());
  // Validate read-only inputs before mutating x. Address spans conservatively
  // include strided padding; no device-value scan or synchronization is needed.
  const auto x_begin = reinterpret_cast<uintptr_t>(x.data_ptr());
  const auto x_end = x_begin + ((x.size(0) - 1) * x.stride(0)
      + 7 * x.stride(1) + 4096) * sizeof(at::BFloat16);
  for (const at::Tensor* other : {&weight, &freqs_real, &positions}) {
    const auto begin = reinterpret_cast<uintptr_t>(other->data_ptr());
    const auto end = begin + other->numel() * other->element_size();
    TORCH_CHECK(x_end <= begin || end <= x_begin,
                "in-place inverse RoPE requires x storage span disjoint from weight/freqs_real/positions");
  }
  const int64_t tokens = x.size(0);
  if (tokens == 1) {
    auto q = at::empty({1, 8192}, x.options().dtype(at::kChar));
    auto scales = at::empty({1, 1}, x.options().dtype(at::kFloat));
    auto maxima = at::empty({wo_a_bf16_baseline_c500::kGemvBlocks + 1},
        x.options().dtype(at::kFloat));
    wo_a_int8_c500::launch_invrope_t1_quant(
        x, weight, freqs_real, positions, q, scales, maxima, *properties);
    return {q, scales};
  }
  if (tokens >= 2 && tokens <= 8) {
    const int blocks = (tokens == 2 || tokens == 5) ? 88 : 104;
    auto q = at::empty({tokens, 8192}, x.options().dtype(at::kChar));
    auto scales = at::empty({tokens, 1}, x.options().dtype(at::kFloat));
    auto maxima = at::empty({(blocks + 1) * tokens}, x.options().dtype(at::kFloat));
    if (tokens == 8)
      wo_a_int8_native_t8_c500::launch_invrope_quant(
          x, weight, freqs_real, positions, q, scales, maxima, *properties);
    else if (tokens == 2 || tokens == 5)
      wo_a_int8_native_small_c500::launch_invrope_quant<1>(
          x, weight, freqs_real, positions, q, scales, maxima, *properties);
    else
      wo_a_int8_native_small_c500::launch_invrope_quant<4>(
          x, weight, freqs_real, positions, q, scales, maxima, *properties);
    return {q, scales};
  }
  if (tokens >= 9 && tokens <= 16) {
    // Ordinary RoPE+GEMM keeps its BF16 output and independent CUDA Quant v2.
    // Rotation is consumed internally: no x writeback or RoPE temporary.
    auto y = at::empty({tokens, 8192}, x.options());
    wo_a_bf16_mid_c500::launch_invrope(x, weight, freqs_real, positions, y);
    return wo_a_per_token_quant_int8_cuda(y);
  }
  wo_a_invrope_inplace_c500::kernel<<<tokens * 16, wo_a_invrope_inplace_c500::kThreads, 0,
      at::cuda::getCurrentCUDAStream(x.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      freqs_real.data_ptr<float>(), positions.data_ptr<int64_t>(), x.stride(0), x.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // Contiguous ranges selected from the full T1..32 CUDA Quant v2 comparison.
  if ((tokens >= 1 && tokens <= 8) || (tokens >= 17 && tokens <= 24))
    return fused_wo_a_bf16_int8_cuda(x, weight);
  auto y = wo_a_bf16_rowmajor_cuda(x, weight);
  return wo_a_per_token_quant_int8_cuda(y);
#endif
}
