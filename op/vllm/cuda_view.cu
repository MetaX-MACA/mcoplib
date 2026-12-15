#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/version.h>

#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"

#include <cuda_runtime.h>

#include <array>
#include <mutex>
#include <optional>
#include <vector>

namespace {

// torch's stable from_blob() cannot attach a keep-alive deleter here: that
// overload only exists from 2.11 on, and this extension also runs on 2.10.
// Each UVA view therefore pins its backing host buffer for the lifetime of the
// process. Callers mount weights/buffers that live as long as the model, so
// this matches the lifetime the deleter used to express.
std::mutex g_view_keepalive_mutex;
std::vector<torch::stable::Tensor> g_view_keepalive;

void keep_alive(const torch::stable::Tensor& tensor) {
  std::lock_guard<std::mutex> lock(g_view_keepalive_mutex);
  g_view_keepalive.push_back(tensor);
}

bool is_pinned(const torch::stable::Tensor& cpu_tensor) {
  std::array<StableIValue, 2> stack{torch::stable::detail::from(cpu_tensor),
                                    torch::stable::detail::from(std::nullopt)};
  TORCH_ERROR_CODE_CHECK(torch_call_dispatcher("aten::is_pinned", "",
                                               stack.data(),
                                               TORCH_ABI_VERSION));
  return torch::stable::detail::to<bool>(stack[0]);
}

}  // namespace

// This function assumes that `cpu_tensor` is a CPU tensor, and that UVA
// (Unified Virtual Addressing) is enabled.
torch::stable::Tensor get_cuda_view_from_cpu_tensor(
    torch::stable::Tensor& cpu_tensor) {
  DEBUG_TRACE_PARAMS(cpu_tensor);
  DEBUG_DUMP_PARAMS(cpu_tensor);
  STD_TORCH_CHECK(cpu_tensor.device().is_cpu(), "Input tensor must be on CPU");

  const auto dtype = cpu_tensor.scalar_type();
  const torch::stable::Device cuda_dev(torch::headeronly::DeviceType::CUDA);

  if (cpu_tensor.numel() == 0) {
    return torch::stable::empty(cpu_tensor.sizes(), dtype,
                                torch::headeronly::Layout::Strided, cuda_dev);
  }

  if (is_pinned(cpu_tensor)) {
    // Already pinned: hand out its device alias directly.
    void* host_ptr = cpu_tensor.mutable_data_ptr();
    void* device_ptr = nullptr;
    cudaError_t const err = cudaHostGetDevicePointer(&device_ptr, host_ptr, 0);
    STD_TORCH_CHECK(err == cudaSuccess, "cudaHostGetDevicePointer failed: ",
                    cudaGetErrorString(err));

    keep_alive(cpu_tensor);
    return torch::stable::from_blob(device_ptr, cpu_tensor.sizes(),
                                    cpu_tensor.strides(), cuda_dev, dtype);
  }

  // Pageable input: stage it in pinned, UVA-mapped host memory owned by torch
  // so the registry entry alone keeps the allocation alive.
  auto const contiguous_cpu = torch::stable::contiguous(cpu_tensor);
  int64_t const nbytes =
      contiguous_cpu.numel() * contiguous_cpu.element_size();

  torch::stable::Tensor pinned = torch::stable::empty(
      contiguous_cpu.sizes(), contiguous_cpu.scalar_type(),
      torch::headeronly::Layout::Strided,
      torch::stable::Device(torch::headeronly::DeviceType::CPU),
      /*pin_memory=*/true);

  cudaError_t err =
      cudaMemcpy(pinned.mutable_data_ptr(), contiguous_cpu.const_data_ptr(),
                 static_cast<size_t>(nbytes), cudaMemcpyDefault);
  STD_TORCH_CHECK(err == cudaSuccess, "cudaMemcpy into pinned buffer failed: ",
                  cudaGetErrorString(err));

  void* device_ptr = nullptr;
  err = cudaHostGetDevicePointer(&device_ptr, pinned.mutable_data_ptr(), 0);
  STD_TORCH_CHECK(err == cudaSuccess, "cudaHostGetDevicePointer failed: ",
                  cudaGetErrorString(err));

  auto const sizes = pinned.sizes();
  auto const strides = pinned.strides();
  keep_alive(pinned);
  return torch::stable::from_blob(device_ptr, sizes, strides, cuda_dev, dtype);
}
