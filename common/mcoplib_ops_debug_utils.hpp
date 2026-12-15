#pragma once

#include <torch/csrc/stable/tensor.h>
#include <list>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace mcoplib_debug_detail {
inline bool stable_defined(const torch::stable::Tensor& tensor) {
    // A moved-from Tensor may have a null handle; never pass it to the shim.
    return tensor.get() != nullptr && tensor.defined();
}

struct StableDtypeInfo {
    std::optional<torch::headeronly::ScalarType> type;
    std::string name;
    std::string reason;
    size_t element_size;
};

inline StableDtypeInfo stable_dtype_info(const torch::stable::Tensor& tensor) {
    int32_t raw_dtype;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype(tensor.get(), &raw_dtype));
    StableDtypeInfo info{};
    info.element_size = aoti_torch_dtype_element_size(raw_dtype);
    try {
        info.type = tensor.scalar_type();
        info.name = torch::headeronly::toString(*info.type);
    } catch (const std::exception& e) {
        // New runtime dtypes may not have a mapping in the target stable ABI.
        info.name = "runtime_scalar_type(" + std::to_string(raw_dtype) + ")";
        info.reason = "unsupported dtype: " + info.name +
            " (Torch stable scalar_type conversion unavailable: " + e.what() + ")";
    }
    return info;
}

inline std::string stable_device_string(const torch::stable::Tensor& tensor) {
    const auto device = tensor.device();
    using DeviceType = torch::headeronly::DeviceType;
    const char* name = nullptr;
    switch (device.type()) {
        case DeviceType::CPU: name = "cpu"; break;
        case DeviceType::CUDA: name = "cuda"; break;
        case DeviceType::MKLDNN: name = "mkldnn"; break;
        case DeviceType::OPENGL: name = "opengl"; break;
        case DeviceType::OPENCL: name = "opencl"; break;
        case DeviceType::IDEEP: name = "ideep"; break;
        case DeviceType::HIP: name = "hip"; break;
        case DeviceType::FPGA: name = "fpga"; break;
        case DeviceType::MAIA: name = "maia"; break;
        case DeviceType::XLA: name = "xla"; break;
        case DeviceType::Vulkan: name = "vulkan"; break;
        case DeviceType::Metal: name = "metal"; break;
        case DeviceType::XPU: name = "xpu"; break;
        case DeviceType::MPS: name = "mps"; break;
        case DeviceType::Meta: name = "meta"; break;
        case DeviceType::HPU: name = "hpu"; break;
        case DeviceType::VE: name = "ve"; break;
        case DeviceType::Lazy: name = "lazy"; break;
        case DeviceType::IPU: name = "ipu"; break;
        case DeviceType::MTIA: name = "mtia"; break;
        case DeviceType::PrivateUse1: name = "privateuse1"; break;
        default: break;
    }
    std::string result = name ? name : "device_type(" + std::to_string(static_cast<int>(device.type())) + ")";
    if (device.has_index()) result += ":" + std::to_string(device.index());
    return result;
}

template <typename T> struct is_sequence : std::false_type {};
template <typename T, typename A> struct is_sequence<std::vector<T, A>> : std::true_type {};
template <typename T, typename A> struct is_sequence<std::list<T, A>> : std::true_type {};
template <typename T> struct is_sequence<torch::headeronly::HeaderOnlyArrayRef<T>> : std::true_type {};
template <typename T> struct is_optional : std::false_type {};
template <typename T> struct is_optional<std::optional<T>> : std::true_type {};
template <typename T> struct is_tuple : std::false_type {};
template <typename... T> struct is_tuple<std::tuple<T...>> : std::true_type {};
template <typename A, typename B> struct is_tuple<std::pair<A, B>> : std::true_type {};
template <typename T, typename = void> struct is_streamable : std::false_type {};
template <typename T> struct is_streamable<T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<const T&>())>> : std::true_type {};
} // namespace mcoplib_debug_detail
