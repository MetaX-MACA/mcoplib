#pragma once

#ifndef MCOPLIB_STABLE_ABI
#include <ATen/ATen.h>
#endif
#include <torch/csrc/stable/tensor.h> // 支持 abi3/deferred 算子的 stable::Tensor
#include <torch/csrc/stable/ops.h>
#include "mcoplib_ops_debug_utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <sstream>
#include <fstream>
#include <iostream>
#include <type_traits>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <cstring>
#include <cstdlib>  // for std::getenv
#include <optional> // 必须包含这个头文件
#include <chrono>
#include <ctime>
#include <atomic>
#include <cstdio>      // for snprintf
#include <sys/stat.h>  // for mkdir
#include <unistd.h>    // for getpid
namespace mcoplib {
namespace debug {

// 运行期环境变量检查 - 完全通过环境变量控制，无需编译期宏
// 使用 static 变量缓存，确保只检查一次环境变量，性能开销极小
// 第一层开关（默认关）：只有显式设为 1/ON/on 才 dump
inline bool is_debug_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("MCOP_DEBUG_PARAMS_DUMP");
        if (env == nullptr) return false;  // 默认关
        std::string v(env);
        return (v == "1" || v == "ON" || v == "on");
    }();
    return enabled;
}

// 第二层过滤开关：MCOP_DEBUG_FILTER 未设置 -> 全关（不打印、不 dump）；
// 设 "all" -> 全部算子；否则按逗号分隔的函数名子串匹配
inline bool name_matches(const char* func_name) {
    static const char* filter_p = std::getenv("MCOP_DEBUG_FILTER");
    if (filter_p == nullptr || filter_p[0] == '\0') return false;
    const std::string name(func_name ? func_name : "");
    const std::string filter(filter_p);
    if (filter == "all") return true;
    size_t start = 0;
    while (start <= filter.size()) {
        size_t comma = filter.find(',', start);
        std::string token = filter.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        // 去掉首尾空白，支持 "op1, op2" 带空格的写法
        size_t b = token.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) {
            token.clear();
        } else {
            size_t e = token.find_last_not_of(" \t\r\n");
            token = token.substr(b, e - b + 1);
        }
        if (!token.empty() && name.find(token) != std::string::npos) return true;
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return false;
}

// 是否该对这个算子 dump：第一层开关(默认关) && 第二层过滤 FILTER
inline bool should_dump(const char* func_name) {
    if (!is_debug_enabled()) return false;
    if (!name_matches(func_name)) return false;
    return true;
}

// 获取 tensor 数据采样数量（通过环境变量配置）
inline size_t get_tensor_dump_sample_size() {
    static const size_t sample_size = []() -> size_t {  // 显式指定返回类型
        const char* env = std::getenv("MCOP_TENSOR_DUMP_SAMPLE_SIZE");
        if (!env) return 20;  // 默认采样前20个和后20个（共40个）
        try {
            size_t size = std::stoul(env);
            return size > 0 ? size : 20;
        } catch (...) {
            return 20;
        }
    }();
    return sample_size;
}

// 是否 dump 全部 tensor 数据（通过环境变量配置）
inline bool dump_full_tensor() {
    static const bool dump_full = []() {
        const char* env = std::getenv("MCOP_TENSOR_DUMP_FULL");
        return env != nullptr && std::string(env) != "0";
    }();
    return dump_full;
}

// 基础模板：默认使用 typeid
template<typename T>
struct TypeInfo {
    static std::string name() {
        return typeid(T).name();
    }
};

// 宏：快速定义基础类型的名称
#define DEFINE_TYPE_NAME(Type, StringName) \
template<> struct TypeInfo<Type> { static std::string name() { return StringName; } }

// 常用基础类型特化 (解决 "i", "f", "b" 问题)
DEFINE_TYPE_NAME(int, "int");
DEFINE_TYPE_NAME(long, "long");
DEFINE_TYPE_NAME(float, "float");
DEFINE_TYPE_NAME(double, "double");
DEFINE_TYPE_NAME(bool, "bool");
DEFINE_TYPE_NAME(size_t, "size_t");

// Tensor 特化
#ifndef MCOPLIB_STABLE_ABI
template<>
struct TypeInfo<at::Tensor> {
    static std::string name() { return "at::Tensor"; }
};

#endif

// stable::Tensor 特化（abi3/deferred 算子）
template<>
struct TypeInfo<torch::stable::Tensor> {
    static std::string name() { return "torch::stable::Tensor"; }
};

// 检测是否为 std::optional 的 Type Trait
template<typename T>
struct is_optional : std::false_type {};

template<typename T>
struct is_optional<std::optional<T>> : std::true_type {};

// 检测是否为 std::vector 的 Type Trait
template<typename T>
struct is_vector : std::false_type {};

template<typename T, typename Alloc>
struct is_vector<std::vector<T, Alloc>> : std::true_type {};

// 参数序列化器
class ParamSerializer {
public:
    struct ParamInfo {
        std::string name;
        std::string type;
        std::string value;
        std::string shape;
        std::string dtype;
        size_t bytes = 0;
    };

    static std::string escape_string(const std::string& s) {
        std::string result;
        result.reserve(s.length() * 1.2);
        for (char c : s) {
            switch (c) {
                case '"': result += "\\\""; break;
                case '\\': result += "\\\\"; break;
                case '\n': result += "\\n"; break;
                case '\r': result += "\\r"; break;
                case '\t': result += "\\t"; break;
                default:
                    if (c < 32) {
                        char buf[8];
                        snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char)c);
                        result += buf;
                    } else {
                        result += c;
                    }
            }
        }
        return result;
    }

    static bool supported_tensor_dtype(torch::headeronly::ScalarType dtype) {
        using D = torch::headeronly::ScalarType;
        switch (dtype) {
            case D::Float: case D::Half: case D::BFloat16: case D::Double:
            case D::Int: case D::Long: case D::Bool: case D::Byte:
            case D::Char: case D::Short:
            case D::Float8_e4m3fn: case D::Float8_e5m2:
            case D::Float8_e4m3fnuz: case D::Float8_e5m2fnuz:
            case D::Float8_e8m0fnu: return true;
            default: return false;
        }
    }

    template <typename T>
    static void append_cpu_elements(const void* pointer, size_t count, std::ostringstream& ss) {
        const T* data = static_cast<const T*>(pointer);
        for (size_t i = 0; i < count; ++i) {
            if (i) ss << ", ";
            if constexpr (std::is_floating_point_v<T>) {
                if (std::isnan(data[i])) ss << std::quoted("nan");
                else if (std::isinf(data[i])) ss << std::quoted(data[i] < 0 ? "-inf" : "inf");
                else ss << std::setprecision(std::numeric_limits<T>::max_digits10) << data[i];
            } else if constexpr (std::is_same_v<T, bool>) {
                ss << (data[i] ? "true" : "false");
            } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
                ss << static_cast<int>(data[i]);
            } else {
                ss << data[i];
            }
        }
    }

    static void append_cpu_data(const void* pointer, size_t count,
                                torch::headeronly::ScalarType dtype, std::ostringstream& ss) {
        using D = torch::headeronly::ScalarType;
        switch (dtype) {
            case D::Float: append_cpu_elements<float>(pointer, count, ss); break;
            case D::Double: append_cpu_elements<double>(pointer, count, ss); break;
            case D::Int: append_cpu_elements<int32_t>(pointer, count, ss); break;
            case D::Long: append_cpu_elements<int64_t>(pointer, count, ss); break;
            case D::Bool: append_cpu_elements<bool>(pointer, count, ss); break;
            case D::Byte: append_cpu_elements<uint8_t>(pointer, count, ss); break;
            case D::Char: append_cpu_elements<int8_t>(pointer, count, ss); break;
            case D::Short: append_cpu_elements<int16_t>(pointer, count, ss); break;
            default: throw std::runtime_error("unsupported CPU dump dtype: " + std::string(torch::headeronly::toString(dtype)));
        }
    }

    static void append_tensor_values(const torch::stable::Tensor& tensor, std::ostringstream& ss) {
        using D = torch::headeronly::ScalarType;
        // Force a blocking copy: a CPU no-op can retain lazy negative view bits.
        auto cpu = torch::stable::to(tensor, torch::stable::Device(torch::headeronly::DeviceType::CPU), false, true);
        const auto dtype = cpu.scalar_type();
        if (dtype == D::Half || dtype == D::BFloat16 ||
            dtype == D::Float8_e4m3fn || dtype == D::Float8_e5m2 ||
            dtype == D::Float8_e4m3fnuz || dtype == D::Float8_e5m2fnuz ||
            dtype == D::Float8_e8m0fnu) {
            cpu = torch::stable::to(cpu, D::Float);
        }
        cpu = torch::stable::contiguous(cpu);
        if (!cpu.is_cpu()) throw std::runtime_error("CPU copy did not return a CPU tensor");
        append_cpu_data(cpu.const_data_ptr(), static_cast<size_t>(cpu.numel()), cpu.scalar_type(), ss);
    }

#ifndef MCOPLIB_STABLE_ABI
    static void append_tensor_values(const at::Tensor& tensor, std::ostringstream& ss) {
        using D = torch::headeronly::ScalarType;
        // Materialize logical values even when the input is already on CPU.
        auto cpu = tensor.to(at::kCPU, false, true);
        const auto dtype = static_cast<D>(cpu.scalar_type());
        if (dtype == D::Half || dtype == D::BFloat16 ||
            dtype == D::Float8_e4m3fn || dtype == D::Float8_e5m2 ||
            dtype == D::Float8_e4m3fnuz || dtype == D::Float8_e5m2fnuz ||
            dtype == D::Float8_e8m0fnu) {
            cpu = cpu.to(at::kFloat);
        }
        cpu = cpu.contiguous();
        if (!cpu.device().is_cpu()) throw std::runtime_error("CPU copy did not return a CPU tensor");
        append_cpu_data(cpu.const_data_ptr(), static_cast<size_t>(cpu.numel()), static_cast<D>(cpu.scalar_type()), ss);
    }
#endif

    template <typename Tensor>
    static ParamInfo serialize_tensor_impl(const char* name, const Tensor& tensor) {
        ParamInfo info{};
        info.name = name;
        info.type = TypeInfo<Tensor>::name();
        std::string context;
        std::string pointer;
        try {
            bool defined;
            if constexpr (std::is_same_v<Tensor, torch::stable::Tensor>) {
                defined = mcoplib_debug_detail::stable_defined(tensor);
            }
#ifndef MCOPLIB_STABLE_ABI
            else { defined = tensor.defined(); }
#endif
            if (!defined) {
                info.dtype = "undefined";
                info.shape = "[]";
                info.value = "Tensor(Undefined)";
                return info;
            }

            torch::headeronly::ScalarType dtype{};
            std::string dtype_reason;
            size_t element_size;
            if constexpr (std::is_same_v<Tensor, torch::stable::Tensor>) {
                const auto description = mcoplib_debug_detail::stable_dtype_info(tensor);
                info.dtype = description.name;
                dtype_reason = description.reason;
                element_size = description.element_size;
                if (description.type) dtype = *description.type;
            }
#ifndef MCOPLIB_STABLE_ABI
            else {
                dtype = static_cast<torch::headeronly::ScalarType>(tensor.scalar_type());
                info.dtype = torch::headeronly::toString(dtype);
                element_size = tensor.element_size();
            }
#endif
            std::ostringstream shape;
            shape << "[";
            const int64_t dim = tensor.dim();
            for (int64_t i = 0; i < dim; ++i) {
                if (i) shape << ", ";
                shape << tensor.size(i);
            }
            shape << "]";
            info.shape = shape.str();
            const size_t total = static_cast<size_t>(tensor.numel());
            info.bytes = total * element_size;

            bool meta;
            if constexpr (std::is_same_v<Tensor, torch::stable::Tensor>) {
                context = " (Device=" + mcoplib_debug_detail::stable_device_string(tensor) + ")";
                int32_t layout;
                TORCH_ERROR_CODE_CHECK(aoti_torch_get_layout(tensor.get(), &layout));
                meta = tensor.device().type() == torch::headeronly::DeviceType::Meta;
                if (layout != aoti_torch_layout_strided()) {
                    info.value = "unsupported layout: " + std::to_string(layout) + " (only strided tensors support numeric DUMP)" + context;
                    return info;
                }
            }
#ifndef MCOPLIB_STABLE_ABI
            else {
                std::ostringstream device;
                device << tensor.device();
                context = " (Device=" + device.str() + ")";
                meta = tensor.is_meta();
                if (tensor.layout() != at::kStrided) {
                    std::ostringstream reason;
                    reason << "unsupported layout: " << tensor.layout() << " (only strided tensors support numeric DUMP)";
                    info.value = reason.str() + context;
                    return info;
                }
            }
#endif
            if (meta) {
                info.value = "unsupported device: meta (no materialized tensor data)" + context;
                return info;
            }
            if (!dtype_reason.empty()) {
                info.value = dtype_reason + context;
                return info;
            }
            // Reject unsupported dtypes before querying storage: packed/quantized
            // types can reject data_ptr(), which must not hide the actual reason.
            if (!supported_tensor_dtype(dtype)) {
                info.value = "unsupported dtype: " + info.dtype + context;
                return info;
            }
            // Preserve original storage address, never a CPU/sample buffer address.
            std::ostringstream ptr;
            ptr << " [data_ptr=0x" << std::hex << reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) << "]";
            pointer = ptr.str();

            std::ostringstream value;
            value << "[";
            const size_t sample = get_tensor_dump_sample_size();
            const bool full = dump_full_tensor();
            // Avoid overflow from 2 * sample. Narrow before copying to CPU.
            const bool sampled = !full && sample < total && sample < total - sample;
            if (total) {
                if (sampled) {
                    if constexpr (std::is_same_v<Tensor, torch::stable::Tensor>) {
                        auto flat = torch::stable::flatten(tensor);
                        auto head = torch::stable::narrow(flat, 0, 0, static_cast<int64_t>(sample));
                        auto tail = torch::stable::narrow(flat, 0, static_cast<int64_t>(total - sample), static_cast<int64_t>(sample));
                        append_tensor_values(head, value);
                        value << ", ..., ";
                        append_tensor_values(tail, value);
                    }
#ifndef MCOPLIB_STABLE_ABI
                    else {
                        auto flat = tensor.flatten();
                        append_tensor_values(flat.narrow(0, 0, static_cast<int64_t>(sample)), value);
                        value << ", ..., ";
                        append_tensor_values(flat.narrow(0, static_cast<int64_t>(total - sample), static_cast<int64_t>(sample)), value);
                    }
#endif
                } else {
                    append_tensor_values(tensor, value);
                }
            }
            value << "]";
            if (!full && total) {
                value << " (showing " << (sampled ? sample + sample : total)
                      << " of " << total << " elements, set MCOP_TENSOR_DUMP_FULL=1 for all)";
            }
            info.value = value.str() + context + pointer;
        } catch (const std::exception& e) {
            info.value = "Tensor serialization error: " + std::string(e.what()) + context + pointer;
        } catch (...) {
            info.value = "Tensor serialization error: unknown exception" + context + pointer;
        }
        return info;
    }

#ifndef MCOPLIB_STABLE_ABI
    static ParamInfo serialize_tensor(const char* name, const at::Tensor& tensor) {
        return serialize_tensor_impl(name, tensor);
    }
#endif

    static ParamInfo serialize_stable_tensor(const char* name, const torch::stable::Tensor& tensor) {
        return serialize_tensor_impl(name, tensor);
    }


    // 标量类型序列化
    template<typename T>
    static typename std::enable_if<std::is_arithmetic<T>::value, ParamInfo>::type
    serialize(const char* name, T value) {
        ParamInfo info;
        info.name = name;
        info.type = TypeInfo<T>::name();

        std::ostringstream ss;
        ss << value;
        info.value = ss.str();
        info.shape = "[]";
        info.dtype = TypeInfo<T>::name();
        info.bytes = sizeof(T);

        return info;
    }

    // 指针类型序列化 - dump 指针内容
    template<typename T>
    static ParamInfo serialize_pointer(const char* name, T* ptr) {
        ParamInfo info;
        info.name = name;
        info.type = std::string(TypeInfo<T>::name()) + "*";

        std::ostringstream ss;
        ss << "0x" << std::hex << reinterpret_cast<uintptr_t>(ptr);

        // A raw pointer has no device/length contract. Display its address only;
        // dereferencing even five elements can read device or invalid storage.
        ss << (ptr ? " (contents unavailable: raw pointer device and length unknown)" : " (null)");

        info.value = ss.str();
        info.shape = "[]";
        info.dtype = TypeInfo<T>::name();
        info.bytes = sizeof(T*);

        return info;
    }

    // std::string 特化
    static ParamInfo serialize_string(const char* name, const std::string& str) {
        ParamInfo info;
        info.name = name;
        info.type = "std::string";
        info.dtype = "string";
        info.shape = "[]";

        std::ostringstream ss;
        ss << "\"" << str << "\" (length=" << str.size() << ")";
        info.value = ss.str();
        info.bytes = sizeof(std::string) + str.size();

        return info;
    }

    template<typename T>
    static void append_vector_value(std::ostringstream& ss, const T& value);

    template<typename T, typename Alloc>
    static ParamInfo serialize_vector(const char* name, const std::vector<T, Alloc>& vec);

};

// JSON生成器
class JsonGenerator {
public:
    static std::string generate(const std::vector<ParamSerializer::ParamInfo>& params,
                                 const char* function_name) {
        std::ostringstream ss;
        ss << "{\n";
        ss << "  \"function\": \"" << ParamSerializer::escape_string(function_name) << "\",\n";
        ss << "  \"parameters\": [\n";

        for (size_t i = 0; i < params.size(); ++i) {
            const auto& param = params[i];
            ss << "    {\n";
            ss << "      \"name\": \"" << ParamSerializer::escape_string(param.name) << "\",\n";
            ss << "      \"type\": \"" << ParamSerializer::escape_string(param.type) << "\",\n";
            ss << "      \"dtype\": \"" << ParamSerializer::escape_string(param.dtype) << "\",\n";
            ss << "      \"shape\": \"" << ParamSerializer::escape_string(param.shape) << "\",\n";
            ss << "      \"value\": \"" << ParamSerializer::escape_string(param.value) << "\",\n";
            ss << "      \"bytes\": " << param.bytes << "\n";
            ss << "    }";
            if (i < params.size() - 1) {
                ss << ",";
            }
            ss << "\n";
        }

        ss << "  ]\n";
        ss << "}\n";
        return ss.str();
    }
};

// 获取当前时间戳字符串（秒级）: YYYYMMDD_HHMMSS
inline std::string get_timestamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf;
    ::localtime_r(&t, &tm_buf);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_buf);
    return std::string(buf);
}

// 批次目录名：进程内只生成一次，一次运行 = 一个文件夹。
// 用 inline 函数内 static，保证整个进程（跨所有 .cu 编译单元）共享同一个目录。
inline const std::string& batch_dir() {
    static const std::string dir = []() {
        // 若显式指定 MCOP_DEBUG_DUMP_DIR，则所有进程共用该目录（父进程如 testall.py 会带上时间戳）
        std::string d;
        const char* env = std::getenv("MCOP_DEBUG_DUMP_DIR");
        if (env && env[0]) {
            d = env;
        } else {
            d = "mcoplib_op_params_dump_" + get_timestamp();
        }
        ::mkdir(d.c_str(), 0755);
        return d + "/";
    }();
    return dir;
}

// 每个算子最多记录多少次调用（默认 20，第 21 次起不再写）。可通过 MCOP_DEBUG_DUMP_MAX_CALLS 覆盖。
inline size_t get_max_dump_calls() {
    static const size_t limit = []() {
        const char* env = std::getenv("MCOP_DEBUG_DUMP_MAX_CALLS");
        if (!env) return size_t(20);
        try { size_t v = std::stoul(env); return v > 0 ? v : size_t(20); }
        catch (...) { return size_t(20); }
    }();
    return limit;
}

// 每个算子一个计数器，限制最多记录 N 次调用。
// inline 函数内 static 保证跨编译单元共享；mutex 保证多线程调用线程安全。
// 返回本次是第几次（从 1 起），返回 0 表示已超上限、应跳过。
inline size_t record_dump_call(const char* function_name) {
    static std::mutex mtx;
    static std::unordered_map<std::string, size_t> counts;
    std::lock_guard<std::mutex> lock(mtx);
    size_t& c = counts[function_name];
    if (c >= get_max_dump_calls()) return 0;
    return ++c;
}

// 一个算子一个固定文件名（不带序号/时间戳），放在批次目录下
inline std::string make_dump_filename(const char* function_name) {
    return batch_dir() + function_name + ".json";
}

// 文件写入器：append=true 追加，否则 trunc 新建
inline void write_to_file(const std::string& content, const std::string& filename, bool append) {
    std::ofstream file(filename, append ? (std::ios::out | std::ios::app)
                                        : (std::ios::out | std::ios::trunc));
    if (!file.is_open()) throw std::runtime_error("cannot open DUMP file: " + filename);
    file << content;
    file.close();
    if (!file) throw std::runtime_error("cannot write DUMP file: " + filename);
}

// template<typename T>
// struct TypeInfo {
//     static std::string name() {
//         // 如果想在 Linux 下对未知类型也显示得好看，可以使用 abi::__cxa_demangle
//         // 但为了简单且满足你的 int/bool/float 需求，我们主要靠下面的特化
//         return typeid(T).name();
//     }
// };

// // 宏定义简化特化代码
// #define DEFINE_TYPE_NAME(Type, StringName) \
// template<> struct TypeInfo<Type> { static std::string name() { return StringName; } }

// // 常用基础类型特化 (满足你的需求)
// DEFINE_TYPE_NAME(int, "int");
// DEFINE_TYPE_NAME(long, "long");
// DEFINE_TYPE_NAME(float, "float");
// DEFINE_TYPE_NAME(double, "double");
// DEFINE_TYPE_NAME(bool, "bool");
// DEFINE_TYPE_NAME(size_t, "size_t");

// // PyTorch 特有类型特化
// DEFINE_TYPE_NAME(at::BFloat16, "bfloat16");
// DEFINE_TYPE_NAME(at::Half, "half");

// // Tensor 特化 (保留原有的)
// template<>
// struct TypeInfo<at::Tensor> {
//     static std::string name() { return "at::Tensor"; }
// };

// // 1. 新增：定义一个 Type Trait 来检测是否为 std::optional
// template<typename T>
// struct is_optional : std::false_type {};

// template<typename T>
// struct is_optional<std::optional<T>> : std::true_type {};

// 2. 修改：serialize_single_param_impl 函数
// 增加了对 std::optional 的处理逻辑
// 单个参数序列化实现
// template<typename T>
// ParamSerializer::ParamInfo serialize_single_param_impl(const T& arg) {
//     // 使用 decay_t 去除 const 和引用，确保类型判断准确
//     using DecayT = std::decay_t<T>; 

//     if constexpr (std::is_same_v<DecayT, at::Tensor>) {
//         return ParamSerializer::serialize_tensor("", arg);
//     } 
//     else if constexpr (std::is_same_v<DecayT, std::string>) {
//         return ParamSerializer::serialize_string("", arg);
//     } 
//     else if constexpr (std::is_arithmetic_v<DecayT>) {
//         return ParamSerializer::serialize("", arg);
//     } 
//     else if constexpr (std::is_pointer_v<DecayT>) {
//         return ParamSerializer::serialize_pointer("", arg);
//     } 
//     // =======================================================
//     // 修复点：新增对 std::optional 的分支处理
//     // =======================================================
//     else if constexpr (is_optional<DecayT>::value) {
//         if (arg.has_value()) {
//             // 递归调用：如果 optional 有值，取出值并再次序列化
//             // 这样既能支持 optional<int>，也能支持 optional<Tensor>
//             auto info = serialize_single_param_impl(arg.value());
//             info.type = "std::optional<" + info.type + ">"; // 修正类型显示
//             return info;
//         } else {
//             // 如果是 nullopt (无值)
//             ParamSerializer::ParamInfo info;
//             info.type = "std::optional";
//             info.dtype = "nullopt";
//             info.shape = "[]";
//             info.value = "nullopt";
//             info.bytes = 0;
//             return info;
//         }
//     }
//     // =======================================================
//     else {
//         // 其他类型使用std::ostringstream (兜底)
//         ParamSerializer::ParamInfo info;
//         info.type = TypeInfo<T>::name();
//         info.dtype = TypeInfo<T>::name();
//         info.shape = "[]";

//         std::ostringstream ss;
//         // 只有非 optional 且未被前面捕获的类型才会走到这里
//         // 如果这里还报错，说明还有其他不支持 << 的自定义类型
//         ss << arg; 
        
//         info.value = ss.str();
//         info.bytes = sizeof(T);

//         return info;
//     }
// }

// ==========================================
// 修改点 2: 序列化实现逻辑优化
// ==========================================

template<typename T>
ParamSerializer::ParamInfo serialize_single_param(const T& arg, const char* name = "");

template<typename T>
ParamSerializer::ParamInfo serialize_single_param_impl(const T& arg) {
    using DecayT = std::decay_t<T>;
#ifndef MCOPLIB_STABLE_ABI
    if constexpr (std::is_same_v<DecayT, at::Tensor>) {
        return ParamSerializer::serialize_tensor("", arg);
    } else
#endif
    if constexpr (std::is_same_v<DecayT, torch::stable::Tensor>) {
        return ParamSerializer::serialize_stable_tensor("", arg);
    } else if constexpr (std::is_same_v<DecayT, std::string>) {
        return ParamSerializer::serialize_string("", arg);
    } else if constexpr (std::is_arithmetic_v<DecayT>) {
        return ParamSerializer::serialize("", arg);
    } else if constexpr (std::is_pointer_v<DecayT>) {
        return ParamSerializer::serialize_pointer("", arg);
    } else if constexpr (mcoplib_debug_detail::is_optional<DecayT>::value) {
        using InnerType = typename DecayT::value_type;
        const std::string inner = TypeInfo<InnerType>::name();
        if (arg.has_value()) {
            auto info = serialize_single_param(arg.value());
            info.type = "std::optional<" + inner + ">";
            return info;
        }
        ParamSerializer::ParamInfo info{};
        info.type = "std::optional<" + inner + ">";
        info.dtype = inner;
        info.shape = "[]";
        info.value = "nullopt";
        return info;
    } else if constexpr (mcoplib_debug_detail::is_sequence<DecayT>::value ||
                         mcoplib_debug_detail::is_tuple<DecayT>::value) {
        ParamSerializer::ParamInfo info{};
        info.type = TypeInfo<DecayT>::name();
        std::ostringstream value;
        size_t count = 0;
        value << "[";
        auto append = [&](const auto& item) {
            const auto child = serialize_single_param(item);
            if (count++) value << ", ";
            value << child.value;
            info.bytes += child.bytes;
        };
        if constexpr (mcoplib_debug_detail::is_sequence<DecayT>::value) {
            using Element = typename DecayT::value_type;
            info.dtype = TypeInfo<Element>::name();
            for (const auto& item : arg) {
                // vector<bool> uses a proxy, not a bool reference.
                if constexpr (std::is_same_v<Element, bool>) append(static_cast<bool>(item));
                else append(item);
            }
        } else {
            info.dtype = "tuple";
            std::apply([&](const auto&... item) { (append(item), ...); }, arg);
        }
        value << "]";
        info.shape = "[" + std::to_string(count) + "]";
        info.value = value.str();
        return info;
    } else {
        ParamSerializer::ParamInfo info{};
        info.type = TypeInfo<DecayT>::name();
        info.dtype = info.type;
        info.shape = "[]";
        if constexpr (mcoplib_debug_detail::is_streamable<DecayT>::value) {
            std::ostringstream value;
            value << arg;
            info.value = value.str();
            info.bytes = sizeof(T);
        } else {
            info.value = "unsupported parameter type: " + info.type;
        }
        return info;
    }
}

// Catch at every recursive node so one bad Tensor never drops its siblings.
template<typename T>
ParamSerializer::ParamInfo serialize_single_param(const T& arg, const char* name) {
    try {
        auto info = serialize_single_param_impl(arg);
        info.name = name;
        return info;
    } catch (const std::exception& e) {
        ParamSerializer::ParamInfo info{};
        info.name = name;
        info.type = TypeInfo<std::decay_t<T>>::name();
        info.value = "serialization error: " + std::string(e.what());
        return info;
    } catch (...) {
        ParamSerializer::ParamInfo info{};
        info.name = name;
        info.type = TypeInfo<std::decay_t<T>>::name();
        info.value = "serialization error: unknown exception";
        return info;
    }
}

template<typename T>
void ParamSerializer::append_vector_value(std::ostringstream& ss, const T& value) {
    ss << serialize_single_param(value).value;
}

template<typename T, typename Alloc>
ParamSerializer::ParamInfo ParamSerializer::serialize_vector(
        const char* name, const std::vector<T, Alloc>& vec) {
    return serialize_single_param(vec, name);
}

// 使用fold expression收集参数（支持最多20个参数）
template<typename... Args>
auto collect_params(const Args&... args) {
    std::vector<ParamSerializer::ParamInfo> params;
    params.reserve(sizeof...(Args));

    // 使用fold expression展开每个参数
    (void)std::initializer_list<int>{
        (params.push_back(serialize_single_param(args)), 0)...
    };

    return params;
}

// 带参数名的版本
template<typename... Args>
auto collect_params_with_names(const std::vector<const char*>& names, const Args&... args) {
    std::vector<ParamSerializer::ParamInfo> params;
    params.reserve(sizeof...(Args));

    size_t index = 0;
    // 使用fold expression展开每个参数
    (void)std::initializer_list<int>{
        ([&]() {
            auto info = serialize_single_param(args);
            if (index < names.size()) {
                info.name = names[index];
            }
            params.push_back(info);
            ++index;
        }(), 0)...
    };

    return params;
}

// 主要的dump函数
template<typename... Args>
inline void dump_params(const char* function_name,
                       
    
    const std::vector<const char*>& param_names,
                        const Args&... args) {
    if (!is_debug_enabled()) {
        return;  // 零开销：编译器会优化掉
    }

    try {
        // 每个算子最多记录 N 次调用，超限直接跳过（不序列化、零开销）
        size_t call_no = record_dump_call(function_name);
        if (call_no == 0) return;

        // 收集参数信息
        auto params = collect_params_with_names(param_names, args...);

        // 生成JSON
        std::string json = JsonGenerator::generate(params, function_name);

        // 生成文件名（一个算子一个固定文件）
        std::string filename = make_dump_filename(function_name);

        // 写入文件：第 1 次 trunc 新建，之后 append，记录之间留空行
        write_to_file(json + "\n", filename, /*append=*/ call_no > 1);
    } catch (const std::exception& e) {
        std::cerr << "[MCOP DUMP] " << function_name << ": " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[MCOP DUMP] " << function_name << ": unknown exception" << std::endl;
    }
}

// 简化版本：不带参数名
template<typename... Args>
inline void dump_params_simple(const char* function_name, const Args&... args) {
    if (!is_debug_enabled()) {
        return;  // 零开销：编译器会优化掉
    }
 
    try {
        // 每个算子最多记录 N 次调用，超限直接跳过（不序列化、零开销）
        size_t call_no = record_dump_call(function_name);
        if (call_no == 0) return;

        // 收集参数信息（不带参数名）
        auto params = collect_params(args...);
        // 自动生成参数名 arg0, arg1, ...
        for (size_t i = 0; i < params.size(); ++i) {
            if (params[i].name.empty()) {
                params[i].name = "arg" + std::to_string(i);
            }
        }
      
        // 生成JSON
        std::string json = JsonGenerator::generate(params, function_name);
        // 生成文件名
        std::string filename = make_dump_filename(function_name);

        // 写入文件：第 1 次 trunc 新建，之后 append，记录之间留空行
        write_to_file(json + "\n", filename, /*append=*/ call_no > 1);
    } catch (const std::exception& e) {
        std::cerr << "[MCOP DUMP] " << function_name << ": " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[MCOP DUMP] " << function_name << ": unknown exception" << std::endl;
    }
}

} // namespace debug
} // namespace mcoplib

// ============================================================================
// 统一的宏接口 - DEBUG_DUMP_PARAMS
// 支持最多 20 个参数，自动生成参数名 arg0, arg1, ...
// ============================================================================

// 获取函数名的宏
#define MCOP_GET_FUNC_NAME() __FUNCTION__

// 参数计数宏（计算可变参数的个数）
#define PP_NARG(...) \
    PP_NARG_(__VA_ARGS__, PP_RSEQ_N())

#define PP_NARG_(...) \
    PP_ARG_N(__VA_ARGS__)

#define PP_ARG_N( \
          _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, \
          _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, \
          _21, _22, _23, _24, _25, _26, _27, _28, _29, _30, \
          _31, _32, _33, _34, _35, _36, _37, _38, _39, _40, \
          _41, _42, _43, _44, _45, _46, _47, _48, _49, _50, \
          _51, _52, _53, _54, _55, _56, _57, _58, _59, _60, \
          _61, _62, _63, _64, \
         N, ...) N

#define PP_RSEQ_N() \
         64, 63, 62, 61, 60, 59, 58, 57, 56, 55, \
         54, 53, 52, 51, 50, 49, 48, 47, 46, 45, \
         44, 43, 42, 41, 40, 39, 38, 37, 36, 35, \
         34, 33, 32, 31, 30, 29, 28, 27, 26, 25, \
         24, 23, 22, 21, 20, 19, 18, 17, 16, 15, \
         14, 13, 12, 11, 10, 9, 8, 7, 6, 5, \
         4, 3, 2, 1, 0,

// 宏重载选择器
#define SELECT_MACRO_IMPL(count, ...) MACRO_CONCATENATE_(DEBUG_DUMP_PARAMS_IMPL_, count)(__VA_ARGS__)
#define MACRO_CONCATENATE_(x, y) x ## y

// 1-20 个参数的实现 - 使用字符串化操作符捕获实际变量名
#define DEBUG_DUMP_PARAMS_IMPL_1(x1) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1}; \
            std::vector<const char*> _names_vec(_names, _names + 1); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_2(x1, x2) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2}; \
            std::vector<const char*> _names_vec(_names, _names + 2); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_3(x1, x2, x3) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3}; \
            std::vector<const char*> _names_vec(_names, _names + 3); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_4(x1, x2, x3, x4) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4}; \
            std::vector<const char*> _names_vec(_names, _names + 4); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_5(x1, x2, x3, x4, x5) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5}; \
            std::vector<const char*> _names_vec(_names, _names + 5); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_6(x1, x2, x3, x4, x5, x6) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6}; \
            std::vector<const char*> _names_vec(_names, _names + 6); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_7(x1, x2, x3, x4, x5, x6, x7) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7}; \
            std::vector<const char*> _names_vec(_names, _names + 7); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_8(x1, x2, x3, x4, x5, x6, x7, x8) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8}; \
            std::vector<const char*> _names_vec(_names, _names + 8); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_9(x1, x2, x3, x4, x5, x6, x7, x8, x9) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9}; \
            std::vector<const char*> _names_vec(_names, _names + 9); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_10(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10}; \
            std::vector<const char*> _names_vec(_names, _names + 10); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10); \
        } \
    } while(0)

// 为了节省空间，11-20 个参数的实现 - 使用字符串化操作符捕获实际变量名
#define DEBUG_DUMP_PARAMS_IMPL_11(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11}; \
            std::vector<const char*> _names_vec(_names, _names + 11); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_12(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12}; \
            std::vector<const char*> _names_vec(_names, _names + 12); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_13(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13}; \
            std::vector<const char*> _names_vec(_names, _names + 13); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_14(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14}; \
            std::vector<const char*> _names_vec(_names, _names + 14); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_15(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15}; \
            std::vector<const char*> _names_vec(_names, _names + 15); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_16(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16}; \
            std::vector<const char*> _names_vec(_names, _names + 16); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_17(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17}; \
            std::vector<const char*> _names_vec(_names, _names + 17); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_18(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18}; \
            std::vector<const char*> _names_vec(_names, _names + 18); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_19(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19}; \
            std::vector<const char*> _names_vec(_names, _names + 19); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_20(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20}; \
            std::vector<const char*> _names_vec(_names, _names + 20); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_21(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21}; \
            std::vector<const char*> _names_vec(_names, _names + 21); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_22(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22}; \
            std::vector<const char*> _names_vec(_names, _names + 22); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_23(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23}; \
            std::vector<const char*> _names_vec(_names, _names + 23); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_24(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24}; \
            std::vector<const char*> _names_vec(_names, _names + 24); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_25(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25}; \
            std::vector<const char*> _names_vec(_names, _names + 25); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_26(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26}; \
            std::vector<const char*> _names_vec(_names, _names + 26); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_27(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27}; \
            std::vector<const char*> _names_vec(_names, _names + 27); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_28(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28}; \
            std::vector<const char*> _names_vec(_names, _names + 28); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_29(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29}; \
            std::vector<const char*> _names_vec(_names, _names + 29); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_30(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30}; \
            std::vector<const char*> _names_vec(_names, _names + 30); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_31(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31}; \
            std::vector<const char*> _names_vec(_names, _names + 31); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_32(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32}; \
            std::vector<const char*> _names_vec(_names, _names + 32); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_33(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33}; \
            std::vector<const char*> _names_vec(_names, _names + 33); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_34(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34}; \
            std::vector<const char*> _names_vec(_names, _names + 34); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_35(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35}; \
            std::vector<const char*> _names_vec(_names, _names + 35); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_36(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36}; \
            std::vector<const char*> _names_vec(_names, _names + 36); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_37(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37}; \
            std::vector<const char*> _names_vec(_names, _names + 37); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_38(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38}; \
            std::vector<const char*> _names_vec(_names, _names + 38); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_39(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39}; \
            std::vector<const char*> _names_vec(_names, _names + 39); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_40(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40}; \
            std::vector<const char*> _names_vec(_names, _names + 40); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_41(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41}; \
            std::vector<const char*> _names_vec(_names, _names + 41); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_42(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42}; \
            std::vector<const char*> _names_vec(_names, _names + 42); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_43(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43}; \
            std::vector<const char*> _names_vec(_names, _names + 43); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_44(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44}; \
            std::vector<const char*> _names_vec(_names, _names + 44); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_45(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45}; \
            std::vector<const char*> _names_vec(_names, _names + 45); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_46(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46}; \
            std::vector<const char*> _names_vec(_names, _names + 46); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_47(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47}; \
            std::vector<const char*> _names_vec(_names, _names + 47); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_48(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48}; \
            std::vector<const char*> _names_vec(_names, _names + 48); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_49(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49}; \
            std::vector<const char*> _names_vec(_names, _names + 49); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_50(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50}; \
            std::vector<const char*> _names_vec(_names, _names + 50); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_51(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51}; \
            std::vector<const char*> _names_vec(_names, _names + 51); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_52(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52}; \
            std::vector<const char*> _names_vec(_names, _names + 52); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_53(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53}; \
            std::vector<const char*> _names_vec(_names, _names + 53); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_54(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54}; \
            std::vector<const char*> _names_vec(_names, _names + 54); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_55(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55}; \
            std::vector<const char*> _names_vec(_names, _names + 55); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_56(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56}; \
            std::vector<const char*> _names_vec(_names, _names + 56); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_57(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56, #x57}; \
            std::vector<const char*> _names_vec(_names, _names + 57); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_58(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56, #x57, #x58}; \
            std::vector<const char*> _names_vec(_names, _names + 58); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_59(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56, #x57, #x58, #x59}; \
            std::vector<const char*> _names_vec(_names, _names + 59); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_60(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56, #x57, #x58, #x59, #x60}; \
            std::vector<const char*> _names_vec(_names, _names + 60); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_61(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60, x61) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56, #x57, #x58, #x59, #x60, #x61}; \
            std::vector<const char*> _names_vec(_names, _names + 61); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60, x61); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_62(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60, x61, x62) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56, #x57, #x58, #x59, #x60, #x61, #x62}; \
            std::vector<const char*> _names_vec(_names, _names + 62); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60, x61, x62); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_63(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60, x61, x62, x63) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56, #x57, #x58, #x59, #x60, #x61, #x62, #x63}; \
            std::vector<const char*> _names_vec(_names, _names + 63); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60, x61, x62, x63); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS_IMPL_64(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60, x61, x62, x63, x64) \
    do { \
        if (::mcoplib::debug::should_dump(MCOP_GET_FUNC_NAME())) { \
            constexpr const char* _names[] = {#x1, #x2, #x3, #x4, #x5, #x6, #x7, #x8, #x9, #x10, #x11, #x12, #x13, #x14, #x15, #x16, #x17, #x18, #x19, #x20, #x21, #x22, #x23, #x24, #x25, #x26, #x27, #x28, #x29, #x30, #x31, #x32, #x33, #x34, #x35, #x36, #x37, #x38, #x39, #x40, #x41, #x42, #x43, #x44, #x45, #x46, #x47, #x48, #x49, #x50, #x51, #x52, #x53, #x54, #x55, #x56, #x57, #x58, #x59, #x60, #x61, #x62, #x63, #x64}; \
            std::vector<const char*> _names_vec(_names, _names + 64); \
            ::mcoplib::debug::dump_params(MCOP_GET_FUNC_NAME(), _names_vec, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26, x27, x28, x29, x30, x31, x32, x33, x34, x35, x36, x37, x38, x39, x40, x41, x42, x43, x44, x45, x46, x47, x48, x49, x50, x51, x52, x53, x54, x55, x56, x57, x58, x59, x60, x61, x62, x63, x64); \
        } \
    } while(0)

#define DEBUG_DUMP_PARAMS(...) \
    SELECT_MACRO_IMPL(PP_NARG(__VA_ARGS__), __VA_ARGS__)


