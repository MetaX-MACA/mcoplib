#pragma once

#include <iostream>
#include <vector>
#include <list>
#include <tuple>
#include <sstream>
#include <string>
#include <cstdlib>
#include <optional>
#include <mutex>
#include <unordered_map>
#ifndef MCOPLIB_STABLE_ABI
#include <ATen/ATen.h>
#endif
#include <torch/csrc/stable/tensor.h> // 支持 abi3/deferred 算子的 stable::Tensor
#include "mcoplib_ops_debug_utils.hpp"

// ==========================================
// Part 1: 辅助工具函数 (保持不变)
// ==========================================
namespace debug_utils {
    // 第一层开关（默认关）：只有显式设为 1/ON/on 才 trace
    inline bool is_trace_enabled() {
        static const bool enabled = []() {
            const char* env = std::getenv("MCOP_DEBUG_TRACE");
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

    // 每个算子最多打印多少次调用（默认 20，第 21 次起不再打印）。
    // 与 dump 共用 MCOP_DEBUG_DUMP_MAX_CALLS 这个上限，保证终端和 json 打印的是同一批前 N 次。
    inline size_t get_max_trace_calls() {
        static const size_t limit = []() {
            const char* env = std::getenv("MCOP_DEBUG_DUMP_MAX_CALLS");
            if (!env) return size_t(20);
            try { size_t v = std::stoul(env); return v > 0 ? v : size_t(20); }
            catch (...) { return size_t(20); }
        }();
        return limit;
    }

    // 每个算子一个计数器，限制最多打印 N 次。
    // inline 函数内 static 保证跨编译单元共享；mutex 保证多线程调用线程安全。
    // 返回本次是第几次（从 1 起），返回 0 表示已超上限、应跳过。
    inline size_t record_trace_call(const char* function_name) {
        static std::mutex mtx;
        static std::unordered_map<std::string, size_t> counts;
        std::lock_guard<std::mutex> lock(mtx);
        size_t& c = counts[function_name];
        if (c >= get_max_trace_calls()) return 0;
        return ++c;
    }

    // 是否该对这个算子输出 trace：第一层开关 && 第二层过滤 && 未超调用次数上限
    inline bool should_trace(const char* func_name) {
        if (!is_trace_enabled()) return false;
        if (!name_matches(func_name)) return false;
        return record_trace_call(func_name) != 0;
    }

    template <typename T>
    void print_value(std::ostream& os, const T& val);

#ifndef MCOPLIB_STABLE_ABI
    inline void print_value(std::ostream& os, const at::Tensor& tensor) {
        if (!tensor.defined()) {
            os << "Tensor(Undefined)";
            return;
        }
        try {
            os << "Tensor(Shape=[";
            auto sizes = tensor.sizes();
            for (size_t i = 0; i < sizes.size(); ++i) {
                os << sizes[i] << (i + 1 < sizes.size() ? ", " : "");
            }
            os << "], Dtype=" << tensor.scalar_type()
               << ", Device=" << tensor.device() << ")";
        } catch (const std::exception& e) {
            os << "Tensor(error: " << e.what() << ")";
        } catch (...) {
            os << "Tensor(error: unknown exception)";
        }
    }
#endif

    inline void print_value(std::ostream& os, const torch::stable::Tensor& tensor) {
        try {
            if (!mcoplib_debug_detail::stable_defined(tensor)) {
                os << "Tensor(Undefined)";
                return;
            }
            os << "Tensor(Shape=[";
            const int64_t dim = tensor.dim();
            for (int64_t i = 0; i < dim; ++i) {
                os << tensor.size(i) << (i + 1 < dim ? ", " : "");
            }
            const auto dtype = mcoplib_debug_detail::stable_dtype_info(tensor);
            os << "], Dtype=" << dtype.name
               << ", Device=" << mcoplib_debug_detail::stable_device_string(tensor) << ")";
            if (!dtype.reason.empty()) os << " [" << dtype.reason << "]";
        } catch (const std::exception& e) {
            os << "Tensor(error: " << e.what() << ")";
        } catch (...) {
            os << "Tensor(error: unknown exception)";
        }
    }

    // One recursive dispatcher avoids dependent-lookup gaps for nested containers.
    template <typename T>
    void print_value(std::ostream& os, const T& val) {
        using Value = std::decay_t<T>;
        if constexpr (mcoplib_debug_detail::is_optional<Value>::value) {
            if (val.has_value()) {
                os << "Optional(";
                print_value(os, val.value());
                os << ")";
            } else {
                os << "Optional(nullopt)";
            }
        } else if constexpr (mcoplib_debug_detail::is_sequence<Value>::value) {
            os << "[";
            bool first = true;
            for (const auto& item : val) {
                if (!first) os << ", ";
                first = false;
                using Element = typename Value::value_type;
                if constexpr (std::is_same_v<Element, bool>) print_value(os, static_cast<bool>(item));
                else print_value(os, item);
            }
            os << "]";
        } else if constexpr (mcoplib_debug_detail::is_tuple<Value>::value) {
            os << "(";
            bool first = true;
            std::apply([&](const auto&... items) {
                auto append = [&](const auto& item) {
                    if (!first) os << ", ";
                    first = false;
                    print_value(os, item);
                };
                (append(items), ...);
            }, val);
            os << ")";
        } else if constexpr (mcoplib_debug_detail::is_streamable<Value>::value) {
            os << val;
        } else {
            os << "<unsupported parameter type>";
        }
    }

    template <typename T>
    void log_argument(const char* arg_name, const T& arg_value, bool is_last) {
        std::cout << "  " << arg_name << " = ";
        print_value(std::cout, arg_value);
        if (!is_last) std::cout << ",\n";
    }
}

// ==========================================
// Part 2: 宏定义 (已扩展支持 20 个参数)
// ==========================================

// 1. 计数器宏：支持自动推导 0~20 个参数
#define GET_ARG_COUNT(...) GET_ARG_COUNT_INNER(__VA_ARGS__, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
#define GET_ARG_COUNT_INNER(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, _21, _22, _23, _24, _25, _26, _27, _28, _29, _30, _31, _32, _33, _34, _35, _36, _37, _38, _39, _40, _41, _42, _43, _44, _45, _46, _47, _48, _49, _50, _51, _52, _53, _54, _55, _56, _57, _58, _59, _60, _61, _62, _63, _64, N, ...) N

// 2. 拼接宏
#define CONCAT(A, B) CONCAT_INNER(A, B)
#define CONCAT_INNER(A, B) A ## B

// 3. 递归展开宏 (扩展至 20)
// 最后一个参数 (is_last=true)
#define FOR_EACH_1(x)      debug_utils::log_argument(#x, x, true);

// 中间参数 (is_last=false)，然后递归调用 N-1
#define FOR_EACH_2(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_1(__VA_ARGS__)
#define FOR_EACH_3(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_2(__VA_ARGS__)
#define FOR_EACH_4(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_3(__VA_ARGS__)
#define FOR_EACH_5(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_4(__VA_ARGS__)
#define FOR_EACH_6(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_5(__VA_ARGS__)
#define FOR_EACH_7(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_6(__VA_ARGS__)
#define FOR_EACH_8(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_7(__VA_ARGS__)
#define FOR_EACH_9(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_8(__VA_ARGS__)
#define FOR_EACH_10(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_9(__VA_ARGS__)
#define FOR_EACH_11(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_10(__VA_ARGS__)
#define FOR_EACH_12(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_11(__VA_ARGS__)
#define FOR_EACH_13(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_12(__VA_ARGS__)
#define FOR_EACH_14(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_13(__VA_ARGS__)
#define FOR_EACH_15(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_14(__VA_ARGS__)
#define FOR_EACH_16(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_15(__VA_ARGS__)
#define FOR_EACH_17(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_16(__VA_ARGS__)
#define FOR_EACH_18(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_17(__VA_ARGS__)
#define FOR_EACH_19(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_18(__VA_ARGS__)
#define FOR_EACH_20(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_19(__VA_ARGS__)
#define FOR_EACH_21(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_20(__VA_ARGS__)
#define FOR_EACH_22(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_21(__VA_ARGS__)
#define FOR_EACH_23(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_22(__VA_ARGS__)
#define FOR_EACH_24(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_23(__VA_ARGS__)
#define FOR_EACH_25(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_24(__VA_ARGS__)
#define FOR_EACH_26(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_25(__VA_ARGS__)
#define FOR_EACH_27(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_26(__VA_ARGS__)
#define FOR_EACH_28(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_27(__VA_ARGS__)
#define FOR_EACH_29(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_28(__VA_ARGS__)
#define FOR_EACH_30(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_29(__VA_ARGS__)
#define FOR_EACH_31(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_30(__VA_ARGS__)
#define FOR_EACH_32(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_31(__VA_ARGS__)
#define FOR_EACH_33(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_32(__VA_ARGS__)
#define FOR_EACH_34(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_33(__VA_ARGS__)
#define FOR_EACH_35(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_34(__VA_ARGS__)
#define FOR_EACH_36(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_35(__VA_ARGS__)
#define FOR_EACH_37(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_36(__VA_ARGS__)
#define FOR_EACH_38(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_37(__VA_ARGS__)
#define FOR_EACH_39(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_38(__VA_ARGS__)
#define FOR_EACH_40(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_39(__VA_ARGS__)
#define FOR_EACH_41(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_40(__VA_ARGS__)
#define FOR_EACH_42(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_41(__VA_ARGS__)
#define FOR_EACH_43(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_42(__VA_ARGS__)
#define FOR_EACH_44(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_43(__VA_ARGS__)
#define FOR_EACH_45(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_44(__VA_ARGS__)
#define FOR_EACH_46(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_45(__VA_ARGS__)
#define FOR_EACH_47(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_46(__VA_ARGS__)
#define FOR_EACH_48(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_47(__VA_ARGS__)
#define FOR_EACH_49(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_48(__VA_ARGS__)
#define FOR_EACH_50(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_49(__VA_ARGS__)
#define FOR_EACH_51(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_50(__VA_ARGS__)
#define FOR_EACH_52(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_51(__VA_ARGS__)
#define FOR_EACH_53(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_52(__VA_ARGS__)
#define FOR_EACH_54(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_53(__VA_ARGS__)
#define FOR_EACH_55(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_54(__VA_ARGS__)
#define FOR_EACH_56(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_55(__VA_ARGS__)
#define FOR_EACH_57(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_56(__VA_ARGS__)
#define FOR_EACH_58(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_57(__VA_ARGS__)
#define FOR_EACH_59(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_58(__VA_ARGS__)
#define FOR_EACH_60(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_59(__VA_ARGS__)
#define FOR_EACH_61(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_60(__VA_ARGS__)
#define FOR_EACH_62(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_61(__VA_ARGS__)
#define FOR_EACH_63(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_62(__VA_ARGS__)
#define FOR_EACH_64(x, ...) debug_utils::log_argument(#x, x, false); FOR_EACH_63(__VA_ARGS__)

// 4. 最终分发宏
#define FOR_EACH_(N, ...) CONCAT(FOR_EACH_, N)(__VA_ARGS__)
#define FOR_EACH(...) FOR_EACH_(GET_ARG_COUNT(__VA_ARGS__), __VA_ARGS__)

// 5. 用户接口宏
#define DEBUG_TRACE_PARAMS(...) \
    do { \
        if (debug_utils::should_trace(__func__)) { \
            std::cout << "[MCOP_DEBUG] Call: " << __func__ << "\n"; \
            FOR_EACH(__VA_ARGS__) \
            std::cout << std::endl; \
        } \
    } while (0)
