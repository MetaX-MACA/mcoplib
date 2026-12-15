#pragma once
#include <ATen/ATen.h>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> fused_silu_mul_clamp_quant_int8(
    const at::Tensor& gate_up, double swiglu_limit);
