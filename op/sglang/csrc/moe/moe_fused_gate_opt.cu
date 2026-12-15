// 2025 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/MemoryOverlap.h>
#include <cmath>
#include <limits>
#include <torch/all.h>
#include "fused_moe_gate.cuh"
#include "mcoplib_ops_params_info.hpp"
#include "mcoplib_ops_params_dump.hpp"


int64_t fused_moe_gate_opt(
    torch::Tensor& gating_outputs, //[bs, num_experts], dtype=bf16
    torch::Tensor& correction_bias, //[num_experts], dtype=bf16
    torch::Tensor& out_routing_weights, //[bs, num_selected_experts], dtype=float
    torch::Tensor& out_selected_experts, //[bs, num_selected_experts], dtype=int32
    int64_t topk,
    bool renormalize,
    int64_t num_expert_group,
    int64_t topk_group,
    std::optional<int64_t> num_fused_shared_experts,
    std::optional<double>  routed_scaling_factor
) {

    DEBUG_TRACE_PARAMS(gating_outputs, correction_bias, out_routing_weights, out_selected_experts, topk, renormalize, num_expert_group, topk_group, num_fused_shared_experts, routed_scaling_factor);
    DEBUG_DUMP_PARAMS(gating_outputs, correction_bias, out_routing_weights, out_selected_experts, topk, renormalize, num_expert_group, topk_group, num_fused_shared_experts, routed_scaling_factor);
    TORCH_CHECK(gating_outputs.is_cuda() && correction_bias.is_cuda() &&
                out_routing_weights.is_cuda() && out_selected_experts.is_cuda(),
                "fused_moe_gate_opt: all tensors must be CUDA tensors");
    TORCH_CHECK(correction_bias.device() == gating_outputs.device() &&
                out_routing_weights.device() == gating_outputs.device() &&
                out_selected_experts.device() == gating_outputs.device(),
                "fused_moe_gate_opt: all tensors must be on the same device");
    TORCH_CHECK(gating_outputs.dim() == 2 && correction_bias.dim() == 1 &&
                out_routing_weights.dim() == 2 && out_selected_experts.dim() == 2,
                "fused_moe_gate_opt: expected gate/output matrices and a bias vector");
    TORCH_CHECK(gating_outputs.is_contiguous() && correction_bias.is_contiguous() &&
                out_routing_weights.is_contiguous() && out_selected_experts.is_contiguous(),
                "fused_moe_gate_opt: all tensors must be contiguous");
    const auto type = gating_outputs.scalar_type();
    TORCH_CHECK(type == at::kFloat || type == at::kHalf || type == at::kBFloat16,
                "fused_moe_gate_opt: gating_outputs must be float32, float16 or bfloat16");
    TORCH_CHECK(correction_bias.scalar_type() == type,
                "fused_moe_gate_opt: correction_bias dtype must match gating_outputs");
    TORCH_CHECK(out_routing_weights.scalar_type() == at::kFloat &&
                out_selected_experts.scalar_type() == at::kInt,
                "fused_moe_gate_opt: output weights must be float32 and indices int32");
    TORCH_CHECK(topk == 8 || topk == 9 || topk == 16,
                "fused_moe_gate_opt: expected topk = 8/9/16, got ", topk);
    // E192/E204 shared1 uses topk routed experts plus one appended shared slot.
    // Existing configurations retain their total-output topk convention.
    const int64_t shared_count = num_fused_shared_experts.value_or(0);
    TORCH_CHECK(gating_outputs.numel() <= std::numeric_limits<int>::max() &&
                gating_outputs.size(1) <= std::numeric_limits<int>::max(),
                "fused_moe_gate_opt: input exceeds int32 indexing limits");
    TORCH_CHECK(shared_count >= 0 && shared_count <= 2,
                "fused_moe_gate_opt: num_fused_shared_experts must be 0, 1 or 2");
    TORCH_CHECK(num_expert_group > 0 && topk_group > 0 && topk_group <= num_expert_group,
                "fused_moe_gate_opt: invalid expert group configuration");
    const double scaling = routed_scaling_factor.value_or(1.0);
    const float inverse_scaling = static_cast<float>(1.0 / scaling);
    TORCH_CHECK(std::isfinite(scaling) && scaling > 0.0 &&
                std::isfinite(inverse_scaling) && inverse_scaling > 0.0f,
                "fused_moe_gate_opt: routed_scaling_factor must be positive and finite with a representable float32 reciprocal");
    at::assert_no_overlap(out_routing_weights, gating_outputs);
    at::assert_no_overlap(out_routing_weights, correction_bias);
    at::assert_no_overlap(out_selected_experts, gating_outputs);
    at::assert_no_overlap(out_selected_experts, correction_bias);
    at::assert_no_overlap(out_routing_weights, out_selected_experts);


    const at::cuda::OptionalCUDAGuard device_guard(device_of(gating_outputs));
    const int dev = gating_outputs.get_device();
    const int grid = gating_outputs.size(0);
    const int num_experts = gating_outputs.size(1);
    const int num_shared_experts = shared_count;
    const double scale_factor = inverse_scaling;
    // Allocated only for a supported shared>1 launch. ATen's CUDA allocator and
    // generator support graph capture; there is no fixed batch-size limit.
    torch::Tensor shared_experts_ids;
    int* d_shared_experts_ids = nullptr;

#define LAUNCH_MOE_GATE(NUM_SHARED_EXPERTS, NUM_EXPERTS, NUM_EXPERT_GROUP, TOPK_GROUP, TOPK) \
    else if (num_shared_experts == NUM_SHARED_EXPERTS && num_expert_group == NUM_EXPERT_GROUP && topk_group == TOPK_GROUP && num_experts == NUM_EXPERTS) { \
        if (grid == 0) return 0; \
        if constexpr (NUM_SHARED_EXPERTS > 1) { \
            shared_experts_ids = at::randint(NUM_EXPERTS, NUM_EXPERTS + NUM_SHARED_EXPERTS, {grid}, gating_outputs.options().dtype(at::kInt)); \
            d_shared_experts_ids = shared_experts_ids.data_ptr<int>(); \
        } \
        int block = ((NUM_EXPERTS + 63) / 64) * 64;                                                                                                           \
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, gating_outputs.scalar_type(), "moe_gate fused_topk", [&]{                 \
            fused_mla::fused_topk<scalar_t, NUM_SHARED_EXPERTS, NUM_EXPERTS, NUM_EXPERT_GROUP, TOPK_GROUP, TOPK><<<grid, block, 0, at::cuda::getCurrentCUDAStream(dev)>>>(\
                (const scalar_t*)gating_outputs.data_ptr<scalar_t>(),   \
                (const scalar_t*)correction_bias.data_ptr<scalar_t>(),  \
                (float*)out_routing_weights.data_ptr(),                 \
                (int32_t*)out_selected_experts.data_ptr(),              \
                renormalize,                                            \
                scale_factor,                                           \
                d_shared_experts_ids);                                  \
        });                                                             \
    }

    if (false) {
    }
    // TopK=8, 无共享专家配置 (按专家数排序)
    LAUNCH_MOE_GATE(0, 160, 1, 1, 8)
    LAUNCH_MOE_GATE(0, 192, 1, 1, 8)
    LAUNCH_MOE_GATE(0, 204, 1, 1, 8)
    LAUNCH_MOE_GATE(0, 224, 1, 1, 8)
    LAUNCH_MOE_GATE(0, 256, 8, 4, 8)
    LAUNCH_MOE_GATE(0, 256, 1, 1, 8)
    LAUNCH_MOE_GATE(0, 320, 1, 1, 8)
    LAUNCH_MOE_GATE(0, 384, 1, 1, 8)
    LAUNCH_MOE_GATE(0, 448, 1, 1, 8)
    LAUNCH_MOE_GATE(0, 288, 1, 1, 8)
    // TopK=16, 无共享专家配置 (kimi-k3 896 专家)
    LAUNCH_MOE_GATE(0, 896, 1, 1, 16)
    // Runtime topk=8: 8 routed experts + 1 shared expert (9 output slots).
    LAUNCH_MOE_GATE(1, 192, 1, 1, 9)
    LAUNCH_MOE_GATE(1, 204, 1, 1, 9)
    LAUNCH_MOE_GATE(1, 224, 1, 1, 9)
    // TopK=9, 1个共享专家配置 (按专家数排序)
    LAUNCH_MOE_GATE(1, 160, 1, 1, 9)

    LAUNCH_MOE_GATE(1, 256, 1, 1, 9)

    LAUNCH_MOE_GATE(1, 256, 8, 4, 9)
    LAUNCH_MOE_GATE(1, 320, 1, 1, 9)
    LAUNCH_MOE_GATE(1, 384, 1, 1, 9)
    LAUNCH_MOE_GATE(1, 448, 1, 1, 9)
    // TopK=9, 2个共享专家配置 (按专家数排序)
    LAUNCH_MOE_GATE(2, 256, 8, 4, 9)
    LAUNCH_MOE_GATE(2, 320, 1, 1, 9)
    LAUNCH_MOE_GATE(2, 384, 1, 1, 9)
    LAUNCH_MOE_GATE(2, 448, 1, 1, 9)
    else {
        TORCH_CHECK(false, "Invalid arguments with TOPK = ", topk, ", NUM_EXPERT_GROUP = ", num_expert_group, ", TOPK_GROUP = ", topk_group, ", NUM_EXPERTS = ", num_experts, ", NUM_SHARED_EXPERTS = ", num_shared_experts);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return 0;
}