#pragma once

#include <torch/csrc/stable/tensor.h>

#include <optional>
#include <torch/all.h>

void topk_softmax(torch::stable::Tensor& topk_weights,
                  torch::stable::Tensor& topk_indices,
                  torch::stable::Tensor& token_expert_indices,
                  torch::stable::Tensor& gating_output, bool renormalize,
                  std::optional<torch::stable::Tensor> bias,
                  std::optional<torch::stable::Tensor> is_padding);

void topk_sigmoid(torch::stable::Tensor& topk_weights,
                  torch::stable::Tensor& topk_indices,
                  torch::stable::Tensor& token_expert_indices,
                  torch::stable::Tensor& gating_output, bool renormalize,
                  std::optional<torch::stable::Tensor> bias,
                  double routed_scaling_factor,
                  std::optional<torch::stable::Tensor> is_padding);

void topk_softplus_sqrt(torch::Tensor& topk_weights,
                        torch::Tensor& topk_indices,
                        torch::Tensor& token_expert_indices,
                        torch::Tensor& gating_output, bool renormalize,
                        double routed_scaling_factor,
                        const c10::optional<torch::Tensor>& correction_bias,
                        const c10::optional<torch::Tensor>& input_ids,
                        const c10::optional<torch::Tensor>& tid2eid,
                        const c10::optional<torch::Tensor>& is_padding,
                        const c10::optional<torch::Tensor>& bias_vl,
                        int64_t image_sentinel_lo);

void moe_sum(torch::stable::Tensor& input, torch::stable::Tensor& output,
             std::optional<torch::stable::Tensor> topk_ids,
             std::optional<torch::stable::Tensor> expert_map);

void moe_align_block_size(torch::Tensor topk_ids, int64_t num_experts,
                          int64_t block_size,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor experts_ids,
                          torch::Tensor num_tokens_post_pad,
                          std::optional<torch::Tensor> maybe_expert_map,
                          std::optional<torch::Tensor> scatter_idx);

// void fused_moe_kernel(const torch::Tensor& A, const torch::Tensor& B,
//                       const torch::Tensor& C, const torch::Tensor& topk_weights,
//                       const torch::Tensor& topk_ids,
//                       const torch::Tensor& sorted_token_ids,
//                       const torch::Tensor& expert_ids,
//                       const torch::Tensor& num_tokens_post_padded,
//                       bool mul_routed_weight, int64_t top_k,
//                       int64_t tileConfig);
void batched_moe_align_block_size(int64_t max_tokens_per_batch,
                                  int64_t block_size,
                                  torch::Tensor const& expert_num_tokens,
                                  torch::Tensor sorted_ids,
                                  torch::Tensor expert_ids,
                                  torch::Tensor num_tokens_post_pad);

void moe_lora_align_block_size(
    torch::Tensor topk_ids, torch::Tensor token_lora_mapping,
    int64_t num_experts, int64_t block_size, int64_t max_loras,
    int64_t max_num_tokens_padded, int64_t max_num_m_blocks,
    torch::Tensor sorted_token_ids, torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad, torch::Tensor adapter_enabled,
    torch::Tensor lora_ids,std::optional<torch::Tensor> maybe_expert_map);


bool moe_permute_unpermute_supported();

// int64_t moe_permute_sort_workspace_size(int64_t num_expanded_rows,
//                                         int64_t num_experts);

void shuffle_rows(const torch::Tensor& input_tensor,
                  const torch::Tensor& dst2src_map,
                  torch::Tensor& output_tensor);

std::tuple<torch::Tensor, torch::Tensor> grouped_topk(
    torch::Tensor const& scores, int64_t n_group, int64_t topk_group,
    int64_t topk, bool renormalize, double routed_scaling_factor,
    torch::Tensor const& bias, int64_t scoring_func);

#ifndef USE_ROCM
// DeepSeek V3 optimized router GEMM kernel for SM90+
// Computes output = mat_a @ mat_b.T where:
//   mat_a: [num_tokens, hidden_dim] in bf16
//   mat_b: [num_experts, hidden_dim] in bf16
//   output: [num_tokens, num_experts] in bf16 or fp32
// Supports num_tokens in [1, 16], num_experts in {256, 384}, hidden_dim = 7168
void dsv3_router_gemm(torch::Tensor& output,
                      const torch::Tensor& mat_a,
                      const torch::Tensor& mat_b);
#endif

void fused_globalize_align_block_size(
    torch::stable::Tensor topk_idx, torch::stable::Tensor psum,
    int64_t rank_expert_offset, int64_t global_num_experts,
    int64_t local_num_experts, int64_t block_size,
    torch::stable::Tensor sorted_ids, torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_pad,
    std::optional<torch::stable::Tensor> scatter_idx);
