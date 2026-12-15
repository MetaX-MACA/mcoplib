#pragma once

#include <stdexcept>
#include <cstdint>
#include <string>
#include <optional>
#include <tuple>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/device.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/HeaderOnlyArrayRef.h>
#include <torch/headeronly/util/Exception.h>


#include <vector>
#include <torch/csrc/stable/ops.h>
inline torch::stable::Tensor weak_ref_tensor(torch::stable::Tensor& tensor) {
  // Preserve the non-owning alias: this tensor must not keep the input alive.
  STD_TORCH_CHECK(tensor.is_cuda(), "Tensor must be on CUDA device");
  void* data_ptr = tensor.mutable_data_ptr();
  auto sizes = tensor.sizes();
  auto strides = tensor.strides();
  auto new_tensor = torch::stable::from_blob(
      data_ptr, sizes, strides, tensor.device(), tensor.scalar_type());
  return new_tensor;
}

void paged_attention_v1(
    torch::stable::Tensor& out, torch::stable::Tensor& query, torch::stable::Tensor& key_cache,
    torch::stable::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::stable::Tensor& block_tables, torch::stable::Tensor& seq_lens, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::stable::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::stable::Tensor& k_scale,
    torch::stable::Tensor& v_scale, const int64_t tp_rank,
    const int64_t blocksparse_local_blocks,
    const int64_t blocksparse_vert_stride, const int64_t blocksparse_block_size,
    const int64_t blocksparse_head_sliding_step);

void paged_attention_v2(
    torch::stable::Tensor& out, torch::stable::Tensor& exp_sums, torch::stable::Tensor& max_logits,
    torch::stable::Tensor& tmp_out, torch::stable::Tensor& query, torch::stable::Tensor& key_cache,
    torch::stable::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::stable::Tensor& block_tables, torch::stable::Tensor& seq_lens, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::stable::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::stable::Tensor& k_scale,
    torch::stable::Tensor& v_scale, const int64_t tp_rank,
    const int64_t blocksparse_local_blocks,
    const int64_t blocksparse_vert_stride, const int64_t blocksparse_block_size,
    const int64_t blocksparse_head_sliding_step);

void merge_attn_states(
    torch::stable::Tensor& output, std::optional<torch::stable::Tensor> output_lse,
    const torch::stable::Tensor& prefix_output, const torch::stable::Tensor& prefix_lse,
    const torch::stable::Tensor& suffix_output, const torch::stable::Tensor& suffix_lse,
    const std::optional<int64_t> prefill_tokens_with_context,
    const std::optional<torch::stable::Tensor>& output_scale = std::nullopt);

void rms_norm(torch::stable::Tensor& out, torch::stable::Tensor& input,
              std::optional<torch::stable::Tensor> weight, double epsilon,
              bool zero_centered = false);
void fused_add_rms_norm(torch::stable::Tensor& input,     // [..., hidden_size]
                        torch::stable::Tensor& residual,  // [..., hidden_size]
                        std::optional<torch::stable::Tensor> weight,
                        double epsilon, bool zero_centered = false);
// Separate op: input_inplace and out independently select normalization outputs.
void fused_add_rms_norm_out(torch::stable::Tensor& input,
                            torch::stable::Tensor& residual,
                            std::optional<torch::stable::Tensor> weight,
                            double epsilon, bool zero_centered = false,
                            std::optional<torch::stable::Tensor> out = std::nullopt,
                            bool input_inplace = true);
                            
void fused_qk_norm_rope(torch::stable::Tensor& qkv, int64_t num_heads_q,
                        int64_t num_heads_k, int64_t num_heads_v,
                        int64_t head_dim, double eps, torch::stable::Tensor& q_weight,
                        torch::stable::Tensor& k_weight, torch::stable::Tensor& cos_sin_cache,
                        bool is_neox, torch::stable::Tensor& position_ids,
                        int64_t forced_token_heads_per_warp);

std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor>
step5_fused_qk_norm_rope(
    const torch::stable::Tensor& qkv, const torch::stable::Tensor& q_weight,
    const torch::stable::Tensor& k_weight, const torch::stable::Tensor& cos,
    const torch::stable::Tensor& sin, const torch::stable::Tensor& positions,
    int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
    int64_t rotary_pairs, double eps, double norm_weight_bias,
    const std::optional<torch::stable::Tensor>& q_out,
    const std::optional<torch::stable::Tensor>& k_out,
    const std::optional<torch::stable::Tensor>& v_out);

// Mutates q_out and kv_cache; returns a fresh empty ordering dependency.
torch::stable::Tensor step5_fused_qk_norm_rope_fp8_cache(
    const torch::stable::Tensor& qkv, const torch::stable::Tensor& q_weight,
    const torch::stable::Tensor& k_weight, const torch::stable::Tensor& cos,
    const torch::stable::Tensor& sin, const torch::stable::Tensor& positions,
    const torch::stable::Tensor& slot_mapping,
    const torch::stable::Tensor& q_scale, const torch::stable::Tensor& k_scale,
    const torch::stable::Tensor& v_scale, torch::stable::Tensor& q_out,
    torch::stable::Tensor& kv_cache, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t rotary_pairs, bool prefill, double eps, double norm_weight_bias);

// Stable ABI boxed entry avoids per-input shared_ptr allocations.
void step5_fp8_cache_boxed(StableIValue* stack, uint64_t n, uint64_t outputs);

void fused_deepseek_v4_kv_rope_insert(
    torch::stable::Tensor const& kv, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> fp8_scale, bool kv_mxfp8);
                        
torch::stable::Tensor fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    torch::stable::Tensor const& q_in, torch::stable::Tensor const& kv,
    torch::stable::Tensor& k_cache, torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, int64_t q_head_padded,
    double eps, int64_t cache_block_size, bool apply_q_norm, bool kv_mxfp8,
    bool apply_q_rope, bool is_q_interleaved);

void fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_out(
    torch::stable::Tensor const& q_in, torch::stable::Tensor const& kv,
    torch::stable::Tensor& q_out, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, int64_t q_head_padded,
    double eps, int64_t cache_block_size);

// Metax-added: same as above, but the KV NoPE plane is quantized with plain
// symmetric int8 (absmax/127, fp32 per-tile scale) instead of UE8M0 FP8, for
// the SWA int8 cache path.
torch::stable::Tensor fused_deepseek_v4_qnorm_rope_kv_rope_int8_insert(
    torch::stable::Tensor const& q_in, torch::stable::Tensor const& kv, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, int64_t q_head_padded, double eps,
    int64_t cache_block_size);

torch::stable::Tensor fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert(
    const torch::stable::Tensor& q_in, const torch::stable::Tensor& kv, torch::stable::Tensor& k_cache,
    const torch::stable::Tensor& slot_mapping, const torch::stable::Tensor& position_ids,
    const torch::stable::Tensor& cos_sin_cache, int64_t q_head_padded, double eps,
    int64_t cache_block_size,  bool apply_q_norm);

void fused_deepseek_v4_qnorm_rope_kv_rope_insert(
    torch::stable::Tensor& q, torch::stable::Tensor const& kv, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, double eps, int64_t cache_block_size);

void fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    torch::stable::Tensor& q, torch::stable::Tensor const& kv,
    torch::stable::Tensor& k_cache, torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, double eps,
    int64_t cache_block_size, bool apply_q_norm);

void fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
    torch::stable::Tensor const& q, torch::stable::Tensor const& kv,
    torch::stable::Tensor& q_fp8, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache,
    torch::stable::Tensor const& fp8_scale,
    torch::stable::Tensor const& q_fp8_scale_inv, double eps,
    int64_t cache_block_size, bool apply_q_norm);
    
void apply_repetition_penalties_(torch::stable::Tensor& logits,
                                 const torch::stable::Tensor& prompt_mask,
                                 const torch::stable::Tensor& output_mask,
                                 const torch::stable::Tensor& repetition_penalties);

void top_k_per_row_prefill(const torch::stable::Tensor& logits,
                           const torch::stable::Tensor& rowStarts,
                           const torch::stable::Tensor& rowEnds, torch::stable::Tensor& indices,
                           int64_t numRows, int64_t stride0, int64_t stride1,
                           int64_t topK);

void top_k_per_row_decode(const torch::stable::Tensor& logits, int64_t next_n,
                          const torch::stable::Tensor& seqLens, torch::stable::Tensor& indices,
                          int64_t numRows, int64_t stride0, int64_t stride1,
                          int64_t topK);

void select_candidate_blocks(torch::stable::Tensor logits,
                             std::optional<torch::stable::Tensor> starts,
                             torch::stable::Tensor ends, int64_t topk_blocks,
                             int64_t block_size, torch::stable::Tensor out,
                             int64_t row_repeat);

void apply_candidate_mask(torch::stable::Tensor logits,
                          std::optional<torch::stable::Tensor> starts,
                          torch::stable::Tensor ends, torch::stable::Tensor candidates,
                          int64_t block_size, int64_t row_repeat);

void persistent_topk(const torch::stable::Tensor& logits, const torch::stable::Tensor& lengths,
                     torch::stable::Tensor& output, torch::stable::Tensor& workspace, int64_t k,
                     int64_t max_seq_len);

torch::stable::Tensor region_topk_ids(const torch::stable::Tensor& logits,
                              const torch::stable::Tensor& lengths, int64_t topk);

void prepare_topk_scores(const torch::stable::Tensor& scores_in,
                         const torch::stable::Tensor& summary_valid,
                         const torch::stable::Tensor& row_starts,
                         const torch::stable::Tensor& row_ends,
                         torch::stable::Tensor& scores_out,
                         int64_t num_regions,
                         int64_t padded_regions,
                         bool has_summary_valid);

void stable_topk_gathered(torch::stable::Tensor gathered, torch::stable::Tensor out,
                          int64_t topk);

void fused_unpack(const torch::stable::Tensor& packed,
                  int64_t topk, int64_t n,
                    torch::stable::Tensor& topk_weights,
                    torch::stable::Tensor& topk_ids,
                    torch::stable::Tensor& scale);

void rms_norm_static_fp8_quant(torch::stable::Tensor& out, torch::stable::Tensor& input,
                               torch::stable::Tensor& weight, torch::stable::Tensor& scale,
                               double epsilon);

void fused_add_rms_norm_static_fp8_quant(torch::stable::Tensor& out,
                                         torch::stable::Tensor& input,
                                         torch::stable::Tensor& residual,
                                         torch::stable::Tensor& weight,
                                         torch::stable::Tensor& scale, double epsilon);

void rms_norm_dynamic_per_token_quant(torch::stable::Tensor& out,
                                      torch::stable::Tensor const& input,
                                      torch::stable::Tensor const& weight,
                                      torch::stable::Tensor& scales,
                                      double const epsilon,
                                      std::optional<torch::stable::Tensor> scale_ub,
                                      std::optional<torch::stable::Tensor> residual);

void rms_norm_per_block_quant(torch::stable::Tensor& out, torch::stable::Tensor const& input,
                              torch::stable::Tensor const& weight,
                              torch::stable::Tensor& scales, double const epsilon,
                              std::optional<torch::stable::Tensor> scale_ub,
                              std::optional<torch::stable::Tensor> residual,
                              int64_t group_size, bool is_scale_transposed);

void silu_and_mul_per_block_quant(torch::stable::Tensor& out,
                                  torch::stable::Tensor const& input,
                                  torch::stable::Tensor& scales, int64_t group_size,
                                  std::optional<torch::stable::Tensor> scale_ub,
                                  bool is_scale_transposed);
// SwiGLU-step + per-group quant:
//   result = min(SiLU_alpha(gate), limit) * (clamp(up, -limit, limit) + beta)
// with SiLU_alpha(x) = x * sigmoid(alpha * x). Supports FP8-e4m3fn and INT8
// output; group_size 64/128; scales [M, ceil(H/gs)] or transposed [G, M].
void swiglu_step_and_mul_per_block_quant(
    torch::stable::Tensor& out, torch::stable::Tensor const& input, double limit,
    torch::stable::Tensor& scales, int64_t group_size,
    std::optional<torch::stable::Tensor> scale_ub, bool is_scale_transposed,
    double alpha = 1.0, double beta = 0.0);
    

void rotary_embedding(torch::stable::Tensor& positions, torch::stable::Tensor& query,
                      std::optional<torch::stable::Tensor> key, int64_t head_size,
                      torch::stable::Tensor& cos_sin_cache, bool is_neox,
                      int64_t rope_dim_offset, bool inverse);

void batched_rotary_embedding(torch::stable::Tensor& positions, torch::stable::Tensor& query,
                              std::optional<torch::stable::Tensor> key,
                              int64_t head_size, torch::stable::Tensor& cos_sin_cache,
                              bool is_neox, int64_t rot_dim,
                              torch::stable::Tensor& cos_sin_cache_offsets);

// Only t < counts[e] is written; FP32 scales have stride (T*G, 1, T).
std::tuple<torch::stable::Tensor, torch::stable::Tensor>
masked_m_swiglustep_mul_per_block_quant(
    const torch::stable::Tensor& y, const torch::stable::Tensor& counts,
    double limit, int64_t group_size, int64_t shared_expert,
    std::optional<double> shared_limit);

void persistent_masked_m_silu_mul_quant(
    const torch::stable::Tensor& input,              // (E, T, 2*H)
    const torch::stable::Tensor& tokens_per_expert,  // (E)
    torch::stable::Tensor& y_q,                      // (E, T, H) [OUT]
    torch::stable::Tensor& y_s,  // (E, T, H//group_size) [OUT]
    bool use_ue8m0);

// SwiGLU-step variant: Gate_act = min(SiLU(gate), limit);
// Up_act = clip(up, -limit, limit); Result = Gate_act * Up_act.
// limit is a scalar tensor (bf16 or fp32).
void persistent_masked_m_swiglu_mul_quant(
    const torch::stable::Tensor& input,              // (E, T, 2*H)
    const torch::stable::Tensor& tokens_per_expert,  // (E)
    torch::stable::Tensor& y_q,                      // (E, T, H) [OUT]
    torch::stable::Tensor& y_s,  // (E, T, H//group_size) [OUT]
    const torch::stable::Tensor& limit,              // scalar tensor (bf16 or fp32)
    bool use_ue8m0);
    

void silu_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input);

void silu_and_mul_clamp(torch::stable::Tensor& out, torch::stable::Tensor& input, double limit,
                        double alpha = 1.0, double beta = 0.0,
                        bool step4 = false);

void silu_and_mul_quant(torch::stable::Tensor& out, torch::stable::Tensor& input,
                        torch::stable::Tensor& scale);

void mul_and_silu(torch::stable::Tensor& out, torch::stable::Tensor& input);

void gelu_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input);

void gelu_tanh_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input);

void fatrelu_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input,
                     double threshold);

void swigluoai_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input,
                       double alpha = 1.702, double limit = 7.0);

void situ_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input, double beta = 1.0,
    double linear_beta = -1.0);
void situ_and_mul_quant(
    torch::stable::Tensor& out, torch::stable::Tensor& scale,
    torch::stable::Tensor& input, double beta = 1.0, double linear_beta = -1.0,
    int64_t group_size = 0,
    std::optional<torch::stable::Tensor> num_valid_tokens = std::nullopt,
    int64_t topk = 1);
void masked_situ_and_mul(torch::stable::Tensor& out,
                         torch::stable::Tensor& input,
                         const torch::stable::Tensor& expert_num_tokens,
                         double beta = 1.0, double linear_beta = -1.0);
void masked_moe_activation(torch::stable::Tensor& out,
                           torch::stable::Tensor& input,
                           const torch::stable::Tensor& valid_token_counts,
                           const std::string& activation,
                           double clamp_limit = 0.0, double alpha = 1.0,
                           double beta = 0.0, double situ_beta = 1.0,
                           double situ_linear_beta = -1.0);

void gelu_new(torch::stable::Tensor& out, torch::stable::Tensor& input);

void gelu_fast(torch::stable::Tensor& out, torch::stable::Tensor& input);

void gelu_quick(torch::stable::Tensor& out, torch::stable::Tensor& input);

void relu_squared(torch::stable::Tensor& out, torch::stable::Tensor& input);

// Returns a CUDA (UVA) view of a CPU tensor. The backing host buffer is kept
// alive by the op itself, because torch's stable from_blob() has no deleter
// overload before 2.11.
torch::stable::Tensor get_cuda_view_from_cpu_tensor(
    torch::stable::Tensor& cpu_tensor);


torch::stable::Tensor awq_gemm(torch::stable::Tensor _in_feats, torch::stable::Tensor _kernel,
                       torch::stable::Tensor _scaling_factors, torch::stable::Tensor _zeros,
                       int64_t split_k_iters, torch::stable::Tensor _temp_space,
                       bool dtype_bf16);

torch::stable::Tensor awq_dequantize(torch::stable::Tensor _kernel,
                             torch::stable::Tensor _scaling_factors,
                             torch::stable::Tensor _zeros, int64_t split_k_iters,
                             int64_t thx, int64_t thy);

torch::stable::Tensor awq_to_gptq_4bit(torch::stable::Tensor qweight);

torch::stable::Tensor permute_cols(torch::stable::Tensor const& A, torch::stable::Tensor const& perm);

torch::stable::Tensor ggml_dequantize(torch::stable::Tensor W, int64_t type, int64_t m,
                              int64_t n,
                              std::optional<torch::headeronly::ScalarType> const& dtype);

torch::stable::Tensor ggml_mul_mat_vec_a8(torch::stable::Tensor W, torch::stable::Tensor X,
                                  int64_t type, int64_t row);

torch::stable::Tensor ggml_mul_mat_a8(torch::stable::Tensor W, torch::stable::Tensor X, int64_t type,
                              int64_t row);

torch::stable::Tensor ggml_moe_a8(torch::stable::Tensor X, torch::stable::Tensor W,
                          torch::stable::Tensor sorted_token_ids,
                          torch::stable::Tensor expert_ids,
                          torch::stable::Tensor num_tokens_post_padded, int64_t type,
                          int64_t row, int64_t top_k, int64_t tokens);

torch::stable::Tensor ggml_moe_a8_vec(torch::stable::Tensor X, torch::stable::Tensor W,
                              torch::stable::Tensor topk_ids, int64_t top_k,
                              int64_t type, int64_t row, int64_t tokens);

int64_t ggml_moe_get_block_size(int64_t type);

// void scaled_fp4_quant(torch::stable::Tensor& output, torch::stable::Tensor const& input,
//                       torch::stable::Tensor& output_scale,
//                       torch::stable::Tensor const& input_scale);

void scaled_fp4_experts_quant(
    torch::stable::Tensor& output, torch::stable::Tensor& output_scale,
    torch::stable::Tensor const& input, torch::stable::Tensor const& input_global_scale,
    torch::stable::Tensor const& input_offset_by_experts,
    torch::stable::Tensor const& output_scale_offset_by_experts);

void static_scaled_int8_quant(torch::stable::Tensor& out, torch::stable::Tensor const& input,
                              torch::stable::Tensor const& scale,
                              std::optional<torch::stable::Tensor> const& azp);

void dynamic_scaled_int8_quant(torch::stable::Tensor& out, torch::stable::Tensor const& input,
                               torch::stable::Tensor& scales,
                               std::optional<torch::stable::Tensor> const& azp);

torch::stable::Tensor gptq_gemm(
    torch::stable::Tensor a, torch::stable::Tensor b_q_weight,
    torch::stable::Tensor b_gptq_qzeros, torch::stable::Tensor b_gptq_scales,
    bool use_exllama, bool use_v2_format, int64_t bit);

void gptq_shuffle(torch::stable::Tensor q_weight, torch::stable::Tensor q_perm, int64_t bit);

torch::stable::Tensor stable_topk_from_gathered_candidates(
    torch::stable::Tensor gathered, int64_t topk,
    std::optional<torch::stable::Tensor> out = std::nullopt);

void static_scaled_fp8_quant(
    torch::stable::Tensor& out, torch::stable::Tensor const& input, torch::stable::Tensor const& scale,
    std::optional<torch::headeronly::IntHeaderOnlyArrayRef> group_shape = std::nullopt);

void dynamic_scaled_fp8_quant(torch::stable::Tensor& out, torch::stable::Tensor const& input,
                              torch::stable::Tensor& scale);

void dynamic_per_token_scaled_fp8_quant(
    torch::stable::Tensor& out, torch::stable::Tensor const& input, torch::stable::Tensor& scale,
    std::optional<torch::stable::Tensor> const& scale_ub);

void per_token_group_quant_fp8(const torch::stable::Tensor& input,
                               torch::stable::Tensor& output_q,
                               torch::stable::Tensor& output_s,
                               int64_t group_size, double eps, double fp8_min,
                               double fp8_max, bool scale_ue8m0,
                               bool dummy_is_scale_transposed,
                               bool dummy_is_tma_aligned);

// Fused activation quantisation + DeepGEMM-compatible UE8M0-packed scales.
void per_token_group_quant_8bit_packed(const torch::stable::Tensor& input,
                                       torch::stable::Tensor& output_q,
                                       torch::stable::Tensor& output_s_packed,
                                       int64_t group_size, double eps,
                                       double min_8bit, double max_8bit);
void per_token_group_quant_int8(const torch::stable::Tensor& input,
                                torch::stable::Tensor& output_q,
                                torch::stable::Tensor& output_s,
                                int64_t group_size, double eps, double int8_min,
                                double int8_max);

void selective_scan_fwd(
    const torch::stable::Tensor& u, const torch::stable::Tensor& delta,
    const torch::stable::Tensor& A, const torch::stable::Tensor& B,
    const torch::stable::Tensor& C,
    const std::optional<torch::stable::Tensor>& D_,
    const std::optional<torch::stable::Tensor>& z_,
    const std::optional<torch::stable::Tensor>& delta_bias_,
    bool delta_softplus,
    const std::optional<torch::stable::Tensor>& query_start_loc,
    const std::optional<torch::stable::Tensor>& cache_indices,
    const std::optional<torch::stable::Tensor>& has_initial_state,
    const torch::stable::Tensor& ssm_states, int64_t null_block_id,
    int64_t block_size,
    const std::optional<torch::stable::Tensor>& block_idx_first_scheduled_token,
    const std::optional<torch::stable::Tensor>& block_idx_last_scheduled_token,
    const std::optional<torch::stable::Tensor>& initial_state_idx,
    const std::optional<torch::stable::Tensor>& cu_chunk_seqlen,
    const std::optional<torch::stable::Tensor>& last_chunk_indices);

void dsv3_fused_a_gemm(torch::stable::Tensor& output, torch::stable::Tensor const& mat_a,
                       torch::stable::Tensor const& mat_b, bool enable_pdl);

void fp32_router_gemm(torch::stable::Tensor& output, torch::stable::Tensor const& mat_a,
                      torch::stable::Tensor const& mat_b);

// Todo:PTX2CPP，minimax_reduce_rms_kernel中有两个device函数依赖PTX
torch::stable::Tensor minimax_allreduce_rms(torch::stable::Tensor const& input,
                                    torch::stable::Tensor const& norm_weight,
                                    torch::stable::Tensor workspace, int64_t const rank,
                                    int64_t const nranks, double const eps);
std::tuple<torch::stable::Tensor, torch::stable::Tensor> minimax_allreduce_rms_qk(
    torch::stable::Tensor qkv, torch::stable::Tensor const& norm_weight_q,
    torch::stable::Tensor const& norm_weight_k, torch::stable::Tensor workspace,
    int64_t const q_size, int64_t const kv_size, int64_t const rank,
    int64_t const nranks, double const eps);

void concat_and_cache_mla_grouped(
    torch::stable::Tensor& kv_c, torch::stable::Tensor& k_pe,
    torch::stable::Tensor& kv_cache_ptrs, torch::stable::Tensor& slot_mapping,
    int64_t block_size, int64_t block_stride, int64_t entry_stride,
    std::optional<torch::stable::Tensor> kv_scales,
    const std::string& kv_cache_dtype);

#ifndef USE_ROCM
// HiSparse kernels use raw PTX in the row copy; CUDA-only.
void hisparse_resolve_residency(
    torch::stable::Tensor const& host_cache, torch::stable::Tensor& hot_cache,
    torch::stable::Tensor const& hot_block_table,
    torch::stable::Tensor const& global_indices,
    torch::stable::Tensor& hot_indices,
    torch::stable::Tensor& device_global_indices,
    torch::stable::Tensor& lru_slots,
    std::optional<torch::stable::Tensor> const& request_state_indices,
    int64_t region_stride, int64_t max_union_rows,
    std::optional<torch::stable::Tensor> const& miss_mask,
    std::optional<torch::stable::Tensor> const& stats,
    std::optional<torch::stable::Tensor> const& attention_indices,
    int64_t attention_block_stride,
    std::optional<torch::stable::Tensor> const& request_ids,
    std::optional<torch::stable::Tensor> const& source_block_table,
    int64_t source_block_size,
    std::optional<torch::stable::Tensor> const& resolved_global_indices,
    std::optional<torch::stable::Tensor> const& valid_counts,
    std::optional<torch::stable::Tensor> const& swap_host_physical_rows,
    std::optional<torch::stable::Tensor> const& swap_device_physical_rows,
    std::optional<torch::stable::Tensor> const& swap_counts,
    std::optional<torch::stable::Tensor> const& resident_block_table,
    int64_t resident_block_size, int64_t resident_null_block);

void hisparse_invalidate_written_slots(
    torch::stable::Tensor& device_global_indices,
    torch::stable::Tensor const& request_state_indices,
    torch::stable::Tensor const& req_id_per_token,
    torch::stable::Tensor const& written_slots);

void hisparse_gather_plan(
    torch::stable::Tensor const& host_cache, torch::stable::Tensor& hot_cache,
    torch::stable::Tensor const& global_indices,
    torch::stable::Tensor const& hot_indices,
    torch::stable::Tensor const& miss_mask,
    std::optional<torch::stable::Tensor> const& request_state_indices,
    std::optional<torch::stable::Tensor> const& attention_indices,
    int64_t attention_block_stride);

void hisparse_gather_compact(torch::stable::Tensor const& host_cache,
                             torch::stable::Tensor& hot_cache,
                             torch::stable::Tensor const& miss_global_indices,
                             torch::stable::Tensor const& miss_hot_indices,
                             torch::stable::Tensor const& miss_counts);

#endif  // !USE_ROCM

// Horizontally-fused MiniMax-M3 QK-norm + partial NeoX RoPE (+ optional KV /
// index-cache insert). Dense layer: norm+RoPE only; sparse layer: also packs
// the index branch and scatters k/v/index_k into their paged caches.
void fused_minimax_m3_qknorm_rope_kv_insert(
    torch::stable::Tensor& qkv, torch::stable::Tensor const& q_norm_weight,
    torch::stable::Tensor const& k_norm_weight,
    torch::stable::Tensor const& cos_sin_cache,
    torch::stable::Tensor const& positions, int64_t num_heads,
    int64_t num_kv_heads, int64_t rotary_dim, double eps,
    std::optional<torch::stable::Tensor> index_q_norm_weight,
    std::optional<torch::stable::Tensor> index_k_norm_weight,
    int64_t num_index_heads, std::optional<torch::stable::Tensor> slot_mapping,
    std::optional<torch::stable::Tensor> index_slot_mapping,
    std::optional<torch::stable::Tensor> kv_cache,
    std::optional<torch::stable::Tensor> index_cache, int64_t block_size,
    std::optional<torch::stable::Tensor> q_out,
    std::optional<torch::stable::Tensor> index_q_out,
    const std::string& kv_cache_dtype, bool skip_index_branch,
    std::optional<torch::stable::Tensor> q_fp8_out, double q_fp8_scale,
    std::optional<torch::stable::Tensor> kv_k_scale,
    std::optional<torch::stable::Tensor> kv_v_scale, bool write_qkv);

// MiniMax-M3 DSpark draft: Gemma k-norm + partial NeoX RoPE + K/V cache insert
// for every draft layer's context K/V in one launch.
void fused_minimax_m3_dspark_context_kv(
    torch::stable::Tensor const& all_kv,
    torch::stable::Tensor const& k_norm_weight,
    torch::stable::Tensor const& cos_sin_cache,
    torch::stable::Tensor const& positions,
    torch::stable::Tensor const& slot_mapping, torch::stable::Tensor& kv_cache,
    torch::stable::Tensor const& cache_offsets,
    torch::stable::Tensor const& k_scale,
    torch::stable::Tensor const& scale_offsets, int64_t rotary_dim, double eps,
    const std::string& kv_cache_dtype);

void fused_kimi_k3_mla_key_concat_kv_cache_insert(
    torch::stable::Tensor& q, torch::stable::Tensor const& k_nope,
    torch::stable::Tensor const& k_pe, torch::stable::Tensor const& kv_c_normed,
    torch::stable::Tensor& k_out, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_key_concat_ds_mla_insert(
    torch::stable::Tensor& q, torch::stable::Tensor const& k_nope,
    torch::stable::Tensor const& k_pe, torch::stable::Tensor const& kv_c_normed,
    torch::stable::Tensor& k_out, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_kv_concat(torch::stable::Tensor const& k_nope,
                                 torch::stable::Tensor const& k_pe,
                                 torch::stable::Tensor& k_out);

void fused_kimi_k3_mla_kv_concat_quant_fp8(torch::stable::Tensor const& k_nope,
                                           torch::stable::Tensor const& k_pe,
                                           torch::stable::Tensor const& v,
                                           torch::stable::Tensor& k_fp8,
                                           torch::stable::Tensor& v_fp8);

void fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert(
    torch::stable::Tensor const& q, torch::stable::Tensor const& k_nope,
    torch::stable::Tensor const& k_pe, torch::stable::Tensor const& kv_c_normed,
    torch::stable::Tensor const& v, torch::stable::Tensor& q_fp8,
    torch::stable::Tensor& k_fp8, torch::stable::Tensor& v_fp8,
    torch::stable::Tensor& k_cache, torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& q_scale_inv,
    torch::stable::Tensor const& k_scale_inv,
    torch::stable::Tensor const& v_scale_inv,
    torch::stable::Tensor const& cache_scale_inv, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(
    torch::stable::Tensor const& ql_nope, torch::stable::Tensor const& q_pe,
    torch::stable::Tensor const& kv_c_normed, torch::stable::Tensor const& k_pe,
    torch::stable::Tensor& mqa_q, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert(
    torch::stable::Tensor const& ql_nope, torch::stable::Tensor const& q_pe,
    torch::stable::Tensor const& kv_c_normed, torch::stable::Tensor const& k_pe,
    torch::stable::Tensor& mqa_q, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& q_scale_inv,
    torch::stable::Tensor const& cache_scale_inv, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_decode_q_concat_ds_mla_insert(
    torch::stable::Tensor const& ql_nope, torch::stable::Tensor const& q_pe,
    torch::stable::Tensor const& kv_c_normed, torch::stable::Tensor const& k_pe,
    torch::stable::Tensor& mqa_q, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

#ifdef VLLM_ENABLE_FUSED_KDA_DECODE
void fused_kda_decode(
    torch::stable::Tensor const& x, torch::stable::Tensor const& weight,
    std::optional<torch::stable::Tensor> bias,
    torch::stable::Tensor& conv_state, torch::stable::Tensor const& raw_g,
    torch::stable::Tensor const& raw_beta, torch::stable::Tensor const& a_log,
    torch::stable::Tensor const& dt_bias,
    torch::stable::Tensor const& state_indices, torch::stable::Tensor& state,
    torch::stable::Tensor& out, std::optional<double> lower_bound,
    std::optional<torch::stable::Tensor> output_gate,
    std::optional<torch::stable::Tensor> norm_weight, double norm_eps);

#endif

#ifdef VLLM_ENABLE_FUSED_GDN_DECODE
void fused_gdn_decode_post_conv_mtp(
    torch::stable::Tensor const& mixed_qkv, torch::stable::Tensor const& a,
    torch::stable::Tensor const& b, torch::stable::Tensor const& a_log,
    torch::stable::Tensor const& dt_bias,
    torch::stable::Tensor const& state_indices,
    torch::stable::Tensor const& cu_seqlens,
    torch::stable::Tensor const& num_accepted_tokens,
    torch::stable::Tensor& state, torch::stable::Tensor const& output_gate,
    torch::stable::Tensor const& norm_weight, torch::stable::Tensor& out,
    double scale, double norm_eps, const std::string& output_gate_activation);

#endif

#ifdef VLLM_ENABLE_BEAM_KERNELS
void beam_allreduce_norm(
    torch::stable::Tensor const& input, torch::stable::Tensor const& residual,
    std::optional<torch::stable::Tensor> post_weight,
    std::optional<torch::stable::Tensor> next_weight,
    torch::stable::Tensor& hidden,
    std::optional<torch::stable::Tensor> normalized, int64_t buffer_ptrs,
    torch::stable::Tensor& flags, int64_t multicast_ptr, int64_t local_ptr,
    int64_t world, int64_t rank, double post_eps, double next_eps,
    double x_scale, double r_scale, bool post_norm, bool next_norm, bool scaled,
    bool one_shot, bool small_batch,
    std::optional<torch::stable::Tensor> experts,
    std::optional<torch::stable::Tensor> expert_weights,
    std::optional<torch::stable::Tensor> permutation, double routed_scale);
void beam_allreduce(torch::stable::Tensor const& input,
                    torch::stable::Tensor& output, int64_t buffer_ptrs,
                    torch::stable::Tensor& flags, int64_t multicast_ptr,
                    int64_t world, int64_t rank);
#endif

#ifdef VLLM_ENABLE_KIMI_K3_ATTN_RES
void kimi_k3_attn_res(torch::stable::Tensor& prefix,
                      std::optional<torch::stable::Tensor> delta,
                      torch::stable::Tensor& blocks,
                      torch::stable::Tensor const& norm_weight,
                      torch::stable::Tensor const& qk_weight,
                      std::optional<torch::stable::Tensor> output_norm_weight,
                      torch::stable::Tensor& output, int64_t num_blocks,
                      int64_t block_write_idx, double eps,
                      double output_norm_eps);
#endif

using fptr_t = int64_t;
fptr_t init_custom_ar(const std::vector<int64_t>& fake_ipc_ptrs,
                      torch::stable::Tensor& rank_data, int64_t rank,
                      bool fully_connected);
void all_reduce(fptr_t _fa, torch::stable::Tensor& inp,
                torch::stable::Tensor& out, fptr_t reg_buffer,
                int64_t reg_buffer_sz_bytes);

void custom_all_gather(fptr_t _fa, torch::stable::Tensor& inp,
                       torch::stable::Tensor& out, fptr_t reg_buffer,
                       int64_t reg_buffer_sz_bytes);
void mnnvl_lamport_all_gather(fptr_t _fa, torch::stable::Tensor& inp,
                              torch::stable::Tensor& out, fptr_t local_buffer,
                              fptr_t multicast_buffer, fptr_t epoch_buffer,
                              int64_t stage_sz_bytes);
void custom_reduce_scatter(fptr_t _fa, torch::stable::Tensor& inp,
                           torch::stable::Tensor& out, fptr_t reg_buffer,
                           int64_t reg_buffer_sz_bytes);
void mnnvl_lamport_reduce_scatter(fptr_t _fa, torch::stable::Tensor& inp,
                                  torch::stable::Tensor& out,
                                  fptr_t local_buffer, fptr_t epoch_buffer,
                                  int64_t stage_sz_bytes);
void mnnvl_multimem_reduce_scatter(fptr_t _fa, torch::stable::Tensor& inp,
                                   torch::stable::Tensor& out,
                                   fptr_t local_buffer, fptr_t multicast_buffer,
                                   int64_t stage_sz_bytes, int64_t block_limit);
void dispose(fptr_t _fa);
int64_t meta_size();
void register_buffer(fptr_t _fa, const std::vector<int64_t>& fake_ipc_ptrs);
std::tuple<std::vector<int64_t>, std::vector<int64_t>>
get_graph_buffer_ipc_meta(fptr_t _fa);
void register_graph_buffers(fptr_t _fa,
                            const std::vector<std::vector<int64_t>>& handles,
                            const std::vector<std::vector<int64_t>>& offsets);
std::tuple<int64_t, torch::stable::Tensor> allocate_shared_buffer_and_handle(
    int64_t size);
int64_t open_mem_handle(torch::stable::Tensor& mem_handle);
void free_shared_buffer(int64_t buffer);

// Fused vocab-parallel embedding lookup (see
// vocab_parallel_embedding_kernels.cu).
void vocab_parallel_embedding(
    torch::stable::Tensor& out, const torch::stable::Tensor& input_ids,
    const torch::stable::Tensor& weight, int64_t org_vocab_start_index,
    int64_t org_vocab_end_index, int64_t num_org_vocab_padding,
    int64_t added_vocab_start_index, int64_t added_vocab_end_index);

// LongCat n-gram embedding index kernel (see ngram_embedding_kernels.cu).
void ngram_compute_n_gram_ids(
    int64_t ne_n, int64_t ne_k, torch::stable::Tensor& ne_weights,
    torch::stable::Tensor& ne_mods,
    torch::stable::Tensor& exclusive_ne_embedder_size_sums,
    torch::stable::Tensor& exclusive_req_len_sums,
    torch::stable::Tensor& ne_token_table, torch::stable::Tensor& row_indices,
    torch::stable::Tensor& column_starts, torch::stable::Tensor& n_gram_ids);

torch::stable::Tensor hadacore_transform(torch::stable::Tensor x, bool inplace);

void fused_mqa_topk_prefill(
    torch::stable::Tensor q, torch::stable::Tensor k,
    torch::stable::Tensor scales, torch::stable::Tensor weights,
    torch::stable::Tensor starts, torch::stable::Tensor ends,
    torch::stable::Tensor out, torch::stable::Tensor counter,
    torch::stable::Tensor values, torch::stable::Tensor indices,
    torch::stable::Tensor retained, torch::stable::Tensor retained_indices,
    torch::stable::Tensor counts, torch::stable::Tensor defer);