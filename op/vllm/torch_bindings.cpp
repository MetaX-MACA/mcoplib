#include "cache.h"
#include "cuda_utils.h"
#include "ops.h"
#include "core/registration.h"

#if !defined(TORCH_TARGET_VERSION)
#include <torch/version.h>
#endif
#include <torch/csrc/stable/library.h>
// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

#if ENABLE_OP_PROFILING
#warning "ENABLE_OP_PROFILING is ENABLED"
#else
#warning "ENABLE_OP_PROFILING is DISABLED"
#endif


STABLE_TORCH_LIBRARY_FRAGMENT_EXPAND(TORCH_EXTENSION_NAME, ops) {
  // vLLM custom ops
  //


  ops.def("weak_ref_tensor(Tensor input) -> Tensor");




  // ┌------------------------  No Used Backend for Metax
  // -------------------------┐ Attention ops Compute the attention between an
  // input query and the cached keys/values using PagedAttention.
  ops.def(
      "paged_attention_v1("
      "    Tensor! out, Tensor query, Tensor key_cache,"
      "    Tensor value_cache, int num_kv_heads, float scale,"
      "    Tensor block_tables, Tensor seq_lens, int block_size,"
      "    int max_seq_len, Tensor? alibi_slopes,"
      "    str kv_cache_dtype, Tensor k_scale, Tensor v_scale,"
      "    int tp_rank, int blocksparse_local_blocks,"
      "    int blocksparse_vert_stride, int blocksparse_block_size,"
      "    int blocksparse_head_sliding_step) -> ()");


  // PagedAttention V2.
  ops.def(
      "paged_attention_v2("
      "    Tensor! out, Tensor! exp_sums, Tensor! max_logits,"
      "    Tensor! tmp_out, Tensor query, Tensor key_cache,"
      "    Tensor value_cache, int num_kv_heads, float scale,"
      "    Tensor block_tables, Tensor seq_lens, int block_size,"
      "    int max_seq_len, Tensor? alibi_slopes,"
      "    str kv_cache_dtype, Tensor k_scale, Tensor v_scale,"
      "    int tp_rank, int blocksparse_local_blocks,"
      "    int blocksparse_vert_stride, int blocksparse_block_size,"
      "    int blocksparse_head_sliding_step) -> ()");


  // Merge attn states
  // Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005
  // can be used to combine partial attention results (in the split-KV case)
  ops.def(
      "merge_attn_states("
      "    Tensor! output,"
      "    Tensor!? output_lse,"
      "    Tensor prefix_output,"
      "    Tensor prefix_lse,"
      "    Tensor suffix_output,"
      "    Tensor suffix_lse,"
      "    int!? prefill_tokens_with_context,"
      "    Tensor? output_scale=None) -> ()");



  // Activation ops
  // Activation function used in SwiGLU.
  ops.def("silu_and_mul(Tensor! result, Tensor input) -> ()");


  // SwiGLU activation with input clamping.
  ops.def(
      "silu_and_mul_with_clamp(Tensor! result, Tensor input, float limit, "
      "float alpha=1.0, float beta=0.0, bool step4=False) -> ()");


  ops.def(
      "masked_m_swiglustep_mul_per_block_quant("
      "Tensor y, Tensor counts, float limit=7.0, int group_size=128, "
      "int shared_expert=-1, float? shared_limit=None) -> (Tensor, Tensor)");

  ops.def(
      "persistent_masked_m_silu_mul_quant(Tensor input, Tensor counts, Tensor! "
      "y_q, Tensor! y_s, bool use_ue8m0) -> ()");


  // SwiGLU-step variant: SiLU(gate) clamped to [_, limit], up clamped to
  // [-limit, limit], then per-group FP8 quant.
  ops.def(
      "persistent_masked_m_swiglu_mul_quant(Tensor input, Tensor counts, "
      "Tensor! y_q, Tensor! y_s, Tensor limit, bool use_ue8m0) -> ()");


  ops.def(
      "silu_and_mul_quant(Tensor! result, Tensor input, Tensor scale) -> ()");


  // Fused SiLU+Mul + per-block quantization
  ops.def(
      "silu_and_mul_per_block_quant("
      "Tensor! out, "
      "Tensor input, "
      "Tensor! scales, "
      "int group_size, "
      "Tensor? scale_ub=None, "
      "bool is_scale_transposed=False) -> ()");


  // SwiGLU-step + per-block quantization:
  //   min(SiLU(gate), limit) * (clamp(up, -limit, limit) + beta)
  ops.def(
      "swiglu_step_and_mul_per_block_quant("
      "Tensor! out, "
      "Tensor input, "
      "float limit, "
      "Tensor! scales, "
      "int group_size, "
      "Tensor? scale_ub=None, "
      "bool is_scale_transposed=False, "
      "float alpha=1.0, "
      "float beta=0.0) -> ()");


  ops.def("mul_and_silu(Tensor! out, Tensor input) -> ()");


  // Activation function used in GeGLU with `none` approximation.
  ops.def("gelu_and_mul(Tensor! out, Tensor input) -> ()");


  // Activation function used in GeGLU with `tanh` approximation.
  ops.def("gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()");


  // FATReLU implementation.
  ops.def("fatrelu_and_mul(Tensor! out, Tensor input, float threshold) -> ()");


  // Metax-added: int8 SWA insert (see ops.h for details).
  ops.def(
      "fused_deepseek_v4_qnorm_rope_kv_rope_int8_insert("
      "Tensor q_in, Tensor kv, Tensor! k_cache, "
      "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
      "int q_head_padded, float eps, int cache_block_size) -> Tensor");


  ops.def(
      "fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert("
      "Tensor q_in, Tensor kv, Tensor! k_cache, "
      "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
      "int q_head_padded, float eps, int cache_block_size, bool apply_q_norm=True) -> Tensor");


  ops.def(
      "swigluoai_and_mul(Tensor! out, Tensor input, float alpha=1.702, float "
      "limit=7.0) "
      "-> ()");


  // SituGLU implementation used in Kimi models.
  ops.def(
      "situ_and_mul(Tensor! out, Tensor input, float beta=1.0, float "
      "linear_beta=-1.0) -> ()");

  // Fused SituGLU activation + dynamic FP8 quantization for the Humming w2 path
  // (writes the fp8 down input and its float32 scale). group_size=0 ->
  // per-token scale [.., 1]; group_size=128 -> k-major block-FP8 scale [..,
  // d/128].
  ops.def(
      "situ_and_mul_quant(Tensor! out, Tensor! scale, Tensor input, "
      "float beta=1.0, float linear_beta=-1.0, int group_size=0, "
      "Tensor? num_valid_tokens=None, int topk=1) -> ()");

  ops.def(
      "masked_situ_and_mul(Tensor! out, Tensor input, Tensor "
      "expert_num_tokens, float beta=1.0, float linear_beta=-1.0) -> ()");

  ops.def(
      "masked_moe_activation(Tensor! out, Tensor input, Tensor "
      "valid_token_counts, str activation, float clamp_limit=0.0, float "
      "alpha=1.0, float beta=0.0, float situ_beta=1.0, float "
      "situ_linear_beta=-1.0) -> ()");


  // GELU implementation used in GPT-2.
  ops.def("gelu_new(Tensor! out, Tensor input) -> ()");


  // Approximate GELU implementation.
  ops.def("gelu_fast(Tensor! out, Tensor input) -> ()");


  // Quick GELU implementation.
  ops.def("gelu_quick(Tensor! out, Tensor input) -> ()");


  // relu(x)^2 activation from https://arxiv.org/abs/2109.08668v2
  ops.def("relu_squared(Tensor! out, Tensor input) -> ()");


  // Layernorm
  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  ops.def(
      "rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon, "
      "bool zero_centered=False) -> ()");

  // In-place fused Add and RMS Normalization.
  ops.def(
      "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
      "float epsilon, bool zero_centered=False) -> ()");

  // Separate output op preserves the old op's schema and mutation slots.
  ops.def(
      "fused_add_rms_norm_out(Tensor! input, Tensor! residual, Tensor? weight, "
      "float epsilon, bool zero_centered=False, Tensor(a!)? out=None, "
      "bool input_inplace=True) -> ()");

  // Grouped concat_and_cache_mla across all layers (bf16 only). Each
  // layer's cache base pointer is read from kv_cache_ptrs.
  ops.def(
      "concat_and_cache_mla_grouped(Tensor kv_c, Tensor k_pe,"
      "                             Tensor kv_cache_ptrs,"
      "                             Tensor slot_mapping,"
      "                             int block_size, int block_stride,"
      "                             int entry_stride,"
      "                             Tensor? kv_scales=None,"
      "                             str kv_cache_dtype='auto') -> ()");





//   // Function for fused QK Norm and RoPE
  ops.def(
      "fused_qk_norm_rope(Tensor! qkv, int num_heads_q, "
      "int num_heads_k, int num_heads_v, int head_dim, float eps, "
      "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, "
      "bool is_neox, Tensor position_ids, "
      "int forced_token_heads_per_warp=-1) -> ()");

  ops.def(
      "step5_fused_qk_norm_rope("
      "Tensor qkv, Tensor q_weight, Tensor k_weight, Tensor cos, Tensor sin, "
      "Tensor positions, int num_q_heads, int num_kv_heads, int head_dim, "
      "int rotary_pairs, float eps, float norm_weight_bias, "
      "Tensor? q_out=None, Tensor? k_out=None, Tensor? v_out=None) -> "
      "(Tensor, Tensor, Tensor)");


  ops.def(
      "step5_fused_qk_norm_rope_fp8_cache("
      "Tensor qkv, Tensor q_weight, Tensor k_weight, Tensor cos, Tensor sin, "
      "Tensor positions, Tensor slot_mapping, Tensor q_scale, Tensor k_scale, "
      "Tensor v_scale, Tensor(a!) q_out, Tensor(b!) kv_cache, "
      "int num_q_heads, int num_kv_heads, int rotary_pairs, bool prefill, "
      "float eps=1e-6, float norm_weight_bias=1.0) -> Tensor");

  ops.def(
      "fused_deepseek_v4_qnorm_rope_kv_rope_insert("
      "Tensor! q, Tensor kv, Tensor! k_cache, "
      "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
      "float eps, int cache_block_size) -> ()");


//   ops.def(
//       "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert("
//       "Tensor q, Tensor kv, Tensor! q_fp8, Tensor! k_cache, "
//       "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
//       "Tensor fp8_scale, Tensor q_fp8_scale_inv, float eps, "
//       "int cache_block_size) -> ()");
//   ops.impl("fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert", torch::kCUDA, &fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert);

//   ops.def(
//       "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert("
//       "Tensor! q, Tensor kv, Tensor! k_cache, Tensor slot_mapping, "
//       "Tensor position_ids, Tensor cos_sin_cache, float eps, "
//       "int cache_block_size) -> ()");
//   ops.impl("fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert", torch::kCUDA,
//         &fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert);

  // Apply repetition penalties to logits in-place
  ops.def(
      "apply_repetition_penalties_(Tensor! logits, Tensor prompt_mask, "
      "Tensor output_mask, Tensor repetition_penalties) -> ()");


  // Optimized top-k per row operation
  ops.def(
      "top_k_per_row_prefill(Tensor logits, Tensor rowStarts, Tensor rowEnds, "
      "Tensor! indices, int numRows, int stride0, "
      "int stride1, int topK) -> ()");


  ops.def(
      "top_k_per_row_decode(Tensor logits, int next_n, "
      "Tensor seq_lens, Tensor! indices, "
      "int numRows, int stride0, int stride1, int topK) -> ()");


  ops.def(
      "select_candidate_blocks(Tensor logits, Tensor? starts, Tensor ends, "
      "int topk_blocks, int block_size, Tensor(a!) out, "
      "int row_repeat=1) -> ()");


  ops.def(
      "apply_candidate_mask(Tensor(a!) logits, Tensor? starts, Tensor ends, "
      "Tensor candidates, int block_size, int row_repeat=1) -> ()");


  ops.def(
      "persistent_topk(Tensor logits, Tensor lengths, Tensor! output, "
      "Tensor workspace, int k, int max_seq_len) -> ()");


  ops.def(
      "region_topk_ids(Tensor logits, Tensor lengths, int topk) -> Tensor");


  ops.def(
      "prepare_topk_scores("
      "Tensor scores_in, Tensor summary_valid, Tensor row_starts, "
      "Tensor row_ends, Tensor(a!) scores_out, int num_regions, "
      "int padded_regions, bool has_summary_valid) -> ()");


  ops.def(
      "stable_topk_gathered(Tensor gathered, Tensor! out, int topk) -> ()");


  ops.def(
     "fused_unpack(Tensor packed, int topk, int n, "
     "Tensor(a!) topk_weights, Tensor(b!) topk_ids, Tensor(c!) scale) -> ()");


  // ┌------------------------  Not supported for Metax
  // ------------------------┐ Layernorm-quant Apply Root Mean Square (RMS)
  // -------------------------┐ Layernorm-quant Apply Root Mean Square (RMS)
  // Normalization to the input tensor.
  ops.def(
      "rms_norm_static_fp8_quant(Tensor! result, Tensor input, Tensor weight, "
      "Tensor scale, float epsilon) -> "
      "()");

  // └------------------------- Not supported for Metax
  // -------------------------┘

  // In-place fused Add and RMS Normalization.
  ops.def(
      "fused_add_rms_norm_static_fp8_quant(Tensor! result, Tensor input, "
      "Tensor! residual, Tensor weight, "
      "Tensor scale, float epsilon) -> ()");


  // Fused Layernorm + Quant kernels
  ops.def(
      "rms_norm_dynamic_per_token_quant(Tensor! result, Tensor input, "
      "Tensor weight, Tensor! scale, float epsilon, "
      "Tensor? scale_ub, Tensor!? residual) -> ()");


  // Fused Layernorm + Block quant kernels
  ops.def(
      "rms_norm_per_block_quant(Tensor! result, Tensor input, "
      "Tensor weight, Tensor! scale, float epsilon, "
      "Tensor? scale_ub, Tensor!? residual, int group_size, "
      "bool is_scale_transposed) -> ()");


  // Rotary embedding
  // Apply GPT-NeoX or GPT-J style rotary embedding to query and key.
  ops.def(
      "rotary_embedding(Tensor positions, Tensor! query,"
      "                 Tensor!? key, int head_size,"
      "                 Tensor cos_sin_cache, bool is_neox, int "
      "rope_dim_offset=0, bool inverse=False) -> ()");


  // Apply GPT-NeoX or GPT-J style rotary embedding to query and key
  // (supports multiple loras).
  ops.def(
      "batched_rotary_embedding(Tensor positions, Tensor! query,"
      "                         Tensor!? key, int head_size,"
      "                         Tensor cos_sin_cache, bool is_neox,"
      "                         int rot_dim,"
      "                         Tensor cos_sin_cache_offsets) -> ()");


  // Quantization ops
  // DeepSeek V3 fused A GEMM (SM 9.0+, bf16 only, 1-16 tokens).
  ops.def(
      "dsv3_fused_a_gemm(Tensor! output, Tensor mat_a, Tensor mat_b, "
      "bool enable_pdl=False) -> ()");
  // conditionally compiled so impl registration is in source file

  // Quantized GEMM for AWQ.
  ops.def(
      "awq_gemm(Tensor _in_feats, Tensor _kernel, Tensor _scaling_factors, "
      "Tensor _zeros, SymInt split_k_iters, Tensor _temp_space, bool "
      "dtype_bf16) -> Tensor");


  // Dequantization for AWQ.
  ops.def(
      "awq_dequantize(Tensor _kernel, Tensor _scaling_factors, "
      "Tensor _zeros, SymInt split_k_iters, int thx, int thy) -> Tensor");


  // Convert AWQ to GPTQ
  ops.def("awq_to_gptq_4bit(Tensor qweight) -> Tensor");


  // Quantized GEMM for GPTQ is registered through the stable facade below.


  ops.def("stable_topk_from_gathered_candidates(Tensor gathered, int topk, "
          "Tensor(a!)? out=None) -> Tensor(a!)");


  // Post processing for GPTQ.
  ops.def("gptq_shuffle(Tensor! q_weight, Tensor q_perm, int bit) -> ()");


  // Dequantization for GGML.
  ops.def(
      "ggml_dequantize(Tensor W, int type, SymInt m, SymInt n, ScalarType? "
      "dtype) -> Tensor");


  // mmvq kernel for GGML.
  ops.def(
      "ggml_mul_mat_vec_a8(Tensor W, Tensor X, int type, SymInt row) -> Tensor");


  // mmq kernel for GGML.
  ops.def("ggml_mul_mat_a8(Tensor W, Tensor X, int type, SymInt row) -> Tensor");


  // mmq kernel for GGML (MoE).
  ops.def(
      "ggml_moe_a8(Tensor X, Tensor W, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, int type, "
      "SymInt row, SymInt top_k, SymInt tokens) -> Tensor");


  // mmvq kernel for GGML (MoE).
  ops.def(
      "ggml_moe_a8_vec(Tensor X, Tensor W, "
      "Tensor topk_ids, int top_k, "
      "int type, SymInt row, SymInt tokens) -> Tensor");


  ops.def("ggml_moe_get_block_size(int type) -> int");


  // ┌------------------------  Not supported for Metax
  // -------------------------┐ Compute FP8 quantized tensor for given scaling
  // factor.
  ops.def(
      "static_scaled_fp8_quant(Tensor! result, Tensor input, Tensor scale, "
      "int[]? group_shape=None) -> ()");


  // Compute dynamic-per-tensor FP8 quantized tensor and scaling factor.
  ops.def(
      "dynamic_scaled_fp8_quant(Tensor! result, Tensor input, Tensor! scale) "
      "-> "
      "()");


  // Compute dynamic-per-token FP8 quantized tensor and scaling factor.
  ops.def(
      "dynamic_per_token_scaled_fp8_quant(Tensor! result, Tensor input, "
      "Tensor! scale, Tensor? scale_ub) -> "
      "()");


  ops.def("permute_cols(Tensor A, Tensor perm) -> Tensor");


  // └------------------------- Not supported for Metax
  // -------------------------┘

  // Compute int8 quantized tensor for given scaling factor.
  ops.def(
      "static_scaled_int8_quant(Tensor! result, Tensor input, Tensor scale,"
      "Tensor? azp) -> ()");


  // Compute int8 quantized tensor and scaling factor
  ops.def(
      "dynamic_scaled_int8_quant(Tensor! result, Tensor input, Tensor! scale, "
      "Tensor!? azp) -> ()");


  // Mamba selective scan kernel
  ops.def(
      "selective_scan_fwd(Tensor! u, Tensor! delta,"
      "Tensor! A, Tensor! B, Tensor! C,"
      "Tensor? D_, Tensor!? z_, Tensor? delta_bias_,"
      "bool delta_softplus,"
      "Tensor? query_start_loc,"
      "Tensor? cache_indices,"
      "Tensor? has_initial_state,"
      "Tensor! ssm_states,"
      "int null_block_id,"
      "int block_size,"
      "Tensor? block_idx_first_scheduled_token,"
      "Tensor? block_idx_last_scheduled_token,"
      "Tensor? initial_state_idx,"
      "Tensor? cu_chunk_seqlen,"
      "Tensor? last_chunk_indices) -> ()");


  // LongCat n-gram embedding index kernel. All tensor args are marked mutable
  // to match the (non-const) stable-Tensor& C++ signature; only ne_token_table
  // and n_gram_ids are actually written in place.
  // Fused vocab-parallel embedding: gather the rows this rank owns and write
  // zeros for the rest, so the following all-reduce reconstructs the full
  // embedding.
  ops.def(
      "vocab_parallel_embedding(Tensor! out, Tensor input_ids, Tensor weight, "
      "int org_vocab_start_index, int org_vocab_end_index, "
      "int num_org_vocab_padding, int added_vocab_start_index, "
      "int added_vocab_end_index) -> ()");

  ops.def(
      "ngram_compute_n_gram_ids(int ne_n, int ne_k, Tensor(a!) ne_weights, "
      "Tensor(b!) ne_mods, Tensor(c!) exclusive_ne_embedder_size_sums, "
      "Tensor(d!) exclusive_req_len_sums, Tensor(e!) ne_token_table, "
      "Tensor(f!) row_indices, Tensor(g!) column_starts, "
      "Tensor(h!) n_gram_ids) -> ()");
  // LongCat n-gram embedding index kernel.


  ops.def(
      "minimax_allreduce_rms("
      "Tensor input,"
      "Tensor norm_weight,"
      "Tensor workspace,"
      "int rank,"
      "int nranks,"
      "float eps) -> Tensor");

  ops.def(
      "minimax_allreduce_rms_qk("
      "Tensor qkv,"
      "Tensor norm_weight_q,"
      "Tensor norm_weight_k,"
      "Tensor workspace,"
      "int q_size,"
      "int kv_size,"
      "int rank,"
      "int nranks,"
      "float eps) -> (Tensor, Tensor)");

  // Kimi-K3 MLA epilogues: optional RoPE followed by concat/cache insertion.
  ops.def(
      "fused_kimi_k3_mla_key_concat_kv_cache_insert("
      "Tensor! q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, "
      "Tensor! k_out, Tensor! k_cache, Tensor slot_mapping, "
      "int cache_block_size, Tensor? position_ids=None, "
      "Tensor? cos_sin_cache=None) -> ()");

  ops.def(
      "fused_kimi_k3_mla_key_concat_ds_mla_insert("
      "Tensor! q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, "
      "Tensor! k_out, Tensor! k_cache, Tensor slot_mapping, "
      "int cache_block_size, Tensor? position_ids=None, "
      "Tensor? cos_sin_cache=None) -> ()");

  ops.def(
      "fused_kimi_k3_mla_kv_concat(Tensor k_nope, Tensor k_pe, Tensor! k_out) "
      "-> ()");

  ops.def(
      "fused_kimi_k3_mla_kv_concat_quant_fp8("
      "Tensor k_nope, Tensor k_pe, Tensor v, Tensor! k_fp8, Tensor! v_fp8) "
      "-> ()");

  ops.def(
      "fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert("
      "Tensor q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, Tensor v, "
      "Tensor! q_fp8, Tensor! k_fp8, Tensor! v_fp8, Tensor! k_cache, "
      "Tensor slot_mapping, Tensor q_scale_inv, Tensor k_scale_inv, "
      "Tensor v_scale_inv, Tensor cache_scale_inv, int cache_block_size, "
      "Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()");

  ops.def(
      "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert("
      "Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, Tensor k_pe, "
      "Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, "
      "int cache_block_size, Tensor? position_ids=None, "
      "Tensor? cos_sin_cache=None) -> ()");

  ops.def(
      "fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert("
      "Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, Tensor k_pe, "
      "Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, "
      "Tensor q_scale_inv, Tensor cache_scale_inv, int cache_block_size, "
      "Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()");

  ops.def(
      "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert("
      "Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, Tensor k_pe, "
      "Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, "
      "int cache_block_size, Tensor? position_ids=None, "
      "Tensor? cos_sin_cache=None) -> ()");

#ifdef VLLM_ENABLE_FUSED_KDA_DECODE
  ops.def(
      "fused_kda_decode("
      "Tensor x, Tensor weight, Tensor? bias, Tensor! conv_state, "
      "Tensor raw_g, Tensor raw_beta, Tensor A_log, Tensor dt_bias, "
      "Tensor state_indices, Tensor! state, Tensor! out, "
      "float? lower_bound=None, Tensor? output_gate=None, "
      "Tensor? norm_weight=None, float norm_eps=1e-5) -> ()");

#endif
#ifdef VLLM_ENABLE_FUSED_GDN_DECODE
  ops.def(
      "fused_gdn_decode_post_conv_mtp("
      "Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor state_indices, Tensor cu_seqlens, Tensor num_accepted_tokens, "
      "Tensor! state, Tensor output_gate, Tensor norm_weight, Tensor! out, "
      "float scale, float norm_eps=1e-5, "
      "str output_gate_activation='silu') -> ()");

#endif

#ifdef VLLM_ENABLE_KIMI_K3_ATTN_RES
  ops.def(
      "kimi_k3_attn_res("
      "Tensor! prefix, Tensor? delta, Tensor! blocks, Tensor norm_weight, "
      "Tensor qk_weight, Tensor? output_norm_weight, Tensor! output, "
      "int num_blocks, "
      "int block_write_idx, float eps, "
      "float output_norm_eps) -> ()");

#endif
}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
  ops.impl("weak_ref_tensor", TORCH_BOX(&weak_ref_tensor));
  ops.impl("paged_attention_v1", TORCH_BOX(&paged_attention_v1));
  ops.impl("paged_attention_v2", TORCH_BOX(&paged_attention_v2));
  ops.impl("merge_attn_states", TORCH_BOX(&merge_attn_states));
  ops.impl("silu_and_mul", TORCH_BOX(&silu_and_mul));
  ops.impl("silu_and_mul_with_clamp", TORCH_BOX(&silu_and_mul_clamp));
  ops.impl("masked_m_swiglustep_mul_per_block_quant",
           TORCH_BOX(&masked_m_swiglustep_mul_per_block_quant));
  ops.impl("persistent_masked_m_silu_mul_quant", TORCH_BOX(&persistent_masked_m_silu_mul_quant));
  ops.impl("persistent_masked_m_swiglu_mul_quant", TORCH_BOX(&persistent_masked_m_swiglu_mul_quant));
  ops.impl("silu_and_mul_quant", TORCH_BOX(&silu_and_mul_quant));
  ops.impl("silu_and_mul_per_block_quant", TORCH_BOX(&silu_and_mul_per_block_quant));
  ops.impl("swiglu_step_and_mul_per_block_quant", TORCH_BOX(&swiglu_step_and_mul_per_block_quant));
  ops.impl("mul_and_silu", TORCH_BOX(&mul_and_silu));
  ops.impl("gelu_and_mul", TORCH_BOX(&gelu_and_mul));
  ops.impl("gelu_tanh_and_mul", TORCH_BOX(&gelu_tanh_and_mul));
  ops.impl("fatrelu_and_mul", TORCH_BOX(&fatrelu_and_mul));
  ops.impl("fused_deepseek_v4_qnorm_rope_kv_rope_int8_insert", TORCH_BOX(&fused_deepseek_v4_qnorm_rope_kv_rope_int8_insert));
  ops.impl("fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert", TORCH_BOX(&fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert));
  ops.impl("swigluoai_and_mul", TORCH_BOX(&swigluoai_and_mul));
  ops.impl("situ_and_mul", TORCH_BOX(&situ_and_mul));
  ops.impl("situ_and_mul_quant", TORCH_BOX(&situ_and_mul_quant));
  ops.impl("masked_situ_and_mul", TORCH_BOX(&masked_situ_and_mul));
  ops.impl("masked_moe_activation", TORCH_BOX(&masked_moe_activation));
  ops.impl("gelu_new", TORCH_BOX(&gelu_new));
  ops.impl("gelu_fast", TORCH_BOX(&gelu_fast));
  ops.impl("gelu_quick", TORCH_BOX(&gelu_quick));
  ops.impl("relu_squared", TORCH_BOX(&relu_squared));
  ops.impl("rms_norm", TORCH_BOX(&rms_norm));
  ops.impl("fused_add_rms_norm", TORCH_BOX(&fused_add_rms_norm));
  ops.impl("fused_add_rms_norm_out", TORCH_BOX(&fused_add_rms_norm_out));
  ops.impl("concat_and_cache_mla_grouped", TORCH_BOX(&concat_and_cache_mla_grouped));

  ops.impl("fused_qk_norm_rope", TORCH_BOX(&fused_qk_norm_rope));
  ops.impl("step5_fused_qk_norm_rope", TORCH_BOX(&step5_fused_qk_norm_rope));
  ops.impl("step5_fused_qk_norm_rope_fp8_cache", &step5_fp8_cache_boxed);
  ops.impl("fused_deepseek_v4_qnorm_rope_kv_rope_insert", TORCH_BOX(&fused_deepseek_v4_qnorm_rope_kv_rope_insert));
  ops.impl("apply_repetition_penalties_", TORCH_BOX(&apply_repetition_penalties_));
  ops.impl("top_k_per_row_prefill", TORCH_BOX(&top_k_per_row_prefill));
  ops.impl("top_k_per_row_decode", TORCH_BOX(&top_k_per_row_decode));
  ops.impl("select_candidate_blocks", TORCH_BOX(&select_candidate_blocks));
  ops.impl("apply_candidate_mask", TORCH_BOX(&apply_candidate_mask));
  ops.impl("persistent_topk", TORCH_BOX(&persistent_topk));
  ops.impl("region_topk_ids", TORCH_BOX(&region_topk_ids));
  ops.impl("prepare_topk_scores", TORCH_BOX(&prepare_topk_scores));
  ops.impl("stable_topk_gathered", TORCH_BOX(&stable_topk_gathered));
  ops.impl("fused_unpack", TORCH_BOX(&fused_unpack));
  ops.impl("rms_norm_static_fp8_quant", TORCH_BOX(&rms_norm_static_fp8_quant));
  ops.impl("fused_add_rms_norm_static_fp8_quant", TORCH_BOX(&fused_add_rms_norm_static_fp8_quant));
  ops.impl("rms_norm_dynamic_per_token_quant", TORCH_BOX(&rms_norm_dynamic_per_token_quant));
  ops.impl("rms_norm_per_block_quant", TORCH_BOX(&rms_norm_per_block_quant));
  ops.impl("rotary_embedding", TORCH_BOX(&rotary_embedding));
  ops.impl("batched_rotary_embedding", TORCH_BOX(&batched_rotary_embedding));
  ops.impl("awq_gemm", TORCH_BOX(&awq_gemm));
  ops.impl("awq_dequantize", TORCH_BOX(&awq_dequantize));
  ops.impl("awq_to_gptq_4bit", TORCH_BOX(&awq_to_gptq_4bit));
  ops.impl("stable_topk_from_gathered_candidates", TORCH_BOX(&stable_topk_from_gathered_candidates));
  ops.impl("gptq_shuffle", TORCH_BOX(&gptq_shuffle));
  ops.impl("ggml_dequantize", TORCH_BOX(&ggml_dequantize));
  ops.impl("ggml_mul_mat_vec_a8", TORCH_BOX(&ggml_mul_mat_vec_a8));
  ops.impl("ggml_mul_mat_a8", TORCH_BOX(&ggml_mul_mat_a8));
  ops.impl("ggml_moe_a8", TORCH_BOX(&ggml_moe_a8));
  ops.impl("ggml_moe_a8_vec", TORCH_BOX(&ggml_moe_a8_vec));
  ops.impl("static_scaled_fp8_quant", TORCH_BOX(&static_scaled_fp8_quant));
  ops.impl("dynamic_scaled_fp8_quant", TORCH_BOX(&dynamic_scaled_fp8_quant));
  ops.impl("dynamic_per_token_scaled_fp8_quant", TORCH_BOX(&dynamic_per_token_scaled_fp8_quant));
  ops.impl("permute_cols", TORCH_BOX(&permute_cols));
  ops.impl("static_scaled_int8_quant", TORCH_BOX(&static_scaled_int8_quant));
  ops.impl("dynamic_scaled_int8_quant", TORCH_BOX(&dynamic_scaled_int8_quant));
  ops.impl("selective_scan_fwd", TORCH_BOX(&selective_scan_fwd));
  ops.impl("vocab_parallel_embedding", TORCH_BOX(&vocab_parallel_embedding));
  ops.impl("ngram_compute_n_gram_ids", TORCH_BOX(&ngram_compute_n_gram_ids));
  ops.impl("minimax_allreduce_rms", TORCH_BOX(&minimax_allreduce_rms));
  ops.impl("minimax_allreduce_rms_qk", TORCH_BOX(&minimax_allreduce_rms_qk));
  ops.impl("fused_kimi_k3_mla_key_concat_kv_cache_insert", TORCH_BOX(&fused_kimi_k3_mla_key_concat_kv_cache_insert));
  ops.impl("fused_kimi_k3_mla_key_concat_ds_mla_insert", TORCH_BOX(&fused_kimi_k3_mla_key_concat_ds_mla_insert));
  ops.impl("fused_kimi_k3_mla_kv_concat", TORCH_BOX(&fused_kimi_k3_mla_kv_concat));
  ops.impl("fused_kimi_k3_mla_kv_concat_quant_fp8", TORCH_BOX(&fused_kimi_k3_mla_kv_concat_quant_fp8));
  ops.impl("fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert", TORCH_BOX(&fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert));
  ops.impl("fused_kimi_k3_mla_decode_q_concat_kv_cache_insert", TORCH_BOX(&fused_kimi_k3_mla_decode_q_concat_kv_cache_insert));
  ops.impl("fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert", TORCH_BOX(&fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert));
  ops.impl("fused_kimi_k3_mla_decode_q_concat_ds_mla_insert", TORCH_BOX(&fused_kimi_k3_mla_decode_q_concat_ds_mla_insert));
#ifdef VLLM_ENABLE_FUSED_KDA_DECODE
  ops.impl("fused_kda_decode", TORCH_BOX(&fused_kda_decode));
#endif
#ifdef VLLM_ENABLE_FUSED_GDN_DECODE
  ops.impl("fused_gdn_decode_post_conv_mtp", TORCH_BOX(&fused_gdn_decode_post_conv_mtp));
#endif
#ifdef VLLM_ENABLE_KIMI_K3_ATTN_RES
  ops.impl("kimi_k3_attn_res", TORCH_BOX(&kimi_k3_attn_res));
#endif
}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CompositeExplicitAutograd, ops) {
  ops.impl("ggml_moe_get_block_size", TORCH_BOX(&ggml_moe_get_block_size));
}

STABLE_TORCH_LIBRARY_FRAGMENT(_C_custom_ar, custom_ar) {
  custom_ar.def(
      "init_custom_ar(int[] ipc_tensors, Tensor rank_data, "
      "int rank, bool fully_connected) -> int");
  custom_ar.def(
      "all_reduce(int fa, Tensor inp, Tensor! out, int reg_buffer, "
      "int reg_buffer_sz_bytes) -> ()");
  custom_ar.def("dispose(int fa) -> ()");
  custom_ar.def("meta_size() -> int");
  custom_ar.def("register_buffer(int fa, int[] ipc_tensors) -> ()");
  custom_ar.def("get_graph_buffer_ipc_meta(int fa) -> (int[], int[])");
  custom_ar.def(
      "register_graph_buffers(int fa, int[][] handles, int[][] offsets) -> ()");
  custom_ar.def("allocate_shared_buffer_and_handle(int size) -> (int, Tensor)");
  custom_ar.def("open_mem_handle(Tensor mem_handle) -> int");
  custom_ar.def("free_shared_buffer(int ptr) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CUDA, custom_ar) {
  custom_ar.impl("init_custom_ar", TORCH_BOX(&init_custom_ar));
  custom_ar.impl("all_reduce", TORCH_BOX(&all_reduce));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CPU, custom_ar) {
  custom_ar.impl("open_mem_handle", TORCH_BOX(&open_mem_handle));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CompositeExplicitAutograd, custom_ar) {
  custom_ar.impl("dispose", TORCH_BOX(&dispose));
  custom_ar.impl("meta_size", TORCH_BOX(&meta_size));
  custom_ar.impl("register_buffer", TORCH_BOX(&register_buffer));
  custom_ar.impl("get_graph_buffer_ipc_meta",
                 TORCH_BOX(&get_graph_buffer_ipc_meta));
  custom_ar.impl("register_graph_buffers", TORCH_BOX(&register_graph_buffers));
  custom_ar.impl("allocate_shared_buffer_and_handle",
                 TORCH_BOX(&allocate_shared_buffer_and_handle));
  custom_ar.impl("free_shared_buffer", TORCH_BOX(&free_shared_buffer));
}

STABLE_TORCH_LIBRARY_FRAGMENT_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _cache_ops), cache_ops) {
  // Match the upstream vLLM HiSparse cache operator ABI.
  cache_ops.def(
      "hisparse_resolve_residency(Tensor host_cache,"
      "                 Tensor! hot_cache,"
      "                 Tensor hot_block_table,"
      "                 Tensor global_indices,"
      "                 Tensor! hot_indices,"
      "                 Tensor! device_global_indices,"
      "                 Tensor! lru_slots,"
      "                 Tensor? request_state_indices,"
      "                 int region_stride,"
      "                 int max_union_rows,"
      "                 Tensor(a!)? miss_mask=None,"
      "                 Tensor(b!)? stats=None,"
      "                 Tensor(c!)? attention_indices=None,"
      "                 int attention_block_stride=0,"
      "                 Tensor? request_ids=None,"
      "                 Tensor? source_block_table=None,"
      "                 int source_block_size=0,"
      "                 Tensor(d!)? resolved_global_indices=None,"
      "                 Tensor(e!)? valid_counts=None,"
      "                 Tensor(f!)? swap_host_physical_rows=None,"
      "                 Tensor(g!)? swap_device_physical_rows=None,"
      "                 Tensor(h!)? swap_counts=None,"
      "                 Tensor? resident_block_table=None,"
      "                 int resident_block_size=0,"
      "                 int resident_null_block=0) -> ()");


  cache_ops.def(
      "hisparse_invalidate_written_slots(Tensor! device_global_indices,"
      "                                   Tensor request_state_indices,"
      "                                   Tensor req_id_per_token,"
      "                                   Tensor written_slots) -> ()");


  cache_ops.def(
      "hisparse_gather_plan(Tensor host_cache,"
      "                     Tensor! hot_cache,"
      "                     Tensor global_indices,"
      "                     Tensor hot_indices,"
      "                     Tensor miss_mask,"
      "                     Tensor? request_state_indices,"
      "                     Tensor(a!)? attention_indices=None,"
      "                     int attention_block_stride=0) -> ()");


  cache_ops.def(
      "hisparse_gather_compact(Tensor host_cache,"
      "                        Tensor! hot_cache,"
      "                        Tensor miss_global_indices,"
      "                        Tensor miss_hot_indices,"
      "                        Tensor miss_counts) -> ()");



  // Cache ops
  // Swap in (out) the cache blocks from src to dst.
  cache_ops.def(
      "swap_blocks(Tensor src, Tensor! dst, Tensor block_mapping) -> ()");


  // Reshape the key and value tensors and cache them.
  cache_ops.def(
      "reshape_and_cache(Tensor key, Tensor value,"
      "                  Tensor! key_cache, Tensor! value_cache,"
      "                  Tensor slot_mapping,"
      "                  str kv_cache_dtype,"
      "                  Tensor k_scale, Tensor v_scale,"
      "                  bool interleaved_v=False) -> ()");


  // Batch swap: submit all block copies in a single driver call.
  cache_ops.def(
      "swap_blocks_batch(Tensor src_ptrs, Tensor dst_ptrs,"
      "                  Tensor sizes,"
      "                  bool is_src_access_order_any=False) -> ()");


  // Reshape the key and value tensors and cache them.
  cache_ops.def(
      "reshape_and_cache_flash(Tensor key, Tensor value,"
      "                        Tensor! key_cache,"
      "                        Tensor! value_cache,"
      "                        Tensor slot_mapping,"
      "                        str kv_cache_dtype,"
      "                        Tensor k_scale, Tensor v_scale) -> ()");


  // Concat kv_c and k_pe and cache them.
  cache_ops.def(
      "concat_and_cache_mla(Tensor kv_c, Tensor k_pe,"
      "                     Tensor! kv_cache,"
      "                     Tensor slot_mapping,"
      "                     str kv_cache_dtype,"
      "                     Tensor scale,"
      "                     bool skip_scale=False) -> ()");


  // Rotate Q and K, then write to kv cache for MLA
  cache_ops.def(
      "concat_and_cache_mla_rope_fused("
      "                     Tensor positions,"
      "                     Tensor! q_pe,"
      "                     Tensor! k_pe,"
      "                     Tensor kv_c,"
      "                     Tensor cos_sin_cache,"
      "                     bool is_neox,"
      "                     Tensor slot_mapping,"
      "                     Tensor! kv_cache,"
      "                     str kv_cache_dtype,"
      "                     Tensor kv_cache_scale) -> ()");


  // Convert the key and value cache to fp8 data type.
  cache_ops.def(
      "convert_fp8(Tensor! dst_cache, Tensor src_cache, float scale, "
      "str kv_cache_dtype) -> ()");


  // Gather cache blocks from src_cache to dst, dequantizing from
  // src_cache's dtype to dst's dtype if necessary.
  cache_ops.def(
      "gather_and_maybe_dequant_cache(Tensor src_cache, Tensor! dst, "
      "                               Tensor block_table, Tensor cu_seq_lens, "
      "                               Tensor token_to_seq, "
      "                               int num_tokens, "
      "                               str kv_cache_dtype, "
      "                               Tensor scale, Tensor? seq_starts) -> ()");


  cache_ops.def(
      "cp_gather_cache(Tensor src_cache, Tensor! dst, Tensor block_table, "
      "Tensor cu_seq_lens, int batch_size, Tensor? seq_starts) -> ()");


  cache_ops.def(
      "cp_gather_and_upconvert_fp8_kv_cache(Tensor src_cache, Tensor! dst, "
      "Tensor block_table, Tensor workspace_starts, int batch_size, Tensor? "
      "seq_starts, Tensor? host_cache=None, Tensor? host_row_ids=None, Tensor? "
      "device_row_ids=None) -> ()");


  cache_ops.def(
      "cp_gather_and_upconvert_nvfp4_kv_cache(Tensor src_cache, Tensor! dst, "
      "Tensor block_table, Tensor workspace_starts, int batch_size) -> ()");


  cache_ops.def(
      "indexer_k_quant_and_cache(Tensor k, Tensor! kv_cache, Tensor "
      "slot_mapping, "
      "int quant_block_size, str kv_cache_dtype) -> ()");


  cache_ops.def(
      "indexer_k_cache(Tensor k, Tensor! kv_cache, Tensor "
      "slot_mapping) -> ()");


   cache_ops.def(
      "cp_gather_indexer_k_cache(Tensor kv_cache, Tensor! dst_k, "
      "Tensor block_table, Tensor cu_seq_lens) -> ()");


  cache_ops.def(
      "cp_gather_indexer_k_quant_cache(Tensor kv_cache, Tensor! dst_k, Tensor! "
      "dst_scale, Tensor block_table, Tensor cu_seq_lens) -> ()");


  cache_ops.def(
      "concat_mla_q(Tensor ql_nope, Tensor q_pe, Tensor! q_out) -> ()");

}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _cache_ops), CUDA, cache_ops) {
  // Match the upstream vLLM HiSparse cache operator ABI.
  cache_ops.impl("hisparse_resolve_residency", TORCH_BOX(&hisparse_resolve_residency));
  cache_ops.impl("hisparse_invalidate_written_slots", TORCH_BOX(&hisparse_invalidate_written_slots));
  cache_ops.impl("hisparse_gather_plan", TORCH_BOX(&hisparse_gather_plan));
  cache_ops.impl("hisparse_gather_compact", TORCH_BOX(&hisparse_gather_compact));

  cache_ops.impl("swap_blocks", TORCH_BOX(&swap_blocks));
  cache_ops.impl("reshape_and_cache", TORCH_BOX(&reshape_and_cache));
  cache_ops.impl("reshape_and_cache_flash", TORCH_BOX(&reshape_and_cache_flash));
  cache_ops.impl("concat_and_cache_mla", TORCH_BOX(&concat_and_cache_mla));
  cache_ops.impl("concat_and_cache_mla_rope_fused", TORCH_BOX(&concat_and_cache_mla_rope_fused));
  cache_ops.impl("convert_fp8", TORCH_BOX(&convert_fp8));
  cache_ops.impl("gather_and_maybe_dequant_cache", TORCH_BOX(&gather_and_maybe_dequant_cache));
  cache_ops.impl("cp_gather_cache", TORCH_BOX(&cp_gather_cache));
  cache_ops.impl("cp_gather_and_upconvert_fp8_kv_cache", TORCH_BOX(&cp_gather_and_upconvert_fp8_kv_cache));
  cache_ops.impl("cp_gather_and_upconvert_nvfp4_kv_cache", TORCH_BOX(&cp_gather_and_upconvert_nvfp4_kv_cache));
  cache_ops.impl("indexer_k_quant_and_cache", TORCH_BOX(&indexer_k_quant_and_cache));
  cache_ops.impl("indexer_k_cache", TORCH_BOX(&indexer_k_cache));
  cache_ops.impl("cp_gather_indexer_k_cache", TORCH_BOX(&cp_gather_indexer_k_cache));
  cache_ops.impl("cp_gather_indexer_k_quant_cache", TORCH_BOX(&cp_gather_indexer_k_quant_cache));
  cache_ops.impl("concat_mla_q", TORCH_BOX(&concat_mla_q));
}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _cache_ops), CPU, cache_ops) {
  cache_ops.impl("swap_blocks_batch", TORCH_BOX(&swap_blocks_batch));
}

STABLE_TORCH_LIBRARY_FRAGMENT_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _cuda_utils), cuda_utils) {
  // Cuda utils

  // Gets the specified device attribute.
  cuda_utils.def("get_device_attribute(int attribute, int device_id) -> int");


  // Gets the maximum shared memory per block device attribute.
  cuda_utils.def(
      "get_max_shared_memory_per_block_device_attribute(int device_id) -> int");

}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(CONCAT(TORCH_EXTENSION_NAME, _cuda_utils), CompositeExplicitAutograd, cuda_utils) {
  cuda_utils.impl("get_device_attribute", TORCH_BOX(&get_device_attribute));
  cuda_utils.impl("get_max_shared_memory_per_block_device_attribute", TORCH_BOX(&get_max_shared_memory_per_block_device_attribute));
}

STABLE_TORCH_LIBRARY_IMPL(_C, CPU, ops) {
  ops.impl("get_cuda_view_from_cpu_tensor",
           TORCH_BOX(&get_cuda_view_from_cpu_tensor));
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {

    ops.def("hadacore_transform(Tensor! x, bool inplace) -> Tensor");
    #if defined(VLLM_ENABLE_FUSED_MQA_TOPK)
        // Single-launch fused FP8 MQA-logits + top-k (512/1024/2048) prefill
        // selection. SM80-compatible fallback implementation; workspace tensors
        // are caller-owned and the counter must be zero.
        ops.def(
            "fused_mqa_topk_prefill(Tensor q, Tensor k, Tensor scales, "
            "Tensor weights, Tensor starts, Tensor ends, Tensor! out, "
            "Tensor! counter, Tensor! values, Tensor! indices, Tensor! retained, "
            "Tensor! retained_indices, Tensor! counts, Tensor! defer) -> ()");
    #endif

    ops.def(
        "gptq_gemm(Tensor a, Tensor b_q_weight, Tensor b_gptq_qzeros, "
        "Tensor b_gptq_scales, bool use_exllama, bool use_v2_format, "
        "int bit) -> Tensor");

    //在 PyTorch 的 Schema 定义语言中（这与 Python 和 C++ 的函数传参规则完全一致）：一旦某个参数被赋予了默认值，那么它后面的所有参数都必须拥有默认值。不能出现“带默认值的参数”后面紧跟着“不带默认值的参数”
    ops.def(
      "per_token_group_fp8_quant(Tensor input, Tensor! output_q, Tensor! "
      "output_s, "
      "int group_size, float eps, float fp8_min, float fp8_max, bool "
      "scale_ue8m0, bool dummy_is_scale_transposed, bool dummy_is_tma_aligned "
      ") -> ()");
    // Compute per-token-group 8-bit quantized tensor and UE8M0-packed,
    // TMA-aligned scales for DeepGEMM.
    ops.def(
        "per_token_group_fp8_quant_packed(Tensor input, Tensor! output_q, "
        "Tensor! output_s_packed, int group_size, float eps, float fp8_min, "
        "float fp8_max) -> ()");
      // Compute per-token-group INT8 quantized tensor and scaling factor.
    ops.def(
      "per_token_group_quant_int8(Tensor input, Tensor! output_q, Tensor! "
      "output_s, int group_size, float eps, float int8_min, float int8_max) -> "
      "()");

    // q_head_padded is the padded Q head count of the returned tensor, or 0 to
    // do the KV insert alone and return an empty tensor.  The Q knobs are
    // independent: apply_q_norm and apply_q_rope each drop that step for Q
    // alone (KV is always rotated), and is_q_interleaved reads and writes Q in
    // FlashMLA's mega-attention chunk-interleaved layout, which moves the
    // padding heads to the tail of every head-dim chunk.
    ops.def(
        "fused_deepseek_v4_kv_rope_insert("
        "Tensor kv, Tensor! k_cache, Tensor slot_mapping, Tensor position_ids, "
        "Tensor cos_sin_cache, int cache_block_size, Tensor? fp8_scale=None, "
        "bool kv_mxfp8=False) -> "
        "()");
    ops.def(
        "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert("
        "Tensor q_in, Tensor kv, Tensor! k_cache, "
        "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
        "int q_head_padded, float eps, int cache_block_size, "
        "bool apply_q_norm=True, bool kv_mxfp8=False, bool apply_q_rope=True, "
        "bool is_q_interleaved=False) -> Tensor");

    // FP8 tensor, and KV into a contiguous 512-wide token-strided cache.
    ops.def(
        "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert("
        "Tensor! q, Tensor kv, Tensor! k_cache, Tensor slot_mapping, "
        "Tensor position_ids, Tensor cos_sin_cache, float eps, "
        "int cache_block_size, bool apply_q_norm=True) -> ()");
    ops.def(
        "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert("
        "Tensor q, Tensor kv, Tensor! q_fp8, Tensor! k_cache, "
        "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
        "Tensor fp8_scale, Tensor q_fp8_scale_inv, float eps, "
        "int cache_block_size, bool apply_q_norm=True) -> ()");

    ops.def(
      "fused_minimax_m3_qknorm_rope_kv_insert("
      "Tensor! qkv, Tensor q_norm_weight, Tensor k_norm_weight, "
      "Tensor cos_sin_cache, Tensor positions, int num_heads, "
      "int num_kv_heads, int rotary_dim, float eps, "
      "Tensor? index_q_norm_weight, Tensor? index_k_norm_weight, "
      "int num_index_heads, "
      "Tensor? slot_mapping, Tensor? index_slot_mapping, "
      "Tensor!? kv_cache, Tensor!? index_cache, "
      "int block_size, Tensor!? q_out, Tensor!? index_q_out, "
      "str kv_cache_dtype, bool skip_index_branch=False, "
      "Tensor!? q_fp8_out=None, float q_fp8_scale=1.0, "
      "Tensor? kv_k_scale=None, Tensor? kv_v_scale=None, "
      "bool write_qkv=True) -> ()");

    // MiniMax-M3 DSpark draft: Gemma k-norm + partial NeoX RoPE + K/V cache
    // insert for every draft layer's context K/V in one launch.
    ops.def(
        "fused_minimax_m3_dspark_context_kv("
        "Tensor all_kv, Tensor k_norm_weight, Tensor cos_sin_cache, "
        "Tensor positions, Tensor slot_mapping, Tensor! kv_cache, "
        "Tensor cache_offsets, Tensor k_scale, Tensor scale_offsets, "
        "int rotary_dim, float eps, str kv_cache_dtype) -> ()");

    // BF16/FP32 activation x FP32 weight -> FP32 router GEMM.
    ops.def("fp32_router_gemm(Tensor! output, Tensor mat_a, Tensor mat_b) -> ()");

#ifdef VLLM_ENABLE_BEAM_KERNELS
    // Beam's MNNVL all-reduce fused with its norm-residual-norm boundary.
    ops.def(
        "beam_allreduce_norm(Tensor input, Tensor residual, "
        "Tensor? post_weight, Tensor? next_weight, Tensor! hidden, "
        "Tensor!? normalized, int buffer_ptrs, Tensor! flags, "
        "int multicast_ptr, int local_ptr, int world, int rank, "
        "float post_eps, float next_eps, float x_scale, float r_scale, "
        "bool post_norm, bool next_norm, bool scaled, bool one_shot, "
        "bool small_batch, Tensor? experts, Tensor? expert_weights, "
        "Tensor? permutation, float routed_scale) -> ()");
    ops.def(
        "beam_allreduce(Tensor input, Tensor! output, int buffer_ptrs, "
        "Tensor! flags, int multicast_ptr, int world, int rank) -> ()");
#endif

    ops.def("get_cuda_view_from_cpu_tensor(Tensor cpu_tensor) -> Tensor");

}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {

    ops.impl("hadacore_transform", TORCH_BOX(&hadacore_transform));
    ops.impl("gptq_gemm", TORCH_BOX(&gptq_gemm));
      // Per-token group quantization
    ops.impl("per_token_group_fp8_quant", TORCH_BOX(&per_token_group_quant_fp8));
    ops.impl("per_token_group_fp8_quant_packed",
            TORCH_BOX(&per_token_group_quant_8bit_packed));
    ops.impl("per_token_group_quant_int8",
           TORCH_BOX(&per_token_group_quant_int8));
    ops.impl("fused_deepseek_v4_kv_rope_insert",
           TORCH_BOX(&fused_deepseek_v4_kv_rope_insert));
    ops.impl("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
           TORCH_BOX(&fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert));
    ops.impl(
        "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
        TORCH_BOX(&fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert));
    ops.impl(
        "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
        TORCH_BOX(&fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert));
    ops.impl("fused_minimax_m3_qknorm_rope_kv_insert",
           TORCH_BOX(&fused_minimax_m3_qknorm_rope_kv_insert));
    ops.impl("fused_minimax_m3_dspark_context_kv",
           TORCH_BOX(&fused_minimax_m3_dspark_context_kv));
    ops.impl("fp32_router_gemm", TORCH_BOX(fp32_router_gemm));

#ifdef VLLM_ENABLE_BEAM_KERNELS
    ops.impl("beam_allreduce_norm", TORCH_BOX(&beam_allreduce_norm));
    ops.impl("beam_allreduce", TORCH_BOX(&beam_allreduce));
#endif
#if defined(VLLM_ENABLE_FUSED_MQA_TOPK)
    ops.impl("fused_mqa_topk_prefill", TORCH_BOX(&fused_mqa_topk_prefill));
#endif
}
