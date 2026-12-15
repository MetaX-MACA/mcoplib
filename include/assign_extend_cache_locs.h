#pragma once
#include <ATen/ATen.h>

// Write caller-owned output on the current stream without host synchronization.
void assign_extend_cache_locs(
    const at::Tensor& req_pool_indices, const at::Tensor& req_to_token,
    const at::Tensor& start_offset, const at::Tensor& end_offset,
    at::Tensor out_cache_loc, int64_t pool_len);

void assign_extend_cache_locs_uniform(
    const at::Tensor& req_pool_indices, const at::Tensor& req_to_token,
    const at::Tensor& start_offset, at::Tensor out_cache_loc,
    int64_t pool_len, int64_t draft_token_num);
