# SPDX-License-Identifier: Apache-2.0
"""FakeTensor registrations for native vLLM operators.

Import once before tracing/compiling direct torch.ops._C calls. This module
loads the native extension and registers metadata functions, not call wrappers.
"""

import torch
import mcoplib._C  # noqa: F401 -- register native schemas before their fake kernels


# Older builds can still import the module without providing this operator.
if hasattr(torch.ops._C, "step5_fused_qk_norm_rope_fp8_cache"):
    @torch.library.register_fake("_C::step5_fused_qk_norm_rope_fp8_cache")
    def _step5_fused_qk_norm_rope_fp8_cache_fake(
        qkv, q_weight, k_weight, cos, sin, positions, slot_mapping,
        q_scale, k_scale, v_scale, q_out, kv_cache, num_q_heads,
        num_kv_heads, rotary_pairs, prefill, eps=1e-6, norm_weight_bias=1.0,
    ):
        return q_out.new_empty((0,))
