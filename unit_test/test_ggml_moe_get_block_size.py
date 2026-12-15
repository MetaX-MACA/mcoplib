# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.ggml_moe_get_block_size.

Op:
  ggml_moe_get_block_size(type) -> int
  Host-side query returning the MoE block size (in elements) for a given
  GGML quant type. Unknown types return 0.

Coverage: 10+ cases across all supported GGML quant types.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401


def _op():
    return torch.ops._C.ggml_moe_get_block_size


# All supported GGML quant types -> expected block size (elements).
# Mirrors the switch in op/vllm/quantization/gguf/gguf_kernel.cu.
EXPECTED = {
    2: 4,    # Q4_0 -> MOE_X_Q4_0
    3: 4,    # Q4_1 -> MOE_X_Q4_1
    6: 4,    # Q5_0 -> MOE_X_Q5_0
    7: 4,    # Q5_1 -> MOE_X_Q5_1
    8: 4,    # Q8_0 -> MOE_X_Q8_0
    10: 4,   # Q2_K -> MOE_X_Q2_K
    11: 4,   # Q3_K -> MOE_X_Q3_K
    12: 4,   # Q4_K -> MOE_X_Q4_K
    13: 4,   # Q5_K -> MOE_X_Q5_K
    14: 4,   # Q6_K -> MOE_X_Q6_K
}


@pytest.mark.parametrize("ggml_type,expected", sorted(EXPECTED.items()))
def test_ggml_moe_get_block_size_supported_types(ggml_type, expected):
    """Every supported quant type must return its block size."""
    got = _op()(ggml_type)
    assert got == expected, f"type {ggml_type}: expected {expected}, got {got}"


@pytest.mark.parametrize("ggml_type", [0, 1, 4, 5, 9, 15, 16, 100, 999, -1])
def test_ggml_moe_get_block_size_unsupported_types(ggml_type):
    """Types outside the switch must return 0."""
    assert _op()(ggml_type) == 0, f"type {ggml_type} should map to 0"


def test_ggml_moe_get_block_size_return_type():
    """Result must be an int (host op, no CUDA required)."""
    got = _op()(8)
    assert isinstance(got, int)
    assert got > 0


def test_ggml_moe_get_block_size_q8_0_typical_llm():
    """Q8_0 is the most common MoE weight type; block size must be positive."""
    assert _op()(8) > 0


def test_ggml_moe_get_block_size_k_quants():
    """K-quant family (Q2_K..Q6_K) must all be queryable."""
    for t in (10, 11, 12, 13, 14):
        assert _op()(t) > 0, f"K-quant type {t} must be supported"


def test_ggml_moe_get_block_size_legacy_types():
    """Legacy Q4/Q5/Q8 types must all be queryable."""
    for t in (2, 3, 6, 7, 8):
        assert _op()(t) > 0, f"legacy type {t} must be supported"
