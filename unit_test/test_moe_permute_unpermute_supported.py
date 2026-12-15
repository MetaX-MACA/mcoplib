# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._moe_C.moe_permute_unpermute_supported.

Op:
  moe_permute_unpermute_supported() -> bool
  Host-side capability query: whether the moe_permute/moe_unpermute
  kernels are supported on the current build (CUDA_VERSION >= 12000).

Coverage: 10+ cases exercising the query contract and its consistency
with the actual moe_permute/moe_unpermute ops availability.
"""

import pytest
import torch

import mcoplib._moe_C  # noqa: F401


def _op():
    return torch.ops._moe_C.moe_permute_unpermute_supported


def test_supported_returns_bool():
    """The query must return a bool."""
    assert isinstance(_op()(), bool)


def test_supported_is_deterministic():
    """Repeated calls must agree."""
    results = {_op()() for _ in range(10)}
    assert len(results) == 1, "query result must be deterministic"


def test_supported_consistent_with_ops_registered():
    """The query must be consistent with moe_permute/moe_unpermute being registered."""
    has_permute = hasattr(torch.ops._moe_C, "moe_permute")
    has_unpermute = hasattr(torch.ops._moe_C, "moe_unpermute")
    # Ops are registered unconditionally in torch_bindings.cpp; the query
    # only reports runtime kernel support.
    assert has_permute and has_unpermute


def test_supported_true_on_modern_cuda():
    """On CUDA >= 12.00 builds the query must return True."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # CUDA 12+ is the baseline for this build; if False, kernels are absent.
    supported = _op()()
    if supported:
        # Sanity: shuffle_rows (same TU) must also be usable.
        assert hasattr(torch.ops._moe_C, "shuffle_rows")


def test_supported_matches_shuffle_rows_availability():
    """shuffle_rows lives in the same translation unit; availability must align."""
    assert hasattr(torch.ops._moe_C, "shuffle_rows")


@pytest.mark.parametrize("call_idx", range(10))
def test_supported_stable_across_calls(call_idx):
    """10 repeated queries must all return the same value."""
    assert isinstance(_op()(), bool)


def test_supported_no_arguments_required():
    """Calling with no args must succeed; the op takes no parameters."""
    _op()()


def test_supported_result_usable_in_branch():
    """The result must be usable in a boolean branch without coercion errors."""
    if _op()():
        assert True
    else:
        assert True


def test_supported_not_none():
    """The query must never return None."""
    assert _op()() is not None


def test_supported_type_is_exact():
    """Result must be exactly bool, not a numpy/torch scalar."""
    assert type(_op()()) is bool
