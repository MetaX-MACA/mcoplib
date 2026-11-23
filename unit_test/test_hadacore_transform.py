# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness of the Hadacore Hadamard-transform kernel.

MACA port of vLLM's ``tests/kernels/quantization/test_hadacore.py``.

``hadacore_transform`` applies the normalized Sylvester (natural-order)
Hadamard transform along the last dimension::

    y = x @ H_n^T / sqrt(n),   H_n[i, j] = (-1) ** popcount(i & j)

The MACA implementation has two launch paths, so the grid below spans both:

* ``n < 1024``    -> one block of ``n`` threads per row (shared-memory butterfly)
* ``n >= 1024``   -> one block of 1024 threads per row, ``n / 1024`` values per
  thread (``n`` up to ``2**15``)

The kernel is only defined for fp16/bf16 and power-of-two ``n``; other inputs
must be rejected by the host wrapper.
"""

import math

import pytest
import torch

import mcoplib._C  # noqa: F401 - registers torch.ops._C operators


def _has_op() -> bool:
    return hasattr(torch.ops._C, "hadacore_transform")


pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires an accelerator"
    ),
    pytest.mark.skipif(
        not _has_op(), reason="hadacore_transform is unavailable"
    ),
]


def _hadamard_matrix(size, dtype=torch.float64, device="cuda"):
    """Sylvester Hadamard matrix, matching compressed_tensors' deterministic
    construction (unnormalized +/-1 entries)."""
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < size:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0
        )
    return h / math.sqrt(size)


def _fwht(x):
    """Natural-order Walsh-Hadamard transform, y_j = sum_i (-1)^popcount(i&j) x_i.

    Same operator as ``x @ H_n^T / sqrt(n)`` but O(n log n), so it also works
    for sizes where materializing ``H_n`` would not fit in memory.
    """
    shape = x.shape
    n = shape[-1]
    h = 1
    while h < n:
        x = x.reshape(*shape[:-1], -1, 2 * h)
        a = x[..., :h]
        b = x[..., h:]
        x = torch.cat((a + b, a - b), dim=-1).reshape(shape)
        h *= 2
    return x / math.sqrt(n)


def _one_hot_rows(batch_size, hidden_dim, dtype):
    """Rows of the identity matrix (row i has a 1 at column i % hidden_dim)."""
    x = torch.zeros((batch_size, hidden_dim), dtype=dtype, device="cuda")
    rows = torch.arange(batch_size, device="cuda")
    x[rows, rows % hidden_dim] = 1
    return x


@pytest.mark.parametrize("batch_size", [1, 32])
@pytest.mark.parametrize("hidden_dim", [2**n for n in range(10)])
def test_hadacore_identity(batch_size, hidden_dim):
    """Official check: identity rows are mapped onto normalized Hadamard rows,
    and applying the transform twice returns the input."""
    x = _one_hot_rows(batch_size, hidden_dim, torch.bfloat16)
    hadamard = _hadamard_matrix(hidden_dim)

    y = torch.ops._C.hadacore_transform(x.clone(), True)
    y_true = (x.to(hadamard.dtype) @ hadamard.T).to(y.dtype)
    assert torch.allclose(y, y_true)

    y = torch.ops._C.hadacore_transform(y, True)
    assert torch.allclose(y, x)


# n = 2**9 is the largest shared-memory (small) kernel size; 2**10 .. 2**15 are
# the cooperative-per-row (big) kernel sizes K = 1, 2, 4, 8, 16, 32.
@pytest.mark.parametrize("batch_size", [1, 32])
@pytest.mark.parametrize("hidden_dim", [2**n for n in range(9, 16)])
def test_hadacore_matches_reference(batch_size, hidden_dim):
    """Both MACA launch paths match the reference transform exactly on 0/1
    inputs (all butterfly stages stay exact, only the final scale is rounded)."""
    x = _one_hot_rows(batch_size, hidden_dim, torch.bfloat16)
    ref = _fwht(x.double()).to(torch.bfloat16)

    y = torch.ops._C.hadacore_transform(x.clone(), True)
    assert y.shape == x.shape
    assert torch.allclose(y, ref)

    y = torch.ops._C.hadacore_transform(y, True)
    assert torch.allclose(y, x)


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch_size", [1, 7, 32])
@pytest.mark.parametrize("hidden_dim", [1, 16, 256, 1024, 4096, 32768])
def test_hadacore_random_input(batch_size, hidden_dim, dtype, inplace):
    """Arbitrary values; batch_size=7 with small hidden_dim exercises the
    row-padding path (numel % 256 != 0)."""
    torch.manual_seed(batch_size * 1000 + hidden_dim)
    x = torch.randn((batch_size, hidden_dim), dtype=dtype, device="cuda")
    ref = _fwht(x.double()).to(dtype)
    x_orig = x.clone()

    y = torch.ops._C.hadacore_transform(x, inplace)

    # One bf16/fp16 ulp of slack: the kernel accumulates in fp32 while the
    # reference uses fp64, so results next to a rounding boundary may differ.
    rtol = 2**-7 if dtype == torch.bfloat16 else 2**-10
    torch.testing.assert_close(y, ref, rtol=rtol, atol=rtol)

    if not inplace:
        torch.testing.assert_close(x, x_orig, rtol=0, atol=0)
    elif x.numel() % 256 == 0:
        # No padding needed: the transform is applied to the caller's storage.
        assert y.data_ptr() == x.data_ptr()


@pytest.mark.parametrize("hidden_dim", [128, 1024])
def test_hadacore_non_contiguous_input(hidden_dim):
    """A strided last dim forces the host wrapper's contiguous() copy."""
    batch_size = 16
    base = torch.randn(
        (batch_size, 2 * hidden_dim), dtype=torch.bfloat16, device="cuda"
    )
    x = base[:, ::2]
    assert x.stride(-1) == 2

    ref = _fwht(x.contiguous().double()).to(torch.bfloat16)
    y = torch.ops._C.hadacore_transform(x, True)

    assert y.shape == x.shape
    torch.testing.assert_close(y, ref, rtol=2**-7, atol=2**-7)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((4, 100), torch.bfloat16),  # not a power of two
        ((4, 1 << 16), torch.bfloat16),  # above the 2**15 limit
        ((4, 128), torch.float32),  # unsupported dtype
    ],
)
def test_hadacore_rejects_unsupported_inputs(shape, dtype):
    x = torch.zeros(shape, dtype=dtype, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops._C.hadacore_transform(x, True)
