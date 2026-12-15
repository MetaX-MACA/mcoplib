# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the C500-tuned ``fp32_router_gemm`` op.

The op computes ``output = mat_a @ mat_b.T`` in fp32:

    torch.ops._C.fp32_router_gemm(output, mat_a, mat_b)

    output : [num_tokens, num_experts]  float32 (out-variant, caller allocated)
    mat_a  : [num_tokens, hidden_dim]   float32 or bfloat16
    mat_b  : [num_experts, hidden_dim]  float32 (router weight)

Unlike ``vllm/tests/kernels/test_fp32_router_gemm.py`` this test is derived from
the mcoplib implementation (``op/vllm/fp32_router_gemm_entry.cu`` and
``op/vllm/fp32_router_gemm.cu``) rather than from the upstream kernel:

* the supported shape table and the per-shape ``num_tokens`` limit come from
  ``fp32_router_gemm_supported`` / ``Fp32LoopUnroller`` / ``INSTANTIATE_LARGE``;
* ``invokeFp32RouterGemm`` specializes the launch geometry per (dtype, shape, M)
  (block size x experts-per-block x token-groups). Every instantiated M is
  swept, and each test id carries the geometry that M selects so a failure
  points at the tuned branch that produced it;
* the out-variant contract (buffer shape/dtype/device/contiguity) and the
  entry's validation errors are checked explicitly.

Correctness baseline: the float64 product on device.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401  Registers torch.ops._C.fp32_router_gemm.

# Absolute tolerance for the fp32 kernel vs a float64 reference; bf16
# activations get a looser bound, as in the upstream test.
ATOL_FP32 = 2e-4
ATOL_BF16 = 2e-2

# (hidden_dim, num_experts) -> maximum instantiated num_tokens.
# Mirrors fp32_router_gemm_supported() plus FP32_MAX_TOKENS / INSTANTIATE_LARGE.
SUPPORTED_SHAPES = {
    (3072, 256): 32,
    (6144, 128): 32,
    (6144, 256): 32,
    (5120, 256): 48,
    (4096, 352): 32,
    (8192, 256): 32,
}

DTYPES = [torch.float32, torch.bfloat16]

SHAPE_IDS = [f"h{h}-e{e}" for h, e in SUPPORTED_SHAPES]


def geometry(hidden_dim: int, num_experts: int, num_tokens: int, dtype) -> str:
    """Launch geometry selected by invokeFp32RouterGemm on this device.

    MetaX parts are not in the Blackwell family, so the `isBlackwellFamily()`
    branches fall back to the C500 geometries shown here. Only used to label
    the parametrized cases -- it mirrors the C++ dispatch, it does not drive
    the op.

    Every geometry is one wave: blockDim * VPT == hidden_dim with VPT a
    multiple of 8 (the vector load width), and blockDim * token_groups <= 1024.
    """
    shape = (hidden_dim, num_experts)
    if dtype == torch.bfloat16:
        if shape == (256, 3072):
            if num_tokens >= 14 and num_tokens % 2 == 0:
                return "192x2xTG2"  # VPT 16
            if 8 <= num_tokens <= 12 and num_tokens % 2 == 0:
                return "192x1xTG2"  # VPT 16
            return "384x1"  # VPT 8
        if shape == (128, 6144):
            if num_tokens >= 12 and num_tokens % 2 == 0:
                return "192x1xTG2"  # VPT 32
            if 6 <= num_tokens < 12 and num_tokens % 2 == 0:
                return "384x1xTG2"  # VPT 16
            return "384x1"  # VPT 16
        if shape == (256, 6144):
            if num_tokens >= 16 and num_tokens % 2 == 0:
                return "192x2xTG2"  # VPT 32
            return "384x2"  # VPT 16
    # fp32 activation always takes the one-wave default, as do the shapes
    # without a tuned branch: 8 hidden elements per thread.
    return f"{hidden_dim // 8}x1"


def _case_id(num_tokens: int, hidden_dim: int, num_experts: int, dtype) -> str:
    return (
        f"{num_tokens}tok-h{hidden_dim}-e{num_experts}-"
        f"{str(dtype).replace('torch.', '')}-{geometry(hidden_dim, num_experts, num_tokens, dtype)}"
    )


def _all_cases():
    """Every (M, shape, dtype) combination the entry instantiates."""
    cases = []
    for (hidden_dim, num_experts), max_tokens in SUPPORTED_SHAPES.items():
        for dtype in DTYPES:
            for num_tokens in range(1, max_tokens + 1):
                cases.append(
                    pytest.param(
                        num_tokens,
                        hidden_dim,
                        num_experts,
                        dtype,
                        id=_case_id(num_tokens, hidden_dim, num_experts, dtype),
                    )
                )
    return cases


CASES = _all_cases()


def _op(mat_a: torch.Tensor, mat_b: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        (mat_a.shape[0], mat_b.shape[0]), dtype=torch.float32, device=mat_a.device
    )
    torch.ops._C.fp32_router_gemm(out, mat_a, mat_b)
    return out


def _ref(mat_a: torch.Tensor, mat_b: torch.Tensor) -> torch.Tensor:
    """Reference: float64 product on device, rounded back to float32."""
    return (mat_a.double() @ mat_b.double().t()).float()


def _make_inputs(num_tokens, hidden_dim, num_experts, dtype, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    mat_a = torch.randn(num_tokens, hidden_dim, dtype=dtype, device=device)
    mat_b = torch.randn(num_experts, hidden_dim, dtype=torch.float32, device=device)
    return mat_a, mat_b


@pytest.mark.parametrize("num_tokens,hidden_dim,num_experts,dtype", CASES)
def test_router_gemm(num_tokens, hidden_dim, num_experts, dtype):
    """Every instantiated M matches the float64 reference in its tuned branch."""
    mat_a, mat_b = _make_inputs(num_tokens, hidden_dim, num_experts, dtype)

    out = _op(mat_a, mat_b)
    ref = _ref(mat_a, mat_b)

    assert out.shape == (num_tokens, num_experts)
    assert out.dtype == torch.float32
    torch.testing.assert_close(
        out, ref, atol=ATOL_FP32 if dtype == torch.float32 else ATOL_BF16, rtol=0
    )


@pytest.mark.parametrize(
    "hidden_dim,num_experts", list(SUPPORTED_SHAPES), ids=SHAPE_IDS
)
def test_output_shape_and_dtype(hidden_dim, num_experts):
    """The out-variant fills exactly the caller's [M, E] fp32 buffer."""
    mat_a, mat_b = _make_inputs(4, hidden_dim, num_experts, torch.float32)

    out = _op(mat_a, mat_b)

    assert out.shape == (4, num_experts)
    assert out.dtype == torch.float32
    assert out.device.type == "cuda"
    assert out.is_contiguous()


@pytest.mark.parametrize(
    "hidden_dim,num_experts", list(SUPPORTED_SHAPES), ids=SHAPE_IDS
)
def test_max_tokens_boundary(hidden_dim, num_experts):
    """The largest instantiated M works and M + 1 is rejected by the entry."""
    max_tokens = SUPPORTED_SHAPES[(hidden_dim, num_experts)]

    mat_a, mat_b = _make_inputs(max_tokens, hidden_dim, num_experts, torch.float32)
    out = _op(mat_a, mat_b)
    torch.testing.assert_close(out, _ref(mat_a, mat_b), atol=ATOL_FP32, rtol=0)

    too_many, _ = _make_inputs(
        max_tokens + 1, hidden_dim, num_experts, torch.float32
    )
    with pytest.raises(Exception, match="num_tokens"):
        _op(too_many, mat_b)


@pytest.mark.parametrize(
    "hidden_dim,num_experts", list(SUPPORTED_SHAPES), ids=SHAPE_IDS
)
def test_zero_tokens_returns_empty(hidden_dim, num_experts):
    """M=0 is a graceful no-op returning the caller's empty [0, E] buffer."""
    device = torch.device("cuda")
    mat_a = torch.empty(0, hidden_dim, dtype=torch.float32, device=device)
    mat_b = torch.randn(num_experts, hidden_dim, dtype=torch.float32, device=device)

    out = _op(mat_a, mat_b)

    assert out.shape == (0, num_experts)
    assert out.dtype == torch.float32


@pytest.mark.parametrize(
    "hidden_dim,num_experts", list(SUPPORTED_SHAPES), ids=SHAPE_IDS
)
def test_output_buffer_contract(hidden_dim, num_experts):
    """The entry validates the caller-allocated output buffer."""
    device = torch.device("cuda")
    mat_a, mat_b = _make_inputs(4, hidden_dim, num_experts, torch.float32)

    # Wrong token count in the output buffer.
    with pytest.raises(Exception, match="shape"):
        torch.ops._C.fp32_router_gemm(
            torch.empty((3, num_experts), dtype=torch.float32, device=device),
            mat_a,
            mat_b,
        )

    # Wrong expert count in the output buffer.
    with pytest.raises(Exception, match="shape"):
        torch.ops._C.fp32_router_gemm(
            torch.empty((4, num_experts + 1), dtype=torch.float32, device=device),
            mat_a,
            mat_b,
        )

    # Output must be fp32.
    with pytest.raises(Exception, match="float32"):
        torch.ops._C.fp32_router_gemm(
            torch.empty((4, num_experts), dtype=torch.bfloat16, device=device),
            mat_a,
            mat_b,
        )

    # Output must be contiguous.
    wide = torch.empty((4, num_experts * 2), dtype=torch.float32, device=device)
    with pytest.raises(Exception, match="contiguous"):
        torch.ops._C.fp32_router_gemm(wide[:, :num_experts], mat_a, mat_b)

    # Output and inputs must be 2-D.
    with pytest.raises(Exception, match="2-D"):
        torch.ops._C.fp32_router_gemm(
            torch.empty((4, num_experts), dtype=torch.float32, device=device),
            mat_a.unsqueeze(0),
            mat_b,
        )


@pytest.mark.parametrize(
    "hidden_dim,num_experts", list(SUPPORTED_SHAPES), ids=SHAPE_IDS
)
def test_rejects_invalid_inputs(hidden_dim, num_experts):
    """The entry must fail loudly, never compute silently wrong results."""
    device = torch.device("cuda")
    mat_b = torch.randn(num_experts, hidden_dim, dtype=torch.float32, device=device)

    # Unsupported (hidden_dim, num_experts) pair.
    with pytest.raises(Exception, match="supported"):
        _op(
            torch.randn(4, 1024, dtype=torch.float32, device=device),
            torch.randn(64, 1024, dtype=torch.float32, device=device),
        )

    # Activation / weight hidden sizes disagree.
    with pytest.raises(Exception, match="hidden_dim"):
        _op(
            torch.randn(4, hidden_dim, dtype=torch.float32, device=device),
            torch.randn(num_experts, hidden_dim * 2, dtype=torch.float32, device=device),
        )

    # Non-contiguous activation (a column-slice view).
    wide = torch.randn(4, hidden_dim * 2, dtype=torch.float32, device=device)
    with pytest.raises(Exception, match="contiguous"):
        _op(wide[:, :hidden_dim], mat_b)

    # Wrong weight dtype (bf16 weight is not a supported layout).
    with pytest.raises(Exception, match="float32"):
        _op(
            torch.randn(4, hidden_dim, dtype=torch.float32, device=device),
            mat_b.to(torch.bfloat16),
        )

    # fp16 activation (only fp32 / bf16 are accepted).
    with pytest.raises(Exception, match="float32 or bfloat16"):
        _op(
            torch.randn(4, hidden_dim, dtype=torch.float16, device=device), mat_b
        )


@pytest.mark.parametrize(
    "hidden_dim,num_experts", list(SUPPORTED_SHAPES), ids=SHAPE_IDS
)
def test_cuda_graph_capture(hidden_dim, num_experts):
    """The op allocates nothing and must be capturable/replayable in a graph."""
    device = torch.device("cuda")
    num_tokens = 16
    mat_a, mat_b = _make_inputs(num_tokens, hidden_dim, num_experts, torch.float32)
    out = torch.empty((num_tokens, num_experts), dtype=torch.float32, device=device)

    # Warm up outside capture so lazy one-time setup is done.
    torch.ops._C.fp32_router_gemm(out, mat_a, mat_b)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops._C.fp32_router_gemm(out, mat_a, mat_b)

    mat_a.normal_()
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(out, _ref(mat_a, mat_b), atol=ATOL_FP32, rtol=0)
