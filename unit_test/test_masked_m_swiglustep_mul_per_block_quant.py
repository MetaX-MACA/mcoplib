"""Contract tests supplementing the MC3-18544 byte-exact Triton comparison."""
import pytest
import torch

from mcoplib.custom_ops import masked_m_swiglustep_mul_per_block_quant as quant

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def assert_valid_equal(actual, expected, counts):
    for e, n in enumerate(counts.tolist()):
        assert torch.equal(actual[0][e, :n].view(torch.uint8),
                           expected[0][e, :n].view(torch.uint8))
        assert torch.equal(actual[1][e, :n], expected[1][e, :n])


@pytest.mark.parametrize("hidden", [128, 384, 1536])
@pytest.mark.parametrize("shared", [-1, 11])
def test_strided_inputs(hidden, shared):
    torch.manual_seed(17)
    # Exercise non-unit feature/count strides and padding in expert/token strides.
    y = torch.randn((24, 34, 4 * hidden), device="cuda", dtype=torch.bfloat16)[::2, ::2, ::2]
    counts = torch.tensor([0, 1, 2, 3, 5, 8, 13, 17, 0, 4, 11, 16],
                          device="cuda", dtype=torch.int32)
    strided_counts = torch.empty(24, device="cuda", dtype=torch.int32)[::2]
    strided_counts.copy_(counts)
    args = dict(shared_expert=shared, shared_limit=3.0)
    actual = quant(y, strided_counts, **args)
    expected = quant(y.contiguous(), counts, **args)
    assert actual[1].stride() == (17 * hidden // 128, 1, 17)
    assert_valid_equal(actual, expected, counts)


@pytest.mark.parametrize("shape", [(0, 17, 3072), (11, 0, 3072)])
def test_empty(shape):
    y = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    counts = torch.zeros(shape[0], device="cuda", dtype=torch.int32)
    q, s = quant(y, counts)
    assert q.shape == (*shape[:2], 1536)
    assert s.shape == (*shape[:2], 12)
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
    assert s.stride() == (shape[1] * 12, 1, shape[1])


def test_zero_and_shared_scale_floor():
    y = torch.zeros((12, 3, 3072), device="cuda", dtype=torch.bfloat16)
    counts = torch.full((12,), 3, device="cuda", dtype=torch.int32)
    q, s = quant(y, counts, shared_expert=11)
    assert torch.count_nonzero(q.float()) == 0
    routed_scale = torch.tensor(1e-10, device="cuda") * (1.0 / 448)
    shared_scale = torch.tensor(1.0 / 512, device="cuda") / torch.tensor(448., device="cuda")
    assert torch.equal(s[:11], routed_scale.expand_as(s[:11]))
    assert torch.equal(s[11], shared_scale.expand_as(s[11]))


def test_graph_reads_updated_counts_and_input():
    y = torch.randn((12, 32, 3072), device="cuda", dtype=torch.bfloat16)
    counts = torch.zeros(12, device="cuda", dtype=torch.int32)
    args = dict(shared_expert=11, shared_limit=0.)
    quant(y, counts, **args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = quant(y, counts, **args)
    for n in (1, 32, 7, 0):
        counts.fill_(n)
        y.add_(0.125)
        graph.replay()
        expected = quant(y, counts, **args)
        assert_valid_equal(actual, expected, counts)


@pytest.mark.parametrize("case", ["dtype", "counts_dtype", "counts_shape", "width", "group", "shared"])
def test_invalid_metadata(case):
    y = torch.empty((11, 3, 3072), device="cuda", dtype=torch.bfloat16)
    counts = torch.zeros(11, device="cuda", dtype=torch.int32)
    kwargs = {}
    if case == "dtype":
        y = y.float()
    elif case == "counts_dtype":
        counts = counts.long()
    elif case == "counts_shape":
        counts = counts[:10]
    elif case == "width":
        y = y[..., :3071]
    elif case == "group":
        kwargs["group_size"] = 64
    else:
        kwargs["shared_expert"] = 11
    with pytest.raises(RuntimeError):
        quant(y, counts, **kwargs)


@pytest.mark.parametrize("shared", [-1, 11])
def test_exact_zero_and_fp8_underflow_sign(shared):
    y = torch.zeros((12, 2, 3072), device="cuda", dtype=torch.bfloat16)
    y[:, 0, 1536:] = -1.0
    y[:, 1, :1536] = 1.0
    y[:, 1, 1536:] = -1e-20
    counts = torch.full((12,), 2, device="cuda", dtype=torch.int32)
    q, _ = quant(y, counts, shared_expert=shared)
    # MACA Triton packed FMA +0 normalizes an exact zero product to +0.
    assert torch.equal(q[:, 0].view(torch.uint8), torch.zeros_like(q[:, 0], dtype=torch.uint8))
    # A negative nonzero value rounded to zero by FP8 retains its sign.
    assert torch.equal(q[:, 1].view(torch.uint8), torch.full_like(q[:, 1], 128, dtype=torch.uint8))


@pytest.mark.parametrize("shared", [-1, 11])
def test_subnormal_sigmoid_and_exp_overflow(shared):
    y = torch.ones((12, 4, 3072), device="cuda", dtype=torch.bfloat16)
    for row, gate in enumerate((-87.5, -88.0, -88.5, -100.0)):
        y[:, row, :1536] = gate
    counts = torch.full((12,), 4, device="cuda", dtype=torch.int32)
    q, _ = quant(y, counts, shared_expert=shared)
    # The first three sigmoid values are nonzero subnormals; after multiplying
    # the negative gate, FP8 underflow must retain the negative sign.
    assert torch.equal(q[:, :3].view(torch.uint8), torch.full_like(q[:, :3], 128, dtype=torch.uint8))
    # exp(100) overflows: sigmoid is exactly zero and FMA +0 gives +0.
    assert torch.equal(q[:, 3].view(torch.uint8), torch.zeros_like(q[:, 3], dtype=torch.uint8))



@pytest.mark.parametrize("hidden", [128, 384, 1536])
@pytest.mark.parametrize("shared", [-1, 11])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("capacity", [1, 17])
def test_single_token_matches_multi_token_path(hidden, shared, strided, capacity):
    """Different GPU counts must preserve every group across lane-layout changes."""
    torch.manual_seed(81)
    width = 2 * hidden
    y = torch.randn((12, max(capacity, 2), width * (2 if strided else 1)),
                    device="cuda", dtype=torch.bfloat16)
    if strided:
        y = y[..., ::2]
    counts = torch.tensor([0, 1, 2, 1, 0, 2, 1, 2, 1, 0, 2, 1],
                          device="cuda", dtype=torch.int32).clamp_max(capacity)
    args = dict(shared_expert=shared, shared_limit=3.0)
    # Force the reference call through the normal path while preserving inputs.
    expected = quant(y, torch.full_like(counts, 2), **args)
    actual = quant(y[:, :capacity], counts, **args)
    assert_valid_equal(actual, expected, counts)


@pytest.mark.parametrize("capacity", [0, 1, 17])
def test_fake_tensor_layout(capacity):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        y = torch.empty((12, capacity, 3072), device="cuda", dtype=torch.bfloat16)
        counts = torch.empty(12, device="cuda", dtype=torch.int32)
        q, s = quant(y, counts, shared_expert=11)
        assert q.shape == (12, capacity, 1536)
        assert q.dtype == torch.float8_e4m3fn
        assert s.shape == (12, capacity, 12)
        assert s.dtype == torch.float32
        assert s.stride() == (capacity * 12, 1, capacity)


def test_vllm_dispatcher_registration():
    assert torch._C._dispatch_has_kernel_for_dispatch_key(
        "_C::masked_m_swiglustep_mul_per_block_quant", "CUDA")
    y = torch.randn((11, 3, 3072), device="cuda", dtype=torch.bfloat16)
    counts = torch.tensor([0, 1, 2, 3, 1, 0, 2, 1, 3, 2, 1],
                          device="cuda", dtype=torch.int32)
    direct = torch.ops._C.masked_m_swiglustep_mul_per_block_quant(y, counts)
    assert_valid_equal(direct, quant(y, counts), counts)
