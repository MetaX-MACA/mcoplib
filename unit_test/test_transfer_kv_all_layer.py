# SPDX-License-Identifier: Apache-2.0

"""transfer_kv_all_layer 正确性测试：与 torch 参考实现逐位比对。

覆盖 launcher 全部分支、真实模型 KV 几何、SGLang 上游默认参数、
索引映射模式、部分搬运越界写、参数校验，以及共用 kernel 的其它算子冒烟。
"""

import numpy as np
import pytest
import torch

import mcoplib.sgl_kernel  # noqa: F401  注册 torch.ops.sgl_kernel.*


OP = torch.ops.sgl_kernel.transfer_kv_all_layer

DEVICE = "cuda"
DTYPE = torch.bfloat16
ELEM_BYTES = 2
WARP_SIZE = 32
SATURATE_WARPS = 2048


# ============================================================
# Shapes
# ============================================================
# 真实模型 KV 几何：(num_layers, num_tokens, item_size, block_quota, num_warps)
MODEL_SHAPES = [
    pytest.param(32, 8, 512, 256, 4, id="glm4_9b_style_l32_item512"),
    pytest.param(40, 8, 512, 256, 4, id="glm4_9b_l40_item512"),
    pytest.param(28, 8, 1024, 256, 4, id="qwen25_7b_l28_item1024"),
    pytest.param(32, 8, 2048, 256, 4, id="llama3_8b_l32_item2048"),
    pytest.param(80, 4, 2048, 256, 4, id="llama3_70b_l80_item2048"),
    pytest.param(46, 4, 4096, 256, 4, id="gemma2_27b_l46_item4096"),
    pytest.param(40, 4, 10240, 256, 4, id="llama2_13b_l40_item10240"),
    pytest.param(61, 4, 1024, 256, 4, id="qwen3_235b_l61_item1024"),
    # Qwen3-32B：64 层全 full attention，8 KV × 128 × 2B = 2048
    pytest.param(64, 8, 2048, 256, 4, id="qwen3_32b_l64_item2048"),
    # Qwen3.5-27B / Qwen3.8-27B(-FP8)：64 层每 4 层一个 full attention，KV 只有 16 层
    pytest.param(16, 8, 2048, 256, 4, id="qwen35_38_27b_l16_item2048"),
    # Qwen4-35B-A3B(-FP8)：40 层中 10 层 full attention，2 KV × 256 × 2B = 1024
    pytest.param(10, 8, 1024, 256, 4, id="qwen4_35b_a3b_l10_item1024"),
]

# SGLang 上游默认参数：block_quota=2, num_warps_per_block=32
UPSTREAM_DEFAULT_SHAPES = [
    pytest.param(32, 128, 2048, 2, 32, id="upstream_default_t128"),
    pytest.param(32, 1024, 2048, 2, 32, id="upstream_default_t1024"),
    pytest.param(32, 8192, 2048, 2, 32, id="upstream_default_t8192"),
]

BRANCH_SHAPES = [
    pytest.param(32, 8, 2048, 128, 4, id="split_vector"),
    pytest.param(22, 3, 5120, 128, 4, id="split_vector_large_item"),
    pytest.param(26, 512, 10240, 256, 8, id="split_vector_quad_large_item"),
    pytest.param(32, 8192, 2048, 256, 4, id="flat_vector_quad"),
    pytest.param(32, 1024, 2048, 128, 4, id="flat_vector_deep"),
    pytest.param(32, 4096, 256, 192, 4, id="flat_scalar_tiny_item"),
    pytest.param(32, 8192, 2048, 512, 4, id="flat_scalar_saturated"),
    pytest.param(32, 512, 2048, 256, 8, id="split_scalar_saturated"),
]

LAYER_SHAPES = [
    pytest.param(5, 512, 2048, 128, 4, id="layers_5"),
    pytest.param(16, 512, 2048, 128, 4, id="layers_16"),
    pytest.param(24, 512, 2048, 128, 4, id="layers_24"),
    pytest.param(36, 512, 2048, 128, 4, id="layers_36"),
    pytest.param(42, 512, 2048, 128, 4, id="layers_42"),
    pytest.param(48, 512, 2048, 128, 4, id="layers_48"),
    pytest.param(56, 512, 2048, 128, 4, id="layers_56"),
    pytest.param(60, 512, 2048, 128, 4, id="layers_60"),
    pytest.param(64, 512, 2048, 128, 4, id="layers_64"),
]

TOKEN_SHAPES = [
    pytest.param(32, 1, 2048, 128, 4, id="tokens_1"),
    pytest.param(32, 3, 2048, 128, 4, id="tokens_3"),
    pytest.param(32, 32, 2048, 128, 4, id="tokens_32"),
    pytest.param(32, 128, 2048, 128, 4, id="tokens_128"),
    pytest.param(32, 512, 2048, 128, 4, id="tokens_512"),
    pytest.param(32, 4096, 2048, 128, 4, id="tokens_4096"),
]

EDGE_SHAPES = [
    pytest.param(1, 1024, 2048, 256, 4, id="single_layer"),
    pytest.param(2, 1024, 2048, 256, 4, id="two_layers"),
    pytest.param(32, 2048, 512, 256, 4, id="item_512_boundary"),
    pytest.param(16, 2048, 1536, 256, 4, id="item_1536"),
    pytest.param(32, 2048, 520, 256, 4, id="item_not_16_aligned"),
    pytest.param(32, 1024, 2048, 1, 32, id="quota_1"),
    pytest.param(32, 1024, 2048, 128, 1, id="warps_1"),
    pytest.param(32, 1024, 2048, 128, 16, id="warps_16"),
    pytest.param(32, 1024, 2048, 512, 32, id="quota_512_warps_32"),
]

ALL_SHAPES = (MODEL_SHAPES + UPSTREAM_DEFAULT_SHAPES + BRANCH_SHAPES
              + LAYER_SHAPES + TOKEN_SHAPES + EDGE_SHAPES)

INDEX_MODE_SHAPES = [
    pytest.param(32, 1024, 2048, 256, 4, id="flat"),
    pytest.param(32, 512, 2048, 256, 8, id="split"),
    pytest.param(32, 8, 2048, 128, 4, id="split_small_tokens"),
    pytest.param(40, 8, 512, 256, 4, id="small_item"),
    pytest.param(32, 8192, 2048, 256, 4, id="large_tokens"),
    pytest.param(22, 3, 5120, 128, 4, id="large_item"),
]

PARTIAL_SHAPES = [
    pytest.param(32, 1024, 2048, 256, 4, id="flat"),
    pytest.param(32, 512, 2048, 256, 8, id="split"),
    pytest.param(40, 8, 512, 256, 4, id="small_item"),
    pytest.param(32, 8192, 2048, 256, 4, id="large_tokens"),
    pytest.param(22, 3, 5120, 128, 4, id="large_item"),
    pytest.param(32, 2048, 520, 256, 4, id="not_aligned"),
    pytest.param(1, 1024, 2048, 256, 4, id="single_layer"),
    pytest.param(32, 2048, 512, 256, 4, id="item_512_boundary"),
]

INVALID_QUOTA_WARPS = [(0, 4), (128, 0), (128, 33), (0, 0)]
INVALID_ITEM_SIZES = [2044, 4, 12]
SHARED_KERNEL_ITEM_SIZES = [512, 2048, 10240]


# ============================================================
# Helpers
# ============================================================
def _div_up(x, y):
    return (x + y - 1) // y


def _launcher_branch(num_layers, num_tokens, item_size, block_quota, num_warps):
    """镜像 transfer.cu 的 transfer_kv_launcher_adaptive，返回 (split_by_layer, vector_path)。"""
    items_per_warp_1d = _div_up(num_tokens, block_quota * num_warps)
    blocks_1d = _div_up(num_tokens, items_per_warp_1d * num_warps)
    tiny_item = item_size < WARP_SIZE * 16
    split_by_layer = (num_layers > 1) and (blocks_1d < block_quota) and (
        (not tiny_item) or (num_layers > 2 and blocks_1d * 3 <= block_quota))

    if split_by_layer:
        grid_y = min(num_layers, block_quota)
        grid_x = max(block_quota // grid_y, 1)
        items_per_warp = _div_up(num_tokens, grid_x * num_warps)
        total_warps = grid_x * grid_y * num_warps
    else:
        items_per_warp = items_per_warp_1d
        total_warps = blocks_1d * num_warps

    min_vector_bytes = WARP_SIZE * 16 if items_per_warp >= 4 else 4 * WARP_SIZE * 16
    saturated_1d = (not split_by_layer) and items_per_warp <= 4 and total_warps >= SATURATE_WARPS
    saturated_2d = (split_by_layer and items_per_warp >= 4
                    and SATURATE_WARPS <= total_warps < 2 * SATURATE_WARPS)
    vector_path = ((item_size % 16 == 0) and item_size >= min_vector_bytes
                   and not (num_layers <= 2 and items_per_warp < 4)
                   and not saturated_1d and not saturated_2d)
    return split_by_layer, vector_path


def _table(tensors):
    return torch.tensor(np.array([t.data_ptr() for t in tensors], dtype=np.uint64),
                        device=DEVICE, dtype=torch.uint64)


def _make_case(num_layers, num_tokens, item_size, index_mode="permute"):
    """index_mode 取 identity / permute / reverse / partial。

    permute 用两个独立置换，能抓 src/dst 写反；reverse 用逆序 src 配恒等 dst，
    能抓索引读取顺序错误；partial 只搬一半 token，配合越界写检测。
    """
    assert item_size % ELEM_BYTES == 0
    elements_per_item = item_size // ELEM_BYTES

    src_k = [torch.randn((num_tokens, elements_per_item), dtype=DTYPE, device=DEVICE)
             for _ in range(num_layers)]
    src_v = [torch.randn((num_tokens, elements_per_item), dtype=DTYPE, device=DEVICE)
             for _ in range(num_layers)]
    dst_k = [torch.zeros_like(t) for t in src_k]
    dst_v = [torch.zeros_like(t) for t in src_v]

    full = torch.arange(num_tokens, device=DEVICE, dtype=torch.long)
    if index_mode == "identity":
        src_idx, dst_idx = full, full
    elif index_mode == "permute":
        src_idx = torch.randperm(num_tokens, device=DEVICE, dtype=torch.long)
        dst_idx = torch.randperm(num_tokens, device=DEVICE, dtype=torch.long)
    elif index_mode == "reverse":
        src_idx, dst_idx = full.flip(0), full
    elif index_mode == "partial":
        half = max(1, num_tokens // 2)
        src_idx = full[:half]
        dst_idx = full[num_tokens - half:]
    else:
        raise ValueError(f"unknown index_mode: {index_mode}")

    return {
        "src_k": src_k, "src_v": src_v, "dst_k": dst_k, "dst_v": dst_v,
        "src_idx": src_idx, "dst_idx": dst_idx,
        "item_size": item_size, "num_layers": num_layers,
        "num_tokens": num_tokens,
    }


def _reference(case):
    """dst[dst_idx[i]] = src[src_idx[i]]，逐层执行。"""
    src_idx, dst_idx = case["src_idx"], case["dst_idx"]
    ref_k = [torch.zeros_like(t) for t in case["src_k"]]
    ref_v = [torch.zeros_like(t) for t in case["src_v"]]
    for layer in range(case["num_layers"]):
        ref_k[layer][dst_idx] = case["src_k"][layer][src_idx]
        ref_v[layer][dst_idx] = case["src_v"][layer][src_idx]
    return ref_k, ref_v


def _run_case(num_layers, num_tokens, item_size, block_quota, num_warps,
              index_mode="permute", check_untouched=False):
    assert torch.cuda.is_available()
    case = _make_case(num_layers, num_tokens, item_size, index_mode)

    OP(_table(case["src_k"]), _table(case["dst_k"]),
       _table(case["src_v"]), _table(case["dst_v"]),
       case["src_idx"], case["dst_idx"],
       item_size, num_layers, block_quota, num_warps)
    torch.cuda.synchronize()

    ref_k, ref_v = _reference(case)
    for layer in range(num_layers):
        assert torch.equal(case["dst_k"][layer], ref_k[layer]), \
            f"layer {layer} K 与参考不一致 (index_mode={index_mode})"
        assert torch.equal(case["dst_v"][layer], ref_v[layer]), \
            f"layer {layer} V 与参考不一致 (index_mode={index_mode})"

    if check_untouched:
        touched = torch.zeros(num_tokens, dtype=torch.bool, device=DEVICE)
        touched[case["dst_idx"]] = True
        untouched = ~touched
        if untouched.any():
            for layer in range(num_layers):
                assert case["dst_k"][layer][untouched].abs().sum().item() == 0, \
                    f"layer {layer} K 未命中的行被改写"
                assert case["dst_v"][layer][untouched].abs().sum().item() == 0, \
                    f"layer {layer} V 未命中的行被改写"


# ============================================================
# Reference comparison
# ============================================================
@pytest.mark.parametrize("num_layers,num_tokens,item_size,block_quota,num_warps", ALL_SHAPES)
def test_against_reference(num_layers, num_tokens, item_size, block_quota, num_warps):
    _run_case(num_layers, num_tokens, item_size, block_quota, num_warps)


# ============================================================
# Index modes
# ============================================================
@pytest.mark.parametrize("index_mode", ["identity", "permute", "reverse"])
@pytest.mark.parametrize("num_layers,num_tokens,item_size,block_quota,num_warps", INDEX_MODE_SHAPES)
def test_index_modes(num_layers, num_tokens, item_size, block_quota, num_warps, index_mode):
    _run_case(num_layers, num_tokens, item_size, block_quota, num_warps,
              index_mode=index_mode)


# ============================================================
# Partial transfer
# ============================================================
@pytest.mark.parametrize("num_layers,num_tokens,item_size,block_quota,num_warps", PARTIAL_SHAPES)
def test_partial_transfer_untouched(num_layers, num_tokens, item_size,
                                    block_quota, num_warps):
    _run_case(num_layers, num_tokens, item_size, block_quota, num_warps,
              index_mode="partial", check_untouched=True)


# ============================================================
# Branch coverage
# ============================================================
def test_launcher_branch_coverage():
    covered = set()
    for param in ALL_SHAPES:
        num_layers, num_tokens, item_size, block_quota, num_warps = param.values
        covered.add(_launcher_branch(num_layers, num_tokens, item_size,
                                     block_quota, num_warps))
    expected = {(False, False), (False, True), (True, False), (True, True)}
    missing = expected - covered
    assert not missing, f"以下 launcher 分支未被测试覆盖: {missing}"


# ============================================================
# Degenerate input and argument validation
# ============================================================
def test_empty_indices():
    case = _make_case(8, 16, 2048)
    empty = torch.empty(0, dtype=torch.long, device=DEVICE)
    OP(_table(case["src_k"]), _table(case["dst_k"]),
       _table(case["src_v"]), _table(case["dst_v"]),
       empty, empty, 2048, 8, 128, 4)
    torch.cuda.synchronize()
    for layer in range(8):
        assert case["dst_k"][layer].abs().sum().item() == 0
        assert case["dst_v"][layer].abs().sum().item() == 0


@pytest.mark.parametrize("block_quota,num_warps", INVALID_QUOTA_WARPS)
def test_invalid_quota_and_warps(block_quota, num_warps):
    case = _make_case(8, 128, 2048)
    with pytest.raises(RuntimeError):
        OP(_table(case["src_k"]), _table(case["dst_k"]),
           _table(case["src_v"]), _table(case["dst_v"]),
           case["src_idx"], case["dst_idx"], 2048, 8, block_quota, num_warps)


@pytest.mark.parametrize("item_size", INVALID_ITEM_SIZES)
def test_invalid_item_alignment(item_size):
    case = _make_case(8, 128, item_size)
    with pytest.raises(RuntimeError):
        OP(_table(case["src_k"]), _table(case["dst_k"]),
           _table(case["src_v"]), _table(case["dst_v"]),
           case["src_idx"], case["dst_idx"], item_size, 8, 128, 4)


def test_invalid_layer_count():
    case = _make_case(8, 128, 2048)
    with pytest.raises(RuntimeError):
        OP(_table(case["src_k"]), _table(case["dst_k"]),
           _table(case["src_v"]), _table(case["dst_v"]),
           case["src_idx"], case["dst_idx"], 2048, 7, 128, 4)


def test_invalid_index_length_mismatch():
    case = _make_case(8, 128, 2048)
    with pytest.raises(RuntimeError):
        OP(_table(case["src_k"]), _table(case["dst_k"]),
           _table(case["src_v"]), _table(case["dst_v"]),
           case["src_idx"][:64], case["dst_idx"], 2048, 8, 128, 4)


# ============================================================
# Shared kernel smoke
# ============================================================
@pytest.mark.parametrize("item_size", SHARED_KERNEL_ITEM_SIZES)
def test_shared_kernel_other_ops(item_size):
    case = _make_case(16, 512, item_size, "permute")
    src_k, src_v = case["src_k"][0], case["src_v"][0]
    src_idx, dst_idx = case["src_idx"], case["dst_idx"]
    dst_k = torch.zeros_like(src_k)
    dst_v = torch.zeros_like(src_v)

    torch.ops.sgl_kernel.transfer_kv_per_layer(
        src_k, dst_k, src_v, dst_v, src_idx, dst_idx, item_size, 256, 4)
    torch.cuda.synchronize()

    exp_k = torch.zeros_like(src_k)
    exp_v = torch.zeros_like(src_v)
    exp_k[dst_idx] = src_k[src_idx]
    exp_v[dst_idx] = src_v[src_idx]
    assert torch.equal(dst_k, exp_k), "transfer_kv_per_layer K 结果异常"
    assert torch.equal(dst_v, exp_v), "transfer_kv_per_layer V 结果异常"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
