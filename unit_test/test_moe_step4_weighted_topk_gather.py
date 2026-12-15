"""Test for `step4_weighted_topk_gather` (op/moe_step4_weighted_topk_gather.cu).

计算语义：对每个 token，把 K 个 slice 按 router weight 加权求和到 H 维上：

    output[t, h] = sum_{k=0}^{K-1} router_weight[t, k] * input[t, k, h]

input   : [T, K, H]  bfloat16
weight  : [T, K]     float32
output  : [T, H]     bfloat16（就地填充，需预先分配）

仅支持 bfloat16 input。
"""

import torch

from mcoplib.op import step4_weighted_topk_gather


def _ref(input, weight):
    # float 累加后回 bf16，与 kernel 一致（kernel 用 float acc 再 cast 回 T）。
    return (input.float() * weight.float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)


def _run_case(T, K, H):
    device = "cuda"
    input = torch.randn(T, K, H, dtype=torch.bfloat16, device=device)
    weight = torch.randn(T, K, dtype=torch.float32, device=device)
    output = torch.zeros(T, H, dtype=torch.bfloat16, device=device)

    step4_weighted_topk_gather(input, weight, output)
    torch.cuda.synchronize()

    ref = _ref(input, weight)
    # bf16 输出 vs float 参考：允许 ~几 ulp 舍入。
    torch.testing.assert_close(output, ref.cuda(), atol=0.1, rtol=0.1)


def test_step4_weighted_topk_gather():
    torch.manual_seed(0)
    # K <= 8 走 opt 向量化 kernel，H 能被 8 整除走 float4 向量化。
    _run_case(T=4, K=8, H=256)
    _run_case(T=1, K=2, H=128)
    # K > 8 走 block 归约 kernel。
    _run_case(T=4, K=32, H=256)
    # 奇数 H 走标量路径（H % N != 0）。
    _run_case(T=2, K=8, H=6)


if __name__ == "__main__":
    test_step4_weighted_topk_gather()
    print("test_moe_step4_weighted_topk_gather PASS")
