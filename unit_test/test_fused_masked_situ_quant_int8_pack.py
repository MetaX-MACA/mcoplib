"""Test for `fused_situ_mul_dq_mask_quant_pack` (op/fused_masked_situ_quant_int8_pack.cu).

计算语义（从 kernel 源码反推）：

1. input 每行 `full_hidden` 拆成两半：gate = input[:, :inner]，up = input[:, inner:]，
   其中 inner = full_hidden // 2。
2. situ 激活（has_linear_beta=False 时）：
       situ = beta * tanh(gate/beta) * sigmoid(gate) * up
   has_linear_beta=True 时 up 项再乘 linear_beta * tanh(up/linear_beta)。
3. 逐 token 求 absmax = max(|situ|)，量化成 int8（round-to-nearest-even，
   截断到 [-127, 127]），scale = absmax / 127。
4. 输出为 [num_tokens, out_stride] 的原始字节缓冲：每个 token 前 inner 个 int8
   数据 + 4 字节 float32 scale，out_stride = ceil((full_hidden//4 + 2) / 256) * 256。

mask 语义：mask[i] = 第 i 个 batch 里参与的有效 token 数（前缀和定位 token）。
本测试用「全选」mask，即 token_idx 与输入行号一一对应。
"""

import torch

from mcoplib.op import fused_situ_mul_dq_mask_quant_pack


def _out_stride(full_hidden):
    return ((full_hidden // 4 + 2) + 255) // 256 * 256


def _ref_situ(input, beta, linear_beta, has_linear_beta):
    full_hidden = input.shape[-1]
    inner = full_hidden // 2
    gate = input[:, :inner].float()
    up = input[:, inner:].float()

    gate_out = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if has_linear_beta:
        up_out = linear_beta * torch.tanh(up / linear_beta)
    else:
        up_out = up
    situ = gate_out * up_out

    absmax = situ.abs().amax(dim=-1, keepdim=True)
    q = torch.round(situ * 127.0 / absmax).clamp(-127, 127)
    scale = absmax.squeeze(-1) / 127.0
    return q, scale  # q: [num_tokens, inner] float, scale: [num_tokens]


def _dequant(output, inner):
    # output: [num_tokens, out_stride] bf16 -> 按字节读回 int8 数据 + float32 scale。
    raw = output.contiguous().view(torch.uint8).cpu()  # [num_tokens, out_stride*2]
    qs, scales = [], []
    for t in range(raw.shape[0]):
        q = raw[t, :inner].view(torch.int8).float()
        s = raw[t, inner:inner + 4].view(torch.float32).item()
        qs.append(q)
        scales.append(s)
    return torch.stack(qs), torch.tensor(scales)


def _run_case(num_tokens, full_hidden, mask, beta, linear_beta, has_linear_beta):
    device = "cuda"
    inner = full_hidden // 2
    out_stride = _out_stride(full_hidden)

    input = torch.randn(num_tokens, full_hidden, dtype=torch.bfloat16, device=device)
    mask_t = torch.tensor(mask, dtype=torch.int32, device=device)
    out = torch.zeros(num_tokens, out_stride, dtype=torch.bfloat16, device=device)

    fused_situ_mul_dq_mask_quant_pack(out, input, mask_t, beta, linear_beta, has_linear_beta)
    torch.cuda.synchronize()

    # 1) 不崩 + 输出形状/dtype 正确。注意输出是打包的字节缓冲（int8 数据 +
    #    float32 scale），不能整块当 bf16 判 isfinite，这里只查 shape/dtype。
    assert out.shape == (num_tokens, out_stride)
    assert out.dtype == torch.bfloat16

    # 2) 反量化 round-trip：int8 数据 + scale 应与参考一致。
    q_ref, scale_ref = _ref_situ(input, beta, linear_beta, has_linear_beta)
    q_got, scale_got = _dequant(out, inner)
    assert torch.isfinite(scale_got).all() and (scale_got > 0).all(), "scale 非法"

    # int8 量化误差 + tanh/sigmoid/exp 的 float 舍入，允许 ±1 个 int8 单位。
    torch.testing.assert_close(q_got, q_ref.cpu(), atol=1.5, rtol=0)
    torch.testing.assert_close(scale_got, scale_ref.cpu(), atol=0.0, rtol=2e-2)


def test_fused_situ_mul_dq_mask_quant_pack():
    torch.manual_seed(0)
    # 单 batch 全选（mask_size=1）。
    _run_case(num_tokens=4, full_hidden=512, mask=[4],
              beta=1.0, linear_beta=1.0, has_linear_beta=False)
    # 多 batch 全选（mask_size=2，前缀和路径）+ 更大 hidden。
    _run_case(num_tokens=8, full_hidden=1024, mask=[4, 4],
              beta=1.0, linear_beta=1.0, has_linear_beta=False)
    # has_linear_beta=True 分支。
    _run_case(num_tokens=2, full_hidden=512, mask=[2],
              beta=1.0, linear_beta=1.0, has_linear_beta=True)


if __name__ == "__main__":
    test_fused_situ_mul_dq_mask_quant_pack()
    print("test_fused_masked_situ_quant_int8_pack PASS")
