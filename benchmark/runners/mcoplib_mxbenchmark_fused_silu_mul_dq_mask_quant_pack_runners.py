import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


INT8_SCALE_FACTOR = 0.0078740157  # ~ 1 / 127


class Fused_silu_mul_dq_mask_quant_pack_runner(OpBenchmarkBase):
    # sglang fused_silu_mul_dq_mask_quant_pack: fused SwiGLU + int8 per-token
    # quant + pack (scale packed right after the int8 payload).
    #   input  [num_tokens, 2*hidden] bf16 (gate | up halves)
    #   mask   [1] int64, mask[0] = number of tokens to process
    #   out    [num_tokens, out_stride] bf16 (packed: hidden int8 bytes + 1 fp32 scale)
    # Per token: silu(gate) * up (optionally clamp with swiglu_limit), absmax,
    # scale = absmax * INT8_SCALE_FACTOR, quant = round(result * 127/absmax) -> int8.
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 128)
        self.hidden_size = config.get("hidden_size", 1024)  # inner (half) size
        self.swiglu_limit = config.get("swiglu_limit", 0.0)

    @property
    def full_size(self):
        return self.hidden_size * 2

    @property
    def out_stride(self):
        # host: out_stride = ((hidden_size/4 + 2) + 255) / 256 * 256, hidden_size = full
        return ((self.hidden_size // 2 + 2) + 255) // 256 * 256

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        state.add_summary("Shape", f"(T{self.num_tokens} H{self.hidden_size})")
        reads = self.num_tokens * self.full_size * 2 + 8  # input + mask
        writes = self.num_tokens * (self.hidden_size + 4)  # int8 + scale
        state.add_global_memory_reads(int(reads))
        state.add_global_memory_writes(int(writes))
        state.add_element_count(self.num_tokens * self.hidden_size)

    def _make_input(self, dev, num_tokens):
        torch.manual_seed(53)
        inp = torch.randn((num_tokens, self.full_size), dtype=self.dtype, device=dev)
        mask = torch.tensor([num_tokens], dtype=torch.int64, device=dev)
        out = torch.empty((num_tokens, self.out_stride), dtype=self.dtype, device=dev)
        return inp, mask, out

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            inp, mask, out = self._make_input(dev, self.num_tokens)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.fused_silu_mul_dq_mask_quant_pack,
            out, inp, mask, self.swiglu_limit, None,
        )

    def _reference(self, inp):
        x = inp.float().cpu()
        gate = x[:, :self.hidden_size]
        up = x[:, self.hidden_size:]
        if self.swiglu_limit > 0.0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
        result = gate * torch.sigmoid(gate) * up  # [num_tokens, hidden]
        absmax = result.abs().amax(-1, keepdim=True)  # per-token
        scale = (absmax * INT8_SCALE_FACTOR).squeeze(-1)
        quant = torch.round(result * (127.0 / absmax)).clamp(-127, 127).to(torch.int8)
        return quant, scale

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_tokens = 8
        inp, mask, out = self._make_input(dev, v_tokens)
        torch.ops.sgl_kernel.fused_silu_mul_dq_mask_quant_pack(
            out, inp, mask, self.swiglu_limit, None)
        torch.cuda.synchronize()

        quant_ref, scale_ref = self._reference(inp)

        out_bytes = out.cpu().view(torch.uint8)
        quant_actual = out_bytes[:, :self.hidden_size].contiguous().view(torch.int8)
        scale_actual = out_bytes[:, self.hidden_size:self.hidden_size + 4].contiguous() \
            .view(torch.float32).reshape(-1)

        # int8 quantization may differ by +-1 near tie boundaries.
        max_quant_diff = (quant_actual.to(torch.int16) - quant_ref.to(torch.int16)).abs().max()
        quant_ok = max_quant_diff.item() <= 1
        scale_ok = torch.allclose(scale_actual, scale_ref, rtol=2e-3, atol=1e-5)
        dequant_actual = quant_actual.float() * scale_actual.unsqueeze(-1)
        dequant_ref = quant_ref.float() * scale_ref.unsqueeze(-1)
        dequant_ok, dequant_diff = self.check_diff(dequant_actual, dequant_ref, threshold=0.999)

        ok = quant_ok and scale_ok and dequant_ok
        diff = dequant_diff if ok else 1.0
        return ok, diff
