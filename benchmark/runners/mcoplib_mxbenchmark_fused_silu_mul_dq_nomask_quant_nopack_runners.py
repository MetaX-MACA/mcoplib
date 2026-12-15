import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


INT8_SCALE_FACTOR = 0.0078740157  # ~ 1 / 127


class Fused_silu_mul_dq_nomask_quant_nopack_runner(OpBenchmarkBase):
    # sglang fused_silu_mul_dq_nomask_quant_nopack: fused SwiGLU + int8 per-token
    # quant, no mask, no pack (separate out int8 and out_scale fp32).
    #   input  [num_tokens, 2*hidden] bf16 (gate | up halves)
    #   out    [num_tokens, hidden] int8
    #   out_scale [num_tokens] fp32
    # Same per-token math as the pack variant, minus the mask/packing.
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 128)
        self.hidden_size = config.get("hidden_size", 1024)  # inner (half) size
        self.swiglu_limit = config.get("swiglu_limit", 0.0)

    @property
    def full_size(self):
        return self.hidden_size * 2

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        state.add_summary("Shape", f"(T{self.num_tokens} H{self.hidden_size})")
        reads = self.num_tokens * self.full_size * 2
        writes = self.num_tokens * self.hidden_size + self.num_tokens * 4
        state.add_global_memory_reads(int(reads))
        state.add_global_memory_writes(int(writes))
        state.add_element_count(self.num_tokens * self.hidden_size)

    def _make_input(self, dev, num_tokens):
        torch.manual_seed(59)
        inp = torch.randn((num_tokens, self.full_size), dtype=self.dtype, device=dev)
        out = torch.empty((num_tokens, self.hidden_size), dtype=torch.int8, device=dev)
        out_scale = torch.empty((num_tokens,), dtype=torch.float32, device=dev)
        return inp, out, out_scale

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            inp, out, out_scale = self._make_input(dev, self.num_tokens)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.fused_silu_mul_dq_nomask_quant_nopack,
            out, out_scale, inp, self.swiglu_limit, None,
        )

    def _reference(self, inp):
        x = inp.float().cpu()
        gate = x[:, :self.hidden_size]
        up = x[:, self.hidden_size:]
        if self.swiglu_limit > 0.0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
        result = gate * torch.sigmoid(gate) * up
        absmax = result.abs().amax(-1, keepdim=True)
        scale = (absmax * INT8_SCALE_FACTOR).squeeze(-1)
        quant = torch.round(result * (127.0 / absmax)).clamp(-127, 127).to(torch.int8)
        return quant, scale

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_tokens = 8
        inp, out, out_scale = self._make_input(dev, v_tokens)
        torch.ops.sgl_kernel.fused_silu_mul_dq_nomask_quant_nopack(
            out, out_scale, inp, self.swiglu_limit, None)
        torch.cuda.synchronize()

        quant_ref, scale_ref = self._reference(inp)
        quant_actual = out.cpu()
        scale_actual = out_scale.cpu()

        max_quant_diff = (quant_actual.to(torch.int16) - quant_ref.to(torch.int16)).abs().max()
        quant_ok = max_quant_diff.item() <= 1
        scale_ok = torch.allclose(scale_actual, scale_ref, rtol=2e-3, atol=1e-5)
        dequant_actual = quant_actual.float() * scale_actual.unsqueeze(-1)
        dequant_ref = quant_ref.float() * scale_ref.unsqueeze(-1)
        dequant_ok, dequant_diff = self.check_diff(dequant_actual, dequant_ref, threshold=0.999)

        ok = quant_ok and scale_ok and dequant_ok
        diff = dequant_diff if ok else 1.0
        return ok, diff
