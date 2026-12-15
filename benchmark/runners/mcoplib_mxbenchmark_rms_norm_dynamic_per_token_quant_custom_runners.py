import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Rms_norm_dynamic_per_token_quant_custom_runner(OpBenchmarkBase):
    # sglang rms_norm_dynamic_per_token_quant_custom (int8 dynamic per-token quant).
    # input [num_tokens, hidden] bf16, weight [hidden] bf16,
    # out int8 [num_tokens, hidden], out_bf16 bf16 [num_tokens, hidden],
    # scales fp32 [num_tokens]. Semantics (no residual, int8 path):
    #   xr   = input
    #   ss   = sum(xr^2)
    #   rms  = rsqrt(ss/hidden + eps)
    #   y    = xr * weight
    #   absmax = max|y|
    #   scale_bf16 = bf16(absmax * rms);  scale = max(scale_bf16/127, FLT_EPSILON)
    #   out_bf16   = bf16(y * rms)
    #   out        = int8_rn(out_bf16 / scale)   (clamp to [-127, 127])
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 4096)
        self.hidden_size = config.get("hidden_size", 5120)
        self.eps = config.get("eps", 1e-6)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        state.add_summary("Shape", f"({self.num_tokens} {self.hidden_size})")
        n, h = self.num_tokens, self.hidden_size
        es = 2  # bfloat16 input/weight
        reads = n * h * es + h * es
        writes = n * h * 1 + n * h * es + n * 4
        state.add_global_memory_reads(int(reads))
        state.add_global_memory_writes(int(writes))
        state.add_element_count(n * h)

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            x = torch.randn(self.num_tokens, self.hidden_size, dtype=self.dtype, device=dev)
            weight = torch.randn(self.hidden_size, dtype=self.dtype, device=dev)
            out = torch.empty((self.num_tokens, self.hidden_size), dtype=torch.int8, device=dev)
            out_bf16 = torch.empty((self.num_tokens, self.hidden_size), dtype=self.dtype, device=dev)
            scales = torch.empty((self.num_tokens,), dtype=torch.float32, device=dev)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.rms_norm_dynamic_per_token_quant_custom,
            out, out_bf16, x, weight, scales, self.eps, None, None,
        )

    def _reference(self, x, weight, eps):
        # CPU float32 reference mirroring the vectorized kernel arithmetic.
        h = self.hidden_size
        xr = x.float().cpu()
        w = weight.float().cpu()
        ss = (xr * xr).sum(-1)
        rms = torch.rsqrt(ss / h + eps)
        y = xr * w
        absmax = y.abs().max(-1).values
        scale_bf16 = (absmax * rms).to(torch.bfloat16).float()
        scale = torch.clamp(scale_bf16 / 127.0, min=torch.finfo(torch.float32).eps)
        out_bf16 = (y * rms.unsqueeze(-1)).to(torch.bfloat16)
        s_token_scale = 1.0 / scale
        out = torch.clamp(torch.round(out_bf16.float() * s_token_scale.unsqueeze(-1)), -127, 127)
        return out_bf16, scale, out.to(torch.int8)

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_tokens = 64
        x = torch.randn(v_tokens, self.hidden_size, dtype=self.dtype, device=dev)
        weight = torch.randn(self.hidden_size, dtype=self.dtype, device=dev)
        out = torch.empty((v_tokens, self.hidden_size), dtype=torch.int8, device=dev)
        out_bf16 = torch.empty((v_tokens, self.hidden_size), dtype=self.dtype, device=dev)
        scales = torch.empty((v_tokens,), dtype=torch.float32, device=dev)
        torch.ops.sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
            out, out_bf16, x, weight, scales, self.eps, None, None)
        torch.cuda.synchronize()

        ref_bf16, ref_scale, ref_out = self._reference(x, weight, self.eps)

        scale_ok = torch.allclose(scales.cpu(), ref_scale, rtol=1e-3, atol=1e-6)
        bf16_ok, bf16_diff = self.check_diff(
            out_bf16.cpu().float(), ref_bf16.float(), threshold=0.9999)
        # Dequantize the int8 payload and compare against the bf16 reference.
        dequant = out.float().cpu() * scales.cpu().unsqueeze(-1)
        dequant_ok, dequant_diff = self.check_diff(dequant, ref_bf16.float(), threshold=0.99)
        ok = scale_ok and bf16_ok and dequant_ok
        diff = max(bf16_diff, dequant_diff) if ok else max(bf16_diff, dequant_diff, 1e-3)
        return ok, diff
