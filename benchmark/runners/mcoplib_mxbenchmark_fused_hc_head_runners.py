import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Fused_hc_head_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.tokens = config.get("tokens", 2048)
        self.hc_mult = config.get("hc_mult", 4)
        self.hidden = config.get("hidden", 5120)
        self.norm_eps = config.get("norm_eps", 1e-6)
        self.hc_eps = config.get("hc_eps", 1e-6)
        if self.dtype != torch.bfloat16:
            self.dtype = torch.bfloat16

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        shape_str = f"({self.tokens} {self.hc_mult} {self.hidden})"
        state.add_summary("Shape", shape_str)
        t, m, h = self.tokens, self.hc_mult, self.hidden
        size_x = t * m * h
        size_fn = m * m * h
        # reads: x bf16 (2B), hc_fn fp32 (4B), hc_scale fp32 (4B), hc_base fp32 (4B)
        # writes: output bf16 [T,H] (2B)
        state.add_global_memory_reads(int(size_x * 2 + size_fn * 4 + 4 + m * 4))
        state.add_global_memory_writes(int(t * h * 2))
        state.add_element_count(int(t * h))

    def _make_inputs(self, dev, tokens):
        torch.manual_seed(17)
        m, h = self.hc_mult, self.hidden
        x = torch.randn((tokens, m, h), device=dev, dtype=torch.bfloat16)
        hc_fn = torch.randn((m, m * h), device=dev, dtype=torch.float32) * (1.0 / (m * h) ** 0.5)
        hc_scale = torch.rand(1, device=dev, dtype=torch.float32) + 0.5
        hc_base = torch.randn(m, device=dev, dtype=torch.float32) * 0.1
        return x, hc_fn, hc_scale, hc_base

    def prepare_and_get_launcher(self, dev_id, tc_s):
        dev = torch.device(f'cuda:{dev_id}')
        x, hc_fn, hc_scale, hc_base = self._make_inputs(dev, self.tokens)
        out = torch.empty((self.tokens, self.hidden), device=dev, dtype=torch.bfloat16)

        def launcher(launch):
            stream_ptr = launch.get_stream()
            stream = self.as_torch_stream(stream_ptr, dev_id)
            with torch.cuda.stream(stream):
                torch.ops.sgl_kernel.fused_hc_head.default(
                    out, x, hc_fn, hc_scale, hc_base,
                    float(self.norm_eps), float(self.hc_eps)
                )
        return launcher

    def _reference(self, x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps):
        # Full-precision CPU reference (double) to avoid GPU TF32 matmul noise.
        xd = x.cpu().double()
        fnd = hc_fn.cpu().double()
        T, M, H = x.shape
        flat = xd.reshape(T, M * H)
        rs = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
        mix = flat @ fnd.t()
        pre = torch.sigmoid(mix * rs * hc_scale.cpu().double() + hc_base.cpu().double()) + hc_eps
        return (pre.unsqueeze(-1) * xd).sum(dim=1)

    def run_verification(self, dev_id):
        dev = torch.device(f'cuda:{dev_id}')
        v_tokens = 64
        x, hc_fn, hc_scale, hc_base = self._make_inputs(dev, v_tokens)
        out = torch.empty((v_tokens, self.hidden), device=dev, dtype=torch.bfloat16)
        torch.ops.sgl_kernel.fused_hc_head.default(
            out, x, hc_fn, hc_scale, hc_base, float(self.norm_eps), float(self.hc_eps))
        torch.cuda.synchronize()
        expected = self._reference(x, hc_fn, hc_scale, hc_base, self.norm_eps, self.hc_eps)
        ok = torch.allclose(out.cpu().double(), expected, atol=2e-2, rtol=2e-2)
        return bool(ok), (0.0 if ok else 1.0)
