import math
import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Sgl_gelu_tanh_and_mul_runner(OpBenchmarkBase):
    # sglang 版 gelu_tanh_and_mul（torch.ops.sgl_kernel.gelu_tanh_and_mul）
    # input [tokens, 2*hidden], out [tokens, hidden]; out = gelu(gate) * up
    # gelu (approx="tanh"): 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715 x^3)))
    def __init__(self, name, config):
        super().__init__(name, config)
        self.tokens = config.get("tokens", 2048)
        self.hidden = config.get("hidden", 5120)
        if self.dtype != torch.bfloat16:
            self.dtype = torch.bfloat16

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        shape_str = f"({self.tokens} {2 * self.hidden})"
        state.add_summary("Shape", shape_str)
        n, d = self.tokens, self.hidden
        state.add_global_memory_reads(int(n * 2 * d * 2))
        state.add_global_memory_writes(int(n * d * 2))
        state.add_element_count(int(n * d))

    def _make_input(self, dev, tokens):
        torch.manual_seed(17)
        return torch.randn((tokens, 2 * self.hidden), device=dev, dtype=torch.bfloat16)

    def prepare_and_get_launcher(self, dev_id, tc_s):
        dev = torch.device(f'cuda:{dev_id}')
        inp = self._make_input(dev, self.tokens)
        out = torch.empty((self.tokens, self.hidden), device=dev, dtype=torch.bfloat16)

        def launcher(launch):
            stream_ptr = launch.get_stream()
            stream = self.as_torch_stream(stream_ptr, dev_id)
            with torch.cuda.stream(stream):
                torch.ops.sgl_kernel.gelu_tanh_and_mul(out, inp)
        return launcher

    def _reference(self, inp):
        d = self.hidden
        gate = inp[:, :d].cpu().double()
        up = inp[:, d:].cpu().double()
        inner = math.sqrt(2.0 / math.pi) * (gate + 0.044715 * gate.pow(3))
        gelu = 0.5 * gate * (1.0 + torch.tanh(inner))
        return gelu * up

    def run_verification(self, dev_id):
        dev = torch.device(f'cuda:{dev_id}')
        v_tokens = 64
        inp = self._make_input(dev, v_tokens)
        out = torch.empty((v_tokens, self.hidden), device=dev, dtype=torch.bfloat16)
        torch.ops.sgl_kernel.gelu_tanh_and_mul(out, inp)
        torch.cuda.synchronize()
        expected = self._reference(inp)
        a = out.float().reshape(-1).cpu()
        b = expected.float().reshape(-1)
        cos = float(torch.dot(a, b).double() / (a.norm().double() * b.norm().double() + 1e-30))
        ok = cos >= 0.9999
        return ok, (1.0 - cos if not ok else 0.0)
