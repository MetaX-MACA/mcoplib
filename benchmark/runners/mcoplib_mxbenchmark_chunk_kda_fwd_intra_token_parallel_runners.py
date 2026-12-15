import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Chunk_kda_fwd_intra_token_parallel_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.tokens = config.get("tokens", 10240)
        self.heads = config.get("heads", 12)
        self.k_dim = config.get("k_dim", 128)
        # KDA intra-chunk kernel hard-codes block sizes: BT=64 (aqk last dim), BC=16 (akk last dim)
        self.bt = 64
        self.bc = 16
        # kernel requires batch=1 and K=128
        if self.dtype != torch.bfloat16:
            self.dtype = torch.bfloat16

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        shape_str = f"(1 {self.tokens} {self.heads} {self.k_dim})"
        state.add_summary("Shape", shape_str)
        t, h, k = self.tokens, self.heads, self.k_dim
        # reads: q/k bf16 (2B), g fp32 (4B), beta fp32 (4B)
        size_qk = t * h * k
        size_g = t * h * k
        size_beta = t * h
        # writes: aqk bf16 [1,T,H,64], akk fp32 [1,T,H,16]
        size_aqk = t * h * self.bt
        size_akk = t * h * self.bc
        state.add_global_memory_reads(int(size_qk * 2 * 2 + size_g * 4 + size_beta * 4))
        state.add_global_memory_writes(int(size_aqk * 2 + size_akk * 4))
        state.add_element_count(int(size_aqk + size_akk))

    def _make_inputs(self, dev, tokens, heads):
        q = torch.randn((1, tokens, heads, self.k_dim), device=dev, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        step = -torch.rand((tokens, heads, self.k_dim), device=dev, dtype=torch.float32) * 0.05
        g = torch.empty_like(step)
        for start in range(0, tokens, self.bt):
            end = min(start + self.bt, tokens)
            g[start:end] = step[start:end].cumsum(0)
        g = g.reshape(1, tokens, heads, self.k_dim)
        beta = torch.rand((1, tokens, heads), device=dev, dtype=torch.float32)
        return q, k, g, beta

    def _make_outputs(self, dev, tokens, heads):
        aqk = torch.full((1, tokens, heads, self.bt), float("nan"), device=dev, dtype=torch.bfloat16)
        akk = torch.full((1, tokens, heads, self.bc), float("nan"), device=dev, dtype=torch.float32)
        return aqk, akk

    def prepare_and_get_launcher(self, dev_id, tc_s):
        dev = torch.device(f'cuda:{dev_id}')
        q, k, g, beta = self._make_inputs(dev, self.tokens, self.heads)
        aqk, akk = self._make_outputs(dev, self.tokens, self.heads)
        scale = self.k_dim ** -0.5

        def launcher(launch):
            stream_ptr = launch.get_stream()
            stream = self.as_torch_stream(stream_ptr, dev_id)
            with torch.cuda.stream(stream):
                torch.ops.sgl_kernel.chunk_kda_fwd_intra_token_parallel(
                    q, k, g, beta, aqk, akk, scale
                )
        return launcher

    def _reference(self, q, k, g, beta, scale):
        qf, kf, gf, bf = q.cpu().double(), k.cpu().double(), g.cpu().double(), beta.cpu().double()
        _, tokens, heads, _ = q.shape
        aqk_ref = torch.full((1, tokens, heads, self.bt), float("nan"), device="cpu", dtype=torch.float64)
        akk_ref = torch.full((1, tokens, heads, self.bc), float("nan"), device="cpu", dtype=torch.float64)
        for start in range(0, tokens, self.bc):
            count = min(self.bc, tokens - start)
            end = start + count
            q_tile = qf[0, start:end]
            k_tile = kf[0, start:end]
            g_tile = gf[0, start:end]
            beta_tile = bf[0, start:end]
            gate_diff = g_tile - g_tile[0:1]
            qg = q_tile * torch.exp2(gate_diff)
            kg = k_tile * torch.exp2(-gate_diff)
            kbg = k_tile * beta_tile.unsqueeze(-1) * torch.exp2(gate_diff)
            aqk_tile = scale * torch.einsum("ihk,jhk->ijh", qg, kg)
            akk_tile = torch.einsum("ihk,jhk->ijh", kbg, kg)
            lower = torch.tril(torch.ones((count, count), device="cpu", dtype=torch.bool))
            strict = torch.tril(torch.ones((count, count), device="cpu", dtype=torch.float64), -1)
            col0 = start % self.bt
            aqk_ref[0, start:end, :, col0:col0 + count] = torch.where(
                lower[:, None, :], aqk_tile.permute(0, 2, 1), torch.nan)
            akk_ref[0, start:end, :, :count] = torch.where(
                lower[:, None, :], (akk_tile * strict[:, :, None]).permute(0, 2, 1), torch.nan)
        return aqk_ref.to(q.device), akk_ref.to(q.device)

    def run_verification(self, dev_id):
        dev = torch.device(f'cuda:{dev_id}')
        v_tokens, v_heads = 64, 8
        q, k, g, beta = self._make_inputs(dev, v_tokens, v_heads)
        aqk, akk = self._make_outputs(dev, v_tokens, v_heads)
        scale = self.k_dim ** -0.5
        torch.ops.sgl_kernel.chunk_kda_fwd_intra_token_parallel(q, k, g, beta, aqk, akk, scale)
        torch.cuda.synchronize()
        aqk_ref, akk_ref = self._reference(q, k, g, beta, scale)
        valid_aqk = ~torch.isnan(aqk_ref)
        valid_akk = ~torch.isnan(akk_ref)
        if not torch.equal(valid_aqk, ~torch.isnan(aqk)) or not torch.equal(valid_akk, ~torch.isnan(akk)):
            return False, 1.0
        ok_q = torch.allclose(aqk[valid_aqk].double(), aqk_ref[valid_aqk], atol=0.002, rtol=0.01)
        ok_k = torch.allclose(akk[valid_akk].double(), akk_ref[valid_akk], atol=0.002, rtol=0.01)
        passed = bool(ok_q and ok_k)
        return passed, (0.0 if passed else 1.0)
