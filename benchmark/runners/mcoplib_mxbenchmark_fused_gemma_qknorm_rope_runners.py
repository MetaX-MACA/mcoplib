import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Fused_gemma_qknorm_rope_runner(OpBenchmarkBase):
    # Production MiniMax-M3 layout (from the real SGLang trace): qkv row =
    # 18 heads (2304 dims), groups = (Q: 0..15) + (K: 16), head 17 = V untouched.
    HEAD_DIM = 128
    ROPE_DIM = 64
    HALF = 32
    MAX_GROUPS = 4
    GROUPS = [(0, 16), (16, 1)]          # (head_offset, head_count)
    NUM_GROUPS = 2
    MAX_POS = 1048832                     # production cos_sin_cache rows
    COS_THRESHOLD = 0.9999

    def __init__(self, name, config):
        super().__init__(name, config)
        self.tokens = config.get("tokens", 2048)
        self.row_heads = config.get("row_heads", 18)
        self.head_dim = config.get("head_dim", self.HEAD_DIM)
        self.rope_dim = config.get("rope_dim", self.ROPE_DIM)
        self.eps = config.get("eps", 1e-6)
        if self.dtype != torch.bfloat16:
            self.dtype = torch.bfloat16

    def _touched_heads(self):
        touched = torch.zeros(self.row_heads, dtype=torch.bool)
        for off, cnt in self.GROUPS:
            touched[off:off + cnt] = True
        return touched

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        shape_str = f"({self.tokens} {self.row_heads * self.head_dim})"
        state.add_summary("Shape", shape_str)
        touched = int(self._touched_heads().sum().item())
        routes = self.tokens * touched
        eff_bytes = routes * self.head_dim * 2 * 2   # bf16 read + bf16 write on touched region
        # plus positions (int64) and cos/sin gather (fp32)
        state.add_global_memory_reads(int(eff_bytes // 2 + self.tokens * 8
                                         + self.tokens * self.rope_dim * 4))
        state.add_global_memory_writes(int(eff_bytes // 2))
        state.add_element_count(int(routes))

    def _make_cos_sin_cache(self, dev):
        half = self.rope_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float64) / half))
        pos = torch.arange(self.MAX_POS, dtype=torch.float64)
        angle = torch.outer(pos, inv_freq)
        cache = torch.empty(self.MAX_POS, self.rope_dim, device=dev, dtype=torch.float32)
        cache[:, :half] = torch.cos(angle).float()
        cache[:, half:] = torch.sin(angle).float()
        return cache.contiguous()

    def _make_inputs(self, dev, tokens):
        torch.manual_seed(17)
        g = torch.Generator(device=dev).manual_seed(1234)
        qkv = torch.randn(tokens, self.row_heads * self.head_dim, device=dev,
                          dtype=torch.bfloat16, generator=g)
        group_weights = [
            (0.1 * torch.randn(self.head_dim, device=dev, dtype=torch.bfloat16, generator=g))
            for _ in range(self.NUM_GROUPS)
        ]
        cos_sin_cache = self._make_cos_sin_cache(dev)
        positions = torch.randint(0, self.MAX_POS, (tokens,), device=dev,
                                  generator=g).to(torch.int64)
        return qkv, group_weights, cos_sin_cache, positions

    def _pack_weights(self, group_weights):
        weights = list(group_weights)
        offs = [g[0] for g in self.GROUPS]
        cnts = [g[1] for g in self.GROUPS]
        while len(weights) < self.MAX_GROUPS:
            weights.append(weights[0])
            offs.append(0)
            cnts.append(0)
        return weights, offs, cnts

    def prepare_and_get_launcher(self, dev_id, tc_s):
        dev = torch.device(f'cuda:{dev_id}')
        qkv, group_weights, cos_sin_cache, positions = self._make_inputs(dev, self.tokens)
        weights, offs, cnts = self._pack_weights(group_weights)
        work = qkv.clone()

        def launcher(launch):
            stream_ptr = launch.get_stream()
            stream = self.as_torch_stream(stream_ptr, dev_id)
            with torch.cuda.stream(stream):
                torch.ops.sgl_kernel.fused_gemma_qknorm_rope(
                    work, weights[0], weights[1], weights[2], weights[3],
                    cos_sin_cache, positions,
                    offs[0], cnts[0], offs[1], cnts[1],
                    offs[2], cnts[2], offs[3], cnts[3],
                    self.NUM_GROUPS, self.eps)
        return launcher

    def _reference(self, qkv, group_weights, cos_sin_cache, positions):
        # CPU double reference to avoid GPU TF32 / bf16 noise.
        T = qkv.shape[0]
        x = qkv.cpu().double().view(T, self.row_heads, self.head_dim)
        out = x.clone()
        cs = cos_sin_cache.cpu().double()
        pos = positions.cpu().long()
        half = self.rope_dim // 2
        cos = cs[pos, :half]
        sin = cs[pos, half:self.rope_dim]
        for (off, cnt), w in zip(self.GROUPS, group_weights):
            if cnt == 0:
                continue
            seg = x[:, off:off + cnt, :]
            var = seg.pow(2).mean(dim=-1, keepdim=True)
            inv_rms = torch.rsqrt(var + self.eps)
            n = seg * inv_rms * (1.0 + w.cpu().double().view(1, 1, self.head_dim))
            n0 = n[..., :half]
            n1 = n[..., half:self.rope_dim]
            c = cos[:, None, :]
            s = sin[:, None, :]
            o = n.clone()
            o[..., :half] = n0 * c - n1 * s
            o[..., half:self.rope_dim] = n1 * c + n0 * s
            out[:, off:off + cnt, :] = o
        return out.view(T, self.row_heads * self.head_dim)

    def run_verification(self, dev_id):
        dev = torch.device(f'cuda:{dev_id}')
        v_tokens = 64
        qkv, group_weights, cos_sin_cache, positions = self._make_inputs(dev, v_tokens)
        weights, offs, cnts = self._pack_weights(group_weights)
        work = qkv.clone()
        torch.ops.sgl_kernel.fused_gemma_qknorm_rope(
            work, weights[0], weights[1], weights[2], weights[3],
            cos_sin_cache, positions,
            offs[0], cnts[0], offs[1], cnts[1],
            offs[2], cnts[2], offs[3], cnts[3],
            self.NUM_GROUPS, self.eps)
        torch.cuda.synchronize()

        ref = self._reference(qkv, group_weights, cos_sin_cache, positions)
        touched = self._touched_heads()
        tmask = touched.repeat_interleave(self.head_dim)
        a = work[:, tmask].float().reshape(-1).cpu()
        b = ref[:, tmask].float().reshape(-1).cpu()
        cos = float(torch.dot(a, b).double()
                    / (a.norm().double() * b.norm().double() + 1e-30))

        v_ok = True
        if (~touched).any():
            vmask = (~touched).repeat_interleave(self.head_dim)
            v_ok = bool(torch.equal(work[:, vmask], qkv[:, vmask]))

        ok = (cos >= self.COS_THRESHOLD) and v_ok
        return ok, (1.0 - cos if not ok else 0.0)
