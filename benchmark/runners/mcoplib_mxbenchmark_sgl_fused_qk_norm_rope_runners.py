import math

import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Fused_qk_norm_rope_runner(OpBenchmarkBase):
    # sglang fused_qk_norm_rope: fused Q/K RMSNorm + RoPE, in-place on qkv.
    #   qkv [num_tokens, (nq+nk+nv)*head_dim] bf16 (in-place; V heads untouched)
    #   q_weight/k_weight [head_dim] bf16
    #   position_ids [num_tokens] int32
    # Per Q/K head: y = x * rsqrt(sum(x^2)/head_dim + eps) * weight, then RoPE on
    # the first rotary_dim elements (neox or interleaved style), scaled by
    # attention_factor. Only Q and K heads are read/written.
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 128)
        self.num_heads_q = config.get("num_heads_q", 64)
        self.num_heads_k = config.get("num_heads_k", 8)
        self.num_heads_v = config.get("num_heads_v", 8)
        self.head_dim = config.get("head_dim", 128)
        self.rotary_dim = config.get("rotary_dim", 128)
        self.base = config.get("base", 10000.0)
        self.eps = config.get("eps", 1e-6)
        self.is_neox = config.get("is_neox", True)
        self.factor = config.get("factor", 1.0)
        self.low = config.get("low", 1.0)
        self.high = config.get("high", 1.0)
        self.attention_factor = config.get("attention_factor", 1.0)

    @property
    def total_heads(self):
        return self.num_heads_q + self.num_heads_k + self.num_heads_v

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        state.add_summary(
            "Shape", f"(T{self.num_tokens} Hq{self.num_heads_q} Hk{self.num_heads_k} D{self.head_dim})")
        qk_heads = self.num_heads_q + self.num_heads_k
        reads = self.num_tokens * qk_heads * self.head_dim * 2 + self.head_dim * 2 * 2 + self.num_tokens * 4
        writes = self.num_tokens * qk_heads * self.head_dim * 2
        state.add_global_memory_reads(int(reads))
        state.add_global_memory_writes(int(writes))
        state.add_element_count(self.num_tokens * qk_heads * self.head_dim)

    def _make_input(self, dev, num_tokens):
        torch.manual_seed(41)
        qkv = torch.randn((num_tokens, self.total_heads * self.head_dim), dtype=self.dtype, device=dev)
        q_weight = torch.randn((self.head_dim,), dtype=self.dtype, device=dev)
        k_weight = torch.randn((self.head_dim,), dtype=self.dtype, device=dev)
        position_ids = torch.randint(0, 8192, (num_tokens,), dtype=torch.int32, device=dev)
        return qkv, q_weight, k_weight, position_ids

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            qkv, q_weight, k_weight, position_ids = self._make_input(dev, self.num_tokens)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.fused_qk_norm_rope,
            qkv, self.num_heads_q, self.num_heads_k, self.num_heads_v, self.head_dim,
            self.eps, q_weight, k_weight, self.base, self.is_neox, position_ids,
            self.factor, self.low, self.high, self.attention_factor, self.rotary_dim,
        )

    @staticmethod
    def _compute_freq(base, rotary_dim, half_dim, factor, low, high):
        freq = base ** (-2.0 * half_dim / rotary_dim)
        if factor != 1.0:
            inv_freq_extrapolation = freq
            inv_freq_interpolation = freq / factor
            high_adj = high
            if abs(low - high_adj) <= 1e-6:
                high_adj += 0.001
            linear_func = (half_dim - low) / (high_adj - low)
            ramp_func = min(max(linear_func, 0.0), 1.0)
            inv_freq_extrapolation_factor = 1.0 - ramp_func
            freq = (inv_freq_interpolation * (1.0 - inv_freq_extrapolation_factor) +
                    inv_freq_extrapolation * inv_freq_extrapolation_factor)
        return freq

    def _apply_rope(self, y, pos, base, is_neox, factor, low, high, attention_factor, rotary_dim):
        out = y.clone()
        half = rotary_dim // 2
        for k in range(half):
            freq = self._compute_freq(base, rotary_dim, k, factor, low, high)
            theta = pos * freq
            cos_v = math.cos(theta)
            sin_v = math.sin(theta)
            if is_neox:
                real = y[k]
                imag = y[k + half]
                out[k] = (real * cos_v - imag * sin_v) * attention_factor
                out[k + half] = (real * sin_v + imag * cos_v) * attention_factor
            else:
                real = y[2 * k]
                imag = y[2 * k + 1]
                out[2 * k] = (real * cos_v - imag * sin_v) * attention_factor
                out[2 * k + 1] = (real * sin_v + imag * cos_v) * attention_factor
        return out

    def _reference(self, qkv, q_weight, k_weight, position_ids):
        num_tokens = qkv.shape[0]
        out = qkv.float().cpu().clone()
        qw = q_weight.float().cpu()
        kw = k_weight.float().cpu()
        d = self.head_dim
        for t in range(num_tokens):
            pos = int(position_ids[t].item())
            row = out[t]
            for h in range(self.num_heads_q):
                s = h * d
                x = row[s:s + d]
                ss = float((x * x).sum())
                rms = 1.0 / math.sqrt(ss / d + self.eps)
                y = x * rms * qw
                y = self._apply_rope(y, pos, self.base, self.is_neox, self.factor,
                                     self.low, self.high, self.attention_factor, self.rotary_dim)
                row[s:s + d] = y
            for h in range(self.num_heads_k):
                s = self.num_heads_q * d + h * d
                x = row[s:s + d]
                ss = float((x * x).sum())
                rms = 1.0 / math.sqrt(ss / d + self.eps)
                y = x * rms * kw
                y = self._apply_rope(y, pos, self.base, self.is_neox, self.factor,
                                     self.low, self.high, self.attention_factor, self.rotary_dim)
                row[s:s + d] = y
        return out

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_tokens = 8
        qkv, q_weight, k_weight, position_ids = self._make_input(dev, v_tokens)
        ref = self._reference(qkv, q_weight, k_weight, position_ids)

        torch.ops.sgl_kernel.fused_qk_norm_rope(
            qkv, self.num_heads_q, self.num_heads_k, self.num_heads_v, self.head_dim,
            self.eps, q_weight, k_weight, self.base, self.is_neox, position_ids,
            self.factor, self.low, self.high, self.attention_factor, self.rotary_dim)
        torch.cuda.synchronize()

        # Compare the Q+K head regions (V heads are untouched, skip them).
        d = self.head_dim
        total = self.total_heads
        qk_slice = d * (self.num_heads_q + self.num_heads_k)
        op_qk = qkv[:, :qk_slice].cpu().float()
        ref_qk = ref[:, :qk_slice].float()
        return self.check_diff(op_qk, ref_qk, threshold=0.999)
