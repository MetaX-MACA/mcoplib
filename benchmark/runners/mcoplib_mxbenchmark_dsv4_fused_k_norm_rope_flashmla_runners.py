import numpy as np
import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Dsv4_fused_k_norm_rope_flashmla_runner(OpBenchmarkBase):
    # sglang dsv4_fused_k_norm_rope_flashmla: fused K rms-norm (with weight)
    # + RoPE + FlashMLA FP8 store into a kvcache.
    #   kv        [B, 512] bf16, contiguous
    #   kv_weight [512] bf16
    #   freqs_cis [num_pos, 64] fp32  (32 real/imag pairs per position)
    #   positions [B] int32
    #   out_loc   [B] int32 (flash-mla slot index)
    #   kvcache   uint8 buffer (written in place)
    # Per token: data = kv * rsqrt(sum(kv^2)/512 + eps) * kv_weight.
    #   head[0:448]  -> per-warp (7 warps x 64) UE8M0-scaled FP8 E4M3 store.
    #   head[448:512] -> RoPE, stored as bf16 (no quantization).
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch = config.get("batch", 64)
        self.head_dim = config.get("head_dim", 512)
        self.rope_dim = config.get("rope_dim", 64)
        self.page_size = config.get("page_size", 16)
        self.eps = config.get("eps", 1e-6)
        self.num_pos = 8192

    # ---- layout helpers -----------------------------------------------------
    @property
    def page_bits(self):
        return self.page_size.bit_length() - 1

    @property
    def page_bytes(self):
        # kPageBytes = ((584 << page_bits) + 575) / 576 * 576 (integer div)
        return ((584 << self.page_bits) + 575) // 576 * 576

    def _num_pages(self, batch):
        return ((batch - 1) >> self.page_bits) + 1

    # ---- metrics ------------------------------------------------------------
    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        state.add_summary("Shape", f"(B{self.batch} D{self.head_dim} R{self.rope_dim} p{self.page_size})")
        b, d = self.batch, self.head_dim
        reads = b * d * 2 + d * 2 + self.num_pos * self.rope_dim * 4 + b * 4 * 2
        writes = b * (576 + 8)  # 576-byte value region + 8-byte scale region
        state.add_global_memory_reads(int(reads))
        state.add_global_memory_writes(int(writes))
        state.add_element_count(b * d)

    # ---- input construction -------------------------------------------------
    def _make_input(self, dev, batch):
        torch.manual_seed(37)
        kv = torch.randn((batch, self.head_dim), dtype=self.dtype, device=dev)
        kv_weight = torch.randn((self.head_dim,), dtype=self.dtype, device=dev)
        freqs_cis = torch.randn((self.num_pos, self.rope_dim), dtype=torch.float32, device=dev)
        positions = torch.randint(0, self.num_pos, (batch,), dtype=torch.int32, device=dev)
        out_loc = torch.arange(batch, dtype=torch.int32, device=dev)
        return kv, kv_weight, freqs_cis, positions, out_loc

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            kv, kv_weight, freqs_cis, positions, out_loc = self._make_input(dev, self.batch)
            n_pages = self._num_pages(self.batch)
            kvcache = torch.zeros(n_pages * self.page_bytes, dtype=torch.uint8, device=dev)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.dsv4_fused_k_norm_rope_flashmla,
            kv, kv_weight, freqs_cis, positions, out_loc, kvcache, self.eps, self.page_size,
        )

    # ---- reference (float, CPU) --------------------------------------------
    def _reference(self, kv, kv_weight, freqs_cis, positions, eps):
        b, d = kv.shape
        x = kv.float().cpu()
        w = kv_weight.float().cpu()
        ss = (x * x).sum(-1)
        nf = torch.rsqrt(ss / d + eps)
        data = x * nf.unsqueeze(-1) * w.unsqueeze(0)
        out = data.clone()
        for bi in range(b):
            pos = int(positions[bi].item())
            freq = freqs_cis[pos].float().cpu()  # [rope_dim]
            for i in range(self.rope_dim // 2):
                re = data[bi, self.head_dim - self.rope_dim + 2 * i]
                im = data[bi, self.head_dim - self.rope_dim + 2 * i + 1]
                fr = freq[2 * i]
                fi = freq[2 * i + 1]
                out[bi, self.head_dim - self.rope_dim + 2 * i] = re * fr - im * fi
                out[bi, self.head_dim - self.rope_dim + 2 * i + 1] = re * fi + im * fr
        return out

    @staticmethod
    def _e4m3_dequant(byte_arr):
        b = byte_arr.astype(np.uint8)
        sign = (b >> 7) & 1
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        val = np.zeros(b.shape, dtype=np.float32)
        normal = exp != 0
        sub = exp == 0
        val[normal] = (2.0 ** (exp[normal].astype(np.float32) - 7.0)) * \
            (1.0 + mant[normal].astype(np.float32) / 8.0)
        val[sub] = (2.0 ** -6.0) * (mant[sub].astype(np.float32) / 8.0)
        val[sign != 0] = -val[sign != 0]
        return val

    def _decode_kvcache(self, kvcache, out_loc):
        buf = kvcache.cpu().numpy()
        b = out_loc.shape[0]
        fp8_parts = []
        rope_parts = []
        for bi in range(b):
            loc = int(out_loc[bi].item())
            page = loc >> self.page_bits
            offset = loc & (self.page_size - 1)
            value_base = page * self.page_bytes + offset * 576
            scale_base = page * self.page_bytes + 576 * self.page_size + offset * 8

            fp8_bytes = buf[value_base:value_base + 448]
            rope_bytes = buf[value_base + 448:value_base + 576]
            scale_bytes = buf[scale_base:scale_base + 7]

            fp8_val = self._e4m3_dequant(fp8_bytes)
            for w in range(7):
                s = float(2.0 ** (int(scale_bytes[w]) - 127))
                fp8_val[w * 64:(w + 1) * 64] *= s
            fp8_parts.append(fp8_val)

            rope_u16 = rope_bytes.view(np.uint16)
            rope_f32 = (rope_u16.astype(np.uint32) << 16).view(np.float32)
            rope_parts.append(rope_f32)

        fp8_all = torch.from_numpy(np.concatenate(fp8_parts))
        rope_all = torch.from_numpy(np.concatenate(rope_parts))
        return fp8_all, rope_all

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_batch = 8
        kv, kv_weight, freqs_cis, positions, out_loc = self._make_input(dev, v_batch)
        n_pages = self._num_pages(v_batch)
        kvcache = torch.zeros(n_pages * self.page_bytes, dtype=torch.uint8, device=dev)
        torch.ops.sgl_kernel.dsv4_fused_k_norm_rope_flashmla(
            kv, kv_weight, freqs_cis, positions, out_loc, kvcache, self.eps, self.page_size)
        torch.cuda.synchronize()

        ref = self._reference(kv, kv_weight, freqs_cis, positions, self.eps)
        ref_fp8 = ref[:, :448].reshape(-1).float()
        ref_rope = ref[:, 448:].reshape(-1).float()

        dec_fp8, dec_rope = self._decode_kvcache(kvcache, out_loc)

        rope_ok, rope_diff = self.check_diff(dec_rope, ref_rope, threshold=0.999)
        fp8_ok, fp8_diff = self.check_diff(dec_fp8, ref_fp8, threshold=0.99)
        ok = rope_ok and fp8_ok
        diff = max(rope_diff, fp8_diff)
        return ok, diff
