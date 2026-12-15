import torch
import mcoplib._C
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

# fp8 caches are stored one byte per element in a uint8 tensor; the kernel
# converts on the fly and (unless skip_scale) divides by ``scale``.
FP8_DTYPES = {
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}


class Concat_and_cache_mla_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch_size = config.get("batch_size", 8192)
        self.kv_lora_rank = config.get("kv_lora_rank", 512)
        self.pe_dim = config.get("pe_dim", 64)
        self.block_size = config.get("block_size", 16)
        self.num_blocks = config.get("num_blocks", 1024)

        self.total_dim = self.kv_lora_rank + self.pe_dim
        self.kv_cache_dtype = config.get("kv_cache_dtype", "auto")
        # skip_scale: write the fp8 cache without dividing by ``scale`` (the
        # scale is then expected to be baked into the input). It is a kernel
        # no-op for kv_cache_dtype="auto", which copies without conversion.
        self.skip_scale = config.get("skip_scale", False)
        self.cache_scale = config.get("cache_scale", 1.0)
        if self.kv_cache_dtype != "auto" and self.kv_cache_dtype not in FP8_DTYPES:
            raise ValueError(
                f"unsupported kv_cache_dtype {self.kv_cache_dtype!r}; "
                f"expected 'auto' or one of {sorted(FP8_DTYPES)}")
        if self.cache_scale <= 0:
            raise ValueError("cache_scale must be positive")
        self.cache_dtype = (self.dtype if self.kv_cache_dtype == "auto"
                            else torch.uint8)
        self.cache_elem_size = (self.dtype.itemsize
                                if self.kv_cache_dtype == "auto" else 1)

    def cache_num_blocks(self):
        # slot_mapping covers 0..batch_size-1.
        needed = (self.batch_size + self.block_size - 1) // self.block_size
        return max(self.num_blocks, needed)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))

        shape_str = f"(Tokens:{self.batch_size} Rank:{self.kv_lora_rank} PE:{self.pe_dim})"
        # skip_scale picks a different kernel branch only for quantized caches,
        # but it is still part of the case identity (Shape is a get_row_key
        # field). The plain suffix is kept for the default so existing rows match.
        if self.skip_scale:
            shape_str += " skip_scale=1"
        state.add_summary("Shape", shape_str)

        input_elems_c = self.batch_size * self.kv_lora_rank
        input_elems_pe = self.batch_size * self.pe_dim
        output_elems = self.batch_size * self.total_dim

        state.add_element_count(input_elems_c + input_elems_pe + output_elems)

        element_size = self.dtype.itemsize

        r_bytes = (input_elems_c + input_elems_pe) * element_size + self.batch_size * 8
        w_bytes = output_elems * self.cache_elem_size

        state.add_global_memory_reads(r_bytes)
        state.add_global_memory_writes(w_bytes)

    def _make_inputs(self, dev):
        kv_c = torch.randn((self.batch_size, self.kv_lora_rank),
                           dtype=self.dtype, device=dev)
        k_pe = torch.randn((self.batch_size, self.pe_dim),
                           dtype=self.dtype, device=dev)
        kv_cache = torch.zeros(
            (self.cache_num_blocks(), self.block_size, self.total_dim),
            dtype=self.cache_dtype, device=dev)
        slot_mapping = torch.arange(self.batch_size, dtype=torch.int64,
                                    device=dev)
        scale = torch.tensor([self.cache_scale], dtype=torch.float32, device=dev)
        return kv_c, k_pe, kv_cache, slot_mapping, scale

    def _op_args(self, kv_c, k_pe, kv_cache, slot_mapping, scale):
        return (kv_c, k_pe, kv_cache, slot_mapping, self.kv_cache_dtype,
                scale, self.skip_scale)

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            inputs = self._make_inputs(f'cuda:{dev_id}')
        return self.make_launcher(
            dev_id, torch.ops._C_cache_ops.concat_and_cache_mla,
            *self._op_args(*inputs))

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        kv_c, k_pe, kv_cache, slot_mapping, scale = self._make_inputs(dev)

        torch.ops._C_cache_ops.concat_and_cache_mla(
            *self._op_args(kv_c, k_pe, kv_cache, slot_mapping, scale))

        out_op = kv_cache.view(-1, self.total_dim)[slot_mapping]
        out_ref = torch.cat([kv_c, k_pe], dim=-1)
        if self.kv_cache_dtype != "auto":
            # The kernel is y = fp8_e4m3(x / scale) elementwise -- bit-identical
            # to torch's cast; skip_scale drops the division.
            div = 1.0 if self.skip_scale else float(self.cache_scale)
            out_ref = (out_ref.float() / div).to(
                FP8_DTYPES[self.kv_cache_dtype]).view(torch.uint8)

        passed, diff = self.check_diff(out_op, out_ref)
        if self.kv_cache_dtype != "auto":
            # Codes are small integers, so their cosine is ~1 even with a few
            # wrong values: require the exact byte pattern as well.
            passed = passed and torch.equal(out_op, out_ref)
        return passed, diff
