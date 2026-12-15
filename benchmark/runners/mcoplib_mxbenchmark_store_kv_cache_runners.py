import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Store_kv_cache_runner(OpBenchmarkBase):
    # sglang store_kv_cache: scatter K/V into a KV cache at slots given by
    # out_loc (in-place on k_cache/v_cache).
    #   k_cache/v_cache [max_tokens, D]
    #   out_loc         [num_tokens] int32 (slot index per token)
    #   k/v             [num_tokens, D]
    #   k_cache[out_loc[i]] = k[i]; v_cache[out_loc[i]] = v[i]
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 128)
        self.kv_dim = config.get("kv_dim", 1024)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        state.add_summary("Shape", f"(T{self.num_tokens} D{self.kv_dim})")
        per = self.num_tokens * self.kv_dim * 2
        reads = per * 2 + self.num_tokens * 4
        writes = per * 2
        state.add_global_memory_reads(int(reads))
        state.add_global_memory_writes(int(writes))
        state.add_element_count(self.num_tokens * self.kv_dim * 2)

    def _make_input(self, dev, num_tokens):
        torch.manual_seed(67)
        max_tokens = num_tokens
        k_cache = torch.zeros((max_tokens, self.kv_dim), dtype=self.dtype, device=dev)
        v_cache = torch.zeros((max_tokens, self.kv_dim), dtype=self.dtype, device=dev)
        k = torch.randn((num_tokens, self.kv_dim), dtype=self.dtype, device=dev)
        v = torch.randn((num_tokens, self.kv_dim), dtype=self.dtype, device=dev)
        out_loc = torch.arange(num_tokens, dtype=torch.int32, device=dev)
        return k_cache, v_cache, out_loc, k, v

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            k_cache, v_cache, out_loc, k, v = self._make_input(dev, self.num_tokens)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.store_kv_cache,
            k_cache, v_cache, out_loc, k, v,
        )

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_tokens = 8
        k_cache, v_cache, out_loc, k, v = self._make_input(dev, v_tokens)
        k_ref = k_cache.clone()
        v_ref = v_cache.clone()
        k_ref[out_loc] = k
        v_ref[out_loc] = v

        torch.ops.sgl_kernel.store_kv_cache(k_cache, v_cache, out_loc, k, v)
        torch.cuda.synchronize()

        k_ok = torch.equal(k_cache, k_ref)
        v_ok = torch.equal(v_cache, v_ref)
        ok = k_ok and v_ok
        return ok, (0.0 if ok else 1.0)
