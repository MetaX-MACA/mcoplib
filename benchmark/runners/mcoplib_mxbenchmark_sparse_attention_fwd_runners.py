import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Sparse_attention_fwd_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.q_len = config.get("q_len", 128)
        self.num_heads = config.get("num_heads", 64)
        self.head_dim = config.get("head_dim", 512)
        self.kv_len = config.get("kv_len", 256)
        self.topk = config.get("topk", 2112)
        self.sm_scale = config.get("sm_scale", 0.0625)
        self.valid_count = config.get("valid_count", 64)
        if self.dtype != torch.bfloat16:
            self.dtype = torch.bfloat16

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "bfloat16")
        shape_str = f"({self.q_len} {self.num_heads} {self.head_dim})"
        state.add_summary("Shape", shape_str)
        s, h, d = self.q_len, self.num_heads, self.head_dim
        size_q = s * h * d
        size_kv = self.kv_len * d
        size_idx = s * self.topk
        state.add_global_memory_reads(int(size_q * 2 + size_kv * 2 + size_idx * 4))
        state.add_global_memory_writes(int(size_q * 2))
        state.add_element_count(int(size_q))

    def _make_inputs(self, dev, q_len, valid_count):
        torch.manual_seed(17)
        q = torch.randn((q_len, self.num_heads, self.head_dim), device=dev, dtype=torch.bfloat16)
        kv = torch.randn((self.kv_len, 1, self.head_dim), device=dev, dtype=torch.bfloat16)
        kv.mul_(0.02)
        indices = torch.full((q_len, 1, self.topk), -1, device=dev, dtype=torch.int32)
        for row in range(q_len):
            count = min(valid_count + row, self.kv_len, self.topk)
            indices[row, 0, :count] = (
                torch.arange(count, device=dev) * 37 + row * 11
            ).remainder(self.kv_len).to(torch.int32)
        return q, kv, indices

    def prepare_and_get_launcher(self, dev_id, tc_s):
        dev = torch.device(f'cuda:{dev_id}')
        q, kv, indices = self._make_inputs(dev, self.q_len, self.valid_count)

        def launcher(launch):
            stream_ptr = launch.get_stream()
            stream = self.as_torch_stream(stream_ptr, dev_id)
            with torch.cuda.stream(stream):
                torch.ops.sgl_kernel.sparse_attention_fwd(
                    q, kv, indices, self.sm_scale, self.head_dim, False
                )
        return launcher

    def _reference(self, q, kv, indices):
        q_cpu = q.cpu().double()
        kv_cpu = kv[:, 0].cpu().double()
        indices_cpu = indices[:, 0].cpu()
        outputs = []
        for row in range(q.shape[0]):
            row_indices = indices_cpu[row]
            row_indices = row_indices[row_indices >= 0].long()
            selected = kv_cpu[row_indices]
            scores = q_cpu[row] @ selected.t() * self.sm_scale
            outputs.append(torch.softmax(scores, dim=-1) @ selected)
        return torch.stack(outputs)

    def run_verification(self, dev_id):
        dev = torch.device(f'cuda:{dev_id}')
        v_q_len = 64
        q, kv, indices = self._make_inputs(dev, v_q_len, self.valid_count)
        actual = torch.ops.sgl_kernel.sparse_attention_fwd(
            q, kv, indices, self.sm_scale, self.head_dim, False
        )[0]
        torch.cuda.synchronize()
        expected = self._reference(q, kv, indices).to(dev).to(torch.bfloat16)
        ok = torch.allclose(actual.cpu().double(), self._reference(q, kv, indices), atol=0.05, rtol=0.05)
        return bool(ok), (0.0 if ok else 1.0)
