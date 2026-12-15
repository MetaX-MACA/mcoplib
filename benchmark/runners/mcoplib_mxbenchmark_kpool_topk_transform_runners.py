import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Kpool_topk_transform_runner(OpBenchmarkBase):
    # sglang kpool_topk_transform: select top pool-groups per row, expand each to
    # pool_size token indices, apply a per-row ragged offset. GLM-5 style
    # (pool_size=4, group_topk=512). Output [batch, group_topk*pool_size] int32.
    # Radix selection does not guarantee score order, so verification compares
    # the selected groups as unordered sets.
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch = config.get("batch", 32)
        self.width = config.get("width", 16384)
        self.group_topk = config.get("group_topk", 512)
        self.pool_size = config.get("pool_size", 4)
        # dtype is float32 for the score tensor.
        if self.dtype != torch.float32:
            self.dtype = torch.float32

    @property
    def token_topk(self):
        return self.group_topk * self.pool_size

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "float32")
        state.add_summary("Shape", f"(B{self.batch} W{self.width} gK{self.group_topk} p{self.pool_size})")
        # Score scan (rows longer than group_topk) + output int32.
        score_bytes = self.batch * self.width * 4
        output_bytes = self.batch * self.token_topk * 4
        state.add_global_memory_reads(int(score_bytes))
        state.add_global_memory_writes(int(output_bytes))
        state.add_element_count(self.batch * self.token_topk)

    def _make_input(self, dev, batch, width):
        torch.manual_seed(23)
        score = torch.randn((batch, width), dtype=torch.float32, device=dev)
        lengths = torch.full((batch,), width, dtype=torch.int32, device=dev)
        offset = torch.arange(batch, dtype=torch.int32, device=dev) * width * self.pool_size
        return score, lengths, offset

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            score, lengths, offset = self._make_input(dev, self.batch, self.width)
            output = torch.empty((self.batch, self.token_topk), dtype=torch.int32, device=dev)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.kpool_topk_transform,
            score, lengths, output, self.pool_size, None, offset, None, None, None,
        )

    def _reference(self, score, lengths, offset):
        # offset mode, full-length rows (length == width > group_topk), no tail.
        batch = score.shape[0]
        token_topk = self.token_topk
        out = torch.full((batch, token_topk), -1, dtype=torch.int32, device='cpu')
        for r in range(batch):
            length = int(lengths[r].item())
            if length <= self.group_topk:
                groups = torch.arange(length, dtype=torch.int64)
            else:
                groups = torch.topk(score[r, :length], self.group_topk, sorted=False).indices.cpu()
            raw = (groups[:, None] * self.pool_size +
                   torch.arange(self.pool_size, dtype=torch.int64)).reshape(-1)
            out[r, :raw.numel()] = (raw + int(offset[r].item())).to(torch.int32)
        return out

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_batch = 4
        score, lengths, offset = self._make_input(dev, v_batch, self.width)
        output = torch.empty((v_batch, self.token_topk), dtype=torch.int32, device=dev)
        torch.ops.sgl_kernel.kpool_topk_transform(
            score, lengths, output, self.pool_size, None, offset, None, None, None)
        torch.cuda.synchronize()

        expected = self._reference(score, lengths, offset)
        actual = output.cpu()
        ok = True
        for r in range(v_batch):
            a = sorted(actual[r].tolist())
            e = sorted(expected[r].tolist())
            if a != e:
                ok = False
                break
        return ok, (0.0 if ok else 1.0)
