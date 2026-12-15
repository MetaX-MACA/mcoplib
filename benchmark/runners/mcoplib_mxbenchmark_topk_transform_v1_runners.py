import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Topk_transform_v1_runner(OpBenchmarkBase):
    # sglang topk_transform_v1: per-row top-k of scores, then a page-table index
    # transform. scores [batch, max_seq_len] fp32, seq_lens [batch] int32,
    # page_table [batch, n_pages] int32, page_indices [batch, topk] int32 (out),
    # raw_indices [batch, topk] int32 (out). page_size must be a power of two.
    # Radix/histogram selection is unordered, so verification compares the raw
    # top-k indices as unordered sets and recomputes the page transform exactly.
    def __init__(self, name, config):
        super().__init__(name, config)
        self.batch = config.get("batch", 64)
        self.seq_len = config.get("seq_len", 16384)
        self.topk = config.get("topk", 512)
        self.page_size = config.get("page_size", 16)
        if self.dtype != torch.float32:
            self.dtype = torch.float32

    @property
    def n_pages(self):
        return (self.seq_len + self.page_size - 1) // self.page_size

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "float32")
        state.add_summary("Shape", f"(B{self.batch} L{self.seq_len} K{self.topk})")
        score_bytes = self.batch * self.seq_len * 4
        page_bytes = self.batch * self.n_pages * 4
        out_bytes = self.batch * self.topk * 4 * 2  # page_indices + raw_indices
        state.add_global_memory_reads(int(score_bytes + page_bytes))
        state.add_global_memory_writes(int(out_bytes))
        state.add_element_count(self.batch * self.topk)

    def _make_input(self, dev, batch, seq_len):
        torch.manual_seed(29)
        score = torch.randn((batch, seq_len), dtype=torch.float32, device=dev)
        seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=dev)
        n_pages = (seq_len + self.page_size - 1) // self.page_size
        page_table = torch.arange(n_pages, dtype=torch.int32, device=dev)
        page_table = page_table.unsqueeze(0).expand(batch, -1).contiguous()
        return score, seq_lens, page_table

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            score, seq_lens, page_table = self._make_input(dev, self.batch, self.seq_len)
            page_indices = torch.empty((self.batch, self.topk), dtype=torch.int32, device=dev)
            raw_indices = torch.empty((self.batch, self.topk), dtype=torch.int32, device=dev)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.topk_transform_v1,
            score, seq_lens, page_indices, page_table, self.page_size, raw_indices,
        )

    @staticmethod
    def _page_to_indices(page_table_row, raw, page_size):
        page_bits = page_size.bit_length() - 1
        mask = page_size - 1
        page_idx = raw >> page_bits
        pages = page_table_row[page_idx]
        return (pages << page_bits) | (raw & mask)

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_batch = 4
        v_len = min(4096, self.seq_len if self.seq_len > self.topk else 8192)
        score, seq_lens, page_table = self._make_input(dev, v_batch, v_len)
        page_indices = torch.empty((v_batch, self.topk), dtype=torch.int32, device=dev)
        raw_indices = torch.empty((v_batch, self.topk), dtype=torch.int32, device=dev)
        torch.ops.sgl_kernel.topk_transform_v1(
            score, seq_lens, page_indices, page_table, self.page_size, raw_indices)
        torch.cuda.synchronize()

        ok = True
        for r in range(v_batch):
            length = int(seq_lens[r].item())
            ref_topk = torch.topk(score[r, :length], self.topk, sorted=False).indices.cpu()
            actual_raw = sorted(raw_indices[r].cpu().tolist())
            expected_raw = sorted(ref_topk.tolist())
            if actual_raw != expected_raw:
                ok = False
                break
            # page transform must be an exact function of raw_indices.
            recomputed = self._page_to_indices(
                page_table[r].cpu(), raw_indices[r].cpu(), self.page_size)
            if not torch.equal(recomputed, page_indices[r].cpu()):
                ok = False
                break
        return ok, (0.0 if ok else 1.0)
