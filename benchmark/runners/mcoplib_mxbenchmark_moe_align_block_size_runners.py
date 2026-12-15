
import torch
import torch.nn.functional as F
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._moe_C
except ImportError:
    pass


class Moe_align_block_size_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 2048)
        self.top_k = config.get("top_k", 2)
        self.num_experts = config.get("num_experts", 8)
        self.block_size = config.get("block_size", 64)
        self.dtype = torch.int32
        self.invalid_id_ratio = config.get("invalid_id_ratio", 0.0)
        self.scatter_idx_mode = config.get("scatter_idx_mode", "none")

        if self.scatter_idx_mode not in ["none", "enabled"]:
            raise ValueError(f"Unsupported scatter_idx_mode: {self.scatter_idx_mode}")

    def _make_inputs(self, dev):
        topk_ids = torch.randint(0, self.num_experts, (self.num_tokens, self.top_k), dtype=self.dtype, device=dev)

        if self.invalid_id_ratio and self.invalid_id_ratio > 0:
            flat = topk_ids.view(-1)
            period = max(1, int(round(1.0 / self.invalid_id_ratio)))
            flat[torch.arange(flat.numel(), device=flat.device) % period == 0] = -1

        total_elements = topk_ids.numel()
        max_num_tokens_padded = total_elements + self.num_experts * self.block_size

        sorted_token_ids = torch.full((max_num_tokens_padded,), total_elements, dtype=torch.int32, device=dev)
        # CEILDIV: the kernel fills expert_ids up to CEILDIV(max_padded, block_size)
        # blocks and would write one element past a floor-sized buffer whenever
        # max_num_tokens_padded is not a multiple of block_size.
        num_expert_blocks = (max_num_tokens_padded + self.block_size - 1) // self.block_size
        experts_ids = torch.full((num_expert_blocks,), -1, dtype=torch.int32, device=dev)
        num_tokens_post_pad = torch.zeros(1, dtype=torch.int32, device=dev)

        if self.scatter_idx_mode == "enabled":
            scatter_idx = torch.empty((self.num_tokens, self.top_k), dtype=torch.int32, device=dev)
        else:
            scatter_idx = None

        return topk_ids, sorted_token_ids, experts_ids, num_tokens_post_pad, scatter_idx

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "int32")
        state.add_summary("scatter_idx_mode", self.scatter_idx_mode)

        shape_str = f"({self.num_tokens} {self.top_k} {self.num_experts} {self.block_size})"
        state.add_summary("Shape", shape_str)

        total_ids = self.num_tokens * self.top_k
        state.add_element_count(total_ids)

        max_padded = total_ids + (self.num_experts * self.block_size)
        bytes_read = total_ids * 4
        bytes_write = (max_padded * 4) + (max_padded // self.block_size * 4) + 4

        if self.scatter_idx_mode == "enabled":
            bytes_write += total_ids * 4

        state.add_global_memory_reads(bytes_read)
        state.add_global_memory_writes(bytes_write)

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            topk_ids, sorted_token_ids, experts_ids, num_tokens_post_pad, scatter_idx = self._make_inputs(dev)

        return self.make_launcher(dev_id, torch.ops._moe_C.moe_align_block_size, topk_ids, self.num_experts, self.block_size, sorted_token_ids, experts_ids, num_tokens_post_pad, None, scatter_idx)

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        topk_ids, sorted_token_ids, experts_ids, num_tokens_post_pad, scatter_idx = self._make_inputs(dev)

        torch.ops._moe_C.moe_align_block_size(topk_ids, self.num_experts, self.block_size, sorted_token_ids, experts_ids, num_tokens_post_pad, None, scatter_idx)

        topk_cpu = topk_ids.cpu().flatten()
        num_el = topk_cpu.numel()

        valid_mask = (topk_cpu >= 0) & (topk_cpu < self.num_experts)
        expert_counts = torch.bincount(topk_cpu[valid_mask], minlength=self.num_experts)

        padded_counts = ((expert_counts + self.block_size - 1) // self.block_size) * self.block_size
        total_padded = padded_counts.sum().item()

        ref_sorted_token_ids = torch.full((sorted_token_ids.numel(),), num_el, dtype=torch.int32)
        ref_experts_ids = torch.full((experts_ids.numel(),), -1, dtype=torch.int32)

        current_offset = 0

        for e_id in range(self.num_experts):
            indices = (topk_cpu == e_id).nonzero(as_tuple=True)[0]
            count = len(indices)

            if count > 0:
                ref_sorted_token_ids[current_offset:current_offset + count] = indices

            num_blocks = padded_counts[e_id].item() // self.block_size
            block_start = current_offset // self.block_size

            if num_blocks > 0:
                ref_experts_ids[block_start:block_start + num_blocks] = e_id

            current_offset += padded_counts[e_id].item()

        ref_num_tokens_post_pad = torch.tensor([total_padded], dtype=torch.int32)

        gpu_sorted_ids_cpu = sorted_token_ids.cpu()
        current_offset = 0

        for e_id in range(self.num_experts):
            length = padded_counts[e_id].item()

            if length > 0:
                segment = gpu_sorted_ids_cpu[current_offset:current_offset + length]
                sorted_segment, _ = torch.sort(segment)
                gpu_sorted_ids_cpu[current_offset:current_offset + length] = sorted_segment

            current_offset += length

        actual_res = torch.cat([gpu_sorted_ids_cpu, experts_ids.cpu(), num_tokens_post_pad.cpu()])
        expected_res = torch.cat([ref_sorted_token_ids, ref_experts_ids, ref_num_tokens_post_pad])

        # The op's outputs are integers and the reference above fixes the exact
        # expected content (ordering inside an expert segment is normalized by
        # the sort), so compare exactly. check_diff's float32 cosine is not
        # usable here: on these int-valued vectors its own rounding noise is
        # ~1e-4, which is far above the 1e-6 threshold and of either sign, so
        # pass/fail followed the sign of the roundoff (bit-identical outputs
        # "passed" with cos > 1 at large shapes and "failed" at small ones).
        # A float64 cosine is only computed to keep the reported 1-CosSim
        # number meaningful.
        diff = 1.0 - F.cosine_similarity(actual_res.double().unsqueeze(0),
                                         expected_res.double().unsqueeze(0)).item()
        passed = torch.equal(actual_res, expected_res)

        if not passed:
            return passed, diff

        if scatter_idx is not None:
            if scatter_idx.shape != topk_ids.shape:
                return False, "scatter_idx shape mismatch"

            if scatter_idx.dtype != torch.int32:
                return False, "scatter_idx dtype mismatch"

            ref_scatter_idx = torch.where(
                valid_mask,
                torch.arange(num_el, dtype=torch.int32),
                torch.full((num_el,), -1, dtype=torch.int32)
            )

            actual_scatter_idx = scatter_idx.cpu().flatten()

            if not torch.equal(actual_scatter_idx, ref_scatter_idx):
                return False, "scatter_idx verification failed"

        return passed, diff
