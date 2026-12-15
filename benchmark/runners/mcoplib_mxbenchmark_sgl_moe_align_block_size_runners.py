import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


def _next_pow2(x):
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


class Sgl_moe_align_block_size_runner(OpBenchmarkBase):
    # sglang 版 moe_align_block_size（torch.ops.sgl_kernel.moe_align_block_size）
    # 签名：
    #   moe_align_block_size(Tensor topk_ids, int num_experts, int block_size,
    #       Tensor! sorted_token_ids, Tensor! experts_ids, Tensor! num_tokens_post_pad,
    #       Tensor! cumsum_buffer, bool pad_sorted_token_ids,
    #       bool ignore_invalid_expert=False) -> ()
    # 语义：把每个 token 的 top-k 个 expert 按 expert 分组排序，padding 到 block_size
    # 倍数。sorted_token_ids 按 expert 顺序填充 token 的原始 index，experts_ids 每块填
    # 对应 expert id，num_tokens_post_pad 是 padding 后的总 token 数。
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 2048)
        self.top_k = config.get("top_k", 2)
        self.num_experts = config.get("num_experts", 8)
        self.block_size = config.get("block_size", 64)
        self.pad_sorted_token_ids = config.get("pad_sorted_token_ids", True)
        self.ignore_invalid_expert = config.get("ignore_invalid_expert", False)
        self.dtype = torch.int32

    @property
    def cumsum_size(self):
        return self.num_experts + 2

    def _make_inputs(self, dev):
        topk_ids = torch.randint(
            0, self.num_experts, (self.num_tokens, self.top_k),
            dtype=self.dtype, device=dev)

        total_elements = topk_ids.numel()
        max_num_tokens_padded = total_elements + self.num_experts * self.block_size

        # 预填充 numel（哨兵值），padding 部分保持 numel，与 pad_sorted_token_ids=True 一致
        sorted_token_ids = torch.full(
            (max_num_tokens_padded,), total_elements, dtype=torch.int32, device=dev)
        experts_ids = torch.full(
            (max_num_tokens_padded // self.block_size,), -1, dtype=torch.int32, device=dev)
        num_tokens_post_pad = torch.zeros(1, dtype=torch.int32, device=dev)
        cumsum_buffer = torch.zeros(self.cumsum_size, dtype=torch.int32, device=dev)

        return (topk_ids, sorted_token_ids, experts_ids,
                num_tokens_post_pad, cumsum_buffer)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "int32")
        state.add_summary(
            "Shape",
            f"({self.num_tokens} {self.top_k} {self.num_experts} {self.block_size})")

        total_ids = self.num_tokens * self.top_k
        state.add_element_count(total_ids)

        max_padded = total_ids + (self.num_experts * self.block_size)
        bytes_read = total_ids * 4
        bytes_write = (max_padded * 4) + (max_padded // self.block_size * 4) + 4
        state.add_global_memory_reads(bytes_read)
        state.add_global_memory_writes(bytes_write)

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            (topk_ids, sorted_token_ids, experts_ids,
             num_tokens_post_pad, cumsum_buffer) = self._make_inputs(dev)

        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.moe_align_block_size,
            topk_ids, self.num_experts + 1, self.block_size,
            sorted_token_ids, experts_ids, num_tokens_post_pad,
            cumsum_buffer, self.pad_sorted_token_ids, self.ignore_invalid_expert,
        )

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        (topk_ids, sorted_token_ids, experts_ids,
         num_tokens_post_pad, cumsum_buffer) = self._make_inputs(dev)

        torch.ops.sgl_kernel.moe_align_block_size(
            topk_ids, self.num_experts + 1, self.block_size,
            sorted_token_ids, experts_ids, num_tokens_post_pad,
            cumsum_buffer, self.pad_sorted_token_ids, self.ignore_invalid_expert)
        torch.cuda.synchronize()

        topk_cpu = topk_ids.cpu().flatten()
        num_el = topk_cpu.numel()

        valid_mask = (topk_cpu >= 0) & (topk_cpu < self.num_experts)
        expert_counts = torch.bincount(
            topk_cpu[valid_mask], minlength=self.num_experts)

        padded_counts = ((expert_counts + self.block_size - 1) // self.block_size) * self.block_size
        total_padded = padded_counts.sum().item()

        ref_sorted_token_ids = torch.full(
            (sorted_token_ids.numel(),), num_el, dtype=torch.int32)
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

        # GPU 输出里同一 expert 内的 token index 顺序不保证有序，逐块排序后再比
        gpu_sorted_ids_cpu = sorted_token_ids.cpu()
        current_offset = 0
        for e_id in range(self.num_experts):
            length = padded_counts[e_id].item()
            if length > 0:
                segment = gpu_sorted_ids_cpu[current_offset:current_offset + length]
                sorted_segment, _ = torch.sort(segment)
                gpu_sorted_ids_cpu[current_offset:current_offset + length] = sorted_segment
            current_offset += length

        actual_res = torch.cat([
            gpu_sorted_ids_cpu.float(),
            experts_ids.cpu().float(),
            num_tokens_post_pad.cpu().float(),
        ])
        expected_res = torch.cat([
            ref_sorted_token_ids.float(),
            ref_experts_ids.float(),
            ref_num_tokens_post_pad.float(),
        ])

        passed, diff = self.check_diff(actual_res, expected_res)
        return passed, diff
