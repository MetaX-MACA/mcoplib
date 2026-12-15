# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._moe_C.fused_globalize_align_block_size.

Op signature (all positional, see op/vllm/moe/fused_globalize_align_block_size.cu)::

    fused_globalize_align_block_size(topk_idx, psum, rank_expert_offset,
                                     global_num_experts, local_num_experts,
                                     block_size, sorted_ids, expert_ids,
                                     num_tokens_post_pad, scatter_idx=None)

Single-launch fusion of the DeepEP-v2 decode metadata chain: globalize the
received ``topk_idx`` in place, count/align tokens per local expert into
``sorted_ids``/``expert_ids``/``num_tokens_post_pad`` and optionally emit
``scatter_idx``. ``psum[last]`` is the received-row count, read on device.

The benchmark runs the EP1 configuration (``rank_expert_offset = 0`` and
``global_num_experts = local_num_experts``), which makes the in-place
globalize a fixed point: a valid local id maps to itself and an invalid one to
``-1``, so every launch sees the same input. That matters because the op
mutates ``topk_idx`` -- with an offset (EP > 1) the second launch would see
global ids, treat them as out-of-range and collapse to the all-invalid path,
which does measurably less work. Restoring the input between launches instead
would add a ``numel * 8`` byte copy to every timed call. The per-launch work is
independent of the offset (it is one integer add), so EP1 is representative.

Sizing follows vLLM's ``moe_align_block_size`` wrapper (and
unit_test/test_fused_globalize_align_block_size.py)::

    max_num_tokens_padded = numel + local_e * (block_size - 1)
                            (capped by numel * block_size when numel < local_e)
    max_num_m_blocks      = ceil(max_num_tokens_padded / block_size)

The kernel picks a single non-cooperative block for small decode and a
cooperative multi-SM grid otherwise, so the config grid covers both.
"""

import torch
import torch.nn.functional as F

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._moe_C  # noqa: F401  registers torch.ops._moe_C
except ImportError:
    pass


def _align_buffer_shape(numel, local_num_experts, block_size):
    """Same sizing as vLLM's moe_align_block_size wrapper."""
    max_num_tokens_padded = numel + local_num_experts * (block_size - 1)
    if numel < local_num_experts:
        max_num_tokens_padded = min(numel * block_size, max_num_tokens_padded)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    return max_num_tokens_padded, max_num_m_blocks


def _reference(topk_idx, num_recv, rank_expert_offset, global_num_experts,
               local_num_experts, block_size):
    """PyTorch port of the fused kernel's contract.

    Returns ``(ref_global, ref_sorted, ref_expert, total, start, padded)``;
    ``sorted_ids`` inside one expert's segment is ordered by whichever thread
    won the cursor atomic, so the caller compares those segments as sets.
    """
    num_tokens, topk = topk_idx.shape
    numel = topk_idx.numel()
    dev = topk_idx.device
    val = topk_idx.reshape(-1)
    row = torch.arange(num_tokens, device=dev).repeat_interleave(topk)
    g = val + rank_expert_offset
    valid = ((val >= 0) & (val < local_num_experts)
             & (g < global_num_experts) & (row < num_recv))
    ref_global = torch.where(valid, g, torch.full_like(g, -1))

    counts = torch.bincount(val[valid], minlength=local_num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    start = torch.cumsum(padded, 0) - padded
    total = int(padded.sum())

    mntp, mnmb = _align_buffer_shape(numel, local_num_experts, block_size)
    ref_sorted = torch.full((mntp,), numel, dtype=torch.int32, device=dev)
    src = torch.nonzero(valid).flatten()
    if src.numel():
        # Group the source indices by expert (order inside a group is free).
        order = torch.argsort(val[src], stable=True)
        src = src[order]
        src_expert = val[src]
        new_group = torch.ones_like(src_expert, dtype=torch.bool)
        new_group[1:] = src_expert[1:] != src_expert[:-1]
        group_id = torch.cumsum(new_group.to(torch.int64), 0) - 1
        group_first = torch.nonzero(new_group).flatten()[group_id]
        within = torch.arange(src.numel(), device=dev) - group_first
        ref_sorted[start[src_expert] + within] = src.to(torch.int32)

    # expert_ids[j] = highest expert whose padded start <= j * block_size, and
    # -1 past the last padded row.
    offs = torch.arange(mnmb, device=dev) * block_size
    owner = torch.searchsorted(start, offs, right=True) - 1
    ref_expert = torch.where(offs < total, owner,
                             torch.full_like(owner, -1)).to(torch.int32)
    return ref_global, ref_sorted, ref_expert, total, start, padded


def _canonicalize_segments(sorted_ids, start, padded, local_num_experts):
    """Sort each expert's (padded) segment so cursor order does not matter."""
    out = sorted_ids.cpu().clone()
    for e in range(local_num_experts):
        s, n = int(start[e]), int(padded[e])
        if n:
            out[s:s + n] = torch.sort(out[s:s + n]).values
    return out


class Fused_globalize_align_block_size_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.top_k = config.get("top_k", 8)
        self.num_experts = config.get("num_experts", 28)
        self.block_size = config.get("block_size", 64)
        self.invalid_id_ratio = config.get("invalid_id_ratio", 0.05)
        self.scatter_idx = config.get("scatter_idx", True)
        self.seed = config.get("seed", 42)

        if self.dtype != torch.int64:
            raise ValueError("fused_globalize_align_block_size reads int64 ids")
        if self.num_experts <= 0 or self.num_experts > 1024:
            raise ValueError(
                f"num_experts must be in [1, 1024], got {self.num_experts}")
        if self.top_k <= 0 or self.block_size <= 0:
            raise ValueError("top_k and block_size must be positive")
        if not 0.0 <= self.invalid_id_ratio < 1.0:
            raise ValueError("invalid_id_ratio must be in [0, 1)")

    # EP1: offset 0 and global == local experts (see the module docstring).
    rank_expert_offset = 0

    @property
    def global_num_experts(self):
        return self.num_experts

    def _make_inputs(self, dev, seed=42):
        torch.manual_seed(seed)
        num_tokens, topk = self.num_tokens, self.top_k
        topk_idx = torch.randint(0, self.num_experts, (num_tokens, topk),
                                 dtype=torch.int64, device=dev)
        if self.invalid_id_ratio > 0:
            flat = topk_idx.view(-1)
            period = max(1, int(round(1.0 / self.invalid_id_ratio)))
            flat[torch.arange(flat.numel(), device=dev) % period == 0] = -1
        # Only the last psum entry is consumed (the received-row count).
        psum = torch.zeros(4, dtype=torch.int32, device=dev)
        psum[-1] = num_tokens

        numel = num_tokens * topk
        mntp, mnmb = _align_buffer_shape(numel, self.num_experts,
                                         self.block_size)
        sorted_ids = torch.full((mntp,), numel, dtype=torch.int32, device=dev)
        expert_ids = torch.full((mnmb,), -1, dtype=torch.int32, device=dev)
        num_tokens_post_pad = torch.zeros(1, dtype=torch.int32, device=dev)
        scatter_idx = (torch.empty((num_tokens, topk), dtype=torch.int32,
                                   device=dev) if self.scatter_idx else None)
        return (topk_idx, psum, sorted_ids, expert_ids, num_tokens_post_pad,
                scatter_idx)

    def _op_args(self, inputs):
        topk_idx, psum, sorted_ids, expert_ids, num_post, scatter_idx = inputs
        return (topk_idx, psum, self.rank_expert_offset, self.global_num_experts,
                self.num_experts, self.block_size, sorted_ids, expert_ids,
                num_post, scatter_idx)

    def define_metrics(self, state):
        numel = self.num_tokens * self.top_k
        mntp, mnmb = _align_buffer_shape(numel, self.num_experts,
                                         self.block_size)
        # Keep every case-identifying field inside the three fixed CSV columns
        # (Op / dtype / Shape): the baseline schema is frozen and get_row_key()
        # matches on exactly those fields.
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", "int64"))
        state.add_summary(
            "Shape", f"({self.num_tokens} {self.top_k} {self.num_experts} "
                     f"{self.block_size}) invalid={self.invalid_id_ratio} "
                     f"scatter={int(self.scatter_idx)}")

        state.add_element_count(numel)
        # topk_idx is both read (phase 1) and globalized in place (phase 3);
        # sorted_ids is sentinel-filled over the padded buffer, then scattered;
        # expert_ids and num_tokens_post_pad are one word per block / one word.
        reads = numel * 8
        writes = numel * 8 + mntp * 4 + numel * 4 + mnmb * 4 + 4
        if self.scatter_idx:
            writes += numel * 4  # scatter_idx (write only)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            inputs = self._make_inputs(f"cuda:{dev_id}", self.seed)
        return self.make_launcher(
            dev_id, torch.ops._moe_C.fused_globalize_align_block_size,
            *self._op_args(inputs))

    def run_verification(self, dev_id):
        """Exact check against the PyTorch reference (outputs are indices)."""
        dev = f"cuda:{dev_id}"
        inputs = self._make_inputs(dev, self.seed)
        (topk_idx, psum, sorted_ids, expert_ids, num_post,
         scatter_idx) = inputs
        pristine = topk_idx.clone()  # the op globalizes topk_idx in place
        num_recv = int(psum[-1].item())

        torch.ops._moe_C.fused_globalize_align_block_size(*self._op_args(inputs))

        ref_global, ref_sorted, ref_expert, total, start, padded = _reference(
            pristine, num_recv, self.rank_expert_offset,
            self.global_num_experts, self.num_experts, self.block_size)
        return self._compare(
            topk_idx, sorted_ids, expert_ids, num_post, scatter_idx,
            ref_global, ref_sorted, ref_expert, total, start, padded,
            numel=self.num_tokens * self.top_k)

    def _compare(self, topk_idx, sorted_ids, expert_ids, num_post, scatter_idx,
                 ref_global, ref_sorted, ref_expert, total, start, padded,
                 numel):
        actual_sorted = _canonicalize_segments(sorted_ids, start, padded,
                                               self.num_experts)
        expect_sorted = _canonicalize_segments(ref_sorted, start, padded,
                                               self.num_experts)
        passed = (torch.equal(topk_idx.reshape(-1).cpu(), ref_global.cpu())
                  and int(num_post.item()) == total
                  and torch.equal(expert_ids.cpu(), ref_expert.cpu())
                  and torch.equal(actual_sorted, expect_sorted))
        if self.scatter_idx:
            # scatter_idx[i] = i for a valid route, -1 otherwise.
            expected = torch.where(
                ref_global >= 0,
                torch.arange(numel, dtype=torch.int32,
                             device=ref_global.device),
                torch.full((numel,), -1, dtype=torch.int32,
                           device=ref_global.device))
            passed = passed and torch.equal(
                scatter_idx.reshape(-1).cpu(), expected.cpu())

        actual_vec = torch.cat([
            topk_idx.reshape(-1).cpu().double(), actual_sorted.double(),
            expert_ids.cpu().double(),
            num_post.cpu().double()])
        expect_vec = torch.cat([
            ref_global.cpu().double(), expect_sorted.double(),
            ref_expert.cpu().double(),
            torch.tensor([total], dtype=torch.float64)])
        diff = 1.0 - F.cosine_similarity(
            actual_vec.unsqueeze(0), expect_vec.unsqueeze(0)).item()
        return passed, diff
