# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.minimax_allreduce_rms_qk.

Op signature:
  minimax_allreduce_rms_qk(qkv, norm_weight_q, norm_weight_k, workspace,
                           q_size, kv_size, rank, nranks, eps)
    -> (q_out, k_out)
  Lamport one-shot allreduce + RMSNorm on the Q and K slices of a packed
  QKV tensor. The kernel only supports nranks in {2, 4, 8, 16}; on a
  single GPU we run nranks=2 with both rank slots aliasing one buffer
  (mirror mode), so the result equals plain RMSNorm on Q and K.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass

_ALIGN = 1 << 21  # 2 MiB


def _make_workspace(num_tokens, nranks, device):
    """Single-process Lamport workspace (mirror mode).

    Mirror-mode protocol fix: in a real multi-GPU run each rank writes its
    own slot and spins until every other rank's slot is non-zero. With all
    rank pointers aliasing ONE buffer, rank 0 only ever writes slot 0 and
    spins forever on slot 1 (which stays -0.0). Instead, give each rank
    pointer a distinct offset (r * num_tokens floats) inside one buffer:
    the kernel's write loop (over all data_bufs[r]) then fills every slot,
    and its read loop (over data_bufs[rank]) hits the same slots.
    """
    comm_size = ((nranks * num_tokens * 4 + _ALIGN - 1) >> 21) << 21  # bytes
    lamport = torch.full(
        (3 * comm_size // 4,), -0.0, dtype=torch.float32, device=device)
    flag_buf = torch.zeros(3, dtype=torch.int32, device=device)
    layout_buf = torch.tensor(
        [0, comm_size], dtype=torch.int64, device=device)
    # LamportComm reads data_bufs[r] = workspace[2*NRanks + r] and
    # clear_buf = workspace[2*NRanks + rank] -- i.e. GROUP 2. The distinct
    # per-rank pointers MUST live there (groups 0/1 are unused by the kernel).
    # QK kernel indexes comm buffers in float4 units; each rank's slot is
    # tot_groups*2 float4 (Q at even, K at odd), tot_groups = ceil(T/4).
    tot_groups = (num_tokens + 3) // 4
    slot_bytes = tot_groups * 2 * 16
    data_ptrs = [lamport.data_ptr() + r * slot_bytes for r in range(nranks)]
    ptrs = [lamport.data_ptr()] * nranks \
        + [lamport.data_ptr()] * nranks \
        + data_ptrs \
        + [flag_buf.data_ptr(), layout_buf.data_ptr()]
    return torch.tensor(ptrs, dtype=torch.int64, device=device), flag_buf


class Minimax_allreduce_rms_qk_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.q_size = config.get("q_size", 3072)
        self.kv_size = config.get("kv_size", 512)
        self.nranks = config.get("nranks", 2)
        if self.nranks not in (2, 4, 8, 16):
            raise ValueError(f"nranks must be in {{2,4,8,16}}, got {self.nranks}")
        # dispatch_dtype<> only routes to the float4 QK kernel -- the only
        # variant that computes K and matches this runner's float4 Lamport
        # slot layout (slot_bytes = tot_groups*2*16) -- when the full dims
        # match the MiniMax M2 shape. Any other shape falls back to the
        # scalar kernel, which (a) never writes k_out and (b) indexes
        # Lamport slots in float units (data_bufs[r][rank*T+token]): with
        # this workspace the write and read addresses diverge and the
        # variance spin waits on an address nobody writes (permanent ~1%
        # GPU hang). Fail fast instead.
        if self.q_size * self.nranks != 6144 or self.kv_size * self.nranks != 1024:
            raise ValueError(
                f"{name}: unsupported shape q_size={self.q_size} "
                f"kv_size={self.kv_size} nranks={self.nranks}. Only the "
                "MiniMax M2 shape (q_size*nranks==6144 && "
                "kv_size*nranks==1024, e.g. q=3072/kv=512 @ nranks=2) is "
                "benchmarkable; other shapes dispatch to the scalar kernel "
                "which leaves k_out uninitialized and deadlocks this "
                "runner's workspace layout")
        self.eps = config.get("eps", 1e-6)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape",
            f"T={self.num_tokens} q={self.q_size} kv={self.kv_size} "
            f"nranks={self.nranks}")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = self.num_tokens * (self.q_size + 2 * self.kv_size) * es
        writes = self.num_tokens * (self.q_size + self.kv_size) * es
        state.add_element_count(self.num_tokens * (self.q_size + self.kv_size))
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        qkv = torch.randn(
            self.num_tokens, self.q_size + 2 * self.kv_size,
            dtype=self.dtype, device=dev)
        wq = torch.randn(self.q_size, dtype=self.dtype, device=dev)
        wk = torch.randn(self.kv_size, dtype=self.dtype, device=dev)
        workspace, flag_buf = _make_workspace(self.num_tokens, self.nranks, dev)
        self._flag_bufs = getattr(self, "_flag_bufs", {})
        self._flag_bufs[id(workspace)] = flag_buf
        return qkv, wq, wk, workspace

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            qkv, wq, wk, workspace = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.minimax_allreduce_rms_qk,
            qkv, wq, wk, workspace, self.q_size, self.kv_size,
            0, self.nranks, self.eps)

    def make_launcher(self, dev_id, op_func, *args):
        # The Lamport protocol's update() spins until the block-arrival
        # counter reaches gridDim.x. The kernel never resets the counter
        # (in a real multi-GPU run the framework's clear phase does), so
        # the SECOND call on the same workspace spins forever (counter
        # keeps growing past gridDim.x). Reset the flag buffer before
        # every call so each invocation starts from counter=0.
        workspace = args[3]
        flag_buf = self._flag_bufs[id(workspace)]
        def launcher(launch):
            stream = self.as_torch_stream(launch.get_stream(), dev_id)
            with torch.cuda.stream(stream):
                flag_buf.zero_()
                op_func(*args)
        return launcher

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.num_tokens, self.q_size, self.kv_size)
        # Must use the MiniMax M2 shape (q_size*nranks==6144,
        # kv_size*nranks==1024): the dispatch gate in dispatch_dtype<>
        # only routes to the float4 QK kernel for this shape, and only
        # that kernel computes K. Other shapes fall back to the scalar
        # kernel which leaves k_out uninitialized.
        self.num_tokens, self.q_size, self.kv_size = 128, 3072, 512
        try:
            qkv, wq, wk, workspace = self._prepare(dev)
            q_out, k_out = torch.ops._C.minimax_allreduce_rms_qk(
                qkv, wq, wk, workspace, self.q_size, self.kv_size,
                0, self.nranks, self.eps)
            torch.cuda.synchronize(dev)
            # Mirror-mode reference (all ranks hold identical data):
            # variance sum is NRanks * local, kernel divides by NRanks,
            # so the result equals plain RMSNorm on Q and K slices.
            q = qkv[:, :self.q_size].float()
            k = qkv[:, self.q_size:self.q_size + self.kv_size].float()
            q_ref = (q * torch.rsqrt(
                q.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                * wq.float()).to(qkv.dtype)
            k_ref = (k * torch.rsqrt(
                k.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                * wk.float()).to(qkv.dtype)
            q_ok = self.check_diff(q_out, q_ref, threshold=0.9999)
            k_ok = self.check_diff(k_out, k_ref, threshold=0.9999)
            return (q_ok[0] and k_ok[0]), max(q_ok[1], k_ok[1])
        finally:
            (self.num_tokens, self.q_size, self.kv_size) = saved
