# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.minimax_allreduce_rms.

Op signature:
  minimax_allreduce_rms(input, norm_weight, workspace, rank, nranks, eps)
    -> Tensor
  Lamport one-shot allreduce + RMSNorm. The kernel only supports
  nranks in {2, 4, 8, 16}; on a single GPU we run nranks=2 with both
  rank slots aliasing one buffer (mirror mode), so the allreduce
  doubles the variance sum and the reference is RMSNorm(x * 2).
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

    Layout expected by LamportComm<NRanks> (minimax_reduce_rms_kernel.cu):
      workspace[0 .. NRanks*3-1] : 3 groups of NRanks buffer ptrs
        - group 0/1: data buffers (kernel reads data_bufs[r] =
          workspace[2*NRanks + r], writes to all data_bufs[r])
        - group 2: clear buffers (clear_buf = workspace[2*NRanks + rank])
      workspace[NRanks*3]        : flag_buf  (int[3]: counter, flag, ...)
      workspace[NRanks*3+1]      : layout_buf (int64[2]: clear_size, comm_size)

    Mirror-mode protocol fix: in a real multi-GPU run each rank writes its
    own slot and spins until every other rank's slot is non-zero. With all
    rank pointers aliasing ONE buffer, rank 0 only ever writes slot 0 and
    spins forever on slot 1 (which stays -0.0). Instead, give each rank
    pointer a distinct offset (r * num_tokens floats) inside one buffer:
    the kernel's write loop (over all data_bufs[r]) then fills every slot,
    and its read loop (over data_bufs[rank]) hits the same slots.
    """
    # comm_size must hold NRanks slots of num_tokens float32 each
    comm_size = ((nranks * num_tokens * 4 + _ALIGN - 1) >> 21) << 21  # bytes
    lamport = torch.full(
        (3 * comm_size // 4,), -0.0, dtype=torch.float32, device=device)
    flag_buf = torch.zeros(3, dtype=torch.int32, device=device)
    layout_buf = torch.tensor(
        [0, comm_size], dtype=torch.int64, device=device)
    # LamportComm reads data_bufs[r] = workspace[2*NRanks + r] and
    # clear_buf = workspace[2*NRanks + rank] -- i.e. GROUP 2. The distinct
    # per-rank pointers MUST live there (groups 0/1 are unused by the kernel).
    data_ptrs = [lamport.data_ptr() + r * num_tokens * 4 for r in range(nranks)]
    ptrs = [lamport.data_ptr()] * nranks \
        + [lamport.data_ptr()] * nranks \
        + data_ptrs \
        + [flag_buf.data_ptr(), layout_buf.data_ptr()]
    return torch.tensor(ptrs, dtype=torch.int64, device=device), flag_buf


class Minimax_allreduce_rms_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.hidden_size = config.get("hidden_size", 4096)
        # kernel only supports {2,4,8,16}; single-GPU runs use mirror mode
        self.nranks = config.get("nranks", 2)
        if self.nranks not in (2, 4, 8, 16):
            raise ValueError(f"nranks must be in {{2,4,8,16}}, got {self.nranks}")
        self.eps = config.get("eps", 1e-6)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape", f"({self.num_tokens} {self.hidden_size}) nranks={self.nranks}")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        reads = self.num_tokens * self.hidden_size * es
        reads += self.hidden_size * es
        writes = self.num_tokens * self.hidden_size * es
        state.add_element_count(self.num_tokens * self.hidden_size)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        x = torch.randn(
            self.num_tokens, self.hidden_size, dtype=self.dtype, device=dev)
        weight = torch.randn(
            self.hidden_size, dtype=self.dtype, device=dev)
        workspace, flag_buf = _make_workspace(self.num_tokens, self.nranks, dev)
        self._flag_bufs = getattr(self, "_flag_bufs", {})
        self._flag_bufs[id(workspace)] = flag_buf
        return x, weight, workspace

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            x, weight, workspace = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.minimax_allreduce_rms,
            x, weight, workspace, 0, self.nranks, self.eps)

    def make_launcher(self, dev_id, op_func, *args):
        # The Lamport protocol's update() spins until the block-arrival
        # counter reaches gridDim.x. The kernel never resets the counter
        # (in a real multi-GPU run the framework's clear phase does), so
        # the SECOND call on the same workspace spins forever (counter
        # keeps growing past gridDim.x). Reset the flag buffer before
        # every call so each invocation starts from counter=0.
        workspace = args[2]
        flag_buf = self._flag_bufs[id(workspace)]
        def launcher(launch):
            stream = self.as_torch_stream(launch.get_stream(), dev_id)
            with torch.cuda.stream(stream):
                flag_buf.zero_()
                op_func(*args)
        return launcher

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.num_tokens, self.hidden_size)
        self.num_tokens, self.hidden_size = 128, 1024
        try:
            x, weight, workspace = self._prepare(dev)
            out = torch.ops._C.minimax_allreduce_rms(
                x, weight, workspace, 0, self.nranks, self.eps)
            torch.cuda.synchronize(dev)
            # Mirror-mode reference (all ranks hold identical data):
            # variance sum is NRanks * local, and the kernel divides by
            # NRanks, so the result equals plain RMSNorm over x.
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            ref = (xf * rms * weight.float()).to(x.dtype)
            return self.check_diff(out, ref, threshold=0.9999)
        finally:
            (self.num_tokens, self.hidden_size) = saved
