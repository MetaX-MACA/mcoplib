# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.beam_allreduce.

Op signature (all positional, see op/vllm/beam/allreduce_norm.cu)::

    beam_allreduce(input, output, buffer_ptrs, flags, multicast_ptr, world,
                   rank)

This is the plain two-shot MNNVL Lamport all-reduce (scatter to the owning
rank, reduce in rank order, broadcast), i.e. ``twoshotAllreduceKernel`` with
``WaitForResults=true``.  In deployment this is one process per TP rank on its
own GPU and ``mcast_ptr`` is a multicast VA that maps 1:1 onto every rank's
Lamport buffer.  There is no multi-rank harness here, so the benchmark runs
the kernel in **mirror mode** on a single GPU:

  * every entry of ``buffer_ptrs`` and ``multicast_ptr`` point at one Lamport
    region, so this rank's broadcast writes are the ones it later reads back;
    the peer ranks' scatter destinations are parked outside that region
    (see ``_make_workspace``);
  * the region is pre-filled with ``+0.0`` -- *not* the Lamport ``-0.0``
    sentinel -- so the reduce sums this rank's own shard plus zeros, and the
    broadcast read-back never spins on a "not yet arrived" word;
  * the flag word block is restored before every launch.  Word 0/2/3 hold the
    current buffer, ``bytes_per_buffer`` and ``num_stages``, word 8 the CTA
    arrival counter the kernel spins on, and ``bytes_to_clear`` must stay 0 --
    the kernel refills a dirty stage with the ``-0.0`` sentinel, which would
    turn the pre-filled slots back into "not yet arrived".

Consequences for the numbers and for the accuracy check:

  * the latency is one rank's share of the collective (that is what a TP rank
    pays), not a world_size-times-larger problem;
  * only the tokens this rank owns (``token % world == rank``) are part of the
    contract -- they are the only rows the kernel broadcasts, so verification
    compares those rows against ``input``; the other rows stay at the
    workspace prefill and are not checked.

Requires the Beam kernels (``VLLM_ENABLE_BEAM_KERNELS=ON``) and
``hidden % 8 == 0``.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C  # noqa: F401  registers torch.ops._C
except ImportError:
    pass

LAMPORT_BUFFERS = 3  # mnnvl_lamport.cuh: LamportBufferLayout::sNumLamportBuffers
TWO_SHOT_STAGES = 2  # MNNVLTwoShotStage::NUM_STAGES (SCATTER, BROADCAST)


def _make_workspace(tokens, hidden, world, device):
    """Single-GPU mirror-mode MNNVL Lamport workspace.

    Layout (mnnvl_lamport.cuh): three buffers of ``bytes_per_buffer`` bytes,
    each split into two equal stages -- scatter then broadcast -- so a stage
    holds ``max(scatter, broadcast)`` bytes with

      * scatter   = ``[token / world][rank][hidden]`` = round_up(tokens, world)
        rows of hidden elements;
      * broadcast = ``[token][hidden]`` = tokens rows.

    The region is zeroed, i.e. ``+0.0``: that is a legal payload but *not* the
    ``-0.0`` sentinel, which is what stands in for the peers that do not exist
    in mirror mode.
    """
    scatter = ((tokens + world - 1) // world) * world * hidden * 2
    broadcast = tokens * hidden * 2
    bytes_per_buffer = TWO_SHOT_STAGES * max(scatter, broadcast)
    # The scatter stage writes token t into rank (t % world)'s buffer.  If
    # every pointer aliased, a peer-owned token would land exactly in the slot
    # the local reduce polls for that peer -- mirror mode has no real peer to
    # supply it, so the reduce would sum that token instead (and race with it).
    # Only rank 0's slots are read back, so park the other ranks' scatter
    # destinations after the three Lamport buffers.
    ptr_offsets = [0] + [
        LAMPORT_BUFFERS * bytes_per_buffer + (r - 1) * scatter
        for r in range(1, world)
    ]
    extra_bytes = (world - 1) * scatter

    total_bytes = LAMPORT_BUFFERS * bytes_per_buffer + extra_bytes
    buf = torch.zeros((total_bytes + 3) // 4, dtype=torch.int32, device=device)
    # flags[0..3] = {current, dirty, bytes_per_buffer, num_stages},
    # flags[4..7] = bytes_to_clear (stays 0 in mirror mode), flags[8] = counter.
    flags = torch.zeros(16, dtype=torch.int32, device=device)
    flags_init = torch.tensor(
        [0, 0, bytes_per_buffer, TWO_SHOT_STAGES, 0, 0, 0, 0, 0, 0, 0, 0, 0,
         0, 0, 0],
        dtype=torch.int32, device=device)
    ptrs = torch.tensor([buf.data_ptr() + off for off in ptr_offsets],
                        dtype=torch.int64, device=device)
    return buf, flags, flags_init, ptrs


class Beam_allreduce_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.hidden_size = config.get("hidden_size", 4096)
        self.world = config.get("world", 2)
        self.seed = config.get("seed", 42)
        # The op takes raw pointers, so the workspace tensors must outlive the
        # launcher closures that captured them.
        self._keepalive = []

        if self.dtype != torch.bfloat16:
            raise ValueError("beam_allreduce only supports bfloat16")
        if self.world not in (2, 4, 8):
            raise ValueError(f"world must be one of 2/4/8, got {self.world}")
        if self.hidden_size % 8:
            raise ValueError(
                f"hidden_size must be a multiple of 8, got {self.hidden_size}")

    def define_metrics(self, state):
        tokens, dim = self.num_tokens, self.hidden_size
        es = 2  # bfloat16
        # Keep every case-identifying field inside the three fixed CSV columns
        # (Op / dtype / Shape): the baseline schema is frozen and get_row_key()
        # matches on exactly those fields.
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape", f"({tokens} {dim}) world={self.world} two_shot")

        row = tokens * dim
        # Lamport traffic: input read, scatter write + reduce read, broadcast
        # write (owners only) + read-back.
        reads = row * 3                     # input + scatter + broadcast
        writes = row * 2 + row // self.world  # scatter + output + broadcast
        state.add_element_count(reads + writes)
        state.add_global_memory_reads(reads * es)
        state.add_global_memory_writes(writes * es)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        x = torch.randn(self.num_tokens, self.hidden_size,
                        dtype=torch.bfloat16, device=dev)
        output = torch.empty_like(x)
        buf, flags, flags_init, ptrs = _make_workspace(
            self.num_tokens, self.hidden_size, self.world, dev)
        self._flags = flags
        self._flags_init = flags_init
        self._keepalive.append((buf, ptrs))
        args = (x, output, ptrs.data_ptr(), flags, buf.data_ptr(),
                self.world, 0)
        return args, output, x

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            args, *_ = self._prepare(f"cuda:{dev_id}", self.seed)
        return self.make_launcher(
            dev_id, torch.ops._C.beam_allreduce, *args)

    def make_launcher(self, dev_id, op_func, *args):
        # The Lamport flag block carries the buffer index, the buffer geometry
        # and the CTA arrival counter, all of which the kernel advances. Mirror
        # mode additionally relies on bytes_to_clear staying 0 so the pre-filled
        # slots are never re-sentinel-ed, so restore the block every call.
        flags, flags_init = self._flags, self._flags_init

        def launcher(launch):
            stream = self.as_torch_stream(launch.get_stream(), dev_id)
            with torch.cuda.stream(stream):
                flags.copy_(flags_init)
                op_func(*args)
        return launcher

    def run_verification(self, dev_id):
        """Compare the rows this rank owns against the mirror-mode reference."""
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        self.num_tokens = min(self.num_tokens, 128)  # keep the check cheap
        try:
            args, output, x = self._prepare(dev, self.seed)
            self._flags.copy_(self._flags_init)
            torch.ops._C.beam_allreduce(*args)
            torch.cuda.synchronize(dev)

            # Only the tokens this rank owns are reduced and broadcast.
            owned = slice(0, None, self.world)
            return self.check_diff(output[owned], x[owned], threshold=0.999)
        finally:
            self.num_tokens = saved
