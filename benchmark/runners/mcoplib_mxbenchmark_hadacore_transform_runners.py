# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.hadacore_transform.

Op signature (see op/vllm/quantization/hadamard_transform_cuda.cu)::

    hadacore_transform(x, inplace) -> Tensor

Normalized Sylvester (natural-order) Hadamard transform along the last dim::

    y = x @ H_n^T / sqrt(n),  H_n[i, j] = (-1) ** popcount(i & j)

Only fp16/bf16 and power-of-two ``n <= 2**15`` are accepted. The MACA kernel
has two launch paths, both covered by the config grid:

  * ``n < 1024``  -> one block of ``n`` threads per row (shared-memory butterfly);
  * ``n >= 1024`` -> one block of 1024 threads per row, ``n / 1024`` values per
    thread, so ``n`` must be 1024 * 2**k.

All grid shapes keep ``rows * n`` a multiple of 256, so the host wrapper's
pad/narrow path (``numel % 256 != 0``) never fires: that path allocates and
copies a padded buffer on every call, which would be measured as op time. The
unit test covers it separately.

``inplace=True`` transforms the caller's storage when no padding is needed
(``y.data_ptr() == x.data_ptr()``); ``inplace=False`` allocates the result,
which is part of what the op costs and is therefore inside the timed region.
"""

import math

import torch
import torch.nn.functional as F

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C  # noqa: F401  registers torch.ops._C
except ImportError:
    pass


def _fwht(x):
    """Natural-order Walsh-Hadamard transform of the last dim, O(n log n).

    Matches the kernel's operator (``x @ H^T / sqrt(n)``) without
    materializing H_n, so it also works for n = 2**15.
    """
    shape = x.shape
    n = shape[-1]
    h = 1
    while h < n:
        x = x.reshape(*shape[:-1], -1, 2 * h)
        a, b = x[..., :h], x[..., h:]
        x = torch.cat((a + b, a - b), dim=-1).reshape(shape)
        h *= 2
    return x / math.sqrt(n)


class Hadacore_transform_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 1024)
        self.hidden_size = config.get("hidden_size", 4096)
        self.inplace = config.get("inplace", True)
        self.seed = config.get("seed", 42)

        if self.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("hadacore_transform only supports fp16/bf16")
        n = self.hidden_size
        if n < 1 or (n & (n - 1)) or n > (1 << 15):
            raise ValueError(
                f"hidden_size must be a power of two <= 2**15, got {n}")
        if self.num_tokens < 1:
            raise ValueError("num_tokens must be positive")

    def define_metrics(self, state):
        rows, dim = self.num_tokens, self.hidden_size
        es = 2  # bf16 / fp16
        # Keep every case-identifying field inside the three fixed CSV columns
        # (Op / dtype / Shape): the baseline schema is frozen and get_row_key()
        # matches on exactly those fields.
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary(
            "Shape", f"({rows} {dim}) inplace={int(self.inplace)}")

        numel = rows * dim
        state.add_element_count(numel)
        state.add_global_memory_reads(numel * es)
        state.add_global_memory_writes(numel * es)

    def _make_inputs(self, dev, rows, seed=42):
        torch.manual_seed(seed)
        return torch.randn(rows, self.hidden_size, dtype=self.dtype,
                           device=dev)

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            x = self._make_inputs(f"cuda:{dev_id}", self.num_tokens, self.seed)
        return self.make_launcher(
            dev_id, torch.ops._C.hadacore_transform, x, self.inplace)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = self.num_tokens
        # The reference runs in fp64 on the host side, so cap the element count.
        self.num_tokens = max(1, min(saved, (1 << 20) // self.hidden_size))
        try:
            x = self._make_inputs(dev, self.num_tokens, self.seed)
            pristine = x.clone()
            y = torch.ops._C.hadacore_transform(x, self.inplace)
            torch.cuda.synchronize(dev)

            ref = _fwht(pristine.double()).to(self.dtype)
            # One bf16/fp16 ulp of slack: the kernel accumulates in fp32 while
            # the reference uses fp64.
            tol = (2.0 ** -7) if self.dtype == torch.bfloat16 else (2.0 ** -10)
            passed = (y.shape == pristine.shape
                      and torch.isclose(y.float(), ref.float(), rtol=tol,
                                        atol=tol).all().item())
            if self.inplace:
                # No padding needed for these shapes, so the transform must be
                # applied to the caller's storage.
                passed = passed and y.data_ptr() == x.data_ptr()
            else:
                passed = passed and torch.equal(x, pristine)

            diff = 1.0 - F.cosine_similarity(
                y.flatten().double().unsqueeze(0),
                ref.flatten().double().unsqueeze(0)).item()
            return passed, diff
        finally:
            self.num_tokens = saved
