# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner for torch.ops._C.ggml_dequantize.

Op signature:
  ggml_dequantize(W, type, m, n, dtype=None) -> Tensor
  W: quantized weight bytes; type: GGML quant type (e.g. 8 = Q8_0);
  m, n: dequantized shape; dtype: output dtype (fp16 default).

Q8_0 layout: blocks of 32 weights -> 2-byte fp16 scale + 32 int8 quants,
i.e. 34 bytes per 32 elements.
"""

import torch

from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib._C
except ImportError:
    pass

# GGML type -> (block_elements, block_bytes)
GGML_TYPE_INFO = {
    2: (32, 18),   # Q4_0: 32 elems, 2 + 16 bytes
    3: (32, 20),   # Q4_1: 32 elems, 2+2 + 16 bytes
    6: (32, 22),   # Q5_0: 32 elems, 2 + 4 + 20 bytes -> 22
    7: (32, 24),   # Q5_1: 32 elems, 2+2 + 4 + 20 bytes -> 24 (approx)
    8: (32, 34),   # Q8_0: 32 elems, 2 + 32 bytes
}


class Ggml_dequantize_runner(OpBenchmarkBase):
    def __init__(self, name, config):
        super().__init__(name, config)
        self.ggml_type = config.get("ggml_type", 8)
        self.rows = config.get("rows", 1024)
        self.cols = config.get("cols", 4096)
        if self.ggml_type not in GGML_TYPE_INFO:
            raise ValueError(f"unsupported ggml_type {self.ggml_type}")
        self.block_elems, self.block_bytes = GGML_TYPE_INFO[self.ggml_type]

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", self.config.get("dtype", str(self.dtype)))
        state.add_summary("Shape", f"({self.rows} {self.cols}) type={self.ggml_type}")
        es = 2 if self.dtype in (torch.float16, torch.bfloat16) else 4
        num_blocks = (self.rows * self.cols) // self.block_elems
        reads = num_blocks * self.block_bytes
        writes = self.rows * self.cols * es
        state.add_element_count(self.rows * self.cols)
        state.add_global_memory_reads(reads)
        state.add_global_memory_writes(writes)

    def _prepare(self, dev, seed=42):
        torch.manual_seed(seed)
        n_elems = self.rows * self.cols
        num_blocks = n_elems // self.block_elems
        if self.ggml_type == 8:
            # Q8_0: 2-byte fp16 scale + 32 int8 quants per block.
            # Build a *valid* weight so the dequantized output is finite:
            # random bytes would give NaN/Inf/0 scales.
            scales = (torch.randn(
                num_blocks, dtype=torch.float32, device=dev) * 0.05 + 0.1)
            scales = scales.clamp(1e-4, 1.0).to(torch.float16)
            quants = torch.randint(
                -127, 128, (num_blocks, 32),
                dtype=torch.int8, device=dev)
            W = torch.empty(
                num_blocks, 34, dtype=torch.uint8, device=dev)
            W[:, :2] = scales.view(torch.uint8).view(num_blocks, 2)
            W[:, 2:] = quants.view(torch.uint8)
            W = W.view(-1)
        else:
            W = torch.randint(
                0, 255, (num_blocks * self.block_bytes,),
                dtype=torch.uint8, device=dev)
        return W

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f"cuda:{dev_id}"
            W = self._prepare(dev)
        return self.make_launcher(
            dev_id, torch.ops._C.ggml_dequantize,
            W, self.ggml_type, self.rows, self.cols, self.dtype)

    def run_verification(self, dev_id):
        dev = f"cuda:{dev_id}"
        saved = (self.rows, self.cols)
        self.rows, self.cols = 64, 256
        try:
            W = self._prepare(dev)
            out = torch.ops._C.ggml_dequantize(
                W, self.ggml_type, self.rows, self.cols, self.dtype)
            torch.cuda.synchronize(dev)
            assert out.shape == (self.rows, self.cols), out.shape
            assert out.dtype == self.dtype, out.dtype
            assert torch.isfinite(out.float()).all(), "non-finite output"
            if self.ggml_type == 8:
                # Numeric check against the reference dequantization.
                # W.view(nb, 34)[:, :2].view(fp16) is already (nb, 1):
                # the dtype view merges the 2 uint8 lanes into 1 fp16.
                num_blocks = (self.rows * self.cols) // 32
                scales = W.view(num_blocks, 34)[:, :2].view(torch.float16)
                quants = W.view(num_blocks, 34)[:, 2:].view(torch.int8)
                ref = (quants.float() * scales.float()) \
                    .view(self.rows, self.cols).to(self.dtype)
                return self.check_diff(out, ref, threshold=0.9999)
            return True, 0.0
        finally:
            (self.rows, self.cols) = saved
