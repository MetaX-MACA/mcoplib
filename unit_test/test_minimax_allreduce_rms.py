# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.minimax_allreduce_rms (single-GPU mirror mode).

Op:
  minimax_allreduce_rms(input, norm_weight, workspace, rank, nranks, eps)
    -> Tensor
  Lamport one-shot allreduce + RMSNorm. The kernel only supports
  nranks in {2, 4, 8, 16}; on a single GPU we run nranks=2 with both
  rank slots aliasing one buffer (mirror mode). Since every rank holds
  identical data, the allreduce variance sum is NRanks * local and the
  kernel divides by NRanks, so the result equals plain RMSNorm over x.
  Multi-rank correctness is covered by test_minimax_allreduce_rms_multigpu.py.

Coverage: 10+ cases spanning MiniMax-M2 hidden sizes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

_ALIGN = 1 << 21  # 2 MiB


def _op():
    return torch.ops._C.minimax_allreduce_rms


def _make_workspace(num_tokens, nranks, device):
    """Single-process Lamport workspace (mirror mode).

    Mirror-mode protocol fix: give each rank pointer a distinct offset
    (r * num_tokens floats) inside one buffer, so the kernel's write loop
    (over all data_bufs[r]) fills every slot and its read loop (over
    data_bufs[rank]) hits the same slots instead of spinning forever on
    slots nobody writes.
    """
    comm_size = ((nranks * num_tokens * 4 + _ALIGN - 1) >> 21) << 21  # bytes
    lamport = torch.full(
        (3 * comm_size // 4,), -0.0, dtype=torch.float32, device=device)
    flag_buf = torch.zeros(3, dtype=torch.int32, device=device)
    layout_buf = torch.tensor([0, comm_size], dtype=torch.int64, device=device)
    # LamportComm reads data_bufs[r] = workspace[2*NRanks + r] and
    # clear_buf = workspace[2*NRanks + rank] -- i.e. GROUP 2. The distinct
    # per-rank pointers MUST live there (groups 0/1 are unused by the kernel).
    data_ptrs = [lamport.data_ptr() + r * num_tokens * 4 for r in range(nranks)]
    ptrs = ([lamport.data_ptr()] * nranks
            + [lamport.data_ptr()] * nranks
            + data_ptrs
            + [flag_buf.data_ptr(), layout_buf.data_ptr()])
    ws = torch.tensor(ptrs, dtype=torch.int64, device=device)
    # The workspace tensor only holds RAW pointers; the backing buffers
    # (lamport / flag_buf / layout_buf) must outlive the op call, or the
    # caching allocator can reuse their memory (e.g. for x.clone()/out) and
    # corrupt the Lamport counter -> kernel spins forever in update().
    ws._keepalive = (lamport, flag_buf, layout_buf)
    return ws


def _reference(x, weight, eps):
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms * weight.float()).to(x.dtype)


# (T, hidden) - MiniMax-M2 / typical LLM hidden sizes (multiples of 8 for
# the float4 vectorized path)
CASES = [
    (1, 3072),
    (8, 3072),
    (128, 3072),
    (1024, 3072),
    (4096, 3072),
    (128, 4096),
    (1024, 4096),
    (128, 5120),
    (1024, 6144),
    (128, 7168),
    (4096, 6144),
    (64, 8192),
]


@pytest.mark.parametrize("T,H", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_minimax_allreduce_rms_mirror_rank(T, H):
    device = "cuda"
    eps = 1e-6
    torch.manual_seed(42 + T + H)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device)
    w = torch.randn(H, dtype=torch.bfloat16, device=device)
    ws = _make_workspace(T, 2, device)

    out = _op()(x.clone(), w, ws, 0, 2, eps)
    torch.cuda.synchronize(device)

    ref = _reference(x, w, eps)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten().unsqueeze(0),
        ref.float().flatten().unsqueeze(0)).item()
    assert cos >= 0.9999, f"cos={cos}"
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_minimax_allreduce_rms_fp16():
    device = "cuda"
    T, H = 128, 3072
    torch.manual_seed(7)
    x = torch.randn(T, H, dtype=torch.float16, device=device)
    w = torch.randn(H, dtype=torch.float16, device=device)
    ws = _make_workspace(T, 2, device)
    out = _op()(x.clone(), w, ws, 0, 2, 1e-6)
    torch.cuda.synchronize(device)
    ref = _reference(x, w, 1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten().unsqueeze(0),
        ref.float().flatten().unsqueeze(0)).item()
    assert cos >= 0.9999, f"cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_minimax_allreduce_rms_input_untouched():
    device = "cuda"
    T, H = 64, 3072
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device)
    before = x.clone()
    w = torch.randn(H, dtype=torch.bfloat16, device=device)
    ws = _make_workspace(T, 2, device)
    _op()(x, w, ws, 0, 2, 1e-6)
    torch.cuda.synchronize(device)
    assert torch.equal(x, before), "input was mutated"
