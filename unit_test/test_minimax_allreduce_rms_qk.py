# SPDX-License-Identifier: Apache-2.0
"""Unit tests for torch.ops._C.minimax_allreduce_rms_qk (single-GPU mirror mode).

Op:
  minimax_allreduce_rms_qk(qkv, norm_weight_q, norm_weight_k, workspace,
                           q_size, kv_size, rank, nranks, eps)
    -> (q_out, k_out)
  Lamport one-shot allreduce + RMSNorm on the Q and K slices of a packed
  QKV tensor. The kernel only supports nranks in {2, 4, 8, 16}; on a
  single GPU we run nranks=2 with both rank slots aliasing one buffer
  (mirror mode), so the result equals plain RMSNorm on Q and K.
  Multi-rank correctness is covered by test_minimax_allreduce_rms_multigpu.py.

Coverage: 10+ cases spanning MiniMax-M2 QKV shapes.
"""

import pytest
import torch

import mcoplib._C  # noqa: F401

_ALIGN = 1 << 21  # 2 MiB


def _op():
    return torch.ops._C.minimax_allreduce_rms_qk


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
    # QK kernel indexes comm buffers in float4 units; each rank's slot is
    # tot_groups*2 float4 (Q at even, K at odd), tot_groups = ceil(T/4).
    tot_groups = (num_tokens + 3) // 4
    slot_bytes = tot_groups * 2 * 16
    data_ptrs = [lamport.data_ptr() + r * slot_bytes for r in range(nranks)]
    ptrs = ([lamport.data_ptr()] * nranks
            + [lamport.data_ptr()] * nranks
            + data_ptrs
            + [flag_buf.data_ptr(), layout_buf.data_ptr()])
    ws = torch.tensor(ptrs, dtype=torch.int64, device=device)
    # The workspace tensor only holds RAW pointers; the backing buffers
    # (lamport / flag_buf / layout_buf) must outlive the op call, or the
    # caching allocator can hand their memory to q_out/k_out and corrupt
    # the Lamport protocol mid-kernel.
    ws._keepalive = (lamport, flag_buf, layout_buf)
    return ws


def _reference(x, weight, eps):
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms * weight.float()).to(x.dtype)


# (T, q_size, kv_size) - MiniMax-M2 QKV slices.
# NOTE: the dispatch gate in dispatch_dtype<> only routes to the float4 QK
# kernel when q_size*nranks==6144 and kv_size*nranks==1024 (i.e. the M2
# shape q=3072/kv=512 at nranks=2); only that kernel computes K. Other
# shapes fall back to the scalar kernel which leaves k_out uninitialized,
# so all cases must use the M2 shape.
CASES = [
    (1, 3072, 512),
    (8, 3072, 512),
    (128, 3072, 512),
    (1024, 3072, 512),
    (4096, 3072, 512),
    (8192, 3072, 512),
    (3, 3072, 512),      # non-multiple-of-4 tokens (partial group)
    (129, 3072, 512),    # non-multiple-of-4 tokens
    (1025, 3072, 512),
]


@pytest.mark.parametrize("T,Q,KV", CASES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_minimax_allreduce_rms_qk_mirror_rank(T, Q, KV):
    device = "cuda"
    eps = 1e-6
    torch.manual_seed(42 + T + Q)
    qkv = torch.randn(
        T, Q + 2 * KV, dtype=torch.bfloat16, device=device)
    wq = torch.randn(Q, dtype=torch.bfloat16, device=device)
    wk = torch.randn(KV, dtype=torch.bfloat16, device=device)
    ws = _make_workspace(T, 2, device)

    q_out, k_out = _op()(qkv.clone(), wq, wk, ws, Q, KV, 0, 2, eps)
    torch.cuda.synchronize(device)

    q_ref = _reference(qkv[:, :Q], wq, eps)
    k_ref = _reference(qkv[:, Q:Q + KV], wk, eps)

    q_cos = torch.nn.functional.cosine_similarity(
        q_out.float().flatten().unsqueeze(0),
        q_ref.float().flatten().unsqueeze(0)).item()
    k_cos = torch.nn.functional.cosine_similarity(
        k_out.float().flatten().unsqueeze(0),
        k_ref.float().flatten().unsqueeze(0)).item()
    assert q_cos >= 0.9999, f"q cos={q_cos}"
    assert k_cos >= 0.9999, f"k cos={k_cos}"
    torch.testing.assert_close(q_out, q_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_out, k_ref, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_minimax_allreduce_rms_qk_shapes():
    device = "cuda"
    T, Q, KV = 32, 3072, 512
    qkv = torch.randn(T, Q + 2 * KV, dtype=torch.bfloat16, device=device)
    wq = torch.randn(Q, dtype=torch.bfloat16, device=device)
    wk = torch.randn(KV, dtype=torch.bfloat16, device=device)
    ws = _make_workspace(T, 2, device)
    q_out, k_out = _op()(qkv, wq, wk, ws, Q, KV, 0, 2, 1e-6)
    torch.cuda.synchronize(device)
    assert q_out.shape == (T, Q), q_out.shape
    assert k_out.shape == (T, KV), k_out.shape
    assert q_out.dtype == torch.bfloat16
    assert k_out.dtype == torch.bfloat16
