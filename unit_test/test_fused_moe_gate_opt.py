"""
Copyright (c) 2025 by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

Strict fused_moe_gate_opt contract tests. Run with unittest or pytest on MACA.
References run on CPU from the actual quantized inputs; benchmarks alone repeat
launches (10 warmups, 100 consecutive timed calls). No benchmark dependency.
"""

import importlib
import os
import sys
import unittest
from typing import NamedTuple, Optional

import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

DTYPES = (torch.float32, torch.float16, torch.bfloat16)
DTYPE_NAMES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
RTOL, ATOL = 3e-6, 2e-7
GUARD = 32
WEIGHT_CANARY, ID_CANARY = 12345.25, -314159


class GateCase(NamedTuple):
    batch: int
    experts: int
    topk: int = 8
    groups: int = 1
    top_groups: int = 1
    shared: Optional[int] = 0
    renormalize: bool = True
    dtype: torch.dtype = torch.float32
    scale: Optional[float] = 2.5
    pattern: str = "random"

    @property
    def output_topk(self):
        # E192/E204 shared1: runtime topk counts routed experts; append shared.
        append_shared = (self.shared == 1 and self.experts in (192, 204, 224)
                         and self.groups == 1 and self.top_groups == 1)
        return self.topk + int(append_shared)


def _stable_descending(values):
    # Columns start in increasing expert/group order, so stable ties prefer the
    # lower index. Never use topk's unspecified tie ordering in the reference.
    return torch.argsort(values, dim=-1, descending=True, stable=True)


def _cpu_scores(gating_output, correction_bias):
    logits = gating_output.detach().to(device="cpu", dtype=torch.float32)
    bias = correction_bias.detach().to(device="cpu", dtype=torch.float32)
    scores = logits.sigmoid()
    return scores, scores + bias.unsqueeze(0)


def _weights_for_ids(scores, routed_ids, shared, renormalize, scale):
    routed_weights = scores.gather(1, routed_ids.to(torch.int64))
    if shared:
        # Scale applies only to the final shared slot. The denominator excludes
        # that slot. In particular, zero/zero deliberately stays IEEE NaN.
        shared_weight = routed_weights.sum(dim=1, keepdim=True) / (1.0 if scale is None else scale)
        weights = torch.cat((routed_weights, shared_weight), dim=1)
    else:
        weights = routed_weights
    if renormalize:
        weights = weights / routed_weights.sum(dim=1, keepdim=True)
    return weights.to(torch.float32)


def biased_grouped_topk(
    hidden_states,
    gating_output,
    correction_bias,
    topk,
    renormalize,
    num_expert_group=1,
    topk_group=1,
    num_fused_shared_experts=0,
    routed_scaling_factor=None,
):
    """Independent CPU FP32 reference; shared IDs use E as a placeholder.

    A shared2 ID is random and is checked by range, never against this placeholder.
    Sigmoid and bias arithmetic occur after converting the actual input tensors
    to FP32, rather than comparing against unquantized source data.
    """
    assert hidden_states.shape[0] == gating_output.shape[0]
    scores, choice = _cpu_scores(gating_output, correction_bias)
    batch, experts = scores.shape
    grouped = choice.reshape(batch, num_expert_group, experts // num_expert_group)
    group_order = _stable_descending(grouped)
    group_scores = grouped.gather(-1, group_order[..., :2]).sum(dim=-1)
    chosen_groups = _stable_descending(group_scores)[:, :topk_group]
    mask = torch.zeros((batch, num_expert_group), dtype=torch.bool)
    mask.scatter_(1, chosen_groups, True)
    expert_mask = mask.unsqueeze(-1).expand_as(grouped).reshape(batch, experts)
    eligible = choice.masked_fill(~expert_mask, -float("inf"))
    # Sort eligible experts before masked experts even when a real key is -inf.
    # The second stable sort preserves the key/ID order within eligible experts.
    order = _stable_descending(eligible)
    eligible_order = torch.argsort(
        expert_mask.gather(1, order).to(torch.int32), dim=1, descending=True, stable=True
    )
    order = order.gather(1, eligible_order)
    shared = num_fused_shared_experts or 0
    append_shared = (shared == 1 and experts in (192, 204, 224)
                     and num_expert_group == 1 and topk_group == 1)
    routed_count = topk if append_shared else topk - int(shared > 0)
    routed_ids = order[:, :routed_count]
    weights = _weights_for_ids(scores, routed_ids, shared, renormalize, routed_scaling_factor)
    ids = routed_ids
    if shared:
        ids = torch.cat((ids, torch.full((batch, 1), experts, dtype=torch.int64)), dim=1)
    return weights, ids.to(torch.int32)


def _make_inputs(case, device="cuda", seed=42):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    batch, experts = case.batch, case.experts
    axis = torch.arange(experts, dtype=torch.float32)
    if case.pattern == "random":
        logits = torch.randn(batch, experts, generator=generator) * 2.0
        bias = torch.rand(experts, generator=generator) * 0.5 - 0.25
    elif case.pattern == "near_tie":
        # The bias perturbation survives input quantization but is much smaller
        # than a bf16 sigmoid ULP. This detects sigmoid/bias done in input dtype.
        logits = (0.85 + (axis - experts / 2) * 1e-3).repeat(batch, 1)
        bias = axis * 1e-3
    elif case.pattern == "exact_tie":
        logits, bias = torch.zeros(batch, experts), torch.zeros(experts)
    elif case.pattern == "group_tie":
        # All groups have identical top-two sums, with nonconstant expert keys.
        logits = torch.zeros(batch, experts)
        bias = (axis % (experts // case.groups)) * 0.03125
    elif case.pattern == "bias_dominates":
        logits = torch.linspace(-3.0, 3.0, experts).repeat(batch, 1)
        bias = torch.linspace(4.0, -4.0, experts)
    elif case.pattern == "padding":
        # Every real key is negative: zero-valued padding must never win.
        logits = torch.full((batch, experts), -20.0)
        bias = torch.full((experts,), -1.0)
    elif case.pattern == "huge":
        logits = torch.where(axis.to(torch.int64) % 2 == 0, 10000.0, -10000.0).repeat(batch, 1)
        bias = torch.zeros(experts)
    elif case.pattern == "zero_sum":
        logits, bias = torch.full((batch, experts), -10000.0), torch.zeros(experts)
    elif case.pattern == "inf_logits":
        logits = torch.where(axis.to(torch.int64) % 2 == 0, float("inf"), -float("inf")).repeat(batch, 1)
        bias = torch.zeros(experts)
    elif case.pattern in ("inf_bias", "neginf_bias"):
        logits = torch.linspace(-2.0, 2.0, experts).repeat(batch, 1)
        bias = torch.full((experts,), float("inf") if case.pattern == "inf_bias" else -float("inf"))
    elif case.pattern in ("nan_logits", "nan_bias"):
        logits = torch.linspace(-2.0, 2.0, experts).repeat(batch, 1)
        bias = torch.zeros(experts)
        if case.pattern == "nan_logits":
            logits[:, ::7] = float("nan")
        else:
            bias[::7] = float("nan")
    else:
        raise ValueError(case.pattern)
    return logits.to(device=device, dtype=case.dtype), bias.to(device=device, dtype=case.dtype)


def _allocate_outputs(case, device="cuda"):
    size = case.batch * case.output_topk
    weight_storage = torch.full((size + 2 * GUARD,), WEIGHT_CANARY, dtype=torch.float32, device=device)
    id_storage = torch.full((size + 2 * GUARD,), ID_CANARY, dtype=torch.int32, device=device)
    weights = weight_storage[GUARD:GUARD + size].view(case.batch, case.output_topk)
    ids = id_storage[GUARD:GUARD + size].view(case.batch, case.output_topk)
    weights.fill_(float("nan"))
    ids.fill_(-1)
    return weights, ids, weight_storage, id_storage


def _launch(case, logits, bias, weights, ids):
    return torch.ops.sgl_kernel.fused_moe_gate_opt(
        logits, bias, weights, ids, case.topk, case.renormalize,
        case.groups, case.top_groups, case.shared, case.scale,
    )


class TestGateReference(unittest.TestCase):
    """Small hand-computed checks keep the reference itself accountable."""

    def test_stable_group_top_two_sum(self):
        logits = torch.zeros(1, 8)
        # Group 0 wins by max (9.5), group 1 wins by top-two sum (11 > 10).
        bias = torch.tensor([9., 0., 0., 0., 5., 5., 0., 0.])
        weights, ids = biased_grouped_topk(logits, logits, bias, 2, False, 2, 1)
        self.assertEqual(ids.tolist(), [[4, 5]])
        self.assertEqual(weights.tolist(), [[0.5, 0.5]])

    def test_exact_group_and_expert_ties(self):
        logits, bias = torch.zeros(1, 8), torch.zeros(8)
        weights, ids = biased_grouped_topk(logits, logits, bias, 2, True, 2, 1)
        self.assertEqual(ids.tolist(), [[0, 1]])
        self.assertEqual(weights.tolist(), [[0.5, 0.5]])

    def test_shared_scaling_and_zero_sum(self):
        logits, bias = torch.zeros(1, 8), torch.zeros(8)
        for renormalize, expected in (
            (False, [[0.5, 0.5, 0.5, 0.375]]),
            (True, [[1.0 / 3, 1.0 / 3, 1.0 / 3, 0.25]]),
        ):
            weights, ids = biased_grouped_topk(logits, logits, bias, 4, renormalize, 1, 1, 2, 4.0)
            self.assertEqual(ids.tolist(), [[0, 1, 2, 8]])
            torch.testing.assert_close(weights, torch.tensor(expected), rtol=0, atol=0)
        logits.fill_(-10000)
        weights, _ = biased_grouped_topk(logits, logits, bias, 3, True, 1, 1, 2, 4.0)
        self.assertTrue(torch.isnan(weights).all().item())

    def test_e192_e204_eight_routed_plus_shared(self):
        for experts in (192, 204, 224):
            logits, bias = torch.zeros(1, experts), torch.zeros(experts)
            for renormalize in (False, True):
                with self.subTest(experts=experts, renormalize=renormalize):
                    weights, ids = biased_grouped_topk(
                        logits, logits, bias, 8, renormalize, 1, 1, 1, 4.0,
                    )
                    # Eight sigmoid(0)=0.5 routed weights sum to 4. The
                    # appended shared weight is 4/scale before normalization.
                    expected = [0.125] * 8 + [0.25] if renormalize else [0.5] * 8 + [1.0]
                    self.assertEqual(ids.tolist(), [list(range(8)) + [experts]])
                    torch.testing.assert_close(weights, torch.tensor([expected]), rtol=0, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA/MACA GPU")
class TestMoeGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        importlib.import_module("mcoplib.sgl_kernel")

    def _assert_close(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True)

    def _assert_canaries(self, weights_storage, ids_storage):
        for storage, sentinel in ((weights_storage, WEIGHT_CANARY), (ids_storage, ID_CANARY)):
            for guard in (storage[:GUARD], storage[-GUARD:]):
                self.assertTrue(torch.equal(guard.cpu(), torch.full_like(guard, sentinel, device="cpu")))

    def _assert_result(self, case, logits, bias, outputs):
        weights, ids, weight_storage, id_storage = outputs
        self._assert_canaries(weight_storage, id_storage)
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(tuple(weights.shape), (case.batch, case.output_topk))
        self.assertEqual(tuple(ids.shape), (case.batch, case.output_topk))
        actual_w, actual_ids = weights.cpu(), ids.cpu()
        shared = case.shared or 0
        routed_count = case.output_topk - int(shared > 0)
        routed_ids = actual_ids[:, :routed_count]
        self.assertTrue(((routed_ids >= 0) & (routed_ids < case.experts)).all().item())
        if shared:
            last = actual_ids[:, -1]
            self.assertTrue(((last >= case.experts) & (last < case.experts + shared)).all().item())
        if case.batch:
            sorted_ids = routed_ids.sort(dim=1).values
            self.assertTrue((sorted_ids[:, 1:] != sorted_ids[:, :-1]).all().item())
        scores, choice = _cpu_scores(logits, bias)
        undefined_nan_selection = case.pattern in ("nan_logits", "nan_bias")
        if undefined_nan_selection:
            # NaNs have no required selection order. Still require legal unique
            # IDs and weights paired with whichever experts actually won.
            expected_w = _weights_for_ids(scores, routed_ids, shared, case.renormalize, case.scale)
        else:
            expected_w, expected_ids = biased_grouped_topk(
                logits, logits, bias, case.topk, case.renormalize,
                case.groups, case.top_groups, shared, case.scale,
            )
            torch.testing.assert_close(routed_ids, expected_ids[:, :routed_count], rtol=0, atol=0)
            # Check key order and tie breaking, without independently sorting
            # IDs or weights (which would lose the ID/weight association).
            keys = choice.gather(1, routed_ids.to(torch.int64))
            ordered = (keys[:, :-1] > keys[:, 1:]) | (
                (keys[:, :-1] == keys[:, 1:]) & (routed_ids[:, :-1] < routed_ids[:, 1:])
            )
            self.assertTrue(ordered.all().item())
        self._assert_close(actual_w, expected_w)
        # Independently reconstruct weights from the returned IDs as well.
        paired_weights = _weights_for_ids(scores, routed_ids, shared, case.renormalize, case.scale)
        self._assert_close(actual_w, paired_weights)
        finite = torch.isfinite(expected_w) & torch.isfinite(actual_w)
        a, b = actual_w[finite].double(), expected_w[finite].double()
        if a.numel() and b.norm().item() > 0:
            self.assertGreater(a.norm().item(), 0)
            # Avoid cosine_similarity's default eps=1e-8, which distorts the
            # cosine of valid tiny unnormalized sigmoid weights.
            cosine = torch.dot(a, b) / (a.norm() * b.norm())
            self.assertGreaterEqual(cosine.item(), 0.99999)
        if case.pattern == "zero_sum":
            if case.renormalize:
                self.assertTrue(torch.isnan(actual_w).all().item(), "zero sigmoid sum must retain IEEE 0/0 NaNs")
            else:
                self.assertTrue((actual_w == 0).all().item())
        if case.batch and not undefined_nan_selection and case.pattern != "zero_sum":
            if case.renormalize:
                self._assert_close(actual_w[:, :routed_count].sum(1), torch.ones(case.batch))
                if shared:
                    self._assert_close(actual_w[:, -1], torch.full((case.batch,), 1.0 / (case.scale or 1.0)))
            elif shared:
                self._assert_close(
                    actual_w[:, -1], actual_w[:, :-1].sum(1) / (case.scale or 1.0)
                )

    def _run_case(self, case):
        logits, bias = _make_inputs(case)
        before_logits, before_bias = logits.clone(), bias.clone()
        outputs = _allocate_outputs(case)
        status = _launch(case, logits, bias, *outputs[:2])
        self.assertEqual(status, 0)
        torch.cuda.synchronize()
        self._assert_result(case, logits, bias, outputs)
        torch.testing.assert_close(logits, before_logits, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(bias, before_bias, rtol=0, atol=0, equal_nan=True)

    def _run_graph(self, case, benchmark=False):
        logits, bias = _make_inputs(case)
        outputs = _allocate_outputs(case)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _launch(case, logits, bias, *outputs[:2])
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _launch(case, logits, bias, *outputs[:2])
        # Mutate the same input buffers between replays to reject stale captured
        # results. shared2 intentionally has no deterministic random-ID oracle.
        for replay, pattern in enumerate(("random", "exact_tie", "bias_dominates")):
            changed = case._replace(pattern=pattern)
            new_logits, new_bias = _make_inputs(changed, seed=100 + replay)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                logits.copy_(new_logits)
                bias.copy_(new_bias)
                outputs[0].fill_(float("nan"))
                outputs[1].fill_(-1)
                graph.replay()
            stream.synchronize()
            self._assert_result(changed, logits, bias, outputs)
        if benchmark:
            with torch.cuda.stream(stream):
                elapsed_us = _time_launches(graph.replay)
            self._assert_result(changed, logits, bias, outputs)
            _print_performance(case, "graph", elapsed_us)

    def _run_nondefault_stream(self, case):
        logits, bias = _make_inputs(case)
        outputs = _allocate_outputs(case)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Writes before the operator and copies after it must all respect
            # this stream; validating only after a global sync can hide misuse.
            logits.neg_()
            bias.neg_()
            _launch(case, logits, bias, *outputs[:2])
            observed_w, observed_ids = outputs[0].clone(), outputs[1].clone()
            event = torch.cuda.Event()
            event.record()
        event.synchronize()
        self._assert_result(case, logits, bias, (observed_w, observed_ids, *outputs[2:]))

    def test_scale_changes_only_shared_slot(self):
        for shared, experts, groups, kg in ((0, 204, 1, 1), (1, 192, 1, 1), (1, 204, 1, 1),(1, 224, 1, 1),(0, 224, 1, 1),
                                            (1, 256, 8, 4), (2, 256, 8, 4)):
            for renormalize in (False, True):
                with self.subTest(shared=shared, renormalize=renormalize, experts=experts):
                    topk = 9 if shared and experts not in (192, 204, 224) else 8
                    base = GateCase(7, experts, topk, groups, kg, shared, renormalize)
                    logits, bias = _make_inputs(base)
                    results = []
                    for scale in (None, 0.5, 2.5, 8.0):
                        case = base._replace(scale=scale)
                        outputs = _allocate_outputs(case)
                        _launch(case, logits, bias, *outputs[:2])
                        torch.cuda.synchronize()
                        self._assert_result(case, logits, bias, outputs)
                        results.append((outputs[0].cpu(), outputs[1].cpu()))
                    routed_count = base.output_topk - int(shared > 0)
                    for weights, ids in results[1:]:
                        torch.testing.assert_close(ids[:, :routed_count], results[0][1][:, :routed_count], rtol=0, atol=0)
                        self._assert_close(weights[:, :routed_count], results[0][0][:, :routed_count])

    def test_current_device_guard(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two GPUs")
        case = GateCase(7, 204)
        initial = torch.cuda.current_device()
        target = (initial + 1) % torch.cuda.device_count()
        try:
            logits, bias = _make_inputs(case, device=f"cuda:{target}")
            outputs = _allocate_outputs(case, device=f"cuda:{target}")
            torch.cuda.set_device(initial)
            _launch(case, logits, bias, *outputs[:2])
            torch.cuda.synchronize(target)
            self.assertEqual(torch.cuda.current_device(), initial)
            self._assert_result(case, logits, bias, outputs)
        finally:
            torch.cuda.set_device(initial)

    def _run_invalid(self, mutation):
        case = GateCase(2, 192)
        logits, bias = _make_inputs(case)
        outputs = _allocate_outputs(case)
        weights, ids = outputs[:2]
        args = dict(logits=logits, bias=bias, weights=weights, ids=ids, topk=8,
                    renormalize=True, groups=1, top_groups=1, shared=0, scale=2.5)
        if mutation.startswith("cpu_"):
            name = mutation[4:]
            args[name] = args[name].cpu()
        elif mutation.startswith("other_device_"):
            if torch.cuda.device_count() < 2:
                self.skipTest("requires two GPUs")
            name = mutation[len("other_device_"):]
            other = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
            args[name] = args[name].cpu().to(f"cuda:{other}")
        elif mutation == "logits_rank0":
            args["logits"] = logits[0, 0]
        elif mutation == "logits_rank1":
            args["logits"] = logits[0]
        elif mutation == "logits_rank3":
            args["logits"] = logits.unsqueeze(0)
        elif mutation == "bias_rank0":
            args["bias"] = bias[0]
        elif mutation == "bias_rank2":
            args["bias"] = bias.unsqueeze(0)
        elif mutation == "bias_length":
            args["bias"] = bias[:-1]
        elif mutation == "logits_noncontiguous":
            args["logits"] = torch.empty(192, 2, device=logits.device).t()
        elif mutation == "bias_noncontiguous":
            args["bias"] = torch.empty(384, device=bias.device)[::2]
        elif mutation.endswith("_noncontiguous"):
            name = mutation.split("_")[0]
            args[name] = torch.empty((2, 16), dtype=args[name].dtype, device=logits.device)[:, ::2]
        elif mutation.startswith(("weights_", "ids_")):
            name, change = mutation.split("_", 1)
            tensor = args[name]
            if change == "rank1":
                args[name] = tensor.flatten()
            elif change == "rank3":
                args[name] = tensor.unsqueeze(0)
            elif change == "batch":
                args[name] = torch.empty((3, 8), dtype=tensor.dtype, device=tensor.device)
            elif change == "columns":
                args[name] = torch.empty((2, 9), dtype=tensor.dtype, device=tensor.device)
            else:
                args[name] = tensor.to(getattr(torch, change))
        elif mutation.startswith("dtype_"):
            dtype = getattr(torch, mutation[len("dtype_"):])
            args["logits"], args["bias"] = logits.to(dtype), bias.to(dtype)
        elif mutation == "bias_dtype_mismatch":
            args["bias"] = bias.to(torch.float16)
        elif mutation.startswith("topk_"):
            args["topk"] = int(mutation[len("topk_"):])
        elif mutation.startswith("groups_"):
            args["groups"] = int(mutation[len("groups_"):])
        elif mutation.startswith("topgroups_"):
            args["top_groups"] = int(mutation[len("topgroups_"):])
        elif mutation.startswith("shared_") and mutation != "shared_missing_output":
            args["shared"] = int(mutation[len("shared_"):])
            if args["shared"] > 0:
                args["topk"] = 9
                args["weights"] = torch.empty(2, 9, device=logits.device)
                args["ids"] = torch.empty(2, 9, dtype=torch.int32, device=logits.device)
        elif mutation.startswith("scale_"):
            # Validate scales even if no shared slot is requested.
            args["scale"] = float(mutation[len("scale_"):])
        elif mutation == "unsupported_experts":
            args["logits"] = torch.empty(2, 200, device=logits.device)
            args["bias"] = torch.empty(200, device=logits.device)
        elif mutation == "unsupported_group_tuple":
            args["logits"] = torch.empty(2, 256, device=logits.device)
            args["bias"] = torch.empty(256, device=logits.device)
            args["groups"], args["top_groups"] = 4, 2
        elif mutation.startswith("shared1_topk9_e"):
            # Match the host's topk+shared output shape so rejection must
            # reach unsupported dispatch, rather than the shape check.
            experts = int(mutation[len("shared1_topk9_e"):])
            args["logits"] = torch.zeros(2, experts, device=logits.device)
            args["bias"] = torch.zeros(experts, device=logits.device)
            args["shared"], args["topk"] = 1, 9
            outputs = _allocate_outputs(GateCase(2, experts, topk=9, shared=1))
            weights, ids = outputs[:2]
            args["weights"], args["ids"] = weights, ids
        elif mutation == "shared_missing_output":
            args["shared"] = 1
        elif mutation == "legacy_topk_dispatch_mismatch":
            # Legacy macro dispatch used to match E/G/KG/shared but ignore K.
            args["logits"] = torch.empty(2, 160, device=logits.device)
            args["bias"] = torch.empty(160, device=logits.device)
            args["topk"] = 16
            args["weights"] = torch.empty(2, 16, device=logits.device)
            args["ids"] = torch.empty(2, 16, dtype=torch.int32, device=logits.device)
        elif mutation == "empty_batch_still_validates":
            args["logits"] = logits[:0]
            args["weights"] = weights[:0]
            args["ids"] = ids[:0].to(torch.int64)
        elif mutation == "overlap_logits_weights":
            args["weights"] = logits.flatten()[:16].view(2, 8)
        elif mutation == "overlap_bias_weights":
            args["weights"] = bias[:16].view(2, 8)
        elif mutation == "overlap_logits_ids":
            args["ids"] = logits.view(torch.int32).flatten()[:16].view(2, 8)
        elif mutation == "overlap_outputs":
            args["ids"] = weights.view(torch.int32)
        else:
            raise ValueError(mutation)
        diagnostic = r"fused_moe_gate_opt|Invalid arguments with TOPK"
        if mutation.startswith("shared1_topk9_e"):
            diagnostic = r"Invalid arguments with TOPK = 9"
        if mutation.startswith("overlap_"):
            diagnostic += r"|unsupported operation:.*single memory location"
        with self.assertRaisesRegex(
            RuntimeError, diagnostic,
            msg=f"missing TORCH_CHECK for {mutation}",
        ):
            torch.ops.sgl_kernel.fused_moe_gate_opt(
                args["logits"], args["bias"], args["weights"], args["ids"],
                args["topk"], args["renormalize"], args["groups"], args["top_groups"], args["shared"], args["scale"],
            )
        # A host validation failure must not enqueue a kernel or touch outputs.
        torch.cuda.synchronize()
        self._assert_canaries(outputs[2], outputs[3])
        self.assertTrue(torch.isnan(weights).all().item())
        self.assertTrue((ids == -1).all().item())

    def test_invalid_shared_scales(self):
        for shared in (1, 2):
            for scale in (0.0, -1.0, float("nan"), float("inf"), -float("inf"), 1e-300, 1e300):
                with self.subTest(shared=shared, scale=scale):
                    case = GateCase(2, 256, 9, 8, 4, shared, scale=scale)
                    logits, bias = _make_inputs(case)
                    outputs = _allocate_outputs(case)
                    with self.assertRaisesRegex(RuntimeError, r"fused_moe_gate_opt"):
                        _launch(case, logits, bias, *outputs[:2])
                    torch.cuda.synchronize()
                    self._assert_canaries(outputs[2], outputs[3])
                    self.assertTrue(torch.isnan(outputs[0]).all().item())
                    self.assertTrue((outputs[1] == -1).all().item())


def _time_launches(call):
    for _ in range(10):
        call()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / 100


def _print_performance(case, mode, elapsed_us):
    element_size = torch.empty((), dtype=case.dtype).element_size()
    # Nominal algorithmic traffic: one full gate row and bias row per token,
    # plus FP32 weights and int32 IDs. Bias caching is intentionally not modeled.
    nominal_bytes = case.batch * (2 * case.experts * element_size + case.output_topk * 8)
    unique_bytes = (case.batch + 1) * case.experts * element_size + case.batch * case.output_topk * 8
    nominal_gbs = nominal_bytes / (elapsed_us * 1000.0) if elapsed_us > 0 else float("nan")
    print(
        f"fused_moe_gate_opt {mode}: {DTYPE_NAMES[case.dtype]} B={case.batch} E={case.experts} "
        f"K={case.topk} G={case.groups} KG={case.top_groups} shared={case.shared} "
        f"10warmup/100timed mean={elapsed_us:.3f}us nominal_bytes={nominal_bytes} "
        f"unique_bytes={unique_bytes} nominal_BW={nominal_gbs:.3f}GB/s",
        flush=True,
    )


def _case_method(case, runner="_run_case"):
    def test(self):
        getattr(self, runner)(case)
    return test


def _invalid_method(mutation):
    def test(self):
        self._run_invalid(mutation)
    return test


def _benchmark_method(case):
    def test(self):
        logits, bias = _make_inputs(case)
        outputs = _allocate_outputs(case)
        elapsed_us = _time_launches(lambda: _launch(case, logits, bias, *outputs[:2]))
        self._assert_result(case, logits, bias, outputs)
        _print_performance(case, "direct", elapsed_us)
        self._run_graph(case, benchmark=True)
    return test


def _register(name, method):
    if hasattr(TestMoeGate, name):
        raise AssertionError(f"duplicate test name: {name}")
    method.__name__ = name
    setattr(TestMoeGate, name, method)


def _label(case):
    return (
        f"{DTYPE_NAMES[case.dtype]}_b{case.batch}_e{case.experts}_k{case.topk}"
        f"_g{case.groups}_kg{case.top_groups}_s{case.shared}_r{int(case.renormalize)}_{case.pattern}"
    )


# 108 new-path cases, individually discoverable by unittest/pytest.
TYPICAL_CASES = []
for experts in (192, 204, 224):
    for dtype_index, dtype in enumerate(DTYPES):
        for batch_index, batch in enumerate((0, 1, 2, 7, 16, 33, 65, 257, 513)):
            for renormalize in (False, True):
                TYPICAL_CASES.append(GateCase(
                    batch, experts, shared=None if batch_index % 2 else 0,
                    renormalize=renormalize, dtype=dtype,
                    scale=(None, 0.5, 2.5)[(batch_index + dtype_index) % 3],
                ))

# Every existing supported tuple, including grouped shared0/shared1/shared2.
# Tuple order: E, G, KG, K, shared.
LEGACY_TUPLES = (
    (160, 1, 1, 8, 0), (256, 1, 1, 8, 0), (288, 1, 1, 8, 0),
    (320, 1, 1, 8, 0), (384, 1, 1, 8, 0), (448, 1, 1, 8, 0),
    (896, 1, 1, 16, 0), (256, 8, 4, 8, 0),
    (160, 1, 1, 9, 1), (256, 1, 1, 9, 1), (320, 1, 1, 9, 1),
    (384, 1, 1, 9, 1), (448, 1, 1, 9, 1), (256, 8, 4, 9, 1),
    (320, 1, 1, 9, 2), (384, 1, 1, 9, 2), (448, 1, 1, 9, 2), (256, 8, 4, 9, 2),
)
for config_index, (experts, groups, kg, topk, shared) in enumerate(LEGACY_TUPLES):
    for dtype_index, dtype in enumerate(DTYPES):
        for renormalize in (False, True):
            batch = (1, 2, 7, 16, 33, 65, 257, 513)[(config_index + dtype_index) % 8]
            TYPICAL_CASES.append(GateCase(
                batch, experts, topk, groups, kg, shared, renormalize, dtype,
                (None, 0.5, 1.0, 2.5, 8.0)[(config_index + dtype_index) % 5],
            ))
# E192/E204 shared1: eight routed IDs followed by the fixed shared ID E.
for experts in (192, 204, 224):
    for dtype_index, dtype in enumerate(DTYPES):
        for batch_index, batch in enumerate((0, 1, 2, 7, 16, 33, 65, 257, 513)):
            for renormalize in (False, True):
                TYPICAL_CASES.append(GateCase(
                    batch, experts, shared=1, renormalize=renormalize, dtype=dtype,
                    scale=(None, 0.5, 2.5)[(batch_index + dtype_index) % 3],
                ))
assert len(TYPICAL_CASES) >= 100
for case in TYPICAL_CASES:
    _register("test_typical_" + _label(case), _case_method(case))

# Keep the original GLM near-tie regressions and broaden them to all input types,
# both normalization modes, non-power-of-two padding, grouped selection, and K16.
EDGE_CASES = []
EDGE_TUPLES = (
    (160, 1, 1, 8, 0), (192, 1, 1, 8, 0), (204, 1, 1, 8, 0),
    (192, 1, 1, 8, 1), (204, 1, 1, 8, 1),
    (256, 1, 1, 8, 0), (256, 8, 4, 8, 0), (256, 8, 4, 9, 1),
    (256, 8, 4, 9, 2), (896, 1, 1, 16, 0),
)
for experts, groups, kg, topk, shared in EDGE_TUPLES:
    for dtype in DTYPES:
        for renormalize in (False, True):
            for pattern in ("exact_tie", "near_tie", "padding", "bias_dominates", "huge", "zero_sum"):
                EDGE_CASES.append(GateCase(2, experts, topk, groups, kg, shared, renormalize, dtype, 2.5, pattern))
for shared in (0, 1, 2):
    for dtype in DTYPES:
        for renormalize in (False, True):
            EDGE_CASES.append(GateCase(0, 256, 9 if shared else 8, 8, 4, shared, renormalize, dtype, None))
            EDGE_CASES.append(GateCase(7, 256, 9 if shared else 8, 8, 4, shared, renormalize, dtype, 2.5, "group_tie"))
            for pattern in ("inf_logits", "inf_bias", "nan_logits", "nan_bias"):
                EDGE_CASES.append(GateCase(2, 256, 9 if shared else 8, 8, 4, shared, renormalize, dtype, 2.5, pattern))
for experts in (192, 204, 896):
    for dtype in DTYPES:
        for renormalize in (False, True):
            for pattern in ("neginf_bias", "nan_logits", "nan_bias"):
                EDGE_CASES.append(GateCase(
                    2, experts, 16 if experts == 896 else 8,
                    renormalize=renormalize, dtype=dtype, pattern=pattern,
                ))
for experts in (192, 204, 224):
    for dtype in DTYPES:
        for renormalize in (False, True):
            for pattern in ("neginf_bias", "inf_logits", "inf_bias", "nan_logits", "nan_bias"):
                EDGE_CASES.append(GateCase(
                    2, experts, shared=1, renormalize=renormalize, dtype=dtype, pattern=pattern,
                ))
for case in EDGE_CASES:
    _register("test_edge_" + _label(case), _case_method(case))

GRAPH_CASES = []
for dtype in DTYPES:
    for renormalize in (False, True):
        GRAPH_CASES.extend((
            GateCase(33, 192, renormalize=renormalize, dtype=dtype, scale=None),
            GateCase(65, 204, renormalize=renormalize, dtype=dtype),
            GateCase(33, 192, shared=1, renormalize=renormalize, dtype=dtype, scale=None),
            GateCase(513, 204, shared=1, renormalize=renormalize, dtype=dtype),
            GateCase(7, 160, 9, 1, 1, 1, renormalize, dtype),
            GateCase(513, 256, 9, 8, 4, 2, renormalize, dtype),
        ))
for case in GRAPH_CASES:
    _register("test_graph_" + _label(case), _case_method(case, "_run_graph"))
for dtype in DTYPES:
    for case in (GateCase(65, 204, dtype=dtype), GateCase(513, 256, 9, 8, 4, 2, dtype=dtype),
                 GateCase(65, 192, shared=1, dtype=dtype), GateCase(513, 204, shared=1, dtype=dtype)):
        _register("test_stream_" + _label(case), _case_method(case, "_run_nondefault_stream"))

INVALID_CASES = (
    "cpu_logits", "cpu_bias", "cpu_weights", "cpu_ids",
    "other_device_bias", "other_device_weights", "other_device_ids",
    "logits_rank0", "logits_rank1", "logits_rank3", "bias_rank0", "bias_rank2",
    "logits_noncontiguous", "bias_noncontiguous", "weights_noncontiguous", "ids_noncontiguous",
    "weights_rank1", "weights_rank3",
    "ids_rank1", "ids_rank3",
    "weights_float16", "weights_bfloat16", "weights_float64",
    "ids_int64", "ids_int16", "ids_float32", "ids_bool",
    "dtype_float64", "dtype_int32", "dtype_bool", "bias_dtype_mismatch",
    "topk_-1", "topk_0", "topk_7", "topk_10", "topk_17",
    "groups_-1", "groups_0", "groups_5", "topgroups_-1", "topgroups_0", "topgroups_2",
    "shared_-1", "shared_3",
    "scale_0", "scale_-0.0", "scale_-1", "scale_nan", "scale_inf", "scale_-inf",
    "scale_5e-324", "scale_1e-39", "scale_1e-300", "scale_1e300",
    "unsupported_experts", "unsupported_group_tuple",
    "empty_batch_still_validates", "overlap_logits_weights", "overlap_bias_weights",
    "overlap_logits_ids", "overlap_outputs",
)
for index, mutation in enumerate(INVALID_CASES):
    _register(f"test_invalid_{index:02d}_{mutation.replace('-', 'minus').replace('.', '_')}", _invalid_method(mutation))

BENCHMARK_CASES = []
for dtype in DTYPES:
    BENCHMARK_CASES.extend((
        GateCase(1, 192, dtype=dtype), GateCase(257, 204, dtype=dtype),
        GateCase(1, 192, shared=1, dtype=dtype), GateCase(257, 204, shared=1, dtype=dtype),
        GateCase(513, 256, 9, 8, 4, 2, dtype=dtype), GateCase(33, 896, 16, dtype=dtype),
    ))
for case in BENCHMARK_CASES:
    _register("test_performance_" + _label(case), _benchmark_method(case))

if __name__ == "__main__":
    print(
        f"fused_moe_gate_opt: {len(TYPICAL_CASES)} typical dtype/shape cases, "
        f"{len(EDGE_CASES)} edge cases, {len(GRAPH_CASES)} graph cases, "
        f"{len(INVALID_CASES)} generated invalid-input cases, "
        f"{len(BENCHMARK_CASES)} direct+graph benchmarks"
    )
    unittest.main()
