"""Compare the original baseline and production HiSparse on 16 logged-shape cases.

Run ``python unit_test/test_hisparse_performance.py`` for terminal output only.
The default is plan enabled, 5 warmups and 3 rounds of 30 samples per variant.
Optimized calls the public mcoplib Python wrapper.
Only the shared operator source is JIT compiled for baseline with MCOPLIB_HISPARSE_TEST_BASELINE.
The installed mcoplib extension must already contain the intended optimization.
Both versions execute the same Python wrapper, including its validation and setup.

Pytest runs correctness by default. Set MCOP_RUN_PERF_TESTS=1 to also print the
performance comparison. The log specifies shapes; all data values are synthetic.
Only the 16 logged-shape/miss combinations are collected and benchmarked.
"""
import argparse
from functools import lru_cache
import re
import tempfile
from contextlib import contextmanager
import gc
from statistics import median
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import NamedTuple
from types import FunctionType, SimpleNamespace

import pytest
import torch

import mcoplib.sgl_kernel as mcoplib_extension
from mcoplib.hisparse_spec import HiSparseSpecState, load_cache_to_device_buffer_spec_mla

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires C500 GPU')

REQUESTS, HOT, PAGE, SCRATCH = 31, 4096, 64, 4096
STEPS, TOP_K, ROW_BYTES = 4, 2048, 656
OCCURRENCES, POOL_ROWS, HOST_MAP_CAPACITY = 8192, 126208, 1048648
SEQ_LEN = HOT + OCCURRENCES + PAGE + 32
SHAPES = [(b, STEPS, TOP_K, ROW_BYTES) for b in (1, 2)]


class _SwapState(NamedTuple):
    device_buffer_tokens: torch.Tensor
    device_buffer_locs: torch.Tensor
    host_cache_locs: torch.Tensor
    host_cache: torch.Tensor
    device_buffer: torch.Tensor
    swap_state: HiSparseSpecState


@dataclass(frozen=True)
class Case:
    name: str
    batch: int
    misses: int = 784
    mode: str = 'mixed'
    padded: bool = False
    steps: int = STEPS
    top_k: int = TOP_K
    row_bytes: int = ROW_BYTES
    hot: int = HOT
    page: int = PAGE
    scratch: int = SCRATCH
    second_misses: int | None = None


CASES = [Case(f'b{b}_miss{n}', b, n) for b in (1, 2)
         for n in (0, 16, 64, 196, 784, 1564, 4096, 8192)]
COMPARISON_CASES = CASES
BASELINE_SOURCE = ROOT / 'op/sglang/jit_kernels/hisparse_spec.cu'


class Scenario:
    """All allocated tensors match the log, including 31 request slots.

    Only the selected slots 30 and 7 own physical locations. Unused slots have
    -1 locations; 31 complete hot+scratch regions cannot fit the logged pool.
    Independent randomized payloads and maps prevent request aliasing from
    hiding wrong gathers. Actual seq_len and miss distributions are synthetic.
    """
    def __init__(self, case):
        c = self.case = case
        assert (c.batch, c.steps, c.top_k, c.row_bytes) in SHAPES
        assert (c.hot, c.page, c.scratch) == (HOT, PAGE, SCRATCH)
        if c.second_misses is not None:
            assert c.batch == 2 and c.mode == 'mixed' and 0 <= c.second_misses <= OCCURRENCES
        generator = torch.Generator().manual_seed(20261203)
        self.reqs_cpu = torch.tensor([30, 7][:c.batch], dtype=torch.int64)
        self.active = c.batch - 1 if c.padded else c.batch
        self.inactive_slots = [rid for rid in range(REQUESTS) if rid not in self.reqs_cpu.tolist()]
        host = torch.empty((POOL_ROWS, ROW_BYTES), dtype=torch.uint8, pin_memory=True)
        host.copy_(torch.randint(0, 256, host.shape, dtype=torch.uint8, generator=generator))
        device = torch.full((POOL_ROWS, ROW_BYTES), 255, dtype=torch.uint8, device='cuda')
        tokens = torch.full((REQUESTS, HOT + PAGE), -1, dtype=torch.int32, device='cuda')
        locations = torch.full_like(tokens, -1)
        scratch = torch.full((REQUESTS, SCRATCH), -1, dtype=torch.int32, device='cuda')
        host_map = torch.full((REQUESTS, HOST_MAP_CAPACITY), -1, dtype=torch.int64, device='cuda')
        index = torch.full((REQUESTS, 2, 8192), -1, dtype=torch.int64, device='cuda')
        policy = torch.zeros((REQUESTS + 1, HOT), dtype=torch.int32, device='cuda')
        metadata = torch.full((REQUESTS + 1, 5 * OCCURRENCES), -1, dtype=torch.int32, device='cuda')
        metadata[0].zero_()
        self.maps_cpu = {}
        self.extra_tokens = torch.arange(SEQ_LEN - PAGE, SEQ_LEN, dtype=torch.int32)
        physical = torch.randperm(POOL_ROWS, generator=generator)
        source_rows = torch.randperm(POOL_ROWS, generator=generator)
        hot_tokens = torch.arange(HOT, dtype=torch.int64)
        hash_slots = (hot_tokens * 2654435761) & 8191
        physical_per_request = HOT + PAGE + SCRATCH
        for b, rid in enumerate(self.reqs_cpu.tolist()):
            rows = physical[b * physical_per_request:(b + 1) * physical_per_request]
            mapping = source_rows[b * SEQ_LEN:(b + 1) * SEQ_LEN].clone()
            self.maps_cpu[rid] = mapping
            host_map[rid, :SEQ_LEN] = mapping.cuda()
            tokens[rid, :HOT] = hot_tokens.int().cuda()
            tokens[rid, HOT:] = self.extra_tokens.cuda()
            locations[rid] = rows[:HOT + PAGE].int().cuda()
            scratch[rid] = rows[HOT + PAGE:].int().cuda()
            index[rid, 0, hash_slots.cuda()] = ((hot_tokens << 32) | hot_tokens).cuda()
            resident_tokens = torch.cat((hot_tokens, self.extra_tokens.long()))
            device[rows[:HOT + PAGE].cuda()] = host[mapping[resident_tokens]].cuda()
        self.state = _SwapState(tokens, locations, host_map, host, device,
                                HiSparseSpecState(index, policy, scratch, metadata))
        selected = torch.arange(TOP_K, dtype=torch.int32).repeat(c.batch, STEPS, 1)
        for b in range(c.batch):
            if c.mode == 'extra':
                selected[b] = self.extra_tokens[torch.arange(OCCURRENCES) % PAGE].view(STEPS, TOP_K)
            elif c.mode == 'shared':
                for step in range(STEPS):
                    selected[b, step, -c.misses:] = HOT + torch.arange(c.misses)
                    selected[b, step] = selected[b, step, torch.randperm(TOP_K, generator=generator)]
            else:
                misses = c.second_misses if b == 1 and c.second_misses is not None else c.misses
                positions = torch.randperm(OCCURRENCES, generator=generator)[:misses]
                selected[b].view(-1)[positions] = HOT + torch.arange(misses, dtype=torch.int32)
            if c.mode == 'invalid':
                rid = int(self.reqs_cpu[b])
                missing = SEQ_LEN - PAGE - 1
                self.maps_cpu[rid][missing] = -1
                host_map[rid, missing] = -1
                selected[b, :, :5] = torch.tensor([-1, -2, SEQ_LEN, HOST_MAP_CAPACITY, missing])
        self.tokens_cpu = selected
        self.out = torch.full(selected.shape, -7, dtype=torch.int32, device='cuda')
        self.plan_src = torch.full((c.batch, OCCURRENCES), -7, dtype=torch.int64, device='cuda')
        self.plan_dst = torch.full((c.batch, OCCURRENCES), -7, dtype=torch.int32, device='cuda')
        self.plan_count = torch.full((c.batch,), -7, dtype=torch.int32, device='cuda')
        self.kwargs = dict(top_k_tokens=selected.cuda(), device_buffer_tokens=tokens,
                           host_cache_locs=host_map, device_buffer_locs=locations,
                           host_cache=host, device_buffer=device, top_k_device_locs=self.out,
                           req_pool_indices=self.reqs_cpu.cuda(),
                           seq_lens=torch.full((c.batch * STEPS,), SEQ_LEN, dtype=torch.int32, device='cuda'),
                           state=self.state.swap_state,
                           num_real_reqs=torch.tensor([self.active], dtype=torch.int32, device='cuda'))
        self.mutable = [tokens, locations, device, index, policy, scratch, metadata,
                        self.out, self.plan_src, self.plan_dst, self.plan_count]
        self.initial = [tensor.clone() for tensor in self.mutable]
        initial_physical = torch.cat((locations.cpu()[self.reqs_cpu].flatten(),
                                      scratch.cpu()[self.reqs_cpu].flatten()))
        assert torch.unique(initial_physical).numel() == initial_physical.numel(), 'fixture physical addresses overlap'
        self.initial_physical_cpu = initial_physical
        self.validate_shapes()

    def validate_shapes(self):
        b = self.case.batch
        expected = dict(top_k_tokens=((b, 4, 2048), torch.int32),
                        device_buffer_tokens=((31, 4160), torch.int32),
                        host_cache_locs=((31, 1048648), torch.int64),
                        device_buffer_locs=((31, 4160), torch.int32),
                        host_cache=((126208, 656), torch.uint8), device_buffer=((126208, 656), torch.uint8),
                        top_k_device_locs=((b, 4, 2048), torch.int32),
                        req_pool_indices=((b,), torch.int64), seq_lens=((4*b,), torch.int32),
                        num_real_reqs=((1,), torch.int32))
        for name, (shape, dtype) in expected.items():
            tensor = self.kwargs[name]
            assert tuple(tensor.shape) == shape and tensor.dtype == dtype and tensor.is_contiguous(), name
        assert self.state.host_cache.is_pinned()
        for tensor, shape, dtype in zip(self.state.swap_state,
                ((31, 2, 8192), (32, 4096), (31, 4096), (32, 40960)),
                (torch.int64, torch.int32, torch.int32, torch.int32)):
            assert tuple(tensor.shape) == shape and tensor.dtype == dtype
        assert self.plan_src.shape == self.plan_dst.shape == (b, 8192)
        assert self.plan_count.shape == (b,)

    def reset(self):
        for tensor, initial in zip(self.mutable, self.initial):
            tensor.copy_(initial)

    def call(self, operator=None, record_plan=False):
        if operator is None:
            operator = load_cache_to_device_buffer_spec_mla
        if record_plan:
            plan = (self.plan_src, self.plan_dst, self.plan_count)
        else:
            plan = (None, None, None)
        operator(
            **self.kwargs,
            miss_src=plan[0], miss_dst=plan[1], miss_count=plan[2],
        )

    def expected_misses(self):
        resident = self.state.device_buffer_tokens.cpu()
        counts = []
        for b, rid in enumerate(self.reqs_cpu[:self.active].tolist()):
            known = set(resident[rid].tolist())
            needed = set(self.tokens_cpu[b].flatten().tolist())
            mapping = self.maps_cpu[rid]
            counts.append(sum(0 <= t < SEQ_LEN and t not in known and int(mapping[t]) >= 0 for t in needed))
        return counts

    def _check_physical(self, locations_cpu, scratch_cpu, phase):
        """Validate raw state downloads using only CPU indexing/sort/unique."""
        physical = torch.cat((locations_cpu[self.reqs_cpu].flatten(),
                              scratch_cpu[self.reqs_cpu].flatten()))
        unique, multiplicity = torch.unique(physical, return_counts=True)
        if unique.numel() != physical.numel():
            duplicates = unique[multiplicity > 1][:8].tolist()
            owners = {}
            for value in duplicates:
                positions = [(rid, region, position)
                             for rid in self.reqs_cpu.tolist()
                             for region, table in (('hot_extra', locations_cpu), ('scratch', scratch_cpu))
                             for position in torch.where(table[rid] == value)[0].tolist()]
                owners[value] = dict(count=len(positions), first_owners=positions[:8])
            raise AssertionError(dict(check='raw physical overlap', phase=phase,
                                      size=physical.numel(), cpu_unique=unique.numel(),
                                      initial_unique=torch.unique(self.initial_physical_cpu).numel(),
                                      duplicate_owners=owners))
        assert torch.all((physical >= 0) & (physical < POOL_ROWS)), (self.case.name, phase, 'physical bounds')
        assert torch.equal(torch.sort(physical).values, torch.sort(self.initial_physical_cpu).values), (
            self.case.name, phase, 'physical permutation')

    def _check_inactive_selected(self):
        """Padded request slots must retain their complete initial cache state."""
        slots = self.reqs_cpu[self.active:]
        if not slots.numel():
            return
        state = self.state
        # Index raw CPU downloads, so validation never launches CUDA indexing
        # kernels against metadata being checked. Row zero owns control fields.
        fields = (
            ('tokens', state.device_buffer_tokens, self.initial[0], 0),
            ('locations', state.device_buffer_locs, self.initial[1], 0),
            ('hash', state.swap_state.cache_index, self.initial[3], 0),
            ('policy', state.swap_state.cache_policy, self.initial[4], 1),
            ('scratch_locations', state.swap_state.scratch_locs, self.initial[5], 0),
            ('metadata', state.swap_state.scratch_state, self.initial[6], 1),
        )
        for name, actual_tensor, initial_tensor, offset in fields:
            actual, initial = actual_tensor.cpu(), initial_tensor.cpu()
            for rid in slots.tolist():
                assert torch.equal(actual[rid + offset], initial[rid + offset]), (
                    self.case.name, 'inactive state changed', name, rid)
            if name == 'policy':
                assert torch.equal(actual[0, slots], initial[0, slots]), (
                    self.case.name, 'inactive policy control changed', slots.tolist())
            elif name == 'metadata':
                for group in range(4):
                    columns = group * REQUESTS + slots
                    assert torch.equal(actual[0, columns], initial[0, columns]), (
                        self.case.name, 'inactive scratch control changed', group, slots.tolist())
        initial_locations = self.initial[1].cpu()
        initial_scratch = self.initial[5].cpu()
        actual_payload, initial_payload = state.device_buffer.cpu(), self.initial[2].cpu()
        for rid in slots.tolist():
            rows = torch.cat((initial_locations[rid], initial_scratch[rid])).long()
            assert torch.equal(actual_payload[rows], initial_payload[rows]), (
                self.case.name, 'inactive payload changed', rid)
        # Inactive output locations and exported plan counts are intentionally
        # zeroed; check() validates those separately instead of comparing -7.

    def check(self, expected_counts, record_plan=False):
        state, c = self.state, self.case
        out = self.out.cpu()
        counts = state.swap_state.scratch_state[0, :REQUESTS].cpu()
        resident = state.device_buffer_tokens.cpu().long()
        addresses = state.device_buffer_locs.cpu().long()
        scratch_addresses = state.swap_state.scratch_locs.cpu().long()
        # Check actual state before any validation-side CUDA advanced indexing.
        self._check_physical(addresses, scratch_addresses, 'before payload checks')
        self._check_inactive_selected()
        for b, rid in enumerate(self.reqs_cpu[:self.active].tolist()):
            selected = self.tokens_cpu[b].long()
            valid = (selected >= 0) & (selected < SEQ_LEN)
            safe = selected.clamp(0, SEQ_LEN - 1)
            valid &= self.maps_cpu[rid][safe] >= 0
            assert torch.all(out[b][~valid] == -1), (c.name, 'invalid output')
            locs = out[b][valid].long()
            assert torch.all((locs >= 0) & (locs < POOL_ROWS)), (c.name, 'output bounds')
            expected = state.host_cache[self.maps_cpu[rid][selected[valid]]]
            assert torch.equal(state.device_buffer[locs.cuda()].cpu(), expected), (c.name, 'output payload')
            assert int(counts[rid]) == expected_counts[b], (c.name, 'miss count', b, counts[rid], expected_counts[b])
            if record_plan:
                n = int(self.plan_count[b])
                assert n == expected_counts[b]
                src = self.plan_src[b, :n].cpu().long()
                dst = self.plan_dst[b, :n].cpu().long()
                assert torch.all((src >= 0) & (src < POOL_ROWS))
                assert torch.all((dst >= 0) & (dst < POOL_ROWS))
                assert torch.unique(src).numel() == n and torch.unique(dst).numel() == n
                assert torch.equal(state.device_buffer[dst.cuda()].cpu(), state.host_cache[src])
        if self.active < c.batch:
            assert torch.all(out[self.active:] == 0)
            if record_plan:
                assert torch.all(self.plan_count[self.active:] == 0)
        index = state.swap_state.cache_index.cpu()
        generation = state.swap_state.scratch_state[0, 3 * REQUESTS:4 * REQUESTS].cpu()
        for rid in self.reqs_cpu.tolist():
            valid = resident[rid] >= 0
            assert torch.all(resident[rid, valid] < SEQ_LEN)
            expected = state.host_cache[self.maps_cpu[rid][resident[rid, valid]]]
            assert torch.equal(state.device_buffer[addresses[rid, valid].cuda()].cpu(), expected), (c.name, 'resident', rid)
            # Match the production lookup contract: stale entries are ignored,
            # and a degraded hash may fall back to scanning resident tokens.
            degraded = bool(int(generation[rid]) & (1 << 31))
            entries = set(index[rid].flatten().tolist())
            for slot, token in enumerate(resident[rid, :HOT].tolist()):
                if token >= 0 and token != slot and not degraded:
                    assert ((slot << 32) | token) in entries, (c.name, 'hash coverage', rid, token)
        inactive = torch.tensor(self.inactive_slots, device='cuda')
        assert torch.all(state.device_buffer_tokens[inactive] == -1)
        assert torch.all(state.device_buffer_locs[inactive] == -1)
        assert torch.all(state.swap_state.scratch_locs[inactive] == -1)
        assert torch.all(state.swap_state.cache_index[inactive] == -1)
        assert torch.all(state.swap_state.cache_policy[inactive + 1] == 0)
        assert torch.equal(state.device_buffer_locs.cpu().long(), addresses), 'validation changed device_buffer_locs'
        assert torch.equal(state.swap_state.scratch_locs.cpu().long(), scratch_addresses), 'validation changed scratch_locs'


@contextmanager
def case_context(label):
    """Attach test coordinates to assertion, launch and asynchronous failures."""
    try:
        yield
    except AssertionError as exc:
        raise AssertionError(f'{label}: {exc}') from exc
    except Exception as exc:
        raise RuntimeError(f'{label}: {exc}') from exc

def correctness(suite, operators, cases=None, plans=(False, True), emit_rows=True):
    checks = 0
    stream = torch.cuda.Stream()
    for case in suite.CASES if cases is None else cases:
        scenario = suite.Scenario(case)
        for name, op in operators.items():
            for record_plan in plans:
                label = f'case={case.name} variant={name} plan={record_plan}'
                with case_context(f'{label} reset'):
                    scenario.reset()
                    torch.cuda.synchronize()
                for call_index in range(2):
                    with case_context(f'{label} call={call_index + 1}'):
                        expected = scenario.expected_misses()
                        with torch.cuda.stream(stream):
                            scenario.call(operator=op, record_plan=record_plan)
                        stream.synchronize()
                        scenario.check(expected, record_plan=record_plan)
                    checks += 1
        if emit_rows:
            print(f'CORRECT {case.name}: PASS', flush=True)
        del scenario
        gc.collect()
    return checks

def _events(samples):
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(samples)]
    for start, end in events:
        start.record()
        end.record()
    torch.cuda.synchronize()
    return events

def benchmark(suite, operators, cases=None, warmup=5, samples=20, rounds=3, plans=(False, True), emit_rows=True):
    rows = []
    names = list(operators)
    for case in suite.CASES if cases is None else cases:
        scenario = suite.Scenario(case)
        expected = scenario.expected_misses()
        for record_plan in plans:
            measures = {name: [] for name in names}
            for repeat in range(rounds):
                order = names if repeat % 2 == 0 else list(reversed(names))
                for name in order:
                    op = operators[name]
                    label = f'benchmark case={case.name} variant={name} plan={record_plan} round={repeat + 1}'
                    with case_context(label):
                        for i in range(warmup):
                            with case_context(f'warmup={i + 1}'):
                                scenario.reset()
                                scenario.call(operator=op, record_plan=record_plan)
                        torch.cuda.synchronize()
                        events = _events(samples)
                        counts = torch.empty((samples, suite.REQUESTS), dtype=torch.int32, device='cuda')
                        for i, (start, end) in enumerate(events):
                            with case_context(f'sample={i + 1}'):
                                scenario.reset()
                                # Restore traffic and CPU reset submission stay
                                # outside timing; every sample has real misses.
                                torch.cuda.synchronize()
                                start.record()
                                scenario.call(operator=op, record_plan=record_plan)
                                end.record()
                                end.synchronize()
                                counts[i].copy_(scenario.state.swap_state.scratch_state[0, :suite.REQUESTS])
                        for b, rid in enumerate(scenario.reqs_cpu[:scenario.active].tolist()):
                            assert torch.all(counts[:, rid].cpu() == expected[b]), ('sample count', rid)
                        scenario.check(expected, record_plan=record_plan)
                        measures[name].append(median(a.elapsed_time(b) * 1000 for a, b in events))
            timings = {name: median(values) for name, values in measures.items()}
            row = dict(case=case.name, shape=[case.batch, 4, 2048], row_bytes=656,
                       plan=record_plan, actual_misses_per_request=expected,
                       event_us=timings, rounds_event_us=measures)
            if 'baseline' in timings and 'optimized' in timings:
                row['speedup'] = timings['baseline'] / timings['optimized']
            elif 'before' in timings and 'after' in timings:
                row['speedup'] = timings['before'] / timings['after']
            rows.append(row)
            if emit_rows:
                print('BENCH ' + json.dumps(row), flush=True)
        del scenario
        gc.collect()
    return rows


def _baseline_toolchain():
    """Locate the C500 compiler used only for the macro-selected baseline."""
    candidates = [os.environ.get(key) for key in ('CUDA_HOME', 'CUDA_PATH', 'CUCC_PATH')]
    candidates.append(str(Path(os.environ.get('MACA_PATH') or '/opt/maca') / 'tools/cu-bridge'))
    candidates.append('/opt/maca/tools/cu-bridge')
    for candidate in candidates:
        if not candidate:
            continue
        bridge = Path(candidate).expanduser().resolve()
        if all((bridge / 'bin' / tool).is_file() for tool in ('gnu', 'nvcc')):
            os.environ['CUDA_HOME'] = os.environ['CUDA_PATH'] = str(bridge)
            from torch.utils import cpp_extension
            cpp_extension.CUDA_HOME = str(bridge)
            return cpp_extension
    raise RuntimeError('The baseline comparison requires the C500 cu-bridge toolchain')


@lru_cache(maxsize=1)
def load_baseline():
    """Compile the macro-selected baseline in its own namespace; production is imported."""
    source = BASELINE_SOURCE.read_text(encoding='utf-8')
    # Only HOT=4096 occurs in the logged comparison matrix.
    source = re.sub(r'    case (?!4096:)\d+:.*?      break;\n', '', source, flags=re.S)
    flags = ['-O3', '-DUSE_MACA', '--offload-arch=xcore1000',
             '-DMCOPLIB_HISPARSE_TEST_BASELINE=1']
    digest = hashlib.sha256((source + repr(flags)).encode()).hexdigest()[:12]
    extension_name = f'hisparse_standalone_network_original_{digest}'
    anchor = 'TORCH_LIBRARY_FRAGMENT(sgl_kernel,'
    if source.count(anchor) != 1 or 'case 4096:' not in source:
        raise RuntimeError('Unexpected baseline registration or HOT dispatch')
    source = source.replace(anchor, f'TORCH_LIBRARY_FRAGMENT({extension_name},', 1)
    source = source.replace('mcop_hisparse', extension_name + '_impl')
    build_root = Path(os.environ.get(
        'HISPARSE_STANDALONE_BUILD_DIR',
        str(Path(tempfile.gettempdir()) / 'mcoplib_hisparse_standalone')))
    build = build_root / extension_name
    build.mkdir(parents=True, exist_ok=True)
    unit = build / 'hisparse.cu'
    if not unit.exists() or unit.read_text(encoding='utf-8') != source:
        unit.write_text(source, encoding='utf-8')
    _baseline_toolchain().load(
        name=extension_name, sources=[str(unit)], build_directory=str(build),
        extra_cflags=['-O3'], extra_cuda_cflags=flags, is_python_module=False,
        verbose=os.environ.get('HISPARSE_STANDALONE_VERBOSE', '0') == '1',
    )
    return getattr(torch.ops, extension_name).hisparse_spec


def baseline_python_wrapper(operator):
    """Reuse the public wrapper's code with an isolated baseline dispatch.

    Do not monkeypatch torch.ops or the production wrapper's module globals.
    Both variants perform identical Python validation and argument preparation.
    """
    wrapper = load_cache_to_device_buffer_spec_mla
    torch_proxy = SimpleNamespace(**vars(torch))
    torch_proxy.ops = SimpleNamespace(sgl_kernel=SimpleNamespace(hisparse_spec=operator))
    namespace = dict(wrapper.__globals__, torch=torch_proxy)
    baseline = FunctionType(wrapper.__code__, namespace, wrapper.__name__,
                            wrapper.__defaults__, wrapper.__closure__)
    baseline.__kwdefaults__ = wrapper.__kwdefaults__
    return baseline


def load_comparison_operators():
    """Call the public Python wrapper; only baseline uses isolated dispatch."""
    try:
        torch.ops.sgl_kernel.hisparse_spec
    except AttributeError as exc:
        raise RuntimeError(
            'The installed mcoplib.sgl_kernel does not register hisparse_spec; '
            'install the intended mcoplib build before running this test'
        ) from exc
    return {'baseline': baseline_python_wrapper(load_baseline()),
            'optimized': load_cache_to_device_buffer_spec_mla}


def installed_backend_metadata():
    binary = Path(mcoplib_extension.__file__).resolve()
    return dict(backend='installed_mcoplib', module='mcoplib.sgl_kernel',
                operator='torch.ops.sgl_kernel.hisparse_spec',
                wrapper='mcoplib.hisparse_spec.load_cache_to_device_buffer_spec_mla',
                binary_path=str(binary), binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())


def print_comparison(rows):
    print('Times in microseconds (us); both variants use the Python wrapper; optimized = installed mcoplib; speedup = baseline / optimized; plan enabled.', flush=True)
    print(f'{"B":>2} {"S":>2} {"K":>5} {"row_bytes":>9} {"miss/request":>12} '
          f'{"baseline_us":>13} {"optimized_us":>13} {"speedup":>9}', flush=True)
    for row in rows:
        batch, steps, top_k = row['shape']
        print(f'{batch:>2} {steps:>2} {top_k:>5} {row["row_bytes"]:>9} '
              f'{row["actual_misses_per_request"][0]:>12} '
              f'{row["event_us"]["baseline"]:>13.3f} '
              f'{row["event_us"]["optimized"]:>13.3f} {row["speedup"]:>8.3f}x', flush=True)


@pytest.fixture(scope='module')
def operators():
    torch.set_num_threads(1)
    return load_comparison_operators()


@pytest.mark.parametrize('case', COMPARISON_CASES, ids=lambda case: case.name)
def test_logged_shape_correctness(operators, case):
    correctness(sys.modules[__name__], operators, cases=[case], plans=(True,))


@pytest.mark.skipif(os.getenv('MCOP_RUN_PERF_TESTS') != '1',
                    reason='set MCOP_RUN_PERF_TESTS=1 to run the performance comparison')
def test_logged_shape_performance(operators, capsys):
    with capsys.disabled():
        rows = benchmark(sys.modules[__name__], operators, cases=COMPARISON_CASES,
                         warmup=5, samples=30, rounds=3, plans=(True,), emit_rows=False)
        print_comparison(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=None,
                        help='optional JSON output path; default prints only to the terminal')
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()
    if args.samples < 1 or args.rounds < 1 or args.warmup < 0:
        parser.error('samples/rounds must be positive and warmup non-negative')
    if not torch.cuda.is_available():
        parser.error('requires a C500 GPU, installed mcoplib and the baseline cu-bridge toolchain')
    torch.set_num_threads(1)
    suite = sys.modules[__name__]
    variants = load_comparison_operators()
    report = dict(
        torch=torch.__version__, device=str(torch.cuda.get_device_properties(0)),
        samples=args.samples, rounds=args.rounds, warmup=args.warmup, plan=True,
        cases=[case.name for case in COMPARISON_CASES],
        sources={
            'baseline': dict(path=str(BASELINE_SOURCE),
                             sha256=hashlib.sha256(BASELINE_SOURCE.read_bytes()).hexdigest(),
                             define='MCOPLIB_HISPARSE_TEST_BASELINE=1'),
            'optimized': installed_backend_metadata(),
        },
        note='Exact logged shapes, synthetic values; both variants use the public Python wrapper code. Eager CUDA Event timing includes host submission gaps. '
             'Reset and synchronization precede timing. Median of round medians; speedup=baseline/optimized.',
    )
    report['correctness_calls'] = correctness(suite, variants, cases=COMPARISON_CASES,
                                             plans=(True,))
    report['performance'] = benchmark(suite, variants, cases=COMPARISON_CASES,
                                      warmup=args.warmup, samples=args.samples, rounds=args.rounds,
                                      plans=(True,), emit_rows=False)
    assert len(report['performance']) == 16
    print_comparison(report['performance'])
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('JSON: ' + str(args.output), flush=True)
    print('PASS: 16 plan-enabled comparison cases', flush=True)


if __name__ == '__main__':
    main()
