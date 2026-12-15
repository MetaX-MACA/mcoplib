import torch
from mcoplib_mxbenchmark_op_wrapper import OpBenchmarkBase

try:
    import mcoplib.sgl_kernel
except ImportError:
    pass


class Kimi_k2_moe_fused_gate_runner(OpBenchmarkBase):
    # sglang kimi_k2_moe_fused_gate: Kimi-K2 MoE routing gate (384 experts).
    #   input  [num_rows, 384] fp32
    #   bias   [384] fp32
    # Per row: biased = sigmoid(input) + bias; select top-k experts by biased
    # (descending). output[k] = original sigmoid of the selected expert,
    # indices[k] = expert id. If renormalize, output /= sum(output), then (if
    # flag) *= routed_scaling_factor. Returns [output, indices] both [num_rows, k].
    def __init__(self, name, config):
        super().__init__(name, config)
        self.num_tokens = config.get("num_tokens", 128)
        self.num_experts = config.get("num_experts", 384)
        self.topk = config.get("topk", 8)
        self.renormalize = config.get("renormalize", True)
        self.routed_scaling_factor = config.get("routed_scaling_factor", 1.0)
        self.apply_routed_scaling_factor_on_output = config.get(
            "apply_routed_scaling_factor_on_output", True)

    def define_metrics(self, state):
        state.add_summary("Op", self.name)
        state.add_summary("dtype", "float32")
        state.add_summary("Shape", f"(T{self.num_tokens} E{self.num_experts} K{self.topk})")
        reads = self.num_tokens * self.num_experts * 4 + self.num_experts * 4
        writes = self.num_tokens * self.topk * 4 * 2  # output fp32 + indices int32
        state.add_global_memory_reads(int(reads))
        state.add_global_memory_writes(int(writes))
        state.add_element_count(self.num_tokens * self.num_experts)

    def _make_input(self, dev, num_tokens):
        torch.manual_seed(43)
        inp = torch.randn((num_tokens, self.num_experts), dtype=torch.float32, device=dev)
        bias = torch.randn((self.num_experts,), dtype=torch.float32, device=dev)
        return inp, bias

    def prepare_and_get_launcher(self, dev_id, tc_s):
        with torch.cuda.stream(tc_s):
            dev = f'cuda:{dev_id}'
            inp, bias = self._make_input(dev, self.num_tokens)
        return self.make_launcher(
            dev_id,
            torch.ops.sgl_kernel.kimi_k2_moe_fused_gate,
            inp, bias, self.topk, self.renormalize, self.routed_scaling_factor,
            self.apply_routed_scaling_factor_on_output,
        )

    def _reference(self, inp, bias):
        sigmoid = torch.sigmoid(inp.float().cpu())          # [num_rows, 384]
        biased = sigmoid + bias.float().cpu()               # [num_rows, 384]
        topk_indices = torch.topk(biased, self.topk, sorted=True).indices  # descending
        output = sigmoid.gather(1, topk_indices)            # [num_rows, topk]
        if self.renormalize:
            # sigmoid values are always > 0, so the kernel's sum > 0 guard holds.
            s = output.sum(-1, keepdim=True)
            output = output / s
            if self.apply_routed_scaling_factor_on_output:
                output = output * self.routed_scaling_factor
        return output, topk_indices

    def run_verification(self, dev_id):
        dev = f'cuda:{dev_id}'
        v_tokens = 8
        inp, bias = self._make_input(dev, v_tokens)
        output, indices = torch.ops.sgl_kernel.kimi_k2_moe_fused_gate(
            inp, bias, self.topk, self.renormalize, self.routed_scaling_factor,
            self.apply_routed_scaling_factor_on_output)
        torch.cuda.synchronize()

        ref_output, ref_indices = self._reference(inp, bias)

        idx_ok = torch.equal(indices.cpu(), ref_indices)
        out_ok, out_diff = self.check_diff(output.cpu().float(), ref_output.float(), threshold=0.9999)
        ok = idx_ok and out_ok
        diff = out_diff if ok else max(out_diff, 1.0)
        return ok, diff
