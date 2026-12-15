import torch
import pytest
import mcoplib.op as op

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="need CUDA")


class TestFusedSiluMulDqMaskFp8Quant:
    def setup_method(self):
        self.device = "cuda"
        self.default_dtype = torch.bfloat16

    def _make_valid_inputs(self, batch=2, seq_len=128, hidden_dim=64,
                          mask_dtype=torch.int32, input_dtype=torch.bfloat16):
        assert hidden_dim % 2 == 0
        input_tensor = torch.randn(
            batch, seq_len, hidden_dim,
            dtype=input_dtype, device=self.device
        )
        out_tensor = torch.zeros(
            batch, seq_len, hidden_dim // 2,
            dtype=input_dtype, device=self.device
        )
        mask = torch.full(
            (batch,), seq_len,
            dtype=mask_dtype, device=self.device
        )
        return out_tensor, input_tensor, mask

    def test_basic_int32_mask(self):
        out, inp, mask = self._make_valid_inputs(mask_dtype=torch.int32)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.shape == torch.Size([2, 128, 32])
        assert out.device.type == "cuda"

    def test_basic_int64_mask(self):
        out, inp, mask = self._make_valid_inputs(mask_dtype=torch.int64)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.shape == torch.Size([2, 128, 32])

    def test_input_not_contiguous(self):
        out, inp, mask = self._make_valid_inputs()
        inp = inp.transpose(1, 2)
        with pytest.raises(RuntimeError, match="contiguous"):
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_output_not_contiguous(self):
        out, inp, mask = self._make_valid_inputs()
        out = out.transpose(1, 2)
        with pytest.raises(RuntimeError, match="contiguous"):
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_mask_not_contiguous(self):
      """TORCH_CHECK: mask not contiguous"""
      out, inp, mask = self._make_valid_inputs()

      mask = mask.unsqueeze(0).expand(2, -1)  
      
      assert not mask.is_contiguous()  
    
      with pytest.raises(RuntimeError, match="contiguous"):
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
    
    def test_mask_unsupported_dtype_int16(self):
        out, inp, _ = self._make_valid_inputs()
        mask = torch.full((2,), 128, dtype=torch.int16, device=self.device)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_input_dtype_fp16(self):
        out, inp, mask = self._make_valid_inputs(input_dtype=torch.float16)
        out = torch.zeros(2, 128, 32, dtype=torch.float16, device=self.device)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.dtype == torch.float16

    def test_input_dtype_fp32(self):
        out, inp, mask = self._make_valid_inputs(input_dtype=torch.float32)
        out = torch.zeros(2, 128, 32, dtype=torch.float32, device=self.device)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.dtype == torch.float32
    
    def test_input_dtype_int8(self):
        inp = torch.randint(-128, 127, (2, 128, 64), dtype=torch.int8, device=self.device)
        out = torch.zeros(2, 128, 32, dtype=torch.int8, device=self.device)
        mask = torch.full((2,), 128, dtype=torch.int32, device=self.device)
        with pytest.raises(RuntimeError):
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_input_dtype_int64(self):
        inp = torch.randint(-1000, 1000, (2, 128, 64), dtype=torch.int64, device=self.device)
        out = torch.zeros(2, 128, 32, dtype=torch.int64, device=self.device)
        mask = torch.full((2,), 128, dtype=torch.int32, device=self.device)
        with pytest.raises(RuntimeError):
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_input_dtype_bool(self):
        inp = torch.randint(0, 2, (2, 128, 64), dtype=torch.bool, device=self.device)
        out = torch.zeros(2, 128, 32, dtype=torch.bool, device=self.device)
        mask = torch.full((2,), 128, dtype=torch.int32, device=self.device)
        with pytest.raises(RuntimeError):
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_minimal_shape(self):
        out, inp, mask = self._make_valid_inputs(batch=1, seq_len=1, hidden_dim=2)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.shape == torch.Size([1, 1, 1])

    def test_mask_zero(self):
        out, inp, mask = self._make_valid_inputs()
        mask.fill_(0)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_mask_partial_valid(self):
        out, inp, mask = self._make_valid_inputs(seq_len=128)
        mask[0] = 64
        mask[1] = 100
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.shape == torch.Size([2, 128, 32])
    def test_input_not_contiguous(self):
        """TORCH_CHECK(input.is_contiguous())"""
        out, inp, mask = self._make_valid_inputs()
        inp = inp.transpose(1, 2)  
        assert not inp.is_contiguous()
        with pytest.raises(RuntimeError, match=r"contiguous"):
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_output_not_contiguous(self):
        """TORCH_CHECK(out.is_contiguous())"""
        out, inp, mask = self._make_valid_inputs()
        out = out.transpose(1, 2)  
        assert not out.is_contiguous()
        with pytest.raises(RuntimeError, match=r"contiguous"):
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    def test_mask_not_contiguous(self):
        """TORCH_CHECK(mask.is_contiguous())"""
        out, inp, mask = self._make_valid_inputs()
        mask = mask.unsqueeze(0).expand(2, -1)  
        assert not mask.is_contiguous()
        with pytest.raises(RuntimeError, match=r"contiguous"):
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
            
    def test_hidden_size_minimal(self):
        
        out, inp, mask = self._make_valid_inputs(hidden_dim=2)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.shape == torch.Size([2, 128, 1])
            
    def test_num_tokens_divisible_by_mask_size(self):
       
       
        out, inp, mask = self._make_valid_inputs(batch=2, seq_len=128)
        mask = torch.full((2,), 128, dtype=torch.int32, device=self.device)
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.shape == torch.Size([2, 128, 32])
        assert out.device.type == "cuda"

    def test_out_shape_correct(self):
        
        out, inp, mask = self._make_valid_inputs(hidden_dim=64)
      
        assert out.shape[-1] == 32
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
        assert out.shape == torch.Size([2, 128, 32])
        assert out.device.type == "cuda"
        
    def test_hidden_size_various(self):
        
        for h in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]:
            out = torch.zeros(2, 128, h // 2, dtype=torch.bfloat16, device=self.device)
            inp = torch.randn(2, 128, h, dtype=torch.bfloat16, device=self.device)
            mask = torch.full((2,), 128, dtype=torch.int32, device=self.device)
            op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)
            assert out.shape == torch.Size([2, 128, h // 2]), f"hidden_size={h} failed"


LOW = [torch.float16, torch.bfloat16]


def packed_stride_bytes(hidden, dtype):
    size = torch.empty((), dtype=dtype).element_size()
    return ((hidden // 4 + 2 + 255) // 256) * 256 * size


def alloc_out(hidden, rows, dtype):
    elements = rows * packed_stride_bytes(hidden, dtype) // torch.empty((), dtype=dtype).element_size()
    storage = torch.empty(elements + 64, dtype=dtype, device="cuda")
    storage.view(torch.uint8).fill_(0x55)
    out = storage[: rows * (hidden // 2)].view(1, rows, hidden // 2)
    return storage, out


@pytest.mark.parametrize("dtype", LOW)
def test_regression_zero_active_row_stays_finite(dtype):
    hidden = 1024
    zeros_row = torch.zeros(hidden, dtype=dtype, device="cuda")
    mixed_row = torch.linspace(-4, 4, hidden, dtype=torch.float32).to(dtype).cuda()
    inp = torch.cat([zeros_row, mixed_row]).reshape(1, 2, hidden)
    mask = torch.tensor([2], dtype=torch.int32, device="cuda")

    storage, out = alloc_out(hidden, 2, dtype)
    op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    raw = out.detach().cpu().contiguous().view(torch.uint8).flatten()
    step, width = packed_stride_bytes(hidden, dtype), hidden // 2
    for row in range(2):
        start = row * step
        q = raw[start:start + width].view(torch.float8_e4m3fn).float()
        scale = float(raw[start + width:start + width + 4].view(torch.float32)[0])
        assert torch.isfinite(q).all(), f"row {row}: non-finite FP8 data"
        assert torch.isfinite(torch.tensor(scale)) and scale > 0, f"row {row}: bad scale {scale}"
        if row == 0:
            assert float((q * scale).abs().max()) == 0.0, "zero row must reconstruct exact 0"

    torch.testing.assert_close(inp, torch.cat([zeros_row, mixed_row]).reshape(1, 2, hidden),
                               rtol=0, atol=0)


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("hidden", [64, 128, 256])
def test_regression_small_out_buffer_is_rejected(dtype, hidden):
    inp = torch.linspace(-4, 4, hidden, dtype=torch.float32).to(dtype).cuda().reshape(1, 1, hidden)
    mask = torch.tensor([1], dtype=torch.int32, device="cuda")
    out = torch.empty(1, 1, hidden // 2, dtype=dtype, device="cuda")   # natural, too small

    assert out.numel() * out.element_size() < packed_stride_bytes(hidden, dtype)
    with pytest.raises(RuntimeError):
        op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("hidden", [1024, 1056])
def test_regression_packing_does_not_touch_outside_rows(dtype, hidden):
    rows = 2
    inp = torch.linspace(-4, 4, rows * hidden, dtype=torch.float32).to(dtype).cuda().reshape(1, rows, hidden)
    mask = torch.tensor([rows], dtype=torch.int32, device="cuda")
    storage, out = alloc_out(hidden, rows, dtype)

    op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    used = rows * (hidden // 2) * torch.empty((), dtype=dtype).element_size()
    assert (storage.view(torch.uint8)[used:] == 0x55).all(), "writes spilled past the logical output"


@pytest.mark.parametrize("dtype", LOW)
def test_regression_inputs_are_not_modified(dtype):
    hidden, rows = 1024, 2
    inp = torch.linspace(-4, 4, rows * hidden, dtype=torch.float32).to(dtype).cuda().reshape(1, rows, hidden)
    inp_ref = inp.clone()
    mask = torch.tensor([rows], dtype=torch.int32, device="cuda")
    mask_ref = mask.clone()

    storage, out = alloc_out(hidden, rows, dtype)
    op.fused_silu_mul_dq_mask_fp8_quant(out, inp, mask)

    torch.testing.assert_close(inp, inp_ref, rtol=0, atol=0)
    torch.testing.assert_close(mask, mask_ref, rtol=0, atol=0)



if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
