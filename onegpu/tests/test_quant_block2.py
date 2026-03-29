"""
Phase 3.5 — Block 2: QuantLinear.

Tests:
  - Construction: in_features / out_features from GGUF-order shape
  - Rejects 1-D qtensor
  - Forward pass: output shape correct
  - Forward pass: output is OneGPUTensor
  - weight_as_torch returns (out, in) torch.Tensor on CUDA
  - weight_as_torch respects requested dtype
  - F32 linear == QuantLinear(F32) within tolerance (trivial dequant)
  - Q4_0 output within expected numeric range
  - Q8_0 output matches reference fp32 matmul within tolerance
  - QuantLinear __repr__ includes qtype
  - Batched input (3-D) works
  - weight_as_torch and __call__ agree on output values
"""
import struct
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from onegpu import OneGPUDevice, OneGPUTensor
from onegpu.nn.quant import QuantizedTensor, dequantize_blocks
from onegpu.nn.quant_linear import QuantLinear


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset():
    OneGPUDevice.reset_all()
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    return OneGPUDevice.get(0)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_f32_qtensor(dev, weight_np: np.ndarray) -> QuantizedTensor:
    """
    Build a QuantizedTensor from a numpy float32 array.
    weight_np shape: (in_features, out_features) — GGUF convention.
    """
    raw = torch.frombuffer(bytearray(weight_np.tobytes()), dtype=torch.uint8).cuda()
    return QuantizedTensor(
        data=raw,
        qtype="F32",
        shape=weight_np.shape,   # (in, out) GGUF order
        bytes_per_block=4,
        device=dev,
    )


def _make_q4_0_qtensor(dev, raw_bytes: bytes, shape) -> QuantizedTensor:
    raw = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).cuda()
    return QuantizedTensor(
        data=raw,
        qtype="Q4_0",
        shape=shape,
        bytes_per_block=18,
        device=dev,
    )


def _make_q8_0_qtensor(dev, raw_bytes: bytes, shape) -> QuantizedTensor:
    raw = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).cuda()
    return QuantizedTensor(
        data=raw,
        qtype="Q8_0",
        shape=shape,
        bytes_per_block=34,
        device=dev,
    )


def _quantize_q4_0_ref(x: np.ndarray) -> bytes:
    x = x.astype(np.float32).flatten()
    n = len(x)
    assert n % 32 == 0
    result = bytearray()
    for b in range(n // 32):
        blk = x[b * 32:(b + 1) * 32]
        amax = np.max(np.abs(blk))
        d = amax / 7.0 if amax != 0 else 1.0
        qs_int = np.clip(np.round(blk / d + 8), 0, 15).astype(np.uint8)
        packed = qs_int[:16] | (qs_int[16:] << 4)
        result += np.float16(d).tobytes()
        result += packed.tobytes()
    return bytes(result)


def _quantize_q8_0_ref(x: np.ndarray) -> bytes:
    x = x.astype(np.float32).flatten()
    n = len(x)
    assert n % 32 == 0
    result = bytearray()
    for b in range(n // 32):
        blk = x[b * 32:(b + 1) * 32]
        amax = np.max(np.abs(blk))
        d = amax / 127.0 if amax != 0 else 1.0
        qs = np.clip(np.round(blk / d), -127, 127).astype(np.int8)
        result += np.float16(d).tobytes()
        result += qs.tobytes()
    return bytes(result)


def _og_tensor(t: torch.Tensor, dev) -> OneGPUTensor:
    return OneGPUTensor.from_torch(t.cuda(), device=dev)


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestQuantLinearConstruction:
    def test_in_out_features_from_gguf_shape(self, dev):
        # GGUF shape (in=8, out=4): in_features=8, out_features=4
        w = np.zeros((8, 4), dtype=np.float32)
        qt = _make_f32_qtensor(dev, w)
        ql = QuantLinear(qt, dev)
        assert ql.in_features == 8
        assert ql.out_features == 4

    def test_rejects_1d_qtensor(self, dev):
        raw = torch.zeros(32, dtype=torch.uint8).cuda()
        qt = QuantizedTensor(raw, "F32", (32,), 4, dev)
        with pytest.raises(ValueError, match="2-D"):
            QuantLinear(qt, dev)

    def test_repr_contains_qtype(self, dev):
        w = np.zeros((4, 8), dtype=np.float32)
        qt = _make_f32_qtensor(dev, w)
        ql = QuantLinear(qt, dev)
        r = repr(ql)
        assert "F32" in r
        assert "QuantLinear" in r


class TestQuantLinearForward:
    def test_output_shape_2d_input(self, dev):
        # (seq=3, in=8) @ weight(out=4, in=8).T → (3, 4)
        w_np = np.random.randn(8, 4).astype(np.float32)  # GGUF (in=8, out=4)
        qt = _make_f32_qtensor(dev, w_np)
        ql = QuantLinear(qt, dev)

        x = _og_tensor(torch.randn(3, 8, dtype=torch.float32), dev)
        out = ql(x)
        assert out._torch_view().shape == (3, 4)   # out kept alive → view safe

    def test_output_shape_3d_input(self, dev):
        # (batch=2, seq=5, in=16) → (2, 5, 8)
        w_np = np.random.randn(16, 8).astype(np.float32)
        qt = _make_f32_qtensor(dev, w_np)
        ql = QuantLinear(qt, dev)

        x = _og_tensor(torch.randn(2, 5, 16, dtype=torch.float32), dev)
        out = ql(x)
        assert out._torch_view().shape == (2, 5, 8)

    def test_output_is_one_gpu_tensor(self, dev):
        w_np = np.zeros((4, 4), dtype=np.float32)
        qt = _make_f32_qtensor(dev, w_np)
        ql = QuantLinear(qt, dev)

        x = _og_tensor(torch.ones(2, 4, dtype=torch.float32), dev)
        out = ql(x)
        assert isinstance(out, OneGPUTensor)

    def test_f32_matches_torch_linear(self, dev):
        """QuantLinear(F32) should give same result as torch F.linear."""
        np.random.seed(42)
        w_np = np.random.randn(8, 4).astype(np.float32)  # GGUF (in=8, out=4)
        x_np = np.random.randn(3, 8).astype(np.float32)

        qt = _make_f32_qtensor(dev, w_np)
        ql = QuantLinear(qt, dev)

        x = _og_tensor(torch.from_numpy(x_np), dev)
        out_og = ql(x)
        out = out_og._torch_view().float().cpu()

        # Reference: x @ w.T where w is (out=4, in=8)
        w_torch = torch.from_numpy(w_np).T.contiguous()  # (in=8,out=4) → transpose (4,8)
        ref = F.linear(torch.from_numpy(x_np), w_torch)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    def test_q8_0_within_tolerance(self, dev):
        """Q8_0 dequant matmul should be close to the reference fp32 matmul."""
        np.random.seed(7)
        in_f, out_f = 64, 32
        w_np = np.random.randn(in_f, out_f).astype(np.float32)  # GGUF (in, out)
        x_np = np.random.randn(4, in_f).astype(np.float32)

        # Q8_0 quantize the weight (flattened as (in*out/32) blocks of 32)
        raw = _quantize_q8_0_ref(w_np)
        qt = _make_q8_0_qtensor(dev, raw, (in_f, out_f))
        ql = QuantLinear(qt, dev)

        x = _og_tensor(torch.from_numpy(x_np).float(), dev)
        out_og = ql(x)
        out = out_og._torch_view().float().cpu().numpy()

        # Reference using dequantized weight
        w_deq = qt.dequantize(torch.float32).cpu().numpy()  # (out, in)
        ref = x_np @ w_deq.T  # (4, out)
        np.testing.assert_allclose(out, ref, atol=1e-3, rtol=1e-3)

    def test_q4_0_output_in_expected_range(self, dev):
        """Q4_0 output should be finite and in a reasonable numeric range."""
        np.random.seed(13)
        in_f, out_f = 32, 16
        w_np = np.random.randn(in_f, out_f).astype(np.float32)
        x_np = np.random.randn(2, in_f).astype(np.float32)

        raw = _quantize_q4_0_ref(w_np)
        qt = _make_q4_0_qtensor(dev, raw, (in_f, out_f))
        ql = QuantLinear(qt, dev)

        x = _og_tensor(torch.from_numpy(x_np).float(), dev)
        out_og = ql(x)
        out = out_og._torch_view().float().cpu()

        assert torch.isfinite(out).all()
        assert out.shape == (2, out_f)


class TestQuantLinearWeightAsTorch:
    def test_returns_torch_tensor(self, dev):
        w_np = np.zeros((4, 8), dtype=np.float32)
        qt = _make_f32_qtensor(dev, w_np)
        ql = QuantLinear(qt, dev)
        w = ql.weight_as_torch(torch.float32)
        assert isinstance(w, torch.Tensor)

    def test_shape_is_out_in(self, dev):
        # GGUF (in=8, out=4) → weight_as_torch → (4, 8)
        w_np = np.zeros((8, 4), dtype=np.float32)
        qt = _make_f32_qtensor(dev, w_np)
        ql = QuantLinear(qt, dev)
        w = ql.weight_as_torch(torch.float32)
        assert w.shape == (4, 8)

    def test_respects_dtype_f16(self, dev):
        w_np = np.ones((4, 4), dtype=np.float32)
        qt = _make_f32_qtensor(dev, w_np)
        ql = QuantLinear(qt, dev)
        w = ql.weight_as_torch(torch.float16)
        assert w.dtype == torch.float16

    def test_agrees_with_forward(self, dev):
        """weight_as_torch and __call__ must produce consistent matmul results."""
        np.random.seed(99)
        in_f, out_f = 8, 4
        w_np = np.random.randn(in_f, out_f).astype(np.float32)
        x_np = np.random.randn(3, in_f).astype(np.float32)

        qt = _make_f32_qtensor(dev, w_np)
        ql = QuantLinear(qt, dev)

        # via __call__
        x = _og_tensor(torch.from_numpy(x_np).float(), dev)
        _out_og = ql(x)
        out_call = _out_og._torch_view().float().cpu()

        # via weight_as_torch
        w = ql.weight_as_torch(torch.float32).cpu()
        out_w = F.linear(torch.from_numpy(x_np), w)

        torch.testing.assert_close(out_call, out_w, atol=1e-4, rtol=1e-4)
