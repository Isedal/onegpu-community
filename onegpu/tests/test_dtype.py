"""
Phase 2 — Block 1: dtype support tests.

Covers float16 and bfloat16 across all ops, dtype promotion for mixed
inputs, and OneGPUTensor.to(dtype=...) casting.
"""
import pytest
import torch
from onegpu import OneGPUDevice, add, sub, mul, matmul, layernorm

# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset():
    OneGPUDevice.reset_all()
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    return OneGPUDevice.get(0)


# ── Helpers ───────────────────────────────────────────────────────────────────

FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# Tolerances: float16 ~3 sig figs, bfloat16 ~2 sig figs
ATOL = {
    torch.float32:  1e-5,
    torch.float16:  1e-2,
    torch.bfloat16: 1e-1,
}


def _close(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype) -> bool:
    return torch.allclose(a.float(), b.float(), atol=ATOL[dtype], rtol=1e-3)


# ── OneGPUTensor.to(dtype=...) ────────────────────────────────────────────────

class TestToDtype:
    def test_to_float16(self, dev):
        t = dev.tensor([1.0, 2.0, 3.0])
        t16 = t.to(dtype=torch.float16)
        assert t16.dtype == torch.float16
        assert _close(t16.cpu(), torch.tensor([1.0, 2.0, 3.0]), torch.float16)

    def test_to_bfloat16(self, dev):
        t = dev.tensor([1.0, 2.0, 3.0])
        tbf = t.to(dtype=torch.bfloat16)
        assert tbf.dtype == torch.bfloat16
        assert _close(tbf.cpu(), torch.tensor([1.0, 2.0, 3.0]), torch.bfloat16)

    def test_to_float32(self, dev):
        t = dev.tensor([1.0, 2.0, 3.0], dtype=torch.float16)
        t32 = t.to(dtype=torch.float32)
        assert t32.dtype == torch.float32
        assert torch.allclose(t32.cpu(), torch.tensor([1.0, 2.0, 3.0]), atol=1e-2)

    def test_to_same_dtype_returns_self(self, dev):
        t = dev.tensor([1.0, 2.0])
        result = t.to(dtype=torch.float32)
        assert result is t

    def test_to_dtype_new_allocation(self, dev):
        t = dev.tensor([1.0, 2.0])
        t16 = t.to(dtype=torch.float16)
        assert t16.handle != t.handle

    def test_to_dtype_nbytes_correct(self, dev):
        t = dev.tensor([1.0, 2.0, 3.0, 4.0])  # 4 × 4 = 16 bytes
        t16 = t.to(dtype=torch.float16)
        assert t16.nbytes == 8  # 4 × 2 bytes

    def test_to_device_still_works(self, dev):
        t = dev.tensor([1.0, 2.0])
        result = t.to(device_id=0)  # same device → returns self
        assert result is t

    def test_to_dtype_and_device(self, dev):
        t = dev.tensor([1.0, 2.0])
        result = t.to(device_id=0, dtype=torch.float16)
        assert result.dtype == torch.float16
        assert result.device_id == 0


# ── add ───────────────────────────────────────────────────────────────────────

class TestAddDtype:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_add_same_dtype(self, dev, dtype):
        a = dev.tensor([1.0, 2.0, 3.0], dtype=dtype)
        b = dev.tensor([4.0, 5.0, 6.0], dtype=dtype)
        c = add(a, b)
        assert c.dtype == dtype
        assert _close(c.cpu(), torch.tensor([5.0, 7.0, 9.0]), dtype)

    def test_add_float16_float32_promotes(self, dev):
        a = dev.tensor([1.0, 2.0], dtype=torch.float16)
        b = dev.tensor([3.0, 4.0], dtype=torch.float32)
        c = add(a, b)
        assert c.dtype == torch.float32
        assert torch.allclose(c.cpu(), torch.tensor([4.0, 6.0]), atol=1e-3)

    def test_add_bfloat16_float32_promotes(self, dev):
        a = dev.tensor([1.0, 2.0], dtype=torch.bfloat16)
        b = dev.tensor([3.0, 4.0], dtype=torch.float32)
        c = add(a, b)
        assert c.dtype == torch.float32

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_add_output_owned(self, dev, dtype):
        a = dev.tensor([1.0, 2.0], dtype=dtype)
        b = dev.tensor([3.0, 4.0], dtype=dtype)
        c = add(a, b)
        assert dev.allocator.owns_handle(c.handle)


# ── sub ───────────────────────────────────────────────────────────────────────

class TestSubDtype:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_sub_same_dtype(self, dev, dtype):
        a = dev.tensor([5.0, 7.0, 9.0], dtype=dtype)
        b = dev.tensor([1.0, 2.0, 3.0], dtype=dtype)
        c = sub(a, b)
        assert c.dtype == dtype
        assert _close(c.cpu(), torch.tensor([4.0, 5.0, 6.0]), dtype)

    def test_sub_mixed_promotes(self, dev):
        a = dev.tensor([5.0, 7.0], dtype=torch.float16)
        b = dev.tensor([1.0, 2.0], dtype=torch.float32)
        c = sub(a, b)
        assert c.dtype == torch.float32


# ── mul ───────────────────────────────────────────────────────────────────────

class TestMulDtype:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_mul_same_dtype(self, dev, dtype):
        a = dev.tensor([2.0, 3.0, 4.0], dtype=dtype)
        b = dev.tensor([2.0, 2.0, 2.0], dtype=dtype)
        c = mul(a, b)
        assert c.dtype == dtype
        assert _close(c.cpu(), torch.tensor([4.0, 6.0, 8.0]), dtype)

    def test_mul_mixed_promotes(self, dev):
        a = dev.tensor([2.0, 3.0], dtype=torch.float16)
        b = dev.tensor([2.0, 2.0], dtype=torch.float32)
        c = mul(a, b)
        assert c.dtype == torch.float32


# ── matmul ────────────────────────────────────────────────────────────────────

class TestMatmulDtype:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_matmul_2d_same_dtype(self, dev, dtype):
        a = dev.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
        b = dev.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)
        c = matmul(a, b)
        assert c.dtype == dtype
        assert _close(c.cpu(), torch.tensor([[1.0, 2.0], [3.0, 4.0]]), dtype)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_matmul_mv_same_dtype(self, dev, dtype):
        a = dev.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)
        b = dev.tensor([3.0, 4.0], dtype=dtype)
        c = matmul(a, b)
        assert c.dtype == dtype
        assert _close(c.cpu(), torch.tensor([3.0, 4.0]), dtype)

    def test_matmul_mixed_promotes(self, dev):
        a = dev.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16)
        b = dev.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
        c = matmul(a, b)
        assert c.dtype == torch.float32

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_matmul_output_owned(self, dev, dtype):
        a = dev.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
        b = dev.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)
        c = matmul(a, b)
        assert dev.allocator.owns_handle(c.handle)


# ── layernorm ─────────────────────────────────────────────────────────────────

class TestLayernormDtype:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_layernorm_same_dtype(self, dev, dtype):
        x = dev.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dtype)
        out = layernorm(x, normalized_shape=(3,))
        assert out.dtype == dtype
        ref = torch.nn.functional.layer_norm(
            x.cpu().float(), (3,)
        ).to(dtype).float()
        assert _close(out.cpu(), ref, dtype)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_layernorm_with_weight_bias_dtype(self, dev, dtype):
        x = dev.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
        w = dev.tensor([1.0, 2.0], dtype=dtype)
        b = dev.tensor([0.0, 1.0], dtype=dtype)
        out = layernorm(x, normalized_shape=(2,), weight=w, bias=b)
        assert out.dtype == dtype

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_layernorm_output_owned(self, dev, dtype):
        x = dev.tensor([[1.0, 2.0, 3.0]], dtype=dtype)
        out = layernorm(x, normalized_shape=(3,))
        assert dev.allocator.owns_handle(out.handle)

    def test_layernorm_preserves_shape_float16(self, dev):
        x = dev.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float16)
        out = layernorm(x, normalized_shape=(3,))
        assert out.shape == (2, 3)
