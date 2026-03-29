"""
Phase 2 — Block 2: expanded ops tests.

Covers relu, gelu, sigmoid, softmax, add_, mul_, transpose, sum, mean.
Each op is tested for:
  - correctness vs torch reference
  - output allocated in our allocator
  - shape preservation / shape semantics
  - float16 and bfloat16
  - dtype type errors where applicable
"""
import pytest
import torch
import torch.nn.functional as F
from onegpu import (
    OneGPUDevice, OneGPUTensor,
    relu, gelu, sigmoid, softmax,
    sum, mean,
    transpose,
)
from onegpu.utils.handle import handle_valid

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

ATOL = {
    torch.float32:  1e-5,
    torch.float16:  1e-2,
    torch.bfloat16: 1e-1,
}

def _close(got: torch.Tensor, expected: torch.Tensor, dtype=torch.float32):
    return torch.allclose(got.float(), expected.float(),
                          atol=ATOL[dtype], rtol=1e-3)


# ── relu ──────────────────────────────────────────────────────────────────────

class TestRelu:
    def test_correctness(self, dev):
        t = dev.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        out = relu(t)
        ref = torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0])
        assert _close(out.cpu(), ref)

    def test_output_owned(self, dev):
        t = dev.tensor([-1.0, 1.0])
        out = relu(t)
        assert dev.allocator.owns_handle(out.handle)

    def test_shape_preserved(self, dev):
        t = dev.tensor([[1.0, -1.0], [-2.0, 3.0]])
        out = relu(t)
        assert out.shape == (2, 2)

    def test_dtype_preserved_float32(self, dev):
        t = dev.tensor([1.0, -1.0])
        assert relu(t).dtype == torch.float32

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        t = dev.tensor([-1.0, 0.0, 1.0], dtype=dtype)
        out = relu(t)
        assert out.dtype == dtype
        ref = torch.tensor([0.0, 0.0, 1.0])
        assert _close(out.cpu(), ref, dtype)

    def test_type_error(self, dev):
        with pytest.raises(TypeError):
            relu(42)

    def test_all_negative(self, dev):
        t = dev.tensor([-3.0, -2.0, -1.0])
        out = relu(t)
        assert torch.allclose(out.cpu(), torch.zeros(3))

    def test_new_handle(self, dev):
        t = dev.tensor([1.0, -1.0])
        out = relu(t)
        assert out.handle != t.handle


# ── gelu ──────────────────────────────────────────────────────────────────────

class TestGelu:
    def test_correctness(self, dev):
        t = dev.tensor([-1.0, 0.0, 1.0, 2.0])
        out = gelu(t)
        ref = F.gelu(torch.tensor([-1.0, 0.0, 1.0, 2.0]))
        assert _close(out.cpu(), ref)

    def test_output_owned(self, dev):
        t = dev.tensor([1.0, 2.0])
        assert dev.allocator.owns_handle(gelu(t).handle)

    def test_shape_preserved(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        assert gelu(t).shape == (2, 2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        t = dev.tensor([-1.0, 0.0, 1.0], dtype=dtype)
        out = gelu(t)
        assert out.dtype == dtype
        ref = F.gelu(torch.tensor([-1.0, 0.0, 1.0]))
        assert _close(out.cpu(), ref, dtype)

    def test_type_error(self, dev):
        with pytest.raises(TypeError):
            gelu("not a tensor")


# ── sigmoid ───────────────────────────────────────────────────────────────────

class TestSigmoid:
    def test_correctness(self, dev):
        t = dev.tensor([-2.0, 0.0, 2.0])
        out = sigmoid(t)
        ref = torch.sigmoid(torch.tensor([-2.0, 0.0, 2.0]))
        assert _close(out.cpu(), ref)

    def test_output_owned(self, dev):
        t = dev.tensor([1.0, 2.0])
        assert dev.allocator.owns_handle(sigmoid(t).handle)

    def test_shape_preserved(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        assert sigmoid(t).shape == (2, 2)

    def test_values_in_range(self, dev):
        t = dev.tensor([-100.0, 0.0, 100.0])
        out = sigmoid(t).cpu()
        assert torch.allclose(out[0], torch.tensor(0.0), atol=1e-4)
        assert torch.allclose(out[1], torch.tensor(0.5), atol=1e-4)
        assert torch.allclose(out[2], torch.tensor(1.0), atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        t = dev.tensor([-1.0, 0.0, 1.0], dtype=dtype)
        out = sigmoid(t)
        assert out.dtype == dtype

    def test_type_error(self, dev):
        with pytest.raises(TypeError):
            sigmoid(None)


# ── softmax ───────────────────────────────────────────────────────────────────

class TestSoftmax:
    def test_correctness_dim0(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = softmax(t, dim=0)
        ref = F.softmax(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), dim=0)
        assert _close(out.cpu(), ref)

    def test_correctness_dim1(self, dev):
        t = dev.tensor([[1.0, 2.0, 3.0]])
        out = softmax(t, dim=1)
        ref = F.softmax(torch.tensor([[1.0, 2.0, 3.0]]), dim=1)
        assert _close(out.cpu(), ref)

    def test_output_sums_to_one(self, dev):
        t = dev.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        out = softmax(t, dim=1).cpu()
        row_sums = out.sum(dim=1)
        assert torch.allclose(row_sums, torch.ones(2), atol=1e-5)

    def test_output_owned(self, dev):
        t = dev.tensor([[1.0, 2.0]])
        assert dev.allocator.owns_handle(softmax(t, dim=1).handle)

    def test_shape_preserved(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        assert softmax(t, dim=1).shape == (2, 2)

    def test_negative_dim(self, dev):
        t = dev.tensor([[1.0, 2.0, 3.0]])
        out = softmax(t, dim=-1)
        ref = F.softmax(torch.tensor([[1.0, 2.0, 3.0]]), dim=-1)
        assert _close(out.cpu(), ref)

    def test_invalid_dim_raises(self, dev):
        t = dev.tensor([[1.0, 2.0]])
        with pytest.raises(IndexError):
            softmax(t, dim=5)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        t = dev.tensor([[1.0, 2.0, 3.0]], dtype=dtype)
        out = softmax(t, dim=1)
        assert out.dtype == dtype

    def test_type_error(self, dev):
        with pytest.raises(TypeError):
            softmax(42, dim=0)


# ── add_ ──────────────────────────────────────────────────────────────────────

class TestAddInplace:
    def test_correctness(self, dev):
        a = dev.tensor([1.0, 2.0, 3.0])
        b = dev.tensor([4.0, 5.0, 6.0])
        a.add_(b)
        assert torch.allclose(a.cpu(), torch.tensor([5.0, 7.0, 9.0]))

    def test_returns_self(self, dev):
        a = dev.tensor([1.0, 2.0])
        b = dev.tensor([3.0, 4.0])
        result = a.add_(b)
        assert result is a

    def test_handle_unchanged(self, dev):
        a = dev.tensor([1.0, 2.0])
        b = dev.tensor([1.0, 1.0])
        h = a.handle
        a.add_(b)
        assert a.handle == h

    def test_modifies_in_place(self, dev):
        a = dev.tensor([1.0, 2.0])
        b = dev.tensor([1.0, 1.0])
        # Save a reference to the tensor; add_ should modify what a points to
        ref = a
        a.add_(b)
        assert torch.allclose(ref.cpu(), torch.tensor([2.0, 3.0]))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        a = dev.tensor([1.0, 2.0], dtype=dtype)
        b = dev.tensor([1.0, 1.0], dtype=dtype)
        a.add_(b)
        assert a.dtype == dtype

    def test_dtype_mismatch_raises(self, dev):
        a = dev.tensor([1.0, 2.0], dtype=torch.float32)
        b = dev.tensor([1.0, 1.0], dtype=torch.float16)
        with pytest.raises(TypeError):
            a.add_(b)

    def test_type_error(self, dev):
        a = dev.tensor([1.0, 2.0])
        with pytest.raises(TypeError):
            a.add_(42)


# ── mul_ ──────────────────────────────────────────────────────────────────────

class TestMulInplace:
    def test_correctness(self, dev):
        a = dev.tensor([2.0, 3.0, 4.0])
        b = dev.tensor([2.0, 2.0, 2.0])
        a.mul_(b)
        assert torch.allclose(a.cpu(), torch.tensor([4.0, 6.0, 8.0]))

    def test_returns_self(self, dev):
        a = dev.tensor([1.0, 2.0])
        b = dev.tensor([3.0, 4.0])
        assert a.mul_(b) is a

    def test_handle_unchanged(self, dev):
        a = dev.tensor([1.0, 2.0])
        b = dev.tensor([2.0, 2.0])
        h = a.handle
        a.mul_(b)
        assert a.handle == h

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        a = dev.tensor([2.0, 3.0], dtype=dtype)
        b = dev.tensor([2.0, 2.0], dtype=dtype)
        a.mul_(b)
        assert a.dtype == dtype

    def test_dtype_mismatch_raises(self, dev):
        a = dev.tensor([1.0, 2.0], dtype=torch.float32)
        b = dev.tensor([2.0, 2.0], dtype=torch.float16)
        with pytest.raises(TypeError):
            a.mul_(b)

    def test_type_error(self, dev):
        a = dev.tensor([1.0, 2.0])
        with pytest.raises(TypeError):
            a.mul_("x")


# ── transpose ─────────────────────────────────────────────────────────────────

class TestTranspose:
    def test_2d_shape(self, dev):
        t = dev.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2, 3)
        out = transpose(t, 0, 1)
        assert out.shape == (3, 2)

    def test_2d_correctness(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = transpose(t, 0, 1)
        ref = torch.tensor([[1.0, 3.0], [2.0, 4.0]])
        assert torch.allclose(out.cpu(), ref)

    def test_same_handle(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = transpose(t, 0, 1)
        assert out.handle == t.handle

    def test_no_new_allocation(self, dev):
        before = dev.allocator.allocated_bytes()
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        after_alloc = dev.allocator.allocated_bytes()
        _ = transpose(t, 0, 1)
        assert dev.allocator.allocated_bytes() == after_alloc  # no new bytes

    def test_double_transpose_roundtrip(self, dev):
        t = dev.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        out = transpose(transpose(t, 0, 1), 0, 1)
        assert out.shape == t.shape
        assert torch.allclose(out.cpu(), t.cpu())

    def test_negative_dim(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = transpose(t, -2, -1)
        ref = torch.tensor([[1.0, 3.0], [2.0, 4.0]])
        assert torch.allclose(out.cpu(), ref)

    def test_dtype_preserved(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16)
        out = transpose(t, 0, 1)
        assert out.dtype == torch.float16

    def test_invalid_dim_raises(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(IndexError):
            transpose(t, 0, 5)

    def test_3d(self, dev):
        # (2, 3, 4) transposing dims 0 and 2 → (4, 3, 2)
        data = [[[float(i * 12 + j * 4 + k) for k in range(4)]
                  for j in range(3)]
                 for i in range(2)]
        t = dev.tensor(data)
        out = transpose(t, 0, 2)
        assert out.shape == (4, 3, 2)

    def test_tensor_method(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = t.transpose(0, 1)
        assert out.shape == (2, 2)


# ── sum ───────────────────────────────────────────────────────────────────────

class TestSum:
    def test_full_reduce(self, dev):
        t = dev.tensor([1.0, 2.0, 3.0, 4.0])
        out = sum(t)
        assert torch.allclose(out.cpu().squeeze(), torch.tensor(10.0))

    def test_dim0(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = sum(t, dim=0)
        assert out.shape == (2,)
        assert torch.allclose(out.cpu(), torch.tensor([4.0, 6.0]))

    def test_dim1(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = sum(t, dim=1)
        assert out.shape == (2,)
        assert torch.allclose(out.cpu(), torch.tensor([3.0, 7.0]))

    def test_keepdim(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = sum(t, dim=1, keepdim=True)
        assert out.shape == (2, 1)
        assert torch.allclose(out.cpu(), torch.tensor([[3.0], [7.0]]))

    def test_output_owned(self, dev):
        t = dev.tensor([1.0, 2.0, 3.0])
        assert dev.allocator.owns_handle(sum(t).handle)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        t = dev.tensor([1.0, 2.0, 3.0], dtype=dtype)
        out = sum(t)
        assert out.dtype == dtype

    def test_negative_dim(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = sum(t, dim=-1)
        assert out.shape == (2,)
        assert torch.allclose(out.cpu(), torch.tensor([3.0, 7.0]))

    def test_type_error(self, dev):
        with pytest.raises(TypeError):
            sum(42)


# ── mean ──────────────────────────────────────────────────────────────────────

class TestMean:
    def test_full_reduce(self, dev):
        t = dev.tensor([1.0, 2.0, 3.0, 4.0])
        out = mean(t)
        assert torch.allclose(out.cpu().squeeze(), torch.tensor(2.5))

    def test_dim0(self, dev):
        t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = mean(t, dim=0)
        assert out.shape == (2,)
        assert torch.allclose(out.cpu(), torch.tensor([2.0, 3.0]))

    def test_dim1(self, dev):
        t = dev.tensor([[1.0, 3.0], [2.0, 4.0]])
        out = mean(t, dim=1)
        assert out.shape == (2,)
        assert torch.allclose(out.cpu(), torch.tensor([2.0, 3.0]))

    def test_keepdim(self, dev):
        t = dev.tensor([[1.0, 3.0], [2.0, 4.0]])
        out = mean(t, dim=1, keepdim=True)
        assert out.shape == (2, 1)

    def test_output_owned(self, dev):
        t = dev.tensor([1.0, 2.0, 3.0])
        assert dev.allocator.owns_handle(mean(t).handle)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        t = dev.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype)
        out = mean(t)
        assert out.dtype == dtype

    def test_negative_dim(self, dev):
        t = dev.tensor([[1.0, 3.0], [2.0, 4.0]])
        out = mean(t, dim=-1)
        assert out.shape == (2,)

    def test_type_error(self, dev):
        with pytest.raises(TypeError):
            mean(None)
