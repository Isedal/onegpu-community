"""
Tests for ops: add, mul, sub, matmul, layernorm.

Verifies:
  - Numerical correctness against torch reference
  - Output memory is owned by our allocator (valid handle)
  - No extra torch allocations leak (output handle is from our pool)
  - Shape/dtype propagation
"""
import pytest
import torch

from onegpu.device import OneGPUDevice
from onegpu.tensor import OneGPUTensor
from onegpu.ops.basic import add, mul, sub
from onegpu.ops.matmul import matmul
from onegpu.ops.layernorm import layernorm
from onegpu.utils.handle import handle_valid, handle_device


@pytest.fixture(autouse=True)
def reset_devices():
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return OneGPUDevice.get(0)


# ── add ──────────────────────────────────────────────

def test_add_correctness(dev):
    a = dev.tensor([1.0, 2.0, 3.0])
    b = dev.tensor([4.0, 5.0, 6.0])
    c = add(a, b)
    assert torch.allclose(c.cpu(), torch.tensor([5.0, 7.0, 9.0]))


def test_add_output_owned_by_allocator(dev):
    a = dev.tensor([1.0, 2.0])
    b = dev.tensor([3.0, 4.0])
    c = add(a, b)
    assert handle_valid(c.handle)
    assert handle_device(c.handle) == 0
    assert dev.allocator.owns_handle(c.handle)


def test_add_preserves_shape(dev):
    a = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = dev.tensor([[5.0, 6.0], [7.0, 8.0]])
    c = add(a, b)
    assert c.shape == (2, 2)
    assert c.dtype == torch.float32


def test_add_broadcast(dev):
    a = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = dev.tensor([10.0, 20.0])
    c = add(a, b)
    assert c.shape == (2, 2)
    expected = torch.tensor([[11.0, 22.0], [13.0, 24.0]])
    assert torch.allclose(c.cpu(), expected)


def test_add_via_dunder(dev):
    a = dev.tensor([1.0, 2.0])
    b = dev.tensor([3.0, 4.0])
    c = a + b
    assert torch.allclose(c.cpu(), torch.tensor([4.0, 6.0]))
    assert handle_valid(c.handle)


def test_add_type_error(dev):
    a = dev.tensor([1.0])
    with pytest.raises(TypeError):
        add(a, 5.0)


# ── sub ──────────────────────────────────────────────

def test_sub_correctness(dev):
    a = dev.tensor([10.0, 20.0, 30.0])
    b = dev.tensor([1.0, 2.0, 3.0])
    c = sub(a, b)
    assert torch.allclose(c.cpu(), torch.tensor([9.0, 18.0, 27.0]))


def test_sub_via_dunder(dev):
    a = dev.tensor([5.0, 3.0])
    b = dev.tensor([1.0, 1.0])
    c = a - b
    assert torch.allclose(c.cpu(), torch.tensor([4.0, 2.0]))


def test_sub_output_owned(dev):
    a = dev.tensor([1.0])
    b = dev.tensor([1.0])
    c = sub(a, b)
    assert dev.allocator.owns_handle(c.handle)


# ── mul ──────────────────────────────────────────────

def test_mul_correctness(dev):
    a = dev.tensor([2.0, 3.0, 4.0])
    b = dev.tensor([5.0, 6.0, 7.0])
    c = mul(a, b)
    assert torch.allclose(c.cpu(), torch.tensor([10.0, 18.0, 28.0]))


def test_mul_via_dunder(dev):
    a = dev.tensor([2.0, 3.0])
    b = dev.tensor([4.0, 5.0])
    c = a * b
    assert torch.allclose(c.cpu(), torch.tensor([8.0, 15.0]))


def test_mul_broadcast(dev):
    a = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = dev.tensor([2.0, 3.0])
    c = mul(a, b)
    expected = torch.tensor([[2.0, 6.0], [6.0, 12.0]])
    assert torch.allclose(c.cpu(), expected)


def test_mul_output_owned(dev):
    a = dev.tensor([1.0])
    b = dev.tensor([2.0])
    c = mul(a, b)
    assert dev.allocator.owns_handle(c.handle)


# ── matmul ───────────────────────────────────────────

def test_matmul_2d(dev):
    a = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = dev.tensor([[5.0, 6.0], [7.0, 8.0]])
    c = matmul(a, b)
    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]])
    assert c.shape == (2, 2)
    assert torch.allclose(c.cpu(), expected)


def test_matmul_identity(dev):
    eye = dev.tensor([[1.0, 0.0], [0.0, 1.0]])
    x = dev.tensor([[3.0, 4.0], [5.0, 6.0]])
    c = matmul(eye, x)
    assert torch.allclose(c.cpu(), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))


def test_matmul_mv(dev):
    # Matrix-vector: (2,3) @ (3,) → (2,)
    a = dev.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = dev.tensor([1.0, 1.0, 1.0])
    c = matmul(a, b)
    assert c.shape == (2,)
    assert torch.allclose(c.cpu(), torch.tensor([6.0, 15.0]))


def test_matmul_vm(dev):
    # Vector-matrix: (3,) @ (3,2) → (2,)
    a = dev.tensor([1.0, 2.0, 3.0])
    b = dev.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    c = matmul(a, b)
    assert c.shape == (2,)
    assert torch.allclose(c.cpu(), torch.tensor([4.0, 5.0]))


def test_matmul_output_owned(dev):
    a = dev.tensor([[1.0, 0.0], [0.0, 1.0]])
    b = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
    c = matmul(a, b)
    assert handle_valid(c.handle)
    assert dev.allocator.owns_handle(c.handle)


def test_matmul_via_method(dev):
    a = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = dev.tensor([[5.0, 6.0], [7.0, 8.0]])
    c = a.matmul(b)
    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]])
    assert torch.allclose(c.cpu(), expected)


def test_matmul_type_error(dev):
    a = dev.tensor([[1.0]])
    with pytest.raises(TypeError):
        matmul(a, [[1.0]])


# ── layernorm ────────────────────────────────────────

def test_layernorm_correctness(dev):
    data = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    x = dev.tensor(data)
    result = layernorm(x, normalized_shape=(4,))

    # Compare against torch reference
    ref = torch.tensor(data, dtype=torch.float32)
    expected = torch.nn.functional.layer_norm(ref, (4,))
    assert torch.allclose(result.cpu(), expected, atol=1e-5)


def test_layernorm_preserves_shape(dev):
    x = dev.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    result = layernorm(x, normalized_shape=(2,))
    assert result.shape == (3, 2)
    assert result.dtype == torch.float32


def test_layernorm_output_owned(dev):
    x = dev.tensor([1.0, 2.0, 3.0])
    result = layernorm(x, normalized_shape=(3,))
    assert handle_valid(result.handle)
    assert dev.allocator.owns_handle(result.handle)


def test_layernorm_with_weight_bias(dev):
    data = [[1.0, 2.0], [3.0, 4.0]]
    x = dev.tensor(data)
    w = dev.tensor([1.0, 2.0])
    b = dev.tensor([0.1, 0.2])
    result = layernorm(x, normalized_shape=(2,), weight=w, bias=b)

    ref = torch.tensor(data, dtype=torch.float32)
    w_ref = torch.tensor([1.0, 2.0])
    b_ref = torch.tensor([0.1, 0.2])
    expected = torch.nn.functional.layer_norm(ref, (2,), weight=w_ref, bias=b_ref)
    assert torch.allclose(result.cpu(), expected, atol=1e-5)


def test_layernorm_eps(dev):
    # Very small input variance — eps matters
    x = dev.tensor([[1e-8, 1e-8 + 1e-10]])
    result = layernorm(x, normalized_shape=(2,), eps=1e-5)
    # Should not produce NaN/Inf
    cpu = result.cpu()
    assert not torch.isnan(cpu).any()
    assert not torch.isinf(cpu).any()


def test_layernorm_type_error(dev):
    with pytest.raises(TypeError):
        layernorm(torch.tensor([1.0]), normalized_shape=(1,))


# ── Memory ownership across chained ops ──────────────

def test_chained_ops_all_owned(dev):
    """Every intermediate result should be in our allocator."""
    a = dev.tensor([1.0, 2.0, 3.0])
    b = dev.tensor([4.0, 5.0, 6.0])
    c = add(a, b)        # [5, 7, 9]
    d = mul(c, a)         # [5, 14, 27]
    e = sub(d, b)         # [1, 9, 21]

    for t in [c, d, e]:
        assert handle_valid(t.handle)
        assert dev.allocator.owns_handle(t.handle)

    assert torch.allclose(e.cpu(), torch.tensor([1.0, 9.0, 21.0]))


def test_op_result_handle_differs_from_inputs(dev):
    """Op output must be a new allocation, not reusing input handles."""
    a = dev.tensor([1.0, 2.0])
    b = dev.tensor([3.0, 4.0])
    c = add(a, b)
    assert c.handle != a.handle
    assert c.handle != b.handle
