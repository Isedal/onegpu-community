import pytest
import torch
from onegpu.device import OneGPUDevice
from onegpu.tensor import OneGPUTensor
from onegpu.utils.handle import handle_valid


@pytest.fixture(autouse=True)
def reset_devices():
    yield
    OneGPUDevice.reset_all()


def test_tensor_create_and_properties():
    dev = OneGPUDevice.get(0)
    t = dev.tensor([1.0, 2.0, 3.0])
    assert t.shape == (3,)
    assert t.nbytes == 3 * 4  # 3 float32 = 12 bytes
    assert t.device.index == 0
    assert handle_valid(t.handle)


def test_tensor_add():
    dev = OneGPUDevice.get(0)
    t1 = dev.tensor([1.0, 2.0])
    t2 = dev.tensor([3.0, 4.0])
    t3 = t1 + t2
    assert isinstance(t3, OneGPUTensor)
    result = t3.cpu()
    assert torch.allclose(result, torch.tensor([4.0, 6.0]))


def test_tensor_to_same_device():
    dev = OneGPUDevice.get(0)
    t = dev.tensor([1.0])
    t2 = t.to(0)
    assert t2.device.index == 0


def test_tensor_clone():
    dev = OneGPUDevice.get(0)
    t = dev.tensor([1.0, 2.0, 3.0])
    t2 = t.clone()
    assert t2.handle != t.handle
    assert t2.shape == t.shape
    assert torch.allclose(t2.cpu(), t.cpu())


def test_tensor_reshape_view():
    dev = OneGPUDevice.get(0)
    t = dev.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert t.shape == (2, 2)

    r = t.reshape(4)
    assert r.shape == (4,)
    assert r.handle == t.handle  # view shares handle

    v = t.view(1, 4)
    assert v.shape == (1, 4)
    assert v.handle == t.handle


def test_tensor_cpu_roundtrip():
    dev = OneGPUDevice.get(0)
    data = [1.0, 2.0, 3.0, 4.0]
    t = dev.tensor(data)
    cpu_t = t.cpu()
    assert torch.allclose(cpu_t, torch.tensor(data))


def test_tensor_from_torch():
    dev = OneGPUDevice.get(0)
    torch_t = torch.tensor([5.0, 6.0, 7.0], device="cuda:0")
    t = dev.from_torch(torch_t)
    assert t.shape == (3,)
    assert torch.allclose(t.cpu(), torch_t.cpu())


def test_tensor_empty():
    dev = OneGPUDevice.get(0)
    t = dev.empty((4, 4), dtype=torch.float32)
    assert t.shape == (4, 4)
    assert t.nbytes == 64  # 16 float32 = 64 bytes


def test_tensor_repr():
    dev = OneGPUDevice.get(0)
    t = dev.tensor([1.0])
    r = repr(t)
    assert "OneGPUTensor" in r
    assert "handle=0x" in r
