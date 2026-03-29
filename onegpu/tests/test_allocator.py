import pytest
from onegpu.device import OneGPUDevice
from onegpu.utils.handle import handle_valid, handle_device


@pytest.fixture(autouse=True)
def reset_devices():
    yield
    OneGPUDevice.reset_all()


def test_allocate_and_free():
    dev = OneGPUDevice.get(0, pool_bytes=1024 * 1024)
    handle = dev.allocator.allocate(1024)
    assert isinstance(handle, int)
    assert handle_valid(handle)
    assert handle_device(handle) == 0
    assert dev.allocator.allocated_bytes() >= 1024
    dev.allocator.free(handle)
    assert dev.allocator.allocated_bytes() == 0


def test_clear():
    dev = OneGPUDevice.get(0, pool_bytes=1024 * 1024)
    h1 = dev.allocator.allocate(512)
    h2 = dev.allocator.allocate(512)
    dev.allocator.clear()
    assert dev.allocator.allocated_bytes() == 0


def test_data_ptr():
    dev = OneGPUDevice.get(0, pool_bytes=1024 * 1024)
    handle = dev.allocator.allocate(256)
    ptr = dev.allocator.data_ptr(handle)
    assert isinstance(ptr, int)
    assert ptr != 0
    dev.allocator.free(handle)
