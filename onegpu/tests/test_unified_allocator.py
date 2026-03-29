"""
Tests for the UnifiedAllocator.

Works on any system with at least 1 CUDA GPU.
Cross-device transfer tests auto-skip on single-GPU systems.
"""
import pytest
import torch

from onegpu.device import OneGPUDevice
from onegpu.topology import Topology
from onegpu.comms import CommLayer
from onegpu.unified_allocator import UnifiedAllocator
from onegpu.utils.handle import handle_device, handle_valid, decode_handle


@pytest.fixture
def device_ids():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return list(range(torch.cuda.device_count()))


@pytest.fixture
def topo(device_ids):
    return Topology(device_ids)


@pytest.fixture
def comm(device_ids, topo):
    return CommLayer(device_ids, topo)


@pytest.fixture
def ualloc(device_ids, topo, comm):
    return UnifiedAllocator(device_ids, topo, comm,
                            pool_bytes_per_device=64 * 1024 * 1024)


@pytest.fixture(autouse=True)
def reset_devices():
    yield
    OneGPUDevice.reset_all()


# ── Construction ─────────────────────────────────────

def test_construction(ualloc, device_ids):
    assert ualloc.device_count() == len(device_ids)
    assert ualloc.device_ids() == device_ids


def test_empty_device_ids_raises(topo, comm):
    with pytest.raises(ValueError, match="must not be empty"):
        UnifiedAllocator([], topo, comm)


# ── Explicit placement ───────────────────────────────

def test_allocate_explicit(ualloc, device_ids):
    dev = device_ids[0]
    handle = ualloc.allocate(1024, device_id=dev)
    assert handle_valid(handle)
    assert handle_device(handle) == dev
    assert ualloc.owns_handle(handle)


def test_allocate_explicit_each_device(ualloc, device_ids):
    handles = {}
    for dev in device_ids:
        h = ualloc.allocate(512, device_id=dev)
        handles[dev] = h
        assert handle_device(h) == dev

    for dev, h in handles.items():
        assert ualloc.owns_handle(h)
        ualloc.free(h)

    for h in handles.values():
        assert not ualloc.owns_handle(h)


def test_allocate_unknown_device_raises(ualloc):
    with pytest.raises(ValueError):
        ualloc.allocate(1024, device_id=999)


# ── Auto placement (balanced) ────────────────────────

def test_allocate_auto(ualloc, device_ids):
    handle = ualloc.allocate(2048)
    assert handle_valid(handle)
    dev = handle_device(handle)
    assert dev in device_ids
    ualloc.free(handle)


def test_auto_placement_prefers_most_free(ualloc, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs to test balanced placement")

    # Fill up device 0 significantly
    big_handles = []
    for _ in range(10):
        h = ualloc.allocate(4 * 1024 * 1024, device_id=device_ids[0])
        big_handles.append(h)

    # Auto-allocate should now prefer device 1 (more free memory)
    auto_handle = ualloc.allocate(1024)
    assert handle_device(auto_handle) == device_ids[1]

    ualloc.free(auto_handle)
    for h in big_handles:
        ualloc.free(h)


# ── Routing (free, get, data_ptr) ────────────────────

def test_free_routes_correctly(ualloc, device_ids):
    handles = []
    for dev in device_ids:
        h = ualloc.allocate(256, device_id=dev)
        handles.append(h)

    for h in handles:
        ualloc.free(h)

    assert ualloc.allocated_bytes() == 0


def test_get_returns_info(ualloc, device_ids):
    h = ualloc.allocate(4096, device_id=device_ids[0])
    info = ualloc.get(h)
    assert info.size == 4096
    ualloc.free(h)


def test_data_ptr_nonzero(ualloc, device_ids):
    h = ualloc.allocate(1024, device_id=device_ids[0])
    ptr = ualloc.data_ptr(h)
    assert isinstance(ptr, int)
    assert ptr != 0
    ualloc.free(h)


def test_data_ptr_different_per_alloc(ualloc, device_ids):
    h1 = ualloc.allocate(1024, device_id=device_ids[0])
    h2 = ualloc.allocate(1024, device_id=device_ids[0])
    assert ualloc.data_ptr(h1) != ualloc.data_ptr(h2)
    ualloc.free(h1)
    ualloc.free(h2)


def test_owns_handle_false_for_unknown(ualloc):
    assert not ualloc.owns_handle(0)
    assert not ualloc.owns_handle(0xDEADBEEF)


def test_invalid_handle_raises_on_free(ualloc):
    with pytest.raises((ValueError, Exception)):
        ualloc.free(0xDEADBEEF)


def test_invalid_handle_raises_on_get(ualloc):
    with pytest.raises((ValueError, Exception)):
        ualloc.get(0xDEADBEEF)


# ── Transfer ─────────────────────────────────────────

def test_transfer_same_device_returns_same_handle(ualloc, device_ids):
    dev = device_ids[0]
    h = ualloc.allocate(512, device_id=dev)
    h2 = ualloc.transfer(h, dev)
    assert h2 == h  # No transfer needed
    ualloc.free(h)


def test_transfer_cross_device(ualloc, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")

    src_dev = device_ids[0]
    dst_dev = device_ids[1]

    # Allocate and write known data on src
    dev = OneGPUDevice.get(src_dev)
    t = dev.tensor([1.0, 2.0, 3.0, 4.0])
    src_handle = t.handle

    # Transfer via unified allocator
    dst_handle = ualloc.transfer(src_handle, dst_dev)

    assert dst_handle != src_handle
    assert handle_device(dst_handle) == dst_dev
    assert ualloc.owns_handle(dst_handle)

    # Verify data integrity: read from dst
    dst_ptr = ualloc.data_ptr(dst_handle)
    dst_info = ualloc.get(dst_handle)
    assert dst_info.size == t.nbytes

    # Create a torch tensor from the destination pointer to verify data
    verify = torch.empty(4, dtype=torch.float32, device=f"cuda:{dst_dev}")
    import ctypes
    cudart = ctypes.CDLL("cudart64_12.dll" if hasattr(ctypes, 'WinDLL') else "libcudart.so")
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_int]
    cudart.cudaMemcpy.restype = ctypes.c_int
    cudart.cudaMemcpy(verify.data_ptr(), dst_ptr, 16, 3)  # D2D
    assert torch.allclose(verify.cpu(), torch.tensor([1.0, 2.0, 3.0, 4.0]))

    ualloc.free(dst_handle)


def test_transfer_unknown_dst_raises(ualloc, device_ids):
    h = ualloc.allocate(256, device_id=device_ids[0])
    with pytest.raises(ValueError):
        ualloc.transfer(h, 999)
    ualloc.free(h)


# ── Aggregate stats ──────────────────────────────────

def test_total_bytes(ualloc, device_ids):
    total = ualloc.total_bytes()
    per_device = 64 * 1024 * 1024
    # Total should be sum of all per-device pools
    assert total == per_device * len(device_ids)


def test_allocated_bytes_starts_zero(ualloc):
    assert ualloc.allocated_bytes() == 0


def test_allocated_bytes_tracks(ualloc, device_ids):
    h1 = ualloc.allocate(1024, device_id=device_ids[0])
    assert ualloc.allocated_bytes() == 1024
    if len(device_ids) > 1:
        h2 = ualloc.allocate(2048, device_id=device_ids[1])
        assert ualloc.allocated_bytes() == 3072
        ualloc.free(h2)
    ualloc.free(h1)
    assert ualloc.allocated_bytes() == 0


def test_free_bytes(ualloc, device_ids):
    total = ualloc.total_bytes()
    assert ualloc.free_bytes() == total
    h = ualloc.allocate(1024, device_id=device_ids[0])
    assert ualloc.free_bytes() == total - 1024
    ualloc.free(h)


# ── Per-device stats ─────────────────────────────────

def test_per_device_stats(ualloc, device_ids):
    dev = device_ids[0]
    pool = 64 * 1024 * 1024

    assert ualloc.total_bytes_device(dev) == pool
    assert ualloc.allocated_bytes_device(dev) == 0
    assert ualloc.free_bytes_device(dev) == pool

    h = ualloc.allocate(4096, device_id=dev)
    assert ualloc.allocated_bytes_device(dev) == 4096
    assert ualloc.free_bytes_device(dev) == pool - 4096

    ualloc.free(h)
    assert ualloc.allocated_bytes_device(dev) == 0


def test_peak_allocated(ualloc, device_ids):
    dev = device_ids[0]
    h1 = ualloc.allocate(1024, device_id=dev)
    h2 = ualloc.allocate(2048, device_id=dev)
    assert ualloc.peak_allocated_bytes(dev) >= 3072
    ualloc.free(h1)
    ualloc.free(h2)
    # Peak should still reflect the high-water mark
    assert ualloc.peak_allocated_bytes(dev) >= 3072


def test_per_device_isolation(ualloc, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    h0 = ualloc.allocate(1024, device_id=device_ids[0])
    h1 = ualloc.allocate(2048, device_id=device_ids[1])
    assert ualloc.allocated_bytes_device(device_ids[0]) == 1024
    assert ualloc.allocated_bytes_device(device_ids[1]) == 2048
    ualloc.free(h0)
    ualloc.free(h1)


# ── device_allocator access ──────────────────────────

def test_device_allocator_access(ualloc, device_ids):
    dev = device_ids[0]
    alloc = ualloc.device_allocator(dev)
    assert alloc is not None
    h = alloc.allocate(512)
    assert ualloc.owns_handle(h)
    alloc.free(h)
