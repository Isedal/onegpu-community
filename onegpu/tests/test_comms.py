"""
Tests for the CommLayer module.

Works on any system with at least 1 CUDA GPU.
Multi-GPU transfer tests auto-skip on single-GPU systems.
"""
import pytest
import torch

from onegpu.topology import Topology, LinkType
from onegpu.comms import (
    CommLayer, TransferPlan, TransferMethod,
    DataType, ReduceOp,
)
from onegpu.device import OneGPUDevice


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


@pytest.fixture(autouse=True)
def reset_devices():
    yield
    OneGPUDevice.reset_all()


# ── Construction ─────────────────────────────────────

def test_comm_construction(comm, device_ids):
    assert comm.device_count() == len(device_ids)
    assert comm.device_ids() == device_ids
    assert comm.timeout_seconds > 0


def test_comm_empty_device_ids_raises(topo):
    with pytest.raises(ValueError, match="must not be empty"):
        CommLayer([], topo)


def test_comm_timeout_get_set(comm):
    assert comm.timeout_seconds == 30.0
    comm.timeout_seconds = 60.0
    assert comm.timeout_seconds == 60.0


def test_comm_timeout_invalid(comm):
    with pytest.raises(ValueError, match="must be > 0"):
        comm.timeout_seconds = 0.0
    with pytest.raises(ValueError, match="must be > 0"):
        comm.timeout_seconds = -5.0


def test_nccl_not_available_in_python(comm):
    # Python fallback never has NCCL
    assert comm.nccl_available() is False


# ── Transfer planning ────────────────────────────────

def test_plan_same_device(comm, device_ids):
    dev = device_ids[0]
    plan = comm.plan_transfer(dev, dev, 1024)
    assert plan.method == TransferMethod.PEER_MEMCPY
    assert plan.src_device == dev
    assert plan.dst_device == dev
    assert plan.intermediate_device == -1
    assert plan.estimated_time_us == 0.0


def test_plan_cross_device(comm, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    plan = comm.plan_transfer(device_ids[0], device_ids[1], 1024)
    assert plan.method in (TransferMethod.PEER_MEMCPY,
                           TransferMethod.NCCL_SEND,
                           TransferMethod.STAGED_VIA_HOST)
    assert plan.estimated_time_us > 0


def test_plan_large_pcie_prefers_nccl(comm, device_ids, topo):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    # Only relevant if the link is PCIe
    lt = topo.link_type(device_ids[0], device_ids[1])
    if lt != LinkType.PCIE:
        pytest.skip("Link is not PCIe")
    plan = comm.plan_transfer(device_ids[0], device_ids[1], 8 * 1024 * 1024)
    assert plan.method == TransferMethod.NCCL_SEND


def test_plan_small_pcie_uses_peer_memcpy(comm, device_ids, topo):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    lt = topo.link_type(device_ids[0], device_ids[1])
    if lt != LinkType.PCIE:
        pytest.skip("Link is not PCIe")
    plan = comm.plan_transfer(device_ids[0], device_ids[1], 1024)
    assert plan.method == TransferMethod.PEER_MEMCPY


def test_plan_nvlink_always_peer_memcpy(comm, device_ids, topo):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    lt = topo.link_type(device_ids[0], device_ids[1])
    if lt != LinkType.NVLINK:
        pytest.skip("Link is not NVLink")
    plan = comm.plan_transfer(device_ids[0], device_ids[1], 64 * 1024 * 1024)
    assert plan.method == TransferMethod.PEER_MEMCPY


# ── Point-to-point: same device ─────────────────────

def test_copy_peer_same_device(comm, device_ids):
    dev = OneGPUDevice.get(device_ids[0])
    src = dev.tensor([1.0, 2.0, 3.0, 4.0])
    dst = dev.empty((4,), dtype=torch.float32)

    comm.copy_peer(src.data_ptr, dev.device_id,
                   dst.data_ptr, dev.device_id,
                   src.nbytes)

    result = dst.cpu()
    assert torch.allclose(result, torch.tensor([1.0, 2.0, 3.0, 4.0]))


def test_copy_peer_zero_bytes(comm, device_ids):
    # Should not raise
    comm.copy_peer(0, device_ids[0], 0, device_ids[0], 0)


def test_send_same_device(comm, device_ids):
    dev = OneGPUDevice.get(device_ids[0])
    src = dev.tensor([10.0, 20.0])
    dst = dev.empty((2,), dtype=torch.float32)

    comm.send(src.data_ptr, src.nbytes,
              dev.device_id, dev.device_id,
              dst.data_ptr)

    result = dst.cpu()
    assert torch.allclose(result, torch.tensor([10.0, 20.0]))


# ── Point-to-point: cross device ────────────────────

def test_copy_peer_cross_device(comm, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    dev0 = OneGPUDevice.get(device_ids[0])
    dev1 = OneGPUDevice.get(device_ids[1])

    src = dev0.tensor([5.0, 6.0, 7.0, 8.0])
    dst = dev1.empty((4,), dtype=torch.float32)

    comm.copy_peer(src.data_ptr, dev0.device_id,
                   dst.data_ptr, dev1.device_id,
                   src.nbytes)

    result = dst.cpu()
    assert torch.allclose(result, torch.tensor([5.0, 6.0, 7.0, 8.0]))


# ── transfer_tensor ─────────────────────────────────

def test_transfer_tensor_same_device(comm, device_ids):
    dev = OneGPUDevice.get(device_ids[0])
    t = dev.tensor([1.0, 2.0, 3.0])
    t2 = comm.transfer_tensor(t, device_ids[0])
    # Same device — should return the original
    assert t2 is t


def test_transfer_tensor_cross_device(comm, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    dev0 = OneGPUDevice.get(device_ids[0])
    t = dev0.tensor([100.0, 200.0])
    t2 = comm.transfer_tensor(t, device_ids[1])

    assert t2.device_id == device_ids[1]
    assert t2.shape == (2,)
    assert torch.allclose(t2.cpu(), torch.tensor([100.0, 200.0]))


# ── Collectives: single GPU ─────────────────────────

def test_all_reduce_single_gpu(comm, device_ids):
    if len(device_ids) > 1:
        pytest.skip("Testing single-GPU no-op behavior")
    dev = OneGPUDevice.get(device_ids[0])
    t = dev.tensor([1.0, 2.0])
    # Should be a no-op
    comm.all_reduce([t], ReduceOp.SUM)
    assert torch.allclose(t.cpu(), torch.tensor([1.0, 2.0]))


def test_all_gather_single_gpu(comm, device_ids):
    if len(device_ids) > 1:
        pytest.skip("Testing single-GPU no-op behavior")
    dev = OneGPUDevice.get(device_ids[0])
    src = dev.tensor([3.0, 4.0])
    dst = dev.empty((2,), dtype=torch.float32)
    comm.all_gather([src], [dst])
    assert torch.allclose(dst.cpu(), torch.tensor([3.0, 4.0]))


def test_reduce_scatter_single_gpu(comm, device_ids):
    if len(device_ids) > 1:
        pytest.skip("Testing single-GPU no-op behavior")
    dev = OneGPUDevice.get(device_ids[0])
    src = dev.tensor([5.0, 6.0])
    dst = dev.empty((2,), dtype=torch.float32)
    comm.reduce_scatter([src], [dst], ReduceOp.SUM)
    assert torch.allclose(dst.cpu(), torch.tensor([5.0, 6.0]))


def test_broadcast_single_gpu(comm, device_ids):
    if len(device_ids) > 1:
        pytest.skip("Testing single-GPU no-op behavior")
    dev = OneGPUDevice.get(device_ids[0])
    t = dev.tensor([7.0, 8.0])
    comm.broadcast(t, root=device_ids[0])
    assert torch.allclose(t.cpu(), torch.tensor([7.0, 8.0]))


# ── Collectives: multi-GPU (expect NCCL error in Python fallback) ──

def test_all_reduce_multi_gpu_requires_nccl(comm, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    dev = OneGPUDevice.get(device_ids[0])
    t = dev.tensor([1.0])
    with pytest.raises(RuntimeError, match="NCCL"):
        comm.all_reduce([t, t], ReduceOp.SUM)


def test_broadcast_multi_gpu_requires_nccl(comm, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    dev = OneGPUDevice.get(device_ids[0])
    t = dev.tensor([1.0])
    with pytest.raises(RuntimeError, match="NCCL"):
        comm.broadcast(t, root=0)


# ── DataType / ReduceOp enums ───────────────────────

def test_data_type_enum():
    assert DataType.FLOAT32.value == "FLOAT32"
    assert DataType.INT64.value == "INT64"


def test_reduce_op_enum():
    assert ReduceOp.SUM.value == "SUM"
    assert ReduceOp.MAX.value == "MAX"


# ── TransferPlan dataclass ──────────────────────────

def test_transfer_plan_fields():
    plan = TransferPlan(
        method=TransferMethod.PEER_MEMCPY,
        src_device=0, dst_device=1,
        intermediate_device=-1,
        estimated_time_us=42.0,
    )
    assert plan.method == TransferMethod.PEER_MEMCPY
    assert plan.src_device == 0
    assert plan.dst_device == 1
    assert plan.intermediate_device == -1
    assert plan.estimated_time_us == 42.0
