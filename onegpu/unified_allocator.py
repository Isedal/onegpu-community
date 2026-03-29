"""
Unified allocator — routing layer over per-device OneGPUAllocators.

Routes allocate/free/get by handle_device(). Supports explicit device
placement and automatic balanced placement. Uses CommLayer for
cross-device transfers.
"""
from __future__ import annotations
from typing import List, Dict, Optional, TYPE_CHECKING

from .utils.handle import handle_device, handle_valid

if TYPE_CHECKING:
    from .topology import Topology
    from .comms import CommLayer


class UnifiedAllocator:
    """
    Manages per-device allocators and routes operations by handle.

    allocate(bytes, device_id) → explicit placement
    allocate(bytes)            → balanced placement (most free memory)
    free(handle)               → routed to owning device
    transfer(handle, dst)      → allocate on dst, copy via CommLayer
    """

    def __init__(self, device_ids: List[int],
                 topology: Topology,
                 comm: CommLayer,
                 pool_bytes_per_device: int = 0):
        if not device_ids:
            raise ValueError("device_ids must not be empty")

        self._device_ids = list(device_ids)
        self._n = len(device_ids)
        self._topology = topology
        self._comm = comm
        self._id_to_idx: Dict[int, int] = {
            did: i for i, did in enumerate(device_ids)
        }

        # Create per-device allocators
        # Import here to support both C++ and Python allocator backends
        from .device import OneGPUDevice
        self._devices: Dict[int, OneGPUDevice] = {}
        for did in device_ids:
            self._devices[did] = OneGPUDevice.get(did, pool_bytes_per_device)

    # ── Routing ──────────────────────────────────────

    def _allocator_for(self, handle: int):
        """Route a handle to its owning device's allocator."""
        if not handle_valid(handle):
            raise ValueError("Invalid handle: version mismatch")
        dev = handle_device(handle)
        if dev not in self._id_to_idx:
            raise ValueError(f"Handle belongs to device {dev} which is not "
                             f"managed by this UnifiedAllocator")
        return self._devices[dev].allocator

    def _select_device(self, nbytes: int) -> int:
        """Balanced placement: pick device with most free memory."""
        best_dev = self._device_ids[0]
        best_free = 0
        for did in self._device_ids:
            alloc = self._devices[did].allocator
            f = alloc.free_bytes()
            if f >= nbytes and f > best_free:
                best_free = f
                best_dev = did
        return best_dev

    # ── Allocate ─────────────────────────────────────

    def allocate(self, nbytes: int, device_id: Optional[int] = None) -> int:
        """
        Allocate memory.
        If device_id is given, allocate on that device (explicit placement).
        If None, use balanced placement (most free memory).
        Returns an encoded handle.
        """
        if device_id is None:
            device_id = self._select_device(nbytes)
        if device_id not in self._id_to_idx:
            raise ValueError(f"Unknown device_id: {device_id}")
        return self._devices[device_id].allocator.allocate(nbytes)

    def free(self, handle: int) -> None:
        """Free an allocation. Routed by handle_device()."""
        self._allocator_for(handle).free(handle)

    def get(self, handle: int):
        """Get AllocationInfo for a handle."""
        return self._allocator_for(handle).get(handle)

    def data_ptr(self, handle: int) -> int:
        """Get the device pointer for a handle."""
        return self._allocator_for(handle).data_ptr(handle)

    def owns_handle(self, handle: int) -> bool:
        """Check if any managed device owns this handle."""
        if not handle_valid(handle):
            return False
        dev = handle_device(handle)
        if dev not in self._id_to_idx:
            return False
        return self._devices[dev].allocator.owns_handle(handle)

    # ── Transfer ─────────────────────────────────────

    def transfer(self, handle: int, dst_device: int) -> int:
        """
        Transfer an allocation to another device.
        Allocates on dst_device, copies data via CommLayer.
        Returns the new handle. Does NOT free the source.
        """
        src_alloc = self._allocator_for(handle)
        src_device = handle_device(handle)

        if src_device == dst_device:
            return handle

        if dst_device not in self._id_to_idx:
            raise ValueError(f"Unknown destination device_id: {dst_device}")

        # Get source info
        src_ptr = src_alloc.data_ptr(handle)
        info = src_alloc.get(handle)
        nbytes = info.size

        # Allocate on destination
        dst_alloc = self._devices[dst_device].allocator
        new_handle = dst_alloc.allocate(nbytes)
        dst_ptr = dst_alloc.data_ptr(new_handle)

        # Copy using CommLayer (topology-aware)
        self._comm.copy_peer(src_ptr, src_device, dst_ptr, dst_device, nbytes)

        return new_handle

    # ── Stats (aggregate) ────────────────────────────

    def total_bytes(self) -> int:
        return sum(self._devices[d].allocator.total_bytes()
                   for d in self._device_ids)

    def allocated_bytes(self) -> int:
        return sum(self._devices[d].allocator.allocated_bytes()
                   for d in self._device_ids)

    def free_bytes(self) -> int:
        return sum(self._devices[d].allocator.free_bytes()
                   for d in self._device_ids)

    # ── Stats (per-device) ───────────────────────────

    def total_bytes_device(self, device_id: int) -> int:
        return self._devices[device_id].allocator.total_bytes()

    def allocated_bytes_device(self, device_id: int) -> int:
        return self._devices[device_id].allocator.allocated_bytes()

    def free_bytes_device(self, device_id: int) -> int:
        return self._devices[device_id].allocator.free_bytes()

    def peak_allocated_bytes(self, device_id: int) -> int:
        return self._devices[device_id].allocator.peak_allocated_bytes()

    # ── Query ────────────────────────────────────────

    def device_count(self) -> int:
        return self._n

    def device_ids(self) -> List[int]:
        return list(self._device_ids)

    def device_allocator(self, device_id: int):
        """Access the underlying per-device allocator."""
        return self._devices[device_id].allocator
