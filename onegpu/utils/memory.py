"""
Pure-Python GPU memory allocator fallback.

Used when the C++ extension (onegpu_cpp) is not available.
Allocates via torch.empty on the target CUDA device and tracks
allocations with encoded handles.
"""
from typing import Optional, Dict

import torch

from .handle import encode_handle, handle_valid


class _AllocationInfo:
    """Mirrors the C++ AllocationInfo struct."""
    __slots__ = ("ptr", "size")

    def __init__(self, ptr: int, size: int):
        self.ptr = ptr
        self.size = size


class OneGPUAllocator:
    """
    Python fallback allocator.

    Allocates GPU memory via torch.empty and exposes the same interface
    as the C++ OneGPUAllocator so that OneGPUDevice / OneGPUTensor can
    use either backend transparently.
    """

    def __init__(self, device_id: int = 0, pool_bytes: Optional[int] = None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        self._device_id = device_id
        self._pool_bytes = pool_bytes or (1024 * 1024 * 1024)  # 1 GB default
        self._next_alloc_id = 1
        self._allocated_bytes = 0
        self._peak_allocated_bytes = 0

        # handle → (_AllocationInfo, backing_tensor)
        # We keep the tensor alive so torch doesn't free the memory.
        self._allocations: Dict[int, tuple] = {}

    def allocate(self, size_bytes: int) -> int:
        """Allocate GPU memory and return an encoded handle."""
        if size_bytes <= 0:
            raise ValueError("size_bytes must be > 0")

        # Allocate via torch (uses CUDA default allocator)
        backing = torch.empty(size_bytes, dtype=torch.uint8,
                              device=f"cuda:{self._device_id}")
        ptr = backing.data_ptr()

        handle = encode_handle(self._device_id, 0, self._next_alloc_id)
        self._next_alloc_id += 1

        info = _AllocationInfo(ptr, size_bytes)
        self._allocations[handle] = (info, backing)

        self._allocated_bytes += size_bytes
        self._peak_allocated_bytes = max(self._peak_allocated_bytes,
                                         self._allocated_bytes)
        return handle

    def free(self, handle: int) -> None:
        """Free an allocation by handle."""
        if not handle_valid(handle):
            raise ValueError("Invalid handle: version mismatch")
        if handle not in self._allocations:
            raise KeyError(f"Unknown handle: {handle}")

        info, _backing = self._allocations.pop(handle)
        self._allocated_bytes -= info.size

    def get(self, handle: int) -> _AllocationInfo:
        """Get allocation info for a handle."""
        if not handle_valid(handle):
            raise ValueError("Invalid handle: version mismatch")
        if handle not in self._allocations:
            raise KeyError(f"Unknown handle: {handle}")
        return self._allocations[handle][0]

    def data_ptr(self, handle: int) -> int:
        """Get the device pointer for a handle."""
        return self.get(handle).ptr

    def backing_tensor(self, handle: int) -> "torch.Tensor":
        """Return the raw uint8 backing tensor for a handle.

        Used by _torch_view() to construct a properly-typed CUDA view
        without going through torch.from_blob and a raw pointer.
        """
        if not handle_valid(handle):
            raise ValueError("Invalid handle: version mismatch")
        if handle not in self._allocations:
            raise KeyError(f"Unknown handle: {handle}")
        return self._allocations[handle][1]

    def clear(self) -> None:
        """Free all allocations."""
        self._allocations.clear()
        self._allocated_bytes = 0
        self._peak_allocated_bytes = 0
        self._next_alloc_id = 1

    def reset(self) -> None:
        """Alias for clear()."""
        self.clear()

    def allocated_bytes(self) -> int:
        return self._allocated_bytes

    def free_bytes(self) -> int:
        return self._pool_bytes - self._allocated_bytes

    def total_bytes(self) -> int:
        return self._pool_bytes

    def peak_allocated_bytes(self) -> int:
        return self._peak_allocated_bytes

    def owns_handle(self, handle: int) -> bool:
        return handle in self._allocations

    def device_id(self) -> int:
        return self._device_id

    def stats(self) -> Dict[str, int]:
        return {
            "device_id": self._device_id,
            "pool_bytes": self._pool_bytes,
            "allocated_bytes": self._allocated_bytes,
            "free_bytes": self._pool_bytes - self._allocated_bytes,
            "peak_allocated_bytes": self._peak_allocated_bytes,
            "handles": len(self._allocations),
        }
