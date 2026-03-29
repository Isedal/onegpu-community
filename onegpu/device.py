from __future__ import annotations
from typing import Optional, Dict, Any, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .tensor import OneGPUTensor

# Try C++ allocator first, fall back to Python allocator
try:
    from onegpu_cpp import OneGPUAllocator as _CppAllocator
    _USE_CPP = True
except ImportError:
    _CppAllocator = None
    _USE_CPP = False


class OneGPUDevice:
    """
    Single-GPU device abstraction with a shared allocator.

    Use OneGPUDevice.get(device_id) to obtain the singleton for a given GPU.
    All tensors on that GPU share one allocator instance.
    """

    _instances: Dict[int, "OneGPUDevice"] = {}

    def __init__(self, device_id: int = 0, pool_bytes: int = 0):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        if device_id < 0 or device_id >= torch.cuda.device_count():
            raise ValueError(f"Invalid device_id: {device_id}")

        self.device_id = device_id
        self.pool_bytes = pool_bytes or 0

        if _USE_CPP:
            self.allocator = _CppAllocator(device_id, self.pool_bytes)
        else:
            from .utils.memory import OneGPUAllocator as _PyAllocator
            self.allocator = _PyAllocator(device_id=device_id, pool_bytes=self.pool_bytes)

    @classmethod
    def get(cls, device_id: int = 0, pool_bytes: int = 0) -> "OneGPUDevice":
        """Get or create the singleton device for this GPU."""
        if device_id not in cls._instances:
            cls._instances[device_id] = cls(device_id, pool_bytes)
        return cls._instances[device_id]

    @classmethod
    def reset_all(cls) -> None:
        """Destroy all singleton instances. Primarily for testing."""
        for dev in cls._instances.values():
            dev.allocator.clear()
        cls._instances.clear()

    @classmethod
    def current_device(cls) -> int:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        return torch.cuda.current_device()

    @classmethod
    def device_count(cls) -> int:
        return torch.cuda.device_count()

    # ── Tensor factory methods ───────────────────────

    def tensor(self, data: Any, dtype: Optional[torch.dtype] = None) -> "OneGPUTensor":
        """Create a tensor from Python data, copying into our allocator."""
        from .tensor import OneGPUTensor
        return OneGPUTensor.from_data(data, device=self, dtype=dtype)

    def empty(self, shape: tuple, dtype: torch.dtype = torch.float32) -> "OneGPUTensor":
        """Allocate an uninitialized tensor of given shape."""
        from .tensor import OneGPUTensor
        return OneGPUTensor.empty(shape, device=self, dtype=dtype)

    def from_torch(self, t: torch.Tensor) -> "OneGPUTensor":
        """Copy a torch tensor into our allocator."""
        from .tensor import OneGPUTensor
        return OneGPUTensor.from_torch(t, device=self)

    # ── Stats ────────────────────────────────────────

    def memory_info(self) -> Dict[str, int]:
        torch.cuda.set_device(self.device_id)
        stats = torch.cuda.memory_stats(self.device_id)
        return {
            "allocated_bytes": stats.get("allocated_bytes.all.current", 0),
            "reserved_bytes": stats.get("reserved_bytes.all.current", 0),
            "active_bytes": stats.get("active_bytes.all.current", 0),
            "inactive_split_bytes": stats.get("inactive_split_bytes.all.current", 0),
        }

    def stats(self) -> Dict[str, int]:
        return {
            "device_id": self.device_id,
            "allocated_bytes": self.allocator.allocated_bytes(),
            "free_bytes": self.allocator.free_bytes(),
            "total_bytes": self.allocator.total_bytes(),
        }

    def reset(self) -> None:
        torch.cuda.set_device(self.device_id)
        torch.cuda.empty_cache()
        self.allocator.clear()
