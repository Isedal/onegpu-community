"""
Communication layer for cross-GPU data movement.

Provides point-to-point transfers, collective operations, and
topology-aware transfer planning. Uses NCCL when available,
falls back to cudaMemcpyPeer / host-staged copies.

Single-GPU: all collectives are no-ops.
"""
from __future__ import annotations
from enum import Enum
from typing import List, Optional, TYPE_CHECKING
from dataclasses import dataclass
import ctypes

import torch

if TYPE_CHECKING:
    from .topology import Topology


class TransferMethod(Enum):
    PEER_MEMCPY = "PEER_MEMCPY"
    NCCL_SEND = "NCCL_SEND"
    STAGED_VIA_HOST = "STAGED_VIA_HOST"


class DataType(Enum):
    FLOAT32 = "FLOAT32"
    FLOAT16 = "FLOAT16"
    BFLOAT16 = "BFLOAT16"
    FLOAT64 = "FLOAT64"
    INT32 = "INT32"
    INT64 = "INT64"
    UINT8 = "UINT8"


class ReduceOp(Enum):
    SUM = "SUM"
    PROD = "PROD"
    MIN = "MIN"
    MAX = "MAX"


@dataclass
class TransferPlan:
    method: TransferMethod
    src_device: int
    dst_device: int
    intermediate_device: int  # -1 if direct
    estimated_time_us: float


# ── dtype mapping ────────────────────────────────────

_TORCH_TO_DTYPE = {
    torch.float32: DataType.FLOAT32,
    torch.float16: DataType.FLOAT16,
    torch.bfloat16: DataType.BFLOAT16,
    torch.float64: DataType.FLOAT64,
    torch.int32: DataType.INT32,
    torch.int64: DataType.INT64,
    torch.uint8: DataType.UINT8,
}

_DTYPE_SIZES = {
    DataType.FLOAT32: 4,
    DataType.FLOAT16: 2,
    DataType.BFLOAT16: 2,
    DataType.FLOAT64: 8,
    DataType.INT32: 4,
    DataType.INT64: 8,
    DataType.UINT8: 1,
}

# PCIe threshold: prefer NCCL over peer memcpy for large transfers
_NCCL_PCIE_THRESHOLD = 4 * 1024 * 1024  # 4 MB


# ── cudart bindings ──────────────────────────────────

def _load_cudart():
    try:
        return ctypes.CDLL("cudart64_12.dll")
    except OSError:
        try:
            return ctypes.CDLL("cudart64_11.dll")
        except OSError:
            return ctypes.CDLL("libcudart.so")


def _cuda_memcpy_peer_sync(dst: int, dst_dev: int,
                            src: int, src_dev: int,
                            nbytes: int) -> None:
    """cudaMemcpyPeer (synchronous) between two devices."""
    cudart = _load_cudart()
    cudart.cudaMemcpyPeer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_size_t
    ]
    cudart.cudaMemcpyPeer.restype = ctypes.c_int
    err = cudart.cudaMemcpyPeer(dst, dst_dev, src, src_dev, nbytes)
    if err != 0:
        raise RuntimeError(f"cudaMemcpyPeer failed with error {err}")


def _cuda_memcpy(dst: int, src: int, nbytes: int, kind: int) -> None:
    cudart = _load_cudart()
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_int]
    cudart.cudaMemcpy.restype = ctypes.c_int
    err = cudart.cudaMemcpy(dst, src, nbytes, kind)
    if err != 0:
        raise RuntimeError(f"cudaMemcpy (kind={kind}) failed with error {err}")


def _cuda_malloc_host(nbytes: int) -> int:
    """Allocate pinned host memory, return pointer as int."""
    cudart = _load_cudart()
    ptr = ctypes.c_void_p()
    cudart.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                     ctypes.c_size_t, ctypes.c_uint]
    cudart.cudaHostAlloc.restype = ctypes.c_int
    err = cudart.cudaHostAlloc(ctypes.byref(ptr), nbytes, 0)
    if err != 0:
        raise RuntimeError(f"cudaHostAlloc failed with error {err}")
    return ptr.value


def _cuda_free_host(ptr: int) -> None:
    cudart = _load_cudart()
    cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
    cudart.cudaFreeHost.restype = ctypes.c_int
    cudart.cudaFreeHost(ptr)


# ── CommLayer ────────────────────────────────────────

class CommLayer:
    """
    Communication layer for cross-GPU data transfers and collectives.

    Single-GPU: point-to-point becomes device-local memcpy, collectives are no-ops.
    Multi-GPU: uses cudaMemcpyPeer for direct transfers, host staging as fallback.
    NCCL collectives are available only via the C++ backend.
    """

    def __init__(self, device_ids: List[int], topology: Topology,
                 timeout_seconds: float = 30.0):
        # Initialize before any validation so __del__ is always safe.
        self._staging_ptr: Optional[int] = None
        self._staging_size: int = 0

        if not device_ids:
            raise ValueError("device_ids must not be empty")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        self._device_ids = list(device_ids)
        self._n = len(device_ids)
        self._topology = topology
        self._timeout_seconds = timeout_seconds
        self._id_to_idx = {did: i for i, did in enumerate(device_ids)}

    def __del__(self):
        if self._staging_ptr is not None:
            try:
                _cuda_free_host(self._staging_ptr)
            except Exception:
                pass

    # ── Transfer planning ────────────────────────────

    def plan_transfer(self, src: int, dst: int, nbytes: int) -> TransferPlan:
        """Choose the best transfer method based on topology and size."""
        if src == dst:
            return TransferPlan(
                method=TransferMethod.PEER_MEMCPY,
                src_device=src, dst_device=dst,
                intermediate_device=-1,
                estimated_time_us=0.0,
            )

        from .topology import LinkType
        lt = self._topology.link_type(src, dst)
        bw = self._topology.bandwidth(src, dst)
        lat = self._topology.latency(src, dst)

        def _estimate(bw_gbps: float, latency_us: float) -> float:
            if bw_gbps <= 0:
                return 1e9
            return latency_us + (nbytes / (bw_gbps * 1e3))

        if lt == LinkType.SAME_DEVICE:
            method = TransferMethod.PEER_MEMCPY
            est = _estimate(bw, lat)
        elif lt == LinkType.NVLINK:
            method = TransferMethod.PEER_MEMCPY
            est = _estimate(bw, lat)
        elif lt == LinkType.PCIE:
            if nbytes >= _NCCL_PCIE_THRESHOLD:
                method = TransferMethod.NCCL_SEND
            else:
                method = TransferMethod.PEER_MEMCPY
            est = _estimate(bw, lat)
        elif lt == LinkType.QPI_OR_SOCKET:
            method = TransferMethod.STAGED_VIA_HOST
            est = _estimate(bw, lat) * 2.0
        else:  # UNREACHABLE
            method = TransferMethod.STAGED_VIA_HOST
            est = 1e9

        return TransferPlan(
            method=method,
            src_device=src, dst_device=dst,
            intermediate_device=-1,
            estimated_time_us=est,
        )

    # ── Point-to-point ───────────────────────────────

    def copy_peer(self, src_ptr: int, src_device: int,
                  dst_ptr: int, dst_device: int,
                  nbytes: int) -> None:
        """Copy data between GPUs using the best available method."""
        if nbytes == 0:
            return

        plan = self.plan_transfer(src_device, dst_device, nbytes)

        if plan.method == TransferMethod.STAGED_VIA_HOST:
            self._copy_staged(src_ptr, src_device, dst_ptr, dst_device, nbytes)
        else:
            # PEER_MEMCPY and NCCL_SEND both fall back to peer memcpy
            # in the Python layer (NCCL P2P requires the C++ backend)
            if src_device == dst_device:
                _cuda_memcpy(dst_ptr, src_ptr, nbytes, 3)  # D2D
            else:
                _cuda_memcpy_peer_sync(dst_ptr, dst_device,
                                       src_ptr, src_device, nbytes)

    def send(self, src_ptr: int, nbytes: int,
             src_device: int, dst_device: int,
             dst_ptr: int) -> None:
        """Explicit send — alias for copy_peer."""
        self.copy_peer(src_ptr, src_device, dst_ptr, dst_device, nbytes)

    def transfer_tensor(self, tensor: "OneGPUTensor",
                        dst_device: int) -> "OneGPUTensor":
        """
        Transfer a OneGPUTensor to another device.
        Returns a new tensor on the destination device.
        """
        from .device import OneGPUDevice
        from .tensor import OneGPUTensor

        if tensor.device_id == dst_device:
            return tensor

        target = OneGPUDevice.get(dst_device)
        nbytes = tensor.nbytes
        new_handle = target.allocator.allocate(nbytes)
        dst_ptr = target.allocator.data_ptr(new_handle)

        self.copy_peer(tensor.data_ptr, tensor.device_id,
                       dst_ptr, dst_device, nbytes)

        from .tensor import _contiguous_stride
        return OneGPUTensor(new_handle, target,
                            tensor.shape, _contiguous_stride(tensor.shape),
                            tensor.dtype)

    # ── Collectives (Python fallback) ────────────────
    # These are simple single-GPU implementations.
    # Multi-GPU collectives require the C++ NCCL backend.

    def all_reduce(self, tensors: List["OneGPUTensor"],
                   op: ReduceOp = ReduceOp.SUM) -> None:
        """
        In-place all-reduce across devices.
        Single-GPU: no-op (tensor already holds the result).
        Multi-GPU: requires C++ backend with NCCL.
        """
        if self._n <= 1:
            return
        raise RuntimeError(
            "Multi-GPU all_reduce requires the C++ backend with NCCL. "
            "Build with -DONEGPU_USE_NCCL=ON."
        )

    def all_gather(self, send_tensors: List["OneGPUTensor"],
                   recv_tensors: List["OneGPUTensor"]) -> None:
        """
        All-gather: each device sends its chunk, receives all chunks.
        Single-GPU: copies send to recv.
        """
        if self._n <= 1:
            if send_tensors and recv_tensors:
                nbytes = send_tensors[0].nbytes
                _cuda_memcpy(recv_tensors[0].data_ptr,
                             send_tensors[0].data_ptr, nbytes, 3)
            return
        raise RuntimeError(
            "Multi-GPU all_gather requires the C++ backend with NCCL."
        )

    def reduce_scatter(self, send_tensors: List["OneGPUTensor"],
                       recv_tensors: List["OneGPUTensor"],
                       op: ReduceOp = ReduceOp.SUM) -> None:
        """
        Reduce-scatter across devices.
        Single-GPU: copies send to recv.
        """
        if self._n <= 1:
            if send_tensors and recv_tensors:
                nbytes = recv_tensors[0].nbytes
                _cuda_memcpy(recv_tensors[0].data_ptr,
                             send_tensors[0].data_ptr, nbytes, 3)
            return
        raise RuntimeError(
            "Multi-GPU reduce_scatter requires the C++ backend with NCCL."
        )

    def broadcast(self, tensor: "OneGPUTensor", root: int = 0) -> None:
        """
        Broadcast from root to all devices.
        Single-GPU: no-op.
        """
        if self._n <= 1:
            return
        raise RuntimeError(
            "Multi-GPU broadcast requires the C++ backend with NCCL."
        )

    # ── Query ────────────────────────────────────────

    def nccl_available(self) -> bool:
        return False  # Python fallback never has NCCL

    def device_count(self) -> int:
        return self._n

    def device_ids(self) -> List[int]:
        return list(self._device_ids)

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @timeout_seconds.setter
    def timeout_seconds(self, value: float) -> None:
        if value <= 0:
            raise ValueError("timeout must be > 0")
        self._timeout_seconds = value

    # ── Internal ─────────────────────────────────────

    def _ensure_staging(self, nbytes: int) -> None:
        if self._staging_size >= nbytes:
            return
        if self._staging_ptr is not None:
            _cuda_free_host(self._staging_ptr)
        self._staging_ptr = _cuda_malloc_host(nbytes)
        self._staging_size = nbytes

    def _copy_staged(self, src_ptr: int, src_dev: int,
                     dst_ptr: int, dst_dev: int,
                     nbytes: int) -> None:
        """GPU → pinned host → GPU transfer."""
        self._ensure_staging(nbytes)
        # D2H
        _cuda_memcpy(self._staging_ptr, src_ptr, nbytes, 2)
        # H2D
        _cuda_memcpy(dst_ptr, self._staging_ptr, nbytes, 1)
