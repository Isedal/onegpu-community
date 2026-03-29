from __future__ import annotations
from typing import Optional, Any, Tuple, TYPE_CHECKING
import threading

import torch
import ctypes

if TYPE_CHECKING:
    from .device import OneGPUDevice


class RefCount:
    """Thread-safe reference counter for shared allocations."""

    def __init__(self):
        self._count = 0
        self._lock = threading.Lock()

    def incref(self) -> int:
        with self._lock:
            self._count += 1
            return self._count

    def decref(self) -> int:
        with self._lock:
            self._count -= 1
            return self._count

    @property
    def count(self) -> int:
        return self._count


def _dtype_size(dtype: torch.dtype) -> int:
    """Return byte size of a single element of the given dtype."""
    return torch.tensor([], dtype=dtype).element_size()


def _numel(shape: Tuple[int, ...]) -> int:
    r = 1
    for s in shape:
        r *= s
    return r


def _contiguous_stride(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """Compute C-contiguous strides (in elements) for a shape."""
    ndim = len(shape)
    if ndim == 0:
        return ()
    stride = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        stride[i] = stride[i + 1] * shape[i + 1]
    return tuple(stride)


def _is_contiguous(shape: Tuple[int, ...], stride: Tuple[int, ...]) -> bool:
    return stride == _contiguous_stride(shape)


def _compute_reshape(old_shape: Tuple[int, ...], old_stride: Tuple[int, ...],
                     new_shape: Tuple[int, ...]) -> Tuple[Tuple[int, ...], Optional[Tuple[int, ...]]]:
    """
    Attempt to compute new strides for a reshape without copy.
    Returns (new_shape, new_stride) if possible, (new_shape, None) if copy needed.
    """
    new_shape_list = list(new_shape)
    neg_idx = None
    known_prod = 1
    for i, s in enumerate(new_shape_list):
        if s == -1:
            if neg_idx is not None:
                raise ValueError("Only one dimension can be -1")
            neg_idx = i
        else:
            known_prod *= s
    if neg_idx is not None:
        total = _numel(old_shape)
        if known_prod == 0:
            raise ValueError("Cannot reshape: zero in shape with -1")
        new_shape_list[neg_idx] = total // known_prod
    resolved = tuple(new_shape_list)

    if _numel(old_shape) != _numel(resolved):
        raise ValueError(f"Cannot reshape {old_shape} to {resolved}: "
                         f"element count mismatch ({_numel(old_shape)} vs {_numel(resolved)})")

    if _is_contiguous(old_shape, old_stride):
        return resolved, _contiguous_stride(resolved)
    return resolved, None


def _load_cudart():
    """Load the CUDA runtime library."""
    try:
        return ctypes.CDLL("cudart64_12.dll")
    except OSError:
        try:
            return ctypes.CDLL("cudart64_11.dll")
        except OSError:
            return ctypes.CDLL("libcudart.so")


def _cuda_memcpy(dst: int, src: int, nbytes: int, kind: int) -> None:
    """Generic cudaMemcpy wrapper. kind: 1=H2D, 2=D2H, 3=D2D."""
    cudart = _load_cudart()
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_int]
    cudart.cudaMemcpy.restype = ctypes.c_int
    err = cudart.cudaMemcpy(dst, src, nbytes, kind)
    if err != 0:
        kind_names = {1: "H2D", 2: "D2H", 3: "D2D"}
        raise RuntimeError(f"cudaMemcpy {kind_names.get(kind, kind)} failed with error {err}")


def _cuda_memcpy_host_to_device(dst: int, src: int, nbytes: int) -> None:
    _cuda_memcpy(dst, src, nbytes, 1)


def _cuda_memcpy_device_to_host(dst: int, src: int, nbytes: int) -> None:
    _cuda_memcpy(dst, src, nbytes, 2)


def _cuda_memcpy_device_to_device(dst: int, src: int, nbytes: int) -> None:
    _cuda_memcpy(dst, src, nbytes, 3)


class OneGPUTensor:
    """
    Handle-based tensor backed by the oneGPU allocator.

    Memory is owned by the allocator. Views (reshape, view) share the same
    handle via reference counting. When the last reference drops, the
    allocation is freed.
    """

    def __init__(self, handle: int, device: OneGPUDevice,
                 shape: Tuple[int, ...], stride: Tuple[int, ...],
                 dtype: torch.dtype,
                 offset: int = 0,
                 base: Optional[OneGPUTensor] = None):
        self._handle = handle
        self._device = device
        self._shape = shape
        self._stride = stride
        self._dtype = dtype
        self._offset = offset

        if base is not None:
            self._base = base
            self._refcount = base._refcount
        else:
            self._base = None
            self._refcount = RefCount()
        self._refcount.incref()

    # ── Factory methods ──────────────────────────────

    @classmethod
    def from_data(cls, data: Any, device: OneGPUDevice,
                  dtype: Optional[torch.dtype] = None) -> OneGPUTensor:
        """Create a tensor from Python data (list, numpy array, scalar)."""
        dtype = dtype or torch.float32
        if isinstance(data, torch.Tensor):
            cpu_tensor = data.detach().cpu().to(dtype=dtype).contiguous()
        else:
            cpu_tensor = torch.tensor(data, dtype=dtype).contiguous()

        shape = tuple(cpu_tensor.shape)
        stride = _contiguous_stride(shape)
        nbytes = cpu_tensor.nbytes

        if nbytes == 0:
            raise ValueError("Cannot create zero-size tensor")

        handle = device.allocator.allocate(nbytes)
        dst_ptr = device.allocator.data_ptr(handle)
        src_ptr = cpu_tensor.data_ptr()

        _cuda_memcpy_host_to_device(dst_ptr, src_ptr, nbytes)

        return cls(handle, device, shape, stride, dtype)

    @classmethod
    def empty(cls, shape: Tuple[int, ...], device: OneGPUDevice,
              dtype: torch.dtype = torch.float32) -> OneGPUTensor:
        """Allocate uninitialized tensor."""
        stride = _contiguous_stride(shape)
        nbytes = _numel(shape) * _dtype_size(dtype)
        if nbytes == 0:
            raise ValueError("Cannot create zero-size tensor")
        handle = device.allocator.allocate(nbytes)
        return cls(handle, device, shape, stride, dtype)

    @classmethod
    def from_torch(cls, t: torch.Tensor, device: OneGPUDevice) -> OneGPUTensor:
        """Copy a torch tensor into our allocator."""
        t_contig = t.detach().contiguous()
        shape = tuple(t_contig.shape)
        stride = _contiguous_stride(shape)
        dtype = t_contig.dtype
        nbytes = t_contig.nbytes

        if nbytes == 0:
            raise ValueError("Cannot create zero-size tensor")

        handle = device.allocator.allocate(nbytes)
        dst_ptr = device.allocator.data_ptr(handle)

        if t_contig.is_cuda:
            _cuda_memcpy_device_to_device(dst_ptr, t_contig.data_ptr(), nbytes)
        else:
            _cuda_memcpy_host_to_device(dst_ptr, t_contig.data_ptr(), nbytes)

        return cls(handle, device, shape, stride, dtype)

    # ── Properties ───────────────────────────────────

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self._device.device_id)

    @property
    def device_id(self) -> int:
        return self._device.device_id

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def stride(self) -> Tuple[int, ...]:
        return self._stride

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def nbytes(self) -> int:
        return _numel(self._shape) * _dtype_size(self._dtype)

    @property
    def data_ptr(self) -> int:
        return self._device.allocator.data_ptr(self._handle) + self._offset

    @property
    def is_contiguous(self) -> bool:
        return _is_contiguous(self._shape, self._stride)

    # ── Lifecycle ────────────────────────────────────

    def __del__(self):
        count = self._refcount.decref()
        if count == 0 and self._base is None:
            try:
                self._device.allocator.free(self._handle)
            except Exception:
                pass  # Allocator may already be destroyed at shutdown

    # ── View operations (no allocation) ──────────────

    def reshape(self, *shape: int) -> OneGPUTensor:
        """Returns a view if contiguous, otherwise copies."""
        new_shape, new_stride = _compute_reshape(self._shape, self._stride, shape)
        if new_stride is not None:
            return OneGPUTensor(self._handle, self._device,
                                new_shape, new_stride, self._dtype,
                                offset=self._offset, base=self._root())
        else:
            return self.contiguous().reshape(*shape)

    def view(self, *shape: int) -> OneGPUTensor:
        """View — must be contiguous, raises otherwise."""
        new_shape, new_stride = _compute_reshape(self._shape, self._stride, shape)
        if new_stride is None:
            raise RuntimeError("view requires contiguous tensor")
        return OneGPUTensor(self._handle, self._device,
                            new_shape, new_stride, self._dtype,
                            offset=self._offset, base=self._root())

    def contiguous(self) -> OneGPUTensor:
        """Return self if already contiguous, otherwise clone."""
        if self.is_contiguous:
            return self
        return self.clone()

    def transpose(self, dim0: int, dim1: int) -> OneGPUTensor:
        """
        Return a view with dim0 and dim1 swapped. Zero-copy.

        Negative dimensions are supported.
        """
        ndim = len(self._shape)
        if ndim == 0:
            raise RuntimeError("Cannot transpose a scalar tensor")
        # Normalise negative indices
        if dim0 < 0:
            dim0 += ndim
        if dim1 < 0:
            dim1 += ndim
        if not (0 <= dim0 < ndim and 0 <= dim1 < ndim):
            raise IndexError(
                f"Dimension out of range for shape {self._shape}"
            )
        new_shape = list(self._shape)
        new_stride = list(self._stride)
        new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]
        new_stride[dim0], new_stride[dim1] = new_stride[dim1], new_stride[dim0]
        return OneGPUTensor(self._handle, self._device,
                            tuple(new_shape), tuple(new_stride), self._dtype,
                            offset=self._offset, base=self._root())

    # ── Copy operations ──────────────────────────────

    def clone(self) -> OneGPUTensor:
        """Deep copy — new allocation, new handle."""
        nbytes = self.nbytes
        new_handle = self._device.allocator.allocate(nbytes)
        dst_ptr = self._device.allocator.data_ptr(new_handle)
        _cuda_memcpy_device_to_device(dst_ptr, self.data_ptr, nbytes)
        return OneGPUTensor(new_handle, self._device,
                            self._shape, _contiguous_stride(self._shape),
                            self._dtype)

    def cpu(self) -> torch.Tensor:
        """Copy to CPU as a torch.Tensor."""
        if not self.is_contiguous:
            # Non-contiguous (e.g. transposed): let torch gather elements
            # correctly before the D2H transfer.
            return self._torch_view().contiguous().cpu()
        t = torch.empty(self._shape, dtype=self._dtype, device="cpu")
        _cuda_memcpy_device_to_host(t.data_ptr(), self.data_ptr, t.nbytes)
        return t

    def cuda(self) -> OneGPUTensor:
        """No-op — already on GPU."""
        return self

    def to(self, device_id: int = None, *,
           dtype: torch.dtype = None) -> OneGPUTensor:
        """
        Move to another GPU and/or cast to another dtype.

        Examples::

            t.to(device_id=1)              # move GPU
            t.to(dtype=torch.float16)      # cast dtype
            t.to(device_id=1, dtype=torch.float16)  # both
        """
        result = self

        if dtype is not None and dtype != result._dtype:
            nbytes = _numel(result._shape) * _dtype_size(dtype)
            new_handle = result._device.allocator.allocate(nbytes)
            out = OneGPUTensor(new_handle, result._device,
                               result._shape, _contiguous_stride(result._shape),
                               dtype)
            out._torch_view().copy_(result._torch_view().to(dtype))
            result = out

        if device_id is not None and device_id != result._device.device_id:
            from .device import OneGPUDevice
            target = OneGPUDevice.get(device_id)
            result = OneGPUTensor.from_torch(result.to_torch(), device=target)

        return result

    # ── Torch interop ────────────────────────────────

    def _torch_view(self) -> torch.Tensor:
        """
        Zero-copy torch.Tensor pointing at our allocator memory.

        The returned tensor is valid only while this OneGPUTensor
        (or a view of it) is alive. Do not let it outlive the allocation.

        INTERNAL: used by ops to compute directly into our buffers.
        """
        # Python allocator exposes the backing torch.uint8 tensor.
        # We reinterpret its bytes as the target dtype and use as_strided
        # to handle arbitrary shapes and strides without copying.
        if hasattr(self._device.allocator, 'backing_tensor'):
            backing = self._device.allocator.backing_tensor(self._handle)
            base = backing.view(self._dtype)
            elem_offset = self._offset // _dtype_size(self._dtype)
            return torch.as_strided(base, self._shape, self._stride, elem_offset)

        # C++ allocator: use from_blob with the raw CUDA pointer (int).
        return torch.from_blob(
            self.data_ptr,
            size=self._shape,
            strides=self._stride,
            dtype=self._dtype,
            device=self.device,
        )

    def to_torch(self) -> torch.Tensor:
        """Convert to a torch.Tensor (copies data to a torch-managed allocation)."""
        t = torch.empty(self._shape, dtype=self._dtype, device=self.device)
        _cuda_memcpy_device_to_device(t.data_ptr(), self.data_ptr, t.nbytes)
        return t

    def data(self) -> torch.Tensor:
        """Compatibility method — returns torch tensor of data."""
        return self.to_torch()

    # ── Arithmetic ops ───────────────────────────────
    # Dunder methods forward to the ops module which handles
    # allocation and compute properly.

    def __add__(self, other: OneGPUTensor) -> OneGPUTensor:
        from .ops.basic import add
        return add(self, other)

    def __mul__(self, other: OneGPUTensor) -> OneGPUTensor:
        from .ops.basic import mul
        return mul(self, other)

    def __sub__(self, other: OneGPUTensor) -> OneGPUTensor:
        from .ops.basic import sub
        return sub(self, other)

    def matmul(self, other: OneGPUTensor) -> OneGPUTensor:
        from .ops.matmul import matmul
        return matmul(self, other)

    def add_(self, other: OneGPUTensor) -> OneGPUTensor:
        """
        In-place addition. Writes directly into this tensor's allocation.

        Requires identical dtypes — cast explicitly before calling if needed.
        Returns self.
        """
        if not isinstance(other, OneGPUTensor):
            raise TypeError("Operand must be OneGPUTensor")
        if self._dtype != other._dtype:
            raise TypeError(
                f"In-place add_ requires matching dtypes, "
                f"got {self._dtype} and {other._dtype}"
            )
        self._torch_view().add_(other._torch_view())
        return self

    def mul_(self, other: OneGPUTensor) -> OneGPUTensor:
        """
        In-place multiplication. Writes directly into this tensor's allocation.

        Requires identical dtypes — cast explicitly before calling if needed.
        Returns self.
        """
        if not isinstance(other, OneGPUTensor):
            raise TypeError("Operand must be OneGPUTensor")
        if self._dtype != other._dtype:
            raise TypeError(
                f"In-place mul_ requires matching dtypes, "
                f"got {self._dtype} and {other._dtype}"
            )
        self._torch_view().mul_(other._torch_view())
        return self

    # ── Internal helpers ─────────────────────────────

    def _root(self) -> OneGPUTensor:
        return self._base if self._base is not None else self

    def __repr__(self) -> str:
        return (f"OneGPUTensor(shape={self._shape}, dtype={self._dtype}, "
                f"device=cuda:{self._device.device_id}, "
                f"handle=0x{self._handle:016x})")
