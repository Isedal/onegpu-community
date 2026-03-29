"""
Element-wise ops: add, mul, sub.

All output memory is allocated by our allocator. Torch is used only
for compute via the `out=` parameter, writing directly into our buffer.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor


def _check_binary(a: "OneGPUTensor", b: "OneGPUTensor") -> None:
    if not isinstance(a, _tensor_cls()) or not isinstance(b, _tensor_cls()):
        raise TypeError("Operands must be OneGPUTensor")


def _tensor_cls():
    from ..tensor import OneGPUTensor
    return OneGPUTensor


def _elementwise_op(a: "OneGPUTensor", b: "OneGPUTensor",
                    torch_op) -> "OneGPUTensor":
    """
    Generic elementwise binary op.

    1. Allocate output in our allocator (same shape as broadcast result)
    2. Get torch views of a, b, and output
    3. Compute via torch_op(..., out=output_view)
    4. Return our tensor wrapping the output allocation
    """
    from ..tensor import OneGPUTensor, _contiguous_stride, _numel, _dtype_size

    _check_binary(a, b)

    # Compute output shape via torch broadcast rules
    out_shape = torch.broadcast_shapes(a.shape, b.shape)
    # Promote dtypes following PyTorch rules (e.g. float16 + float32 → float32)
    out_dtype = torch.promote_types(a.dtype, b.dtype)
    out_stride = _contiguous_stride(out_shape)
    nbytes = _numel(out_shape) * _dtype_size(out_dtype)

    # Allocate output in our allocator
    out_handle = a._device.allocator.allocate(nbytes)
    out_tensor = OneGPUTensor(out_handle, a._device, out_shape,
                              out_stride, out_dtype)

    # Get torch views and compute with out= parameter
    a_view = a._torch_view()
    b_view = b._torch_view()
    out_view = out_tensor._torch_view()
    torch_op(a_view, b_view, out=out_view)

    return out_tensor


def add(a: "OneGPUTensor", b: "OneGPUTensor") -> "OneGPUTensor":
    """Element-wise addition. Output lives in our allocator."""
    return _elementwise_op(a, b, torch.add)


def mul(a: "OneGPUTensor", b: "OneGPUTensor") -> "OneGPUTensor":
    """Element-wise multiplication. Output lives in our allocator."""
    return _elementwise_op(a, b, torch.mul)


def sub(a: "OneGPUTensor", b: "OneGPUTensor") -> "OneGPUTensor":
    """Element-wise subtraction. Output lives in our allocator."""
    return _elementwise_op(a, b, torch.sub)
