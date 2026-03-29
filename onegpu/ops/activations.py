"""
Activation ops: relu, gelu, sigmoid, softmax.

All allocate output in the oneGPU allocator. Torch handles compute.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor


def _unary_op(x: "OneGPUTensor", torch_fn, supports_out: bool = True) -> "OneGPUTensor":
    """
    Generic unary op allocator.

    If torch_fn supports out=, writes directly into our buffer.
    Otherwise computes into a temporary and copies.
    """
    from ..tensor import OneGPUTensor, _contiguous_stride, _numel, _dtype_size

    if not isinstance(x, _tensor_cls()):
        raise TypeError("Input must be OneGPUTensor")

    out_shape = x.shape
    out_dtype = x.dtype
    out_stride = _contiguous_stride(out_shape)
    nbytes = _numel(out_shape) * _dtype_size(out_dtype)

    out_handle = x._device.allocator.allocate(nbytes)
    out_tensor = OneGPUTensor(out_handle, x._device, out_shape,
                               out_stride, out_dtype)

    x_view = x._torch_view()
    if supports_out:
        torch_fn(x_view, out=out_tensor._torch_view())
    else:
        out_tensor._torch_view().copy_(torch_fn(x_view))

    return out_tensor


def _tensor_cls():
    from ..tensor import OneGPUTensor
    return OneGPUTensor


def relu(x: "OneGPUTensor") -> "OneGPUTensor":
    """Element-wise ReLU. Output lives in our allocator."""
    return _unary_op(x, torch.relu, supports_out=False)


def gelu(x: "OneGPUTensor") -> "OneGPUTensor":
    """Element-wise GELU. Output lives in our allocator."""
    return _unary_op(x, F.gelu, supports_out=False)


def sigmoid(x: "OneGPUTensor") -> "OneGPUTensor":
    """Element-wise sigmoid. Output lives in our allocator."""
    return _unary_op(x, torch.sigmoid, supports_out=True)


def softmax(x: "OneGPUTensor", dim: int) -> "OneGPUTensor":
    """
    Softmax along the given dimension.

    Args:
        x: Input tensor.
        dim: Dimension to apply softmax over.

    Output lives in our allocator with the same shape and dtype as x.
    """
    from ..tensor import OneGPUTensor, _contiguous_stride, _numel, _dtype_size

    if not isinstance(x, OneGPUTensor):
        raise TypeError("Input must be OneGPUTensor")

    ndim = len(x.shape)
    if not (-ndim <= dim < ndim):
        raise IndexError(
            f"Dimension out of range (expected in [{-ndim}, {ndim - 1}], got {dim})"
        )

    out_shape = x.shape
    out_dtype = x.dtype
    out_stride = _contiguous_stride(out_shape)
    nbytes = _numel(out_shape) * _dtype_size(out_dtype)

    out_handle = x._device.allocator.allocate(nbytes)
    out_tensor = OneGPUTensor(out_handle, x._device, out_shape,
                               out_stride, out_dtype)

    result = F.softmax(x._torch_view(), dim=dim)
    out_tensor._torch_view().copy_(result)

    return out_tensor
