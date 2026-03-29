"""
Reduction ops: sum, mean.

Both support dim=None (full reduction), dim=int, dim=tuple[int],
and keepdim=True/False. Output lives in the oneGPU allocator.
"""
from __future__ import annotations
from typing import Optional, Tuple, Union, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor


def _reduction_shape(
    input_shape: Tuple[int, ...],
    dim: Optional[Union[int, Tuple[int, ...]]],
    keepdim: bool,
) -> Tuple[int, ...]:
    """Compute output shape for a reduction."""
    ndim = len(input_shape)

    if dim is None:
        # Reduce all dims
        return (1,) * ndim if keepdim else ()

    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    # Normalise negative indices
    dims = frozenset(d % ndim for d in dims)

    if keepdim:
        return tuple(1 if i in dims else s for i, s in enumerate(input_shape))
    return tuple(s for i, s in enumerate(input_shape) if i not in dims)


def _reduce(
    x: "OneGPUTensor",
    torch_fn,
    dim: Optional[Union[int, Tuple[int, ...]]],
    keepdim: bool,
) -> "OneGPUTensor":
    from ..tensor import OneGPUTensor, _contiguous_stride, _numel, _dtype_size

    if not isinstance(x, OneGPUTensor):
        raise TypeError("Input must be OneGPUTensor")

    out_shape = _reduction_shape(x.shape, dim, keepdim)
    out_dtype = x.dtype
    out_stride = _contiguous_stride(out_shape)
    nbytes = _numel(out_shape) * _dtype_size(out_dtype)

    # Scalar result: allocate one element's worth of bytes
    if nbytes == 0:
        nbytes = _dtype_size(out_dtype)

    out_handle = x._device.allocator.allocate(nbytes)
    out_tensor = OneGPUTensor(out_handle, x._device, out_shape,
                               out_stride, out_dtype)

    x_view = x._torch_view()
    if dim is None:
        result = torch_fn(x_view)
    else:
        result = torch_fn(x_view, dim=dim, keepdim=keepdim)

    out_tensor._torch_view().copy_(result)
    return out_tensor


def sum(
    x: "OneGPUTensor",
    dim: Optional[Union[int, Tuple[int, ...]]] = None,
    keepdim: bool = False,
) -> "OneGPUTensor":
    """
    Sum of elements along dim (or all dims if dim=None).

    Args:
        x:       Input tensor.
        dim:     Dimension(s) to reduce. None reduces all.
        keepdim: If True, retains reduced dims as size 1.

    Output lives in our allocator.
    """
    return _reduce(x, torch.sum, dim, keepdim)


def mean(
    x: "OneGPUTensor",
    dim: Optional[Union[int, Tuple[int, ...]]] = None,
    keepdim: bool = False,
) -> "OneGPUTensor":
    """
    Mean of elements along dim (or all dims if dim=None).

    Args:
        x:       Input tensor.
        dim:     Dimension(s) to reduce. None reduces all.
        keepdim: If True, retains reduced dims as size 1.

    Output lives in our allocator.
    """
    return _reduce(x, torch.mean, dim, keepdim)
