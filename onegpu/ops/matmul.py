"""
Matrix multiplication op.

Output memory is allocated by our allocator. Torch computes
directly into our buffer via the out= parameter.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor


def matmul(a: "OneGPUTensor", b: "OneGPUTensor") -> "OneGPUTensor":
    """
    Matrix multiplication: a @ b.

    Supports:
      (n, m) @ (m, k) → (n, k)
      batched variants via torch broadcast rules

    Output is allocated in our allocator.
    """
    from ..tensor import OneGPUTensor, _contiguous_stride, _numel, _dtype_size

    if not isinstance(a, OneGPUTensor) or not isinstance(b, OneGPUTensor):
        raise TypeError("Operands must be OneGPUTensor")

    # Use torch to compute output shape (handles batched matmul)
    a_view = a._torch_view()
    b_view = b._torch_view()

    # Dry-run to get output shape without extra allocation:
    # torch.matmul doesn't support out= for all shapes, so we
    # compute the shape from the input dimensions directly.
    a_shape = a.shape
    b_shape = b.shape

    if len(a_shape) == 1 and len(b_shape) == 1:
        # dot product → scalar
        out_shape = ()
    elif len(a_shape) == 2 and len(b_shape) == 2:
        # (n, m) @ (m, k) → (n, k)
        out_shape = (a_shape[0], b_shape[1])
    elif len(a_shape) == 1 and len(b_shape) == 2:
        # (m,) @ (m, k) → (k,)
        out_shape = (b_shape[1],)
    elif len(a_shape) == 2 and len(b_shape) == 1:
        # (n, m) @ (m,) → (n,)
        out_shape = (a_shape[0],)
    else:
        # Batched matmul — use torch to figure out the shape
        dummy = torch.matmul(
            torch.empty(a_shape, device="meta"),
            torch.empty(b_shape, device="meta")
        )
        out_shape = tuple(dummy.shape)

    # Promote dtypes (e.g. float16 @ float32 → float32)
    out_dtype = torch.promote_types(a.dtype, b.dtype)
    out_stride = _contiguous_stride(out_shape)
    nbytes = _numel(out_shape) * _dtype_size(out_dtype)

    if nbytes == 0:
        # Scalar result (dot product)
        nbytes = _dtype_size(out_dtype)

    out_handle = a._device.allocator.allocate(nbytes)
    out_tensor = OneGPUTensor(out_handle, a._device, out_shape,
                              out_stride, out_dtype)

    # Cast inputs to the promoted dtype so torch.matmul sees uniform types.
    if a_view.dtype != out_dtype:
        a_view = a_view.to(out_dtype)
    if b_view.dtype != out_dtype:
        b_view = b_view.to(out_dtype)

    # For 1D×2D (vm), torch internally unsqueezes to (1,m)@(m,k)→(1,k) then
    # squeezes. Passing out=(k,) triggers a shape-mismatch resize. Use copy_
    # instead so the result shape is handled by torch before we write back.
    if len(a_shape) == 1 and len(b_shape) == 2:
        result = torch.matmul(a_view, b_view)
        out_tensor._torch_view().copy_(result)
    else:
        out_view = out_tensor._torch_view()
        torch.matmul(a_view, b_view, out=out_view)

    return out_tensor
