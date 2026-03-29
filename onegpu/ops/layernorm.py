"""
Layer normalization op.

Output memory is allocated by our allocator. Uses
torch.nn.functional.layer_norm for compute.
"""
from __future__ import annotations
from typing import Tuple, Optional, TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor


def layernorm(x: "OneGPUTensor",
              normalized_shape: Tuple[int, ...],
              weight: Optional["OneGPUTensor"] = None,
              bias: Optional["OneGPUTensor"] = None,
              eps: float = 1e-5) -> "OneGPUTensor":
    """
    Layer normalization.

    Args:
        x: Input tensor.
        normalized_shape: Shape over which to normalize (trailing dims).
        weight: Optional scale parameter (same shape as normalized_shape).
        bias: Optional bias parameter (same shape as normalized_shape).
        eps: Epsilon for numerical stability.

    Output is allocated in our allocator.
    """
    from ..tensor import OneGPUTensor, _contiguous_stride, _numel, _dtype_size

    if not isinstance(x, OneGPUTensor):
        raise TypeError("Input must be OneGPUTensor")

    # Allocate output in our allocator (same shape as input)
    out_shape = x.shape
    out_stride = _contiguous_stride(out_shape)
    nbytes = _numel(out_shape) * _dtype_size(x.dtype)

    out_handle = x._device.allocator.allocate(nbytes)
    out_tensor = OneGPUTensor(out_handle, x._device, out_shape,
                              out_stride, x.dtype)

    # Get torch views. weight and bias must match x's dtype for F.layer_norm.
    x_view = x._torch_view()
    w_view = weight._torch_view().to(x.dtype) if weight is not None else None
    b_view = bias._torch_view().to(x.dtype) if bias is not None else None

    # Compute layernorm into a temporary, then copy to our output.
    # F.layer_norm doesn't support out=, so we compute then copy.
    result = F.layer_norm(x_view, normalized_shape,
                          weight=w_view, bias=b_view, eps=eps)

    out_view = out_tensor._torch_view()
    out_view.copy_(result)

    return out_tensor
