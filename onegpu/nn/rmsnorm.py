"""
RMSNorm — Llama-style root mean square layer normalization.

Formula:  output = (x / rms(x)) * weight
          rms(x) = sqrt(mean(x^2) + eps)

No mean subtraction, no bias — just scale by a learned weight vector.
This is what Llama 1/2/3 and most modern open-source LLMs use instead of
the standard LayerNorm.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor


class RMSNorm:
    """
    Llama-style RMSNorm.

    Args:
        weight: Scale tensor of shape (dim,). Typically initialised to ones.
        eps:    Stability epsilon added inside the square root.

    Sharding note (Phase 4):
        weight is a REPLICATE tensor — each device holds the full scale vector.
        The normalisation itself is local (no cross-device communication needed).
    """

    def __init__(self, weight: "OneGPUTensor", eps: float = 1e-5):
        if len(weight.shape) != 1:
            raise ValueError(
                f"RMSNorm weight must be 1-D, got shape {weight.shape}"
            )
        self.weight = weight
        self.eps = eps
        self.dim: int = weight.shape[0]

    def __call__(self, x: "OneGPUTensor") -> "OneGPUTensor":
        from ..tensor import OneGPUTensor

        if not isinstance(x, OneGPUTensor):
            raise TypeError(f"Expected OneGPUTensor, got {type(x).__name__}")
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"RMSNorm dim mismatch: x.shape[-1]={x.shape[-1]}, "
                f"weight dim={self.dim}"
            )

        x_view = x._torch_view()
        # Cast weight to match x dtype (weights may be stored in fp16/bf16)
        w_view = self.weight._torch_view().to(x_view.dtype)

        out = F.rms_norm(x_view, (self.dim,), w_view, self.eps)

        return OneGPUTensor.from_torch(out, device=x._device)

    def __repr__(self) -> str:
        return f"RMSNorm(dim={self.dim}, eps={self.eps})"
