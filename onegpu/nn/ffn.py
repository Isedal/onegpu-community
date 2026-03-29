"""
SwiGLU Feed-Forward Network for Llama-style transformers.

SwiGLU(x) = down_proj(silu(gate_proj(x)) * up_proj(x))

where * is element-wise multiplication.

Reference: "GLU Variants Improve Transformer" (Noam Shazeer, 2020)
Llama 3 uses SwiGLU with no bias and intermediate_size = 8/3 * hidden_size
(rounded to a multiple of 256).

Sharding note (Phase 4):
    gate_proj: column-parallel (split output = intermediate_size)
    up_proj:   column-parallel (split output = intermediate_size)
    down_proj: row-parallel    (split input  = intermediate_size)
    The element-wise multiply happens locally after gate/up; only down_proj
    needs an all_reduce in the row-parallel scheme.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor
    from .linear import Linear


class SwiGLUFFN:
    """
    SwiGLU feed-forward network.

    Args:
        gate_proj: Linear(hidden_size → intermediate_size), no bias.
        up_proj:   Linear(hidden_size → intermediate_size), no bias.
        down_proj: Linear(intermediate_size → hidden_size), no bias.
    """

    def __init__(
        self,
        gate_proj: "Linear",
        up_proj: "Linear",
        down_proj: "Linear",
    ):
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def __call__(self, x: "OneGPUTensor") -> "OneGPUTensor":
        """
        Args:
            x: (batch, seq_len, hidden_size)

        Returns:
            OneGPUTensor of shape (batch, seq_len, hidden_size).
        """
        from ..tensor import OneGPUTensor

        gate = self.gate_proj(x)   # (batch, seq_len, intermediate_size)
        up   = self.up_proj(x)     # (batch, seq_len, intermediate_size)

        # SwiGLU: silu(gate) * up — work in torch to fuse into one allocation
        gate_t = gate._torch_view()
        up_t   = up._torch_view()
        fused  = F.silu(gate_t) * up_t   # element-wise, same shape

        fused_og = OneGPUTensor.from_torch(fused, device=x._device)
        return self.down_proj(fused_og)

    def __repr__(self) -> str:
        return (
            f"SwiGLUFFN(hidden={self.down_proj.out_features}, "
            f"intermediate={self.gate_proj.out_features})"
        )
