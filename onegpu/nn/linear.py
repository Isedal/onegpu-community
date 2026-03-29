"""
Linear layer for transformer models.

y = x @ weight.T  (+ optional bias)

weight shape follows the PyTorch convention: (out_features, in_features).
Most Llama linear layers have no bias.

Sharding note (Phase 4):
    Row-parallel:    weight sharded on dim 0 (out_features), outputs cat'd
    Column-parallel: weight sharded on dim 1 (in_features), outputs all_reduce'd
    Both are achieved by replacing self.weight with a ShardedTensor in Phase 4.
    The __call__ logic is unchanged — matmul dispatches through OpDispatcher.
"""
from __future__ import annotations
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor


class Linear:
    """
    Linear transformation: y = x @ weight.T [+ bias].

    Args:
        weight: Tensor of shape (out_features, in_features).
        bias:   Optional tensor of shape (out_features,).
    """

    def __init__(
        self,
        weight: "OneGPUTensor",
        bias: Optional["OneGPUTensor"] = None,
    ):
        if len(weight.shape) != 2:
            raise ValueError(
                f"Linear weight must be 2-D (out_features, in_features), "
                f"got shape {weight.shape}"
            )
        if bias is not None:
            if len(bias.shape) != 1 or bias.shape[0] != weight.shape[0]:
                raise ValueError(
                    f"Linear bias shape {bias.shape} incompatible with "
                    f"weight shape {weight.shape}"
                )
        self.weight = weight
        self.bias = bias
        self.in_features: int = weight.shape[1]
        self.out_features: int = weight.shape[0]

    def __call__(self, x: "OneGPUTensor") -> "OneGPUTensor":
        from ..ops import matmul, add
        from ..tensor import OneGPUTensor

        if not isinstance(x, OneGPUTensor):
            raise TypeError(f"Expected OneGPUTensor, got {type(x).__name__}")
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Input last dim {x.shape[-1]} != in_features {self.in_features}"
            )

        # weight: (out, in) → transpose → (in, out)
        # matmul: (..., in) @ (in, out) → (..., out)
        out = matmul(x, self.weight.transpose(0, 1))

        if self.bias is not None:
            out = add(out, self.bias)

        return out

    def weight_as_torch(self, dtype: "torch.dtype") -> "torch.Tensor":
        """
        Return the weight as a (out_features, in_features) torch.Tensor.

        Used by CapturedDecodeGraph._extract_weights() to materialise static
        weight copies before CUDA graph capture.  QuantLinear overrides this
        method to perform dequantization instead.
        """
        import torch
        return self.weight._torch_view().to(dtype)

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None})"
        )
