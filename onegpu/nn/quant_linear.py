"""
QuantLinear — drop-in replacement for Linear that stores weights in quantized form.

Interface is identical to Linear:
    layer = QuantLinear(qtensor, device)
    out   = layer(x)   # x: OneGPUTensor, out: OneGPUTensor

Dequantization happens on every forward pass (on-the-fly, on the GPU).
The dequantized fp16 weight is a temporary — it is NOT cached between calls,
so memory footprint stays low during single-token decode.

For CUDA graph capture (CapturedDecodeGraph), weight_as_torch(dtype) is called
ONCE during _extract_weights and the result is kept as a static fp16 tensor
baked into the graph — no dequantization overhead during graph replay.
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor
    from ..device import OneGPUDevice
    from .quant import QuantizedTensor


class QuantLinear:
    """
    Linear layer whose weight is stored in quantized form (Q4_0, Q4_K, …).

    Args:
        qtensor:  QuantizedTensor containing raw block data.
                  shape = (in_features, out_features) in GGUF order.
        device:   OneGPUDevice that owns the allocation.

    in_features  = qtensor.shape[0]   (GGUF ne0 = input dimension)
    out_features = qtensor.shape[1]   (GGUF ne1 = output dimension)
    """

    def __init__(
        self,
        qtensor: "QuantizedTensor",
        device: "OneGPUDevice",
    ):
        if len(qtensor.shape) != 2:
            raise ValueError(
                f"QuantLinear weight must be 2-D, got shape {qtensor.shape}"
            )
        self._qtensor     = qtensor
        self._device      = device
        self.in_features  = qtensor.shape[0]   # GGUF ne0
        self.out_features = qtensor.shape[1]   # GGUF ne1

    # ── Forward ───────────────────────────────────────────────────────────────

    def __call__(self, x: "OneGPUTensor") -> "OneGPUTensor":
        """
        y = x @ weight.T   (dequantize weight on the fly).

        Args:
            x: OneGPUTensor of shape (…, in_features).

        Returns:
            OneGPUTensor of shape (…, out_features).
        """
        from ..tensor import OneGPUTensor

        x_t    = x._torch_view()
        weight = self._qtensor.dequantize(dtype=x_t.dtype)   # (out, in) fp16/bf16
        out    = F.linear(x_t, weight)
        return OneGPUTensor.from_torch(out, device=x._device)

    # ── CUDA graph / weight extraction interface ───────────────────────────────

    def weight_as_torch(self, dtype: torch.dtype) -> torch.Tensor:
        """
        Return the dequantized weight as a (out_features, in_features) tensor.

        Called by CapturedDecodeGraph._extract_weights() to materialise a
        static fp16 copy of the weight before graph capture.
        """
        return self._qtensor.dequantize(dtype=dtype)

    # ── Repr ──────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"QuantLinear(in={self.in_features}, out={self.out_features}, "
            f"qtype={self._qtensor.qtype!r})"
        )
