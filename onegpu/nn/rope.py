"""
Rotary Position Embedding (RoPE) for transformer attention.

Implements the Llama 3 variant:
  - theta = 500_000.0  (Llama 1/2 used 10_000; Llama 3 raised it for longer context)
  - Applied to Q and K tensors before computing attention scores
  - cos/sin tables precomputed once and stored as OneGPUTensors

The rotation is applied as:
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin

where rotate_half(x) = concat([-x[..., dim/2:], x[..., :dim/2]], dim=-1)

This formulation is equivalent to complex-number rotation but avoids
torch.view_as_complex, making it compatible with fp16/bf16 and easier to shard.
"""
from __future__ import annotations
from typing import Tuple, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor
    from ..device import OneGPUDevice


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate tensor by negating and swapping its two halves along the last dim."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Apply RoPE to a single tensor.

    x:   (..., seq_len, head_dim)
    cos: (seq_len, head_dim)   — broadcast over leading batch/head dims
    sin: (seq_len, head_dim)
    """
    return (x * cos) + (_rotate_half(x) * sin)


class RotaryEmbedding:
    """
    Precomputed RoPE cosine/sine frequency tables.

    The tables are stored as OneGPUTensors in fp32.  At apply() time they are
    cast to match the dtype of the Q/K tensors being rotated.

    Args:
        dim:         Head dimension (head_dim), NOT the full model hidden size.
        max_seq_len: Maximum sequence length to precompute tables for.
        device:      OneGPUDevice that owns the frequency tables.
        theta:       RoPE base frequency.  Llama 3 default: 500_000.0.

    Sharding note (Phase 4):
        The cos/sin tables are REPLICATE tensors — each device holds a full copy.
        The apply() call is purely local; no communication needed.
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int,
        device: "OneGPUDevice",
        theta: float = 500_000.0,
    ):
        from ..tensor import OneGPUTensor

        if dim % 2 != 0:
            raise ValueError(f"RoPE dim must be even, got {dim}")

        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self._device = device

        # ── Precompute frequency tables on CPU ──────────────────────────────
        # freqs: (dim/2,)   one frequency per pair of dimensions
        freqs = 1.0 / (
            theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        # positions: (max_seq_len,)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        # angles[pos, i] = pos * freqs[i] — shape (max_seq_len, dim/2)
        angles = torch.outer(t, freqs)
        # Duplicate along last dim so each head_dim element gets a rotation:
        # cos/sin shape: (max_seq_len, dim)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)

        cuda_dev = f"cuda:{device.device_id}"
        self._cos = OneGPUTensor.from_torch(cos.to(cuda_dev), device=device)
        self._sin = OneGPUTensor.from_torch(sin.to(cuda_dev), device=device)

    def apply(
        self,
        q: "OneGPUTensor",
        k: "OneGPUTensor",
        start_pos: int = 0,
    ) -> Tuple["OneGPUTensor", "OneGPUTensor"]:
        """
        Rotate query and key tensors with RoPE.

        q, k: shape (..., seq_len, head_dim)
        start_pos: token position offset — 0 for prefill, current length for decode.

        Returns new (q_rotated, k_rotated) OneGPUTensors.
        Both are new allocations; the originals are unchanged.
        """
        from ..tensor import OneGPUTensor

        seq_len = q.shape[-2]
        if start_pos + seq_len > self.max_seq_len:
            raise ValueError(
                f"start_pos ({start_pos}) + seq_len ({seq_len}) exceeds "
                f"max_seq_len ({self.max_seq_len})"
            )

        q_t = q._torch_view()
        k_t = k._torch_view()

        # Slice tables for the current positions: (seq_len, dim)
        cos_t = self._cos._torch_view()[start_pos: start_pos + seq_len]
        sin_t = self._sin._torch_view()[start_pos: start_pos + seq_len]

        # Cast to match Q/K dtype (tables stored in fp32)
        cos_t = cos_t.to(q_t.dtype)
        sin_t = sin_t.to(q_t.dtype)

        q_rot = _apply_rotary(q_t, cos_t, sin_t)
        k_rot = _apply_rotary(k_t, cos_t, sin_t)

        return (
            OneGPUTensor.from_torch(q_rot, device=q._device),
            OneGPUTensor.from_torch(k_rot, device=k._device),
        )

    def apply_torch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE directly to raw torch tensors — avoids OneGPUTensor overhead.
        Used by the attention layer in the hot path.

        q, k: (..., seq_len, head_dim)
        Returns (q_rotated, k_rotated) as torch.Tensors.
        """
        seq_len = q.shape[-2]
        cos_t = self._cos._torch_view()[start_pos: start_pos + seq_len].to(q.dtype)
        sin_t = self._sin._torch_view()[start_pos: start_pos + seq_len].to(q.dtype)
        return _apply_rotary(q, cos_t, sin_t), _apply_rotary(k, cos_t, sin_t)

    @property
    def cos(self) -> "OneGPUTensor":
        """Full precomputed cosine table: shape (max_seq_len, dim)."""
        return self._cos

    @property
    def sin(self) -> "OneGPUTensor":
        """Full precomputed sine table: shape (max_seq_len, dim)."""
        return self._sin

    def __repr__(self) -> str:
        return (
            f"RotaryEmbedding(dim={self.dim}, max_seq_len={self.max_seq_len}, "
            f"theta={self.theta})"
        )
