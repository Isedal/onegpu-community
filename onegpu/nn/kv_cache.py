"""
Pre-allocated KV cache for transformer inference.

A single large OneGPUTensor is allocated at init for all layers, all
positions, all heads.  Token writes advance a position counter — no
torch.cat, no copying, no dynamic allocation in the hot path.

Layout (K and V stored separately):
    (num_layers, max_batch, num_kv_heads, max_seq_len, head_dim)

This layout keeps the seq dimension contiguous within each (layer, batch, head)
slice, which is what F.scaled_dot_product_attention expects.

Sharding note (Phase 4):
    The num_kv_heads dimension is the natural split point.
    Phase 4 will shard the cache along dim 2 (num_kv_heads), each device
    holding a subset of heads.  max_seq_len and max_batch are stored as
    explicit properties so the VirtualDevice can compute per-device
    memory budgets.
"""
from __future__ import annotations
from typing import Tuple, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor
    from ..device import OneGPUDevice


class KVCache:
    """
    Pre-allocated key-value cache for all transformer layers.

    Args:
        num_layers:   Number of transformer layers.
        max_batch:    Maximum batch size.  Hard upper bound for preallocation.
        max_seq_len:  Maximum sequence length.  Hard upper bound for preallocation.
        num_kv_heads: Number of key/value heads (may be < num_q_heads for GQA).
        head_dim:     Per-head dimension.
        device:       OneGPUDevice that owns the cache allocation.
        dtype:        Storage dtype.  fp16 recommended for memory efficiency.

    Memory budget (bytes):
        2 * num_layers * max_batch * num_kv_heads * max_seq_len * head_dim
        * element_size(dtype)

    Example for Llama 3.2 3B, batch=1, seq=4096, fp16:
        2 * 28 * 1 * 8 * 4096 * 128 * 2 = ~468 MB
    """

    def __init__(
        self,
        num_layers: int,
        max_batch: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        device: "OneGPUDevice",
        dtype: torch.dtype = torch.float16,
    ):
        from ..tensor import OneGPUTensor

        self._num_layers = num_layers
        self._max_batch = max_batch
        self._max_seq_len = max_seq_len
        self._num_kv_heads = num_kv_heads
        self._head_dim = head_dim
        self._device = device
        self._dtype = dtype

        # Shape: (num_layers, max_batch, num_kv_heads, max_seq_len, head_dim)
        shape = (num_layers, max_batch, num_kv_heads, max_seq_len, head_dim)
        zeros = torch.zeros(shape, dtype=dtype, device=f"cuda:{device.device_id}")
        self._k = OneGPUTensor.from_torch(zeros, device=device)
        self._v = OneGPUTensor.from_torch(zeros, device=device)

    # ── Config knobs (Phase 4 queries these for memory budget) ───────────────

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def max_batch(self) -> int:
        return self._max_batch

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @property
    def num_kv_heads(self) -> int:
        return self._num_kv_heads

    @property
    def head_dim(self) -> int:
        return self._head_dim

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def nbytes(self) -> int:
        """Total bytes allocated (K + V combined)."""
        return self._k.nbytes + self._v.nbytes

    # ── Cache operations ─────────────────────────────────────────────────────

    def update(
        self,
        layer_idx: int,
        start_pos: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """
        Write new K and V into the cache.

        k, v: torch.Tensor of shape (batch, num_kv_heads, seq_len, head_dim).
              Written at positions [start_pos : start_pos + seq_len].
        """
        seq_len = k.shape[2]
        batch = k.shape[0]
        end_pos = start_pos + seq_len

        if end_pos > self._max_seq_len:
            raise ValueError(
                f"KVCache overflow: start_pos ({start_pos}) + seq_len ({seq_len}) "
                f"= {end_pos} > max_seq_len ({self._max_seq_len})"
            )
        if batch > self._max_batch:
            raise ValueError(
                f"KVCache batch overflow: batch ({batch}) > max_batch ({self._max_batch})"
            )

        # Write directly into pool memory via torch view — zero copies, zero allocation
        k_view = self._k._torch_view()  # (num_layers, max_batch, num_kv_heads, max_seq_len, head_dim)
        v_view = self._v._torch_view()
        k_view[layer_idx, :batch, :, start_pos:end_pos, :] = k
        v_view[layer_idx, :batch, :, start_pos:end_pos, :] = v

    def get(
        self,
        layer_idx: int,
        cur_len: int,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Read K and V for all positions up to cur_len.

        Returns torch.Tensors of shape (batch_size, num_kv_heads, cur_len, head_dim).
        Non-contiguous — F.scaled_dot_product_attention handles this natively
        in PyTorch 2.0+ without additional copies.
        """
        k_view = self._k._torch_view()
        v_view = self._v._torch_view()
        k = k_view[layer_idx, :batch_size, :, :cur_len, :]
        v = v_view[layer_idx, :batch_size, :, :cur_len, :]
        return k, v

    def clear(self) -> None:
        """Zero the cache contents (does not free the allocation)."""
        k_view = self._k._torch_view()
        v_view = self._v._torch_view()
        k_view.zero_()
        v_view.zero_()

    def __repr__(self) -> str:
        mb = self.nbytes / (1024 ** 2)
        return (
            f"KVCache(layers={self._num_layers}, max_batch={self._max_batch}, "
            f"max_seq_len={self._max_seq_len}, num_kv_heads={self._num_kv_heads}, "
            f"head_dim={self._head_dim}, dtype={self._dtype}, "
            f"total={mb:.1f} MB)"
        )
