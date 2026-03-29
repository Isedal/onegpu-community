"""
Token embedding lookup for transformer models.

Maps integer token IDs to dense vectors by indexing into a
(vocab_size, embed_dim) weight matrix.

In Llama models the embedding weight is also used (transposed) as the
final LM head projection — this is weight tying.  The LlamaModel in
Block 3 will handle that; Embedding itself is just the lookup.

Sharding note (Phase 4):
    For large vocabularies the weight can be sharded ROW-wise across devices.
    The lookup is then a distributed gather — handled by Phase 4's OpDispatcher.
    For Phase 3 (single GPU) this is a straightforward F.embedding call.
"""
from __future__ import annotations
from typing import Union, TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor


class Embedding:
    """
    Token embedding table.

    Args:
        weight: Tensor of shape (vocab_size, embed_dim).
    """

    def __init__(self, weight: "OneGPUTensor"):
        if len(weight.shape) != 2:
            raise ValueError(
                f"Embedding weight must be 2-D (vocab_size, embed_dim), "
                f"got shape {weight.shape}"
            )
        self.weight = weight
        self.vocab_size: int = weight.shape[0]
        self.embed_dim: int = weight.shape[1]

    def __call__(
        self,
        token_ids: Union[torch.Tensor, list],
    ) -> "OneGPUTensor":
        """
        Look up embeddings for token IDs.

        Args:
            token_ids: int64 tensor of any shape, CPU or CUDA.
                       Typically (batch_size, seq_len) or (seq_len,).

        Returns:
            OneGPUTensor of shape (*token_ids.shape, embed_dim).
        """
        from ..tensor import OneGPUTensor

        if not isinstance(token_ids, torch.Tensor):
            token_ids = torch.tensor(token_ids, dtype=torch.long)
        if token_ids.dtype != torch.long:
            token_ids = token_ids.long()

        # Move token_ids to the same CUDA device as the weight
        target_device = f"cuda:{self.weight._device.device_id}"
        if (token_ids.device.type != "cuda"
                or token_ids.device.index != self.weight._device.device_id):
            token_ids = token_ids.to(target_device)

        weight_view = self.weight._torch_view()
        out = F.embedding(token_ids, weight_view)

        return OneGPUTensor.from_torch(out, device=self.weight._device)

    def __repr__(self) -> str:
        return (
            f"Embedding(vocab_size={self.vocab_size}, "
            f"embed_dim={self.embed_dim})"
        )
