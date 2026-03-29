"""
Llama-style transformer stack.

Components:
    LlamaConfig  — dataclass holding all model hyperparameters
    TransformerBlock — single pre-norm layer: attention + SwiGLU FFN + residuals
    LlamaModel   — full model: embed + N blocks + final norm + lm_head

Pre-norm layout (per block):
    h = x + attention(input_layernorm(x))
    h = h + ffn(post_attention_layernorm(h))

Weight-tied LM head:
    lm_head.weight = embed_tokens.weight  (same OneGPUTensor)

make_cache():
    Factory that pre-allocates a KVCache sized for the model and a given
    (max_batch, max_seq_len) pair.  Call once before inference; reuse across
    requests by calling cache.clear().

Sharding note (Phase 4):
    LlamaModel.blocks is a list of TransformerBlock — each block is
    self-contained and can be placed on a different device without changing
    this file.  Phase 4 wraps the blocks in pipeline stages or tensor-parallel
    groups via the OpDispatcher.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor
    from ..device import OneGPUDevice
    from .attention import GroupedQueryAttention
    from .ffn import SwiGLUFFN
    from .rmsnorm import RMSNorm
    from .embedding import Embedding
    from .linear import Linear
    from .kv_cache import KVCache
    from .rope import RotaryEmbedding


@dataclass
class LlamaConfig:
    """
    Hyperparameters for a Llama-style model.

    Defaults match Llama 3.2 3B (the primary Phase 3 target).
    """
    hidden_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    intermediate_size: int = 8192
    vocab_size: int = 128256
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500_000.0
    tie_word_embeddings: bool = True
    torch_dtype: str = "bfloat16"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, d: dict) -> "LlamaConfig":
        """Build from a HuggingFace config.json dict (ignores unknown keys)."""
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)


class TransformerBlock:
    """
    Single transformer layer with pre-norm residual connections.

        h = x + attn(input_layernorm(x))
        out = h + ffn(post_attention_layernorm(h))

    Args:
        attn:               GroupedQueryAttention instance.
        ffn:                SwiGLUFFN instance.
        input_layernorm:    RMSNorm applied before attention.
        post_attn_layernorm: RMSNorm applied before FFN.
    """

    def __init__(
        self,
        attn: "GroupedQueryAttention",
        ffn: "SwiGLUFFN",
        input_layernorm: "RMSNorm",
        post_attn_layernorm: "RMSNorm",
    ):
        self.attn = attn
        self.ffn = ffn
        self.input_layernorm = input_layernorm
        self.post_attn_layernorm = post_attn_layernorm

    def __call__(
        self,
        x: "OneGPUTensor",
        cache: "KVCache",
        layer_idx: int,
        start_pos: int,
    ) -> "OneGPUTensor":
        """
        Args:
            x:          (batch, seq_len, hidden_size)
            cache:      KVCache shared across all layers.
            layer_idx:  Index of this block (selects cache slot).
            start_pos:  Token offset — 0 for prefill, cur_len for decode.

        Returns:
            OneGPUTensor of shape (batch, seq_len, hidden_size).
        """
        from ..tensor import OneGPUTensor

        # Pre-norm attention + residual
        normed = self.input_layernorm(x)
        attn_out = self.attn(normed, cache, layer_idx=layer_idx, start_pos=start_pos)

        # Residual: x + attn_out  (done in torch to avoid an extra allocation)
        x_t = x._torch_view()
        h_t = x_t + attn_out._torch_view()
        h = OneGPUTensor.from_torch(h_t, device=x._device)

        # Pre-norm FFN + residual
        normed2 = self.post_attn_layernorm(h)
        ffn_out = self.ffn(normed2)

        out_t = h_t + ffn_out._torch_view()
        return OneGPUTensor.from_torch(out_t, device=x._device)

    def __repr__(self) -> str:
        return f"TransformerBlock({self.attn!r})"


class LlamaModel:
    """
    Full Llama decoder model.

    Architecture:
        token embeddings → N TransformerBlocks → final RMSNorm → lm_head

    The lm_head weight is tied to the embedding weight by default
    (controlled by config.tie_word_embeddings).

    Args:
        config:   LlamaConfig holding all hyperparameters.
        embed:    Token embedding table (vocab_size, hidden_size).
        blocks:   List of TransformerBlock, one per layer.
        norm:     Final RMSNorm applied after all blocks.
        lm_head:  Linear(hidden_size → vocab_size) — may share embed.weight.
        device:   OneGPUDevice that owns all allocations.
    """

    def __init__(
        self,
        config: LlamaConfig,
        embed: "Embedding",
        blocks: List[TransformerBlock],
        norm: "RMSNorm",
        lm_head: "Linear",
        device: "OneGPUDevice",
    ):
        self.config = config
        self.embed = embed
        self.blocks = blocks
        self.norm = norm
        self.lm_head = lm_head
        self._device = device

    # ── Inference ─────────────────────────────────────────────────────────────

    def __call__(
        self,
        token_ids: torch.Tensor,
        cache: "KVCache",
        start_pos: int = 0,
    ) -> "OneGPUTensor":
        """
        Forward pass.

        Args:
            token_ids:  LongTensor of shape (batch, seq_len) — CPU or CUDA.
            cache:      KVCache pre-allocated via make_cache().
            start_pos:  0 for prefill, current sequence length for decode.

        Returns:
            Logits as OneGPUTensor of shape (batch, seq_len, vocab_size).
        """
        h = self.embed(token_ids)

        for i, block in enumerate(self.blocks):
            h = block(h, cache, layer_idx=i, start_pos=start_pos)

        h = self.norm(h)
        return self.lm_head(h)

    # ── Cache factory ──────────────────────────────────────────────────────────

    def make_cache(
        self,
        max_batch: int,
        max_seq_len: int,
        dtype: Optional[torch.dtype] = None,
    ) -> "KVCache":
        """
        Pre-allocate a KVCache sized for this model.

        Args:
            max_batch:   Maximum batch size that will be run.
            max_seq_len: Maximum total sequence length (prefill + decode).
            dtype:       Storage dtype; defaults to the model's dtype.

        Returns:
            KVCache ready for use.  Call cache.clear() to reset between requests.
        """
        from .kv_cache import KVCache

        if dtype is None:
            dtype_str = self.config.torch_dtype
            dtype = {"float16": torch.float16,
                     "bfloat16": torch.bfloat16,
                     "float32": torch.float32}.get(dtype_str, torch.float16)

        return KVCache(
            num_layers=self.config.num_hidden_layers,
            max_batch=max_batch,
            max_seq_len=max_seq_len,
            num_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            device=self._device,
            dtype=dtype,
        )

    # ── Class method loader ────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: "OneGPUDevice",
        dtype: Optional[torch.dtype] = None,
    ) -> "LlamaModel":
        """
        Load a Llama model from a HuggingFace safetensors checkpoint.

        Args:
            model_path: Path to directory containing config.json and *.safetensors.
            device:     OneGPUDevice to load weights onto.
            dtype:      Override dtype (default: use config.torch_dtype).

        Returns:
            LlamaModel with all weights loaded.
        """
        from .loader import load_llama
        return load_llama(model_path, device, dtype)

    def __repr__(self) -> str:
        cfg = self.config
        return (
            f"LlamaModel(layers={cfg.num_hidden_layers}, "
            f"hidden={cfg.hidden_size}, "
            f"heads={cfg.num_attention_heads}/{cfg.num_key_value_heads}, "
            f"vocab={cfg.vocab_size})"
        )
