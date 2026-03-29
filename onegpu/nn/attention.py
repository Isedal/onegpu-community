"""
Grouped-Query Attention (GQA) for Llama-style transformers.

Llama 3 uses GQA where num_kv_heads < num_q_heads.
Llama 3.2 3B: num_q_heads=24, num_kv_heads=8, head_dim=128.

Forward pass:
    1.  Project x → Q, K, V via linear layers
    2.  Reshape + transpose to (batch, heads, seq_len, head_dim)
    3.  Apply RoPE to Q and K
    4.  Write K, V into KV cache
    5.  Read full K, V from cache (positions 0..cur_len)
    6.  Expand KV heads to match Q heads (GQA repeat)
    7.  Flash attention via F.scaled_dot_product_attention
    8.  Reshape output + project through o_proj

is_causal logic:
    - Prefill (seq_len > 1): causal mask applied — position i sees only 0..i
    - Decode  (seq_len = 1): no mask needed — single query attends to all past KV

Sharding note (Phase 4):
    q_proj: column-parallel (split output dim = num_q_heads * head_dim)
    k_proj: column-parallel (split output dim = num_kv_heads * head_dim)
    v_proj: column-parallel (split output dim = num_kv_heads * head_dim)
    o_proj: row-parallel    (split input  dim = num_q_heads * head_dim)
    KV cache: sharded on num_kv_heads dimension
"""
from __future__ import annotations
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from ..tensor import OneGPUTensor
    from .linear import Linear
    from .rope import RotaryEmbedding
    from .kv_cache import KVCache


class GroupedQueryAttention:
    """
    Multi-head attention with grouped-query variant.

    Args:
        q_proj:       Linear(hidden_dim → num_q_heads * head_dim)
        k_proj:       Linear(hidden_dim → num_kv_heads * head_dim)
        v_proj:       Linear(hidden_dim → num_kv_heads * head_dim)
        o_proj:       Linear(num_q_heads * head_dim → hidden_dim)
        num_q_heads:  Number of query heads.
        num_kv_heads: Number of key/value heads.  Must divide num_q_heads.
        head_dim:     Per-head dimension.
        rope:         RotaryEmbedding instance (shared across layers).
    """

    def __init__(
        self,
        q_proj: "Linear",
        k_proj: "Linear",
        v_proj: "Linear",
        o_proj: "Linear",
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope: "RotaryEmbedding",
    ):
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({num_q_heads}) must be divisible by "
                f"num_kv_heads ({num_kv_heads})"
            )
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope = rope
        self._n_rep = num_q_heads // num_kv_heads  # GQA repeat factor

    def __call__(
        self,
        x: "OneGPUTensor",
        cache: "KVCache",
        layer_idx: int,
        start_pos: int,
    ) -> "OneGPUTensor":
        """
        Args:
            x:          Input tensor (batch, seq_len, hidden_dim).
            cache:      KVCache — written at start_pos, read back in full.
            layer_idx:  Which layer's KV cache slot to use.
            start_pos:  Token position offset.  0 for prefill, cur_len for decode.

        Returns:
            OneGPUTensor of shape (batch, seq_len, hidden_dim).
        """
        from ..tensor import OneGPUTensor

        batch, seq_len, _ = x.shape
        cur_len = start_pos + seq_len

        # ── 1. Project ───────────────────────────────────────────────────────
        q = self.q_proj(x)   # (batch, seq_len, num_q_heads * head_dim)
        k = self.k_proj(x)   # (batch, seq_len, num_kv_heads * head_dim)
        v = self.v_proj(x)   # (batch, seq_len, num_kv_heads * head_dim)

        # ── 2. Reshape + transpose to (batch, heads, seq_len, head_dim) ──────
        q_t = q._torch_view().view(batch, seq_len, self.num_q_heads,  self.head_dim).transpose(1, 2)
        k_t = k._torch_view().view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_t = v._torch_view().view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # ── 3. Apply RoPE to Q and K ─────────────────────────────────────────
        q_t, k_t = self.rope.apply_torch(q_t, k_t, start_pos=start_pos)

        # ── 4. Write K, V into cache ─────────────────────────────────────────
        # Cache expects (batch, num_kv_heads, seq_len, head_dim) — already the right shape
        cache.update(layer_idx, start_pos, k_t, v_t)

        # ── 5. Read full K, V from cache ─────────────────────────────────────
        k_full, v_full = cache.get(layer_idx, cur_len=cur_len, batch_size=batch)
        # k_full, v_full: (batch, num_kv_heads, cur_len, head_dim)

        # ── 6. Expand KV heads for GQA ───────────────────────────────────────
        if self._n_rep > 1:
            # (batch, num_kv_heads, cur_len, head_dim)
            # → (batch, num_kv_heads, 1, cur_len, head_dim)
            # → (batch, num_kv_heads, n_rep, cur_len, head_dim)
            # → (batch, num_q_heads, cur_len, head_dim)
            k_full = (k_full.unsqueeze(2)
                      .expand(-1, -1, self._n_rep, -1, -1)
                      .reshape(batch, self.num_q_heads, cur_len, self.head_dim))
            v_full = (v_full.unsqueeze(2)
                      .expand(-1, -1, self._n_rep, -1, -1)
                      .reshape(batch, self.num_q_heads, cur_len, self.head_dim))

        # ── 7. Flash attention ────────────────────────────────────────────────
        # is_causal=True  during prefill (seq_len > 1): position i sees only 0..i
        # is_causal=False during decode  (seq_len = 1): single query sees all past KV
        is_causal = seq_len > 1
        out_t = F.scaled_dot_product_attention(q_t, k_full, v_full, is_causal=is_causal)
        # out_t: (batch, num_q_heads, seq_len, head_dim)

        # ── 8. Reshape + project ─────────────────────────────────────────────
        out_t = (out_t.transpose(1, 2)               # (batch, seq_len, num_q_heads, head_dim)
                      .contiguous()
                      .view(batch, seq_len, self.num_q_heads * self.head_dim))

        out_og = OneGPUTensor.from_torch(out_t, device=x._device)
        return self.o_proj(out_og)

    def __repr__(self) -> str:
        return (
            f"GroupedQueryAttention(num_q_heads={self.num_q_heads}, "
            f"num_kv_heads={self.num_kv_heads}, head_dim={self.head_dim})"
        )
