"""
Weight loader for Llama-style HuggingFace safetensors checkpoints.

Reads config.json + *.safetensors shard(s), maps HuggingFace weight names
to oneGPU model components, and returns a fully-initialised LlamaModel.

HuggingFace → oneGPU name mapping:
    model.embed_tokens.weight                       → Embedding
    model.layers.{i}.input_layernorm.weight         → block[i].input_layernorm
    model.layers.{i}.post_attention_layernorm.weight → block[i].post_attn_layernorm
    model.layers.{i}.self_attn.q_proj.weight        → block[i].attn.q_proj
    model.layers.{i}.self_attn.k_proj.weight        → block[i].attn.k_proj
    model.layers.{i}.self_attn.v_proj.weight        → block[i].attn.v_proj
    model.layers.{i}.self_attn.o_proj.weight        → block[i].attn.o_proj
    model.layers.{i}.mlp.gate_proj.weight           → block[i].ffn.gate_proj
    model.layers.{i}.mlp.up_proj.weight             → block[i].ffn.up_proj
    model.layers.{i}.mlp.down_proj.weight           → block[i].ffn.down_proj
    model.norm.weight                               → norm
    lm_head.weight (optional, else tied)            → lm_head

Supports:
  - Single-shard and multi-shard checkpoints (model.safetensors.index.json)
  - Weight tying (lm_head shares embed_tokens.weight when tie_word_embeddings=True)
  - fp16 / bf16 dtype override
"""
from __future__ import annotations
import json
import os
from typing import Dict, Iterator, Optional, Tuple, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..device import OneGPUDevice
    from .transformer import LlamaModel


def _iter_shards(model_path: str) -> Iterator[Tuple[str, torch.Tensor]]:
    """
    Yield (name, tensor) pairs from all safetensors shards in model_path.

    Handles both single-file (model.safetensors) and multi-shard
    (model.safetensors.index.json) checkpoints.
    """
    from safetensors import safe_open

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    single_path = os.path.join(model_path, "model.safetensors")

    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        # weight_map: {tensor_name: shard_filename}
        shard_files = sorted(set(index["weight_map"].values()))
        for shard_file in shard_files:
            path = os.path.join(model_path, shard_file)
            with safe_open(path, framework="pt", device="cpu") as st:
                for name in st.keys():
                    yield name, st.get_tensor(name)
    elif os.path.exists(single_path):
        with safe_open(single_path, framework="pt", device="cpu") as st:
            for name in st.keys():
                yield name, st.get_tensor(name)
    else:
        raise FileNotFoundError(
            f"No safetensors checkpoint found in {model_path!r}. "
            "Expected model.safetensors or model.safetensors.index.json."
        )


def _to_device(
    t: torch.Tensor,
    device: "OneGPUDevice",
    dtype: Optional[torch.dtype],
) -> "OneGPUTensor":  # type: ignore[name-defined]
    """Cast tensor to dtype and wrap as OneGPUTensor on the given device."""
    from ..tensor import OneGPUTensor

    cuda_dev = f"cuda:{device.device_id}"
    if dtype is not None:
        t = t.to(dtype=dtype, device=cuda_dev)
    else:
        t = t.to(device=cuda_dev)
    return OneGPUTensor.from_torch(t, device=device)


def load_llama(
    model_path: str,
    device: "OneGPUDevice",
    dtype: Optional[torch.dtype] = None,
) -> "LlamaModel":
    """
    Load a Llama model from a HuggingFace safetensors checkpoint.

    Args:
        model_path: Path to the directory containing config.json + safetensors.
        device:     OneGPUDevice that will own all weight tensors.
        dtype:      If provided, all weights are cast to this dtype.
                    If None, the dtype from config.torch_dtype is used.

    Returns:
        Fully-initialised LlamaModel.
    """
    from .transformer import LlamaConfig, LlamaModel, TransformerBlock
    from .attention import GroupedQueryAttention
    from .ffn import SwiGLUFFN
    from .rmsnorm import RMSNorm
    from .embedding import Embedding
    from .linear import Linear
    from .rope import RotaryEmbedding

    # ── 1. Load config ────────────────────────────────────────────────────────
    config_path = os.path.join(model_path, "config.json")
    with open(config_path) as f:
        raw_cfg = json.load(f)
    config = LlamaConfig.from_dict(raw_cfg)

    # Resolve dtype: explicit override > config field
    if dtype is None:
        dtype = {"float16": torch.float16,
                 "bfloat16": torch.bfloat16,
                 "float32": torch.float32}.get(config.torch_dtype, torch.bfloat16)

    # ── 2. Load all tensors from disk ─────────────────────────────────────────
    weights: Dict[str, torch.Tensor] = {}
    for name, tensor in _iter_shards(model_path):
        weights[name] = tensor

    def w(name: str) -> "OneGPUTensor":  # type: ignore[name-defined]
        if name not in weights:
            raise KeyError(f"Weight {name!r} not found in checkpoint.")
        return _to_device(weights[name], device, dtype)

    # ── 3. Build shared RoPE ──────────────────────────────────────────────────
    rope = RotaryEmbedding(
        dim=config.head_dim,
        max_seq_len=config.max_position_embeddings,
        device=device,
        theta=config.rope_theta,
    )

    # ── 4. Build embedding ────────────────────────────────────────────────────
    embed_weight = w("model.embed_tokens.weight")
    embed = Embedding(embed_weight)

    # ── 5. Build transformer blocks ───────────────────────────────────────────
    blocks = []
    for i in range(config.num_hidden_layers):
        # Attention projections
        q_proj = Linear(w(f"model.layers.{i}.self_attn.q_proj.weight"))
        k_proj = Linear(w(f"model.layers.{i}.self_attn.k_proj.weight"))
        v_proj = Linear(w(f"model.layers.{i}.self_attn.v_proj.weight"))
        o_proj = Linear(w(f"model.layers.{i}.self_attn.o_proj.weight"))

        attn = GroupedQueryAttention(
            q_proj, k_proj, v_proj, o_proj,
            num_q_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            rope=rope,
        )

        # FFN projections
        gate_proj = Linear(w(f"model.layers.{i}.mlp.gate_proj.weight"))
        up_proj   = Linear(w(f"model.layers.{i}.mlp.up_proj.weight"))
        down_proj = Linear(w(f"model.layers.{i}.mlp.down_proj.weight"))
        ffn = SwiGLUFFN(gate_proj, up_proj, down_proj)

        # Layer norms
        input_ln     = RMSNorm(w(f"model.layers.{i}.input_layernorm.weight"),
                               eps=config.rms_norm_eps)
        post_attn_ln = RMSNorm(w(f"model.layers.{i}.post_attention_layernorm.weight"),
                               eps=config.rms_norm_eps)

        blocks.append(TransformerBlock(attn, ffn, input_ln, post_attn_ln))

    # ── 6. Final norm ─────────────────────────────────────────────────────────
    norm = RMSNorm(w("model.norm.weight"), eps=config.rms_norm_eps)

    # ── 7. LM head ────────────────────────────────────────────────────────────
    if config.tie_word_embeddings or "lm_head.weight" not in weights:
        # Weight-tied: lm_head uses the embedding matrix
        lm_head = Linear(embed_weight)
    else:
        lm_head = Linear(w("lm_head.weight"))

    return LlamaModel(config, embed, blocks, norm, lm_head, device)
