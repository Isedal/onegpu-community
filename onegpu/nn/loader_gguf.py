"""
Weight loader for Llama GGUF checkpoints.

Reads a single .gguf file, extracts the LlamaConfig from its metadata,
and builds a QuantizedLlamaModel (a LlamaModel whose Linear layers are
replaced with QuantLinear).

GGUF tensor name → model component mapping (llama.cpp convention):
    token_embd.weight                   → embedding
    blk.{i}.input_layernorm.weight      → block[i].input_layernorm  (*)
    blk.{i}.attn_norm.weight            → same (older gguf naming)
    blk.{i}.post_attention_layernorm.weight → block[i].post_attn_layernorm (*)
    blk.{i}.ffn_norm.weight             → same (older gguf naming)
    blk.{i}.attn_q.weight               → block[i].attn.q_proj
    blk.{i}.attn_k.weight               → block[i].attn.k_proj
    blk.{i}.attn_v.weight               → block[i].attn.v_proj
    blk.{i}.attn_output.weight          → block[i].attn.o_proj
    blk.{i}.ffn_gate.weight             → block[i].ffn.gate_proj
    blk.{i}.ffn_up.weight               → block[i].ffn.up_proj
    blk.{i}.ffn_down.weight             → block[i].ffn.down_proj
    output_norm.weight                  → norm
    output.weight                       → lm_head (if absent: weight-tied)

(*) llama.cpp uses "attn_norm" and "ffn_norm" in its GGUF files.

GGUF metadata keys used for LlamaConfig:
    llama.block_count
    llama.embedding_length
    llama.feed_forward_length
    llama.attention.head_count
    llama.attention.head_count_kv
    llama.vocab_size
    llama.context_length
    llama.attention.layer_norm_rms_epsilon
    llama.rope.freq_base
    general.architecture (must be "llama")

Dequantization:
    All weight tensors are stored as QuantizedTensor (packed uint8) on the GPU.
    Dequantization happens on-the-fly per call in QuantLinear.forward().
    Non-quantized tensors (F32 / F16, e.g. norms) are loaded as OneGPUTensor
    using the existing Linear path (or as plain weight tensors).
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..device import OneGPUDevice


# ── GGUF name aliases ─────────────────────────────────────────────────────────
# Both naming styles occur in different llama.cpp releases

_ATTN_NORM_NAMES = ("blk.{i}.attn_norm.weight",
                    "blk.{i}.input_layernorm.weight")
_FFN_NORM_NAMES  = ("blk.{i}.ffn_norm.weight",
                    "blk.{i}.post_attention_layernorm.weight")


def _find(reader, *candidates: str) -> str:
    """Return the first candidate tensor name that exists in the reader."""
    for name in candidates:
        if name in reader:
            return name
    raise KeyError(
        f"None of the expected tensor names found: {candidates}. "
        f"Available: {reader.tensor_names[:10]}"
    )


# ── Public loader ─────────────────────────────────────────────────────────────

def load_llama_gguf(
    path: str,
    device: "OneGPUDevice",
    dtype: Optional[torch.dtype] = torch.float16,
) -> "QuantizedLlamaModel":
    """
    Load a Llama model from a GGUF checkpoint.

    Args:
        path:   Path to the .gguf file.
        device: OneGPUDevice that will own all weight allocations.
        dtype:  Dtype for non-quantized tensors (norms, embeddings).
                Quantized weights are stored as uint8 and dequantized to
                this dtype on demand.  Default: float16.

    Returns:
        QuantizedLlamaModel ready for inference.
    """
    from .gguf import GGUFReader, GGML_TYPES
    from .quant import QuantizedTensor
    from .quant_linear import QuantLinear
    from .transformer import LlamaConfig, TransformerBlock
    from .attention import GroupedQueryAttention
    from .ffn import SwiGLUFFN
    from .rmsnorm import RMSNorm
    from .embedding import Embedding
    from .linear import Linear
    from .rope import RotaryEmbedding
    from ..tensor import OneGPUTensor

    if dtype is None:
        dtype = torch.float16

    reader = GGUFReader(path)

    # ── Validate architecture ─────────────────────────────────────────────────
    arch = reader.get_str("general.architecture", "llama")
    if arch != "llama":
        raise ValueError(f"Expected architecture 'llama', got {arch!r}")

    # ── Build LlamaConfig from metadata ───────────────────────────────────────
    hidden_size     = reader.get_int("llama.embedding_length")
    n_layers        = reader.get_int("llama.block_count")
    n_heads         = reader.get_int("llama.attention.head_count")
    n_kv_heads      = reader.get_int("llama.attention.head_count_kv", n_heads)
    intermediate    = reader.get_int("llama.feed_forward_length")
    vocab_size      = reader.get_int("llama.vocab_size", 32000)
    max_pos         = reader.get_int("llama.context_length", 4096)
    rms_eps         = reader.get_float("llama.attention.layer_norm_rms_epsilon", 1e-5)
    rope_theta      = reader.get_float("llama.rope.freq_base", 500_000.0)
    tie_embeddings  = "output.weight" not in reader

    for key, val in [("llama.embedding_length", hidden_size),
                     ("llama.block_count",       n_layers),
                     ("llama.attention.head_count", n_heads),
                     ("llama.feed_forward_length",  intermediate)]:
        if val is None:
            raise KeyError(
                f"Required GGUF metadata key {key!r} not found in {path!r}"
            )

    config = LlamaConfig(
        hidden_size=hidden_size,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        intermediate_size=intermediate,
        vocab_size=vocab_size,
        max_position_embeddings=max_pos,
        rms_norm_eps=rms_eps,
        rope_theta=rope_theta,
        tie_word_embeddings=tie_embeddings,
        torch_dtype=("float16" if dtype == torch.float16 else
                     "bfloat16" if dtype == torch.bfloat16 else "float32"),
    )
    head_dim = config.head_dim
    cuda_dev = f"cuda:{device.device_id}"

    # ── Tensor helpers ────────────────────────────────────────────────────────

    def _load_qtensor(name: str) -> QuantizedTensor:
        """Load a tensor from GGUF as a QuantizedTensor on CUDA."""
        ti       = reader.get_tensor_info(name)
        raw_bytes = reader.get_tensor_data(name)
        data     = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).to(cuda_dev)
        return QuantizedTensor(
            data=data,
            qtype=ti.qtype,
            shape=tuple(ti.shape),
            bytes_per_block=ti.bytes_per_block,
            device=device,
        )

    def _load_fp_tensor(name: str) -> "OneGPUTensor":
        """
        Load a non-quantized tensor (F32/F16) as an OneGPUTensor.

        GGUF stores 2-D weights in column-major order: shape (ne0, ne1)
        corresponds to (in_features, out_features) in PyTorch terms.
        We transpose 2-D tensors to get (out_features, in_features) for
        use with Linear.  1-D tensors (norms, biases) are not transposed.
        """
        ti         = reader.get_tensor_info(name)
        raw_bytes  = reader.get_tensor_data(name)
        data       = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        if ti.qtype == "F32":
            t = data.view(torch.float32).reshape(ti.shape).to(dtype=dtype, device=cuda_dev)
        elif ti.qtype == "F16":
            t = data.view(torch.float16).reshape(ti.shape).to(dtype=dtype, device=cuda_dev)
        else:
            # Quantized tensor (e.g. Q6_K on token_embd.weight): dequantize to a
            # flat float then reshape to GGUF (in, out) order — same as F32/F16
            # above — so the transpose below is applied uniformly.
            # NOTE: do NOT call qt.dequantize() here; that method auto-transposes
            # 2-D tensors, which would cause a double-transpose with the code below.
            from .quant import dequantize_blocks
            qt   = _load_qtensor(name)
            flat = dequantize_blocks(qt.data, qt.qtype, qt.bytes_per_block)
            t    = flat.reshape(qt.shape).to(dtype=dtype, device=cuda_dev)
        # Transpose 2-D weights: GGUF (in, out) → PyTorch (out, in)
        if t.dim() == 2:
            t = t.T.contiguous()
        return OneGPUTensor.from_torch(t.contiguous(), device=device)

    def _make_linear(name: str) -> "QuantLinear | Linear":
        """Load a weight and return QuantLinear (quantized) or Linear (float)."""
        ti = reader.get_tensor_info(name)
        if ti.qtype in ("F32", "F16"):
            return Linear(_load_fp_tensor(name))
        return QuantLinear(_load_qtensor(name), device=device)

    def _make_norm(name: str) -> RMSNorm:
        return RMSNorm(_load_fp_tensor(name), eps=rms_eps)

    # ── Shared RoPE ───────────────────────────────────────────────────────────
    rope = RotaryEmbedding(
        dim=head_dim,
        max_seq_len=max_pos,
        device=device,
        theta=rope_theta,
    )

    # ── Embedding ─────────────────────────────────────────────────────────────
    embed_name   = "token_embd.weight"
    embed_weight = _load_fp_tensor(embed_name)
    embed        = Embedding(embed_weight)

    # ── Transformer blocks ────────────────────────────────────────────────────
    blocks = []
    for i in range(n_layers):
        # Norm names vary between llama.cpp versions
        attn_norm_name = _find(reader,
                               f"blk.{i}.attn_norm.weight",
                               f"blk.{i}.input_layernorm.weight")
        ffn_norm_name  = _find(reader,
                               f"blk.{i}.ffn_norm.weight",
                               f"blk.{i}.post_attention_layernorm.weight")

        attn = GroupedQueryAttention(
            q_proj=_make_linear(f"blk.{i}.attn_q.weight"),
            k_proj=_make_linear(f"blk.{i}.attn_k.weight"),
            v_proj=_make_linear(f"blk.{i}.attn_v.weight"),
            o_proj=_make_linear(f"blk.{i}.attn_output.weight"),
            num_q_heads=n_heads,
            num_kv_heads=n_kv_heads,
            head_dim=head_dim,
            rope=rope,
        )
        ffn = SwiGLUFFN(
            gate_proj=_make_linear(f"blk.{i}.ffn_gate.weight"),
            up_proj=_make_linear(f"blk.{i}.ffn_up.weight"),
            down_proj=_make_linear(f"blk.{i}.ffn_down.weight"),
        )
        blocks.append(TransformerBlock(
            attn=attn,
            ffn=ffn,
            input_layernorm=_make_norm(attn_norm_name),
            post_attn_layernorm=_make_norm(ffn_norm_name),
        ))

    # ── Final norm + LM head ──────────────────────────────────────────────────
    norm = _make_norm("output_norm.weight")

    if tie_embeddings:
        lm_head = Linear(embed_weight)
    else:
        lm_head_w = reader.get_tensor_info("output.weight")
        if lm_head_w.qtype in ("F32", "F16"):
            lm_head = Linear(_load_fp_tensor("output.weight"))
        else:
            lm_head = QuantLinear(_load_qtensor("output.weight"), device=device)

    # Release temporary float32 dequant buffers accumulated during loading.
    # PyTorch's caching allocator holds these pages even after tensors are freed;
    # empty_cache() returns them to the OS so VRAM is available for KV cache,
    # activations, and CUDA graph workspace.
    torch.cuda.empty_cache()

    return QuantizedLlamaModel(config, embed, blocks, norm, lm_head, device)


# ── QuantizedLlamaModel ───────────────────────────────────────────────────────

class QuantizedLlamaModel:
    """
    LlamaModel whose projection layers are QuantLinear instances.

    Functionally identical to LlamaModel — all methods (forward, make_cache,
    from_pretrained) are inherited.  The class exists mainly so repr() and
    isinstance() checks can distinguish quantized from float models.
    """

    # We deliberately do NOT subclass LlamaModel to avoid coupling to its
    # __init__ signature.  Instead we duck-type: QuantizedLlamaModel exposes
    # the same attributes and methods (config, embed, blocks, norm, lm_head,
    # _device, __call__, make_cache, from_pretrained).

    def __init__(self, config, embed, blocks, norm, lm_head, device):
        from .transformer import LlamaModel
        # Delegate to LlamaModel for all state + method implementations
        self._inner = LlamaModel(config, embed, blocks, norm, lm_head, device)

        # Expose same attributes as LlamaModel for transparent compatibility
        self.config   = self._inner.config
        self.embed    = self._inner.embed
        self.blocks   = self._inner.blocks
        self.norm     = self._inner.norm
        self.lm_head  = self._inner.lm_head
        self._device  = self._inner._device

    def __call__(self, token_ids, cache, start_pos=0):
        return self._inner(token_ids, cache, start_pos)

    def make_cache(self, max_batch, max_seq_len, dtype=None):
        return self._inner.make_cache(max_batch, max_seq_len, dtype)

    def __repr__(self) -> str:
        cfg = self.config
        qtypes = set()
        for block in self.blocks:
            for proj in (block.attn.q_proj, block.attn.k_proj,
                         block.ffn.gate_proj):
                from .quant_linear import QuantLinear
                if isinstance(proj, QuantLinear):
                    qtypes.add(proj._qtensor.qtype)
        qstr = ", ".join(sorted(qtypes)) or "float"
        return (
            f"QuantizedLlamaModel(layers={cfg.num_hidden_layers}, "
            f"hidden={cfg.hidden_size}, vocab={cfg.vocab_size}, "
            f"quant={qstr!r})"
        )
