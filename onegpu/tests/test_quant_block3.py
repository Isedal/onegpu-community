"""
Phase 3.5 — Blocks 3 & 4: QuantizedLlamaModel + LlamaEngine quantized API.

Block 3 — Model Integration:
  - load_llama_gguf() builds QuantizedLlamaModel from fake GGUF file
  - QuantizedLlamaModel has correct config (layers, heads, vocab, etc.)
  - QuantizedLlamaModel forward pass: output shape (batch, seq, vocab)
  - Projection layers are QuantLinear instances
  - Norm layers are RMSNorm (float) instances
  - Embedding layer is Embedding (float) instance
  - Weight-tied lm_head shares embedding weight
  - Non-tied lm_head is a separate layer
  - Both attn_norm and input_layernorm naming styles accepted
  - make_cache returns usable KVCache
  - generate() produces correct number of tokens
  - CUDA graph capture works on quantized model

Block 4 — Public Engine API:
  - LlamaEngine.from_pretrained_quantized() returns LlamaEngine
  - LlamaEngine.from_pretrained(path, quantized=True) is equivalent
  - generate() returns list of ints without tokenizer
  - generate() length == max_new_tokens
  - stream() yields max_new_tokens ints
  - No-tokenizer string prompt raises ValueError
  - KV cache dtype matches requested dtype
  - Graph vs non-graph produce same results within tolerance
  - Two separate generate() calls are deterministic (greedy)
  - prepare_graph() works before generate()
"""
import os
import struct
import tempfile
import numpy as np
import pytest
import torch

from onegpu import OneGPUDevice, OneGPUTensor
from onegpu.nn.quant_linear import QuantLinear
from onegpu.nn.rmsnorm import RMSNorm
from onegpu.nn.embedding import Embedding
from onegpu.nn.loader_gguf import load_llama_gguf, QuantizedLlamaModel
from onegpu.engine import LlamaEngine


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset():
    OneGPUDevice.reset_all()
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    return OneGPUDevice.get(0)


# ── Tiny model config ──────────────────────────────────────────────────────────
# Keep dimensions divisible by 32 so Q4_0/Q8_0 blocks work cleanly.

HIDDEN   = 64    # hidden_size (must be divisible by n_heads * head_dim)
N_LAYERS = 2
N_HEADS  = 2     # num_attention_heads
N_KV     = 2     # num_key_value_heads
HEAD_DIM = 32    # HIDDEN // N_HEADS
INTER    = 128   # intermediate_size (feed_forward_length)
VOCAB    = 256   # vocab_size
MAX_POS  = 128   # context_length


# ── GGUF writer (copied from test_quant_block1 for self-containment) ───────────

def _write_string(buf, s):
    b = s.encode()
    buf += struct.pack("<Q", len(b)) + b
    return buf


def _write_kv(buf, key, value):
    buf = _write_string(buf, key)
    if isinstance(value, str):
        buf += struct.pack("<I", 8)   # STRING
        buf = _write_string(buf, value)
    elif isinstance(value, int):
        buf += struct.pack("<I", 4)   # UINT32
        buf += struct.pack("<I", value)
    elif isinstance(value, float):
        buf += struct.pack("<I", 6)   # FLOAT32
        buf += struct.pack("<f", value)
    return buf


def _make_gguf(path, tensors, metadata=None, version=3):
    """
    Write a minimal GGUF file.

    tensors: list of (name, data, ggml_type_id[, shape_override])
        data: np.ndarray — for F32/F16, shape == logical shape.
              For quantized types, data is uint8 raw bytes and
              shape_override must be provided as the logical element shape.
        shape_override: optional tuple; if given, recorded in GGUF info
                        instead of data.shape (required for quantized).
    """
    if metadata is None:
        metadata = {}

    # Normalise to 4-tuples (name, data, ggml_type, shape)
    entries = []
    for t in tensors:
        if len(t) == 4:
            name, data, ggml_type, shape = t
        else:
            name, data, ggml_type = t
            shape = data.shape
        entries.append((name, data, ggml_type, shape))

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", version)
    buf += struct.pack("<Q", len(entries))
    buf += struct.pack("<Q", len(metadata))

    for key, value in metadata.items():
        buf = _write_kv(buf, key, value)

    data_parts = []
    offsets    = []
    cursor     = 0

    for name, data, ggml_type, shape in entries:
        pad = (32 - cursor % 32) % 32
        if pad:
            data_parts.append(bytes(pad))
            cursor += pad
        offsets.append(cursor)
        raw = data.tobytes()
        data_parts.append(raw)
        cursor += len(raw)

    for (name, data, ggml_type, shape), offset in zip(entries, offsets):
        buf = _write_string(buf, name)
        buf += struct.pack("<I", len(shape))
        for d in shape:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", ggml_type)
        buf += struct.pack("<Q", offset)

    pad = (32 - len(buf) % 32) % 32
    buf += bytes(pad)

    for part in data_parts:
        buf += part

    with open(path, "wb") as f:
        f.write(buf)


def _quantize_q4_0(x: np.ndarray) -> bytes:
    x = x.astype(np.float32).flatten()
    n = len(x)
    assert n % 32 == 0, f"n={n} not divisible by 32"
    result = bytearray()
    for b in range(n // 32):
        blk = x[b * 32:(b + 1) * 32]
        amax = np.max(np.abs(blk))
        d = float(np.float16(amax / 7.0)) if amax != 0 else float(np.float16(1.0))
        qs_int = np.clip(np.round(blk / d + 8), 0, 15).astype(np.uint8)
        packed = qs_int[:16] | (qs_int[16:] << 4)
        result += np.float16(d).tobytes()
        result += packed.tobytes()
    return bytes(result)


# ── Build a tiny fake GGUF for a complete Llama model ─────────────────────────

def _llama_metadata(tie_embeddings=True):
    return {
        "general.architecture": "llama",
        "llama.block_count":             N_LAYERS,
        "llama.embedding_length":        HIDDEN,
        "llama.feed_forward_length":     INTER,
        "llama.attention.head_count":    N_HEADS,
        "llama.attention.head_count_kv": N_KV,
        "llama.vocab_size":              VOCAB,
        "llama.context_length":          MAX_POS,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.freq_base":          500000.0,
    }


def _build_fake_gguf(
    path: str,
    tie_embeddings: bool = True,
    attn_norm_style: str = "attn_norm",   # "attn_norm" or "input_layernorm"
    ffn_norm_style: str = "ffn_norm",     # "ffn_norm" or "post_attention_layernorm"
    quant_projections: bool = False,       # if True, use Q4_0 for projections
):
    """
    Build a minimal but complete GGUF file for the tiny Llama config above.
    All weight values are random but valid for inference.
    """
    rng = np.random.default_rng(0)
    tensors = []

    # ─ GGML type IDs ─
    F32_ID  = 0
    Q4_0_ID = 2

    def fp32_tensor(shape):
        return rng.standard_normal(shape).astype(np.float32)

    def add_proj(name, in_f, out_f):
        """
        Add a projection tensor to the tensors list.
        GGUF logical shape: (in_f, out_f) — stored as elements, not bytes.
        """
        w = rng.standard_normal((in_f, out_f)).astype(np.float32)
        if quant_projections:
            # Q4_0 raw bytes; logical shape (in_f, out_f) passed as override
            raw_bytes = _quantize_q4_0(w)
            data = np.frombuffer(raw_bytes, dtype=np.uint8)
            tensors.append((name, data, Q4_0_ID, (in_f, out_f)))
        else:
            tensors.append((name, w, F32_ID))

    # Token embedding: GGUF shape (ne0=HIDDEN, ne1=VOCAB) — loader transposes → (VOCAB, HIDDEN)
    tensors.append(("token_embd.weight",
                    fp32_tensor((HIDDEN, VOCAB)), F32_ID))

    for i in range(N_LAYERS):
        # Norm weights: (HIDDEN,) float32
        attn_norm_name = (f"blk.{i}.attn_norm.weight"
                         if attn_norm_style == "attn_norm"
                         else f"blk.{i}.input_layernorm.weight")
        ffn_norm_name  = (f"blk.{i}.ffn_norm.weight"
                         if ffn_norm_style == "ffn_norm"
                         else f"blk.{i}.post_attention_layernorm.weight")
        tensors.append((attn_norm_name, fp32_tensor((HIDDEN,)), F32_ID))
        tensors.append((ffn_norm_name,  fp32_tensor((HIDDEN,)), F32_ID))

        # Attention projections: GGUF (in=HIDDEN, out=HIDDEN)
        add_proj(f"blk.{i}.attn_q.weight",      HIDDEN,          N_HEADS * HEAD_DIM)
        add_proj(f"blk.{i}.attn_k.weight",       HIDDEN,          N_KV * HEAD_DIM)
        add_proj(f"blk.{i}.attn_v.weight",       HIDDEN,          N_KV * HEAD_DIM)
        add_proj(f"blk.{i}.attn_output.weight",  N_HEADS * HEAD_DIM, HIDDEN)

        # FFN projections: GGUF (in, out)
        add_proj(f"blk.{i}.ffn_gate.weight", HIDDEN, INTER)
        add_proj(f"blk.{i}.ffn_up.weight",   HIDDEN, INTER)
        add_proj(f"blk.{i}.ffn_down.weight", INTER,  HIDDEN)

    # Final norm: (HIDDEN,) float32
    tensors.append(("output_norm.weight", fp32_tensor((HIDDEN,)), F32_ID))

    # LM head (only if not tied)
    if not tie_embeddings:
        add_proj("output.weight", HIDDEN, VOCAB)

    _make_gguf(path, tensors, metadata=_llama_metadata(tie_embeddings))


# ── Parametrized GGUF path fixture ─────────────────────────────────────────────

@pytest.fixture
def gguf_path(tmp_path):
    p = str(tmp_path / "model.gguf")
    _build_fake_gguf(p, tie_embeddings=True)
    return p


@pytest.fixture
def gguf_path_untied(tmp_path):
    p = str(tmp_path / "model_untied.gguf")
    _build_fake_gguf(p, tie_embeddings=False)
    return p


@pytest.fixture
def gguf_path_quant(tmp_path):
    p = str(tmp_path / "model_q4.gguf")
    _build_fake_gguf(p, tie_embeddings=True, quant_projections=True)
    return p


# ── Block 3: QuantizedLlamaModel ──────────────────────────────────────────────

class TestLoadLlamaGGUF:
    def test_returns_quantized_llama_model(self, dev, gguf_path):
        model = load_llama_gguf(gguf_path, dev)
        assert isinstance(model, QuantizedLlamaModel)

    def test_config_matches_metadata(self, dev, gguf_path):
        model = load_llama_gguf(gguf_path, dev)
        cfg = model.config
        assert cfg.num_hidden_layers       == N_LAYERS
        assert cfg.hidden_size             == HIDDEN
        assert cfg.num_attention_heads     == N_HEADS
        assert cfg.num_key_value_heads     == N_KV
        assert cfg.intermediate_size       == INTER
        assert cfg.vocab_size              == VOCAB

    def test_projection_layers_are_quant_linear(self, dev, gguf_path_quant):
        """With Q4_0 projections, layers must be QuantLinear."""
        model = load_llama_gguf(gguf_path_quant, dev)
        for block in model.blocks:
            assert isinstance(block.attn.q_proj, QuantLinear)
            assert isinstance(block.attn.k_proj, QuantLinear)
            assert isinstance(block.ffn.gate_proj, QuantLinear)

    def test_float_projections_not_quant_linear(self, dev, gguf_path):
        """F32 projections must NOT be QuantLinear."""
        from onegpu.nn.linear import Linear
        model = load_llama_gguf(gguf_path, dev)
        for block in model.blocks:
            assert isinstance(block.attn.q_proj, Linear)

    def test_norm_layers_are_rmsnorm(self, dev, gguf_path):
        model = load_llama_gguf(gguf_path, dev)
        for block in model.blocks:
            assert isinstance(block.input_layernorm,    RMSNorm)
            assert isinstance(block.post_attn_layernorm, RMSNorm)
        assert isinstance(model.norm, RMSNorm)

    def test_embedding_is_embedding(self, dev, gguf_path):
        model = load_llama_gguf(gguf_path, dev)
        assert isinstance(model.embed, Embedding)

    def test_weight_tied_lm_head(self, dev, gguf_path):
        """Tied model: lm_head.weight is same object as embed.weight."""
        from onegpu.nn.linear import Linear
        model = load_llama_gguf(gguf_path, dev)
        assert isinstance(model.lm_head, Linear)
        # Same underlying tensor data (pointer equality via storage)
        assert model.lm_head.weight is model.embed.weight

    def test_weight_untied_lm_head(self, dev, gguf_path_untied):
        """Un-tied model: output.weight present → separate lm_head layer."""
        model = load_llama_gguf(gguf_path_untied, dev)
        assert model.lm_head.weight is not model.embed.weight

    def test_alt_norm_naming(self, tmp_path, dev):
        """Both attn_norm/ffn_norm and input_layernorm/post_attention_layernorm styles."""
        p = str(tmp_path / "model_alt.gguf")
        _build_fake_gguf(p, attn_norm_style="input_layernorm",
                         ffn_norm_style="post_attention_layernorm")
        model = load_llama_gguf(p, dev)
        assert isinstance(model, QuantizedLlamaModel)

    def test_forward_output_shape(self, dev, gguf_path):
        model = load_llama_gguf(gguf_path, dev)
        cache = model.make_cache(max_batch=1, max_seq_len=MAX_POS)

        ids = torch.tensor([[1, 2, 3]], dtype=torch.long, device="cuda:0")
        out = model(ids, cache, start_pos=0)
        assert out._torch_view().shape == (1, 3, VOCAB)

    def test_forward_output_is_finite(self, dev, gguf_path):
        model = load_llama_gguf(gguf_path, dev)
        cache = model.make_cache(max_batch=1, max_seq_len=MAX_POS)

        ids = torch.tensor([[5, 10]], dtype=torch.long, device="cuda:0")
        out = model(ids, cache, start_pos=0)
        assert torch.isfinite(out._torch_view()).all()

    def test_make_cache_works(self, dev, gguf_path):
        model = load_llama_gguf(gguf_path, dev)
        cache = model.make_cache(max_batch=2, max_seq_len=64)
        assert cache is not None
        assert cache.max_batch == 2
        assert cache.max_seq_len == 64

    def test_repr_shows_quant_type(self, dev, gguf_path_quant):
        model = load_llama_gguf(gguf_path_quant, dev)
        r = repr(model)
        assert "QuantizedLlamaModel" in r
        assert "Q4_0" in r


# ── Block 4: LlamaEngine quantized API ───────────────────────────────────────

class TestLlamaEngineQuantized:
    def test_from_pretrained_quantized_returns_engine(self, dev, gguf_path):
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=False
        )
        assert isinstance(engine, LlamaEngine)

    def test_from_pretrained_quantized_flag(self, dev, gguf_path):
        """from_pretrained(path, quantized=True) must equal from_pretrained_quantized."""
        engine = LlamaEngine.from_pretrained(
            gguf_path, device_id=0, quantized=True, use_cuda_graph=False
        )
        assert isinstance(engine, LlamaEngine)

    def test_generate_returns_list_of_ints(self, dev, gguf_path):
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=False
        )
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        out = engine.generate(prompt, max_new_tokens=5)
        assert isinstance(out, list)
        assert all(isinstance(t, int) for t in out)

    def test_generate_length(self, dev, gguf_path):
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=False
        )
        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        out = engine.generate(prompt, max_new_tokens=7)
        assert len(out) == 7

    def test_stream_yields_correct_count(self, dev, gguf_path):
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=False
        )
        prompt = [1, 2, 3]
        tokens = list(engine.stream(prompt, max_new_tokens=4))
        assert len(tokens) == 4

    def test_string_prompt_without_tokenizer_raises(self, dev, gguf_path):
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=False
        )
        with pytest.raises(ValueError, match="tokenizer"):
            engine.generate("hello world", max_new_tokens=3)

    def test_generate_deterministic_greedy(self, dev, gguf_path):
        """Two greedy (temperature=0) calls must produce identical output."""
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=False
        )
        prompt = torch.tensor([[1, 5, 10]], dtype=torch.long)
        out1 = engine.generate(prompt, max_new_tokens=6, temperature=0.0)
        out2 = engine.generate(prompt, max_new_tokens=6, temperature=0.0)
        assert out1 == out2

    def test_prepare_graph_then_generate(self, dev, gguf_path):
        """prepare_graph() before generate() must not crash."""
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=True
        )
        engine.prepare_graph(max_seq_len=MAX_POS, batch_size=1)
        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        out = engine.generate(prompt, max_new_tokens=3)
        assert len(out) == 3

    def test_graph_vs_nongraph_same_first_token(self, dev, gguf_path):
        """
        The first generated token must be identical with and without CUDA graph.
        (Greedy sampling — deterministic.)
        """
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)

        engine_graph = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=True
        )
        engine_nogr  = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, use_cuda_graph=False
        )

        out_graph = engine_graph.generate(prompt, max_new_tokens=1, temperature=0.0)
        out_nogr  = engine_nogr.generate(prompt,  max_new_tokens=1, temperature=0.0)
        assert out_graph == out_nogr

    def test_kv_cache_dtype_float16(self, dev, gguf_path):
        """KV cache should be float16 by default."""
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path, device_id=0, dtype=torch.float16, use_cuda_graph=False
        )
        prompt = torch.tensor([[1]], dtype=torch.long)
        engine.generate(prompt, max_new_tokens=1)
        assert engine._cache.dtype == torch.float16

    def test_quantized_model_generate_with_quant_projections(
        self, dev, gguf_path_quant
    ):
        """Q4_0 projection weights should still produce valid output."""
        engine = LlamaEngine.from_pretrained_quantized(
            gguf_path_quant, device_id=0, use_cuda_graph=False
        )
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        out = engine.generate(prompt, max_new_tokens=4)
        assert len(out) == 4
        assert all(isinstance(t, int) for t in out)
