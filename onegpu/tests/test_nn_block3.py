"""
Phase 3 — Block 3: Transformer stack tests.

Covers SwiGLUFFN, TransformerBlock, LlamaConfig, LlamaModel, and load_llama.

SwiGLUFFN:
  - Output shape
  - Correct SwiGLU math (compare against reference formula)
  - Output is OneGPUTensor
  - dtype preservation

TransformerBlock:
  - Output shape (prefill and decode)
  - Residual connections are applied (output != attention-only path)
  - Output is OneGPUTensor
  - KV cache updated after forward

LlamaConfig:
  - Defaults match Llama 3.2 3B
  - head_dim property computed correctly
  - from_dict ignores unknown keys, preserves known ones

LlamaModel:
  - Output shape (batch, seq_len, vocab_size)
  - make_cache returns correctly-sized KVCache
  - Incremental decode: model(token, cache, start_pos=N) has correct shape
  - Weight-tying: lm_head.weight is same object as embed.weight
  - repr contains model info

load_llama (from fake checkpoint on disk):
  - Loads config.json and single-shard safetensors
  - Returns LlamaModel with correct config
  - All weights on correct device
  - Multi-shard checkpoint via index.json
"""
import json
import os
import tempfile
import pytest
import torch
import torch.nn.functional as F

from onegpu import OneGPUDevice, OneGPUTensor
from onegpu.nn import (
    Linear,
    RMSNorm,
    RotaryEmbedding,
    Embedding,
    KVCache,
    GroupedQueryAttention,
    SwiGLUFFN,
    TransformerBlock,
    LlamaConfig,
    LlamaModel,
    load_llama,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset():
    OneGPUDevice.reset_all()
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    return OneGPUDevice.get(0)


def _close(a: torch.Tensor, b: torch.Tensor, atol=1e-2, rtol=1e-2) -> bool:
    return torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _lin(dev, in_f, out_f, dtype=torch.float32):
    w = dev.tensor(torch.randn(out_f, in_f).tolist(), dtype=dtype)
    return Linear(w)


def _make_swiglu(dev, hidden=64, intermediate=128, dtype=torch.float32):
    torch.manual_seed(0)
    return SwiGLUFFN(
        gate_proj=_lin(dev, hidden, intermediate, dtype),
        up_proj=_lin(dev, hidden, intermediate, dtype),
        down_proj=_lin(dev, intermediate, hidden, dtype),
    )


def _make_block(dev, hidden=64, num_q=4, num_kv=2, head_dim=16,
                intermediate=128, max_seq=32, dtype=torch.float32):
    torch.manual_seed(42)
    rope = RotaryEmbedding(dim=head_dim, max_seq_len=max_seq, device=dev)
    attn = GroupedQueryAttention(
        q_proj=_lin(dev, hidden, num_q * head_dim, dtype),
        k_proj=_lin(dev, hidden, num_kv * head_dim, dtype),
        v_proj=_lin(dev, hidden, num_kv * head_dim, dtype),
        o_proj=_lin(dev, num_q * head_dim, hidden, dtype),
        num_q_heads=num_q,
        num_kv_heads=num_kv,
        head_dim=head_dim,
        rope=rope,
    )
    ffn = SwiGLUFFN(
        gate_proj=_lin(dev, hidden, intermediate, dtype),
        up_proj=_lin(dev, hidden, intermediate, dtype),
        down_proj=_lin(dev, intermediate, hidden, dtype),
    )
    norm1 = RMSNorm(dev.tensor(torch.ones(hidden).tolist(), dtype=dtype))
    norm2 = RMSNorm(dev.tensor(torch.ones(hidden).tolist(), dtype=dtype))
    cache = KVCache(1, 2, max_seq, num_kv, head_dim, dev, dtype=dtype)
    return TransformerBlock(attn, ffn, norm1, norm2), cache


def _make_model(dev, num_layers=2, hidden=64, num_q=4, num_kv=2,
                head_dim=16, intermediate=128, vocab=256, max_pos=64,
                dtype=torch.float32):
    torch.manual_seed(7)
    cfg = LlamaConfig(
        hidden_size=hidden,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q,
        num_key_value_heads=num_kv,
        intermediate_size=intermediate,
        vocab_size=vocab,
        max_position_embeddings=max_pos,
        rms_norm_eps=1e-5,
        rope_theta=500_000.0,
        tie_word_embeddings=True,
        torch_dtype="float32",
    )
    rope = RotaryEmbedding(dim=head_dim, max_seq_len=max_pos, device=dev)

    embed_w = dev.tensor(torch.randn(vocab, hidden).tolist(), dtype=dtype)
    embed = Embedding(embed_w)

    blocks = []
    for _ in range(num_layers):
        attn = GroupedQueryAttention(
            q_proj=_lin(dev, hidden, num_q * head_dim, dtype),
            k_proj=_lin(dev, hidden, num_kv * head_dim, dtype),
            v_proj=_lin(dev, hidden, num_kv * head_dim, dtype),
            o_proj=_lin(dev, num_q * head_dim, hidden, dtype),
            num_q_heads=num_q, num_kv_heads=num_kv, head_dim=head_dim, rope=rope,
        )
        ffn = SwiGLUFFN(
            gate_proj=_lin(dev, hidden, intermediate, dtype),
            up_proj=_lin(dev, hidden, intermediate, dtype),
            down_proj=_lin(dev, intermediate, hidden, dtype),
        )
        norm1 = RMSNorm(dev.tensor(torch.ones(hidden).tolist(), dtype=dtype))
        norm2 = RMSNorm(dev.tensor(torch.ones(hidden).tolist(), dtype=dtype))
        blocks.append(TransformerBlock(attn, ffn, norm1, norm2))

    norm = RMSNorm(dev.tensor(torch.ones(hidden).tolist(), dtype=dtype))
    lm_head = Linear(embed_w)  # weight-tied

    return LlamaModel(cfg, embed, blocks, norm, lm_head, dev)


# ── SwiGLUFFN ─────────────────────────────────────────────────────────────────

class TestSwiGLUFFN:
    def test_output_shape(self, dev):
        ffn = _make_swiglu(dev)
        x = dev.tensor(torch.randn(1, 6, 64).tolist())
        out = ffn(x)
        assert out.shape == (1, 6, 64)

    def test_output_is_onegpu_tensor(self, dev):
        ffn = _make_swiglu(dev)
        x = dev.tensor(torch.randn(1, 4, 64).tolist())
        out = ffn(x)
        assert isinstance(out, OneGPUTensor)
        assert dev.allocator.owns_handle(out.handle)

    def test_correct_math(self, dev):
        """silu(gate(x)) * up(x) piped through down should match reference."""
        torch.manual_seed(1)
        gw = torch.randn(128, 64)
        uw = torch.randn(128, 64)
        dw = torch.randn(64, 128)

        gate = Linear(dev.tensor(gw.tolist()))
        up   = Linear(dev.tensor(uw.tolist()))
        down = Linear(dev.tensor(dw.tolist()))
        ffn  = SwiGLUFFN(gate, up, down)

        x_data = torch.randn(1, 3, 64)
        x_og   = dev.tensor(x_data.tolist())
        out_og = ffn(x_og)

        # Reference (pure torch)
        g = F.silu(x_data @ gw.T)
        u = x_data @ uw.T
        ref = (g * u) @ dw.T

        assert _close(out_og._torch_view(), ref.cuda(), atol=1e-3)

    def test_batch_size_2(self, dev):
        ffn = _make_swiglu(dev)
        x = dev.tensor(torch.randn(2, 4, 64).tolist())
        out = ffn(x)
        assert out.shape == (2, 4, 64)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        ffn = _make_swiglu(dev, dtype=dtype)
        x = dev.tensor(torch.randn(1, 4, 64).tolist(), dtype=dtype)
        out = ffn(x)
        assert out.dtype == dtype

    def test_repr(self, dev):
        ffn = _make_swiglu(dev)
        r = repr(ffn)
        assert "SwiGLUFFN" in r


# ── TransformerBlock ───────────────────────────────────────────────────────────

class TestTransformerBlock:
    def test_output_shape_prefill(self, dev):
        block, cache = _make_block(dev)
        x = dev.tensor(torch.randn(1, 8, 64).tolist())
        out = block(x, cache, layer_idx=0, start_pos=0)
        assert out.shape == (1, 8, 64)

    def test_output_shape_decode(self, dev):
        block, cache = _make_block(dev)
        x_pre = dev.tensor(torch.randn(1, 4, 64).tolist())
        block(x_pre, cache, layer_idx=0, start_pos=0)
        x_dec = dev.tensor(torch.randn(1, 1, 64).tolist())
        out = block(x_dec, cache, layer_idx=0, start_pos=4)
        assert out.shape == (1, 1, 64)

    def test_output_is_onegpu_tensor(self, dev):
        block, cache = _make_block(dev)
        x = dev.tensor(torch.randn(1, 4, 64).tolist())
        out = block(x, cache, layer_idx=0, start_pos=0)
        assert isinstance(out, OneGPUTensor)

    def test_residual_applied(self, dev):
        """Block output must differ from attention-only output (FFN + residuals applied)."""
        block, cache = _make_block(dev)
        x = dev.tensor(torch.randn(1, 4, 64).tolist())
        out = block(x, cache, layer_idx=0, start_pos=0)
        # Output should not be identical to input (residual connection means
        # they share structure, but are not equal)
        assert not torch.allclose(out._torch_view(), x._torch_view())

    def test_kv_cache_updated(self, dev):
        block, cache = _make_block(dev)
        k_before, _ = cache.get(0, 4, 1)
        assert k_before.abs().sum().item() == 0.0

        x = dev.tensor(torch.randn(1, 4, 64).tolist())
        block(x, cache, layer_idx=0, start_pos=0)
        k_after, _ = cache.get(0, 4, 1)
        assert k_after.abs().sum().item() > 0.0

    def test_batch_size_2(self, dev):
        block, cache = _make_block(dev)
        x = dev.tensor(torch.randn(2, 4, 64).tolist())
        out = block(x, cache, layer_idx=0, start_pos=0)
        assert out.shape == (2, 4, 64)


# ── LlamaConfig ───────────────────────────────────────────────────────────────

class TestLlamaConfig:
    def test_head_dim(self):
        cfg = LlamaConfig(hidden_size=3072, num_attention_heads=24)
        assert cfg.head_dim == 128

    def test_defaults_llama32_3b(self):
        cfg = LlamaConfig()
        assert cfg.hidden_size == 3072
        assert cfg.num_hidden_layers == 28
        assert cfg.num_attention_heads == 24
        assert cfg.num_key_value_heads == 8
        assert cfg.intermediate_size == 8192
        assert cfg.vocab_size == 128256

    def test_from_dict_known_keys(self):
        d = {"hidden_size": 512, "num_hidden_layers": 4, "unknown_key": "ignored"}
        cfg = LlamaConfig.from_dict(d)
        assert cfg.hidden_size == 512
        assert cfg.num_hidden_layers == 4

    def test_from_dict_ignores_unknown(self):
        d = {"hidden_size": 256, "bogus_field": 999}
        cfg = LlamaConfig.from_dict(d)  # should not raise
        assert cfg.hidden_size == 256


# ── LlamaModel ────────────────────────────────────────────────────────────────

class TestLlamaModel:
    def test_output_shape_prefill(self, dev):
        model = _make_model(dev)
        cache = model.make_cache(max_batch=1, max_seq_len=32)
        ids = torch.tensor([[1, 2, 3, 4]])
        out = model(ids, cache, start_pos=0)
        assert out.shape == (1, 4, 256)

    def test_output_shape_decode(self, dev):
        model = _make_model(dev)
        cache = model.make_cache(max_batch=1, max_seq_len=32)
        ids_pre = torch.tensor([[1, 2, 3, 4]])
        model(ids_pre, cache, start_pos=0)
        ids_dec = torch.tensor([[5]])
        out = model(ids_dec, cache, start_pos=4)
        assert out.shape == (1, 1, 256)

    def test_output_is_onegpu_tensor(self, dev):
        model = _make_model(dev)
        cache = model.make_cache(1, 32)
        ids = torch.tensor([[0, 1, 2]])
        out = model(ids, cache, start_pos=0)
        assert isinstance(out, OneGPUTensor)

    def test_make_cache_shape(self, dev):
        model = _make_model(dev, num_layers=2, num_kv=2, head_dim=16)
        cache = model.make_cache(max_batch=1, max_seq_len=64)
        assert cache.num_layers == 2
        assert cache.max_batch == 1
        assert cache.max_seq_len == 64
        assert cache.num_kv_heads == 2
        assert cache.head_dim == 16

    def test_weight_tying(self, dev):
        model = _make_model(dev)
        # The lm_head and embedding should share the same underlying weight handle
        assert model.lm_head.weight.handle == model.embed.weight.handle

    def test_repr(self, dev):
        model = _make_model(dev)
        r = repr(model)
        assert "LlamaModel" in r
        assert "layers=2" in r

    def test_incremental_decode_consistency(self, dev):
        """Token-by-token decode produces valid shapes at each step."""
        model = _make_model(dev, num_layers=1, max_pos=16)
        cache = model.make_cache(1, 16)
        # Prefill 3 tokens
        ids_pre = torch.tensor([[10, 20, 30]])
        model(ids_pre, cache, start_pos=0)
        # Decode 3 more tokens one at a time
        for i in range(3, 6):
            ids = torch.tensor([[i + 40]])
            out = model(ids, cache, start_pos=i)
            assert out.shape == (1, 1, 256), f"wrong shape at step {i}"

    def test_batch_size_2(self, dev):
        model = _make_model(dev, num_layers=1)
        cache = model.make_cache(max_batch=2, max_seq_len=32)
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        out = model(ids, cache, start_pos=0)
        assert out.shape == (2, 3, 256)


# ── load_llama (fake checkpoint) ───────────────────────────────────────────────

def _write_fake_checkpoint(tmp_dir: str, cfg: dict, weights: dict, multi_shard=False):
    """Write config.json + safetensors shard(s) to tmp_dir."""
    import safetensors.torch as st

    config_path = os.path.join(tmp_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(cfg, f)

    if not multi_shard:
        shard_path = os.path.join(tmp_dir, "model.safetensors")
        st.save_file(weights, shard_path)
    else:
        # Split into two shards
        keys = list(weights.keys())
        half = len(keys) // 2
        shard1 = {k: weights[k] for k in keys[:half]}
        shard2 = {k: weights[k] for k in keys[half:]}
        st.save_file(shard1, os.path.join(tmp_dir, "model-00001-of-00002.safetensors"))
        st.save_file(shard2, os.path.join(tmp_dir, "model-00002-of-00002.safetensors"))
        index = {"weight_map": {}}
        for k in keys[:half]:
            index["weight_map"][k] = "model-00001-of-00002.safetensors"
        for k in keys[half:]:
            index["weight_map"][k] = "model-00002-of-00002.safetensors"
        with open(os.path.join(tmp_dir, "model.safetensors.index.json"), "w") as f:
            json.dump(index, f)


def _fake_weights(cfg: dict) -> dict:
    """Generate random weights matching a tiny LlamaConfig."""
    H = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    Nq = cfg["num_attention_heads"]
    Nkv = cfg["num_key_value_heads"]
    D = H // Nq  # head_dim
    I = cfg["intermediate_size"]
    V = cfg["vocab_size"]

    weights = {}
    weights["model.embed_tokens.weight"] = torch.randn(V, H, dtype=torch.float32)
    for i in range(L):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"]          = torch.ones(H)
        weights[f"{p}.post_attention_layernorm.weight"] = torch.ones(H)
        weights[f"{p}.self_attn.q_proj.weight"]         = torch.randn(Nq * D, H)
        weights[f"{p}.self_attn.k_proj.weight"]         = torch.randn(Nkv * D, H)
        weights[f"{p}.self_attn.v_proj.weight"]         = torch.randn(Nkv * D, H)
        weights[f"{p}.self_attn.o_proj.weight"]         = torch.randn(H, Nq * D)
        weights[f"{p}.mlp.gate_proj.weight"]            = torch.randn(I, H)
        weights[f"{p}.mlp.up_proj.weight"]              = torch.randn(I, H)
        weights[f"{p}.mlp.down_proj.weight"]            = torch.randn(H, I)
    weights["model.norm.weight"] = torch.ones(H)
    return weights


class TestLoadLlama:
    _tiny_cfg = {
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 128,
        "vocab_size": 256,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": True,
        "torch_dtype": "float32",
    }

    def test_single_shard_loads(self, dev):
        with tempfile.TemporaryDirectory() as tmp:
            _write_fake_checkpoint(tmp, self._tiny_cfg, _fake_weights(self._tiny_cfg))
            model = load_llama(tmp, dev, dtype=torch.float32)
        assert isinstance(model, LlamaModel)
        assert model.config.hidden_size == 64
        assert len(model.blocks) == 2

    def test_config_parsed_correctly(self, dev):
        with tempfile.TemporaryDirectory() as tmp:
            _write_fake_checkpoint(tmp, self._tiny_cfg, _fake_weights(self._tiny_cfg))
            model = load_llama(tmp, dev, dtype=torch.float32)
        assert model.config.num_attention_heads == 4
        assert model.config.num_key_value_heads == 2
        assert model.config.vocab_size == 256

    def test_forward_pass_after_load(self, dev):
        with tempfile.TemporaryDirectory() as tmp:
            _write_fake_checkpoint(tmp, self._tiny_cfg, _fake_weights(self._tiny_cfg))
            model = load_llama(tmp, dev, dtype=torch.float32)
        cache = model.make_cache(1, 32)
        ids = torch.tensor([[1, 2, 3]])
        out = model(ids, cache, start_pos=0)
        assert out.shape == (1, 3, 256)

    def test_weight_tying_preserved(self, dev):
        with tempfile.TemporaryDirectory() as tmp:
            _write_fake_checkpoint(tmp, self._tiny_cfg, _fake_weights(self._tiny_cfg))
            model = load_llama(tmp, dev, dtype=torch.float32)
        assert model.lm_head.weight.handle == model.embed.weight.handle

    def test_multi_shard_loads(self, dev):
        with tempfile.TemporaryDirectory() as tmp:
            _write_fake_checkpoint(
                tmp, self._tiny_cfg, _fake_weights(self._tiny_cfg), multi_shard=True
            )
            model = load_llama(tmp, dev, dtype=torch.float32)
        assert isinstance(model, LlamaModel)
        assert len(model.blocks) == 2

    def test_missing_checkpoint_raises(self, dev):
        with tempfile.TemporaryDirectory() as tmp:
            # Write only config.json, no weights
            with open(os.path.join(tmp, "config.json"), "w") as f:
                json.dump(self._tiny_cfg, f)
            with pytest.raises(FileNotFoundError):
                load_llama(tmp, dev)

    def test_dtype_override(self, dev):
        with tempfile.TemporaryDirectory() as tmp:
            _write_fake_checkpoint(tmp, self._tiny_cfg, _fake_weights(self._tiny_cfg))
            model = load_llama(tmp, dev, dtype=torch.float16)
        # All weight tensors should be fp16
        assert model.embed.weight.dtype == torch.float16
        assert model.blocks[0].attn.q_proj.weight.dtype == torch.float16
