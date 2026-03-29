"""
Phase 3 — Block 4: CUDA graphs + sampling + generation loop.

Covers:
  sampling.greedy:
    - Returns argmax
    - Works on (batch, vocab) tensor
    - Deterministic

  sampling.sample:
    - temperature=0.0 → greedy
    - temperature=1.0, top_p=1.0 → valid token in range
    - top_p < 1.0 restricts candidate set
    - 3-D input (batch, seq, vocab) uses last position

  sampling._top_p_filter:
    - Returns -inf outside nucleus
    - Keeps at least one valid token
    - With very low top_p, only highest-prob token survives

  CapturedDecodeGraph:
    - Can be constructed from a small model + cache
    - step() returns correct shape (batch, vocab)
    - Consecutive steps produce different logits (position advances)
    - Graph results numerically match non-graph results

  LlamaEngine:
    - generate() returns list of correct length
    - stream() yields correct number of tokens
    - temperature=0.0 → deterministic output
    - generate() works with tensor input (no tokenizer)
    - use_cuda_graph=False falls back to regular path
    - use_cuda_graph=True auto-captures on first call
    - prepare_graph() pre-captures the graph
    - Batch size > 1 falls back gracefully to non-graph path
    - repr() contains useful info
"""
import pytest
import torch
import torch.nn.functional as F

from onegpu import OneGPUDevice, OneGPUTensor, LlamaEngine
from onegpu.nn import (
    Linear, RMSNorm, RotaryEmbedding, Embedding,
    KVCache, GroupedQueryAttention, SwiGLUFFN,
    TransformerBlock, LlamaConfig, LlamaModel,
    greedy, sample,
)
from onegpu.nn.sampling import _top_p_filter
from onegpu.engine import CapturedDecodeGraph


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset():
    OneGPUDevice.reset_all()
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    return OneGPUDevice.get(0)


def _close(a, b, atol=1e-2, rtol=1e-2):
    return torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)


# ── Tiny model factory (reused across tests) ───────────────────────────────────

def _lin(dev, in_f, out_f, dtype=torch.float32):
    w = dev.tensor(torch.randn(out_f, in_f).tolist(), dtype=dtype)
    return Linear(w)


def _make_tiny_model(dev, num_layers=1, hidden=64, num_q=4, num_kv=2,
                     head_dim=16, intermediate=128, vocab=256, max_pos=64,
                     dtype=torch.float32):
    torch.manual_seed(99)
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
            num_q_heads=num_q, num_kv_heads=num_kv,
            head_dim=head_dim, rope=rope,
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


# ── sampling.greedy ────────────────────────────────────────────────────────────

class TestGreedy:
    def test_returns_argmax(self):
        logits = torch.tensor([[0.1, 5.0, 0.3, -1.0]])
        out = greedy(logits)
        assert out.item() == 1   # index of 5.0

    def test_batch(self):
        logits = torch.tensor([[0.1, 5.0], [3.0, 1.0]])
        out = greedy(logits)
        assert out[0].item() == 1
        assert out[1].item() == 0

    def test_deterministic(self):
        logits = torch.randn(4, 100)
        assert torch.equal(greedy(logits), greedy(logits))

    def test_returns_long(self):
        logits = torch.randn(2, 50)
        assert greedy(logits).dtype == torch.long


# ── sampling.sample ────────────────────────────────────────────────────────────

class TestSample:
    def test_temperature_zero_is_greedy(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 128)
        assert sample(logits, temperature=0.0).item() == greedy(logits).item()

    def test_output_in_vocab_range(self):
        torch.manual_seed(1)
        logits = torch.randn(1, 256)
        tok = sample(logits, temperature=1.0, top_p=1.0)
        assert 0 <= tok.item() < 256

    def test_batch_output_shape(self):
        logits = torch.randn(4, 100)
        out = sample(logits, temperature=1.0)
        assert out.shape == (4,)
        assert out.dtype == torch.long

    def test_3d_input_uses_last_pos(self):
        """(batch, seq, vocab) → uses position -1."""
        torch.manual_seed(2)
        logits = torch.randn(1, 6, 128)
        out = sample(logits, temperature=0.0)
        expected = greedy(logits[:, -1, :])
        assert out.item() == expected.item()

    def test_cuda_tensor(self):
        logits = torch.randn(1, 64, device="cuda:0")
        out = sample(logits, temperature=1.0)
        assert 0 <= out.item() < 64


# ── sampling._top_p_filter ────────────────────────────────────────────────────

class TestTopPFilter:
    def test_keeps_highest_prob(self):
        """With very low top_p only the top token should survive."""
        logits = torch.tensor([[100.0, 0.0, 0.0, 0.0]])
        filtered = _top_p_filter(logits, top_p=0.01)
        # Token 0 has overwhelming probability — should survive
        assert filtered[0, 0].item() > float("-inf")
        # Others should be masked
        assert filtered[0, 1].item() == float("-inf")

    def test_at_least_one_token_survives(self):
        logits = torch.randn(1, 128)
        filtered = _top_p_filter(logits, top_p=0.1)
        assert (filtered > float("-inf")).any()

    def test_top_p_1_leaves_all_intact(self):
        """top_p=1.0 should not filter anything."""
        logits = torch.randn(1, 128)
        filtered = _top_p_filter(logits, top_p=1.0)
        # All logits should remain unchanged (none set to -inf)
        assert torch.equal(filtered, logits)

    def test_reduces_candidate_count(self):
        """Filtered logits should have strictly fewer non-inf tokens."""
        logits = torch.randn(1, 1000)
        filtered = _top_p_filter(logits, top_p=0.5)
        n_valid = (filtered > float("-inf")).sum().item()
        assert n_valid < 1000

    def test_sample_with_top_p_stays_in_range(self):
        torch.manual_seed(42)
        logits = torch.randn(1, 256)
        tok = sample(logits, temperature=1.0, top_p=0.9)
        assert 0 <= tok.item() < 256


# ── CapturedDecodeGraph ────────────────────────────────────────────────────────

class TestCapturedDecodeGraph:
    def test_can_construct(self, dev):
        model = _make_tiny_model(dev, num_layers=1, max_pos=32)
        cache = model.make_cache(max_batch=1, max_seq_len=32)
        graph = CapturedDecodeGraph(model, cache, batch_size=1, device=dev)
        assert graph._graph is not None

    def test_step_output_shape(self, dev):
        model = _make_tiny_model(dev, num_layers=1, max_pos=32)
        cache = model.make_cache(1, 32)
        # Prefill one token so the cache has data at position 0
        ids = torch.tensor([[1]], device="cuda:0")
        model(ids, cache, start_pos=0)
        graph = CapturedDecodeGraph(model, cache, 1, dev)
        logits = graph.step(token_id=2, cur_pos=1)
        assert logits.shape == (1, 256)

    def test_step_returns_float_tensor(self, dev):
        model = _make_tiny_model(dev, num_layers=1, max_pos=32)
        cache = model.make_cache(1, 32)
        graph = CapturedDecodeGraph(model, cache, 1, dev)
        logits = graph.step(token_id=0, cur_pos=0)
        assert logits.is_floating_point()
        assert logits.is_cuda

    def test_consecutive_steps_differ(self, dev):
        """Different positions → different logits (RoPE is position-sensitive)."""
        model = _make_tiny_model(dev, num_layers=1, max_pos=32)
        cache = model.make_cache(1, 32)
        graph = CapturedDecodeGraph(model, cache, 1, dev)
        l0 = graph.step(token_id=1, cur_pos=0)
        l1 = graph.step(token_id=1, cur_pos=1)
        assert not torch.allclose(l0, l1)

    def test_graph_matches_nongraph(self, dev):
        """
        Graph decode at position P should match non-graph decode at the same
        position, given identical KV cache contents (same prefill).
        """
        torch.manual_seed(7)
        model = _make_tiny_model(dev, num_layers=1, max_pos=32)

        # Two separate caches — same model, independent storage
        cache_nongraph = model.make_cache(1, 32)
        cache_graph    = model.make_cache(1, 32)

        # Prefill both caches with the same 2-token prompt
        prompt = torch.tensor([[10, 20]], dtype=torch.long, device="cuda:0")
        model(prompt, cache_nongraph, start_pos=0)
        model(prompt, cache_graph,    start_pos=0)

        # Non-graph decode at position 2
        dec_id = torch.tensor([[30]], dtype=torch.long, device="cuda:0")
        logits_og = model(dec_id, cache_nongraph, start_pos=2)
        logits_nongraph = logits_og._torch_view()[:, 0, :]   # (1, vocab)

        # Graph decode at position 2
        graph = CapturedDecodeGraph(model, cache_graph, 1, dev)
        logits_graph = graph.step(token_id=30, cur_pos=2)

        assert _close(logits_graph, logits_nongraph, atol=1e-2), \
            f"max diff = {(logits_graph - logits_nongraph).abs().max().item():.4f}"

    def test_graph_clones_output(self, dev):
        """Each step() call returns an independent tensor (no aliasing)."""
        model = _make_tiny_model(dev, num_layers=1, max_pos=32)
        cache = model.make_cache(1, 32)
        graph = CapturedDecodeGraph(model, cache, 1, dev)
        l0 = graph.step(1, 0)
        l0_copy = l0.clone()
        graph.step(2, 1)
        # l0 must not have been modified by the second step
        assert torch.equal(l0, l0_copy)


# ── LlamaEngine ────────────────────────────────────────────────────────────────

class TestLlamaEngine:
    def _engine(self, dev, use_cuda_graph=False, num_layers=1):
        model = _make_tiny_model(dev, num_layers=num_layers, max_pos=64)
        return LlamaEngine(model, dev, tokenizer=None,
                           use_cuda_graph=use_cuda_graph)

    def test_generate_returns_list(self, dev):
        engine = self._engine(dev)
        ids = torch.tensor([[1, 2, 3]])
        out = engine.generate(ids, max_new_tokens=5, max_seq_len=32)
        assert isinstance(out, list)
        assert len(out) == 5

    def test_generate_length(self, dev):
        engine = self._engine(dev)
        ids = torch.tensor([[5, 6]])
        for n in [1, 3, 8]:
            engine._cache = None   # reset cache
            out = engine.generate(ids, max_new_tokens=n, max_seq_len=32)
            assert len(out) == n, f"expected {n} tokens, got {len(out)}"

    def test_stream_yields_ints(self, dev):
        engine = self._engine(dev)
        ids = torch.tensor([[1, 2]])
        tokens = list(engine.stream(ids, max_new_tokens=4, max_seq_len=32))
        assert all(isinstance(t, int) for t in tokens)
        assert len(tokens) == 4

    def test_temperature_zero_deterministic(self, dev):
        engine = self._engine(dev)
        ids = torch.tensor([[7, 8, 9]])
        out1 = engine.generate(ids, max_new_tokens=6, temperature=0.0,
                               max_seq_len=32)
        engine._cache = None
        out2 = engine.generate(ids, max_new_tokens=6, temperature=0.0,
                               max_seq_len=32)
        assert out1 == out2

    def test_token_ids_in_vocab_range(self, dev):
        engine = self._engine(dev)
        ids = torch.tensor([[0, 1, 2, 3]])
        out = engine.generate(ids, max_new_tokens=10, max_seq_len=32)
        assert all(0 <= t < 256 for t in out)

    def test_1d_input_accepted(self, dev):
        engine = self._engine(dev)
        ids = torch.tensor([1, 2, 3])   # 1-D
        out = engine.generate(ids, max_new_tokens=3, max_seq_len=32)
        assert len(out) == 3

    def test_list_input_accepted(self, dev):
        engine = self._engine(dev)
        out = engine.generate([1, 2, 3], max_new_tokens=3, max_seq_len=32)
        assert len(out) == 3

    def test_nongraph_path(self, dev):
        """use_cuda_graph=False → regular forward, same interface."""
        engine = self._engine(dev, use_cuda_graph=False)
        ids = torch.tensor([[1, 2, 3]])
        out = engine.generate(ids, max_new_tokens=4, max_seq_len=32)
        assert len(out) == 4

    def test_graph_path_output_length(self, dev):
        """use_cuda_graph=True → graph-accelerated decode, same length."""
        engine = self._engine(dev, use_cuda_graph=True)
        ids = torch.tensor([[1, 2]])
        out = engine.generate(ids, max_new_tokens=5, max_seq_len=32)
        assert len(out) == 5

    def test_prepare_graph_captures(self, dev):
        engine = self._engine(dev, use_cuda_graph=True)
        # Cache must be created first so prepare_graph can use it
        engine._cache = engine._model.make_cache(max_batch=1, max_seq_len=32)
        engine.prepare_graph(max_seq_len=32, batch_size=1)
        assert engine._decode_graph is not None

    def test_graph_path_deterministic_with_temperature_zero(self, dev):
        engine = self._engine(dev, use_cuda_graph=True)
        ids = torch.tensor([[1, 2, 3]])
        out1 = engine.generate(ids, max_new_tokens=5, temperature=0.0,
                               max_seq_len=32)
        engine._cache = None
        engine._decode_graph = None
        out2 = engine.generate(ids, max_new_tokens=5, temperature=0.0,
                               max_seq_len=32)
        assert out1 == out2

    def test_graph_matches_nongraph_deterministic(self, dev):
        """Graph-path and non-graph-path with temperature=0 must agree."""
        model = _make_tiny_model(dev, num_layers=1, max_pos=32)
        ids = torch.tensor([[1, 2, 3]])

        engine_ng = LlamaEngine(model, dev, use_cuda_graph=False)
        engine_g  = LlamaEngine(model, dev, use_cuda_graph=True)

        out_ng = engine_ng.generate(ids, max_new_tokens=5, temperature=0.0,
                                    max_seq_len=32)
        out_g  = engine_g.generate(ids, max_new_tokens=5, temperature=0.0,
                                   max_seq_len=32)
        assert out_ng == out_g, f"non-graph={out_ng}  graph={out_g}"

    def test_cache_cleared_between_generates(self, dev):
        """Two calls to generate should produce independent results."""
        engine = self._engine(dev, use_cuda_graph=False)
        ids1 = torch.tensor([[1, 2]])
        ids2 = torch.tensor([[50, 60]])
        # Both should complete without error
        out1 = engine.generate(ids1, max_new_tokens=4, temperature=0.0,
                               max_seq_len=32)
        out2 = engine.generate(ids2, max_new_tokens=4, temperature=0.0,
                               max_seq_len=32)
        assert len(out1) == 4
        assert len(out2) == 4

    def test_repr(self, dev):
        engine = self._engine(dev)
        r = repr(engine)
        assert "LlamaEngine" in r

    def test_no_tokenizer_string_raises(self, dev):
        engine = self._engine(dev)
        with pytest.raises(ValueError, match="tokenizer"):
            engine.generate("Hello world", max_new_tokens=5, max_seq_len=32)
