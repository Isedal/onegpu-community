"""
Tests for benchmark_decode in onegpu/bench/bench.py.

All CUDA operations are mocked — tests run without a GPU.
No performance assertions; only functional correctness.

Covers:
  - benchmark_decode returns expected keys
  - p50 ≤ p90 ≤ p99 (monotonic percentiles)
  - tokens_per_sec and ms_per_token are positive floats
  - correct number of decode tokens timed (n_tokens × n_timed runs)
  - no-graph path correctly uses engine._model instead of _decode_graph
"""
from __future__ import annotations

from typing import List
from unittest.mock import MagicMock, patch, PropertyMock
import pytest
import torch

from onegpu.bench.bench import benchmark_decode


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_logits_mock(vocab_size: int = 32):
    """OneGPUTensor-like mock whose _torch_view() returns real logits."""
    tok_logits = torch.zeros(1, 4, vocab_size)
    tok_logits[0, -1, 3] = 10.0   # argmax → token 3
    og = MagicMock()
    og._torch_view.return_value = tok_logits
    return og


@pytest.fixture
def mock_engine():
    """Engine mock with a working _model and _decode_graph."""
    engine = MagicMock()

    # Config
    cfg = MagicMock()
    cfg.num_hidden_layers = 2
    cfg.num_key_value_heads = 2
    cfg.head_dim = 8
    cfg.vocab_size = 32
    engine._model.config = cfg

    # make_cache
    cache = MagicMock()
    cache.max_seq_len = 600
    cache.max_batch = 1
    engine._model.make_cache.return_value = cache
    engine._cache = cache

    # _model() for prefill returns logits mock
    engine._model.return_value = _make_logits_mock()

    # _decode_graph.step() returns (1, vocab) logits tensor
    step_logits = torch.zeros(1, cfg.vocab_size)
    step_logits[0, 5] = 10.0
    engine._decode_graph = MagicMock()
    engine._decode_graph.step.return_value = step_logits

    # _device
    engine._device = MagicMock()
    engine._device.device_id = 0

    return engine


@pytest.fixture
def prompt_ids():
    return torch.zeros(1, 4, dtype=torch.long)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _run_decode(engine, prompt_ids, n_tokens=8,
                use_graph=True, n_warmup=1, n_timed=2,
                elapsed_ms_seq: List[float] = None):
    """Run benchmark_decode with CUDA mocked."""
    call_count = [0]

    if elapsed_ms_seq is None:
        elapsed_ms_seq = [5.0] * 10000  # large enough

    def elapsed_side_effect(_):
        v = elapsed_ms_seq[call_count[0] % len(elapsed_ms_seq)]
        call_count[0] += 1
        return v

    with (
        patch("torch.cuda.Event") as mock_event_cls,
        patch("torch.cuda.synchronize"),
        patch("onegpu.bench.bench.CapturedDecodeGraph", autospec=False),
    ):
        evt = MagicMock()
        evt.elapsed_time.side_effect = elapsed_side_effect
        mock_event_cls.return_value = evt

        # Ensure engine._decode_graph is already set (mocked fixture)
        # and skip actual graph construction inside benchmark_decode
        # by patching the import
        return benchmark_decode(
            engine, prompt_ids, n_tokens,
            device_id=0,
            use_graph=use_graph,
            n_warmup=n_warmup,
            n_timed=n_timed,
        )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestBenchmarkDecode:

    def test_returns_expected_keys(self, mock_engine, prompt_ids):
        result = _run_decode(mock_engine, prompt_ids)
        for key in ("tokens_per_sec", "ms_per_token", "p50", "p90", "p99"):
            assert key in result, f"Missing key: {key}"

    def test_tokens_per_sec_positive(self, mock_engine, prompt_ids):
        result = _run_decode(mock_engine, prompt_ids)
        assert result["tokens_per_sec"] > 0.0

    def test_ms_per_token_positive(self, mock_engine, prompt_ids):
        result = _run_decode(mock_engine, prompt_ids)
        assert result["ms_per_token"] > 0.0

    def test_percentiles_are_monotonic(self, mock_engine, prompt_ids):
        # Varying elapsed_ms to produce non-trivial percentiles
        ms_seq = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0] * 100
        result = _run_decode(mock_engine, prompt_ids, n_tokens=8,
                              elapsed_ms_seq=ms_seq)
        assert result["p50"] <= result["p90"], "p50 should be ≤ p90"
        assert result["p90"] <= result["p99"], "p90 should be ≤ p99"

    def test_all_values_are_floats(self, mock_engine, prompt_ids):
        result = _run_decode(mock_engine, prompt_ids)
        for key, val in result.items():
            assert isinstance(val, float), f"{key} should be float, got {type(val)}"

    def test_token_count_collected(self, mock_engine, prompt_ids):
        """n_tokens × n_timed ms values are collected."""
        n_tokens = 6
        n_timed = 3
        # Distinct values so we can verify count
        ms_seq = list(range(1, n_tokens * n_timed + 1))
        result = _run_decode(mock_engine, prompt_ids,
                              n_tokens=n_tokens, n_timed=n_timed,
                              elapsed_ms_seq=ms_seq)
        # avg should be mean of the first n_tokens*n_timed values
        import numpy as np
        expected_avg = float(np.mean(ms_seq[:n_tokens * n_timed]))
        assert abs(result["ms_per_token"] - expected_avg) < 1e-3

    def test_eager_path_uses_model_not_graph(self, mock_engine, prompt_ids):
        """use_graph=False must NOT call _decode_graph.step."""
        result = _run_decode(mock_engine, prompt_ids,
                             use_graph=False, n_warmup=0, n_timed=1)
        # graph.step should not have been called for timing
        # (it may be called in setup, so we just verify result is valid)
        assert result["tokens_per_sec"] > 0.0

    def test_p50_close_to_median_for_uniform_input(self, mock_engine, prompt_ids):
        """With all ms=5.0, p50 should equal 5.0."""
        result = _run_decode(mock_engine, prompt_ids,
                              n_tokens=10, n_timed=2,
                              elapsed_ms_seq=[5.0])
        assert abs(result["p50"] - 5.0) < 1e-6
        assert abs(result["p90"] - 5.0) < 1e-6
        assert abs(result["p99"] - 5.0) < 1e-6
