"""
Tests for benchmark_prefill in onegpu/bench/bench.py.

All CUDA operations are mocked — tests run without a GPU.
No performance assertions; only functional correctness.

Covers:
  - benchmark_prefill returns expected keys
  - tokens_per_sec and ms_per_token are positive floats
  - engine._model is called the correct number of times
    (n_warmup + n_timed passes)
  - cache.clear() is called between runs
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch, call
import pytest
import torch

from onegpu.bench.bench import benchmark_prefill


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_engine():
    """Minimal engine mock: exposes _model with a callable that accepts
    (input_ids, cache, start_pos=0) and config."""
    engine = MagicMock()

    # Config for make_cache
    cfg = MagicMock()
    cfg.num_hidden_layers = 2
    cfg.num_key_value_heads = 2
    cfg.head_dim = 8
    engine._model.config = cfg

    # make_cache returns a cache mock
    cache = MagicMock()
    engine._model.make_cache.return_value = cache

    # _model() returns a dummy logits tensor (device-agnostic)
    dummy_logits = MagicMock()
    engine._model.return_value = dummy_logits

    return engine


@pytest.fixture
def input_ids():
    """Tiny (1, 8) prompt on CPU — mocked CUDA Event doesn't need real GPU."""
    return torch.zeros(1, 8, dtype=torch.long)


# ── Timing helpers mocked ─────────────────────────────────────────────────────

def _make_event_mock(elapsed_ms: float):
    """Returns a pair (start, end) of CUDA Event mocks where
    start.elapsed_time(end) == elapsed_ms."""
    evt = MagicMock()
    evt.elapsed_time.return_value = elapsed_ms
    return evt


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestBenchmarkPrefill:

    def _run(self, engine, input_ids, device_id=0,
             n_warmup=3, n_timed=5, elapsed_ms=10.0):
        """Patch CUDA ops and run benchmark_prefill."""
        with (
            patch("torch.cuda.Event") as mock_event_cls,
            patch("torch.cuda.synchronize"),
        ):
            # All Event instances return elapsed_ms per call
            evt_instance = MagicMock()
            evt_instance.elapsed_time.return_value = elapsed_ms
            mock_event_cls.return_value = evt_instance

            return benchmark_prefill(
                engine, input_ids, device_id,
                n_warmup=n_warmup, n_timed=n_timed,
            )

    def test_returns_expected_keys(self, mock_engine, input_ids):
        result = self._run(mock_engine, input_ids)
        assert "tokens_per_sec" in result
        assert "ms_per_token" in result

    def test_tokens_per_sec_is_positive(self, mock_engine, input_ids):
        result = self._run(mock_engine, input_ids)
        assert result["tokens_per_sec"] > 0.0

    def test_ms_per_token_is_positive(self, mock_engine, input_ids):
        result = self._run(mock_engine, input_ids)
        assert result["ms_per_token"] > 0.0

    def test_model_called_correct_number_of_times(self, mock_engine, input_ids):
        n_warmup = 2
        n_timed = 4
        self._run(mock_engine, input_ids, n_warmup=n_warmup, n_timed=n_timed)
        # warmup + timed passes
        assert mock_engine._model.call_count == n_warmup + n_timed

    def test_cache_clear_called_each_pass(self, mock_engine, input_ids):
        n_warmup = 2
        n_timed = 3
        self._run(mock_engine, input_ids, n_warmup=n_warmup, n_timed=n_timed)
        cache = mock_engine._model.make_cache.return_value
        # clear() once per warmup + once per timed pass
        assert cache.clear.call_count == n_warmup + n_timed

    def test_arithmetic_correctness(self, mock_engine, input_ids):
        """With elapsed_ms=20.0, 5 timed passes, seq_len=8:
        avg_ms = 20.0
        ms_per_token = 20.0 / 8 = 2.5
        tokens_per_sec = (8 / 20.0) * 1000 = 400.0
        """
        result = self._run(
            mock_engine, input_ids, n_warmup=3, n_timed=5, elapsed_ms=20.0
        )
        assert abs(result["ms_per_token"] - 2.5) < 1e-6
        assert abs(result["tokens_per_sec"] - 400.0) < 1e-4

    def test_make_cache_called_once(self, mock_engine, input_ids):
        self._run(mock_engine, input_ids)
        mock_engine._model.make_cache.assert_called_once()

    def test_returns_floats(self, mock_engine, input_ids):
        result = self._run(mock_engine, input_ids)
        assert isinstance(result["tokens_per_sec"], float)
        assert isinstance(result["ms_per_token"], float)
