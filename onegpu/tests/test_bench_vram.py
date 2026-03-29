"""
Tests for get_vram_usage and print_summary in onegpu/bench/bench.py.

All CUDA operations are mocked — tests run without a GPU.
No performance assertions; only functional correctness.

Covers:
  get_vram_usage:
    - Returns expected keys
    - peak_mb and steady_mb are correctly converted from bytes to MB
    - kv_cache_mb formula matches analytical calculation
    - kv_cache_mb scales correctly with config parameters

  print_summary:
    - Runs without error
    - Output contains key labels
"""
from __future__ import annotations

from io import StringIO
from unittest.mock import patch, MagicMock
import pytest
import torch

from onegpu.bench.bench import get_vram_usage, print_summary


# ── Fake config ───────────────────────────────────────────────────────────────

class FakeConfig:
    """Minimal LlamaConfig stand-in for formula testing."""
    def __init__(self, layers=4, kv_heads=2, head_dim=8):
        self.num_hidden_layers = layers
        self.num_key_value_heads = kv_heads
        self.head_dim = head_dim


# ── Tests: get_vram_usage ─────────────────────────────────────────────────────

class TestGetVRAMUsage:

    def _run(self, peak_bytes: int, steady_bytes: int,
             cfg: FakeConfig = None, max_seq: int = 512,
             max_batch: int = 1, dtype=torch.float16) -> dict:
        if cfg is None:
            cfg = FakeConfig()
        with (
            patch("torch.cuda.max_memory_allocated", return_value=peak_bytes),
            patch("torch.cuda.memory_allocated",     return_value=steady_bytes),
        ):
            return get_vram_usage(0, cfg, max_seq, max_batch, dtype)

    def test_returns_expected_keys(self):
        cfg = FakeConfig()
        result = self._run(1_000_000, 500_000, cfg)
        assert "peak_mb"     in result
        assert "steady_mb"   in result
        assert "kv_cache_mb" in result

    def test_peak_mb_conversion(self):
        cfg = FakeConfig()
        result = self._run(peak_bytes=2_000_000, steady_bytes=0, cfg=cfg)
        assert abs(result["peak_mb"] - 2.0) < 1e-9

    def test_steady_mb_conversion(self):
        cfg = FakeConfig()
        result = self._run(peak_bytes=0, steady_bytes=3_500_000, cfg=cfg)
        assert abs(result["steady_mb"] - 3.5) < 1e-9

    def test_kv_cache_formula_fp16(self):
        """
        FakeConfig: layers=4, kv_heads=2, head_dim=8
        max_seq=512, max_batch=1, dtype=fp16 (2 bytes)

        kv_bytes = 2 * 4 * 1 * 2 * 512 * 8 * 2 = 131072
        kv_cache_mb = 131072 / 1e6 = 0.131072
        """
        cfg = FakeConfig(layers=4, kv_heads=2, head_dim=8)
        result = self._run(0, 0, cfg, max_seq=512, max_batch=1,
                           dtype=torch.float16)
        expected = (2 * 4 * 1 * 2 * 512 * 8 * 2) / 1e6
        assert abs(result["kv_cache_mb"] - expected) < 1e-9

    def test_kv_cache_scales_with_layers(self):
        cfg_4  = FakeConfig(layers=4)
        cfg_8  = FakeConfig(layers=8)
        r4 = self._run(0, 0, cfg_4)
        r8 = self._run(0, 0, cfg_8)
        assert abs(r8["kv_cache_mb"] - 2.0 * r4["kv_cache_mb"]) < 1e-9

    def test_kv_cache_scales_with_batch(self):
        cfg = FakeConfig()
        r1 = self._run(0, 0, cfg, max_batch=1)
        r2 = self._run(0, 0, cfg, max_batch=2)
        assert abs(r2["kv_cache_mb"] - 2.0 * r1["kv_cache_mb"]) < 1e-9

    def test_kv_cache_fp32_double_fp16(self):
        """fp32 (4 bytes) should give exactly 2x the kv_cache_mb of fp16 (2 bytes)."""
        cfg = FakeConfig()
        r16 = self._run(0, 0, cfg, dtype=torch.float16)
        r32 = self._run(0, 0, cfg, dtype=torch.float32)
        assert abs(r32["kv_cache_mb"] - 2.0 * r16["kv_cache_mb"]) < 1e-9

    def test_all_values_are_floats(self):
        cfg = FakeConfig()
        result = self._run(1_000_000, 500_000, cfg)
        for key, val in result.items():
            assert isinstance(val, float), f"{key} should be float"

    def test_peak_zero_when_no_allocation(self):
        cfg = FakeConfig()
        result = self._run(0, 0, cfg)
        assert result["peak_mb"] == 0.0
        assert result["steady_mb"] == 0.0


# ── Tests: print_summary ──────────────────────────────────────────────────────

class TestPrintSummary:

    def _capture_output(self, **kwargs) -> str:
        prefill = {"tokens_per_sec": 1234.5, "ms_per_token": 0.81}
        decode  = {"tokens_per_sec": 987.6,  "ms_per_token": 1.01,
                   "p50": 1.0, "p90": 1.2, "p99": 1.5}
        vram    = {"peak_mb": 4200.0, "steady_mb": 3900.0, "kv_cache_mb": 468.0}

        with (
            patch("torch.cuda.get_device_name", return_value="RTX 3060"),
            patch("builtins.print") as mock_print,
        ):
            print_summary(
                model_name="llama-3.2-3b",
                dtype_str=kwargs.get("dtype_str", "bf16"),
                quantized=kwargs.get("quantized", False),
                seq_len=512,
                n_tokens=200,
                device_id=0,
                use_graph=kwargs.get("use_graph", True),
                prefill=prefill,
                decode=decode,
                vram=vram,
                decode_nograph=kwargs.get("decode_nograph", None),
            )
            # Collect all printed strings
            lines = []
            for c in mock_print.call_args_list:
                args = c[0]
                lines.append(" ".join(str(a) for a in args) if args else "")
            return "\n".join(lines)

    def test_runs_without_error(self):
        self._capture_output()   # should not raise

    def test_output_contains_model_name(self):
        out = self._capture_output()
        assert "llama-3.2-3b" in out

    def test_output_contains_device_name(self):
        out = self._capture_output()
        assert "RTX 3060" in out

    def test_output_contains_prefill_label(self):
        out = self._capture_output()
        assert "PREFILL" in out

    def test_output_contains_decode_label(self):
        out = self._capture_output()
        assert "DECODE" in out

    def test_output_contains_vram_label(self):
        out = self._capture_output()
        assert "VRAM" in out

    def test_graph_yes_when_use_graph_true(self):
        out = self._capture_output(use_graph=True)
        assert "yes" in out

    def test_graph_no_when_use_graph_false(self):
        out = self._capture_output(use_graph=False)
        assert "no" in out

    def test_quant_yes_when_quantized(self):
        out = self._capture_output(quantized=True)
        assert "yes" in out

    def test_decode_nograph_section_shown(self):
        decode_ng = {"tokens_per_sec": 750.0, "ms_per_token": 1.33,
                     "p50": 1.3, "p90": 1.5, "p99": 1.8}
        out = self._capture_output(decode_nograph=decode_ng)
        assert "no-graph" in out.lower() or "eager" in out.lower() or "1.33" in out
