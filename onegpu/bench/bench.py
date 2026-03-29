"""
oneGPU Inference Benchmark — Phase 3.7
========================================
Measures prefill throughput, decode throughput, per-token latency
percentiles, and VRAM usage for a LlamaEngine.

Usage
-----
    python -m onegpu.bench.bench --model PATH [options]

Options
-------
    --model PATH        Path to safetensors model directory or .gguf file.
    --quantized         Treat --model as a GGUF quantized checkpoint.
    --seq INT           Prompt length in tokens for benchmarking (default: 512).
    --tokens INT        Number of decode tokens to generate (default: 200).
    --device INT        CUDA device index (default: 0).
    --no-graph          Force the eager (non-CUDA-graph) decode path.
                        When set, both graph and non-graph results are printed.

Timing notes
------------
    - Prefill is timed with CUDA Events (same pattern as benchmarks/op_latency.py).
    - Each decode token is timed individually with CUDA Events, enabling
      p50/p90/p99 latency percentiles.
    - All temporary tensors are preallocated before the timed loop;
      no allocations occur inside the measurement path.

VRAM notes
----------
    - Peak VRAM is measured with torch.cuda.max_memory_allocated().
    - KV cache size is computed analytically from LlamaConfig.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional, TYPE_CHECKING

import numpy as np
import torch

# Imported at module level so tests can patch onegpu.bench.bench.CapturedDecodeGraph
try:
    from ..engine import CapturedDecodeGraph as CapturedDecodeGraph
except ImportError:  # pragma: no cover
    CapturedDecodeGraph = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    from ..engine import LlamaEngine
    from ..nn.transformer import LlamaConfig
    from ..nn.kv_cache import KVCache


# ── Prefill benchmark ─────────────────────────────────────────────────────────

def benchmark_prefill(
    engine: "LlamaEngine",
    input_ids: torch.Tensor,
    device_id: int,
    n_warmup: int = 3,
    n_timed: int = 5,
) -> dict:
    """
    Measure prefill throughput.

    Calls engine._model(input_ids, cache, start_pos=0) directly.
    Uses CUDA Events for accurate GPU timing.

    Args:
        engine:     LlamaEngine with a loaded model.
        input_ids:  (1, seq_len) LongTensor already on the correct CUDA device.
        device_id:  CUDA device index (for synchronization).
        n_warmup:   Number of warmup passes (timed, discarded).
        n_timed:    Number of timed passes to average.

    Returns:
        {"tokens_per_sec": float, "ms_per_token": float}
    """
    seq_len = input_ids.shape[1]

    # Allocate a dedicated cache for prefill benchmarking
    cache: "KVCache" = engine._model.make_cache(max_batch=1, max_seq_len=seq_len + 64)

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt   = torch.cuda.Event(enable_timing=True)

    # ── Warmup ────────────────────────────────────────────────────────────────
    for _ in range(n_warmup):
        cache.clear()
        engine._model(input_ids, cache, start_pos=0)
    torch.cuda.synchronize(device_id)

    # ── Timed passes ──────────────────────────────────────────────────────────
    total_ms = 0.0
    for _ in range(n_timed):
        cache.clear()
        torch.cuda.synchronize(device_id)
        start_evt.record()
        engine._model(input_ids, cache, start_pos=0)
        end_evt.record()
        torch.cuda.synchronize(device_id)
        total_ms += start_evt.elapsed_time(end_evt)

    avg_ms = total_ms / n_timed
    ms_per_token = avg_ms / seq_len
    tokens_per_sec = (seq_len / avg_ms) * 1000.0

    return {
        "tokens_per_sec": tokens_per_sec,
        "ms_per_token": ms_per_token,
    }


# ── Decode benchmark ──────────────────────────────────────────────────────────

def benchmark_decode(
    engine: "LlamaEngine",
    prompt_ids: torch.Tensor,
    n_tokens: int,
    device_id: int,
    use_graph: bool = True,
    n_warmup: int = 3,
    n_timed: int = 3,
) -> dict:
    """
    Measure decode throughput and per-token latency.

    Phase A: One untimed prefill to fill the KV cache.
    Phase B: Tight decode loop calling engine._decode_graph.step() per token,
             timing each step individually with CUDA Events.

    All tensors used inside the timed loop are preallocated to ensure
    no dynamic allocation occurs during measurement.

    Args:
        engine:     LlamaEngine with CUDA graph already captured (or use_graph=False).
        prompt_ids: (1, seq_len) LongTensor already on the correct CUDA device.
        n_tokens:   Number of decode tokens to generate per run.
        device_id:  CUDA device index (for synchronization).
        use_graph:  If True, uses CapturedDecodeGraph.step(). If False, uses
                    the eager model forward path.
        n_warmup:   Number of full (prefill + decode) warmup runs.
        n_timed:    Number of full timed runs.

    Returns:
        {"tokens_per_sec": float, "ms_per_token": float,
         "p50": float, "p90": float, "p99": float}
    """
    cuda_dev = f"cuda:{device_id}"
    prefill_len = prompt_ids.shape[1]
    max_seq = prefill_len + n_tokens + 64

    # ── Setup: ensure graph is captured if needed ─────────────────────────────
    # Rebuild cache sized for this benchmark
    engine._cache = engine._model.make_cache(max_batch=1, max_seq_len=max_seq)
    engine._decode_graph = None

    if use_graph:
        # Prefill once to get a real starting token, then capture graph
        engine._cache.clear()
        logits_og = engine._model(prompt_ids, engine._cache, start_pos=0)
        last_logits = logits_og._torch_view()[:, -1, :]
        first_token = int(last_logits.argmax(dim=-1)[0].item())
        engine._decode_graph = CapturedDecodeGraph(
            engine._model, engine._cache, batch_size=1, device=engine._device
        )
        # step() takes (token_id: int, cur_pos: int) — no extra tensor needed
        dec_ids = None
    else:
        engine._model(prompt_ids, engine._cache, start_pos=0)
        last_logits_og = engine._model(
            prompt_ids, engine._cache, start_pos=0
        )._torch_view()[:, -1, :]
        first_token = int(last_logits_og.argmax(dim=-1)[0].item())  # noqa: F841
        # Preallocate single-token tensor for eager decode loop
        dec_ids = torch.zeros(1, 1, dtype=torch.long, device=cuda_dev)

    tok_start = torch.cuda.Event(enable_timing=True)
    tok_end   = torch.cuda.Event(enable_timing=True)

    def _run_decode(collect: bool) -> List[float]:
        """Run one full decode run. Returns per-token ms list if collect=True."""
        engine._cache.clear()
        # Untimed prefill
        logits_pf = engine._model(prompt_ids, engine._cache, start_pos=0)
        cur_tok = int(logits_pf._torch_view()[:, -1, :].argmax(dim=-1)[0].item())
        cur_pos = prefill_len

        ms_list: List[float] = []
        for _ in range(n_tokens):
            torch.cuda.synchronize(device_id)
            tok_start.record()

            if use_graph and engine._decode_graph is not None:
                engine._decode_graph.step(cur_tok, cur_pos, batch_size=1)
            else:
                dec_ids[0, 0] = cur_tok
                engine._model(dec_ids, engine._cache, start_pos=cur_pos)

            tok_end.record()
            torch.cuda.synchronize(device_id)

            step_ms = tok_start.elapsed_time(tok_end)
            if collect:
                ms_list.append(step_ms)
            cur_pos += 1
            cur_tok = 0   # greedy: just advance (value doesn't matter for timing)

        return ms_list

    # ── Warmup runs ───────────────────────────────────────────────────────────
    for _ in range(n_warmup):
        _run_decode(collect=False)

    # ── Timed runs ────────────────────────────────────────────────────────────
    all_ms: List[float] = []
    for _ in range(n_timed):
        all_ms.extend(_run_decode(collect=True))

    ms_arr = np.array(all_ms, dtype=np.float64)
    avg_ms = float(ms_arr.mean())
    tokens_per_sec = 1000.0 / avg_ms  # 1 token per avg_ms milliseconds

    return {
        "tokens_per_sec": tokens_per_sec,
        "ms_per_token":   avg_ms,
        "p50":            float(np.percentile(ms_arr, 50)),
        "p90":            float(np.percentile(ms_arr, 90)),
        "p99":            float(np.percentile(ms_arr, 99)),
    }


# ── VRAM measurement ──────────────────────────────────────────────────────────

def get_vram_usage(device_id: int, config: "LlamaConfig",
                   max_seq: int, max_batch: int,
                   dtype: torch.dtype) -> dict:
    """
    Sample current VRAM usage and compute KV cache size analytically.

    Must be called AFTER the model and cache are fully loaded.
    torch.cuda.reset_peak_memory_stats() should be called BEFORE the
    benchmark run to ensure accurate peak measurement.

    Args:
        device_id: CUDA device index.
        config:    LlamaConfig with model hyperparameters.
        max_seq:   Maximum sequence length used for the KV cache.
        max_batch: Maximum batch size used for the KV cache.
        dtype:     KV cache dtype (used to compute bytes per element).

    Returns:
        {"peak_mb": float, "steady_mb": float, "kv_cache_mb": float}
    """
    peak_mb   = torch.cuda.max_memory_allocated(device_id) / 1e6
    steady_mb = torch.cuda.memory_allocated(device_id) / 1e6

    # Compute KV cache analytically
    dtype_bytes = torch.empty(0, dtype=dtype).element_size()
    kv_bytes = (
        2                                   # K and V
        * config.num_hidden_layers
        * max_batch
        * config.num_key_value_heads
        * max_seq
        * config.head_dim
        * dtype_bytes
    )
    kv_cache_mb = kv_bytes / 1e6

    return {
        "peak_mb":     peak_mb,
        "steady_mb":   steady_mb,
        "kv_cache_mb": kv_cache_mb,
    }


# ── Summary printer ───────────────────────────────────────────────────────────

def print_summary(
    model_name: str,
    dtype_str: str,
    quantized: bool,
    seq_len: int,
    n_tokens: int,
    device_id: int,
    use_graph: bool,
    prefill: dict,
    decode: dict,
    vram: dict,
    decode_nograph: Optional[dict] = None,
) -> None:
    """Print a clean benchmark summary table."""
    dev_name = torch.cuda.get_device_name(device_id)

    W = 44
    sep = "-" * W

    def _row(label, value):
        print(f"  {label:<20} {value}")

    print()
    print("=" * W)
    print(f"  oneGPU Inference Benchmark")
    print("=" * W)
    _row("MODEL:",      model_name)
    _row("DEVICE:",     f"cuda:{device_id} — {dev_name}")
    _row("DTYPE:",      dtype_str)
    _row("QUANT:",      "yes" if quantized else "no")
    _row("SEQ_LEN:",    str(seq_len))
    _row("DECODE TOKENS:", str(n_tokens))
    _row("GRAPH:",      "yes" if use_graph else "no")
    print(sep)

    print("  PREFILL:")
    _row("  tokens/sec:", f"{prefill['tokens_per_sec']:.1f}")
    _row("  ms/token:",   f"{prefill['ms_per_token']:.3f}")
    print(sep)

    print("  DECODE (graph):" if use_graph else "  DECODE (eager):")
    _row("  tokens/sec:", f"{decode['tokens_per_sec']:.1f}")
    _row("  ms/token:",   f"{decode['ms_per_token']:.3f}")
    _row("  p50:",        f"{decode['p50']:.3f} ms")
    _row("  p90:",        f"{decode['p90']:.3f} ms")
    _row("  p99:",        f"{decode['p99']:.3f} ms")

    if decode_nograph is not None:
        print(sep)
        print("  DECODE (eager, --no-graph):")
        _row("  tokens/sec:", f"{decode_nograph['tokens_per_sec']:.1f}")
        _row("  ms/token:",   f"{decode_nograph['ms_per_token']:.3f}")
        _row("  p50:",        f"{decode_nograph['p50']:.3f} ms")
        _row("  p90:",        f"{decode_nograph['p90']:.3f} ms")
        _row("  p99:",        f"{decode_nograph['p99']:.3f} ms")

    print(sep)
    print("  VRAM:")
    _row("  peak:",      f"{vram['peak_mb']:.1f} MB")
    _row("  steady:",    f"{vram['steady_mb']:.1f} MB")
    _row("  kv_cache:",  f"{vram['kv_cache_mb']:.1f} MB")
    print("=" * W)
    print()


# ── CLI entry point ───────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="oneGPU inference benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",     required=True,
                   help="Path to safetensors directory or .gguf file")
    p.add_argument("--quantized", action="store_true",
                   help="Treat --model as a .gguf quantized checkpoint")
    p.add_argument("--seq",       type=int, default=512,
                   help="Prompt length in synthetic tokens")
    p.add_argument("--tokens",    type=int, default=200,
                   help="Number of decode tokens to generate")
    p.add_argument("--device",    type=int, default=0,
                   help="CUDA device index")
    p.add_argument("--no-graph",  dest="no_graph", action="store_true",
                   help="Force eager decode path (also runs graph path for comparison)")
    return p


def main(argv=None) -> None:
    args = _build_parser().parse_args(argv)

    if not torch.cuda.is_available():
        print("ERROR: No CUDA device available.", file=sys.stderr)
        sys.exit(1)

    device_id  = args.device
    seq_len    = args.seq
    n_tokens   = args.tokens
    quantized  = args.quantized
    no_graph   = args.no_graph
    model_path = args.model

    import os
    model_name = os.path.basename(model_path.rstrip("/\\")) or model_path

    print(f"\nLoading model from {model_path!r} on cuda:{device_id} …", flush=True)

    # ── Load engine ───────────────────────────────────────────────────────────
    from ..engine import LlamaEngine
    engine = LlamaEngine.from_pretrained(
        model_path,
        device_id=device_id,
        quantized=quantized,
        use_cuda_graph=not no_graph,
    )

    cfg = engine._model.config
    # Detect dtype from whichever projection type is present (Linear or QuantLinear)
    _q_proj = engine._model.blocks[0].attn.q_proj
    if hasattr(_q_proj, 'weight'):
        dtype = _q_proj.weight._torch_view().dtype
    else:
        # QuantLinear: dequantize to fp16/bf16 based on engine dtype arg
        dtype = _q_proj._qtensor.dequantize(torch.float16).dtype
    dtype_str = {
        torch.float16:  "fp16",
        torch.bfloat16: "bf16",
        torch.float32:  "fp32",
    }.get(dtype, str(dtype))

    cuda_dev = f"cuda:{device_id}"

    # ── Build synthetic prompt ────────────────────────────────────────────────
    torch.manual_seed(42)
    # Clamp token IDs to valid vocab range
    prompt_ids = torch.randint(
        0, cfg.vocab_size, (1, seq_len), dtype=torch.long, device=cuda_dev
    )

    # ── Reset peak VRAM counter before benchmarking ───────────────────────────
    torch.cuda.reset_peak_memory_stats(device_id)

    # ── Prefill benchmark ─────────────────────────────────────────────────────
    print("Benchmarking prefill …", flush=True)
    prefill_result = benchmark_prefill(engine, prompt_ids, device_id)

    # ── Decode benchmark (graph path or eager path) ───────────────────────────
    use_graph = not no_graph
    print(f"Benchmarking decode ({'graph' if use_graph else 'eager'}) …", flush=True)
    decode_result = benchmark_decode(
        engine, prompt_ids, n_tokens, device_id, use_graph=use_graph
    )

    # ── If --no-graph: also run graph path for comparison ─────────────────────
    decode_graph_result = None
    if no_graph:
        print("Benchmarking decode (graph, for comparison) …", flush=True)
        decode_graph_result = benchmark_decode(
            engine, prompt_ids, n_tokens, device_id, use_graph=True
        )

    # ── VRAM ──────────────────────────────────────────────────────────────────
    max_seq = seq_len + n_tokens + 64
    kv_dtype = torch.float16  # default KV cache dtype
    vram_result = get_vram_usage(device_id, cfg, max_seq, 1, kv_dtype)

    # ── Print summary ─────────────────────────────────────────────────────────
    # When --no-graph: decode_result is eager, decode_graph_result is graph
    if no_graph:
        print_summary(
            model_name, dtype_str, quantized, seq_len, n_tokens,
            device_id, use_graph=False,
            prefill=prefill_result,
            decode=decode_result,
            vram=vram_result,
            decode_nograph=None,
        )
        # Also show graph result
        print_summary(
            model_name, dtype_str, quantized, seq_len, n_tokens,
            device_id, use_graph=True,
            prefill=prefill_result,
            decode=decode_graph_result,
            vram=vram_result,
            decode_nograph=None,
        )
    else:
        print_summary(
            model_name, dtype_str, quantized, seq_len, n_tokens,
            device_id, use_graph=True,
            prefill=prefill_result,
            decode=decode_result,
            vram=vram_result,
        )


if __name__ == "__main__":
    main()
