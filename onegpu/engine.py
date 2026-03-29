"""
LlamaEngine — high-level inference API with optional CUDA graph acceleration.

Public API
----------
    engine = LlamaEngine.from_pretrained("path/to/model", device_id=0)

    # Tensor input (no tokenizer needed)
    ids = torch.tensor([[1, 2, 3]])
    out_ids = engine.generate(ids, max_new_tokens=20)

    # String input (requires HuggingFace tokenizer)
    engine = LlamaEngine.from_pretrained("...", tokenizer=tokenizer)
    text = engine.generate("Hello, my name is", max_new_tokens=50)

    # Streaming token-by-token
    for token_id in engine.stream(ids, max_new_tokens=100):
        print(token_id)

    # Pre-capture CUDA graph for fastest decode
    engine.prepare_graph(max_seq_len=512, batch_size=1)

CUDA graph acceleration
-----------------------
When use_cuda_graph=True (default), the first call to generate/stream
automatically captures a CUDA graph for the decode step.  Subsequent calls
replay the graph, eliminating per-token Python/CPU overhead (~20-30% faster).

CUDA graph compatibility:
  - RoPE:           index_select (CUDA op) instead of Python-slice
  - KV cache write: index_copy_  (CUDA op) instead of slice-assign
  - Attention mask: pre-allocated bool tensor updated before each replay
  - All intermediates pre-allocated during capture; memory reused on replay

The graph is tied to a specific (model, cache, batch_size=1) triple.
Batch size > 1 automatically falls back to the regular (non-graph) path.
"""
from __future__ import annotations

from typing import Iterator, List, Optional, Union, TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .device import OneGPUDevice
    from .nn.transformer import LlamaModel, LlamaConfig
    from .nn.kv_cache import KVCache


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swap and negate the two halves of the last dimension."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


# ── CUDA graph capture ────────────────────────────────────────────────────────

class CapturedDecodeGraph:
    """
    CUDA-captured single-token decode step for batch_size = 1.

    Captures the full model forward pass (embed → N blocks → norm → lm_head)
    for a single decode token using CUDA graphs.  All GPU operations are
    replayed without Python overhead on subsequent calls.

    All positional/masking state is stored in static CUDA tensors that are
    updated on the CPU before each replay:
        s_ids    — (1, 1) input token ID
        s_pos    — (1,)   current sequence position
        s_mask   — (1, 1, 1, max_seq_len) bool attention mask
        s_logits — (1, 1, vocab_size) output logits (written in-place)

    KV cache reads and writes go through the same KVCache storage that the
    regular prefill wrote into, so the graph always sees the up-to-date
    KV context.
    """

    def __init__(
        self,
        model: "LlamaModel",
        cache: "KVCache",
        batch_size: int,
        device: "OneGPUDevice",
    ):
        self._cfg = model.config
        self._batch_size = batch_size
        cfg = self._cfg
        dev_str = f"cuda:{device.device_id}"
        dtype = cache.dtype

        # ── Static I/O tensors ────────────────────────────────────────────────
        self.s_ids    = torch.zeros(batch_size, 1, dtype=torch.long,  device=dev_str)
        self.s_pos    = torch.zeros(1,           dtype=torch.long,  device=dev_str)
        self.s_mask   = torch.zeros(batch_size, 1, 1, cache.max_seq_len,
                                    dtype=torch.bool, device=dev_str)
        self.s_logits = torch.zeros(batch_size, 1, cfg.vocab_size,
                                    dtype=dtype, device=dev_str)

        # ── Stable weight views (pointers into our custom allocator) ──────────
        self._w = self._extract_weights(model, dtype)

        # ── Per-layer KV cache views (same storage as the KVCache object) ─────
        k_view = cache._k._torch_view()   # (layers, max_batch, kv_heads, max_seq, d)
        v_view = cache._v._torch_view()
        self._k_cache = [k_view[i] for i in range(cfg.num_hidden_layers)]
        self._v_cache = [v_view[i] for i in range(cfg.num_hidden_layers)]

        # ── Warmup with scratch cache (does NOT corrupt real KV cache) ──────────
        # We swap in zero-filled scratch tensors so the warmup writes don't
        # clobber any prefill data the caller may have already written.
        scratch_k = [torch.zeros_like(l) for l in self._k_cache]
        scratch_v = [torch.zeros_like(l) for l in self._v_cache]
        orig_k, orig_v = self._k_cache, self._v_cache
        self._k_cache, self._v_cache = scratch_k, scratch_v

        self.s_pos.fill_(0)
        self.s_mask.fill_(True)
        for _ in range(3):
            self._decode_torch()
        torch.cuda.synchronize()

        # Restore real cache before capture so CUDA graph bakes real addresses
        self._k_cache, self._v_cache = orig_k, orig_v

        # ── Capture CUDA graph ────────────────────────────────────────────────
        # Use the last position as a scratch slot so the mandatory one capture-
        # time write lands somewhere that will never be used in normal inference
        # (sequences shorter than max_seq_len).  Clean it up afterwards.
        scratch_pos = cache.max_seq_len - 1
        self.s_pos.fill_(scratch_pos)
        self.s_mask.fill_(True)

        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._decode_torch()
        torch.cuda.synchronize()

        # Zero the scratch position written during capture so the cache is clean
        for k_l, v_l in zip(self._k_cache, self._v_cache):
            k_l[:, :, scratch_pos:scratch_pos + 1, :].zero_()
            v_l[:, :, scratch_pos:scratch_pos + 1, :].zero_()

    # ── Public step method ────────────────────────────────────────────────────

    def step(
        self,
        token_id: int,
        cur_pos: int,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """
        Decode one token by replaying the captured CUDA graph.

        Args:
            token_id:   Integer token ID to embed.
            cur_pos:    Current sequence position (0-indexed).
                        The token is written to KV cache at this position.
            batch_size: Active batch size (must be ≤ capture batch_size).

        Returns:
            (batch_size, vocab_size) float tensor of logits.
        """
        self.s_ids[:batch_size].fill_(token_id)
        self.s_pos.fill_(cur_pos)
        self.s_mask.fill_(False)
        self.s_mask[:batch_size, :, :, :cur_pos + 1] = True
        self._graph.replay()
        # Clone so the caller gets a snapshot; s_logits is overwritten next step
        return self.s_logits[:batch_size, 0, :].clone()

    # ── Pure-torch forward (captured by CUDA graph) ───────────────────────────

    def _decode_torch(self) -> None:
        """
        Full single-token decode in pure torch.

        Reads from self.s_ids / self.s_pos / self.s_mask.
        Writes logits into self.s_logits[:, 0, :] in-place.

        This method is called during warmup (un-captured) and then once
        inside the torch.cuda.graph() context to capture the kernel sequence.
        """
        cfg = self._cfg
        batch = self._batch_size
        nq   = cfg.num_attention_heads
        nkv  = cfg.num_key_value_heads
        d    = cfg.head_dim
        n_rep = nq // nkv

        # ── Token embedding ───────────────────────────────────────────────────
        h = F.embedding(self.s_ids, self._w["embed"])   # (batch, 1, hidden)

        for i in range(cfg.num_hidden_layers):
            # ── Pre-norm 1 ────────────────────────────────────────────────────
            h_n = F.rms_norm(h, (cfg.hidden_size,), self._w[f"ln1_{i}"],
                             cfg.rms_norm_eps)

            # ── QKV projections ───────────────────────────────────────────────
            q = F.linear(h_n, self._w[f"q_{i}"])   # (batch, 1, nq*d)
            k = F.linear(h_n, self._w[f"k_{i}"])   # (batch, 1, nkv*d)
            v = F.linear(h_n, self._w[f"v_{i}"])   # (batch, 1, nkv*d)

            q_t = q.view(batch, 1, nq,  d).transpose(1, 2)   # (batch, nq,  1, d)
            k_t = k.view(batch, 1, nkv, d).transpose(1, 2)   # (batch, nkv, 1, d)
            v_t = v.view(batch, 1, nkv, d).transpose(1, 2)   # (batch, nkv, 1, d)

            # ── RoPE via index_select (CUDA op — graph-compatible) ────────────
            cos = self._w["cos"].index_select(0, self.s_pos).to(q_t.dtype)  # (1, d)
            sin = self._w["sin"].index_select(0, self.s_pos).to(q_t.dtype)  # (1, d)
            q_t = (q_t * cos) + (_rotate_half(q_t) * sin)
            k_t = (k_t * cos) + (_rotate_half(k_t) * sin)

            # ── KV cache write via index_copy_ (CUDA op — graph-compatible) ───
            self._k_cache[i][:batch].index_copy_(2, self.s_pos, k_t)
            self._v_cache[i][:batch].index_copy_(2, self.s_pos, v_t)

            # ── Read full KV cache (fixed slice — always graph-compatible) ─────
            k_full = self._k_cache[i][:batch]   # (batch, nkv, max_seq, d)
            v_full = self._v_cache[i][:batch]

            # ── GQA: repeat KV heads to match Q heads ─────────────────────────
            if n_rep > 1:
                k_full = (k_full.unsqueeze(2)
                          .expand(-1, -1, n_rep, -1, -1)
                          .reshape(batch, nq, -1, d))
                v_full = (v_full.unsqueeze(2)
                          .expand(-1, -1, n_rep, -1, -1)
                          .reshape(batch, nq, -1, d))

            # ── Flash attention with static bool mask ─────────────────────────
            # s_mask: (batch, 1, 1, max_seq) — expanded to (batch, nq, 1, max_seq)
            mask = self.s_mask[:batch].expand(-1, nq, -1, -1)
            out_t = F.scaled_dot_product_attention(
                q_t, k_full, v_full, attn_mask=mask
            )
            # out_t: (batch, nq, 1, d)

            out_t = (out_t.transpose(1, 2)
                         .contiguous()
                         .view(batch, 1, nq * d))
            attn_out = F.linear(out_t, self._w[f"o_{i}"])
            h = h + attn_out

            # ── Pre-norm 2 + SwiGLU FFN ───────────────────────────────────────
            h_n2 = F.rms_norm(h, (cfg.hidden_size,), self._w[f"ln2_{i}"],
                               cfg.rms_norm_eps)
            gate = F.silu(F.linear(h_n2, self._w[f"gate_{i}"]))
            up   = F.linear(h_n2, self._w[f"up_{i}"])
            down = F.linear(gate * up, self._w[f"down_{i}"])
            h = h + down

        # ── Final norm + LM head ──────────────────────────────────────────────
        h = F.rms_norm(h, (cfg.hidden_size,), self._w["norm"], cfg.rms_norm_eps)
        logits = F.linear(h, self._w["lm_head"])   # (batch, 1, vocab)
        self.s_logits[:batch].copy_(logits)

    # ── Weight extraction ─────────────────────────────────────────────────────

    @staticmethod
    def _extract_weights(model: "LlamaModel", dtype: torch.dtype) -> dict:
        """
        Extract weight tensors for CUDA graph capture.

        For regular Linear layers:  returns a stable view of the OneGPUTensor.
        For QuantLinear layers:     dequantizes once to a static fp16 tensor.

        All returned tensors are on CUDA with the requested dtype.
        weight_as_torch(dtype) is the common interface used by both layer types.
        """
        w: dict = {}
        rope = model.blocks[0].attn.rope

        # RoPE tables — kept in fp32 (cast inside _decode_torch per layer)
        w["cos"] = rope._cos._torch_view()
        w["sin"] = rope._sin._torch_view()

        # Embedding + final norm + lm head
        w["embed"]   = model.embed.weight._torch_view().to(dtype)
        w["norm"]    = model.norm.weight._torch_view().to(dtype)
        w["lm_head"] = model.lm_head.weight_as_torch(dtype)

        for i, block in enumerate(model.blocks):
            w[f"ln1_{i}"]  = block.input_layernorm.weight._torch_view().to(dtype)
            w[f"ln2_{i}"]  = block.post_attn_layernorm.weight._torch_view().to(dtype)
            w[f"q_{i}"]    = block.attn.q_proj.weight_as_torch(dtype)
            w[f"k_{i}"]    = block.attn.k_proj.weight_as_torch(dtype)
            w[f"v_{i}"]    = block.attn.v_proj.weight_as_torch(dtype)
            w[f"o_{i}"]    = block.attn.o_proj.weight_as_torch(dtype)
            w[f"gate_{i}"] = block.ffn.gate_proj.weight_as_torch(dtype)
            w[f"up_{i}"]   = block.ffn.up_proj.weight_as_torch(dtype)
            w[f"down_{i}"] = block.ffn.down_proj.weight_as_torch(dtype)

        return w


# ── LlamaEngine ───────────────────────────────────────────────────────────────

class LlamaEngine:
    """
    High-level inference engine for Llama-style models.

    Wraps LlamaModel with:
      - Automatic KV cache lifecycle management
      - Optional CUDA graph capture for decode (~20-30% faster)
      - Greedy / temperature / top-p sampling
      - String I/O via an optional HuggingFace tokenizer

    Args:
        model:           Loaded LlamaModel.
        device:          OneGPUDevice that owns the model.
        tokenizer:       Optional HuggingFace tokenizer (for string I/O).
        use_cuda_graph:  Capture a CUDA graph for the decode step on first use.
    """

    def __init__(
        self,
        model: "LlamaModel",
        device: "OneGPUDevice",
        tokenizer=None,
        use_cuda_graph: bool = True,
    ):
        self._model = model
        self._device = device
        self._tokenizer = tokenizer
        self._use_cuda_graph = use_cuda_graph
        self._cache: Optional["KVCache"] = None
        self._decode_graph: Optional[CapturedDecodeGraph] = None

    # ── Class-method constructor ──────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device_id: int = 0,
        dtype: Optional[torch.dtype] = None,
        tokenizer=None,
        use_cuda_graph: bool = True,
        quantized: bool = False,
    ) -> "LlamaEngine":
        """
        Load a LlamaEngine from a HuggingFace safetensors checkpoint.

        Args:
            model_path:     Path to directory with config.json + *.safetensors,
                            OR a .gguf file path when quantized=True.
            device_id:      CUDA device index.
            dtype:          Override weight dtype (default: from config.torch_dtype).
            tokenizer:      Optional HuggingFace tokenizer.
            use_cuda_graph: Enable CUDA graph capture for decode.
            quantized:      If True, treat model_path as a .gguf file and load
                            a quantized model.  Equivalent to calling
                            from_pretrained_quantized().
        """
        if quantized:
            return cls.from_pretrained_quantized(
                model_path, device_id=device_id, dtype=dtype,
                tokenizer=tokenizer, use_cuda_graph=use_cuda_graph,
            )

        from .device import OneGPUDevice
        from .nn.loader import load_llama

        device = OneGPUDevice.get(device_id)
        model = load_llama(model_path, device, dtype)
        return cls(model, device, tokenizer, use_cuda_graph)

    @classmethod
    def from_pretrained_parallel(
        cls,
        model_path: str,
        virtual_device,
        dtype: torch.dtype = torch.float16,
        use_cuda_graph: bool = False,
    ) -> "LlamaEngine":
        """
        Load a GGUF model tensor-parallel across a VirtualDevice.

        Simulation mode (single GPU): all shards on GPU 0, numerically correct.
        Real multi-GPU: shards distributed, parallel execution after Step 8.

        Args:
            model_path:     Path to the .gguf file.
            virtual_device: VirtualDevice exposing N logical GPUs.
            dtype:          Dtype for non-quantized tensors. Default: float16.
            use_cuda_graph: Capture a CUDA graph for decode.
                            Default False for parallel (graph is single-GPU).
        """
        from .device import OneGPUDevice
        from .nn.loader_gguf_parallel import load_llama_gguf_parallel

        device_id = 0  # simulation: use GPU 0
        device = OneGPUDevice.get(device_id)

        model = load_llama_gguf_parallel(model_path, virtual_device, dtype)

        # Build engine manually (same pattern as from_pretrained_quantized)
        engine = cls.__new__(cls)
        engine._device = device
        engine._model = model
        engine._tokenizer = None
        engine._use_cuda_graph = use_cuda_graph
        engine._cache = model.make_cache(max_batch=1, max_seq_len=2048)
        engine._decode_graph = None

        if use_cuda_graph:
            try:
                engine._decode_graph = CapturedDecodeGraph(
                    model, engine._cache, batch_size=1, device=device
                )
            except Exception:
                pass

        return engine

    @classmethod
    def from_pretrained_quantized(
        cls,
        gguf_path: str,
        device_id: int = 0,
        dtype: Optional[torch.dtype] = torch.float16,
        tokenizer=None,
        use_cuda_graph: bool = True,
    ) -> "LlamaEngine":
        """
        Load a LlamaEngine from a GGUF quantized checkpoint.

        Args:
            gguf_path:      Path to the .gguf file.
            device_id:      CUDA device index.
            dtype:          Dtype for non-quantized tensors (norms, embeddings).
            tokenizer:      Optional HuggingFace tokenizer.
            use_cuda_graph: Enable CUDA graph capture for decode.
        """
        from .device import OneGPUDevice
        from .nn.loader_gguf import load_llama_gguf

        device = OneGPUDevice.get(device_id)
        model  = load_llama_gguf(gguf_path, device, dtype)
        return cls(model, device, tokenizer, use_cuda_graph)

    # ── Graph management ──────────────────────────────────────────────────────

    def prepare_graph(self, max_seq_len: int = 2048, batch_size: int = 1) -> None:
        """
        Explicitly capture the CUDA decode graph.

        This is called automatically on the first generate/stream call when
        use_cuda_graph=True.  Call it manually to control when the capture
        overhead is paid (e.g., at server startup before the first request).

        Args:
            max_seq_len: Maximum total sequence length the graph will serve.
            batch_size:  Must be 1 (graphs are captured for single-batch decode).
        """
        if batch_size != 1:
            raise ValueError("CUDA graph capture only supports batch_size=1")

        if self._cache is None:
            self._cache = self._model.make_cache(
                max_batch=batch_size, max_seq_len=max_seq_len
            )
        self._decode_graph = CapturedDecodeGraph(
            self._model, self._cache, batch_size, self._device
        )

    # ── Generation API ────────────────────────────────────────────────────────

    def generate(
        self,
        prompt: Union[str, torch.Tensor, List[int]],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_seq_len: Optional[int] = None,
    ) -> Union[str, List[int]]:
        """
        Generate tokens autoregressively.

        Args:
            prompt:         Input as string (requires tokenizer), tensor (batch, seq),
                            or list of int token IDs.
            max_new_tokens: Number of new tokens to generate.
            temperature:    Sampling temperature.  0.0 = greedy.
            top_p:          Nucleus sampling threshold.  1.0 = no filtering.
            max_seq_len:    KV cache length.  Defaults to prompt + max_new_tokens + 64.

        Returns:
            List[int] of generated token IDs, or str if prompt was a string.
        """
        is_str = isinstance(prompt, str)
        input_ids, _ = self._prepare_input(prompt)

        if max_seq_len is None:
            max_seq_len = input_ids.shape[1] + max_new_tokens + 64

        tokens = list(self._stream_ids(input_ids, max_new_tokens, temperature,
                                       top_p, max_seq_len))
        if is_str and self._tokenizer is not None:
            return self._tokenizer.decode(tokens)
        return tokens

    def stream(
        self,
        prompt: Union[str, torch.Tensor, List[int]],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_seq_len: Optional[int] = None,
    ) -> Iterator[int]:
        """
        Stream generated token IDs one at a time.

        Yields:
            int — one token ID per step, starting from the first generated token.
        """
        input_ids, _ = self._prepare_input(prompt)

        if max_seq_len is None:
            max_seq_len = input_ids.shape[1] + max_new_tokens + 64

        yield from self._stream_ids(input_ids, max_new_tokens, temperature,
                                    top_p, max_seq_len)

    # ── Internal generation loop ──────────────────────────────────────────────

    def _stream_ids(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        max_seq_len: int,
    ) -> Iterator[int]:
        from .nn.sampling import sample as _sample

        batch       = input_ids.shape[0]
        prefill_len = input_ids.shape[1]
        cuda_dev    = f"cuda:{self._device.device_id}"

        # ── Cache lifecycle ───────────────────────────────────────────────────
        if (self._cache is None
                or self._cache.max_seq_len < max_seq_len
                or self._cache.max_batch < batch):
            self._cache = self._model.make_cache(
                max_batch=batch, max_seq_len=max_seq_len
            )
            self._decode_graph = None   # cache replaced → graph invalidated
        else:
            self._cache.clear()

        # ── Auto-capture graph (batch=1 only) ─────────────────────────────────
        if self._use_cuda_graph and self._decode_graph is None and batch == 1:
            self._decode_graph = CapturedDecodeGraph(
                self._model, self._cache, batch_size=1, device=self._device
            )

        # ── Move input to CUDA ────────────────────────────────────────────────
        if input_ids.device.type != "cuda":
            input_ids = input_ids.to(cuda_dev)

        # ── Prefill ───────────────────────────────────────────────────────────
        logits_og = self._model(input_ids, self._cache, start_pos=0)
        last_logits = logits_og._torch_view()[:, -1, :]   # (batch, vocab)

        tok_tensor = _sample(last_logits, temperature, top_p)
        tok_int    = int(tok_tensor[0].item())
        yield tok_int

        cur_pos    = prefill_len
        use_graph  = (self._use_cuda_graph
                      and self._decode_graph is not None
                      and batch == 1)

        # ── Decode loop ───────────────────────────────────────────────────────
        for _ in range(max_new_tokens - 1):
            if use_graph:
                last_logits = self._decode_graph.step(tok_int, cur_pos,
                                                      batch_size=1)
            else:
                dec_ids = torch.tensor([[tok_int]], dtype=torch.long,
                                       device=cuda_dev)
                logits_og  = self._model(dec_ids, self._cache,
                                         start_pos=cur_pos)
                last_logits = logits_og._torch_view()[:, 0, :]

            tok_tensor = _sample(last_logits, temperature, top_p)
            tok_int    = int(tok_tensor[0].item())
            cur_pos   += 1
            yield tok_int

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _prepare_input(
        self,
        prompt: Union[str, torch.Tensor, List[int]],
    ):
        """Normalise prompt to (1, seq_len) LongTensor on CPU."""
        if isinstance(prompt, str):
            if self._tokenizer is None:
                raise ValueError(
                    "A tokenizer is required for string prompts. "
                    "Pass tokenizer= to LlamaEngine or use tensor input."
                )
            ids = self._tokenizer.encode(prompt)
            input_ids = torch.tensor([ids], dtype=torch.long)
        elif isinstance(prompt, torch.Tensor):
            input_ids = prompt.long()
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
        else:
            # list of int
            input_ids = torch.tensor([prompt], dtype=torch.long)

        return input_ids, input_ids.shape[1]

    def __repr__(self) -> str:
        graph_str = "graph=captured" if self._decode_graph else "graph=none"
        return (
            f"LlamaEngine({self._model!r}, "
            f"device={self._device.device_id}, {graph_str})"
        )
