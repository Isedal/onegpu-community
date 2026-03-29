"""
Token sampling strategies for autoregressive generation.

All functions operate on raw torch.Tensors (not OneGPUTensors) — they live
at the end of the forward pass where logits have already been extracted.

Sampling modes:
    greedy   — argmax; deterministic; best for benchmarking
    sample   — temperature-scaled softmax + optional top-p nucleus filter

API:
    token_ids = sample(logits, temperature=0.8, top_p=0.9)

temperature=0.0 (or very small) → greedy argmax
temperature=1.0, top_p=1.0     → raw softmax sampling
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def greedy(logits: torch.Tensor) -> torch.Tensor:
    """
    Greedy decode — argmax over the vocabulary dimension.

    Args:
        logits: (batch, vocab_size) float tensor.

    Returns:
        (batch,) LongTensor of token IDs.
    """
    return logits.argmax(dim=-1)


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Zero out logits outside the nucleus of cumulative probability top_p.

    Works in-place on a copy; does not modify the input.

    Args:
        logits: (batch, vocab_size) float tensor.
        top_p:  Cumulative probability threshold in (0, 1].

    Returns:
        Filtered logits of the same shape; tokens outside the nucleus are -inf.
    """
    # Sort descending so the nucleus is a prefix of the sorted sequence
    sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)

    # Shift cumprobs right so the first token that brings cumulative prob above
    # top_p is kept (not removed).  Tokens where shifted cumprob > top_p are removed.
    remove = (cumprobs - sorted_probs) > top_p

    # Map the remove mask back to the original vocabulary ordering
    remove = remove.scatter(dim=-1, index=sorted_idx, src=remove)

    return logits.masked_fill(remove, float("-inf"))


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """
    Sample the next token from logits with optional temperature + top-p.

    Args:
        logits:      (batch, vocab_size) or (batch, seq_len, vocab_size).
                     When 3-D, only the *last* position is used.
        temperature: Divide logits by this value before softmax.
                     0.0 → greedy argmax.
        top_p:       Nucleus sampling threshold.  1.0 = no filtering.

    Returns:
        (batch,) LongTensor of sampled token IDs.
    """
    if logits.dim() == 3:
        logits = logits[:, -1, :]   # (batch, vocab)

    if temperature == 0.0:
        return greedy(logits)

    logits = logits / temperature

    if top_p < 1.0:
        logits = _top_p_filter(logits, top_p)

    probs = F.softmax(logits.float(), dim=-1)   # float32 for numerical stability
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
