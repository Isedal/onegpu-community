"""
Quantized tensor wrapper and dequantization routines.

QuantizedTensor
    Holds raw block data (uint8 CUDA tensor) + shape + quantization type.
    Dequantize to fp16/bf16 on demand with dequantize(dtype).

Supported dequantization types:
    F32   — trivial cast
    F16   — trivial cast
    Q4_0  — 32-elem blocks: fp16 scale + 4-bit values centred at 8
    Q4_1  — 32-elem blocks: fp16 scale + fp16 min + 4-bit values (0..15)
    Q8_0  — 32-elem blocks: fp16 scale + int8 values
    Q4_K  — 256-elem super-blocks (Q4_K_M / Q4_K_S in llama.cpp)
    Q6_K  — 256-elem super-blocks: 6-bit weights + int8 sub-scales

Shape convention (matches GGUF storage):
    self.shape = (ne0, ne1) — GGUF column-major order, i.e. (in_features, out_features)
    dequantize() returns (out_features, in_features) — PyTorch linear convention

    For 1-D tensors (RMSNorm scale, etc.) no transposition is applied.

Memory layout:
    Quantized blocks are stored as a uint8 torch.Tensor on CUDA.
    Dequantization is entirely in-CUDA (torch ops); no CPU round-trips.
"""
from __future__ import annotations

from typing import Sequence, Tuple, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..device import OneGPUDevice


# ── Low-level dequantize functions ────────────────────────────────────────────
# Each function receives a (n_blocks, bytes_per_block) uint8 CUDA tensor
# and returns a (n_blocks * block_elements,) float32 tensor.


def _dequantize_f32(blocks: torch.Tensor) -> torch.Tensor:
    """Pass-through for unquantized F32 data."""
    return blocks.view(torch.float32).reshape(-1)


def _dequantize_f16(blocks: torch.Tensor) -> torch.Tensor:
    """Pass-through for unquantized F16 data."""
    return blocks.view(torch.float16).reshape(-1).float()


def _dequantize_q4_0(blocks: torch.Tensor) -> torch.Tensor:
    """
    Q4_0: block_size=32, bytes_per_block=18.
    Layout: [d: fp16 (2 B)] [qs: 16 B (32 4-bit values)]

    Dequantize: y[j]    = d * ((qs[j] & 0xF) - 8)   for j in 0..15
                y[j+16] = d * ((qs[j] >> 4)  - 8)   for j in 0..15
    """
    # blocks: (n_blocks, 18)
    n_blocks = blocks.shape[0]

    d  = blocks[:, :2].contiguous().view(torch.float16).reshape(n_blocks).float()
    qs = blocks[:, 2:].long()    # (n_blocks, 16)

    lo = (qs & 0x0F).float() - 8.0    # (n_blocks, 16) — first 16 per block
    hi = ((qs >> 4) & 0x0F).float() - 8.0  # (n_blocks, 16) — last 16 per block

    quants = torch.cat([lo, hi], dim=1)    # (n_blocks, 32)
    return (d[:, None] * quants).reshape(-1)


def _dequantize_q4_1(blocks: torch.Tensor) -> torch.Tensor:
    """
    Q4_1: block_size=32, bytes_per_block=20.
    Layout: [d: fp16 (2 B)] [m: fp16 (2 B)] [qs: 16 B (32 × 4-bit values)]

    Dequantize: y[j]    = d * (qs[j] & 0xF) + m   for j in 0..15
                y[j+16] = d * (qs[j] >> 4)  + m   for j in 0..15
    Unlike Q4_0, values are unsigned (0..15) with an additive minimum.
    """
    n_blocks = blocks.shape[0]

    d  = blocks[:, :2].contiguous().view(torch.float16).reshape(n_blocks).float()
    m  = blocks[:, 2:4].contiguous().view(torch.float16).reshape(n_blocks).float()
    qs = blocks[:, 4:].long()    # (n_blocks, 16)

    lo = (qs & 0x0F).float()          # (n_blocks, 16) — first 16 per block
    hi = ((qs >> 4) & 0x0F).float()   # (n_blocks, 16) — last 16 per block

    quants = torch.cat([lo, hi], dim=1)    # (n_blocks, 32)
    return (d[:, None] * quants + m[:, None]).reshape(-1)


def _dequantize_q8_0(blocks: torch.Tensor) -> torch.Tensor:
    """
    Q8_0: block_size=32, bytes_per_block=34.
    Layout: [d: fp16 (2 B)] [qs: 32 B (int8 values)]

    Dequantize: y[i] = d * qs[i]
    """
    n_blocks = blocks.shape[0]

    d  = blocks[:, :2].contiguous().view(torch.float16).reshape(n_blocks).float()
    qs = blocks[:, 2:].view(torch.int8).float()    # (n_blocks, 32)

    return (d[:, None] * qs).reshape(-1)


def _get_scale_min_q4k(scales: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Decode 8 scale values and 8 min values from Q4_K's 12-byte scales array.

    scales: (n_blocks, 12) uint8
    Returns (sc, m): each (n_blocks, 8) float32, values in 0..63

    Encoding (from ggml source — get_scale_min_k4):
      j < 4:  sc[j] = scales[j]   & 63,  m[j] = scales[j+4] & 63
      j >= 4: sc[j] = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)
               m[j] = (scales[j+4] >> 4)  | ((scales[j  ] >> 6) << 4)
    """
    s  = scales.int()                     # (n_blocks, 12) — int32 not int64 to save VRAM
    sc = torch.zeros(scales.shape[0], 8, dtype=torch.float32, device=scales.device)
    m  = torch.zeros(scales.shape[0], 8, dtype=torch.float32, device=scales.device)

    # j = 0..3
    sc[:, 0:4] = (s[:, 0:4] & 63).float()
    m[:, 0:4]  = (s[:, 4:8] & 63).float()

    # j = 4..7
    sc[:, 4:8] = ((s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)).float()
    m[:, 4:8]  = ((s[:, 8:12] >> 4)  | ((s[:, 4:8] >> 6) << 4)).float()

    return sc, m


def _dequantize_q4_k(blocks: torch.Tensor) -> torch.Tensor:
    """
    Q4_K: block_size=256, bytes_per_block=144.
    Layout: [d: fp16 (2 B)] [dmin: fp16 (2 B)]
            [scales: 12 B (8 × 6-bit scale + 8 × 6-bit min)]
            [qs: 128 B (256 × 4-bit values)]

    For each of 4 groups of 64 elements (using 2 sub-scales each):
        y[base + 0..31]  = d * sc[2g]   * (qs[32g..32g+31] & 0xF) - dmin * m[2g]
        y[base + 32..63] = d * sc[2g+1] * (qs[32g..32g+31] >> 4)  - dmin * m[2g+1]
    """
    n_blocks = blocks.shape[0]

    d    = blocks[:, :2].contiguous().view(torch.float16).reshape(n_blocks).float()
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).reshape(n_blocks).float()

    scales = blocks[:, 4:16]      # (n_blocks, 12) uint8
    qs     = blocks[:, 16:144]    # (n_blocks, 128) uint8

    sc, m = _get_scale_min_q4k(scales)   # (n_blocks, 8) each

    # d_j = d * sc[j],  m_j = dmin * m[j]   shape (n_blocks, 8)
    d_j = d[:, None] * sc
    m_j = dmin[:, None] * m

    qs_4 = qs.view(n_blocks, 4, 32).int()   # int32, not int64 — saves 2× VRAM

    out = torch.empty(n_blocks, 256, dtype=torch.float32, device=blocks.device)

    for g in range(4):
        j0   = 2 * g
        base = g * 64

        lo = (qs_4[:, g, :] & 0x0F).float()     # (n_blocks, 32)
        hi = ((qs_4[:, g, :] >> 4) & 0x0F).float()  # (n_blocks, 32)

        out[:, base:base + 32]      = d_j[:, j0:j0 + 1]     * lo - m_j[:, j0:j0 + 1]
        out[:, base + 32:base + 64] = d_j[:, j0 + 1:j0 + 2] * hi - m_j[:, j0 + 1:j0 + 2]

    return out.reshape(-1)


def _dequantize_q6_k(blocks: torch.Tensor) -> torch.Tensor:
    """
    Q6_K: block_size=256, bytes_per_block=210.
    Layout: [ql: 128 B] [qh: 64 B] [scales: 16 B (int8)] [d: fp16 (2 B)]

    ql holds the lower 4 bits of each 6-bit value (2 values per byte).
    qh holds the upper 2 bits of each 6-bit value (4 values per byte).
    scales holds 16 int8 sub-scales, one per group of 16 elements.
    d is the super-block fp16 scale.

    Reconstruction for element i (0..255):
        lo[i]  = (ql[i//2] >> (4*(i%2))) & 0xF    — lower 4 bits
        hi[i]  = (qh[i//4] >> (2*(i%4))) & 0x3    — upper 2 bits
        q6[i]  = (hi[i] << 4) | lo[i]             — range 0..63
        y[i]   = d * scales[i//16] * (q6[i] - 32) — centred at 0
    """
    n_blocks = blocks.shape[0]

    # Keep ql/qh as uint8 — avoids 8× VRAM blowup vs int64 for vocab-sized tensors.
    # All bitwise ops (& 0xF, >> 4, << 4, |) are valid on uint8 since max value = 63.
    ql = blocks[:, 0:128]            # (n_blocks, 128) uint8 — lower 4 bits packed
    qh = blocks[:, 128:192]          # (n_blocks, 64)  uint8 — upper 2 bits packed
    sc = blocks[:, 192:208].view(torch.int8).float()  # (n_blocks, 16)
    d  = blocks[:, 208:210].contiguous().view(torch.float16).reshape(n_blocks).float()

    # Unpack lower 4 bits: 128 bytes → 256 values (even indices, then odd)
    lo_even = ql & 0x0F              # (n_blocks, 128) uint8 — elements 0,2,4,...
    lo_odd  = (ql >> 4)              # (n_blocks, 128) uint8 — elements 1,3,5,...
    lo = torch.stack([lo_even, lo_odd], dim=2).reshape(n_blocks, 256)  # uint8

    # Unpack upper 2 bits: 64 bytes → 256 values (4 per byte, 2-bit shifts)
    hi_0 = qh & 0x3                  # (n_blocks, 64) uint8
    hi_1 = (qh >> 2) & 0x3          # (n_blocks, 64) uint8
    hi_2 = (qh >> 4) & 0x3          # (n_blocks, 64) uint8
    hi_3 = (qh >> 6)                 # (n_blocks, 64) uint8
    hi = torch.stack([hi_0, hi_1, hi_2, hi_3], dim=2).reshape(n_blocks, 256)  # uint8

    # Reconstruct 6-bit values (0..63), centre at 0: (hi<<4)|lo then subtract 32.
    # hi max = 3, 3<<4 = 48 fits in uint8; 48|15 = 63 fits in uint8.
    q6 = ((hi << 4) | lo).float() - 32.0    # (n_blocks, 256) float32, range -32..31

    # Expand sub-scales: (n_blocks, 16) → (n_blocks, 256)
    sc_exp = sc.repeat_interleave(16, dim=1)

    return (d[:, None] * sc_exp * q6).reshape(-1)


# ── Dispatch table ────────────────────────────────────────────────────────────

_DEQUANT_FN = {
    "F32":  _dequantize_f32,
    "F16":  _dequantize_f16,
    "Q4_0": _dequantize_q4_0,
    "Q4_1": _dequantize_q4_1,
    "Q8_0": _dequantize_q8_0,
    "Q4_K": _dequantize_q4_k,
    "Q6_K": _dequantize_q6_k,
}


def dequantize_blocks(
    raw: torch.Tensor,
    qtype: str,
    bytes_per_block: int,
) -> torch.Tensor:
    """
    Dequantize raw uint8 block data to a flat float32 tensor.

    Args:
        raw:             1-D uint8 CUDA tensor containing packed block data.
        qtype:           Quantisation type string (e.g. "Q4_K", "Q4_0").
        bytes_per_block: Bytes per block for this type.

    Returns:
        1-D float32 tensor with dequantised element values.
    """
    if qtype not in _DEQUANT_FN:
        raise NotImplementedError(
            f"Dequantization for type {qtype!r} is not implemented. "
            f"Supported: {sorted(_DEQUANT_FN)}"
        )
    n_blocks = raw.numel() // bytes_per_block
    blocks   = raw.view(n_blocks, bytes_per_block)
    return _DEQUANT_FN[qtype](blocks)


# ── QuantizedTensor ───────────────────────────────────────────────────────────

class QuantizedTensor:
    """
    Packed quantized weight data with shape and type metadata.

    Args:
        data:   Raw block bytes as a 1-D uint8 CUDA tensor.
        qtype:  Quantisation type string (e.g. "Q4_K", "Q4_0", "F16").
        shape:  GGUF-order shape (ne0, ne1, …).
                For 2-D weights: (in_features, out_features).
        bytes_per_block: Bytes per quantisation block for this type.
        device: OneGPUDevice that owns the CUDA memory.
    """

    def __init__(
        self,
        data: torch.Tensor,
        qtype: str,
        shape: Sequence[int],
        bytes_per_block: int,
        device: "OneGPUDevice",
    ):
        self.data            = data             # uint8, 1-D CUDA tensor
        self.qtype           = qtype
        self.shape           = tuple(shape)     # GGUF order: (in, out) for 2-D
        self.bytes_per_block = bytes_per_block
        self._device         = device

    @property
    def nbytes(self) -> int:
        return self.data.nbytes

    @property
    def n_elements(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def dequantize(self, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        """
        Dequantize to a dense float tensor in PyTorch (out, in) convention.

        For 2-D tensors, the GGUF (in, out) layout is transposed so the
        result can be used directly with F.linear(x, weight).
        For 1-D tensors (e.g. RMSNorm scale), no transposition is applied.

        Returns:
            Contiguous float tensor on CUDA.
        """
        flat = dequantize_blocks(self.data, self.qtype, self.bytes_per_block)
        # flat: (n_elements,) float32, in GGUF row-major order for self.shape

        t = flat.reshape(self.shape)      # GGUF order: (in, out) for 2-D

        if len(self.shape) == 2:
            t = t.T.contiguous()          # → PyTorch (out, in)

        return t.to(dtype)

    def __repr__(self) -> str:
        return (
            f"QuantizedTensor(qtype={self.qtype!r}, shape={self.shape}, "
            f"bytes={self.nbytes:,})"
        )
