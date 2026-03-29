"""
Minimal GGUF binary parser.

Reads the GGUF container format used by llama.cpp checkpoints:
    - File header (magic, version, tensor count, kv count)
    - Metadata key-value pairs (model hyperparameters, tokenizer info, …)
    - Tensor info table (name, shape, ggml_type, byte offset into data section)
    - Tensor data section (raw quantized blocks, 32-byte aligned)

Supported GGUF versions: 2 and 3.

GGML type table (type id → name, elements-per-block, bytes-per-block):
    F32   = 0   scalar, 4 B
    F16   = 1   scalar, 2 B
    Q4_0  = 2   32-elem block, 18 B  (fp16 scale + 16 B of 4-bit values)
    Q4_1  = 3   32-elem block, 20 B
    Q5_0  = 6   32-elem block, 22 B
    Q5_1  = 7   32-elem block, 24 B
    Q8_0  = 8   32-elem block, 34 B  (fp16 scale + 32 B of int8 values)
    Q2_K  = 10  256-elem block, 84 B
    Q3_K  = 11  256-elem block, 110 B
    Q4_K  = 12  256-elem block, 144 B (used in Q4_K_M / Q4_K_S models)
    Q5_K  = 13  256-elem block, 176 B
    Q6_K  = 14  256-elem block, 210 B

Shape convention:
    GGUF stores dims as (ne0, ne1, …) in ggml column-major order.
    For a 2-D weight that PyTorch treats as (out_features, in_features),
    GGUF stores (in_features, out_features) — the caller must transpose.
    GGUFReader.get_tensor_data() returns raw block bytes; the QuantizedTensor
    class handles the transposition at dequantize() time.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ── GGML type registry ────────────────────────────────────────────────────────
# type_id → (name, elements_per_block, bytes_per_block)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0:  ("F32",  1,   4),
    1:  ("F16",  1,   2),
    2:  ("Q4_0", 32,  18),
    3:  ("Q4_1", 32,  20),
    6:  ("Q5_0", 32,  22),
    7:  ("Q5_1", 32,  24),
    8:  ("Q8_0", 32,  34),
    9:  ("Q8_1", 32,  36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
}

# GGUFValueType constants
_UINT8   = 0
_INT8    = 1
_UINT16  = 2
_INT16   = 3
_UINT32  = 4
_INT32   = 5
_FLOAT32 = 6
_BOOL    = 7
_STRING  = 8
_ARRAY   = 9
_UINT64  = 10
_INT64   = 11
_FLOAT64 = 12

_SCALAR_FMTS = {
    _UINT8:   ("<B", 1),
    _INT8:    ("<b", 1),
    _UINT16:  ("<H", 2),
    _INT16:   ("<h", 2),
    _UINT32:  ("<I", 4),
    _INT32:   ("<i", 4),
    _FLOAT32: ("<f", 4),
    _BOOL:    ("<B", 1),
    _UINT64:  ("<Q", 8),
    _INT64:   ("<q", 8),
    _FLOAT64: ("<d", 8),
}

_MAGIC     = b"GGUF"
_ALIGNMENT = 32


# ── Tensor info ───────────────────────────────────────────────────────────────

class GGUFTensorInfo:
    """Metadata for a single tensor in a GGUF file."""

    def __init__(
        self,
        name: str,
        shape: List[int],
        ggml_type: int,
        offset: int,
    ):
        if ggml_type not in GGML_TYPES:
            raise ValueError(
                f"Unsupported GGML type {ggml_type} for tensor {name!r}"
            )
        self.name      = name
        self.shape     = shape          # GGUF dims: (ne0, ne1, …)
        self.ggml_type = ggml_type
        self.offset    = offset         # byte offset from data-section start
        type_info      = GGML_TYPES[ggml_type]
        self.qtype           = type_info[0]
        self.block_size      = type_info[1]   # elements per block
        self.bytes_per_block = type_info[2]

    @property
    def n_elements(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def n_blocks(self) -> int:
        return self.n_elements // self.block_size

    @property
    def n_bytes(self) -> int:
        return self.n_blocks * self.bytes_per_block

    def __repr__(self) -> str:
        return (
            f"GGUFTensorInfo(name={self.name!r}, shape={self.shape}, "
            f"qtype={self.qtype!r}, offset={self.offset})"
        )


# ── Reader ────────────────────────────────────────────────────────────────────

class GGUFReader:
    """
    Read a GGUF file into metadata dict + tensor info table.

    Usage::

        reader = GGUFReader("model.gguf")
        n_layers = reader.get_int("llama.block_count")
        data = reader.get_tensor_data("blk.0.attn_q.weight")  # raw bytes
    """

    def __init__(self, path: str):
        self._path = Path(path)
        self._metadata: Dict[str, Any] = {}
        self._tensors:  Dict[str, GGUFTensorInfo] = {}
        self._data_offset: int = 0
        self._raw: bytes = b""
        self._parse()

    # ── Public interface ──────────────────────────────────────────────────────

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata

    @property
    def tensors(self) -> Dict[str, GGUFTensorInfo]:
        return self._tensors

    @property
    def tensor_names(self) -> List[str]:
        return list(self._tensors.keys())

    def get_int(self, key: str, default: Optional[int] = None) -> Optional[int]:
        v = self._metadata.get(key, default)
        return int(v) if v is not None else default

    def get_float(self, key: str, default: Optional[float] = None) -> Optional[float]:
        v = self._metadata.get(key, default)
        return float(v) if v is not None else default

    def get_str(self, key: str, default: Optional[str] = None) -> Optional[str]:
        return self._metadata.get(key, default)

    def get_tensor_info(self, name: str) -> GGUFTensorInfo:
        if name not in self._tensors:
            raise KeyError(f"Tensor {name!r} not found in GGUF file")
        return self._tensors[name]

    def get_tensor_data(self, name: str) -> bytes:
        """Return raw block bytes for the named tensor."""
        ti    = self.get_tensor_info(name)
        start = self._data_offset + ti.offset
        end   = start + ti.n_bytes
        if end > len(self._raw):
            raise ValueError(
                f"Tensor {name!r} extends past end of file "
                f"(start={start}, end={end}, file_size={len(self._raw)})"
            )
        return self._raw[start:end]

    def __contains__(self, name: str) -> bool:
        return name in self._tensors

    # ── Binary parser ─────────────────────────────────────────────────────────

    def _parse(self) -> None:
        with open(self._path, "rb") as fh:
            self._raw = fh.read()

        data = self._raw
        pos  = 0

        # ── Magic ─────────────────────────────────────────────────────────────
        if data[pos:pos + 4] != _MAGIC:
            raise ValueError(
                f"Not a GGUF file: magic bytes = {data[pos:pos+4]!r}"
            )
        pos += 4

        # ── Version ───────────────────────────────────────────────────────────
        version = struct.unpack_from("<I", data, pos)[0]; pos += 4
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")

        # ── Counts ────────────────────────────────────────────────────────────
        n_tensors = struct.unpack_from("<Q", data, pos)[0]; pos += 8
        n_kv      = struct.unpack_from("<Q", data, pos)[0]; pos += 8

        # ── Metadata KV pairs ─────────────────────────────────────────────────
        for _ in range(n_kv):
            key, pos  = self._read_string(data, pos)
            vtype     = struct.unpack_from("<I", data, pos)[0]; pos += 4
            value, pos = self._read_value(data, pos, vtype)
            self._metadata[key] = value

        # ── Tensor info ───────────────────────────────────────────────────────
        tensor_infos: List[GGUFTensorInfo] = []
        for _ in range(n_tensors):
            name,  pos  = self._read_string(data, pos)
            n_dims       = struct.unpack_from("<I", data, pos)[0]; pos += 4
            shape        = list(struct.unpack_from(f"<{n_dims}Q", data, pos))
            pos         += 8 * n_dims
            ggml_type    = struct.unpack_from("<I", data, pos)[0]; pos += 4
            offset       = struct.unpack_from("<Q", data, pos)[0]; pos += 8
            tensor_infos.append(GGUFTensorInfo(name, shape, ggml_type, offset))

        # ── Align to _ALIGNMENT bytes ─────────────────────────────────────────
        remainder = pos % _ALIGNMENT
        if remainder:
            pos += _ALIGNMENT - remainder
        self._data_offset = pos

        for ti in tensor_infos:
            self._tensors[ti.name] = ti

    # ── Value readers ─────────────────────────────────────────────────────────

    @staticmethod
    def _read_string(data: bytes, pos: int) -> Tuple[str, int]:
        length = struct.unpack_from("<Q", data, pos)[0]; pos += 8
        s      = data[pos:pos + length].decode("utf-8")
        return s, pos + length

    @classmethod
    def _read_value(cls, data: bytes, pos: int, vtype: int) -> Tuple[Any, int]:
        if vtype == _STRING:
            return cls._read_string(data, pos)

        if vtype == _ARRAY:
            elem_type = struct.unpack_from("<I", data, pos)[0]; pos += 4
            count     = struct.unpack_from("<Q", data, pos)[0]; pos += 8
            arr = []
            for _ in range(count):
                v, pos = cls._read_value(data, pos, elem_type)
                arr.append(v)
            return arr, pos

        if vtype in _SCALAR_FMTS:
            fmt, sz = _SCALAR_FMTS[vtype]
            v = struct.unpack_from(fmt, data, pos)[0]
            return v, pos + sz

        raise ValueError(f"Unknown GGUF value type {vtype}")
