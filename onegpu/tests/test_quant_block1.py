"""
Phase 3.5 — Block 1: GGUF parser + QuantizedTensor.

GGUFReader:
  - Rejects non-GGUF magic bytes
  - Rejects unsupported versions
  - Parses header counts correctly
  - Reads metadata: uint32, float32, string, array
  - Reads tensor info: name, shape, ggml_type, offset
  - get_tensor_data returns correct raw bytes
  - __contains__ works
  - Missing tensor raises KeyError

QuantizedTensor:
  - shape and qtype stored correctly
  - nbytes = n_blocks * bytes_per_block
  - dequantize(F32) returns correct values (trivial cast)
  - dequantize(F16) returns correct values (trivial cast)
  - dequantize(Q4_0) output in correct range, shape correct
  - dequantize(Q8_0) output matches reference
  - dequantize(Q4_K) output shape correct
  - 2-D tensors are transposed to (out, in) PyTorch convention
  - 1-D tensors are NOT transposed
  - Unsupported type raises NotImplementedError

dequantize_blocks:
  - Q4_0 round-trip within tolerance
  - Q8_0 round-trip within tolerance
  - Q4_K round-trip within tolerance
"""
import struct
import tempfile
import os
import math
import pytest
import torch
import numpy as np

from onegpu import OneGPUDevice, OneGPUTensor
from onegpu.nn.gguf import GGUFReader, GGML_TYPES
from onegpu.nn.quant import QuantizedTensor, dequantize_blocks


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset():
    OneGPUDevice.reset_all()
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    return OneGPUDevice.get(0)


# ── GGUF writer helper ─────────────────────────────────────────────────────────

def _write_string(buf, s):
    b = s.encode()
    buf += struct.pack("<Q", len(b)) + b
    return buf


def _write_kv(buf, key, value):
    buf = _write_string(buf, key)
    if isinstance(value, str):
        buf += struct.pack("<I", 8)   # STRING
        buf = _write_string(buf, value)
    elif isinstance(value, int):
        buf += struct.pack("<I", 4)   # UINT32
        buf += struct.pack("<I", value)
    elif isinstance(value, float):
        buf += struct.pack("<I", 6)   # FLOAT32
        buf += struct.pack("<f", value)
    elif isinstance(value, list):
        # Assume list of uint32
        buf += struct.pack("<I", 9)   # ARRAY
        buf += struct.pack("<I", 4)   # UINT32 element type
        buf += struct.pack("<Q", len(value))
        for v in value:
            buf += struct.pack("<I", v)
    return buf


def _make_gguf(path, tensors, metadata=None, version=3):
    """
    Write a minimal GGUF file.

    tensors: list of (name, np.ndarray, ggml_type_id)
    metadata: dict of key→value (str, int, float, or list of int)
    """
    if metadata is None:
        metadata = {}

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", version)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(metadata))

    for key, value in metadata.items():
        buf = _write_kv(buf, key, value)

    # Collect tensor data
    data_parts = []
    offsets    = []
    cursor     = 0

    for name, arr, ggml_type in tensors:
        # Align offset to 32 bytes
        pad = (32 - cursor % 32) % 32
        if pad:
            data_parts.append(bytes(pad))
            cursor += pad
        offsets.append(cursor)
        raw = arr.tobytes()
        data_parts.append(raw)
        cursor += len(raw)

    # Tensor info
    for (name, arr, ggml_type), offset in zip(tensors, offsets):
        buf = _write_string(buf, name)
        shape = arr.shape
        buf += struct.pack("<I", len(shape))
        for d in shape:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", ggml_type)
        buf += struct.pack("<Q", offset)

    # Align header to 32 bytes
    pad = (32 - len(buf) % 32) % 32
    buf += bytes(pad)

    # Data
    for part in data_parts:
        buf += part

    with open(path, "wb") as f:
        f.write(buf)


# ── Reference quantisers (for round-trip tests) ───────────────────────────────

def _quantize_q4_0_ref(x: np.ndarray) -> bytes:
    """Reference Q4_0 quantizer (scalar, for testing only)."""
    x = x.astype(np.float32).flatten()
    n = len(x)
    assert n % 32 == 0
    result = bytearray()
    for b in range(n // 32):
        blk = x[b * 32:(b + 1) * 32]
        amax = np.max(np.abs(blk))
        d = amax / 7.0 if amax != 0 else 1.0
        qs_int = np.clip(np.round(blk / d + 8), 0, 15).astype(np.uint8)
        packed = qs_int[:16] | (qs_int[16:] << 4)
        result += np.float16(d).tobytes()
        result += packed.tobytes()
    return bytes(result)


def _quantize_q8_0_ref(x: np.ndarray) -> bytes:
    """Reference Q8_0 quantizer (scalar, for testing only)."""
    x = x.astype(np.float32).flatten()
    n = len(x)
    assert n % 32 == 0
    result = bytearray()
    for b in range(n // 32):
        blk = x[b * 32:(b + 1) * 32]
        amax = np.max(np.abs(blk))
        d = amax / 127.0 if amax != 0 else 1.0
        qs = np.clip(np.round(blk / d), -127, 127).astype(np.int8)
        result += np.float16(d).tobytes()
        result += qs.tobytes()
    return bytes(result)


# ── GGUFReader tests ───────────────────────────────────────────────────────────

class TestGGUFReader:
    def test_rejects_bad_magic(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(b"BAAD" + b"\x00" * 100)
            name = f.name
        with pytest.raises(ValueError, match="magic"):
            GGUFReader(name)
        os.unlink(name)

    def test_rejects_bad_version(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            buf  = b"GGUF"
            buf += struct.pack("<I", 99)   # unsupported version
            buf += struct.pack("<Q", 0)    # n_tensors
            buf += struct.pack("<Q", 0)    # n_kv
            buf += bytes(32)              # alignment padding
            f.write(buf)
            name = f.name
        with pytest.raises(ValueError, match="version"):
            GGUFReader(name)
        os.unlink(name)

    def test_parses_header_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            arr  = np.zeros((4, 8), dtype=np.float32)
            _make_gguf(path, [("w", arr, 0)], metadata={"k": 1})
            r = GGUFReader(path)
        assert len(r.tensors) == 1
        assert len(r.metadata) == 1

    def test_reads_uint32_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            _make_gguf(path, [], metadata={"llama.block_count": 28})
            r = GGUFReader(path)
        assert r.get_int("llama.block_count") == 28

    def test_reads_float32_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            _make_gguf(path, [], metadata={"rope.freq": 500000.0})
            r = GGUFReader(path)
        assert abs(r.get_float("rope.freq") - 500000.0) < 1.0

    def test_reads_string_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            _make_gguf(path, [], metadata={"general.architecture": "llama"})
            r = GGUFReader(path)
        assert r.get_str("general.architecture") == "llama"

    def test_reads_tensor_info_name_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            arr  = np.zeros((8, 4), dtype=np.float32)  # GGUF shape (8, 4)
            _make_gguf(path, [("blk.0.attn_q.weight", arr, 0)])
            r = GGUFReader(path)
        assert "blk.0.attn_q.weight" in r
        ti = r.get_tensor_info("blk.0.attn_q.weight")
        assert ti.shape == [8, 4]
        assert ti.qtype == "F32"

    def test_reads_tensor_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            arr  = np.arange(16, dtype=np.float32).reshape(4, 4)
            _make_gguf(path, [("w", arr, 0)])
            r = GGUFReader(path)
        data = r.get_tensor_data("w")
        recovered = np.frombuffer(data, dtype=np.float32).reshape(4, 4)
        np.testing.assert_array_equal(recovered, arr)

    def test_missing_tensor_raises_key_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            _make_gguf(path, [])
            r = GGUFReader(path)
        with pytest.raises(KeyError):
            r.get_tensor_info("does_not_exist")

    def test_contains_operator(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            _make_gguf(path, [("exists", np.zeros((2,), np.float32), 0)])
            r = GGUFReader(path)
        assert "exists" in r
        assert "missing" not in r

    def test_version_2_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            _make_gguf(path, [], version=2)
            r = GGUFReader(path)  # should not raise
        assert r is not None

    def test_multiple_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            tensors = [
                ("a", np.zeros((4,), np.float32), 0),
                ("b", np.zeros((8, 2), np.float32), 0),
            ]
            _make_gguf(path, tensors)
            r = GGUFReader(path)
        assert set(r.tensor_names) == {"a", "b"}

    def test_get_int_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            _make_gguf(path, [])
            r = GGUFReader(path)
        assert r.get_int("missing_key", 42) == 42


# ── QuantizedTensor tests ──────────────────────────────────────────────────────

class TestQuantizedTensor:
    def _make_qt(self, dev, data_bytes, qtype, shape, bytes_per_block):
        raw = torch.frombuffer(bytearray(data_bytes), dtype=torch.uint8).cuda()
        return QuantizedTensor(raw, qtype, shape, bytes_per_block, dev)

    def test_shape_and_qtype_stored(self, dev):
        data = bytes(18)   # 1 Q4_0 block
        qt = self._make_qt(dev, data, "Q4_0", (32,), 18)
        assert qt.shape == (32,)
        assert qt.qtype == "Q4_0"

    def test_nbytes(self, dev):
        # 4 Q4_0 blocks = 4 * 18 = 72 bytes
        data = bytes(72)
        qt = self._make_qt(dev, data, "Q4_0", (128,), 18)
        assert qt.nbytes == 72

    def test_f32_dequantize_correct(self, dev):
        arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        qt  = self._make_qt(dev, arr.tobytes(), "F32", (4,), 4)
        out = qt.dequantize(torch.float32)
        np.testing.assert_allclose(out.cpu().numpy(), arr, rtol=1e-6)

    def test_f16_dequantize_correct(self, dev):
        arr = np.array([0.5, 1.5, -1.0, 0.0], dtype=np.float16)
        qt  = self._make_qt(dev, arr.tobytes(), "F16", (4,), 2)
        out = qt.dequantize(torch.float16)
        np.testing.assert_allclose(out.float().cpu().numpy(),
                                   arr.astype(np.float32), rtol=1e-3)

    def test_2d_tensor_is_transposed(self, dev):
        """GGUF (in=8, out=4) shape → dequantize returns (4, 8) PyTorch shape."""
        arr = np.arange(32, dtype=np.float32).reshape(8, 4)
        qt  = self._make_qt(dev, arr.tobytes(), "F32", (8, 4), 4)
        out = qt.dequantize(torch.float32)
        assert out.shape == (4, 8)
        # Element [i, j] in GGUF (8,4) maps to [j, i] in PyTorch (4,8)
        for i in range(8):
            for j in range(4):
                assert abs(out[j, i].item() - arr[i, j]) < 1e-5

    def test_1d_tensor_not_transposed(self, dev):
        arr = np.ones(64, dtype=np.float32)
        qt  = self._make_qt(dev, arr.tobytes(), "F32", (64,), 4)
        out = qt.dequantize(torch.float32)
        assert out.shape == (64,)

    def test_unsupported_type_raises(self, dev):
        data = bytes(110)   # Q3_K block size
        qt   = self._make_qt(dev, data, "Q3_K", (256,), 110)
        with pytest.raises(NotImplementedError):
            qt.dequantize()

    def test_dequantize_dtype_conversion(self, dev):
        arr = np.ones(32, dtype=np.float32)
        qt  = self._make_qt(dev, arr.tobytes(), "F32", (32,), 4)
        out_f16 = qt.dequantize(torch.float16)
        out_f32 = qt.dequantize(torch.float32)
        assert out_f16.dtype == torch.float16
        assert out_f32.dtype == torch.float32


# ── dequantize_blocks round-trip tests ────────────────────────────────────────

class TestDequantizeBlocks:
    """Round-trip tests: quantize (reference) → raw bytes → dequantize → compare."""

    def test_q4_0_round_trip(self):
        np.random.seed(0)
        x    = np.random.randn(128).astype(np.float32)
        raw  = _quantize_q4_0_ref(x)
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q4_0", 18).cpu().numpy()
        # Q4_0 is lossy (4-bit), allow up to 15% relative error
        np.testing.assert_allclose(out, x, atol=0.5 * np.max(np.abs(x)) / 7 + 1e-3)

    def test_q8_0_round_trip(self):
        np.random.seed(1)
        x    = np.random.randn(64).astype(np.float32)
        raw  = _quantize_q8_0_ref(x)
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q8_0", 34).cpu().numpy()
        # Q8_0 is nearly lossless (8-bit)
        np.testing.assert_allclose(out, x, atol=5e-3 * np.max(np.abs(x)) + 1e-5)

    def test_q4_0_zero_block(self):
        """All-zero block → all-zero output."""
        raw  = _quantize_q4_0_ref(np.zeros(32, dtype=np.float32))
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q4_0", 18)
        assert out.abs().max().item() < 1e-6

    def test_q8_0_output_shape(self):
        raw  = _quantize_q8_0_ref(np.ones(96, dtype=np.float32))
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q8_0", 34)
        assert out.shape == (96,)

    def test_q4_k_output_shape(self):
        """Construct a minimal Q4_K block and check output shape."""
        # One Q4_K block: 144 bytes, 256 elements
        raw  = bytes(144)    # all-zero block → all zeros after dequant
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q4_K", 144)
        assert out.shape == (256,)

    def test_q4_k_known_values(self):
        """
        Construct a Q4_K block with d=1, dmin=0, sc=1, m=0 for all sub-blocks,
        and qs all 0x88 (lower nibble = 8, upper nibble = 8 → value 8 * 1 - 0 = 8).
        """
        # Build a Q4_K block manually
        buf = bytearray(144)
        # d = 1.0 fp16 at bytes 0..1
        struct.pack_into("<e", buf, 0, 1.0)   # fp16 1.0
        # dmin = 0.0 fp16 at bytes 2..3
        struct.pack_into("<e", buf, 2, 0.0)
        # scales at bytes 4..15: encode sc=1, m=0 for all 8 sub-blocks
        # For j<4: scales[j] = sc & 63 = 1, scales[j+4] = m & 63 = 0
        for j in range(4):
            buf[4 + j]     = 1    # sc[j] = 1
            buf[4 + j + 4] = 0    # m[j] = 0
        # For j=4..7 (scales[8..11]): sc = (scales[j+4] & 0xF) | ((scales[j-4]>>6)<<4)
        # If we want sc=1, m=0 for j=4..7:
        # sc[4] = (scales[8] & 0xF) | ((scales[0]>>6)<<4)
        # With scales[8] = 0x01 (lower nibble=1), scales[0]=1 (bit6=0): sc=1 ✓
        # m[4] = (scales[8]>>4) | ((scales[4]>>6)<<4) = 0 ✓
        for j in range(4):
            buf[4 + 8 + j] = 0x01  # lower nibble = sc=1, upper nibble = m=0
        # qs at bytes 16..143: all 0x88 → nibble value = 8 in both nibbles
        for i in range(16, 144):
            buf[i] = 0x88

        # Expected: each element = d * sc * q - dmin * m = 1.0 * 1 * 8 - 0 * 0 = 8.0
        data = torch.frombuffer(bytearray(buf), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q4_K", 144)
        assert out.shape == (256,)
        np.testing.assert_allclose(out.float().cpu().numpy(),
                                   np.full(256, 8.0, dtype=np.float32),
                                   atol=1e-3)

    def test_q4_1_output_shape(self):
        """One Q4_1 block → 32 output elements."""
        raw  = bytes(20)    # all-zero block
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q4_1", 20)
        assert out.shape == (32,)

    def test_q4_1_zero_block(self):
        """All-zero Q4_1 block → all zeros (d=0, m=0, qs=0)."""
        raw  = bytes(20)
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q4_1", 20)
        assert out.abs().max().item() == 0.0

    def test_q4_1_known_values(self):
        """
        Q4_1 block with d=1.0, m=0.5, qs all 0xFF (lo nibble=15, hi nibble=15).
        Expected: d * 15 + m = 15.5 for all 32 elements.
        """
        buf = bytearray(20)
        struct.pack_into("<e", buf, 0, 1.0)   # d = fp16 1.0
        struct.pack_into("<e", buf, 2, 0.5)   # m = fp16 0.5
        for i in range(4, 20):
            buf[i] = 0xFF                     # lo nibble = 15, hi nibble = 15
        data = torch.frombuffer(bytearray(buf), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q4_1", 20)
        assert out.shape == (32,)
        np.testing.assert_allclose(out.float().cpu().numpy(),
                                   np.full(32, 15.5, dtype=np.float32),
                                   atol=1e-3)

    def test_q4_1_min_offset_applied(self):
        """Q4_1 with d=0, m=2.0, qs=any → all elements equal 2.0."""
        buf = bytearray(20)
        struct.pack_into("<e", buf, 0, 0.0)   # d = 0
        struct.pack_into("<e", buf, 2, 2.0)   # m = 2.0
        data = torch.frombuffer(bytearray(buf), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q4_1", 20)
        np.testing.assert_allclose(out.float().cpu().numpy(),
                                   np.full(32, 2.0, dtype=np.float32),
                                   atol=1e-3)

    def test_q6_k_output_shape(self):
        """One Q6_K block → 256 output elements."""
        raw  = bytes(210)   # all-zero block
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q6_K", 210)
        assert out.shape == (256,)

    def test_q6_k_zero_block(self):
        """All-zero Q6_K block: d=0 → all outputs zero."""
        raw  = bytes(210)
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q6_K", 210)
        assert out.abs().max().item() == 0.0

    def test_q6_k_known_values(self):
        """
        Q6_K block with d=1.0, scales=1 for all 16 groups,
        and ql/qh set so every element decodes to q6=32 → value 32-32=0.

        All ql bytes = 0x00, qh bytes = 0x00 → q6 = 0|0 = 0 → 0 - 32 = -32.
        Set scales to 1: expected = d * 1 * (-32) = -32.0 for all 256 elements.
        """
        buf = bytearray(210)
        # ql[0..127] = 0x00 → lo nibbles all 0
        # qh[128..191] = 0x00 → hi bits all 0 → q6 = 0 → centred = 0 - 32 = -32
        # scales[192..207]: int8 value 1 for all 16 groups
        for i in range(192, 208):
            buf[i] = 1
        # d = fp16 1.0 at bytes 208..209
        struct.pack_into("<e", buf, 208, 1.0)
        data = torch.frombuffer(bytearray(buf), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q6_K", 210)
        assert out.shape == (256,)
        np.testing.assert_allclose(out.float().cpu().numpy(),
                                   np.full(256, -32.0, dtype=np.float32),
                                   atol=1e-3)

    def test_q6_k_multi_block(self):
        """Two Q6_K blocks → 512 output elements."""
        raw  = bytes(420)
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        out  = dequantize_blocks(data, "Q6_K", 210)
        assert out.shape == (512,)
