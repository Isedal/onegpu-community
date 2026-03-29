"""
Phase 3 — Block 1: transformer primitive tests.

Covers RMSNorm, RotaryEmbedding, Linear, Embedding.

Each primitive is tested for:
  - Correct output values vs PyTorch reference
  - Output shape
  - Output dtype preservation (fp32, fp16, bf16)
  - Output is a OneGPUTensor owned by the device allocator
  - Error cases (wrong shape, wrong type)
"""
import pytest
import torch
import torch.nn.functional as F

from onegpu import OneGPUDevice, OneGPUTensor
from onegpu.nn import RMSNorm, RotaryEmbedding, Linear, Embedding


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset():
    OneGPUDevice.reset_all()
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    return OneGPUDevice.get(0)


def _close(a: torch.Tensor, b: torch.Tensor, atol=1e-3, rtol=1e-3) -> bool:
    return torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)


# ── RMSNorm ───────────────────────────────────────────────────────────────────

class TestRMSNorm:
    def test_output_shape(self, dev):
        w = dev.tensor([1.0] * 16)
        norm = RMSNorm(w)
        x = dev.tensor([[0.1 * i for i in range(16)]])
        out = norm(x)
        assert out.shape == (1, 16)

    def test_output_is_onegpu_tensor(self, dev):
        w = dev.tensor([1.0] * 8)
        norm = RMSNorm(w)
        x = dev.tensor([[float(i) for i in range(8)]])
        out = norm(x)
        assert isinstance(out, OneGPUTensor)
        assert dev.allocator.owns_handle(out.handle)

    def test_correctness_fp32(self, dev):
        dim = 32
        torch.manual_seed(0)
        w_data = torch.ones(dim)
        x_data = torch.randn(4, dim)

        w = dev.tensor(w_data.tolist())
        x = dev.tensor(x_data.tolist())
        out = RMSNorm(w)(x)

        ref = F.rms_norm(x_data, (dim,), w_data, eps=1e-5)
        assert _close(out.cpu(), ref)

    def test_weight_scaling(self, dev):
        dim = 8
        torch.manual_seed(1)
        w_data = torch.randn(dim)
        x_data = torch.randn(3, dim)

        w = dev.tensor(w_data.tolist())
        x = dev.tensor(x_data.tolist())
        out = RMSNorm(w)(x)

        ref = F.rms_norm(x_data, (dim,), w_data, eps=1e-5)
        assert _close(out.cpu(), ref)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        dim = 16
        w = dev.tensor([1.0] * dim, dtype=dtype)
        x = dev.tensor([[float(i) for i in range(dim)]], dtype=dtype)
        out = RMSNorm(w)(x)
        assert out.dtype == dtype

    def test_3d_input(self, dev):
        # (batch, seq_len, dim)
        dim = 8
        w = dev.tensor([1.0] * dim)
        x = dev.tensor([[[float(i) for i in range(dim)]] * 4] * 2)
        out = RMSNorm(w)(x)
        assert out.shape == (2, 4, dim)

    def test_wrong_dim_raises(self, dev):
        w = dev.tensor([1.0] * 8)
        x = dev.tensor([[1.0] * 16])
        with pytest.raises(ValueError):
            RMSNorm(w)(x)

    def test_non_1d_weight_raises(self, dev):
        w = dev.tensor([[1.0, 1.0], [1.0, 1.0]])
        with pytest.raises(ValueError):
            RMSNorm(w)

    def test_type_error(self, dev):
        w = dev.tensor([1.0] * 4)
        with pytest.raises(TypeError):
            RMSNorm(w)(42)


# ── RotaryEmbedding ───────────────────────────────────────────────────────────

class TestRotaryEmbedding:
    def test_table_shapes(self, dev):
        rope = RotaryEmbedding(dim=64, max_seq_len=128, device=dev)
        assert rope.cos.shape == (128, 64)
        assert rope.sin.shape == (128, 64)

    def test_cos_sin_are_onegpu_tensors(self, dev):
        rope = RotaryEmbedding(dim=32, max_seq_len=64, device=dev)
        assert isinstance(rope.cos, OneGPUTensor)
        assert isinstance(rope.sin, OneGPUTensor)

    def test_apply_output_shape(self, dev):
        head_dim = 64
        seq_len = 16
        rope = RotaryEmbedding(dim=head_dim, max_seq_len=512, device=dev)
        q = dev.empty((2, 8, seq_len, head_dim))
        k = dev.empty((2, 8, seq_len, head_dim))
        q_rot, k_rot = rope.apply(q, k, start_pos=0)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_apply_returns_onegpu_tensors(self, dev):
        rope = RotaryEmbedding(dim=32, max_seq_len=64, device=dev)
        q = dev.empty((1, 4, 8, 32))
        k = dev.empty((1, 4, 8, 32))
        q_rot, k_rot = rope.apply(q, k)
        assert isinstance(q_rot, OneGPUTensor)
        assert isinstance(k_rot, OneGPUTensor)
        assert dev.allocator.owns_handle(q_rot.handle)
        assert dev.allocator.owns_handle(k_rot.handle)

    def test_apply_does_not_modify_originals(self, dev):
        rope = RotaryEmbedding(dim=16, max_seq_len=32, device=dev)
        q_data = torch.randn(1, 2, 4, 16)
        q = dev.tensor(q_data.tolist())
        k = dev.tensor(q_data.tolist())
        _ = rope.apply(q, k)
        # Original handles unchanged
        assert torch.allclose(q.cpu().float(), q_data, atol=1e-4)

    def test_apply_correctness_fp32(self, dev):
        """RoPE at position 0: cos[0]=1, sin[0]=0 → output should equal input."""
        head_dim = 8
        rope = RotaryEmbedding(dim=head_dim, max_seq_len=16, device=dev, theta=10000.0)
        # At pos 0, freqs*0 = 0, cos(0)=1, sin(0)=0 → x_rot = x * 1 + rot_half(x) * 0 = x
        q_data = torch.ones(1, 1, 1, head_dim)
        q = dev.tensor(q_data.tolist())
        k = dev.tensor(q_data.tolist())
        q_rot, _ = rope.apply(q, k, start_pos=0)
        assert _close(q_rot.cpu(), q_data)

    def test_apply_start_pos(self, dev):
        rope = RotaryEmbedding(dim=32, max_seq_len=128, device=dev)
        q = dev.empty((1, 4, 1, 32))
        k = dev.empty((1, 4, 1, 32))
        # Should not raise
        q_rot, k_rot = rope.apply(q, k, start_pos=64)
        assert q_rot.shape == q.shape

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_apply_dtype_preserved(self, dev, dtype):
        rope = RotaryEmbedding(dim=32, max_seq_len=64, device=dev)
        q = dev.empty((1, 4, 8, 32), dtype=dtype)
        k = dev.empty((1, 4, 8, 32), dtype=dtype)
        q_rot, k_rot = rope.apply(q, k)
        assert q_rot.dtype == dtype
        assert k_rot.dtype == dtype

    def test_out_of_bounds_raises(self, dev):
        rope = RotaryEmbedding(dim=16, max_seq_len=32, device=dev)
        q = dev.empty((1, 1, 10, 16))
        k = dev.empty((1, 1, 10, 16))
        with pytest.raises(ValueError):
            rope.apply(q, k, start_pos=25)  # 25 + 10 > 32

    def test_odd_dim_raises(self):
        dev = OneGPUDevice.get(0)
        with pytest.raises(ValueError):
            RotaryEmbedding(dim=7, max_seq_len=32, device=dev)

    def test_repr(self, dev):
        rope = RotaryEmbedding(dim=64, max_seq_len=512, device=dev)
        r = repr(rope)
        assert "64" in r and "512" in r


# ── Linear ────────────────────────────────────────────────────────────────────

class TestLinear:
    def test_output_shape_2d(self, dev):
        # (batch, in) → (batch, out)
        w = dev.tensor([[float(i) for i in range(8)]] * 4)  # (4, 8)
        lin = Linear(w)
        x = dev.tensor([[1.0] * 8] * 3)  # (3, 8)
        out = lin(x)
        assert out.shape == (3, 4)

    def test_output_shape_3d(self, dev):
        # (batch, seq, in) → (batch, seq, out)
        w_data = torch.randn(16, 32)
        w = dev.tensor(w_data.tolist())
        lin = Linear(w)
        x_data = torch.randn(2, 10, 32)
        x = dev.tensor(x_data.tolist())
        out = lin(x)
        assert out.shape == (2, 10, 16)

    def test_correctness_no_bias(self, dev):
        torch.manual_seed(42)
        w_data = torch.randn(4, 8)
        x_data = torch.randn(3, 8)

        w = dev.tensor(w_data.tolist())
        x = dev.tensor(x_data.tolist())
        out = Linear(w)(x)

        ref = F.linear(x_data, w_data)  # (3, 4)
        assert _close(out.cpu(), ref)

    def test_correctness_with_bias(self, dev):
        torch.manual_seed(7)
        w_data = torch.randn(4, 8)
        b_data = torch.randn(4)
        x_data = torch.randn(3, 8)

        w = dev.tensor(w_data.tolist())
        b = dev.tensor(b_data.tolist())
        x = dev.tensor(x_data.tolist())
        out = Linear(w, b)(x)

        ref = F.linear(x_data, w_data, b_data)
        assert _close(out.cpu(), ref)

    def test_output_is_onegpu_tensor(self, dev):
        w = dev.tensor([[1.0, 0.0], [0.0, 1.0]])
        x = dev.tensor([[3.0, 4.0]])
        out = Linear(w)(x)
        assert isinstance(out, OneGPUTensor)
        assert dev.allocator.owns_handle(out.handle)

    def test_in_out_features(self, dev):
        w = dev.tensor([[float(i) for i in range(8)]] * 4)  # (4, 8)
        lin = Linear(w)
        assert lin.in_features == 8
        assert lin.out_features == 4

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        w = dev.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)
        x = dev.tensor([[1.0, 2.0]], dtype=dtype)
        out = Linear(w)(x)
        assert out.dtype == dtype

    def test_non_2d_weight_raises(self, dev):
        w = dev.tensor([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            Linear(w)

    def test_bias_shape_mismatch_raises(self, dev):
        w = dev.tensor([[1.0, 0.0], [0.0, 1.0]])  # (2, 2)
        b = dev.tensor([1.0, 2.0, 3.0])             # (3,) — wrong
        with pytest.raises(ValueError):
            Linear(w, b)

    def test_input_dim_mismatch_raises(self, dev):
        w = dev.tensor([[1.0, 0.0], [0.0, 1.0]])  # (2, 2)
        x = dev.tensor([[1.0, 2.0, 3.0]])          # (1, 3) — wrong
        with pytest.raises(ValueError):
            Linear(w)(x)

    def test_type_error(self, dev):
        w = dev.tensor([[1.0, 0.0], [0.0, 1.0]])
        with pytest.raises(TypeError):
            Linear(w)("not a tensor")

    def test_repr(self, dev):
        w = dev.tensor([[1.0, 0.0], [0.0, 1.0]])
        r = repr(Linear(w))
        assert "in_features=2" in r and "out_features=2" in r

    def test_identity_matrix(self, dev):
        # Identity weight: output should equal input
        eye = torch.eye(4).tolist()
        w = dev.tensor(eye)
        x_data = torch.randn(3, 4)
        x = dev.tensor(x_data.tolist())
        out = Linear(w)(x)
        assert _close(out.cpu(), x_data)


# ── Embedding ─────────────────────────────────────────────────────────────────

class TestEmbedding:
    def test_output_shape_1d_ids(self, dev):
        w = dev.tensor([[float(i)] * 8 for i in range(16)])  # (16, 8)
        emb = Embedding(w)
        ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        out = emb(ids)
        assert out.shape == (4, 8)

    def test_output_shape_2d_ids(self, dev):
        w = dev.tensor([[float(i)] * 8 for i in range(32)])  # (32, 8)
        emb = Embedding(w)
        ids = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
        out = emb(ids)
        assert out.shape == (2, 3, 8)

    def test_correctness(self, dev):
        torch.manual_seed(0)
        vocab, dim = 64, 16
        w_data = torch.randn(vocab, dim)
        ids = torch.tensor([0, 5, 10, 31, 63], dtype=torch.long)

        w = dev.tensor(w_data.tolist())
        out = Embedding(w)(ids)

        ref = F.embedding(ids, w_data)
        assert _close(out.cpu(), ref)

    def test_output_is_onegpu_tensor(self, dev):
        w = dev.tensor([[float(i)] * 4 for i in range(8)])
        out = Embedding(w)(torch.tensor([0, 1, 2], dtype=torch.long))
        assert isinstance(out, OneGPUTensor)
        assert dev.allocator.owns_handle(out.handle)

    def test_cpu_ids_accepted(self, dev):
        w = dev.tensor([[1.0, 2.0, 3.0, 4.0]] * 8)
        ids = torch.tensor([0, 3, 7], dtype=torch.long)  # CPU tensor
        assert ids.device.type == "cpu"
        out = Embedding(w)(ids)
        assert out.shape == (3, 4)

    def test_cuda_ids_accepted(self, dev):
        w = dev.tensor([[1.0, 2.0]] * 4)
        ids = torch.tensor([0, 1, 2], dtype=torch.long).cuda(0)
        out = Embedding(w)(ids)
        assert out.shape == (3, 2)

    def test_list_ids_accepted(self, dev):
        w = dev.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        out = Embedding(w)([0, 1, 2])
        assert out.shape == (3, 3)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        w = dev.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)
        out = Embedding(w)(torch.tensor([0, 1], dtype=torch.long))
        assert out.dtype == dtype

    def test_vocab_and_embed_dim_properties(self, dev):
        w = dev.tensor([[float(i)] * 16 for i in range(100)])
        emb = Embedding(w)
        assert emb.vocab_size == 100
        assert emb.embed_dim == 16

    def test_non_2d_weight_raises(self, dev):
        w = dev.tensor([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            Embedding(w)

    def test_repr(self, dev):
        w = dev.tensor([[1.0, 0.0]] * 50)
        r = repr(Embedding(w))
        assert "vocab_size=50" in r and "embed_dim=2" in r
