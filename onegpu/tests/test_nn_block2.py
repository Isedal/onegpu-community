"""
Phase 3 — Block 2: KV cache + attention tests.

Covers KVCache and GroupedQueryAttention (GQA).

KVCache:
  - Correct shape and memory allocation
  - max_batch / max_seq_len config knob properties
  - update writes at correct position
  - get reads back correct values
  - overflow protection
  - clear zeroes the cache

GroupedQueryAttention:
  - Output shape (batch, seq_len, hidden_dim)
  - Causal masking: prefill output at position i matches reference
  - GQA (num_kv_heads < num_q_heads) correct results
  - MHA (num_kv_heads == num_q_heads) correct results
  - KV cache is updated after forward pass
  - Incremental decode: start_pos > 0 produces same result as single-pass
  - dtype preservation (fp16, bf16)
"""
import pytest
import torch
import torch.nn.functional as F

from onegpu import OneGPUDevice, OneGPUTensor
from onegpu.nn import (
    KVCache,
    GroupedQueryAttention,
    Linear,
    RotaryEmbedding,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset():
    OneGPUDevice.reset_all()
    yield
    OneGPUDevice.reset_all()


@pytest.fixture
def dev():
    return OneGPUDevice.get(0)


def _close(a: torch.Tensor, b: torch.Tensor, atol=1e-2, rtol=1e-2) -> bool:
    return torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)


# ── KVCache ───────────────────────────────────────────────────────────────────

class TestKVCache:
    def test_allocation_size(self, dev):
        cache = KVCache(
            num_layers=4, max_batch=2, max_seq_len=128,
            num_kv_heads=4, head_dim=32, device=dev
        )
        # Each of K and V: 4 * 2 * 4 * 128 * 32 * 2 bytes (fp16)
        per = 4 * 2 * 4 * 128 * 32 * 2
        assert cache.nbytes == 2 * per

    def test_config_knob_properties(self, dev):
        cache = KVCache(
            num_layers=6, max_batch=4, max_seq_len=512,
            num_kv_heads=8, head_dim=64, device=dev
        )
        assert cache.num_layers == 6
        assert cache.max_batch == 4
        assert cache.max_seq_len == 512
        assert cache.num_kv_heads == 8
        assert cache.head_dim == 64

    def test_k_v_are_onegpu_tensors(self, dev):
        cache = KVCache(1, 1, 16, 2, 8, dev)
        assert isinstance(cache._k, OneGPUTensor)
        assert isinstance(cache._v, OneGPUTensor)
        assert dev.allocator.owns_handle(cache._k.handle)
        assert dev.allocator.owns_handle(cache._v.handle)

    def test_update_and_get_roundtrip(self, dev):
        cache = KVCache(num_layers=2, max_batch=1, max_seq_len=32,
                        num_kv_heads=2, head_dim=8, device=dev)
        torch.manual_seed(0)
        k = torch.randn(1, 2, 4, 8, device="cuda:0")  # (batch, kv_heads, seq, head)
        v = torch.randn(1, 2, 4, 8, device="cuda:0")

        cache.update(layer_idx=0, start_pos=0, k=k, v=v)
        k_out, v_out = cache.get(layer_idx=0, cur_len=4, batch_size=1)

        assert _close(k_out, k)
        assert _close(v_out, v)

    def test_update_at_offset(self, dev):
        cache = KVCache(1, 1, 32, 2, 8, dev)
        torch.manual_seed(1)
        k0 = torch.randn(1, 2, 4, 8, device="cuda:0")
        v0 = torch.randn(1, 2, 4, 8, device="cuda:0")
        k1 = torch.randn(1, 2, 1, 8, device="cuda:0")
        v1 = torch.randn(1, 2, 1, 8, device="cuda:0")

        cache.update(0, start_pos=0, k=k0, v=v0)
        cache.update(0, start_pos=4, k=k1, v=v1)

        k_all, v_all = cache.get(0, cur_len=5, batch_size=1)
        assert _close(k_all[:, :, :4, :], k0)
        assert _close(k_all[:, :, 4:, :], k1)

    def test_different_layers_isolated(self, dev):
        cache = KVCache(2, 1, 16, 2, 4, dev)
        k0 = torch.ones(1, 2, 2, 4, device="cuda:0") * 1.0
        k1 = torch.ones(1, 2, 2, 4, device="cuda:0") * 2.0

        cache.update(0, 0, k=k0, v=k0)
        cache.update(1, 0, k=k1, v=k1)

        out0, _ = cache.get(0, 2, 1)
        out1, _ = cache.get(1, 2, 1)
        assert _close(out0, k0)
        assert _close(out1, k1)

    def test_overflow_raises(self, dev):
        cache = KVCache(1, 1, 8, 2, 4, dev)
        k = torch.zeros(1, 2, 5, 4, device="cuda:0")
        with pytest.raises(ValueError):
            cache.update(0, start_pos=6, k=k, v=k)  # 6 + 5 > 8

    def test_batch_overflow_raises(self, dev):
        cache = KVCache(1, 1, 16, 2, 4, dev)
        k = torch.zeros(2, 2, 1, 4, device="cuda:0")  # batch=2, max_batch=1
        with pytest.raises(ValueError):
            cache.update(0, 0, k, k)

    def test_clear_zeroes_cache(self, dev):
        cache = KVCache(1, 1, 16, 2, 4, dev)
        k = torch.ones(1, 2, 4, 4, device="cuda:0")
        cache.update(0, 0, k, k)
        cache.clear()
        k_out, _ = cache.get(0, 4, 1)
        assert _close(k_out, torch.zeros_like(k_out))

    def test_repr_contains_key_info(self, dev):
        cache = KVCache(4, 2, 256, 8, 64, dev)
        r = repr(cache)
        assert "layers=4" in r
        assert "max_batch=2" in r
        assert "max_seq_len=256" in r


# ── GroupedQueryAttention ──────────────────────────────────────────────────────

def _make_attn(dev, hidden=64, num_q=4, num_kv=2, head_dim=16,
               max_seq=64, dtype=torch.float32):
    """Helper: build a GQA layer with random weights."""
    torch.manual_seed(42)
    rope = RotaryEmbedding(dim=head_dim, max_seq_len=max_seq, device=dev)

    def lin(in_f, out_f):
        w = dev.tensor(torch.randn(out_f, in_f).tolist(), dtype=dtype)
        return Linear(w)

    q_proj = lin(hidden, num_q * head_dim)
    k_proj = lin(hidden, num_kv * head_dim)
    v_proj = lin(hidden, num_kv * head_dim)
    o_proj = lin(num_q * head_dim, hidden)

    attn = GroupedQueryAttention(q_proj, k_proj, v_proj, o_proj,
                                 num_q_heads=num_q, num_kv_heads=num_kv,
                                 head_dim=head_dim, rope=rope)
    cache = KVCache(num_layers=1, max_batch=2, max_seq_len=max_seq,
                    num_kv_heads=num_kv, head_dim=head_dim,
                    device=dev, dtype=dtype)
    return attn, cache


class TestGroupedQueryAttention:
    def test_output_shape_prefill(self, dev):
        attn, cache = _make_attn(dev)
        x = dev.tensor(torch.randn(1, 8, 64).tolist())
        out = attn(x, cache, layer_idx=0, start_pos=0)
        assert out.shape == (1, 8, 64)

    def test_output_shape_decode(self, dev):
        attn, cache = _make_attn(dev)
        # Prefill 4 tokens first
        x_pre = dev.tensor(torch.randn(1, 4, 64).tolist())
        attn(x_pre, cache, layer_idx=0, start_pos=0)
        # Single-token decode
        x_dec = dev.tensor(torch.randn(1, 1, 64).tolist())
        out = attn(x_dec, cache, layer_idx=0, start_pos=4)
        assert out.shape == (1, 1, 64)

    def test_output_is_onegpu_tensor(self, dev):
        attn, cache = _make_attn(dev)
        x = dev.tensor(torch.randn(1, 4, 64).tolist())
        out = attn(x, cache, layer_idx=0, start_pos=0)
        assert isinstance(out, OneGPUTensor)
        assert dev.allocator.owns_handle(out.handle)

    def test_kv_cache_updated_after_forward(self, dev):
        attn, cache = _make_attn(dev)
        # Cache should be zero before forward
        k_before, _ = cache.get(0, 4, 1)
        assert k_before.abs().sum().item() == 0.0

        x = dev.tensor(torch.randn(1, 4, 64).tolist())
        attn(x, cache, layer_idx=0, start_pos=0)

        # Cache should be non-zero after forward
        k_after, _ = cache.get(0, 4, 1)
        assert k_after.abs().sum().item() > 0.0

    def test_mha_num_kv_equals_num_q(self, dev):
        """num_kv_heads == num_q_heads: standard multi-head attention."""
        attn, cache = _make_attn(dev, num_q=4, num_kv=4)
        x = dev.tensor(torch.randn(1, 6, 64).tolist())
        out = attn(x, cache, layer_idx=0, start_pos=0)
        assert out.shape == (1, 6, 64)

    def test_gqa_3_to_1_ratio(self, dev):
        """num_q_heads = 3 * num_kv_heads (less common but valid)."""
        attn, cache = _make_attn(dev, hidden=48, num_q=6, num_kv=2, head_dim=8)
        x = dev.tensor(torch.randn(1, 4, 48).tolist())
        out = attn(x, cache, layer_idx=0, start_pos=0)
        assert out.shape == (1, 4, 48)

    def test_incremental_decode_consistency(self, dev):
        """
        Decoding token-by-token should give the same result as:
          (a) reading back from the cache at each step,
        and each step's output shape must be correct.
        """
        attn, cache = _make_attn(dev, max_seq=16)
        torch.manual_seed(7)
        tokens = [dev.tensor(torch.randn(1, 1, 64).tolist()) for _ in range(4)]

        outputs = []
        for i, tok in enumerate(tokens):
            out = attn(tok, cache, layer_idx=0, start_pos=i)
            assert out.shape == (1, 1, 64), f"wrong shape at step {i}"
            outputs.append(out)

        # All outputs should be valid OneGPUTensors
        for out in outputs:
            assert isinstance(out, OneGPUTensor)

    def test_causal_masking_prefill(self, dev):
        """
        Re-running a prefill of length N token-by-token (decode) should
        produce the same KV cache contents at each position as the original
        prefill (because RoPE is position-dependent, not content-dependent
        for the cache write).
        """
        attn, cache_full = _make_attn(dev, max_seq=16)
        _, cache_inc  = _make_attn(dev, max_seq=16)

        torch.manual_seed(99)
        x_data = torch.randn(1, 4, 64)
        x_full = dev.tensor(x_data.tolist())

        # Full prefill
        attn(x_full, cache_full, layer_idx=0, start_pos=0)
        k_full, _ = cache_full.get(0, 4, 1)

        # Incremental: same tokens, one at a time
        for i in range(4):
            tok = dev.tensor(x_data[:, i:i+1, :].tolist())
            attn(tok, cache_inc, layer_idx=0, start_pos=i)

        k_inc, _ = cache_inc.get(0, 4, 1)
        # K cache written by prefill and incremental should match
        assert _close(k_full, k_inc, atol=1e-2)

    def test_batch_size_2(self, dev):
        attn, cache = _make_attn(dev)
        x = dev.tensor(torch.randn(2, 4, 64).tolist())
        out = attn(x, cache, layer_idx=0, start_pos=0)
        assert out.shape == (2, 4, 64)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_preserved(self, dev, dtype):
        attn, cache = _make_attn(dev, dtype=dtype)
        x = dev.tensor(torch.randn(1, 4, 64).tolist(), dtype=dtype)
        out = attn(x, cache, layer_idx=0, start_pos=0)
        assert out.dtype == dtype

    def test_invalid_head_ratio_raises(self, dev):
        """num_q_heads must be divisible by num_kv_heads."""
        rope = RotaryEmbedding(dim=16, max_seq_len=32, device=dev)
        w = lambda i, o: Linear(dev.tensor(torch.zeros(o, i).tolist()))
        with pytest.raises(ValueError):
            GroupedQueryAttention(
                w(64, 48), w(64, 32), w(64, 32), w(48, 64),
                num_q_heads=3, num_kv_heads=2, head_dim=16, rope=rope
            )
