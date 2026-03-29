"""
Tests for the Topology module.

These tests work on any system with at least 1 CUDA GPU.
Multi-GPU-specific tests are skipped if only 1 GPU is available.
"""
import pytest
import torch

from onegpu.topology import Topology, LinkType


@pytest.fixture
def device_ids():
    """Return list of available CUDA device IDs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    n = torch.cuda.device_count()
    return list(range(n))


@pytest.fixture
def topo(device_ids):
    return Topology(device_ids)


# ── Construction ─────────────────────────────────────

def test_topology_construction(topo, device_ids):
    assert topo.device_count() == len(device_ids)
    assert topo.device_ids() == device_ids


def test_topology_empty_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        Topology([])


def test_topology_invalid_device_raises():
    with pytest.raises((RuntimeError, Exception)):
        # Device 999 doesn't exist — should fail during probe
        Topology([999])


# ── Self links ───────────────────────────────────────

def test_self_link_is_same_device(topo, device_ids):
    for dev in device_ids:
        assert topo.link_type(dev, dev) == LinkType.SAME_DEVICE
        assert topo.bandwidth(dev, dev) > 0
        assert topo.latency(dev, dev) == 0.0
        assert topo.has_peer_access(dev, dev) is True


# ── Link properties ─────────────────────────────────

def test_all_links_have_valid_type(topo, device_ids):
    valid_types = set(LinkType)
    for src in device_ids:
        for dst in device_ids:
            assert topo.link_type(src, dst) in valid_types


def test_bandwidth_non_negative(topo, device_ids):
    for src in device_ids:
        for dst in device_ids:
            assert topo.bandwidth(src, dst) >= 0.0


def test_latency_non_negative(topo, device_ids):
    for src in device_ids:
        for dst in device_ids:
            assert topo.latency(src, dst) >= 0.0


# ── get_link ─────────────────────────────────────────

def test_get_link_returns_correct_struct(topo, device_ids):
    dev = device_ids[0]
    link = topo.get_link(dev, dev)
    assert link.src_device == dev
    assert link.dst_device == dev
    assert link.type == LinkType.SAME_DEVICE


# ── neighbors_ranked ─────────────────────────────────

def test_neighbors_ranked_excludes_self(topo, device_ids):
    for dev in device_ids:
        ranked = topo.neighbors_ranked(dev)
        assert dev not in ranked


def test_neighbors_ranked_contains_other_devices(topo, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    ranked = topo.neighbors_ranked(device_ids[0])
    assert len(ranked) >= 1
    for dev in ranked:
        assert dev in device_ids


def test_neighbors_ranked_sorted_by_bandwidth(topo, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    for src in device_ids:
        ranked = topo.neighbors_ranked(src)
        bws = [topo.bandwidth(src, dst) for dst in ranked]
        assert bws == sorted(bws, reverse=True)


# ── nearest_with_capacity ────────────────────────────

def test_nearest_with_capacity_single_gpu(topo, device_ids):
    if len(device_ids) < 2:
        # With 1 GPU, no neighbors to find
        free = [1024 * 1024 * 1024]
        result = topo.nearest_with_capacity(device_ids[0], 1024, free)
        assert result == -1  # no neighbors
    else:
        # With multiple GPUs, should find a neighbor
        free = [1024 * 1024 * 1024] * len(device_ids)
        result = topo.nearest_with_capacity(device_ids[0], 1024, free)
        assert result != device_ids[0]
        assert result in device_ids


def test_nearest_with_capacity_insufficient(topo, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    # All neighbors have 0 bytes free
    free = [0] * len(device_ids)
    result = topo.nearest_with_capacity(device_ids[0], 1024, free)
    assert result == -1


# ── has_peer_access ──────────────────────────────────

def test_has_peer_access_self(topo, device_ids):
    for dev in device_ids:
        assert topo.has_peer_access(dev, dev) is True


# ── print_matrix ─────────────────────────────────────

def test_print_matrix_returns_string(topo):
    matrix_str = topo.print_matrix()
    assert isinstance(matrix_str, str)
    assert "GPU" in matrix_str
    assert "SELF" in matrix_str
    assert "Bandwidth" in matrix_str


def test_print_matrix_contains_all_devices(topo, device_ids):
    matrix_str = topo.print_matrix()
    for dev in device_ids:
        assert f"GPU{dev}" in matrix_str


# ── Multi-GPU specific ───────────────────────────────

def test_cross_device_link_not_same_device(topo, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    lt = topo.link_type(device_ids[0], device_ids[1])
    assert lt != LinkType.SAME_DEVICE


def test_cross_device_link_is_reachable(topo, device_ids):
    """On a single machine, all GPU pairs should be reachable."""
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    for src in device_ids:
        for dst in device_ids:
            if src != dst:
                assert topo.link_type(src, dst) != LinkType.UNREACHABLE


def test_cross_device_bandwidth_less_than_self(topo, device_ids):
    if len(device_ids) < 2:
        pytest.skip("Need at least 2 GPUs")
    self_bw = topo.bandwidth(device_ids[0], device_ids[0])
    cross_bw = topo.bandwidth(device_ids[0], device_ids[1])
    assert cross_bw < self_bw


# ── Error handling ───────────────────────────────────

def test_unknown_device_raises(topo):
    with pytest.raises((ValueError, Exception)):
        topo.link_type(999, 0)
