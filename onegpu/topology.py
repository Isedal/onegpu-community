"""
Python-side Topology wrapper.

Uses the C++ Topology via pybind11 when available, otherwise provides a
pure-Python fallback that probes topology via PyTorch's CUDA APIs.
"""
from __future__ import annotations
from enum import Enum
from typing import List, Optional
from dataclasses import dataclass

import torch


class LinkType(Enum):
    SAME_DEVICE = "SAME_DEVICE"
    NVLINK = "NVLINK"
    PCIE = "PCIE"
    QPI_OR_SOCKET = "QPI_OR_SOCKET"
    UNREACHABLE = "UNREACHABLE"


@dataclass
class TopologyLink:
    src_device: int
    dst_device: int
    type: LinkType
    bandwidth_gbps: float
    latency_us: float


# Estimated bandwidth/latency per link type
_BW_ESTIMATES = {
    LinkType.SAME_DEVICE: 900.0,
    LinkType.NVLINK: 300.0,
    LinkType.PCIE: 25.0,
    LinkType.QPI_OR_SOCKET: 10.0,
    LinkType.UNREACHABLE: 0.0,
}

_LATENCY_ESTIMATES = {
    LinkType.SAME_DEVICE: 0.0,
    LinkType.NVLINK: 1.0,
    LinkType.PCIE: 5.0,
    LinkType.QPI_OR_SOCKET: 15.0,
    LinkType.UNREACHABLE: 1e9,
}


class Topology:
    """
    Probes GPU interconnect topology and exposes query methods.

    On construction, queries CUDA for peer access capabilities and
    classifies each GPU pair's link type. Provides ranked neighbor
    lists and capacity-aware nearest-device lookup.
    """

    def __init__(self, device_ids: List[int]):
        if not device_ids:
            raise ValueError("device_ids must not be empty")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        n_gpus = torch.cuda.device_count()
        for did in device_ids:
            if did < 0 or did >= n_gpus:
                raise ValueError(
                    f"Invalid device_id {did}: system has {n_gpus} GPU(s)"
                )

        self._device_ids = list(device_ids)
        self._n = len(device_ids)
        self._id_to_idx = {did: i for i, did in enumerate(device_ids)}

        # NxN link matrix (flattened)
        self._matrix: List[TopologyLink] = []
        self._probe_links()

    def _probe_links(self) -> None:
        """Probe all GPU pairs and classify their interconnect."""
        for si, src in enumerate(self._device_ids):
            for di, dst in enumerate(self._device_ids):
                if src == dst:
                    link_type = LinkType.SAME_DEVICE
                else:
                    can_access = torch.cuda.can_device_access_peer(src, dst)
                    if can_access:
                        # PyTorch doesn't expose P2P perf rank directly.
                        # Default to PCIE; if the C++ backend is available,
                        # it will do finer NVLink detection.
                        link_type = LinkType.PCIE
                    else:
                        link_type = LinkType.QPI_OR_SOCKET

                self._matrix.append(TopologyLink(
                    src_device=src,
                    dst_device=dst,
                    type=link_type,
                    bandwidth_gbps=_BW_ESTIMATES[link_type],
                    latency_us=_LATENCY_ESTIMATES[link_type],
                ))

    def _idx(self, device_id: int) -> int:
        if device_id not in self._id_to_idx:
            raise ValueError(f"Unknown device_id: {device_id}")
        return self._id_to_idx[device_id]

    def link_type(self, src: int, dst: int) -> LinkType:
        return self._matrix[self._idx(src) * self._n + self._idx(dst)].type

    def bandwidth(self, src: int, dst: int) -> float:
        return self._matrix[self._idx(src) * self._n + self._idx(dst)].bandwidth_gbps

    def latency(self, src: int, dst: int) -> float:
        return self._matrix[self._idx(src) * self._n + self._idx(dst)].latency_us

    def has_peer_access(self, src: int, dst: int) -> bool:
        lt = self.link_type(src, dst)
        return lt in (LinkType.SAME_DEVICE, LinkType.NVLINK, LinkType.PCIE)

    def get_link(self, src: int, dst: int) -> TopologyLink:
        return self._matrix[self._idx(src) * self._n + self._idx(dst)]

    def device_ids(self) -> List[int]:
        return list(self._device_ids)

    def device_count(self) -> int:
        return self._n

    def neighbors_ranked(self, src: int) -> List[int]:
        """Return device IDs sorted by bandwidth from src (best first, excludes src)."""
        si = self._idx(src)
        neighbors = []
        for di in range(self._n):
            if di == si:
                continue
            link = self._matrix[si * self._n + di]
            if link.type != LinkType.UNREACHABLE:
                neighbors.append((link.bandwidth_gbps, self._device_ids[di]))
        neighbors.sort(key=lambda x: x[0], reverse=True)
        return [did for _, did in neighbors]

    def nearest_with_capacity(self, src: int, min_free_bytes: int,
                               free_bytes_per_device: List[int]) -> int:
        """
        Find nearest reachable device from src with sufficient free memory.
        free_bytes_per_device is indexed by internal index (same order as device_ids).
        Returns device_id or -1 if none found.
        """
        ranked = self.neighbors_ranked(src)
        for dev in ranked:
            idx = self._idx(dev)
            if idx < len(free_bytes_per_device) and free_bytes_per_device[idx] >= min_free_bytes:
                return dev
        return -1

    def print_matrix(self) -> str:
        """Return a printable NxN topology matrix."""
        type_abbrev = {
            LinkType.SAME_DEVICE: "SELF",
            LinkType.NVLINK: "NVLK",
            LinkType.PCIE: "PCIE",
            LinkType.QPI_OR_SOCKET: "QPI ",
            LinkType.UNREACHABLE: "----",
        }

        lines = []
        header = f"{'':>8}" + "".join(f"{'GPU' + str(d):>8}" for d in self._device_ids)
        lines.append(header)

        for si, src in enumerate(self._device_ids):
            row = f"{'GPU' + str(src):>8}"
            for di in range(self._n):
                link = self._matrix[si * self._n + di]
                row += f"{type_abbrev[link.type]:>8}"
            lines.append(row)

        lines.append("")
        lines.append("Bandwidth (GB/s):")
        lines.append(header)
        for si, src in enumerate(self._device_ids):
            row = f"{'GPU' + str(src):>8}"
            for di in range(self._n):
                link = self._matrix[si * self._n + di]
                row += f"{link.bandwidth_gbps:>8.0f}"
            lines.append(row)

        return "\n".join(lines)
