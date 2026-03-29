"""
oneGPU — a low-level GPU inference engine.
"""

__version__ = "0.3.0"

# ── Core API ─────────────────────────────────────────
from .device import OneGPUDevice
from .tensor import OneGPUTensor

# ── Ops ──────────────────────────────────────────────
from .ops import (
    add, mul, sub,
    matmul,
    layernorm,
    relu, gelu, sigmoid, softmax,
    sum, mean,
    transpose,
)

# ── Handle utilities ─────────────────────────────────
from .utils.handle import encode_handle, decode_handle, handle_device, handle_valid

# ── Neural network primitives (Phase 3) ──────────────
from . import nn
from .engine import LlamaEngine

# ── Phase 3 infrastructure (importable, not in public API yet) ──
from .topology import Topology, LinkType
from .comms import CommLayer, TransferPlan, TransferMethod, DataType, ReduceOp
from .unified_allocator import UnifiedAllocator

__all__ = [
    # Core
    "OneGPUDevice",
    "OneGPUTensor",
    # Ops
    "add", "mul", "sub",
    "matmul",
    "layernorm",
    "relu", "gelu", "sigmoid", "softmax",
    "sum", "mean",
    "transpose",
    # Handle utilities
    "encode_handle",
    "decode_handle",
    "handle_device",
    "handle_valid",
    # nn primitives
    "nn",
    # Engine
    "LlamaEngine",
    # Phase 4 infrastructure (available but not yet stable)
    "Topology",
    "LinkType",
    "CommLayer",
    "TransferPlan",
    "TransferMethod",
    "DataType",
    "ReduceOp",
    "UnifiedAllocator",
]
