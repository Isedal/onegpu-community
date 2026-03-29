from .basic import add, mul, sub
from .matmul import matmul
from .layernorm import layernorm
from .activations import relu, gelu, sigmoid, softmax
from .reductions import sum, mean


def transpose(x, dim0: int, dim1: int):
    """Swap dim0 and dim1. Zero-copy view. See OneGPUTensor.transpose."""
    return x.transpose(dim0, dim1)


__all__ = [
    "add", "mul", "sub",
    "matmul",
    "layernorm",
    "relu", "gelu", "sigmoid", "softmax",
    "sum", "mean",
    "transpose",
]
