"""
Handle encoding/decoding utilities.

Pure-Python fallback that mirrors the C++ implementation in handle.h.
When the C++ extension is available, prefer onegpu_cpp.encode_handle etc.
for hot-path usage.
"""

HANDLE_VERSION = 0x01

def encode_handle(device_id: int, pool_id: int, allocation_id: int) -> int:
    return ((HANDLE_VERSION << 56)
            | (device_id << 48)
            | (pool_id << 40)
            | (allocation_id & 0xFFFFFFFFFF))

def decode_handle(handle: int) -> dict:
    return {
        "version":       (handle >> 56) & 0xFF,
        "device_id":     (handle >> 48) & 0xFF,
        "pool_id":       (handle >> 40) & 0xFF,
        "allocation_id": handle & 0xFFFFFFFFFF,
    }

def handle_device(handle: int) -> int:
    return (handle >> 48) & 0xFF

def handle_valid(handle: int) -> bool:
    return ((handle >> 56) & 0xFF) == HANDLE_VERSION
