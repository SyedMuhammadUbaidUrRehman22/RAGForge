"""The stored vector format: little-endian IEEE 754 float32, with a SHA-256 per vector."""

import hashlib
import math
import struct
from collections.abc import Sequence

FLOAT32_MAX = 3.4028234663852886e38


def pack(vector: Sequence[float]) -> bytes:
    """Encode a vector as little-endian float32. Values must be finite float32 values."""

    return struct.pack(f"<{len(vector)}f", *vector)


def unpack(data: bytes) -> list[float]:
    if len(data) % 4:
        raise ValueError("vector bytes must be a whole number of float32 values")
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def norm(vector: Sequence[float]) -> float:
    return math.sqrt(math.fsum(value * value for value in vector))
