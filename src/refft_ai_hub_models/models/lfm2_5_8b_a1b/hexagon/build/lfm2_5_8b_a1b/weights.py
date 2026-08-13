# Copyright 2026 REFFT authors.
"""Lazy safetensors reader for the LFM2.5-8B-A1B device export.

The export stores every linear as **planar int8 codes** (dtype ``U8``, centered
zero-point 128) with an F32 per-output-channel ``.scale`` sideband, or as
**Hexagon-packed ufixed4x2** (dtype ``U8`` with half the logical K on disk,
zero-point 8). Norm gammas and the depthwise conv kernel are ``BF16``. The LM
head is tied to ``model.embed_tokens.weight``.

This reader mmaps the file once and returns numpy views without copying, so the
8B checkpoint never fully materializes. Used by the VISA weight packer
(``modeling``) under the same on-disk tensor names.
"""

from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import numpy as np

# safetensors dtype string -> (numpy dtype, element bytes)
_DT = {
    "U8": (np.uint8, 1),
    "I8": (np.int8, 1),
    "F32": (np.float32, 4),
    "F16": (np.float16, 2),
    "BF16": (np.uint16, 2),  # kept as raw u16; convert on demand
    "I32": (np.int32, 4),
    "U16": (np.uint16, 2),
}


def _bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """Widen raw bf16 (uint16) to float32 by left-shifting into the mantissa."""
    return (raw.astype(np.uint32) << 16).view(np.float32)


class SafeTensors:
    """mmap'd safetensors set with typed, zero-copy tensor views."""

    def __init__(self, path: str):
        p = Path(path)
        if p.is_dir():
            p = p / "model.safetensors"
        self.path = str(p)
        self._f = open(self.path, "rb")
        n = struct.unpack("<Q", self._f.read(8))[0]
        self._header: dict[str, dict] = json.loads(self._f.read(n))
        self._header.pop("__metadata__", None)
        self._data_start = 8 + n
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._f.close()

    def has(self, name: str) -> bool:
        return name in self._header

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._header[name]["shape"])

    def dtype(self, name: str) -> str:
        return self._header[name]["dtype"]

    def _raw(self, name: str) -> np.ndarray:
        meta = self._header[name]
        dt, esz = _DT[meta["dtype"]]
        beg, end = meta["data_offsets"]
        buf = memoryview(self._mm)[self._data_start + beg : self._data_start + end]
        arr = np.frombuffer(buf, dtype=dt)
        return arr.reshape(meta["shape"]) if meta["shape"] else arr

    def u8(self, name: str) -> np.ndarray:
        """Raw uint8 codes exactly as stored (planar int8 or packed u4)."""
        return self._raw(name)

    def f32(self, name: str) -> np.ndarray:
        return self._raw(name).astype(np.float32, copy=False)

    def bf16(self, name: str) -> np.ndarray:
        """A BF16 tensor widened to float32."""
        return _bf16_to_f32(self._raw(name))
