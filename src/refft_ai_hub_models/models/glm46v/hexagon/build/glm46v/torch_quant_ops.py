# Copyright 2026 REFFT authors.
"""PyTorch operators equivalent to refft-quantize AIMET PCQ W4/W8 packing.

Weight-only path used by GLM-4.6V-Flash export (same packing as SmolVLM):

* **ufixed4x2** — two 4-bit codes per byte, per-channel scale, zp=8 (typical)
* **ufixed8** — uint8 codes, per-channel or scalar scale, zp=128 (typical)
* **dense** — stored as float/half, no dequant

These match ``refft_quantize.backends.packing`` / ``eval_metrics.dequantize_*``
so loading export + dequant here is byte-compatible with the quant tool.

Example::

    w = dequantize_param(packed_u8, encoding, scale_tensor)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def dequantize_ufixed4x2_per_channel(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zero_point: int = 8,
    out_cols: int | None = None,
) -> torch.Tensor:
    """Inverse of AIMET-style nibble pack (K multiple of 256).

    Layout mirrors refft_quantize pack: reshape [N, K/256, 4, 32], low/high
    nibbles → q in [0,15], then (q - zp) * scale[N,1].
    """
    if packed.ndim != 2:
        raise ValueError(f"ufixed4x2 packed must be rank-2, got {tuple(packed.shape)}")
    rows, packed_cols = int(packed.shape[0]), int(packed.shape[1])
    cols = int(out_cols) if out_cols is not None else packed_cols * 2
    if cols % 256 != 0:
        raise ValueError(f"cols must be multiple of 256, got {cols}")
    if packed_cols * 2 < cols:
        raise ValueError(f"packed width {packed_cols} too small for out_cols={cols}")
    p = packed.to(torch.uint8).reshape(rows, cols // 256, 4, 32)
    low = p & 0x0F
    high = (p >> 4) & 0x0F
    q = torch.cat([low, high], dim=2).reshape(rows, cols).to(torch.float32)
    sc = scales.to(torch.float32).reshape(-1)
    if sc.numel() != rows:
        raise ValueError(f"scale length {sc.numel()} != rows {rows}")
    return (q - float(zero_point)) * sc[:, None]


def dequantize_ufixed8(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zero_point: int = 128,
) -> torch.Tensor:
    """Per-tensor or per-channel (dim0) u8 dequant: (q - zp) * scale."""
    q = packed.to(torch.float32)
    sc = scales.to(torch.float32)
    if sc.numel() == 1:
        return (q - float(zero_point)) * float(sc.item())
    # broadcast on leading dim
    view = sc.view(-1, *([1] * (q.ndim - 1)))
    if view.shape[0] != q.shape[0]:
        raise ValueError(
            f"ufixed8 scale leading {view.shape[0]} != q.shape[0] {q.shape[0]}"
        )
    return (q - float(zero_point)) * view


def dequantize_from_encoding(
    packed: torch.Tensor,
    encoding: Mapping[str, Any],
    scale_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialize float32 weight from one param_encodings entry + packed tensor."""
    kind = str(encoding.get("quant_dtype", "dense"))
    if kind == "dense":
        return packed.to(torch.float32)

    if scale_tensor is None:
        if encoding.get("scale_channel") is not None:
            scale_tensor = torch.tensor(encoding["scale_channel"], dtype=torch.float32)
        elif encoding.get("scale") is not None:
            scale_tensor = torch.tensor([float(encoding["scale"])], dtype=torch.float32)
        else:
            raise ValueError(f"{encoding.get('name', '?')}: missing scale for {kind}")

    zp = int(encoding.get("zero_point", 0))
    if kind == "ufixed4x2":
        if encoding.get("scale_granularity") == "block":
            raise NotImplementedError(
                f"{encoding.get('name')}: LPBQ block dequant not in torch_cli"
            )
        out_cols = None
        shape = encoding.get("shape")
        if shape is not None and len(shape) == 2:
            out_cols = int(shape[1])
        return dequantize_ufixed4x2_per_channel(
            packed, scale_tensor, zero_point=zp, out_cols=out_cols
        )
    if kind == "ufixed8":
        return dequantize_ufixed8(packed, scale_tensor, zero_point=zp)
    raise ValueError(f"unsupported quant_dtype: {kind}")


def quantize_ufixed8_per_channel(
    weight: torch.Tensor,
    zero_point: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference re-quant for integrity: absmax / 127 → u8 codes + scales."""
    w = weight.to(torch.float32)
    if w.ndim < 1:
        raise ValueError("weight rank")
    # per-row for rank-2, else per leading
    flat = w.reshape(w.shape[0], -1)
    amax = flat.abs().amax(dim=1).clamp_min(1e-8)
    scale = amax / 127.0
    q = torch.clamp(torch.round(flat / scale[:, None]) + zero_point, 0, 255).to(
        torch.uint8
    )
    return q.reshape(w.shape), scale


class QuantWeightLoader:
    """Load safetensors export + metadata; dequant each param on demand.

    Does not depend on refft_quantize install if ``safetensors`` is available.
    """

    def __init__(self, quant_dir: str) -> None:
        import json
        from pathlib import Path

        self.root = Path(quant_dir)
        meta_path = self.root / "refft_quantization_metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.encodings: dict[str, dict[str, Any]] = dict(
            meta.get("param_encodings", {})
        )
        self.meta = meta
        st = self.root / "model.safetensors"
        if not st.is_file():
            raise FileNotFoundError(st)
        try:
            from safetensors import safe_open  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "torch_cli requires safetensors: pip install safetensors"
            ) from exc
        self._safe_open = safe_open
        self._st_path = str(st)
        self._handle = safe_open(self._st_path, framework="pt", device="cpu")

    def close(self) -> None:
        # safe_open has no explicit close in all versions; drop ref
        self._handle = None

    def has(self, name: str) -> bool:
        return name in self._handle.keys()  # type: ignore[union-attr]

    def raw(self, name: str) -> torch.Tensor:
        return self._handle.get_tensor(name)  # type: ignore[union-attr]

    def dequant(self, name: str) -> torch.Tensor:
        if name not in self.encodings:
            # sidecar only (e.g. *.scale) or missing → raw float if present
            t = self.raw(name)
            return t.to(torch.float32)
        enc = self.encodings[name]
        packed = self.raw(name)
        scale_t = None
        scale_name = f"{name}.scale"
        if self.has(scale_name):
            scale_t = self.raw(scale_name)
        return dequantize_from_encoding(packed, enc, scale_t)

    def iter_encoded_names(self):
        return self.encodings.keys()
