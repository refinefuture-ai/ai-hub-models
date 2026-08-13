# Copyright 2026 REFFT authors.
"""SiluMulBuilder — HF SwiGLU mid: ``silu(gate) * up``."""

from __future__ import annotations

from refft.visa import MemRef

from lfm2_5_8b_a1b.builders.base import BuilderBase
from refft.hexagon.ops import emit_silu_mul_f16


class SiluMulBuilder(BuilderBase):
    """Elementwise SiLU(gate) * up in f16."""

    def build(
        self,
        out: MemRef,
        gate: MemRef,
        up: MemRef,
        *,
        rows: int,
        width: int,
    ) -> None:
        emit_silu_mul_f16(self.b, out, gate, up, int(rows), int(width))

    __call__ = build
