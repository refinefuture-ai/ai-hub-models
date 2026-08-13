# Copyright 2026 REFFT authors.
"""ResidualBuilder — HF residual ``hidden = hidden + sublayer(hidden)``."""

from __future__ import annotations

from refft.visa import MemRef

from lfm2_5_8b_a1b.builders.base import BuilderBase
from refft.hexagon.ops import emit_residual_add


class ResidualBuilder(BuilderBase):
    """In-place or out-of-place f16 residual add."""

    def build(
        self,
        y: MemRef,
        a: MemRef,
        b_src: MemRef,
        *,
        width: int,
    ) -> None:
        """``y = a + b_src`` over ``width`` f16 elements."""
        emit_residual_add(self.b, y, a, b_src, int(width))

    __call__ = build
