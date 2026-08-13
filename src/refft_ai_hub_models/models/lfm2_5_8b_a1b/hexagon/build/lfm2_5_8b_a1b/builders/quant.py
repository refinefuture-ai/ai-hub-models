# Copyright 2026 REFFT authors.
"""QuantBuilder — dynamic U8 AH quant before Linear (HF activation path).

HF LFM keeps bf16 activations; our VISA path quantizes to U8 AH immediately
before each WH-I4 Linear (same contract as qwen3).
"""

from __future__ import annotations

from refft.visa import MemRef

from lfm2_5_8b_a1b.builders.base import BuilderBase
from refft.hexagon.ops import emit_quant_u8_ah


class QuantBuilder(BuilderBase):
    """``dst_ah = quant_u8_ah(src_f16)`` with scales packed after AH bytes."""

    def build(
        self,
        dst: MemRef,
        src: MemRef,
        *,
        rows: int,
        width: int,
    ) -> None:
        emit_quant_u8_ah(self.b, dst, src, int(rows), int(width))

    __call__ = build
