# Copyright 2026 REFFT authors.
"""LinearBuilder — HF ``nn.Linear`` / LFM projection weights on VISA.

Production LFM single path: AH U8 act × dual-interleaved WH-I4 via DeepK
dual-ACC (M=1 decode/prefill GEMV). Mirrors weight names::

    self_attn.q_proj / k_proj / v_proj / out_proj
    conv.in_proj / out_proj
    feed_forward.w1 / w2 / w3 / gate

Example::

    lin = LinearBuilder(b)
    lin(out_f16, ah, n=Hp, k=Hp, page=p, off=o)
"""

from __future__ import annotations

from refft.visa import MemRef

from lfm2_5_8b_a1b.builders.base import BuilderBase
from refft.hexagon.ops.linear.hmx_u8i4_deepk import emit_linear_u8i4_deepk_dualacc
from refft.hexagon.ops.linear.layout import ah_act_bytes


class LinearBuilder(BuilderBase):
    """``out = act @ W`` with W already packed WH-I4 on a weight page."""

    def build(
        self,
        out_f16: MemRef,
        ah: MemRef,
        *,
        n: int,
        k: int,
        page: int,
        off: int,
    ) -> None:
        """Emit one GEMV/GEMM: rows=1, cols=``n``, reduce=``k``.

        ``ah`` holds planar U8 AH activation + per-token scales in the layout
        expected by DeepK (see ``ah_act_bytes``).
        """
        need_ah = ah_act_bytes(1, int(k))
        scales = ah.slice(need_ah, 1 * 4)
        emit_linear_u8i4_deepk_dualacc(
            self.b,
            out_f16,
            ah.resized(need_ah),
            scales,
            1,
            int(k),
            int(n),
            int(page),
            int(off),
        )

    __call__ = build
