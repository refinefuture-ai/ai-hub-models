# Copyright 2026 REFFT authors.
"""ShortConvBuilder — HF double-gated short convolution (single + dual channel-TP)."""

from __future__ import annotations

from refft.visa import MemRef

from lfm2_5_8b_a1b.builders.base import BuilderBase
from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.modeling import Layout
from lfm2_5_8b_a1b.ops.short_conv import emit_short_conv_mixer

WMap = dict[str, tuple[int, int, int]]


def _w(m: WMap, name: str) -> tuple[int, int]:
    page, off, _ = m[name]
    return int(page), int(off)


class ShortConvBuilder(BuilderBase):
    """Token-mixer: short causal depthwise conv with double gate (+ optional TP)."""

    def __init__(self, ops) -> None:
        super().__init__(ops.b)
        self._ops = ops

    def build(
        self,
        resid: MemRef,
        nrm: MemRef,
        cfg: Lfm25Config,
        lay: Layout,
        layer: int,
        wm: WMap,
        *,
        Hp: int,
        ah: MemRef,
        tmp: MemRef,
        mix: MemRef,
        ring: MemRef,
        ker: MemRef,
        t0: MemRef,
        t1: MemRef,
        t2: MemRef,
        device_world: int = 1,
        apply_tp_reduce: bool = True,
        out_partial: MemRef | None = None,
    ) -> None:
        pin, oin = _w(wm, "conv.in_proj.weight")
        po, oo = _w(wm, "conv.out_proj.weight")
        pt, ot = _w(wm, "conv.conv.weight")
        emit_short_conv_mixer(
            self.b,
            resid,
            nrm,
            H=cfg.hidden,
            Hp=Hp,
            ah=ah,
            tmp=tmp,
            mix=mix,
            ring=ring,
            ker=ker,
            t0=t0,
            t1=t1,
            t2=t2,
            in_page=pin,
            in_off=oin,
            out_page=po,
            out_off=oo,
            ker_page=pt,
            ker_off=ot,
            ring_io_off=lay.conv_ring_offset(layer),
            device_world=int(device_world),
            apply_tp_reduce=bool(apply_tp_reduce),
            out_partial=out_partial,
        )

    __call__ = build
