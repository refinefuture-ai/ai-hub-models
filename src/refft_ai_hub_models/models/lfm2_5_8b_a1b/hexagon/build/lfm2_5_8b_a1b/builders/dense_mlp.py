# Copyright 2026 REFFT authors.
"""DenseMLPBuilder — HF dense SwiGLU FFN (single + dual intermediate TP)."""

from __future__ import annotations

from refft.visa import CollReduceOp, DType, MemRef

from lfm2_5_8b_a1b.builders.base import BuilderBase

WMap = dict[str, tuple[int, int, int]]


def _w(m: WMap, name: str) -> tuple[int, int]:
    page, off, _ = m[name]
    return int(page), int(off)


class DenseMLPBuilder(BuilderBase):
    """Dense feed-forward SwiGLU + residual (optional F16 AllReduce on down)."""

    def __init__(self, ops) -> None:
        super().__init__(ops.b)
        self._ops = ops

    def build(
        self,
        resid: MemRef,
        nrm: MemRef,
        wm: WMap,
        *,
        hidden: int,
        Hp: int,
        Ip: int,
        tmp: MemRef,
        mix: MemRef,
        ah: MemRef,
        device_world: int = 1,
        apply_tp_reduce: bool = True,
        out_partial: MemRef | None = None,
    ) -> None:
        ops = self._ops
        b = self.b
        p1, o1 = _w(wm, "feed_forward.w1.weight")
        p3, o3 = _w(wm, "feed_forward.w3.weight")
        p2, o2 = _w(wm, "feed_forward.w2.weight")
        ops.quant(ah, nrm, rows=1, width=Hp)
        gate = tmp.resized(Ip * 2)
        up = mix.resized(Ip * 2)
        ops.linear(gate, ah, n=Ip, k=Hp, page=p1, off=o1)
        ops.linear(up, ah, n=Ip, k=Hp, page=p3, off=o3)
        mid = tmp.resized(Ip * 2)
        ops.silu_mul(mid, gate, up, rows=1, width=Ip)
        ops.quant(ah, mid, rows=1, width=Ip)
        down = mix.resized(Hp * 2)
        ops.linear(down, ah, n=Hp, k=Ip, page=p2, off=o2)
        world = max(1, int(device_world))
        H = int(hidden)
        if world > 1 and apply_tp_reduce:
            b.device_collective_all_reduce(
                down.resized(H * 2),
                down.resized(H * 2),
                H * 2,
                DType.F16,
                CollReduceOp.SUM,
            )
            ops.residual(resid, resid, down, width=H)
        elif world > 1 and not apply_tp_reduce:
            if out_partial is None:
                raise ValueError(
                    "DenseMLPBuilder: apply_tp_reduce=False needs out_partial"
                )
            b.memcpy(out_partial.resized(H * 2), down.resized(H * 2))
        else:
            ops.residual(resid, resid, down, width=H)

    __call__ = build
