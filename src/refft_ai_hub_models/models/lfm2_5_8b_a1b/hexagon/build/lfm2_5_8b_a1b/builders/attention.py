# Copyright 2026 REFFT authors.
"""AttentionBuilder — HF Lfm2MoeAttention (GQA + optional head-TP)."""

from __future__ import annotations

from refft.visa import CollReduceOp, DType, MemRef, io_ref, weight_ref

from lfm2_5_8b_a1b.builders.base import BuilderBase
from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.modeling import Layout

WMap = dict[str, tuple[int, int, int]]


def _w(m: WMap, name: str) -> tuple[int, int]:
    page, off, _ = m[name]
    return int(page), int(off)


class AttentionBuilder(BuilderBase):
    """GQA attention M=1 with persistent f16 KV cache (+ optional O AllReduce)."""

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
        rope: MemRef,
        *,
        pos_gpr: int,
        kvoff_gpr: int,
        Hp: int,
        ah: MemRef,
        tmp: MemRef,
        mix: MemRef,
        device_world: int = 1,
        apply_tp_reduce: bool = True,
        out_partial: MemRef | None = None,
    ) -> None:
        ops = self._ops
        b = self.b
        world = max(1, int(device_world))
        H, hd = cfg.hidden, cfg.head_dim
        if world > 1:
            qh = cfg.q_heads // world
            kvh = cfg.kv_heads // world
        else:
            qh, kvh = cfg.q_heads, cfg.kv_heads
        qw, kvw = qh * hd, kvh * hd
        if int(lay.kv_width) != int(kvw):
            raise ValueError(
                f"attn layer {layer}: lay.kv_width={lay.kv_width} != "
                f"local kvw={kvw} (world={world})"
            )
        qwp = ((qw + 31) // 32) * 32
        kvwp = ((kvw + 31) // 32) * 32
        cap = int(lay.kv_capacity)
        row_b = kvw * 2
        k_plane = cap * row_b

        pq, oq = _w(wm, "self_attn.q_proj.weight")
        pk, ok = _w(wm, "self_attn.k_proj.weight")
        pv, ov = _w(wm, "self_attn.v_proj.weight")
        po, oo = _w(wm, "self_attn.out_proj.weight")

        ops.quant(ah, nrm, rows=1, width=Hp)
        q = tmp.resized(qwp * 2)
        k = mix.resized(kvwp * 2)
        v = b.frame.alloc_bytes(kvwp * 2, "v")
        ops.linear(q, ah, n=qwp, k=Hp, page=pq, off=oq)
        ops.linear(k, ah, n=kvwp, k=Hp, page=pk, off=ok)
        ops.linear(v, ah, n=kvwp, k=Hp, page=pv, off=ov)

        gq = b.frame.alloc_bytes(hd * 2, "gq")
        gk = b.frame.alloc_bytes(hd * 2, "gk")
        gqp, gqo = _w(wm, "self_attn.q_layernorm.weight")
        gkp, gko = _w(wm, "self_attn.k_layernorm.weight")
        b.dma_async(26, gq, weight_ref(gqp, gqo, hd * 2))
        b.dma_async(27, gk, weight_ref(gkp, gko, hd * 2))
        b.dma_wait(26)
        b.dma_wait(27)
        ops.rms_norm.heads(q, gq, heads=qh, head_dim=hd)
        ops.rms_norm.heads(k, gk, heads=kvh, head_dim=hd)
        b.rope_fp16(q, q, rope, hd, qh, 1)
        b.rope_fp16(k, k, rope, hd, kvh, 1)

        layer_base = int(lay.kv_layer_offset(layer))
        v_base = layer_base + k_plane
        pack_bytes = 2 * k_plane
        b.memcpy(io_ref(1, layer_base, row_b), k.resized(row_b))
        b.index_last(dst=kvoff_gpr)
        b.memcpy(io_ref(1, v_base, row_b), v.resized(row_b))
        b.index_last(dst=kvoff_gpr)

        ctx = mix.resized(qwp * 2)
        kv_scratch = b.frame.alloc_bytes(pack_bytes, "kv_scratch", align=128)
        b.dma_async(28, kv_scratch, io_ref(1, layer_base, pack_bytes))
        b.dma_wait(28)
        b.sdpa_fp16(
            ctx,
            q.resized(qw * 2),
            kv_scratch,
            1,
            hd,
            qh,
            kvh,
            3,
            base_pos_gpr=pos_gpr,
            causal=True,
        )

        ops.quant(ah, ctx, rows=1, width=qwp)
        out = tmp.resized(Hp * 2)
        ops.linear(out, ah, n=Hp, k=qwp, page=po, off=oo)
        if world > 1 and apply_tp_reduce:
            b.device_collective_all_reduce(
                out.resized(H * 2),
                out.resized(H * 2),
                H * 2,
                DType.F16,
                CollReduceOp.SUM,
            )
            ops.residual(resid, resid, out, width=H)
        elif world > 1 and not apply_tp_reduce:
            if out_partial is None:
                raise ValueError(
                    "AttentionBuilder: apply_tp_reduce=False needs out_partial"
                )
            b.memcpy(out_partial.resized(H * 2), out.resized(H * 2))
        else:
            ops.residual(resid, resid, out, width=H)

    __call__ = build
