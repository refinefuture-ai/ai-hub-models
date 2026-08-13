# Copyright 2026 REFFT authors.
"""LFM2.5 VISA program builders (token-serial M=1 path).

Each part program processes a contiguous layer range: DMA residual in from IO,
run mixer+FFN for each layer, DMA residual out. The last part also runs
embedding_norm + tied lm_head argmax and writes the next-token u32 to IO.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from refft.hexagon.ops.lm_head import emit_lm_head_argmax
from refft.visa import CollReduceOp, DType, VZipOp, io_ref, weight_ref

from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.modeling import Layout
from lfm2_5_8b_a1b.pack import expert_bank_bytes
from refft import visa

# Weight map: name -> (page_index, offset, nbytes)
WMap = dict[str, tuple[int, int, int]]


def _w(m: WMap, name: str) -> tuple[int, int]:
    page, off, _ = m[name]
    return page, off


def build_part_program(
    lay: Layout,
    cfg: Lfm25Config,
    first: int,
    last: int,
    layer_maps: Sequence[WMap],
    *,
    is_first_part: bool,
    is_last_part: bool,
    lm_meta: dict[str, int] | None = None,
    kv_tile: int = 128,
    device_world: int = 1,
) -> bytes:
    """Build one paged-part image for a single-token forward over [first, last].

    ``device_world``: multi-HTP TP world (1 = single HTP). Dense FFN uses
    column/row local shards + DeviceCollectiveAllReduce when world>1.
    Attn/MoE monomorphs unchanged (Phase 1: weights replicated on AP).
    """
    H = cfg.hidden
    hd = cfg.head_dim
    _qh, _kvh = cfg.q_heads, cfg.kv_heads
    world = max(1, int(device_world))
    b = visa.ProgramBuilder(8 << 20)

    resid = b.frame.alloc_bytes(H * 2, "resid")
    # IO layout (decode window): hidden | pos u32 | rope | norms | conv_hist...
    b.dma_async(10, resid, io_ref(0, lay.dc_hidden, H * 2))
    b.dma_wait(10)

    # position for RoPE (absolute)
    pos_tmp = b.frame.alloc_bytes(4, "pos")
    b.dma_async(11, pos_tmp, io_ref(0, lay.dc_pos, 4))
    b.dma_wait(11)
    POS = 5
    b.load_gpr_mem(POS, pos_tmp)

    # rope table for this position: host packs cos||sin into IO at dc_rope
    rope = b.frame.alloc_bytes(hd * 2, "rope")
    b.dma_async(12, rope, io_ref(0, lay.dc_rope, hd * 2))
    b.dma_wait(12)

    # Softmax scale 1/sqrt(hd)
    b.load_gpr_f32(3, 1.0 / math.sqrt(float(hd)))

    # Working buffers
    nrm = b.frame.alloc_bytes(H * 2, "nrm")
    tmp = b.frame.alloc_bytes(
        max(3 * H, cfg.dense_intermediate, cfg.q_width) * 2, "tmp"
    )
    tmp2 = b.frame.alloc_bytes(max(cfg.dense_intermediate, cfg.q_width, H) * 2, "tmp2")
    mix = b.frame.alloc_bytes(H * 2, "mix")
    from lfm2_5_8b_a1b.ops.moe import fused_moe_router_in_bytes

    bias_e = b.frame.alloc_bytes(cfg.n_experts * 4, "bias")  # legacy alias
    logits = b.frame.alloc_bytes(
        fused_moe_router_in_bytes(cfg.n_experts), "logits_bias"
    )
    router = None

    b.load_gpr_f32(4, cfg.rms_eps)  # eps gpr
    gamma = b.frame.alloc_bytes(H * 2, "gamma")
    h_act = b.frame.alloc_bytes(cfg.dense_intermediate * 2, "h_act")

    for layer in range(first, last + 1):
        wm = layer_maps[layer]
        g_page, g_off = _w(wm, "operator_norm.weight")
        b.dma_async(20, gamma, weight_ref(g_page, g_off, H * 2))
        b.dma_wait(20)
        b.rmsnorm(nrm, resid, gamma, 1, H, 4)

        if cfg.is_attention(layer):
            _emit_attention(
                b, cfg, lay, layer, wm, nrm, resid, rope, tmp, tmp2, mix, POS
            )
        else:
            _emit_conv(b, cfg, lay, layer, wm, nrm, resid, tmp, tmp2, mix)

        g_page, g_off = _w(wm, "ffn_norm.weight")
        b.dma_async(21, gamma, weight_ref(g_page, g_off, H * 2))
        b.dma_wait(21)
        b.rmsnorm(nrm, resid, gamma, 1, H, 4)

        if cfg.is_moe(layer):
            _emit_moe(
                b, cfg, layer, wm, nrm, resid, logits, bias_e, router, mix, tmp, tmp2
            )
        else:
            _emit_dense(
                b, cfg, layer, wm, nrm, resid, tmp, tmp2, mix, h_act, device_world=world
            )

    # write residual back
    b.dma_async(30, io_ref(0, lay.dc_hidden, H * 2), resid)
    b.dma_wait(30)

    if is_last_part:
        if lm_meta is None:
            raise ValueError("last part needs lm_meta")
        # embedding_norm
        en_page = int(lm_meta["embedding_norm_page"])
        en_off = int(lm_meta["embedding_norm_off"])
        eg = b.frame.alloc_bytes(H * 2, "emb_g")
        b.dma_async(31, eg, weight_ref(en_page, en_off, H * 2))
        b.dma_wait(31)
        b.rmsnorm(nrm, resid, eg, 1, H, 4)
        # lm_head argmax — rd_best must be distinct from BVAL/IBASE.
        BEST = 40
        BVAL = 41
        IBASE = 42
        emit_lm_head_argmax(
            b,
            BEST,
            nrm,
            H,
            int(lm_meta["page"]),
            int(lm_meta["codes_off"]),
            int(lm_meta["scale_off"]),
            cfg.vocab,
            tile_rows=1024,
            sideband_tile_major=False,
            scale_is_f32=False,
            regs=(BVAL, IBASE, 43),
            dma=(14, 15, 16, 17),
        )
        tok = b.frame.alloc_bytes(4, "tok")
        b.store_gpr_mem(tok, BEST)
        b.dma_async(32, io_ref(0, lay.dc_hidden_out, 4), tok)
        b.dma_wait(32)

    caps = visa.CAP_DMA_ASYNC | visa.CAP_HVX
    if world > 1:
        caps |= visa.CAP_DEVICE_COLLECTIVE
    b.require_caps(caps)
    b.halt()
    return b.finish()


def _emit_linear(b, y, x, page, off, n, k):
    b.linear_u8_planar_m1_f16(y, x, n=n, k=k, weight_page=page, codes_base=off)


def _emit_residual(b, resid, delta, H):
    b.vzip(VZipOp.ADD, resid, resid, delta, H, DType.F16)


def _emit_dense(
    b, cfg, layer, wm, nrm, resid, tmp, tmp2, mix, h_act, device_world: int = 1
):
    """Dense SwiGLU. world>1: local mid=I/world + AllReduce sum on down (TP).

    Weight pack must store rank-local w1/w3 columns and w2 K-shard; monomorphs
    only see local M/K/N. DeviceCollective is emit-only (no monomorph change).
    """
    H, I = cfg.hidden, cfg.dense_intermediate
    world = max(1, int(device_world))
    if world > 1 and (I % world) != 0:
        raise ValueError(f"dense_intermediate {I} not divisible by world {world}")
    I_loc = I // world
    p1, o1 = _w(wm, "feed_forward.w1.weight")
    p3, o3 = _w(wm, "feed_forward.w3.weight")
    p2, o2 = _w(wm, "feed_forward.w2.weight")
    gate = tmp.resized(I_loc * 2)
    up = tmp2.resized(I_loc * 2)
    _emit_linear(b, gate, nrm, p1, o1, I_loc, H)
    _emit_linear(b, up, nrm, p3, o3, I_loc, H)
    b.silu_mul_fp16(h_act.resized(I_loc * 2), gate, up, I_loc)
    down = mix.resized(H * 2)
    _emit_linear(b, down, h_act.resized(I_loc * 2), p2, o2, H, I_loc)
    if world > 1:
        # Partial down is f16[H]; native F16 DeviceCollective AllReduce.
        b.device_collective_all_reduce(down, down, H * 2, DType.F16, CollReduceOp.SUM)
    _emit_residual(b, resid, down, H)


def _emit_moe(b, cfg, layer, wm, nrm, resid, logits, bias_e, router, mix, tmp, tmp2):
    from lfm2_5_8b_a1b.ops.moe import fused_moe_router_in_bytes

    del bias_e, router, tmp, tmp2
    H, I = cfg.hidden, cfg.moe_intermediate
    E = cfg.n_experts
    pg, og = _w(wm, "feed_forward.gate.weight")
    _emit_linear(b, logits.resized(E * 2), nrm, pg, og, E, H)
    pb, ob = _w(wm, "feed_forward.expert_bias")
    bias_off = (E * 2 + 3) & ~3
    b.dma_async(22, logits.slice(bias_off, E * 4), weight_ref(pb, ob, E * 4))
    b.dma_wait(22)
    pe, oe = _w(wm, "feed_forward.experts_bank")
    stride = expert_bank_bytes(cfg)
    b.fused_moe(
        mix.resized(H * 2),
        nrm,
        logits.resized(fused_moe_router_in_bytes(E)),
        hidden_size=H,
        intermediate_size=I,
        top_k=cfg.top_k,
        num_experts=E,
        weight_page=pe,
        expert0_base=oe,
        expert_stride=stride,
        parallel="ep",
        engine="hvx",
        norm_topk_prob=cfg.norm_topk_prob,
    )
    _emit_residual(b, resid, mix.resized(H * 2), H)


def _emit_conv(b, cfg, lay, layer, wm, nrm, resid, tmp, tmp2, mix):
    """Short causal depthwise conv block (K=3) composed from linear + vzip."""
    H = cfg.hidden
    pin, oin = _w(wm, "conv.in_proj.weight")
    mid = tmp.resized(3 * H * 2)
    _emit_linear(b, mid, nrm, pin, oin, 3 * H, H)
    B = mid.slice(0, H * 2)
    C = mid.slice(H * 2, H * 2)
    X = mid.slice(2 * H * 2, H * 2)
    Bx = tmp2.resized(H * 2)
    b.vzip(VZipOp.MUL, Bx, B, X, H, DType.F16)

    # History ring in IO at conv_ring_offset; load 3 taps, shift, insert Bx.
    ring_off = lay.conv_ring_offset(layer)
    ring = b.frame.alloc_bytes(3 * H * 2, f"ring_{layer}")
    b.dma_async(23, ring, io_ref(0, ring_off, 3 * H * 2))
    b.dma_wait(23)
    # shift: hist[0]=hist[1], hist[1]=hist[2], hist[2]=Bx
    b.memcpy(ring.slice(0, H * 2), ring.slice(H * 2, H * 2))
    b.memcpy(ring.slice(H * 2, H * 2), ring.slice(2 * H * 2, H * 2))
    b.memcpy(ring.slice(2 * H * 2, H * 2), Bx)
    b.dma_async(24, io_ref(0, ring_off, 3 * H * 2), ring)
    b.dma_wait(24)

    # FIR: taps f16 [3][H] from weight, acc = sum_k ker[k]*hist[k]
    pt, ot = _w(wm, "conv.conv.weight")
    ker = b.frame.alloc_bytes(3 * H * 2, f"ker_{layer}")
    b.dma_async(25, ker, weight_ref(pt, ot, 3 * H * 2))
    b.dma_wait(25)
    acc = mix.resized(H * 2)
    t0 = b.frame.alloc_bytes(H * 2, f"t0_{layer}")
    b.vzip(VZipOp.MUL, t0, ker.slice(0, H * 2), ring.slice(0, H * 2), H, DType.F16)
    t1 = b.frame.alloc_bytes(H * 2, f"t1_{layer}")
    b.vzip(
        VZipOp.MUL, t1, ker.slice(H * 2, H * 2), ring.slice(H * 2, H * 2), H, DType.F16
    )
    t2 = b.frame.alloc_bytes(H * 2, f"t2_{layer}")
    b.vzip(
        VZipOp.MUL,
        t2,
        ker.slice(2 * H * 2, H * 2),
        ring.slice(2 * H * 2, H * 2),
        H,
        DType.F16,
    )
    b.vzip(VZipOp.ADD, acc, t0, t1, H, DType.F16)
    b.vzip(VZipOp.ADD, acc, acc, t2, H, DType.F16)
    y = tmp2.resized(H * 2)
    b.vzip(VZipOp.MUL, y, C, acc, H, DType.F16)
    po, oo = _w(wm, "conv.out_proj.weight")
    out = mix.resized(H * 2)
    _emit_linear(b, out, y, po, oo, H, H)
    _emit_residual(b, resid, out, H)


def _emit_attention(b, cfg, lay, layer, wm, nrm, resid, rope, tmp, tmp2, mix, POS):
    """GQA attention M=1: QKV linears, q/k rmsnorm, rope, SDPA, out_proj."""
    H, hd = cfg.hidden, cfg.head_dim
    qh, kvh = cfg.q_heads, cfg.kv_heads
    qw, kvw = cfg.q_width, cfg.kv_width

    pq, oq = _w(wm, "self_attn.q_proj.weight")
    pk, ok = _w(wm, "self_attn.k_proj.weight")
    pv, ov = _w(wm, "self_attn.v_proj.weight")
    po, oo = _w(wm, "self_attn.out_proj.weight")

    q = tmp.resized(qw * 2)
    k = tmp2.resized(kvw * 2)
    v = mix.resized(kvw * 2)
    _emit_linear(b, q, nrm, pq, oq, qw, H)
    _emit_linear(b, k, nrm, pk, ok, kvw, H)
    _emit_linear(b, v, nrm, pv, ov, kvw, H)

    # per-head q/k rmsnorm
    gq_p, gq_o = _w(wm, "self_attn.q_layernorm.weight")
    gk_p, gk_o = _w(wm, "self_attn.k_layernorm.weight")
    # Reuse mix tail for q/k gamma (hd*2 each).
    gq = mix.resized(hd * 2)
    gk = tmp2.resized(hd * 2)
    b.dma_async(26, gq, weight_ref(gq_p, gq_o, hd * 2))
    b.dma_async(27, gk, weight_ref(gk_p, gk_o, hd * 2))
    b.dma_wait(26)
    b.dma_wait(27)
    b.rmsnorm(q, q, gq, qh, hd, 4)
    b.rmsnorm(k, k, gk, kvh, hd, 4)

    # RoPE: table is cos||sin for this single token (tokens=1).
    b.rope_fp16(q, q, rope, hd, qh, 1)
    b.rope_fp16(k, k, rope, hd, kvh, 1)

    # M=1 attention over current token only (c=1). Full KV cache across tokens
    # is wired next: write K/V into cache page at POS then sdpa over [0,pos].
    KVW2 = kvw * 2
    ctx = mix.resized(qw * 2)
    kv = b.frame.alloc_bytes(2 * KVW2, f"kv_{layer}")
    b.memcpy(kv.slice(0, KVW2), k)
    b.memcpy(kv.slice(KVW2, KVW2), v)
    b.sdpa_fp16(ctx, q, kv, 1, hd, qh, kvh, 3, causal=True)

    out = tmp.resized(H * 2)
    _emit_linear(b, out, ctx, po, oo, H, qw)
    _emit_residual(b, resid, out, H)


__all__ = ["build_part_program"]
