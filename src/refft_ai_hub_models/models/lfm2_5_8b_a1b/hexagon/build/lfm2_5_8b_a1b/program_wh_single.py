# Copyright 2026 REFFT authors.
"""Token-serial M=1 program for LFM2.5 hybrid decoder (single-HTP path).

Layer graph is built through :class:`lfm2_5_8b_a1b.builders.Lfm25Ops` so each
HF module maps to one Builder. Emit implementations stay under
``lfm2_5_8b_a1b.ops`` / ``refft.hexagon.ops``; this file only orchestrates.

Used by modeling when ``device_world==1`` (same semantics as the single-tree
``program_wh``; multi-htp short_conv has no f32 staging buffers).
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

from refft.visa import io_ref
from refft.visa.program import PROFILE_BYTES, UNUSED_REG

from lfm2_5_8b_a1b.builders import Lfm25Ops
from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.modeling import Layout
from lfm2_5_8b_a1b.ops.moe import fused_moe_router_in_bytes
from refft.hexagon.ops.linear.layout import ah_act_bytes
from refft import visa

WMap = dict[str, tuple[int, int, int]]

# PROFILE_MARK region ids (accumulate across layers in one token program).
# Enabled when REFFT_LFM25_OP_PROFILE=1; counters live in IO at profile_io_off.
PROF_TOKEN = 0
PROF_RMS = 1
PROF_ATTN = 2
PROF_CONV = 3
PROF_DENSE_FFN = 4
PROF_MOE = 5
PROF_LM_HEAD = 6
PROF_SLOTS = 8
PROF_REGION_NAMES = (
    "token",
    "rmsnorm",
    "attn",
    "conv",
    "dense_ffn",
    "moe",
    "lm_head",
    "unused7",
)


def op_profile_enabled() -> bool:
    v = os.environ.get("REFFT_LFM25_OP_PROFILE", "").strip().lower()
    return v not in ("", "0", "false", "off", "no")


def profile_io_bytes() -> int:
    """IO tail bytes needed for PROFILE_MARK counters (aligned)."""
    return PROF_SLOTS * PROFILE_BYTES + 64


def _w(m: WMap, name: str) -> tuple[int, int]:
    page, off, _ = m[name]
    return int(page), int(off)


def build_token_program_wh(
    lay: Layout,
    cfg: Lfm25Config,
    layers: Sequence[int],
    layer_maps: Sequence[WMap],
    lm_meta: dict[str, int] | None = None,
    *,
    run_lm_head: bool = True,
    phase: str = "decode",
    profile_io_off: int | None = None,
) -> bytes:
    """One-token program for one PagedPipeline **part** (single HTP).

    * ``layers`` — transformer layers this part owns (may be empty for
      lm-only child).
    * ``layer_maps`` — name→(local_page, off, nbytes); page indices are
      **local to this part's weight list** (usually all 0 for single-page parts).
    * ``run_lm_head`` — final embedding_norm + lm_head argmax → IO token.
      When False, writes residual back to ``lay.dc_hidden`` for the next
      part (glm46v-style IO handoff).
    * ``lm_meta`` — required when ``run_lm_head``; local page/offset for
      codes/scale/embedding_norm on this part's weight pages.
    * ``phase`` — ``"prefill"`` → MoE HMX fused; ``"decode"`` → MoE HVX-EP.
    * ``profile_io_off`` — when set (or REFFT_LFM25_OP_PROFILE=1), emit
      PROFILE_MARK regions into IO counters at this offset.
    """
    H = cfg.hidden
    Hp = ((H + 31) // 32) * 32
    hd = cfg.head_dim
    b = visa.ProgramBuilder(16 << 20)
    ops = Lfm25Ops(b, rms_eps=cfg.rms_eps)
    do_prof = profile_io_off is not None or op_profile_enabled()
    prof_off = int(profile_io_off) if profile_io_off is not None else -1

    def _mark(region: int) -> None:
        if do_prof:
            b.profile_mark(int(region))

    resid = b.frame.alloc_bytes(Hp * 2, "resid")
    b.dma_async(10, resid, io_ref(0, lay.dc_hidden, H * 2))
    b.dma_wait(10)
    _mark(PROF_TOKEN)

    need_attn = any(cfg.is_attention(int(li)) for li in layers)
    rope = None
    POS = UNUSED_REG
    KVOFF = UNUSED_REG
    if need_attn:
        pos_tmp = b.frame.alloc_bytes(4, "pos")
        b.dma_async(11, pos_tmp, io_ref(0, lay.dc_pos, 4))
        b.dma_wait(11)
        POS = 5
        ROWB = 14
        KVOFF = 15
        b.load_gpr_mem(POS, pos_tmp)
        b.load_gpr(ROWB, cfg.kv_width * 2)
        b.gpr_mul(KVOFF, POS, ROWB)
        rope = b.frame.alloc_bytes(hd * 2, "rope")
        b.dma_async(12, rope, io_ref(0, lay.dc_rope, hd * 2))
        b.dma_wait(12)
        b.load_gpr_f32(3, 1.0 / math.sqrt(float(hd)))
    b.load_gpr_f32(4, cfg.rms_eps)

    gamma = b.frame.alloc_bytes(H * 2, "gamma")
    nrm = b.frame.alloc_bytes(Hp * 2, "nrm")

    interm = cfg.dense_intermediate
    Ip = ((interm + 31) // 32) * 32
    conv_mid = ((3 * H + 31) // 32) * 32
    qwp = ((cfg.q_width + 31) // 32) * 32
    need_conv = any(not cfg.is_attention(int(li)) for li in layers)
    need_moe = any(cfg.is_moe(int(li)) for li in layers)
    need_dense = any(not cfg.is_moe(int(li)) for li in layers)
    max_k = Hp
    if need_dense:
        max_k = max(max_k, Ip)
    if need_attn:
        max_k = max(max_k, qwp)
    if need_conv:
        max_k = max(max_k, conv_mid)
    ah_sz = ah_act_bytes(1, max_k) + 1 * 4
    ah = b.frame.alloc_bytes(ah_sz, "ah", align=128)

    max_interm = Hp
    if need_dense:
        max_interm = max(max_interm, Ip)
    if need_attn:
        max_interm = max(max_interm, qwp)
    if need_conv:
        max_interm = max(max_interm, conv_mid)
    tmp = b.frame.alloc_bytes(max_interm * 2 + 256, "tmp")
    mix = b.frame.alloc_bytes(max(Hp, max_interm) * 2 + 256, "mix")
    # multi-htp short_conv uses native f16 VZip MUL (no f32 staging bufs).
    ring = ker = t0 = t1 = t2 = None
    if need_conv:
        ring = b.frame.alloc_bytes(3 * H * 2, "ring")
        ker = b.frame.alloc_bytes(3 * H * 2, "ker")
        t0 = b.frame.alloc_bytes(H * 2, "t0")
        t1 = b.frame.alloc_bytes(H * 2, "t1")
        t2 = b.frame.alloc_bytes(H * 2, "t2")

    logits = bias_e = router = None
    if need_moe:
        gate_n_pad = ((cfg.n_experts + 63) // 64) * 64
        need_in = max(gate_n_pad * 2, fused_moe_router_in_bytes(cfg.n_experts))
        logits = b.frame.alloc_bytes(need_in, "moe_logits_bias")
        bias_e = b.frame.alloc_bytes(cfg.n_experts * 4, "moe_bias")
        router = None

    for layer in layers:
        wm = layer_maps[layer]
        gp, go = _w(wm, "operator_norm.weight")
        _mark(PROF_RMS)
        ops.rms_norm.load_gamma(gamma, page=gp, off=go, width=H, dma_tag=20)
        ops.rms_norm(nrm, resid, gamma, width=H)

        if cfg.is_attention(layer):
            _mark(PROF_ATTN)
            # Scope frees kv_scratch/v/gq/gk so multi-layer parts fit VTCM.
            with b.frame.scope():
                ops.attention(
                    resid,
                    nrm,
                    cfg,
                    lay,
                    layer,
                    wm,
                    rope,
                    pos_gpr=POS,
                    kvoff_gpr=KVOFF,
                    Hp=Hp,
                    ah=ah,
                    tmp=tmp,
                    mix=mix,
                )
        else:
            _mark(PROF_CONV)
            ops.short_conv(
                resid,
                nrm,
                cfg,
                lay,
                layer,
                wm,
                Hp=Hp,
                ah=ah,
                tmp=tmp,
                mix=mix,
                ring=ring,
                ker=ker,
                t0=t0,
                t1=t1,
                t2=t2,
            )

        gp, go = _w(wm, "ffn_norm.weight")
        _mark(PROF_RMS)
        ops.rms_norm.load_gamma(gamma, page=gp, off=go, width=H, dma_tag=21)
        ops.rms_norm(nrm, resid, gamma, width=H)

        if cfg.is_moe(layer):
            _mark(PROF_MOE)
            ops.fused_moe(
                resid,
                nrm,
                wm,
                cfg,
                ah=ah,
                logits=logits,
                bias_e=bias_e,
                mix=mix,
                phase=phase,
                router=router,
            )
        else:
            _mark(PROF_DENSE_FFN)
            inter = cfg.dense_intermediate
            Ip_l = ((inter + 31) // 32) * 32
            ops.dense_mlp(
                resid, nrm, wm, hidden=H, Hp=Hp, Ip=Ip_l, tmp=tmp, mix=mix, ah=ah
            )

    if run_lm_head:
        if lm_meta is None:
            raise ValueError("run_lm_head requires lm_meta")
        BEST = 40
        BVAL = 41
        IBASE = 42
        NEG128 = 43
        k_budget = max_k if layers else Hp
        _mark(PROF_LM_HEAD)
        ops.lm_head(
            resid,
            nrm,
            gamma,
            lm_meta,
            best_gpr=BEST,
            regs=(BVAL, IBASE, NEG128),
            dma=(14, 15, 16, 17),
            token_io_off=lay.dc_hidden_out,
            k_budget=k_budget,
            hidden=H,
        )
    else:
        b.dma_async(32, io_ref(0, lay.dc_hidden, H * 2), resid)
        b.dma_wait(32)

    _mark(PROF_TOKEN)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    if do_prof:
        if prof_off < 0:
            prof_off = int(lay.dc_hidden_out) + 64
        b.set_profile_io_offset(prof_off)
        b.reserve_profile_slots(PROF_SLOTS)
    return b.finish()


__all__ = [
    "build_token_program_wh",
    "PROF_REGION_NAMES",
    "PROF_SLOTS",
    "op_profile_enabled",
    "profile_io_bytes",
]
