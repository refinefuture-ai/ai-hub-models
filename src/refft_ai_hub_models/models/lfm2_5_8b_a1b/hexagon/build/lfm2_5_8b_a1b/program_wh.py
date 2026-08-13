# Copyright 2026 REFFT authors.
"""Token-serial M=1 program for LFM2.5 hybrid decoder (production skel).

Layer graph is built through :class:`lfm2_5_8b_a1b.builders.Lfm25Ops` so each
HF module maps to one Builder (Linear / RMSNorm / Attention / ShortConv /
DenseMLP / FusedMoE / LmHead). Dual TP (``device_world>1``) is expressed as
Builder kwargs (``device_world`` / ``apply_tp_reduce`` / ``out_partial``);
emit implementations stay under ``lfm2_5_8b_a1b.ops`` / ``refft.hexagon.ops``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

from refft.visa import io_ref
from refft.visa.program import UNUSED_REG

from lfm2_5_8b_a1b.builders import Lfm25Ops
from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.cross_program_contract import (
    CrossProgramResidContract,
    CrossProgramResidRole,
)
from lfm2_5_8b_a1b.modeling import Layout
from lfm2_5_8b_a1b.ops.moe import fused_moe_router_in_bytes
from lfm2_5_8b_a1b.pack_wh import ATOM_FFN, ATOM_MIXER
from refft.hexagon.ops.linear.layout import ah_act_bytes
from refft import visa

WMap = dict[str, tuple[int, int, int]]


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
    device_world: int = 1,
    num_tokens: int = 1,
    is_first_part: bool = True,
    is_last_part: bool = True,
    resid_role: CrossProgramResidRole | None = None,
    layer_steps: Sequence[tuple[str, int]] | None = None,
) -> bytes:
    """One PagedPipeline **part** program (decode M=1 or multi-token prefill).

    * ``layers`` — transformer layers this part owns (may be empty for
      lm-only child).
    * ``layer_maps`` — name→(local_page, off, nbytes); page indices are
      **local to this part's weight list** (usually all 0 for single-page parts).
    * ``run_lm_head`` — final embedding_norm + lm_head argmax → IO token only.
      Overridden when ``resid_role`` is set.
    * ``lm_meta`` — required when ``run_lm_head``; local page/offset for
      codes/scale/embedding_norm on this part's weight pages.
    * ``phase`` — ``"prefill"`` → MoE HMX fused; ``"decode"`` → MoE HVX-EP.
    * ``device_world`` — multi-HTP TP world (1 = single).
    * ``num_tokens`` — ``1`` decode; ``>1`` layer-stationary prefill plane.
    * ``resid_role`` — **mandatory semantic for decode M=1 multi-child**.
      Prefer this over ``is_first_part`` / ``is_last_part``. See
      :mod:`lfm2_5_8b_a1b.cross_program_contract`. Cross-**program** residual
      handoff is **not optional**: VTCM dies at Launch; slot is IO[dc_hidden].
    * ``layer_steps`` — ordered ``(atom_kind, layer)`` with
      ``atom_kind in {mixer, ffn}``. When set, only those operators are emitted
      (matches weight-page atoms from :func:`pack_model_pages`). When ``None``,
      emit full ``mixer+ffn`` for each layer in ``layers``.

    Multi-token prefill (``num_tokens>1``) uses the residual **plane**, not the
    single-row cross-program slot.
    """
    H = cfg.hidden
    Hp = ((H + 31) // 32) * 32
    hd = cfg.head_dim
    world = max(1, int(device_world))
    n_tok = max(1, int(num_tokens))
    multi = n_tok > 1
    # Ordered operator steps (default: full layer = mixer then ffn).
    if layer_steps is None:
        steps: list[tuple[str, int]] = []
        for li in layers:
            steps.append((ATOM_MIXER, int(li)))
            steps.append((ATOM_FFN, int(li)))
    else:
        steps = [(str(k), int(li)) for k, li in layer_steps]
        for k, _li in steps:
            if k not in (ATOM_MIXER, ATOM_FFN):
                raise ValueError(f"unknown layer_steps atom {k!r}")
    # Resolve cross-program residual role (decode M=1 only).
    role: CrossProgramResidRole | None = resid_role
    if role is not None:
        is_first_part = role.is_first_part()
        is_last_part = role.is_last_part()
        run_lm_head = role.run_lm_head()
    elif not multi:
        # Infer a role from legacy flags so every decode image is explicit.
        if run_lm_head and is_first_part and is_last_part:
            role = CrossProgramResidRole.LM_ONLY_EXTERNAL
        elif run_lm_head:
            role = CrossProgramResidRole.LM_HEAD
        elif is_first_part:
            role = CrossProgramResidRole.FIRST
        elif is_last_part:
            role = CrossProgramResidRole.LAST_BODY
        else:
            role = CrossProgramResidRole.MIDDLE
    resid_contract: CrossProgramResidContract | None = None
    if not multi and role is not None:
        resid_contract = CrossProgramResidContract.from_layout(lay)
        resid_contract.validate_role(role)
    if multi:
        if run_lm_head:
            raise ValueError("num_tokens>1 is prefill body only (run_lm_head=False)")
        mt_cap = int(getattr(lay, "mt_cap", 0) or 0)
        mt_ro = int(getattr(lay, "mt_resid_off", 0) or 0)
        mt_rp = int(getattr(lay, "mt_rope_off", 0) or 0)
        if mt_cap < n_tok or mt_ro <= 0 or mt_rp <= 0:
            raise ValueError(
                f"multi-token prefill needs lay.mt_cap>={n_tok} and "
                f"mt_resid/rope offs (cap={mt_cap} resid={mt_ro} rope={mt_rp})"
            )
    b = visa.ProgramBuilder(8 << 20)
    ops = Lfm25Ops(b, rms_eps=cfg.rms_eps)

    # Resid always first in VTCM frame (in-part residency, qwen3-like).
    resid = b.frame.alloc_bytes(Hp * 2, "resid")
    # Capability from operator steps on this weight page (not full-layer).
    need_attn = any(k == ATOM_MIXER and cfg.is_attention(int(li)) for k, li in steps)
    need_conv = any(
        k == ATOM_MIXER and not cfg.is_attention(int(li)) for k, li in steps
    )
    need_moe = any(k == ATOM_FFN and cfg.is_moe(int(li)) for k, li in steps)
    need_dense = any(k == ATOM_FFN and not cfg.is_moe(int(li)) for k, li in steps)
    # pos/rope only needed when this part runs attention mixers.
    # POS / KVOFF: write K,V into cache page at absolute position, then SDPA
    # over [0, POS] (see AttentionBuilder + sdpa_fp16 base_pos_gpr).
    # Dual head-TP: ROWB uses **local** kv_width (cfg.kv_heads//world * hd).
    rope = None
    POS = UNUSED_REG
    KVOFF = UNUSED_REG
    ROWB = UNUSED_REG
    G_LEFT = G_ONE = G_RSTR = G_ROFF = G_PSTR = G_POFF = UNUSED_REG
    kv_w_loc = cfg.kv_width
    if multi or need_attn:
        if (
            world > 1
            and need_attn
            and ((cfg.q_heads % world) != 0 or (cfg.kv_heads % world) != 0)
        ):
            raise ValueError(
                f"attn TP: q_heads={cfg.q_heads} kv_heads={cfg.kv_heads} "
                f"not divisible by device_world={world}"
            )
        if need_attn:
            kv_w_loc = (cfg.kv_heads // world) * hd if world > 1 else cfg.kv_width
        POS = 5
        ROWB = 14  # KV row byte stride
        KVOFF = 15
        if need_attn:
            b.load_gpr(ROWB, int(kv_w_loc) * 2)
            rope = b.frame.alloc_bytes(hd * 2, "rope")
            b.load_gpr_f32(3, 1.0 / math.sqrt(float(hd)))
        if not multi:
            # Decode M=1: pos/rope = token inputs; resid = cross-program slot.
            assert resid_contract is not None and role is not None
            pos_tmp = b.frame.alloc_bytes(4, "pos")
            b.dma_async(11, pos_tmp, io_ref(0, lay.dc_pos, 4))
            b.dma_wait(11)
            b.load_gpr_mem(POS, pos_tmp)
            b.gpr_mul(KVOFF, POS, ROWB)
            if need_attn:
                b.dma_async(12, rope, io_ref(0, lay.dc_rope, hd * 2))
                b.dma_wait(12)
            if role.must_load_resid_from_io():
                b.dma_async(
                    10,
                    resid,
                    io_ref(0, resid_contract.slot_off, resid_contract.slot_bytes),
                )
                b.dma_wait(10)
        else:
            # Multi-token: POS is loop index; resid/rope loaded each iteration.
            G_LEFT = 6
            G_ONE = 7
            G_RSTR = 8
            G_ROFF = 9
            G_PSTR = 16
            G_POFF = 17
            b.load_gpr(G_ONE, 1)
            b.load_gpr(G_RSTR, H * 2)
            b.load_gpr(G_PSTR, hd * 2)
            b.load_gpr(POS, 0)
            b.load_gpr(G_LEFT, n_tok)
    else:
        # No attention (conv/moe/lm-only): residual only via contract slot.
        if not multi:
            assert resid_contract is not None and role is not None
            if role.must_load_resid_from_io():
                b.dma_async(
                    10,
                    resid,
                    io_ref(0, resid_contract.slot_off, resid_contract.slot_bytes),
                )
                b.dma_wait(10)
        else:
            b.dma_async(10, resid, io_ref(0, lay.dc_hidden, H * 2))
            b.dma_wait(10)
    b.load_gpr_f32(4, cfg.rms_eps)

    gamma = b.frame.alloc_bytes(H * 2, "gamma")
    nrm = b.frame.alloc_bytes(Hp * 2, "nrm")

    I = cfg.dense_intermediate
    Ip = ((I + 31) // 32) * 32
    # Dual channel-TP short-conv: local mid / ring sized to H//world
    # (LFM25_CONV_CHANNEL_TP=0 keeps full-H replicate for A/B).
    conv_tp = world > 1 and need_conv
    if conv_tp:
        raw_env = os.environ.get("LFM25_CONV_CHANNEL_TP", "1").strip()
        conv_tp = raw_env not in ("0", "false", "False", "no", "off")
    H_conv = (H // world) if conv_tp else H
    if conv_tp and (H % world) != 0:
        raise ValueError(f"conv TP: hidden {H} not divisible by device_world={world}")
    conv_mid = ((3 * H_conv + 31) // 32) * 32
    # Dual head-TP: budget AH/tmp for local Q width only.
    q_w_budget = (cfg.q_width // world) if world > 1 else cfg.q_width
    qwp = ((q_w_budget + 31) // 32) * 32
    # DeepK dual-ACC owns VTCM tail [frame.peak, capacity). Do NOT size AH/tmp
    # for dense I=7168 when this part only runs MoE/conv — that fills the
    # frame and DeepK returns kErrNotImpl (no free tail).
    max_k = Hp
    if need_dense:
        max_k = max(max_k, Ip)
    if need_attn:
        max_k = max(max_k, qwp)
    if need_conv:
        max_k = max(max_k, conv_mid)
        # out_proj act K = H_conv; in_proj act K still full H (in max_k via Hp).
        max_k = max(max_k, H_conv)
    # MoE experts use planar U8 opcode (no AH); gate is N=E planar GEMV.
    ah_sz = ah_act_bytes(1, max_k) + 1 * 4
    ah = b.frame.alloc_bytes(ah_sz, "ah", align=128)

    max_I = Hp
    if need_dense:
        max_I = max(max_I, Ip)
    if need_attn:
        max_I = max(max_I, qwp)
    if need_conv:
        max_I = max(max_I, conv_mid)
    tmp = b.frame.alloc_bytes(max_I * 2 + 256, "tmp")
    mix = b.frame.alloc_bytes(max(Hp, max_I) * 2 + 256, "mix")
    ring = ker = t0 = t1 = t2 = None
    if need_conv:
        ring = b.frame.alloc_bytes(3 * H_conv * 2, "ring")
        ker = b.frame.alloc_bytes(3 * H_conv * 2, "ker")
        # FIR per-tap products only (B/C/x are mid.slice views — no staging).
        t0 = b.frame.alloc_bytes(H_conv * 2, "t0")
        t1 = b.frame.alloc_bytes(H_conv * 2, "t1")
        t2 = b.frame.alloc_bytes(H_conv * 2, "t2")

    # FusedMoE src1: f16 logits[E] || f32 bias[E] (device top-k).
    logits = bias_e = router = None
    if need_moe:
        # DeepK gate pads N to 64; logits region must cover that write.
        gate_n_pad = ((cfg.n_experts + 63) // 64) * 64
        need_in = max(gate_n_pad * 2, fused_moe_router_in_bytes(cfg.n_experts))
        logits = b.frame.alloc_bytes(need_in, "moe_logits_bias")
        bias_e = b.frame.alloc_bytes(cfg.n_experts * 4, "moe_bias")
        router = None

    def _emit_one_token_layers() -> None:
        """Emit operator steps for current resid/rope/POS/KVOFF (one token)."""
        for kind, layer in steps:
            wm = layer_maps[layer]
            if kind == ATOM_MIXER:
                gp, go = _w(wm, "operator_norm.weight")
                ops.rms_norm.load_gamma(gamma, page=gp, off=go, width=H, dma_tag=20)
                ops.rms_norm(nrm, resid, gamma, width=H)
                if cfg.is_attention(layer):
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
                        device_world=world,
                    )
                else:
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
                        device_world=world,
                    )
            elif kind == ATOM_FFN:
                gp, go = _w(wm, "ffn_norm.weight")
                ops.rms_norm.load_gamma(gamma, page=gp, off=go, width=H, dma_tag=21)
                ops.rms_norm(nrm, resid, gamma, width=H)
                if cfg.is_moe(layer):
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
                        device_world=world,
                    )
                else:
                    inter = cfg.dense_intermediate
                    if world > 1:
                        if (inter % world) != 0:
                            raise ValueError(
                                f"dense_intermediate {inter} not divisible by "
                                f"device_world {world}"
                            )
                        inter = inter // world
                    Ip_l = ((inter + 31) // 32) * 32
                    ops.dense_mlp(
                        resid,
                        nrm,
                        wm,
                        hidden=H,
                        Hp=Hp,
                        Ip=Ip_l,
                        tmp=tmp,
                        mix=mix,
                        ah=ah,
                        device_world=world,
                    )
            else:
                raise ValueError(f"unknown atom kind {kind!r}")

    # Multi-token prefill (layer-stationary: weights mapped once for all tokens).
    #
    # Dual-HTP: **layer-outer, token-inner** with **one F16 AllReduce per
    # residual site over the C×H plane** (Megatron/PyTorch TP style):
    #   24 FFN/MoE + 6 Attn O ≈ 30 AR for whole prefill — not C×30.
    # Unrolled (no Opcode::LOOP×Barrier). Single-HTP may use a compact LOOP.
    if multi and world > 1:
        from refft.visa import CollReduceOp, DType

        row_h = H * 2
        plane_b = n_tok * row_h
        tp_partial = b.frame.alloc_bytes(plane_b, "tp_partial", align=128)
        mt_ro = int(lay.mt_resid_off)
        mt_rp = int(lay.mt_rope_off)

        def _load_token(t: int) -> None:
            roff = mt_ro + t * row_h
            b.dma_async(10, resid, io_ref(0, roff, row_h))
            b.dma_wait(10)
            if need_attn:
                poff = mt_rp + t * hd * 2
                b.dma_async(12, rope, io_ref(0, poff, hd * 2))
                b.dma_wait(12)
                b.load_gpr(POS, t)
                b.gpr_mul(KVOFF, POS, ROWB)

        def _store_resid(t: int) -> None:
            roff = mt_ro + t * row_h
            b.dma_async(32, io_ref(0, roff, row_h), resid)
            b.dma_wait(32)

        def _ar_partial_plane() -> None:
            b.device_collective_all_reduce(
                tp_partial, tp_partial, plane_b, DType.F16, CollReduceOp.SUM
            )

        def _residual_from_plane() -> None:
            for ti in range(n_tok):
                _load_token(ti)
                ops.residual(resid, resid, tp_partial.slice(ti * row_h, row_h), width=H)
                _store_resid(ti)

        for kind, layer in steps:
            wm = layer_maps[layer]
            is_attn = cfg.is_attention(int(layer))
            if kind == ATOM_MIXER:
                gp, go = _w(wm, "operator_norm.weight")
                ops.rms_norm.load_gamma(gamma, page=gp, off=go, width=H, dma_tag=20)
                for t in range(n_tok):
                    # Per-token scope frees attention scratch (kv_scratch/v/gq/gk).
                    with b.frame.scope():
                        _load_token(t)
                        ops.rms_norm(nrm, resid, gamma, width=H)
                        if is_attn:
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
                                device_world=world,
                                apply_tp_reduce=False,
                                out_partial=tp_partial.slice(t * row_h, row_h),
                            )
                        elif conv_tp:
                            # Channel-TP conv: defer F16 AR like attn O / FFN.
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
                                device_world=world,
                                apply_tp_reduce=False,
                                out_partial=tp_partial.slice(t * row_h, row_h),
                            )
                        else:
                            # Full-replicate conv: residual in-place per token.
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
                                device_world=world,
                            )
                            _store_resid(t)
                if is_attn or conv_tp:
                    # Attn O and channel-TP conv leave partials in tp_partial.
                    _ar_partial_plane()
                    _residual_from_plane()
            elif kind == ATOM_FFN:
                gp, go = _w(wm, "ffn_norm.weight")
                ops.rms_norm.load_gamma(gamma, page=gp, off=go, width=H, dma_tag=21)
                for t in range(n_tok):
                    with b.frame.scope():
                        _load_token(t)
                        ops.rms_norm(nrm, resid, gamma, width=H)
                        part_t = tp_partial.slice(t * row_h, row_h)
                        if cfg.is_moe(layer):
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
                                device_world=world,
                                apply_tp_reduce=False,
                                out_partial=part_t,
                            )
                        else:
                            inter = cfg.dense_intermediate
                            if (inter % world) != 0:
                                raise ValueError(
                                    f"dense_intermediate {inter} not "
                                    f"divisible by device_world {world}"
                                )
                            inter = inter // world
                            Ip_l = ((inter + 31) // 32) * 32
                            ops.dense_mlp(
                                resid,
                                nrm,
                                wm,
                                hidden=H,
                                Hp=Hp,
                                Ip=Ip_l,
                                tmp=tmp,
                                mix=mix,
                                ah=ah,
                                device_world=world,
                                apply_tp_reduce=False,
                                out_partial=part_t,
                            )
                _ar_partial_plane()
                _residual_from_plane()
            else:
                raise ValueError(f"unknown atom kind {kind!r}")
    elif multi:
        # Single-HTP: compact do-while over POS (no DeviceCollective).
        loop_pc = b.here()
        b.gpr_mul(G_ROFF, POS, G_RSTR)
        b.dma_async(10, resid, io_ref(0, int(lay.mt_resid_off), H * 2))
        b.index_last(src0=G_ROFF)
        b.dma_wait(10)
        if need_attn:
            b.gpr_mul(G_POFF, POS, G_PSTR)
            b.dma_async(12, rope, io_ref(0, int(lay.mt_rope_off), hd * 2))
            b.index_last(src0=G_POFF)
            b.dma_wait(12)
            b.gpr_mul(KVOFF, POS, ROWB)
        _emit_one_token_layers()
        b.gpr_mul(G_ROFF, POS, G_RSTR)
        b.dma_async(32, io_ref(0, int(lay.mt_resid_off), H * 2), resid)
        b.index_last(dst=G_ROFF)
        b.dma_wait(32)
        b.gpr_add(POS, POS, G_ONE)
        b.loop(G_LEFT, loop_pc)
    else:
        _emit_one_token_layers()

    if multi:
        pass  # residual plane already written per token
    elif run_lm_head:
        if lm_meta is None:
            raise ValueError("run_lm_head requires lm_meta")
        BEST = 40
        BVAL = 41
        IBASE = 42
        NEG128 = 43
        # lm-only part: max_k for tile budget can be just H (no FFN).
        k_budget = max_k if layers else Hp
        token_off = (
            resid_contract.token_out_off
            if resid_contract is not None
            else lay.dc_hidden_out
        )
        ops.lm_head(
            resid,
            nrm,
            gamma,
            lm_meta,
            best_gpr=BEST,
            regs=(BVAL, IBASE, NEG128),
            dma=(14, 15, 16, 17),
            token_io_off=int(token_off),
            k_budget=k_budget,
            hidden=H,
            device_world=world,
        )
    elif multi:
        # Multi-token plane already stores residual in-body; no single-row slot.
        pass
    else:
        # Cross-program contract: export residual for the next Launch.
        assert role is not None and resid_contract is not None
        if role.must_store_resid_to_io():
            b.dma_async(
                32, io_ref(0, resid_contract.slot_off, resid_contract.slot_bytes), resid
            )
            b.dma_wait(32)

    caps = visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX
    if world > 1:
        caps |= visa.CAP_DEVICE_COLLECTIVE
    b.require_caps(caps)
    b.halt()
    return b.finish()


__all__ = ["build_token_program_wh"]
