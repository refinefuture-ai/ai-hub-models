#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Hijack VISA intermediates via IO dump and compare to host numpy.

Purpose: locate garbage (weight quant / padding / ops) that can zero SDPA den.

Stages (1-layer path, C tokens):
  resid → rmsnorm → u8 quant+scale → Q/K/V linear (I4) → RoPE → causal SDPA

Each stage is a tiny program that dumps the tensor of interest into the IO page
at a fixed offset; host recomputes the same graph with the same WH-I4 codes.

Example::

  PYTHONPATH=.../visa/python/src:.../visa/python \\
    python3 -m smolvlm2.scripts.debug_visa_vs_host \\
      --host 127.0.0.1 --port 5599 --stage all
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent  # .../visa/python
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2 import ops  # noqa: E402
from smolvlm2.modeling_smolvlm import (  # noqa: E402
    PROJ_ORDER,
    RMS_EPS,
    SafeTensorsRepo,
    SmolVLMConfig,
    _pad_heads_nk,
    embed_ids,
    expand_gqa_weight,
    f16_to_f32,
    f32_to_f16_bits,
    fill_rope_table,
    pack_projection_wh_i4,
    pad_nk,
    pad_o_proj_k_rope,
    quant_i4_per_channel,
    rms_gamma_pad,
    sdpa_softmax_scale,
)
from smolvlm2.ops import (  # noqa: E402
    ah_act_bytes,
    emit_linear_u8i4_mma,
    emit_pack_act_to_ah,
)
from refft.client import Access, Device, PageRole  # noqa: E402

from refft import visa  # noqa: E402

# ---------------------------------------------------------------------------
# Host reference (matches VISA pad + I4 + RoPE half-split)
# ---------------------------------------------------------------------------


def _f16_bytes_to_f32(buf: bytes, n: int) -> np.ndarray:
    u = np.frombuffer(buf, dtype=np.uint16, count=n)
    return f16_to_f32(u)


def _f32_to_f16_bytes(x: np.ndarray) -> bytes:
    return f32_to_f16_bits(np.asarray(x, dtype=np.float32)).tobytes()


def host_rmsnorm(x: np.ndarray, g: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    x64 = x.astype(np.float64)
    var = np.mean(x64 * x64, axis=-1, keepdims=True)
    return (x64 / np.sqrt(var + eps) * g.astype(np.float64)).astype(np.float32)


def host_quant_u8_per_token(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x [T,W] f32 → codes u8 [T,W], scale f32 [T] (absmax/127 style used by VISA)."""
    # VISA QuantScheme.U8_PER_TOKEN: scale so max abs maps near 127, zp=0 codes as u8.
    # Match common VISA path: scale = amax/127, code = clip(round(x/scale)+0? )
    # From htp quant: typically signed-ish via zp. Check with residual dump.
    amax = np.maximum(np.max(np.abs(x), axis=-1), 1e-8)
    scale = (amax / 127.0).astype(np.float32)
    codes = np.clip(np.rint(x / scale[:, None]), 0, 255).astype(np.uint8)
    # Many VISA paths use asymmetric u8 with zp=0 for positive-ish after norm?
    # Safer: use signed mapping via offset 128 if needed. We'll calibrate from dump.
    return codes, scale


def host_quant_u8_signed_zp128(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-token u8 with zp=128 (common HTP act quant)."""
    amax = np.maximum(np.max(np.abs(x), axis=-1), 1e-8)
    scale = (amax / 127.0).astype(np.float32)
    q = np.clip(np.rint(x / scale[:, None]) + 128, 0, 255).astype(np.uint8)
    return q, scale


def host_dequant_u8_zp128(codes: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (codes.astype(np.float32) - 128.0) * scale[:, None]


def host_linear_i4(
    act_u8: np.ndarray, act_sc: np.ndarray, w_codes: np.ndarray, w_sc: np.ndarray
) -> np.ndarray:
    """y = ((act-128)*act_sc) @ ((w_codes)*w_sc).T ; w_codes int8 in [-8,7]."""
    a = host_dequant_u8_zp128(act_u8, act_sc)  # [T,K]
    w = w_codes.astype(np.float32) * w_sc[:, None]  # [N,K]
    return a @ w.T


def host_rope(x: np.ndarray, table: np.ndarray, heads: int, hd: int) -> np.ndarray:
    """x [T, heads*hd], table [T, hd] cos||sin (f32). Half-split RoPE."""
    t, w = x.shape
    half = hd // 2
    out = np.empty_like(x)
    for c in range(t):
        cos = table[c, :half]
        sin = table[c, half:]
        for h in range(heads):
            base = h * hd
            lo = x[c, base : base + half]
            hi = x[c, base + half : base + hd]
            out[c, base : base + half] = lo * cos - hi * sin
            out[c, base + half : base + hd] = hi * cos + lo * sin
    return out


def host_sdpa_causal(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, heads: int, hd: int, scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return attn_out [T,H*hd], dens [T,heads], max_scores [T,heads]."""
    t = q.shape[0]
    qh = q.reshape(t, heads, hd)
    kh = k.reshape(t, heads, hd)
    vh = v.reshape(t, heads, hd)
    out = np.zeros_like(qh)
    dens = np.zeros((t, heads), dtype=np.float64)
    maxs = np.zeros((t, heads), dtype=np.float64)
    for c in range(t):
        for h in range(heads):
            scores = (qh[c, h] @ kh[: c + 1, h].T) * scale  # [c+1]
            m = float(np.max(scores)) if scores.size else -1e30
            # exp2-style or exp: VISA uses exp2 after log2e scale; host use exp for den check
            # Actually VISA: score * scale_gpr * log2(e) then exp2. Equivalent to exp(score*scale).
            w = np.exp(scores.astype(np.float64) - m)
            den = float(np.sum(w))
            dens[c, h] = den
            maxs[c, h] = m
            if den == 0.0 or not np.isfinite(den):
                out[c, h] = 0
            else:
                out[c, h] = (w[:, None] * vh[: c + 1, h]).sum(axis=0) / den
    return out.reshape(t, heads * hd).astype(np.float32), dens, maxs


def pack_layer_weights(
    pkg: SafeTensorsRepo, cfg: SmolVLMConfig, layer: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """proj → (codes int8 [N,K], scale f32 [N]) after pad+GQA+i4."""
    H, Hp = cfg.hidden, cfg.hidden_pad
    hd, hdp = cfg.head_dim, cfg.head_dim_pad
    I, Ip = cfg.intermediate, cfg.intermediate_pad
    g = cfg.group
    name = {
        "q": "self_attn.q_proj.weight",
        "k": "self_attn.k_proj.weight",
        "v": "self_attn.v_proj.weight",
        "o": "self_attn.o_proj.weight",
        "gate": "mlp.gate_proj.weight",
        "up": "mlp.up_proj.weight",
        "down": "mlp.down_proj.weight",
    }
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for proj in PROJ_ORDER:
        key = f"model.text_model.layers.{layer}.{name[proj]}"
        w = pkg.f32(key)
        if proj in ("k", "v"):
            w = expand_gqa_weight(w, cfg.kv_heads, hd, g)
            w = _pad_heads_nk(w, cfg.heads, hd, hdp)  # RoPE-interleave pad
            w = pad_nk(w, cfg.kv_width_pad, Hp)
        elif proj == "q":
            w = _pad_heads_nk(w, cfg.heads, hd, hdp)
            w = pad_nk(w, cfg.q_width_pad, Hp)
        elif proj == "o":
            w = pad_o_proj_k_rope(w, cfg.heads, hd, hdp, H)
            w = pad_nk(w, Hp, cfg.q_width_pad)
        elif proj in ("gate", "up"):
            w = pad_nk(w, Ip, Hp)
        else:
            w = pad_nk(w, Hp, Ip)
        codes, sc = quant_i4_per_channel(w)
        out[proj] = (codes, sc)
    return out


def pad_analysis(
    cfg: SmolVLMConfig, codes_sc: dict[str, tuple[np.ndarray, np.ndarray]]
) -> None:
    """Print whether RoPE-interleave pad lanes are pure zero after I4."""
    hd, hdp = cfg.head_dim, cfg.head_dim_pad
    heads = cfg.heads
    half, half_p = hd // 2, hdp // 2
    for proj in ("q", "k", "v"):
        codes, sc = codes_sc[proj]
        # [heads*hdp, Hp] — pad lanes: [half:half_p] and [half_p+half:hdp]
        x = codes.reshape(heads, hdp, -1)
        pad_a = x[:, half:half_p, :]
        pad_b = x[:, half_p + half :, :]
        nz = int(np.count_nonzero(pad_a) + np.count_nonzero(pad_b))
        sc_h = sc.reshape(heads, hdp)
        pad_sc = np.concatenate(
            [sc_h[:, half:half_p], sc_h[:, half_p + half :]], axis=1
        )
        print(
            f"[pad] {proj}: codes shape={codes.shape} rope-interleave pad "
            f"nonzero={nz}/{pad_a.size + pad_b.size} "
            f"scale_pad_mean={float(np.mean(np.abs(pad_sc))):.3e}",
            flush=True,
        )
    codes, sc = codes_sc["o"]
    k = codes.reshape(codes.shape[0], heads, hdp)
    kpad = np.concatenate([k[:, :, half:half_p], k[:, :, half_p + half :]], axis=2)
    print(
        f"[pad] o: pad K nonzero={int(np.count_nonzero(kpad))}/{kpad.size}", flush=True
    )


# ---------------------------------------------------------------------------
# VISA stage runners (dump one tensor to IO)
# ---------------------------------------------------------------------------


@dataclass
class SessionBundle:
    sess: object
    weight_id: int
    io_id: int
    cache_id: int
    io_bytes: int
    wmap: dict[str, tuple[int, int]]  # proj → (page, off) local page0


def upload_weights(sess, blob: bytes) -> int:
    pid = sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(blob))
    sess.page_write(pid, 0, blob)
    sess.page_map(pid)
    return pid


def make_session(
    dev: Device, weight_blob: bytes, io_bytes: int, cache_bytes: int
) -> SessionBundle:
    sess = dev.session()
    wid = upload_weights(sess, weight_blob)
    iid = sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_bytes)
    cid = sess.alloc_page(PageRole.CACHE, Access.READ_WRITE, max(cache_bytes, 4096))
    sess.page_zero(cid)
    sess.page_map(iid)
    sess.page_map(cid)
    return SessionBundle(sess, wid, iid, cid, io_bytes, {})


def run_image(sb: SessionBundle, img: bytes, io_in: bytes) -> bytes:
    if len(io_in) < sb.io_bytes:
        io_in = io_in + b"\x00" * (sb.io_bytes - len(io_in))
    sb.sess.page_write(sb.io_id, 0, io_in[: sb.io_bytes])
    pid = sb.sess.prog_register(img, sb.io_id, [sb.weight_id], [sb.cache_id])
    try:
        sb.sess.prog_run(pid)
        return sb.sess.page_read(sb.io_id, 0, sb.io_bytes)
    finally:
        try:
            sb.sess.prog_drop(pid)
        except Exception:
            pass


def cmp_f16(
    name: str,
    visa_buf: bytes,
    host: np.ndarray,
    n: int,
    pad_hint: tuple[int, int, int] | None = None,
) -> dict:
    """pad_hint = (heads, hd_native, hd_pad) to report pad-region stats."""
    v = _f16_bytes_to_f32(visa_buf[: n * 2], n)
    h = host.astype(np.float32).reshape(-1)[:n]
    d = v - h
    rmse = float(np.sqrt(np.mean(d * d)))
    cos = float(np.dot(v, h) / (np.linalg.norm(v) * np.linalg.norm(h) + 1e-30))
    finite_v = bool(np.all(np.isfinite(v)))
    finite_h = bool(np.all(np.isfinite(h)))
    print(
        f"[cmp] {name}: rmse={rmse:.4e} cos={cos:.6f} "
        f"max|e|={float(np.max(np.abs(d))):.4e} "
        f"visa_finite={finite_v} host_finite={finite_h} "
        f"visa[0:4]={v[:4]} host[0:4]={h[:4]}",
        flush=True,
    )
    if pad_hint is not None:
        heads, hd, hdp = pad_hint
        t = n // (heads * hdp)
        vr = v.reshape(t, heads, hdp)
        pad = vr[:, :, hd:]
        core = vr[:, :, :hd]
        print(
            f"       pad_region absmean={float(np.mean(np.abs(pad))):.4e} "
            f"max={float(np.max(np.abs(pad))):.4e} nonzero="
            f"{int(np.count_nonzero(pad))}/{pad.size} | "
            f"core absmean={float(np.mean(np.abs(core))):.4e}",
            flush=True,
        )
    return {"name": name, "rmse": rmse, "cos": cos, "finite_v": finite_v}


def build_dump_rmsnorm(cfg, C, dump_off: int) -> bytes:
    H = cfg.hidden_pad
    b = visa.ProgramBuilder(1 << 20)
    resid = b.frame.alloc_bytes(C * H * 2, "resid")
    gamma = b.frame.alloc_bytes(H * 2, "g")
    y = b.frame.alloc_bytes(C * H * 2, "y")
    b.dma_async(10, resid, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, gamma, visa.io_ref(0, C * H * 2, H * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    ops.emit_rmsnorm_loop(b, y, resid, gamma, C, H, cfg.rms_eps)
    ops.emit_dump(b, y, dump_off, C * H * 2)
    b.halt()
    return b.finish()


def build_dump_q_linear(cfg, C, wpage, woff, dump_off: int) -> bytes:
    H, qw = cfg.hidden_pad, cfg.q_width_pad
    b = visa.ProgramBuilder(2 << 20)
    resid = b.frame.alloc_bytes(C * H * 2, "resid")
    gamma = b.frame.alloc_bytes(H * 2, "g")
    normed = b.frame.alloc_bytes(C * H * 2, "n")
    act = b.frame.alloc_bytes(C * H + C * 4, "a")
    q = b.frame.alloc_bytes(C * qw * 2, "q")
    hmx = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    b.dma_async(10, resid, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, gamma, visa.io_ref(0, C * H * 2, H * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    b.hmx_setup(hmx)
    ops.emit_rmsnorm_loop(b, normed, resid, gamma, C, H, cfg.rms_eps)
    b.quant(visa.QuantScheme.U8_PER_TOKEN, act, normed, C, H)
    with b.frame.scope():
        ah = b.frame.alloc_bytes(
            ah_act_bytes(C, H), "ah", align=visa.HMX_AH_KTILE_BYTES
        )
        emit_pack_act_to_ah(b, ah, act.resized(C * H), C, H)
        sc = act.slice(C * H, C * 4)
        emit_linear_u8i4_mma(b, q, ah, sc, C, H, qw, wpage, woff, hmx_config=hmx)
    ops.emit_dump(b, q, dump_off, C * qw * 2)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    return b.finish()


def build_dump_q_rope(cfg, C, wpage, woff, dump_off: int) -> bytes:
    H, qw, hd, qh = cfg.hidden_pad, cfg.q_width_pad, cfg.head_dim_pad, cfg.heads
    b = visa.ProgramBuilder(2 << 20)
    resid = b.frame.alloc_bytes(C * H * 2, "resid")
    gamma = b.frame.alloc_bytes(H * 2, "g")
    rope = b.frame.alloc_bytes(C * hd * 2, "rope")
    normed = b.frame.alloc_bytes(C * H * 2, "n")
    act = b.frame.alloc_bytes(C * H + C * 4, "a")
    q = b.frame.alloc_bytes(C * qw * 2, "q")
    hmx = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    # IO layout: resid | gamma | rope_table
    b.dma_async(10, resid, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, gamma, visa.io_ref(0, C * H * 2, H * 2))
    b.dma_async(12, rope, visa.io_ref(0, C * H * 2 + H * 2, C * hd * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    b.dma_wait(12)
    b.hmx_setup(hmx)
    ops.emit_rmsnorm_loop(b, normed, resid, gamma, C, H, cfg.rms_eps)
    b.quant(visa.QuantScheme.U8_PER_TOKEN, act, normed, C, H)
    with b.frame.scope():
        ah = b.frame.alloc_bytes(
            ah_act_bytes(C, H), "ah", align=visa.HMX_AH_KTILE_BYTES
        )
        emit_pack_act_to_ah(b, ah, act.resized(C * H), C, H)
        sc = act.slice(C * H, C * 4)
        emit_linear_u8i4_mma(b, q, ah, sc, C, H, qw, wpage, woff, hmx_config=hmx)
    ops.emit_rope(b, q, q, rope, hd, qh, C)
    ops.emit_dump(b, q, dump_off, C * qw * 2)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    return b.finish()


def build_dump_sdpa(cfg, C, wmap, dump_off: int, dump_what: str = "attn") -> bytes:
    """Full attn path dump attn or q after rope. dump_what: attn|q|k|v"""
    H = cfg.hidden_pad
    hd, qh = cfg.head_dim_pad, cfg.heads
    qw, kvw = cfg.q_width_pad, cfg.kv_width_pad
    b = visa.ProgramBuilder(4 << 20)
    resid = b.frame.alloc_bytes(C * H * 2, "resid")
    gamma = b.frame.alloc_bytes(H * 2, "g")
    rope = b.frame.alloc_bytes(C * hd * 2, "rope")
    normed = b.frame.alloc_bytes(C * H * 2, "n")
    act = b.frame.alloc_bytes(C * H + C * 4, "a")
    q = b.frame.alloc_bytes(C * qw * 2, "q")
    k = b.frame.alloc_bytes(C * kvw * 2, "k")
    v = b.frame.alloc_bytes(C * kvw * 2, "v")
    attn = b.frame.alloc_bytes(C * qw * 2, "attn")
    hmx = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    b.dma_async(10, resid, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, gamma, visa.io_ref(0, C * H * 2, H * 2))
    b.dma_async(12, rope, visa.io_ref(0, C * H * 2 + H * 2, C * hd * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    b.dma_wait(12)
    b.hmx_setup(hmx)
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))
    ops.emit_rmsnorm_loop(b, normed, resid, gamma, C, H, cfg.rms_eps)
    b.quant(visa.QuantScheme.U8_PER_TOKEN, act, normed, C, H)

    def lin(out, n, proj):
        page, off = wmap[proj]
        with b.frame.scope():
            ah = b.frame.alloc_bytes(
                ah_act_bytes(C, H), "ah", align=visa.HMX_AH_KTILE_BYTES
            )
            emit_pack_act_to_ah(b, ah, act.resized(C * H), C, H)
            sc = act.slice(C * H, C * 4)
            emit_linear_u8i4_mma(b, out, ah, sc, C, H, n, page, off, hmx_config=hmx)

    lin(q, qw, "q")
    lin(k, kvw, "k")
    lin(v, kvw, "v")
    ops.emit_rope(b, q, q, rope, hd, qh, C)
    ops.emit_rope(b, k, k, rope, hd, qh, C)
    if dump_what == "q":
        ops.emit_dump(b, q, dump_off, C * qw * 2)
    elif dump_what == "k":
        ops.emit_dump(b, k, dump_off, C * kvw * 2)
    elif dump_what == "v":
        ops.emit_dump(b, v, dump_off, C * kvw * 2)
    else:
        ops.emit_sdpa(b, attn, q, k, v, hd, qh, qh, C, scale_gpr=3, kv_tile=0)
        ops.emit_dump(b, attn, dump_off, C * qw * 2)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    return b.finish()


def build_two_layer_to_l1_q(cfg, C, wmap0, wmap1, dump_off: int) -> bytes:
    """Layer0 full (attn+mlp) then layer1 rmsnorm+q linear+rope; dump L1 Q.

    Uses same weight offsets for both layers if maps equal (debug).
    """
    H = cfg.hidden_pad
    hd, qh = cfg.head_dim_pad, cfg.heads
    qw, kvw = cfg.q_width_pad, cfg.kv_width_pad
    I = cfg.intermediate_pad
    b = visa.ProgramBuilder(8 << 20)
    resid = b.frame.alloc_bytes(C * H * 2, "resid")
    rope = b.frame.alloc_bytes(C * hd * 2, "rope")
    # norms: in0, post0, in1, final unused
    per = 2 * H * 2
    norms = b.frame.alloc_bytes(2 * per + H * 2, "norms")
    in0 = norms.slice(0, H * 2)
    post0 = norms.slice(H * 2, H * 2)
    in1 = norms.slice(2 * H * 2, H * 2)
    b.dma_async(10, resid, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, rope, visa.io_ref(0, C * H * 2, C * hd * 2))
    b.dma_async(12, norms, visa.io_ref(0, C * H * 2 + C * hd * 2, 2 * per + H * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    b.dma_wait(12)
    hmx = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    b.hmx_setup(hmx)
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))

    def lin(out, act, k, n, wmap, proj):
        page, off = wmap[proj]
        with b.frame.scope():
            ah = b.frame.alloc_bytes(
                ah_act_bytes(C, k), "ah", align=visa.HMX_AH_KTILE_BYTES
            )
            emit_pack_act_to_ah(b, ah, act.resized(C * k), C, k)
            sc = act.slice(C * k, C * 4)
            emit_linear_u8i4_mma(b, out, ah, sc, C, k, n, page, off, hmx_config=hmx)

    # --- layer 0 full ---
    with b.frame.scope():
        normed = b.frame.alloc_bytes(C * H * 2, "n")
        act = b.frame.alloc_bytes(C * H + C * 4, "a")
        q = b.frame.alloc_bytes(C * qw * 2, "q")
        k = b.frame.alloc_bytes(C * kvw * 2, "k")
        v = b.frame.alloc_bytes(C * kvw * 2, "v")
        attn = b.frame.alloc_bytes(C * qw * 2, "attn")
        act2 = b.frame.alloc_bytes(C * qw + C * 4, "a2")
        proj = b.frame.alloc_bytes(C * H * 2, "o")
        ops.emit_rmsnorm_loop(b, normed, resid, in0, C, H, cfg.rms_eps)
        b.quant(visa.QuantScheme.U8_PER_TOKEN, act, normed, C, H)
        lin(q, act, H, qw, wmap0, "q")
        lin(k, act, H, kvw, wmap0, "k")
        lin(v, act, H, kvw, wmap0, "v")
        ops.emit_rope(b, q, q, rope, hd, qh, C)
        ops.emit_rope(b, k, k, rope, hd, qh, C)
        ops.emit_sdpa(b, attn, q, k, v, hd, qh, qh, C, scale_gpr=3, kv_tile=0)
        b.quant(visa.QuantScheme.U8_PER_TOKEN, act2, attn, C, qw)
        lin(proj, act2, qw, H, wmap0, "o")
        b.vzip(visa.VZipOp.ADD, resid, resid, proj, C * H, visa.DType.F16)
    with b.frame.scope():
        normed = b.frame.alloc_bytes(C * H * 2, "n")
        act = b.frame.alloc_bytes(C * H + C * 4, "a")
        gate = b.frame.alloc_bytes(C * I * 2, "g")
        up = b.frame.alloc_bytes(C * I * 2, "u")
        hu = b.frame.alloc_bytes(C * I + C * 4, "h")
        mlp = b.frame.alloc_bytes(C * H * 2, "m")
        ops.emit_rmsnorm_loop(b, normed, resid, post0, C, H, cfg.rms_eps)
        b.quant(visa.QuantScheme.U8_PER_TOKEN, act, normed, C, H)
        lin(gate, act, H, I, wmap0, "gate")
        lin(up, act, H, I, wmap0, "up")
        ops.emit_silu_mul_quant(b, hu, gate, up, C, I)
        lin(mlp, hu, I, H, wmap0, "down")
        b.vzip(visa.VZipOp.ADD, resid, resid, mlp, C * H, visa.DType.F16)

    # --- layer1 up to Q rope ---
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))
    with b.frame.scope():
        normed = b.frame.alloc_bytes(C * H * 2, "n")
        act = b.frame.alloc_bytes(C * H + C * 4, "a")
        q = b.frame.alloc_bytes(C * qw * 2, "q")
        ops.emit_rmsnorm_loop(b, normed, resid, in1, C, H, cfg.rms_eps)
        b.quant(visa.QuantScheme.U8_PER_TOKEN, act, normed, C, H)
        lin(q, act, H, qw, wmap1, "q")
        ops.emit_rope(b, q, q, rope, hd, qh, C)
        ops.emit_dump(b, q, dump_off, C * qw * 2)
        # also dump resid after L0 into a second region
        ops.emit_dump(b, resid, dump_off + C * qw * 2, C * H * 2)

    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    return b.finish()


def host_layer0_then_l1_q(
    resid, gamma_in0, gamma_post0, gamma_in1, rope_tab, w0, w1, cfg, C
):
    """Host mirror of build_two_layer_to_l1_q (zp128 act quant + i4 weights)."""
    H = cfg.hidden_pad
    hd, qh = cfg.head_dim_pad, cfg.heads
    qw = cfg.q_width_pad
    I = cfg.intermediate_pad
    scale = sdpa_softmax_scale(cfg.head_dim)

    def step_attn(x, gin, wmap):
        n = host_rmsnorm(x, gin)
        au, asc = host_quant_u8_signed_zp128(n)
        q = host_linear_i4(au, asc, *wmap["q"])
        k = host_linear_i4(au, asc, *wmap["k"])
        v = host_linear_i4(au, asc, *wmap["v"])
        q = host_rope(q, rope_tab, qh, hd)
        k = host_rope(k, rope_tab, qh, hd)
        attn, dens, maxs = host_sdpa_causal(q, k, v, qh, hd, scale)
        au2, asc2 = host_quant_u8_signed_zp128(attn)
        o = host_linear_i4(au2, asc2, *wmap["o"])
        return x + o, dens, maxs, q, k, v, attn

    def step_mlp(x, gpost, wmap):
        n = host_rmsnorm(x, gpost)
        au, asc = host_quant_u8_signed_zp128(n)
        gate = host_linear_i4(au, asc, *wmap["gate"])
        up = host_linear_i4(au, asc, *wmap["up"])
        # silu(gate)*up
        sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -20, 20)))
        h = (gate * sig) * up
        hu, hsc = host_quant_u8_signed_zp128(h)
        down = host_linear_i4(hu, hsc, *wmap["down"])
        return x + down

    x = resid.copy()
    x, dens0, maxs0, q0, k0, v0, attn0 = step_attn(x, gamma_in0, w0)
    x = step_mlp(x, gamma_post0, w0)
    resid_l0 = x.copy()
    n1 = host_rmsnorm(x, gamma_in1)
    au, asc = host_quant_u8_signed_zp128(n1)
    q1 = host_linear_i4(au, asc, *w1["q"])
    q1 = host_rope(q1, rope_tab, qh, hd)
    # also k,v for den check
    k1 = host_rope(host_linear_i4(au, asc, *w1["k"]), rope_tab, qh, hd)
    v1 = host_linear_i4(au, asc, *w1["v"])
    _, dens1, maxs1 = host_sdpa_causal(q1, k1, v1, qh, hd, scale)
    return {
        "resid_l0": resid_l0,
        "q1": q1,
        "dens0": dens0,
        "dens1": dens1,
        "maxs1": maxs1,
        "q0": q0,
        "attn0": attn0,
    }


def stats_tensor(name: str, x: np.ndarray, heads=None, hd=None, hdp=None):
    x = np.asarray(x, dtype=np.float32)
    print(
        f"[stat] {name}: shape={x.shape} finite={bool(np.all(np.isfinite(x)))} "
        f"absmean={float(np.mean(np.abs(x))):.4e} max={float(np.max(np.abs(x))):.4e} "
        f"nan={int(np.isnan(x).sum())} inf={int(np.isinf(x).sum())}",
        flush=True,
    )
    if heads is not None and hdp is not None and hd is not None:
        t = x.size // (heads * hdp)
        r = x.reshape(t, heads, hdp)
        pad = r[:, :, hd:]
        core = r[:, :, :hd]
        print(
            f"       core absmean={float(np.mean(np.abs(core))):.4e} "
            f"pad absmean={float(np.mean(np.abs(pad))):.4e} "
            f"pad_max={float(np.max(np.abs(pad))):.4e} "
            f"pad_nz={int(np.count_nonzero(pad))}/{pad.size}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument(
        "--quant_dir",
        default="/workspace/research/tmp/"
        "SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8",
    )
    ap.add_argument(
        "--fp_repo",
        default="/workspace/research/projects/reft-ai/models/HuggingFaceTB/"
        "SmolVLM2-500M-Video-Instruct",
    )
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument(
        "--stage",
        default="all",
        help="pad|rmsnorm|q_linear|q_rope|sdpa|l1_q|all",
    )
    ap.add_argument("--ids", default="1,100,200,300")
    args = ap.parse_args(argv)

    cfg = SmolVLMConfig()
    C = args.tokens
    ids = [int(x) for x in args.ids.split(",") if x.strip()][:C]
    while len(ids) < C:
        ids.append(cfg.pad_token_id)

    quant = args.quant_dir
    meta = os.path.join(quant, "refft_quantization_metadata.json")
    pkg = SafeTensorsRepo(quant, quant_meta_path=meta)
    # Prefer quant for text; norms dense
    print(
        f"[dbg] C={C} H={cfg.hidden}→{cfg.hidden_pad} "
        f"hd={cfg.head_dim}→{cfg.head_dim_pad} heads={cfg.heads}",
        flush=True,
    )

    # --- pack layer0 (and layer1) WH-I4 into one blob ---
    w0 = pack_layer_weights(pkg, cfg, 0)
    w1 = pack_layer_weights(pkg, cfg, 1)
    print("[dbg] pad region on I4 codes:", flush=True)
    pad_analysis(cfg, w0)

    blob = bytearray()
    wmap0: dict[str, tuple[int, int]] = {}
    for proj in PROJ_ORDER:
        codes, sc = w0[proj]
        packed = pack_projection_wh_i4(codes, sc)
        wmap0[proj] = (0, len(blob))
        blob.extend(packed)
    wmap1: dict[str, tuple[int, int]] = {}
    for proj in PROJ_ORDER:
        codes, sc = w1[proj]
        packed = pack_projection_wh_i4(codes, sc)
        wmap1[proj] = (0, len(blob))
        blob.extend(packed)
    weight_blob = bytes(blob)
    print(f"[dbg] weight blob {len(weight_blob) / 1e6:.2f} MB", flush=True)

    # Host inputs — embed_ids returns f16 bit patterns as uint16 [T, Hp]
    resid_bits = embed_ids(pkg, cfg, ids)
    resid = f16_to_f32(np.asarray(resid_bits, dtype=np.uint16).reshape(-1)).reshape(
        C, cfg.hidden_pad
    )

    # pad region of residual (last H_pad-H) should be 0
    Hn, Hp = cfg.hidden, cfg.hidden_pad
    print(
        f"[pad] resid native absmean={float(np.mean(np.abs(resid[:, :Hn]))):.4e} "
        f"pad absmean={float(np.mean(np.abs(resid[:, Hn:]))):.4e} "
        f"pad_nz={int(np.count_nonzero(resid[:, Hn:]))}",
        flush=True,
    )

    g_in0 = rms_gamma_pad(
        pkg.f32("model.text_model.layers.0.input_layernorm.weight").astype(np.float32),
        Hn,
        Hp,
    )
    g_post0 = rms_gamma_pad(
        pkg.f32("model.text_model.layers.0.post_attention_layernorm.weight").astype(
            np.float32
        ),
        Hn,
        Hp,
    )
    g_in1 = rms_gamma_pad(
        pkg.f32("model.text_model.layers.1.input_layernorm.weight").astype(np.float32),
        Hn,
        Hp,
    )
    print(
        f"[pad] gamma_in0 pad absmean={float(np.mean(np.abs(g_in0[Hn:]))):.3e} "
        f"(expect ~0; rms mean-length corrected)",
        flush=True,
    )

    rope_bits = fill_rope_table(
        C, cfg.head_dim_pad, cfg.rope_theta, logical_head_dim=cfg.head_dim
    )
    rope_tab = f16_to_f32(rope_bits.reshape(-1)).reshape(C, cfg.head_dim_pad)
    # RoPE-interleave: cos at [0:32], sin at [64:96] for hd=64, pad=128.
    print(
        f"[pad] rope table cos[:4]={rope_tab[0, :4]} "
        f"sin@64={rope_tab[0, 64:68]} (logical freqs, interleave pad)",
        flush=True,
    )

    stages = (
        args.stage.split(",")
        if args.stage != "all"
        else [
            "pad",
            "rmsnorm",
            "q_linear",
            "q_rope",
            "sdpa",
            "l1_q",
        ]
    )

    # Host reference path for L0 attn pieces
    n0 = host_rmsnorm(resid, g_in0)
    au, asc = host_quant_u8_signed_zp128(n0)
    q_lin = host_linear_i4(au, asc, *w0["q"])
    q_rope = host_rope(q_lin, rope_tab, cfg.heads, cfg.head_dim_pad)
    k_lin = host_linear_i4(au, asc, *w0["k"])
    k_rope = host_rope(k_lin, rope_tab, cfg.heads, cfg.head_dim_pad)
    v_lin = host_linear_i4(au, asc, *w0["v"])
    scale = sdpa_softmax_scale(cfg.head_dim)
    attn, dens, maxs = host_sdpa_causal(
        q_rope, k_rope, v_lin, cfg.heads, cfg.head_dim_pad, scale
    )

    print("\n=== HOST SDPA den (layer0, padded geom) ===", flush=True)
    print(
        f"  dens min/mean/max = {dens.min():.6e} / {dens.mean():.6e} / {dens.max():.6e}",
        flush=True,
    )
    print(f"  dens==0 count = {int(np.sum(dens == 0))} / {dens.size}", flush=True)
    print(f"  max_scores min/max = {maxs.min():.4f} / {maxs.max():.4f}", flush=True)
    stats_tensor("host_q_rope", q_rope, cfg.heads, cfg.head_dim, cfg.head_dim_pad)
    stats_tensor("host_attn", attn, cfg.heads, cfg.head_dim, cfg.head_dim_pad)

    # Native (no pad) den check for comparison
    print("\n=== HOST SDPA den (layer0, NATIVE hd=64 no pad) ===", flush=True)

    # rebuild native weights i4 without pad
    def native_proj(pkg, layer, proj):
        name = {
            "q": "self_attn.q_proj.weight",
            "k": "self_attn.k_proj.weight",
            "v": "self_attn.v_proj.weight",
        }[proj]
        w = pkg.f32(f"model.text_model.layers.{layer}.{name}")
        if proj in ("k", "v"):
            w = expand_gqa_weight(w, cfg.kv_heads, cfg.head_dim, cfg.group)
        codes, sc = quant_i4_per_channel(w)
        return codes, sc

    resid_n = resid[:, : cfg.hidden]
    g_n = g_in0[: cfg.hidden]
    n0n = host_rmsnorm(resid_n, g_n)
    au_n, asc_n = host_quant_u8_signed_zp128(n0n)
    wq_n, wk_n, wv_n = (
        native_proj(pkg, 0, "q"),
        native_proj(pkg, 0, "k"),
        native_proj(pkg, 0, "v"),
    )
    qn = host_linear_i4(au_n, asc_n, *wq_n)
    kn = host_linear_i4(au_n, asc_n, *wk_n)
    vn = host_linear_i4(au_n, asc_n, *wv_n)
    rope_n = f16_to_f32(
        fill_rope_table(C, cfg.head_dim, cfg.rope_theta).reshape(-1)
    ).reshape(C, cfg.head_dim)
    qn = host_rope(qn, rope_n, cfg.heads, cfg.head_dim)
    kn = host_rope(kn, rope_n, cfg.heads, cfg.head_dim)
    attn_n, dens_n, maxs_n = host_sdpa_causal(
        qn, kn, vn, cfg.heads, cfg.head_dim, 1.0 / math.sqrt(cfg.head_dim)
    )
    print(
        f"  dens min/mean/max = {dens_n.min():.6e} / {dens_n.mean():.6e} / {dens_n.max():.6e}",
        flush=True,
    )
    print(f"  dens==0 count = {int(np.sum(dens_n == 0))} / {dens_n.size}", flush=True)

    if "pad" in stages and set(stages) == {"pad"}:
        pkg.close()
        return 0

    # --- VISA compares ---
    DUMP = 256 * 1024  # dump region start in IO
    io_bytes = max(DUMP + C * cfg.q_width_pad * 2 + C * Hp * 2 + 65536, 1 << 20)
    cache_bytes = 512 * 1024

    dev = Device(args.host, args.port)
    try:
        sb = make_session(dev, weight_blob, io_bytes, cache_bytes)

        def io_resid_gamma_rope():
            buf = bytearray(io_bytes)
            buf[0 : C * Hp * 2] = _f32_to_f16_bytes(resid)
            buf[C * Hp * 2 : C * Hp * 2 + Hp * 2] = _f32_to_f16_bytes(g_in0)
            buf[
                C * Hp * 2 + Hp * 2 : C * Hp * 2 + Hp * 2 + C * cfg.head_dim_pad * 2
            ] = rope_bits.tobytes()
            return bytes(buf)

        if "rmsnorm" in stages:
            print("\n=== VISA vs HOST: rmsnorm ===", flush=True)
            img = build_dump_rmsnorm(cfg, C, DUMP)
            io = bytearray(io_bytes)
            io[0 : C * Hp * 2] = _f32_to_f16_bytes(resid)
            io[C * Hp * 2 : C * Hp * 2 + Hp * 2] = _f32_to_f16_bytes(g_in0)
            out = run_image(sb, img, bytes(io))
            cmp_f16("rmsnorm", out[DUMP : DUMP + C * Hp * 2], n0, C * Hp)

        if "q_linear" in stages:
            print("\n=== VISA vs HOST: Q linear (after rms+quant) ===", flush=True)
            page, off = wmap0["q"]
            img = build_dump_q_linear(cfg, C, page, off, DUMP)
            io = bytearray(io_bytes)
            io[0 : C * Hp * 2] = _f32_to_f16_bytes(resid)
            io[C * Hp * 2 : C * Hp * 2 + Hp * 2] = _f32_to_f16_bytes(g_in0)
            out = run_image(sb, img, bytes(io))
            cmp_f16(
                "q_linear",
                out[DUMP : DUMP + C * cfg.q_width_pad * 2],
                q_lin,
                C * cfg.q_width_pad,
                pad_hint=(cfg.heads, cfg.head_dim, cfg.head_dim_pad),
            )

        if "q_rope" in stages:
            print("\n=== VISA vs HOST: Q after RoPE ===", flush=True)
            page, off = wmap0["q"]
            img = build_dump_q_rope(cfg, C, page, off, DUMP)
            out = run_image(sb, img, io_resid_gamma_rope())
            cmp_f16(
                "q_rope",
                out[DUMP : DUMP + C * cfg.q_width_pad * 2],
                q_rope,
                C * cfg.q_width_pad,
                pad_hint=(cfg.heads, cfg.head_dim, cfg.head_dim_pad),
            )

        if "sdpa" in stages:
            print("\n=== VISA vs HOST: SDPA out (layer0) ===", flush=True)
            for what in ("q", "k", "v", "attn"):
                img = build_dump_sdpa(cfg, C, wmap0, DUMP, dump_what=what)
                out = run_image(sb, img, io_resid_gamma_rope())
                host_t = {"q": q_rope, "k": k_rope, "v": v_lin, "attn": attn}[what]
                n = host_t.size
                cmp_f16(
                    f"sdpa_{what}",
                    out[DUMP : DUMP + n * 2],
                    host_t,
                    n,
                    pad_hint=(cfg.heads, cfg.head_dim, cfg.head_dim_pad)
                    if what != "v"
                    else (cfg.heads, cfg.head_dim, cfg.head_dim_pad),
                )

        if "l1_q" in stages:
            print("\n=== VISA vs HOST: after L0 full → L1 Q rope ===", flush=True)
            # IO: resid | rope | norms(in0,post0,in1 + pad)
            io = bytearray(io_bytes)
            off = 0
            io[off : off + C * Hp * 2] = _f32_to_f16_bytes(resid)
            off += C * Hp * 2
            io[off : off + C * cfg.head_dim_pad * 2] = rope_bits.tobytes()
            off += C * cfg.head_dim_pad * 2
            for g in (g_in0, g_post0, g_in1):
                io[off : off + Hp * 2] = _f32_to_f16_bytes(g)
                off += Hp * 2
            # final dummy
            io[off : off + Hp * 2] = _f32_to_f16_bytes(np.ones(Hp, dtype=np.float32))

            host_ref = host_layer0_then_l1_q(
                resid, g_in0, g_post0, g_in1, rope_tab, w0, w1, cfg, C
            )
            print(
                "  HOST dens0 zero?",
                int(np.sum(host_ref["dens0"] == 0)),
                "dens1 zero?",
                int(np.sum(host_ref["dens1"] == 0)),
                f"dens1 min={host_ref['dens1'].min():.4e} max={host_ref['dens1'].max():.4e}",
                flush=True,
            )
            stats_tensor("host_resid_l0", host_ref["resid_l0"])
            stats_tensor(
                "host_q1", host_ref["q1"], cfg.heads, cfg.head_dim, cfg.head_dim_pad
            )

            img = build_two_layer_to_l1_q(cfg, C, wmap0, wmap1, DUMP)
            try:
                out = run_image(sb, img, bytes(io))
                qw = cfg.q_width_pad
                cmp_f16(
                    "l1_q_rope",
                    out[DUMP : DUMP + C * qw * 2],
                    host_ref["q1"],
                    C * qw,
                    pad_hint=(cfg.heads, cfg.head_dim, cfg.head_dim_pad),
                )
                cmp_f16(
                    "resid_after_l0",
                    out[DUMP + C * qw * 2 : DUMP + C * qw * 2 + C * Hp * 2],
                    host_ref["resid_l0"],
                    C * Hp,
                )
            except Exception as e:
                print(f"  VISA l1_q FAIL: {e}", flush=True)
                print(
                    "  (If kErrDiv here, failure is at L0 SDPA or L1 path; "
                    "host dens1 zeros={})".format(int(np.sum(host_ref["dens1"] == 0))),
                    flush=True,
                )

        print("\n[dbg] done", flush=True)
        return 0
    finally:
        dev.close()
        pkg.close()


if __name__ == "__main__":
    raise SystemExit(main())
