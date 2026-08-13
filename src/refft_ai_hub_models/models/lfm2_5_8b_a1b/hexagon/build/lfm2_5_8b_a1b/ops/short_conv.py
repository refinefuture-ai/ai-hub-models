# Copyright 2026 REFFT authors.
"""LFM2.5 short causal depthwise-conv mixer (composition of shared ops).

Uses qwen3 linear (DeepK) + residual + native f16 VZip MUL/ADD. Not a new
opcode — LFM-specific graph composition only.

Multi-HTP (``device_world>1``): **channel-TP**
  * ``in_proj`` column-parallel over B||C||x channels (local N=3·H/world)
  * depthwise kernel + ring taps on local H_loc channels
  * ``out_proj`` row-parallel on K=H_loc → full-H partial, then F16 AllReduce
    SUM before residual (same contract as dense FFN / attn O)

Views only for B||C||x (``mid.slice``). Ring shift is two in-place moves then
write Bx into h2. No f32 convert staging for muls.
"""

from __future__ import annotations

import os

from refft.visa import (
    CollReduceOp,
    DType,
    MemRef,
    ProgramBuilder,
    VZipOp,
    io_ref,
    weight_ref,
)

from refft.hexagon.ops import emit_quant_u8_ah, emit_residual_add
from refft.hexagon.ops.linear.hmx_u8i4_deepk import emit_linear_u8i4_deepk_dualacc
from refft.hexagon.ops.linear.layout import ah_act_bytes


def emit_short_conv_mixer(
    b: ProgramBuilder,
    resid: MemRef,
    nrm: MemRef,
    *,
    H: int,
    Hp: int,
    ah: MemRef,
    tmp: MemRef,
    mix: MemRef,
    ring: MemRef,
    ker: MemRef,
    t0: MemRef,
    t1: MemRef,
    t2: MemRef,
    in_page: int,
    in_off: int,
    out_page: int,
    out_off: int,
    ker_page: int,
    ker_off: int,
    ring_io_off: int,
    device_world: int = 1,
    apply_tp_reduce: bool = True,
    out_partial: MemRef | None = None,
) -> None:
    """One short-conv token-mixer step + residual (or TP partial) into ``resid``.

    ``device_world>1`` uses channel-TP: local channel count ``H_loc = H // world``.
    Ring IO slot still starts at ``ring_io_off``; only the leading
    ``3 * H_loc * 2`` bytes are read/written (per-rank private IO page).
    """
    world = max(1, int(device_world))
    conv_tp = world > 1
    if conv_tp:
        raw_env = os.environ.get("LFM25_CONV_CHANNEL_TP", "1").strip()
        conv_tp = raw_env not in ("0", "false", "False", "no", "off")
    if conv_tp:
        if (int(H) % world) != 0:
            raise ValueError(
                f"emit_short_conv_mixer: H={H} not divisible by world={world}"
            )
        H_loc = int(H) // world
        tp_world = world
    else:
        H_loc = int(H)
        tp_world = 1

    emit_quant_u8_ah(b, ah, nrm, 1, Hp)
    mid_n = 3 * H_loc
    mid_np = ((mid_n + 31) // 32) * 32
    mid = tmp.resized(mid_np * 2)
    need_ah = ah_act_bytes(1, Hp)
    scales = ah.slice(need_ah, 1 * 4)
    emit_linear_u8i4_deepk_dualacc(
        b, mid, ah.resized(need_ah), scales, 1, Hp, mid_np, in_page, in_off
    )

    hl2 = H_loc * 2
    B = mid.slice(0, hl2)
    C = mid.slice(hl2, hl2)
    X = mid.slice(2 * hl2, hl2)

    ring_bytes = 3 * hl2
    h0 = ring.slice(0, hl2)
    h1 = ring.slice(hl2, hl2)
    h2 = ring.slice(2 * hl2, hl2)
    b.dma_async(23, ring.resized(ring_bytes), io_ref(0, ring_io_off, ring_bytes))
    b.dma_wait(23)
    # Overlapping left-shift; insert Bx = B*X into h2 (native f16 mul).
    b.memcpy(h0, h1)
    b.memcpy(h1, h2)
    b.vzip(VZipOp.MUL, h2, B, X, H_loc, DType.F16)
    b.dma_async(24, io_ref(0, ring_io_off, ring_bytes), ring.resized(ring_bytes))
    b.dma_wait(24)

    b.dma_async(25, ker.resized(ring_bytes), weight_ref(ker_page, ker_off, ring_bytes))
    b.dma_wait(25)
    b.vzip(VZipOp.MUL, t0.resized(hl2), ker.slice(0, hl2), h0, H_loc, DType.F16)
    b.vzip(VZipOp.MUL, t1.resized(hl2), ker.slice(hl2, hl2), h1, H_loc, DType.F16)
    b.vzip(VZipOp.MUL, t2.resized(hl2), ker.slice(2 * hl2, hl2), h2, H_loc, DType.F16)
    acc = mix.resized(hl2)
    b.vzip(VZipOp.ADD, acc, t0.resized(hl2), t1.resized(hl2), H_loc, DType.F16)
    b.vzip(VZipOp.ADD, acc, acc, t2.resized(hl2), H_loc, DType.F16)
    # y = C * acc into former X region of mid (X already consumed into h2).
    y = mid.slice(2 * hl2, hl2)
    b.vzip(VZipOp.MUL, y, C, acc, H_loc, DType.F16)

    emit_quant_u8_ah(b, ah, y, 1, H_loc)
    need_ah_y = ah_act_bytes(1, H_loc)
    scales_y = ah.slice(need_ah_y, 1 * 4)
    if tp_world > 1 and not apply_tp_reduce:
        if out_partial is None:
            raise ValueError(
                "emit_short_conv_mixer: apply_tp_reduce=False needs out_partial"
            )
        out = out_partial.resized(H * 2)
        emit_linear_u8i4_deepk_dualacc(
            b, out, ah.resized(need_ah_y), scales_y, 1, H_loc, Hp, out_page, out_off
        )
        return

    out = mix.resized(Hp * 2)
    emit_linear_u8i4_deepk_dualacc(
        b, out, ah.resized(need_ah_y), scales_y, 1, H_loc, Hp, out_page, out_off
    )

    if tp_world > 1 and apply_tp_reduce:
        b.device_collective_all_reduce(
            out.resized(H * 2), out.resized(H * 2), H * 2, DType.F16, CollReduceOp.SUM
        )
        emit_residual_add(b, resid, resid, out.resized(H * 2), H)
    else:
        emit_residual_add(b, resid, resid, out.resized(H * 2), H)
