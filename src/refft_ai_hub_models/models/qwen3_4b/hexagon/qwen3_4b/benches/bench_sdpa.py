#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench SDPA decode (int8 KV, GQA 32/8) at real short-prompt positions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HEXAGON = Path(__file__).resolve().parents[2]
if str(_HEXAGON) not in sys.path:
    sys.path.insert(0, str(_HEXAGON))

from qwen3_4b.benches.common import connect, time_op  # noqa: E402
from qwen3_4b.config import HEAD_DIM, KV_HEADS, KV_TILE, Q_HEADS  # noqa: E402
from refft.hexagon.ops import SDPA_PATH_FUSED_U8I8, emit_sdpa  # noqa: E402

from refft import visa  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    positions = [1, 16, 64, 127]
    cap = KV_TILE  # 128

    def make(pos):
        def emit(b):
            qw = Q_HEADS * HEAD_DIM
            kvw = KV_HEADS * HEAD_DIM
            q = b.frame.alloc_bytes(qw * 2, "q")
            y = b.frame.alloc_bytes(qw * 2, "y")
            # fused_u8i8 maps one layer pack: K_u8 | K_sc | V_u8 | V_sc
            layer_bytes = (2 * cap * kvw) + (2 * cap * KV_HEADS * 4)
            kv_pack = b.frame.alloc_bytes(layer_bytes, "kv")
            # Non-empty scale refs set kv_int8 so fused_u8i8 is selected.
            ks = b.frame.alloc_bytes(cap * KV_HEADS * 4, "ks")
            vs = b.frame.alloc_bytes(cap * KV_HEADS * 4, "vs")
            b.load_gpr(14, pos)
            b.load_gpr_f32(3, 1.0 / (HEAD_DIM**0.5))
            emit_sdpa(
                b,
                y,
                q,
                kv_pack,
                kv_pack,
                HEAD_DIM,
                Q_HEADS,
                KV_HEADS,
                1,
                scale_gpr=3,
                kv_tile=KV_TILE,
                base_pos_gpr=14,
                kv_capacity=cap,
                k_scale=ks,
                v_scale=vs,
                path=SDPA_PATH_FUSED_U8I8,
            )

        return emit

    if a.smoke:
        for pos in positions:
            b = visa.ProgramBuilder(8 << 20)
            make(pos)(b)
            b.halt()
            print(f"[smoke] SdpaDecode_pos{pos}: {len(b.finish())} B")
        return

    # Scratch must fit dual-buffer staging × ranks (thr=2 default TP).
    dev, ctx = connect(a.host, a.port, io_bytes=4 << 20)
    for pos in positions:
        us = time_op(ctx, make(pos), iters=a.iters, warmup=2)
        print(f"[bench] SdpaDecode_GQA32x8_hd128_pos{pos}: {us:.1f} us", flush=True)
    try:
        dev.free(ctx.id)
    except Exception:
        pass
    dev.close()


if __name__ == "__main__":
    main()
