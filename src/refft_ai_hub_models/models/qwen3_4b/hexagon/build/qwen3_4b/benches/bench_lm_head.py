#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench DSP lm_head argmax; sweep tile×threads; fit full-vocab cost.

    PYTHONPATH=.../visa/python/src:.../visa/python \\
      python3 -m qwen3_4b.benches.bench_lm_head \\
        --host 10.10.0.151 --port 5599
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_HERE.parent.parent.parent / "src"),
    str(_HERE.parent.parent.parent),
]

from qwen3_4b.benches.common import (  # noqa: E402
    QTIMER_HZ,
    connect,
)
from qwen3_4b.config import HIDDEN, VOCAB  # noqa: E402
from qwen3_4b.ops.lm_head import (  # noqa: E402
    DEFAULT_THREADS,
    DEFAULT_TILE_ROWS,
    emit_lm_head_argmax,
)

from refft import visa  # noqa: E402


def _measure(host, port, v, tile, thr, cw, iters=4):
    if v % tile:
        return -1.0
    k = HIDDEN
    # VTCM guard for tile-TP dual slots.
    if thr * 2 * tile * k > 6 << 20:
        return -1.0
    w = bytearray(v * k + v * 2)
    for i in range(0, len(w), 64):
        w[i] = (i * 13) & 0xFF
    dev, ctx = connect(host, port, weight_pages=[bytes(w)], io_bytes=4 << 20)
    ctr_slots = visa.PROF_KERNEL_END
    b = visa.ProgramBuilder(8 << 20)
    b.profile_mark(visa.PROF_COMPUTE)
    h = b.frame.alloc_bytes(k * 2, "h")
    try:
        emit_lm_head_argmax(
            b, 40, h, k, 0, 0, v * k, v, tile_rows=tile, threads=thr, compute_threads=cw
        )
    except Exception as e:
        print(f"  build fail: {e}")
        try:
            dev.close()
        except Exception:
            pass
        return -1.0
    b.profile_mark(visa.PROFILE_WHOLE_PROGRAM)
    b.reserve_profile_slots(ctr_slots)
    b.set_profile_io_offset(0)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    prog = b.finish()
    io = bytes(max(ctr_slots * visa.PROFILE_BYTES + 64, 4096))
    best = None
    for i in range(1 + iters):
        try:
            out = ctx.run(prog, io)
            if isinstance(out, (list, tuple)):
                out = out[0]
        except Exception as e:
            print(f"  run fail: {e}")
            best = None
            break
        ctr = visa.parse_profile(out, 0, ctr_slots)
        cyc = int(ctr[visa.PROF_COMPUTE].cycles) if len(ctr) > visa.PROF_COMPUTE else 0
        if cyc <= 0 and ctr:
            cyc = int(ctr[0].cycles)
        if cyc > 0 and i >= 1 and (best is None or cyc < best):
            best = cyc
    try:
        dev.free(ctx.id)
        dev.close()
    except Exception:
        pass
    return (best or 0) / QTIMER_HZ * 1e6 if best else -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    if a.smoke:
        b = visa.ProgramBuilder(4 << 20)
        h = b.frame.alloc_bytes(HIDDEN * 2, "h")
        emit_lm_head_argmax(
            b,
            40,
            h,
            HIDDEN,
            0,
            0,
            1024 * HIDDEN,
            1024,
            DEFAULT_TILE_ROWS,
            DEFAULT_THREADS,
        )
        b.halt()
        print(
            f"[smoke] LmHead tile={DEFAULT_TILE_ROWS} thr={DEFAULT_THREADS}: "
            f"{len(b.finish())} B"
        )
        return 0

    proxies = (2048, 4096, 8192)
    tiles = (128, 256, 512)
    thr_cw = ((1, 1), (1, 2), (2, 1), (4, 1))
    rows = []
    print(f"[bench_lm_head] host={a.host}:{a.port}", flush=True)
    print(f"{'v':>6} {'tile':>5} thr cw {'us':>9} {'full_ms':>8}", flush=True)
    for tile in tiles:
        for thr, cw in thr_cw:
            for v in proxies:
                us = _measure(a.host, a.port, v, tile, thr, cw, a.iters)
                full = us * (VOCAB / v) / 1000.0 if us > 0 else -1
                print(
                    f"{v:6d} {tile:5d} {thr:3d} {cw:2d} {us:9.1f} {full:8.2f}",
                    flush=True,
                )
                rows.append(
                    dict(v=v, tile=tile, thr=thr, cw=cw, us=us, full_ms_scale=full)
                )

    # Linear fit per (tile,thr,cw)
    from collections import defaultdict

    by = defaultdict(list)
    for r in rows:
        if r["us"] > 0:
            by[(r["tile"], r["thr"], r["cw"])].append((r["v"], r["us"]))
    fits = []
    print("\n[fit] full vocab a + b*V:", flush=True)
    for key, pts in by.items():
        if len(pts) < 2:
            continue
        pts = sorted(pts)
        v0, u0 = pts[0]
        v1, u1 = pts[-1]
        if v1 == v0:
            continue
        bcoef = (u1 - u0) / (v1 - v0)
        a0 = u0 - bcoef * v0
        est = (a0 + bcoef * VOCAB) / 1000.0
        fits.append(
            dict(
                tile=key[0],
                thr=key[1],
                cw=key[2],
                a_us=a0,
                b_us_per_row=bcoef,
                full_ms=est,
                pts=pts,
            )
        )
        print(
            f"  tile={key[0]} thr={key[1]} cw={key[2]}: "
            f"full={est:.2f}ms a={a0:.1f} b={bcoef:.5f}",
            flush=True,
        )
    fits.sort(key=lambda x: x["full_ms"])
    if fits:
        best = fits[0]
        print(
            f"\n[best] tile={best['tile']} thr={best['thr']} cw={best['cw']} "
            f"→ full≈{best['full_ms']:.2f} ms "
            f"(default tile={DEFAULT_TILE_ROWS} thr={DEFAULT_THREADS})",
            flush=True,
        )

    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rows, "fits": fits}, indent=2))
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
