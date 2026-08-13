#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Microbench FlashAttention phase split (Softmax vs HMX QK/PV vs load).

Standalone Scratch-f16 ``sdpa_flash_fp16`` with ``engine_timing`` so DSP
writes FlashPhase counters at ``PROF_FA_BASE+0..7``. No full model load.

Usage (visa_server already up)::

    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python -m smolvlm2.scripts.profile_sdpa_flash_phases \\
        --host 127.0.0.1 --port 5599 \\
        --cases 128@128,128@1024,128@4096,128@4096:base=3968

Cases: ``C@kv_len`` or ``C@kv_len:base=N`` (default base=0, causal).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2.modeling_smolvlm import (  # noqa: E402
    PROF_FA_BASE,
    PROF_FA_NAMES,
    PROF_QTIMER_TICKS,
    QTIMER_HZ,
)
from refft.client import Access, Device, PageRole  # noqa: E402
from refft.visa import (  # noqa: E402
    CAP_DMA_ASYNC,
    CAP_HMX,
    CAP_HVX,
    HVX_VEC_BYTES,
    PROF_KERNEL_END,
    PROFILE_WHOLE_PROGRAM,
    ProgramBuilder,
    parse_profile,
)
from refft.visa.program import UNUSED_REG  # noqa: E402

# SmolVLM text geometry (native GQA).
_HD = 64
_QH = 15
_KVH = 5


def _parse_cases(s: str) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        base = 0
        if ":base=" in part:
            main, b = part.split(":base=", 1)
            base = int(b)
            part = main
        c_s, kv_s = part.split("@", 1)
        c, kv = int(c_s), int(kv_s)
        if c <= 0 or kv < c + base:
            raise ValueError(f"bad case {part!r} base={base}")
        out.append((c, kv, base))
    return out


def _build_prog(c: int, kv_len: int, base_pos: int) -> bytes:
    qw = _QH * _HD
    kvw = _KVH * _HD
    q_bytes = c * qw * 2
    kv_half = kv_len * kvw * 2
    # Frame: Q + [K|V] + Y + headroom for FA VTCM carve inside Machine.
    scratch = max(12 << 20, q_bytes + 2 * kv_half + q_bytes + (4 << 20))
    b = ProgramBuilder(scratch)
    b.require_caps(CAP_DMA_ASYNC | CAP_HVX | CAP_HMX)
    q = b.frame.alloc_bytes(q_bytes, "q")
    kv = b.frame.alloc_bytes(2 * kv_half, "kv", align=HVX_VEC_BYTES)
    y = b.frame.alloc_bytes(q_bytes, "y")
    scale = 1.0 / math.sqrt(float(_HD))
    b.load_gpr_f32(3, scale)
    base_gpr = UNUSED_REG
    if base_pos > 0:
        base_gpr = 14
        b.load_gpr(base_gpr, base_pos)
    # Profile: whole → FA phases (engine_timing) → whole.
    b.reserve_profile_slots(PROF_KERNEL_END)
    b.profile_mark(0)
    b.sdpa_flash_fp16(
        y,
        q,
        kv,
        c,
        _HD,
        _QH,
        _KVH,
        scale_gpr=3,
        base_pos_gpr=base_gpr,
        causal=True,
        engine_timing=True,
    )
    b.profile_mark(PROFILE_WHOLE_PROGRAM)
    # Profile counters live in IO; offset after a small pad.
    b.set_profile_io_offset(4096)
    b.halt()
    return b.finish()


def _run_one(
    dev: Device, c: int, kv_len: int, base_pos: int, warmup: int, iters: int
) -> dict:
    image = _build_prog(c, kv_len, base_pos)
    sess = dev.session()
    io_sz = 4096 + PROF_KERNEL_END * 16 + 4096
    io_id = sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_sz)
    sess.page_map(io_id)
    sess.page_zero(io_id)
    w_id = sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, 4096)
    sess.page_map(w_id)
    sess.page_write(w_id, 0, b"\x00" * 4096)
    pid = sess.prog_register(image, io_id, [w_id])
    walls = []
    last_rows = []
    try:
        for i in range(warmup + iters):
            sess.page_write(io_id, 4096, b"\x00" * (PROF_KERNEL_END * 16))
            t0 = time.perf_counter()
            sess.prog_run(pid)
            dt_ms = (time.perf_counter() - t0) * 1e3
            if i >= warmup:
                walls.append(dt_ms)
                raw = sess.page_read(io_id, 4096, PROF_KERNEL_END * 16)
                ctrs = parse_profile(raw, 0, PROF_KERNEL_END)
                last_rows = ctrs
    finally:
        try:
            sess.prog_drop(pid)
        except Exception:
            pass
        for pg in (w_id, io_id):
            try:
                sess.page_unmap(pg)
                sess.free_page(pg)
            except Exception:
                pass

    # Prefer last iter counters (stable after warmup).
    fa = []
    fa_cyc = 0
    for i, name in enumerate(PROF_FA_NAMES):
        rid = PROF_FA_BASE + i
        cyc = int(last_rows[rid].cycles) if rid < len(last_rows) else 0
        fa_cyc += cyc
        fa.append({"name": name, "region": rid, "cycles": cyc})
    # Convert with QTIMER_HZ (MarkProfile uses m.now — qtimer on HTP path).
    for x in fa:
        x["ms"] = 1e3 * x["cycles"] / QTIMER_HZ
        x["pct_fa"] = (100.0 * x["cycles"] / fa_cyc) if fa_cyc else 0.0
    wall_mean = sum(walls) / len(walls) if walls else float("nan")
    return {
        "C": c,
        "kv_len": kv_len,
        "base_pos": base_pos,
        "wall_ms_mean": wall_mean,
        "fa_ms": 1e3 * fa_cyc / QTIMER_HZ if fa_cyc else 0.0,
        "phases": fa,
        "qtimer_ticks": (
            int(last_rows[PROF_QTIMER_TICKS].cycles)
            if PROF_QTIMER_TICKS < len(last_rows)
            else 0
        ),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument(
        "--cases",
        default="128@128,128@1024,128@4096,128@4096:base=3968",
        help="Comma list C@kv[:base=N]",
    )
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args(argv)

    cases = _parse_cases(args.cases)
    dev = Device(args.host, args.port)
    # Generous VTCM-side arenas for large Scratch FA.
    dev.runtime_config(native=64 << 20, cache=32 << 20, io=16 << 20)

    print(
        f"# FlashPhase microbench  geometry QH={_QH} KVH={_KVH} hd={_HD}",
        flush=True,
    )
    for c, kv, base in cases:
        r = _run_one(dev, c, kv, base, args.warmup, args.iters)
        print(
            f"\n=== C={r['C']} kv={r['kv_len']} base={r['base_pos']}  "
            f"wall={r['wall_ms_mean']:.2f} ms  fa_sum={r['fa_ms']:.2f} ms ===",
            flush=True,
        )
        print(f"{'phase':>14} {'ms':>8} {'%FA':>7}", flush=True)
        for p in sorted(r["phases"], key=lambda x: -x["ms"]):
            if p["ms"] < 0.001 and p["name"] not in ("fa_qk", "fa_softmax", "fa_pv"):
                continue
            print(
                f"{p['name']:>14} {p['ms']:8.3f} {p['pct_fa']:6.1f}%",
                flush=True,
            )
        # Dominant pair for next optim.
        top = sorted(r["phases"], key=lambda x: -x["ms"])[:3]
        print(
            "[top] " + ", ".join(f"{t['name']}={t['pct_fa']:.0f}%" for t in top),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
