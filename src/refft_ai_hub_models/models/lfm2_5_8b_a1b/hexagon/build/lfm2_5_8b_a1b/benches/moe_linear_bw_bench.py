#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Isolate MoE Linear (HMX WH-I8 M=1) bandwidth — not full MoE e2e.

Shapes (LFM2.5 expert MLP)::

  gate/up : M=1  N=I=1792  K=H=2048   weight_bytes = N*K
  down    : M=1  N=H=2048  K=I=1792   weight_bytes = N*K

Method:
  * HMX FusedOneTokenMoE top_k=1 (one expert = gate+up+down only).
  * wall = dsp(op); TRACE scopes ``moe gemv gate|up|down`` for per-linear us.
  * GB/s = WH-I8 codes / us.

Transport: same DmaDepth2Engine on each HVX rank (Issue0/1 + Wait).

Usage::

  tasks/hexagon/v73/IQ-9075/visa/lfm25_moe/run_moe_linear_bw_bench.sh
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
sys.path[:0] = [str(_PY / "src"), str(_PY), str(_PY / "misc")]

from lfm2_5_8b_a1b.trace_labels import (  # noqa: E402
    SCOPES,
    normalize_raw_event,  # noqa: E402
    unit_of,
)

from lfm2_5_8b_a1b.benches.common import (  # noqa: E402
    CORE_HZ,
    I_MOE,
    SCRATCH,
    H,
    connect,
    expert_bank_bytes,
    fake_expert_bank,
    profile_dsp_us,
)
from lfm2_5_8b_a1b.benches.moe_phases import dma_gbps  # noqa: E402
from lfm2_5_8b_a1b.ops.moe import (  # noqa: E402
    emit_fused_one_token_moe,
    fused_moe_router_in_bytes,
)
from refft import visa  # noqa: E402

_TRACE_CAP = 1 << 16


def _seed_router_one_expert(n_experts: int) -> bytes:
    """Force SelectTopk → expert 0 (f16 logits || f32 bias)."""
    e = int(n_experts)
    buf = bytearray(fused_moe_router_in_bytes(e))
    for i in range(e):
        struct.pack_into("<e", buf, i * 2, 8.0 if i == 0 else 0.0)
    bias_off = (e * 2 + 3) & ~3
    for i in range(e):
        struct.pack_into("<f", buf, bias_off + i * 4, 0.0)
    return bytes(buf)


def bench_once(host: str, port: int, iters: int = 5) -> dict[str, Any]:
    n_bank = 4
    top_k = 1
    stride = expert_bank_bytes(H, I_MOE)
    bank = b"".join(fake_expert_bank(H, I_MOE, seed=e + 1) for e in range(n_bank))
    router = _seed_router_one_expert(n_bank)
    router_off = 0
    router_pad = (128 - (len(router) % 128)) % 128
    trace_off = (router_off + len(router) + router_pad + 127) & ~127
    io_size = max(trace_off + _TRACE_CAP * visa.TRACE_BYTES + 256, 8 << 20)
    row_b = H * 2

    dev, ctx = connect(
        host,
        port,
        weight_pages=[bank],
        io_bytes=io_size,
        native_bytes=16 << 20,
        cache_bytes=8 << 20,
    )
    b = visa.ProgramBuilder(SCRATCH)
    b.reserve_trace(trace_off, _TRACE_CAP)
    act = b.frame.alloc_bytes(row_b, "act")
    mix = b.frame.alloc_bytes(row_b, "mix")
    router_scr = b.frame.alloc_bytes(len(router), "router_in")
    b.dma_async(9, router_scr, visa.io_ref(0, router_off, len(router)))
    b.dma_wait(9)
    b.profile_mark(visa.PROF_COMPUTE)
    emit_fused_one_token_moe(
        b,
        mix,
        act,
        router_scr,
        hidden_size=H,
        intermediate_size=I_MOE,
        top_k=top_k,
        num_experts=n_bank,
        weight_page=0,
        expert0_base=0,
        expert_stride=stride,
        parallel="serial",
        engine="hmx",
    )
    b.profile_mark(visa.PROF_COMPUTE)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    prog = b.finish()
    io_img = bytearray(io_size)
    io_img[router_off : router_off + len(router)] = router

    try:
        walls: list[float] = []
        last_out = None
        for i in range(max(2, iters)):
            out = ctx.run(prog, bytes(io_img))
            if isinstance(out, (list, tuple)):
                out = out[0]
            last_out = out
            dsp, _ = profile_dsp_us(out)
            if dsp > 0 and i > 0:
                walls.append(dsp)
        wall = sum(walls) / len(walls) if walls else -1.0

        events_raw = visa.parse_trace(last_out, trace_off, _TRACE_CAP)
        work = [e for e in events_raw if unit_of(e.lane) < 0xF0 and e.start != 0]
        t0 = min((e.start for e in work), default=0)
        rows: list[dict] = []
        for e in events_raw:
            row = normalize_raw_event(
                e.lane,
                e.label,
                e.start,
                e.dur,
                t0=t0,
                core_hz=float(CORE_HZ),
            )
            if row is not None:
                rows.append(row)

        def sum_phase(substr: str) -> float:
            s = 0.0
            for r in rows:
                lab = str(r.get("op") or r.get("name") or "")
                if substr in lab:
                    s += float(r.get("d_us", r.get("us", 0.0)))
            return s

        gate_us = sum_phase("gemv gate")
        up_us = sum_phase("gemv up")
        down_us = sum_phase("gemv down")

        gate_b = I_MOE * H
        up_b = I_MOE * H
        down_b = H * I_MOE
        all_b = gate_b + up_b + down_b

        def lin(name: str, n: int, k: int, nbytes: int, us: float) -> dict:
            return {
                "linear": name,
                "N": n,
                "K": k,
                "weight_bytes": nbytes,
                "us": us,
                "GB/s": dma_gbps(nbytes, us) if us > 0 else -1.0,
            }

        return {
            "wall_us": wall,
            "wall_GB/s": dma_gbps(all_b, wall) if wall > 0 else -1.0,
            "weight_bytes_total": all_b,
            "linears": [
                lin("gate", I_MOE, H, gate_b, gate_us),
                lin("up", I_MOE, H, up_b, up_us),
                lin("down", H, I_MOE, down_b, down_us),
            ],
            "trace_events": len(rows),
            "scopes": SCOPES.get(0xF033, "moe gemv gate"),
        }
    finally:
        try:
            dev.free(ctx.id)
            dev.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    print(f"[moe_linear_bw] H={H} I={I_MOE} top_k=1  host={args.host}:{args.port}")
    print("  gate/up: M=1 N=I K=H | down: M=1 N=H K=I | WH-I8 × AH → f32")
    print("  DmaDepth2Engine per HVX rank (same engine class; dma[r] + dual slots)")
    r = bench_once(args.host, args.port, args.iters)
    wall = float(r["wall_us"])
    print(
        f"\n  one-expert wall=dsp(op) = {wall:.1f} us   "
        f"agg = {r['wall_GB/s']:.1f} GB/s  (codes={r['weight_bytes_total']})"
    )
    print(f"  {'linear':8s} {'N':>6} {'K':>6} {'MB':>8} {'us':>10} {'GB/s':>8}")
    for lin in r["linears"]:
        mb = lin["weight_bytes"] / 1e6
        us, gb = lin["us"], lin["GB/s"]
        us_s = f"{us:.1f}" if us > 0 else "n/a"
        gb_s = f"{gb:.1f}" if gb > 0 else "n/a"
        print(
            f"  {lin['linear']:8s} {lin['N']:6d} {lin['K']:6d} "
            f"{mb:8.2f} {us_s:>10} {gb_s:>8}"
        )
    if all(float(x["us"]) <= 0 for x in r["linears"]) and wall > 0:
        per = wall / 3.0
        gb = dma_gbps(r["weight_bytes_total"] // 3, per)
        print(
            f"\n  TRACE gemv empty — equal-split estimate ~{gb:.1f} GB/s "
            f"per linear ({per:.1f} us each)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
