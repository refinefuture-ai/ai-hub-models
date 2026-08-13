#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Capture TRACE for LFM MoE topk SwiGLU; render with misc/plot_timeline.py.

TRACE contract (engine/htp/ir/common/trace_contract.h + misc/trace_labels.py):
  * DMA: dma_trace_id(src, seq) on Even/Odd by depth-2 slot; thread stamped
  * Compute: kScope* on HVX0..3 / HMX; thread stamped via RankTraceBridge
  * HTML: only misc/plot_timeline.py (no ad-hoc dual-axis packing)

    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python3 -m lfm2_5_8b_a1b.benches.trace_moe_timeline \\
        --host 10.10.0.151 --port 5601 \\
        --engines hvx-tp,hvx-ep,hmx \\
        --out reports/moe_timeline.json \\
        --html reports/moe_timeline.html

Outputs always land under the **repo-root** ``reports/`` directory (never
under ``python/`` or other source trees). Relative ``--out``/``--html`` are
resolved against the repo root, not the process cwd.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
_SRC = _PY / "src"
_MISC = _PY / "misc"
# benches → lfm25 → models → python → hexagon → native → refft → repo root
_REPO_ROOT = _HERE.parents[6]
_REPORTS_DIR = _REPO_ROOT / "reports"
for p in (str(_SRC), str(_PY), str(_MISC)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _resolve_report_path(path_str: str) -> Path:
    """Map relative report paths to repo-root; keep absolute paths as-is."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    # "reports/foo" or "foo" → always under repo-root/reports when relative.
    parts = p.parts
    if parts and parts[0] == "reports":
        return _REPO_ROOT / p
    return _REPORTS_DIR / p


from refft.client import Device  # noqa: E402
from lfm2_5_8b_a1b.trace_labels import (  # noqa: E402
    is_dma_unit,
    normalize_raw_event,
    unit_of,
)

from lfm2_5_8b_a1b.benches.common import (  # noqa: E402
    I_MOE,
    KTOP,
    MOE_TP_COL_SHARD_WORLD,
    H,
    expert_bank_bytes,
    fake_expert_bank,
)
from lfm2_5_8b_a1b.benches.moe_phases import (  # noqa: E402
    format_linear_dtype_table,
    format_silu_quant_line,
    summarize_silu_quant,
)
from refft import visa  # noqa: E402

# TRACE records PCYCLES (dispatch installs PCyclesNow), not qtimer.
CORE_HZ = 1_420_000_000
# Per-strip DMA + MMA + epi; headroom for scopes and the VM opcode bar.
TRACE_CAP = 16384

_OPNAMES = {int(o): o.name.lower() for o in visa.Opcode}


def _seed_router_logits_bias(
    n_experts: int, preferred_ids: list[int] | None = None
) -> bytes:
    """f16 logits[E] || f32 bias[E] so device top-k prefers preferred_ids."""
    import struct as st

    E = int(n_experts)
    pref = preferred_ids if preferred_ids is not None else list(range(min(4, E)))
    # High logits on preferred experts; bias zero → sigmoid ranks them first.
    logits = [0.0] * E
    for i, e in enumerate(pref):
        if 0 <= e < E:
            logits[e] = 8.0 - 0.1 * i
    bias_off = (E * 2 + 3) & ~3
    buf = bytearray(bias_off + E * 4)
    for i, v in enumerate(logits):
        st.pack_into("<e", buf, i * 2, float(v))
    for i in range(E):
        st.pack_into("<f", buf, bias_off + i * 4, 0.0)
    return bytes(buf)


def _parse_variant(key: str) -> tuple[str, str]:
    k = key.strip().lower()
    if k in ("hmx", "hvx"):
        return k, "tp"
    if k.startswith("hvx-"):
        return "hvx", k.split("-", 1)[1]
    if k.startswith("hmx"):
        return "hmx", "tp"
    raise ValueError(f"unknown variant {key!r}; use hvx-tp,hvx-ep,hmx")


def capture(
    host: str,
    port: int,
    variant: str,
    *,
    n_experts: int = 4,
    iters_warmup: int = 1,
) -> dict[str, Any]:
    engine, parallel = _parse_variant(variant)
    stride = expert_bank_bytes(H, I_MOE)
    # HVX-TP requires AP col-shard-packed down w2 (same contract as moe_bench).
    tp_pack = engine == "hvx" and parallel == "tp"
    bank = b"".join(
        fake_expert_bank(
            H,
            I_MOE,
            seed=e + 1,
            down_tp_world=MOE_TP_COL_SHARD_WORLD if tp_pack else None,
        )
        for e in range(n_experts)
    )
    router_bytes = _seed_router_logits_bias(
        n_experts, list(range(min(KTOP, n_experts)))
    )

    router_off = 0
    router_pad = (128 - (len(router_bytes) % 128)) % 128
    trace_off = (router_off + len(router_bytes) + router_pad + 127) & ~127
    io_need = trace_off + TRACE_CAP * visa.TRACE_BYTES + 256
    io_size = max(io_need, 1 << 20)

    dev = Device(host, port, timeout=120)
    dev.runtime_config(native=16 << 20, cache=8 << 20, io=max(io_size, 8 << 20))
    ctx = dev.create_context(
        weight_pages=[bank], io_bytes=max(io_size, 8 << 20), cache_bytes=0
    )

    b = visa.ProgramBuilder(8 << 20)
    b.reserve_trace(trace_off, TRACE_CAP)
    act = b.frame.alloc_bytes(H * 2, "act")
    mix = b.frame.alloc_bytes(H * 2, "mix")
    router_scr = b.frame.alloc_bytes(len(router_bytes), "router_in")
    b.dma_async(9, router_scr, visa.io_ref(0, router_off, len(router_bytes)))
    b.dma_wait(9)
    b.fused_moe(
        mix,
        act,
        router_scr,
        hidden_size=H,
        intermediate_size=I_MOE,
        top_k=KTOP,
        num_experts=n_experts,
        weight_page=0,
        expert0_base=0,
        expert_stride=stride,
        parallel=parallel,
        engine=engine,
        norm_topk_prob=True,
    )
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    prog = b.finish()

    io_img = bytearray(io_size)
    io_img[router_off : router_off + len(router_bytes)] = router_bytes

    wall_us = None
    io_out = b""
    for i in range(iters_warmup + 1):
        t0 = time.perf_counter()
        out = ctx.run(prog, bytes(io_img))
        wall = (time.perf_counter() - t0) * 1e6
        if isinstance(out, (list, tuple)):
            out = out[0]
        if i >= iters_warmup:
            wall_us = wall
            io_out = out

    events_raw = visa.parse_trace(io_out, trace_off, TRACE_CAP)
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
            core_hz=CORE_HZ,
            opcode_names=_OPNAMES,
        )
        if row is not None:
            rows.append(row)

    totals: dict[str, float] = {}
    for r in rows:
        totals[r["op"]] = totals.get(r["op"], 0.0) + float(r["d_us"])

    try:
        dev.free(ctx.id)
        dev.close()
    except Exception:
        pass

    n_dma = sum(1 for r in rows if is_dma_unit(r["lane"]))
    silu_q = summarize_silu_quant(rows, wall_us=wall_us)
    return {
        "name": f"moe_topk_{variant}",
        "meta": {
            "variant": variant,
            "engine": engine,
            "parallel": parallel if engine == "hvx" else "serial",
            "H": H,
            "I": I_MOE,
            "top_k": KTOP,
            "n_experts_bank": n_experts,
            "wall_us": wall_us,
            "core_hz": CORE_HZ,
            "trace_events": len(rows),
            "dma_events": n_dma,
            "weight_mb": len(bank) / 1e6,
            "silu_mul_quant": silu_q,
        },
        "events": rows,
        "phase_us": dict(sorted(totals.items(), key=lambda kv: -kv[1])),
        "silu_mul_quant": silu_q,
    }


def _render_html(json_path: Path, html_path: Path) -> None:
    """Delegate to the sole renderer: misc/plot_timeline.py."""
    import plot_timeline  # noqa: WPS433 — same misc/ on path

    html_path.parent.mkdir(parents=True, exist_ok=True)
    plot_timeline.render(str(json_path), str(html_path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5601)
    ap.add_argument(
        "--engines", default="hvx-tp,hvx-ep,hmx", help="comma list: hvx-tp,hvx-ep,hmx"
    )
    ap.add_argument("--out", default="reports/moe_timeline.json")
    ap.add_argument("--html", default="reports/moe_timeline.html")
    ap.add_argument("--n-experts", type=int, default=4)
    a = ap.parse_args()

    print(format_linear_dtype_table())
    variants = [v.strip() for v in a.engines.split(",") if v.strip()]
    timelines = []
    for v in variants:
        print(f"[moe_trace] capturing {v} …")
        tl = capture(a.host, a.port, v, n_experts=a.n_experts)
        print(
            f"  events={tl['meta']['trace_events']} "
            f"dma={tl['meta']['dma_events']} "
            f"wall_us={tl['meta']['wall_us']:.0f}"
        )
        print(f"  {format_silu_quant_line(tl.get('silu_mul_quant') or {})}")
        # Top phases for a quick console view (same names as plot_timeline).
        for name, us in list(tl["phase_us"].items())[:8]:
            print(f"    {us:8.1f} us  {name}")
        timelines.append(tl)

    out = {
        "title": "LFM25 MoE topk SwiGLU TRACE",
        "qtimer_hz": CORE_HZ,  # events already carry s_us; plot accepts either
        "core_hz": CORE_HZ,
        "timelines": timelines,
    }
    out_path = _resolve_report_path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[moe_trace] wrote {out_path}")

    if a.html:
        html_path = _resolve_report_path(a.html)
        print(f"[moe_trace] rendering via plot_timeline → {html_path}")
        _render_html(out_path, html_path)
        print(f"[moe_trace] wrote {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
