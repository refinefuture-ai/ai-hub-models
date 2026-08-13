#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Capture SmolVLM prefill VISA TRACE → JSON + HTML timeline.

Uses :func:`build_prefill_program` with ``trace_cap`` and
``misc/plot_timeline.py`` (Nsight-style interactive HTML).

Usage (visa_server --runtime=htp already up)::

    PYTHONPATH=refft/native/hexagon/python/src:\\
               refft/native/hexagon/python \\
      python -m smolvlm2.scripts.trace_prefill_timeline \\
        --host 127.0.0.1 --port 5610 \\
        --fp_repo … --quant_dir … --layers 32 \\
        --sizes 14,36 --out-dir reports/smolvlm_prefill_timeline

Also emits a 1-layer zoom timeline (readable HMX/DMA bars for one layer).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
_SRC = _PY / "src"
_MISC = _PY / "misc"
for p in (str(_SRC), str(_PY), str(_MISC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from misc.plot_timeline import render as render_timeline_html  # noqa: E402
from smolvlm2.cli import encode_prompt  # noqa: E402
from smolvlm2.modeling_smolvlm import (  # noqa: E402
    build_prefill_program,
    create_model,
    embed_ids,
    make_layouts,
    pack_prefill_io,
)
from refft.client import Access, Device, PageRole  # noqa: E402

from refft import visa  # noqa: E402

# Full 32L prefill emits tens of thousands of ops; cap high enough for C=36.
DEFAULT_TRACE_CAP = 32768
QTIMER_HZ = 19_200_000

_OPNAMES = {int(o): o.name.lower() for o in visa.Opcode}


def _opname(label: int, lane: int) -> str:
    if lane in (visa.LANE_DMA_EVEN, visa.LANE_DMA_ODD):
        return f"dma[{label}]"
    return _OPNAMES.get(label, f"op[0x{label:04x}]")


def _events_from_blob(blob: bytes, trace_off: int, cap: int) -> list[dict]:
    raw = visa.parse_trace(blob, 0 if trace_off == 0 else 0, cap)
    # page_read returns just the trace region; offset is 0 in the blob.
    if not raw:
        # try with absolute off if full IO page was read
        raw = visa.parse_trace(blob, trace_off, cap)
    if not raw:
        return []
    t0 = min(e.start for e in raw)
    return [
        {
            "lane": e.lane,
            "label": e.label,
            "op": _opname(e.label, e.lane),
            "start": e.start - t0,
            "dur": e.dur,
        }
        for e in raw
    ]


def _summarize(events: Sequence[dict]) -> dict[str, Any]:
    if not events:
        return {"n": 0, "span_us": 0.0, "by_op_ms": {}}
    span = max(e["start"] + e["dur"] for e in events) / QTIMER_HZ * 1e6
    by: dict[str, float] = {}
    for e in events:
        us = e["dur"] / QTIMER_HZ * 1e6
        # Accumulate exclusive qtimer on each event (may overlap across lanes).
        key = e["op"]
        by[key] = by.get(key, 0.0) + us
    top = sorted(by.items(), key=lambda kv: -kv[1])[:20]
    return {
        "n": len(events),
        "span_us": span,
        "top_ops_us": [{"op": k, "us": v} for k, v in top],
    }


def _capture_one(
    model,
    *,
    C: int,
    layers: int,
    ids: Sequence[int],
    trace_cap: int,
    name: str,
) -> dict[str, Any]:
    """Build TRACE prefill for ``layers`` (may be < model.n_layers), run once."""
    cfg = model.cfg
    # Layout with only `layers` for a shorter program when zooming.
    n_layers = int(layers)
    lay = make_layouts(cfg, n_layers, C, model.max_new, kv_tokens=C + model.max_new)
    # Slice weight map to first n_layers.
    full_map = model._weight_map
    lay.weights = list(full_map[:n_layers])
    model._apply_lm_meta(lay)

    # IO: prefill payload + TRACE buffer past token_out (128-aligned).
    payload_end = lay.pf_token_out + 4
    trace_off = (payload_end + 127) & ~127
    trace_bytes = trace_cap * visa.TRACE_BYTES
    io_need = trace_off + trace_bytes
    # Use model IO page if large enough; else temp page.
    use_model_io = io_need <= model.io_bytes
    if use_model_io:
        io_id = model.io_id
        free_io = False
    else:
        io_id = model.sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_need)
        model.sess.page_map(io_id)
        free_io = True

    pf_img = build_prefill_program(
        lay, C, base_pos=0, run_lm_head=True, trace_off=trace_off, trace_cap=trace_cap
    )
    extras = [model.cache_id]
    # Weight pages: model may have more pages than n_layers; pass all.
    pid = model.sess.prog_register(
        pf_img, io_id, model.weight_ids, extras, retain=False
    )
    try:
        resid = embed_ids(model.pkg, cfg, list(ids)[:C])
        io = pack_prefill_io(model.pkg, lay, resid, base_pos=0)
        if len(io) < payload_end:
            io = io + b"\x00" * (payload_end - len(io))
        # Zero TRACE region.
        model.sess.page_write(io_id, 0, io[:payload_end])
        model.sess.page_write(io_id, trace_off, b"\x00" * trace_bytes)
        model.sess.page_zero(model.cache_id)
        t0 = time.perf_counter()
        model.sess.prog_run(pid)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        blob = model.sess.page_read(io_id, trace_off, trace_bytes)
        events = _events_from_blob(blob, 0, trace_cap)
        summ = _summarize(events)
        print(
            f"[trace] {name}: wall={wall_ms:.1f} ms events={summ['n']} "
            f"span={summ['span_us'] / 1000:.2f} ms layers={n_layers} C={C}",
            flush=True,
        )
        if summ["n"] >= trace_cap - 8:
            print(
                f"[trace] WARNING: hit cap={trace_cap}; raise --trace-cap",
                flush=True,
            )
        return {
            "name": name,
            "meta": {
                "C": C,
                "layers": n_layers,
                "wall_ms": wall_ms,
                "trace_cap": trace_cap,
                "events": summ["n"],
                "span_us": summ["span_us"],
            },
            "events": events,
            "summary": summ,
        }
    finally:
        try:
            model.sess.prog_drop(int(pid))
        except Exception:
            pass
        if free_io:
            try:
                model.sess.page_unmap(io_id)
                model.sess.free_page(io_id)
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5610)
    ap.add_argument(
        "--fp_repo",
        default="/workspace/research/projects/reft-ai/models/HuggingFaceTB/"
        "SmolVLM2-500M-Video-Instruct",
    )
    ap.add_argument(
        "--quant_dir",
        default="/workspace/research/tmp/"
        "SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8",
    )
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--prompt", default="Hello, who are you?")
    ap.add_argument(
        "--sizes",
        default="14,36",
        help="Comma list of prefill lengths (pad with last id).",
    )
    ap.add_argument(
        "--also-1layer",
        action="store_true",
        default=True,
        help="Also capture layers=1 zoom timeline (default on).",
    )
    ap.add_argument(
        "--no-1layer", action="store_true", help="Skip 1-layer zoom capture."
    )
    ap.add_argument("--trace-cap", type=int, default=DEFAULT_TRACE_CAP)
    ap.add_argument(
        "--out-dir", default="reports/hexagon/v81/sm8850/smolvlm_prefill_timeline"
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    if not sizes:
        print("no --sizes", file=sys.stderr)
        return 2
    base_ids = encode_prompt(args.fp_repo, args.prompt)
    if len(base_ids) < 2:
        print("encode failed", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = Device(args.host, args.port)
    m = create_model(
        dev,
        repo=args.fp_repo,
        quant_dir=args.quant_dir,
        layers=args.layers,
        max_prompt=max(sizes) + 32,
        max_new=8,
    )
    # Ensure weight map + cache exist (bind dummy short prog).
    m.bind_programs(min(sizes), m._weight_map)

    timelines: list[dict[str, Any]] = []
    try:
        for C in sizes:
            ids = list(base_ids)
            pad = ids[-1]
            while len(ids) < C:
                ids.append(pad)
            ids = ids[:C]
            tl = _capture_one(
                m,
                C=C,
                layers=args.layers,
                ids=ids,
                trace_cap=args.trace_cap,
                name=f"prefill L{args.layers} C={C}",
            )
            timelines.append(tl)
            if (not args.no_1layer) and args.also_1layer and args.layers > 1:
                tl1 = _capture_one(
                    m,
                    C=C,
                    layers=1,
                    ids=ids,
                    trace_cap=min(args.trace_cap, 8192),
                    name=f"prefill L1 zoom C={C}",
                )
                timelines.append(tl1)
    finally:
        try:
            m.free()
        except Exception:
            pass

    payload = {
        "qtimer_hz": QTIMER_HZ,
        "title": "SmolVLM prefill TRACE",
        "timelines": [
            {
                "name": t["name"],
                "meta": t["meta"],
                "events": t["events"],
            }
            for t in timelines
        ],
        "summaries": {t["name"]: t["summary"] for t in timelines},
    }
    json_path = out_dir / "prefill_timelines.json"
    with open(json_path, "w") as f:
        json.dump(payload, f)
    print(f"[trace] wrote {json_path}", flush=True)

    html_path = out_dir / "prefill_timeline.html"
    info = render_timeline_html(str(json_path), str(html_path))
    print(
        f"[trace] HTML timelines={info['timelines']} events={info['events']}",
        flush=True,
    )
    print(f"[trace] wrote {html_path}", flush=True)

    # Text summary of top ops per timeline.
    sum_path = out_dir / "prefill_timeline_summary.txt"
    with open(sum_path, "w") as f:
        for t in timelines:
            s = t["summary"]
            f.write(
                f"=== {t['name']}  events={s['n']}  "
                f"span={s['span_us'] / 1000:.2f} ms ===\n"
            )
            for row in s.get("top_ops_us", [])[:15]:
                f.write(
                    f"  {row['op']:28s} {row['us'] / 1000:8.2f} ms "
                    f"(sum of event durs; lanes may overlap)\n"
                )
            f.write("\n")
    print(f"[trace] wrote {sum_path}", flush=True)
    return 0 if any(t["events"] for t in timelines) else 1


if __name__ == "__main__":
    raise SystemExit(main())
