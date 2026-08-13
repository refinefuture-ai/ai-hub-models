#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Sweep decode TPS vs context length (SmolVLM Python-VISA).

For each context length M in a ladder (1, 32, 64, … doubling, plus 3072, up to
device max), prefill M tokens then measure **decode of 1 token** TPS
(``max_new=2`` → first token from prefill lm_head, one decode step).

Max context is reverse-computed so **all-layer KV** fits a VA budget (default
**1 GiB**)::

    max_ctx = floor(budget / (bytes_per_token * layers) / KV_TILE) * KV_TILE

KV is allocated **full capacity** at create_model (multi-chunk prefill writes
slices into that page). Prefill IO stays one-chunk sized.

Production wrapper restarts ``visa_server`` **before each M** (stable FastRPC).

Example::

    python3 -m smolvlm2.scripts.run_decode_tps_vs_ctx \\
      --host 127.0.0.1 --port 5599 --layers 32 --M 64 \\
      --report_dir reports/…/decode_tps_ctx/run1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2.modeling_smolvlm import (  # noqa: E402
    DEFAULT_KV_VA_BUDGET_BYTES,
    DEFAULT_LINEAR_MODE,
    KV_TILE,
    SmolVLMConfig,
    create_model,
    kv_bytes_per_token_all_layers,
    max_ctx_from_kv_va_budget,
)
from smolvlm2.scripts.build_fixed_prompt_ids import (  # noqa: E402
    build_exact_length_ids,
)
from refft.client import Device  # noqa: E402


def ctx_length_ladder(max_ctx: int, *, hard_cap: int = 4096) -> list[int]:
    """1, 32, then doubles + 3072, up to min(max_ctx, hard_cap).

    Default hard_cap=4096 (product 4k gate). Pass hard_cap>=max_ctx to include
    the full 1 GiB reverse-computed max.
    """
    max_ctx = int(max_ctx)
    if max_ctx < 1:
        raise ValueError(f"max_ctx must be >= 1, got {max_ctx}")
    limit = min(max_ctx, int(hard_cap)) if hard_cap > 0 else max_ctx
    base = [1, 32, 64, 128, 256, 512, 1024, 2048, 3072, 4096]
    out: list[int] = []
    for m in base:
        if m <= limit:
            out.append(m)
    m = 8192
    while m <= limit:
        out.append(m)
        m *= 2
    if limit not in out and limit >= 1:
        out.append(limit)
    seen = set()
    uniq: list[int] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def _write_report(
    report_dir: Path, meta: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    # Stable sort by M for merged reports.
    rows_sorted = sorted(rows, key=lambda r: int(r.get("M") or 0))
    payload = {**meta, "points": rows_sorted}
    (report_dir / "decode_tps_vs_ctx.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    lines = [
        "# SmolVLM decode TPS vs context length",
        "",
        f"Report: `{report_dir}`",
        "",
        f"- layers={meta.get('layers')}  max_ctx={meta.get('max_ctx')}  "
        f"kv_budget={meta.get('kv_budget_bytes')} B "
        f"({meta.get('kv_budget_mib')} MiB)",
        f"- bytes/token (all layers)={meta.get('bytes_per_token_all_layers')}",
        f"- decode_new_tokens={meta.get('decode_new_tokens')} "
        f"(2 = first prefill token + one decode step)",
        f"- deepk={meta.get('deepk')} linear={meta.get('linear')}",
        f"- kv_policy={meta.get('kv_policy')}",
        "",
        "| M (ctx) | prefill_ms | decode_ms | decode_steps | "
        "ms/tok | **decode tok/s** | first_token | ok |",
        "|--------:|-----------:|----------:|-------------:|"
        "-------:|-----------------:|------------:|:--:|",
    ]
    for r in rows_sorted:
        lines.append(
            "| {M} | {pf} | {dm} | {ds} | {ms} | {tps} | {ft} | {ok} |".format(
                M=r.get("M", ""),
                pf=_fmt(r.get("prefill_ms")),
                dm=_fmt(r.get("decode_ms")),
                ds=r.get("decode_steps", ""),
                ms=_fmt(r.get("ms_per_tok")),
                tps=_fmt(r.get("decode_tok_s")),
                ft=r.get("first_token", ""),
                ok="Y" if r.get("exit_code", 1) == 0 else "N",
            )
        )
    lines.append("")
    (report_dir / "decode_tps_vs_ctx.md").write_text("\n".join(lines) + "\n")


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _load_rows(report_dir: Path) -> list[dict[str, Any]]:
    p = report_dir / "decode_tps_vs_ctx.json"
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text())
        return list(data.get("points") or [])
    except Exception:
        return []


def _merge_row(rows: list[dict[str, Any]], row: dict[str, Any]) -> list[dict[str, Any]]:
    m = int(row["M"])
    out = [r for r in rows if int(r.get("M") or -1) != m]
    out.append(row)
    return sorted(out, key=lambda r: int(r.get("M") or 0))


def run_one_m(
    *,
    host: str,
    port: int,
    fp_repo: str,
    quant_dir: str,
    layers: int,
    max_ctx: int,
    M: int,
    max_new: int,
    linear: str,
    force_repack: bool,
    seed: str,
) -> dict[str, Any]:
    """create_model (full KV) + generate one M; always free/close."""
    cfg = SmolVLMConfig()
    row: dict[str, Any] = {"M": int(M), "exit_code": 1, "error": None}
    os.environ["REFFT_LINEAR"] = linear
    os.environ.setdefault("REFFT_PREFILL_CHUNK", "auto")
    dev = Device(host, port)
    m = None
    try:
        print(
            f"[ctx_sweep] M={M}: create_model max_prompt={max_ctx} (full KV alloc)…",
            flush=True,
        )
        t0 = time.time()
        m = create_model(
            dev,
            repo=fp_repo,
            quant_dir=quant_dir,
            layers=layers,
            max_prompt=max_ctx,
            max_new=max_new,
            repack=False,
            force_repack=force_repack,
        )
        print(
            f"[ctx_sweep] M={M}: model ready in {time.time() - t0:.1f}s",
            flush=True,
        )
        if M == 1:
            ids = [int(cfg.bos_token_id)]
        else:
            print(f"[ctx_sweep] M={M}: build ids…", flush=True)
            ids = build_exact_length_ids(fp_repo, M, seed=seed)
        if len(ids) != M:
            raise RuntimeError(f"id length {len(ids)} != M={M}")
        print(
            f"[ctx_sweep] M={M}: generate new_tokens={max_new}…",
            flush=True,
        )
        t1 = time.time()
        gen = m.generate(ids, max_new_tokens=max_new)
        print(
            f"[ctx_sweep] M={M}: generate done in {time.time() - t1:.1f}s",
            flush=True,
        )
        timing = dict(getattr(m, "last_timing", None) or {})
        row.update(
            {
                "exit_code": 0,
                "prompt_ids": len(ids),
                "first_token": int(gen[0]) if gen else None,
                "generated_ids": list(gen),
                "prefill_ms": timing.get("prefill_ms"),
                "prefill_tok_s": timing.get("prefill_tok_s"),
                "ttft_ms": timing.get("ttft_ms"),
                "decode_ms": timing.get("decode_ms"),
                "decode_steps": timing.get("decode_steps"),
                "ms_per_tok": timing.get("ms_per_tok"),
                "decode_tok_s": timing.get("tps") or timing.get("decode_tok_s"),
                "mode": timing.get("mode"),
                "prefill_chunks": timing.get("prefill_chunks"),
                "prefill_chunk_sz": timing.get("prefill_chunk_sz"),
            }
        )
        print(
            f"[ctx_sweep] M={M} decode_tok/s={row.get('decode_tok_s')} "
            f"ms/tok={row.get('ms_per_tok')} steps={row.get('decode_steps')} "
            f"prefill_ms={row.get('prefill_ms')}",
            flush=True,
        )
        return row
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {e}"
        print(f"[ctx_sweep] M={M} FAILED: {e}", flush=True)
        return row
    finally:
        if m is not None:
            try:
                m.free()
            except Exception:
                pass
        try:
            dev.close()
        except Exception:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5599)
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
    ap.add_argument(
        "--kv_budget_bytes",
        type=int,
        default=DEFAULT_KV_VA_BUDGET_BYTES,
        help="All-layer KV VA budget (default 1 GiB).",
    )
    ap.add_argument(
        "--max_ctx",
        type=int,
        default=0,
        help="Override max context (default: from --kv_budget_bytes).",
    )
    ap.add_argument(
        "--M",
        type=int,
        default=0,
        help="Run a single context length (required for shell per-M restart).",
    )
    ap.add_argument(
        "--decode_new_tokens",
        type=int,
        default=2,
        help="max_new_tokens: 2 → prefill first + one decode step (default).",
    )
    ap.add_argument(
        "--linear",
        default=os.environ.get("REFFT_LINEAR", DEFAULT_LINEAR_MODE),
    )
    ap.add_argument("--force_repack", action="store_true")
    ap.add_argument("--seed", default="Hello, who are you?")
    ap.add_argument("--report_dir", required=True)
    ap.add_argument(
        "--print_ladder",
        action="store_true",
        help="Print max_ctx and ladder JSON then exit (no device).",
    )
    ap.add_argument(
        "--ladder_hard_cap",
        type=int,
        default=4096,
        help="Stop ladder at this M even if max_ctx is larger "
        "(default 4096; 0 = use full max_ctx).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.decode_new_tokens < 1:
        print("[ctx_sweep] decode_new_tokens must be >= 1", file=sys.stderr)
        return 2

    cfg = SmolVLMConfig()
    layers = int(args.layers)
    bpt = kv_bytes_per_token_all_layers(cfg, layers)
    max_ctx = (
        int(args.max_ctx)
        if args.max_ctx > 0
        else max_ctx_from_kv_va_budget(
            cfg, layers, budget_bytes=int(args.kv_budget_bytes)
        )
    )
    if args.max_ctx > 0:
        max_ctx = max(KV_TILE, (max_ctx // KV_TILE) * KV_TILE)
    hard_cap = int(args.ladder_hard_cap)
    ladder = ctx_length_ladder(max_ctx, hard_cap=hard_cap)

    meta = {
        "layers": layers,
        "max_ctx": max_ctx,
        "ladder_hard_cap": hard_cap,
        "tested_max_ctx": max(ladder) if ladder else 0,
        "kv_budget_bytes": int(args.kv_budget_bytes),
        "kv_budget_mib": round(int(args.kv_budget_bytes) / (1 << 20), 2),
        "bytes_per_token_all_layers": bpt,
        "kv_tile": KV_TILE,
        "decode_new_tokens": int(args.decode_new_tokens),
        "linear": args.linear,
        "deepk": os.environ.get("REFFT_VISA_LINEAR_DEEPK", "1"),
        "ladder": ladder,
        "kv_policy": "full_capacity_alloc_multi_chunk_prefill",
        "server_policy": "restart_per_M",
    }

    if args.print_ladder:
        print(
            json.dumps(
                {
                    "max_ctx": max_ctx,
                    "ladder_hard_cap": hard_cap,
                    "ladder": ladder,
                    "bytes_per_token_all_layers": bpt,
                    "kv_budget_bytes": int(args.kv_budget_bytes),
                }
            )
        )
        return 0

    if args.M <= 0:
        print(
            "[ctx_sweep] pass --M <ctx> (shell wrapper restarts server per M)",
            file=sys.stderr,
        )
        return 2
    if args.M > max_ctx:
        print(
            f"[ctx_sweep] M={args.M} > max_ctx={max_ctx}",
            file=sys.stderr,
        )
        return 2

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[ctx_sweep] max_ctx={max_ctx} budget={meta['kv_budget_mib']} MiB "
        f"bpt={bpt} M={args.M}",
        flush=True,
    )

    row = run_one_m(
        host=args.host,
        port=args.port,
        fp_repo=args.fp_repo,
        quant_dir=args.quant_dir,
        layers=layers,
        max_ctx=max_ctx,
        M=int(args.M),
        max_new=int(args.decode_new_tokens),
        linear=args.linear,
        force_repack=bool(args.force_repack),
        seed=args.seed,
    )
    rows = _merge_row(_load_rows(report_dir), row)
    _write_report(report_dir, meta, rows)
    print(
        f"[ctx_sweep] wrote {report_dir / 'decode_tps_vs_ctx.md'}",
        flush=True,
    )
    return int(row.get("exit_code", 1))


if __name__ == "__main__":
    raise SystemExit(main())
