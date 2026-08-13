#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""SmolVLM Python-VISA baseline runner (one or more cases).

Cases
-----
* ``who``  — chat prompt ``Who are you?`` (quality + short-C)
* ``c64``  — exact 64 real chat tokens (prefill band gate)
* ``c128`` — exact 128 real chat tokens (TTFT / prefill tok/s gate)

Production shell wrapper
``tasks/hexagon/v81/sm8850/visa/run_smolvlm_python_baseline_all.sh``
restarts ``visa_server`` **before each case** and invokes this module with
``--cases who|c64|c128`` separately (stable FastRPC VA; avoids multi-case hang).

Within one invocation, bins are loaded once via :func:`create_model` and
shared across the requested ``--cases`` list.

Example::

    PYTHONPATH=…/python/src:…/python \\
      python3 -m smolvlm2.scripts.run_python_baseline \\
        --host 127.0.0.1 --port 5599 --layers 32 --cases who \\
        --report_dir reports/hexagon/v81/sm8850/visa/smolvlm_baseline/run1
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
_PY = _HERE.parent.parent.parent  # …/hexagon/python
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2.cli import encode_prompt, try_decode  # noqa: E402
from smolvlm2.modeling_smolvlm import (  # noqa: E402
    DEFAULT_LINEAR_MODE,
    create_model,
)
from smolvlm2.scripts.build_fixed_prompt_ids import (  # noqa: E402
    build_exact_length_ids,
)
from refft.client import Device  # noqa: E402

# Product gates (documentation / summary only — do not fail the process).
GATE_C64_PREFILL_TOK_S = 1600.0
GATE_C128_PREFILL_TOK_S = 1630.0
GATE_C128_TTFT_MS = 78.0
GATE_DECODE_TOK_S = 31.0
GATE_WHO_FIRST_TOKEN_HINT = 339


def _case_result(
    name: str,
    ids: Sequence[int],
    gen: Sequence[int],
    text: str,
    timing: dict[str, Any],
    *,
    exit_code: int = 0,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "case": name,
        "exit_code": int(exit_code),
        "error": error,
        "prompt_ids": len(ids),
        "C": int(timing.get("prompt_tokens", len(ids))),
        "chunk": timing.get("prefill_chunk_sz"),
        "first_token": (int(gen[0]) if gen else timing.get("first_token")),
        "ttft_ms": timing.get("ttft_ms"),
        "prefill_ms": timing.get("prefill_ms"),
        "prefill_tok_s": timing.get("prefill_tok_s"),
        "decode_tok_s": timing.get("tps") or timing.get("decode_tok_s"),
        "ms_per_tok": timing.get("ms_per_tok"),
        "generated_ids": list(gen),
        "generated_text": text,
        "mode": timing.get("mode"),
    }


def _print_case(r: dict[str, Any]) -> None:
    print(
        f"[baseline:{r['case']}] C={r.get('C')} first_token={r.get('first_token')} "
        f"TTFT={r.get('ttft_ms')} ms prefill_tok/s={r.get('prefill_tok_s')} "
        f"decode_tok/s={r.get('decode_tok_s')}",
        flush=True,
    )
    if r.get("generated_text") is not None:
        print(f"[baseline:{r['case']}] text={r['generated_text']!r}", flush=True)


def _write_summary(report_dir: Path, cases: list[dict[str, Any]]) -> None:
    summary = {
        "report_dir": str(report_dir),
        "cases": cases,
        "gates": {
            "who_first_token_hint": GATE_WHO_FIRST_TOKEN_HINT,
            "c64_prefill_tok_s_min": GATE_C64_PREFILL_TOK_S,
            "c128_prefill_tok_s_min": GATE_C128_PREFILL_TOK_S,
            "c128_ttft_ms_max": GATE_C128_TTFT_MS,
            "decode_tok_s_min": GATE_DECODE_TOK_S,
        },
        "note": "within one process: bins load once; shell all-script restarts "
        "server between cases",
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# SmolVLM Python-VISA baseline",
        "",
        f"Report dir: `{report_dir}`",
        "",
        "Within this process: bins load once. "
        "The shell `baseline_all` restarts the server between cases.",
        "",
        "| case | C | first_token | TTFT ms | prefill tok/s | decode tok/s | exit |",
        "|------|---|-------------|---------|---------------|--------------|------|",
    ]
    for c in cases:
        lines.append(
            "| {case} | {C} | {ft} | {ttft} | {pf} | {dec} | {rc} |".format(
                case=c.get("case", "?"),
                C=c.get("C", c.get("prompt_ids", "?")),
                ft=c.get("first_token", ""),
                ttft=c.get("ttft_ms", ""),
                pf=c.get("prefill_tok_s", ""),
                dec=c.get("decode_tok_s", ""),
                rc=c.get("exit_code", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Product gates (reference)",
            "",
            f"- who: quality sentinel `first_token` (hint {GATE_WHO_FIRST_TOKEN_HINT})",
            f"- c64: prefill_tok/s ≥ {GATE_C64_PREFILL_TOK_S:g}",
            f"- c128: prefill_tok/s ≥ {GATE_C128_PREFILL_TOK_S:g} "
            f"⇔ TTFT ≤ {GATE_C128_TTFT_MS:g} ms",
            f"- decode: tok/s ≥ {GATE_DECODE_TOK_S:g}",
            "",
        ]
    )
    (report_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print((report_dir / "summary.md").read_text(), flush=True)


def main(argv: list[str] | None = None) -> int:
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
        "--new_tokens",
        type=int,
        default=16,
        help="Decode steps for every case (default 16).",
    )
    ap.add_argument(
        "--max_prompt",
        type=int,
        default=160,
        help="IO/KV capacity; must cover largest case (c128) + headroom.",
    )
    ap.add_argument(
        "--linear",
        default=os.environ.get("REFFT_LINEAR", DEFAULT_LINEAR_MODE),
    )
    ap.add_argument("--force_repack", action="store_true")
    ap.add_argument(
        "--who_prompt",
        default="Who are you?",
        help="Quality-gate prompt text.",
    )
    ap.add_argument(
        "--seed",
        default="Hello, who are you?",
        help="Seed for exact-length c64/c128 id construction.",
    )
    ap.add_argument(
        "--report_dir",
        required=True,
        help="Directory for who.json / c64.json / c128.json / summary.*",
    )
    ap.add_argument(
        "--cases",
        default="who,c64,c128",
        help="Comma list subset of who,c64,c128 (default all).",
    )
    args = ap.parse_args(argv)

    os.environ["REFFT_LINEAR"] = args.linear
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    want = [c.strip() for c in args.cases.split(",") if c.strip()]
    for c in want:
        if c not in ("who", "c64", "c128"):
            print(f"[baseline] unknown case {c!r}", file=sys.stderr)
            return 2

    if not Path(args.quant_dir, "refft_quantization_metadata.json").is_file():
        print(
            f"[baseline] quant metadata missing under {args.quant_dir}", file=sys.stderr
        )
        return 2
    if not Path(args.fp_repo).is_dir():
        print(f"[baseline] fp_repo missing: {args.fp_repo}", file=sys.stderr)
        return 2

    # Build all prompts up front (tokenizer only; no DSP).
    planned: list[tuple] = []
    if "who" in want:
        planned.append(("who", encode_prompt(args.fp_repo, args.who_prompt)))
    if "c64" in want:
        planned.append(
            (
                "c64",
                build_exact_length_ids(args.fp_repo, 64, seed=args.seed),
            )
        )
    if "c128" in want:
        planned.append(
            (
                "c128",
                build_exact_length_ids(args.fp_repo, 128, seed=args.seed),
            )
        )
    max_c = max(len(ids) for _, ids in planned)
    max_prompt = max(int(args.max_prompt), max_c + 8)
    for name, ids in planned:
        print(f"[baseline] plan {name}: C={len(ids)}", flush=True)

    t0 = time.time()
    dev = Device(args.host, args.port)
    m = None
    cases_out: list[dict[str, Any]] = []
    fail = 0
    try:
        print(
            f"[baseline] load model once layers={args.layers} "
            f"max_prompt={max_prompt} linear={args.linear} "
            f"deepk={os.environ.get('REFFT_VISA_LINEAR_DEEPK', '1')}",
            flush=True,
        )
        m = create_model(
            dev,
            repo=args.fp_repo,
            quant_dir=args.quant_dir,
            layers=args.layers,
            max_prompt=max_prompt,
            max_new=args.new_tokens,
            repack=False,
            force_repack=bool(args.force_repack),
        )
        print(
            f"[baseline] model ready in {time.time() - t0:.1f}s "
            f"(this process; shell all-script restarts server per case)",
            flush=True,
        )

        for name, ids in planned:
            print(f"\n---------- {name} C={len(ids)} ----------", flush=True)
            try:
                gen = m.generate(ids, max_new_tokens=args.new_tokens)
                text = try_decode(args.fp_repo, gen)
                timing = dict(getattr(m, "last_timing", None) or {})
                r = _case_result(name, ids, gen, text, timing, exit_code=0)
            except Exception as e:  # noqa: BLE001 — record per-case failure
                fail = 1
                print(f"[baseline:{name}] FAILED: {e}", flush=True)
                r = _case_result(
                    name, ids, [], "", {}, exit_code=1, error=f"{type(e).__name__}: {e}"
                )
            _print_case(r)
            (report_dir / f"{name}.json").write_text(json.dumps(r, indent=2) + "\n")
            # Per-case log snippet for humans (metrics only; full server log
            # is separate).
            with open(report_dir / f"{name}.log", "w") as lf:
                lf.write(json.dumps(r, indent=2) + "\n")
            cases_out.append(r)

        _write_summary(report_dir, cases_out)
        return fail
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


if __name__ == "__main__":
    raise SystemExit(main())
