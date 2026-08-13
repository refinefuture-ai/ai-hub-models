#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""DSP stage profile for SmolVLM prefill (bottleneck analysis).

Usage (visa_server already up)::

    PYTHONPATH=.../python/src:.../python \\
      python -m smolvlm2.scripts.profile_prefill \\
        --host 127.0.0.1 --port 5610 \\
        --fp_repo ... --quant_dir ... --layers 32 \\
        --sizes 14,32,36

Prints per-stage DSP ms (summed over all layers) and % of DSP total.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2.cli import encode_prompt  # noqa: E402
from smolvlm2.modeling_smolvlm import create_model  # noqa: E402
from refft.client import Device  # noqa: E402


def _bar(pct: float, width: int = 24) -> str:
    n = int(round(pct / 100.0 * width))
    return "#" * max(0, min(width, n))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5610)
    ap.add_argument("--fp_repo", required=True)
    ap.add_argument("--quant_dir", required=True)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--prompt", default="Hello, who are you?")
    ap.add_argument(
        "--sizes",
        default="14,32,36",
        help="Comma list of prompt lengths (pad with last id if needed).",
    )
    args = ap.parse_args(argv)

    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    base = encode_prompt(args.fp_repo, args.prompt)
    if len(base) < 2:
        print("encode failed", file=sys.stderr)
        return 2

    dev = Device(args.host, args.port)
    # One model; re-profile different C via profile_prefill (rebinds layout).
    m = create_model(
        dev,
        repo=args.fp_repo,
        quant_dir=args.quant_dir,
        layers=args.layers,
        max_prompt=max(sizes) + 32,
        max_new=8,
    )

    try:
        for C in sizes:
            ids = list(base)
            pad = ids[-1]
            while len(ids) < C:
                ids.append(pad)
            ids = ids[:C]
            r = m.profile_prefill(ids)
            print(
                f"\n=== prefill profile C={r['C']} first={r['first_token']} "
                f"wall={r['wall_ms']:.1f} ms  dsp={r['dsp_total_ms']:.1f} ms  "
                f"pf_tok/s={r['prefill_tok_s']:.1f} ===",
                flush=True,
            )
            print(f"{'region':>12} {'ms':>8} {'%dsp':>7}  bar", flush=True)
            # Sort by ms desc for reading; keep non-zero only.
            regs = sorted(
                (x for x in r["regions"] if x["name"] != "whole" and x["ms"] > 0.01),
                key=lambda x: -x["ms"],
            )
            for x in regs:
                print(
                    f"{x['name']:>12} {x['ms']:8.2f} {x['pct']:6.1f}%  "
                    f"{_bar(x['pct'])}",
                    flush=True,
                )
            # Theoretical scale notes
            print(
                f"[note] attn_in≈QKV linears; mlp≈gate/up/silu/down; "
                f"sdpa≈fused SdpaFp16; stages sum over all {args.layers} layers",
                flush=True,
            )
    finally:
        try:
            m.free()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
