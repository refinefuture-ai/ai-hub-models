#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Sweep REFFT_PREFILL_CHUNK for prefill tok/s and decode tok/s.

Usage (server already up)::

    PYTHONPATH=.../python/src:.../python \\
      python -m smolvlm2.scripts.sweep_prefill_chunk \\
        --host 127.0.0.1 --port 5610 \\
        --fp_repo ... --quant_dir ... --layers 32

Prints a table of (chunk, C, prefill_tok/s, decode_tok/s, TTFT_ms) and the
recommended default for auto.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent  # .../visa/python
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2.cli import encode_prompt  # noqa: E402
from smolvlm2.modeling_smolvlm import (  # noqa: E402
    PREFILL_CHUNK_CANDIDATES,
    create_model,
)
from refft.client import Device  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5610)
    ap.add_argument("--fp_repo", required=True)
    ap.add_argument("--quant_dir", required=True)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--new_tokens", type=int, default=8)
    ap.add_argument("--prompt", default="Hello, who are you?")
    ap.add_argument(
        "--sizes",
        default="",
        help="Comma chunk sizes (default: PREFILL_CHUNK_CANDIDATES).",
    )
    ap.add_argument(
        "--prompt_lens",
        default="14,32,64,128",
        help="Prompt lengths to measure (pad short encode to N).",
    )
    args = ap.parse_args(argv)

    sizes = (
        [int(x) for x in args.sizes.split(",") if x.strip()]
        if args.sizes
        else list(PREFILL_CHUNK_CANDIDATES)
    )
    lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    base_ids = encode_prompt(args.fp_repo, args.prompt)
    if len(base_ids) < 2:
        print("encode failed", file=sys.stderr)
        return 2

    dev = Device(args.host, args.port)
    rows = []
    print(
        f"{'chunk':>6} {'C':>5} {'pf_ms':>8} {'pf_tok/s':>9} "
        f"{'dec_tok/s':>9} {'TTFT':>8} first",
        flush=True,
    )
    for chunk in sizes:
        os.environ["REFFT_PREFILL_CHUNK"] = str(chunk)
        for C in lens:
            # Skip: chunk > C is fine (single real-length chunk).
            ids = list(base_ids)
            pad = ids[-1]
            while len(ids) < C:
                ids.append(pad)
            ids = ids[:C]
            m = None
            try:
                m = create_model(
                    dev,
                    repo=args.fp_repo,
                    quant_dir=args.quant_dir,
                    layers=args.layers,
                    max_prompt=max(C + 8, 256),
                    max_new=args.new_tokens,
                )
                gen = m.generate(ids, max_new_tokens=args.new_tokens)
                t = m.last_timing or {}
                pf_s = float(t.get("prefill_tok_s") or 0)
                dec_s = float(t.get("decode_tok_s") or t.get("tps") or 0)
                pf_ms = float(t.get("prefill_ms") or 0)
                ttft = float(t.get("ttft_ms") or 0)
                first = gen[0] if gen else -1
                print(
                    f"{chunk:6d} {C:5d} {pf_ms:8.1f} {pf_s:9.1f} "
                    f"{dec_s:9.2f} {ttft:8.1f} {first}",
                    flush=True,
                )
                rows.append(
                    {
                        "chunk": chunk,
                        "C": C,
                        "prefill_tok_s": pf_s,
                        "decode_tok_s": dec_s,
                        "prefill_ms": pf_ms,
                        "ttft_ms": ttft,
                        "first": first,
                    }
                )
            except Exception as e:  # noqa: BLE001
                print(f"{chunk:6d} {C:5d} FAIL {e}", flush=True)
            finally:
                if m is not None:
                    try:
                        m.free()
                    except Exception:
                        pass

    # Recommend: max prefill_tok/s on C==chunk (full single chunk) if present,
    # else max over all rows.
    full = [r for r in rows if r["C"] == r["chunk"] and r["prefill_tok_s"] > 0]
    pool = full if full else [r for r in rows if r["prefill_tok_s"] > 0]
    if pool:
        best = max(pool, key=lambda r: r["prefill_tok_s"])
        print(
            f"\n[sweep] best prefill_tok/s={best['prefill_tok_s']:.1f} "
            f"at chunk={best['chunk']} C={best['C']}  "
            f"(decode_tok/s={best['decode_tok_s']:.2f})",
            flush=True,
        )
        print(
            f"[sweep] recommend REFFT_PREFILL_CHUNK={best['chunk']} "
            f"(or keep auto→{best['chunk']} if you update PREFILL_CHUNK_AUTO)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
