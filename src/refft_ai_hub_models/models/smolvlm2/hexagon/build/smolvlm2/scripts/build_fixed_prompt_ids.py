#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Build exact-length SmolVLM chat prompt token ids (no pad-token padding).

Used by baseline scripts so C=64 / C=128 prefill windows are **real** chat
tokens of exact length (not pad_id=2 filler that pollutes SDPA/KV).

Strategy
--------
1. Encode a seed user message with the same chat template as the CLI.
2. If short of ``--length``, append more coherent English sentences and
   re-encode until ``len(ids) >= length``.
3. Truncate to exactly ``length`` (never pad with pad_token_id).

Examples::

    # Exact 64 tokens for prefill band gate
    python3 -m smolvlm2.scripts.build_fixed_prompt_ids \\
      --fp_repo /path/to/SmolVLM2-500M --length 64

    # Print comma list for --ids
    python3 -m smolvlm2.scripts.build_fixed_prompt_ids --length 128 --csv
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent  # .../hexagon/python
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2.cli import encode_prompt  # noqa: E402

# Coherent filler paragraphs (ASCII) — re-encoded under chat template so every
# token is a real vocabulary id, not pad.
_FILLER_PARAS: Sequence[str] = (
    "Please introduce yourself briefly and explain what you can help with.",
    "Describe your capabilities for vision and language tasks in everyday use.",
    "List practical examples of questions a user might ask you about photos.",
    "Explain how you reason step by step when answering carefully.",
    "Summarize your design goals as a helpful multimodal assistant.",
    "Discuss safety guidelines you follow when giving advice to users.",
    "Outline how image understanding and text generation work together.",
    "Give a short overview of common failure modes and how you handle them.",
    "Mention languages and styles you can write in for different audiences.",
    "Close with a friendly offer to answer the next concrete user question.",
)


def _plain_encode(fp_repo: str, text: str) -> list[int]:
    """Encode ``text`` without chat template (for bulk length padding)."""
    try:
        from tokenizers import Tokenizer  # type: ignore

        tok_path = Path(fp_repo) / "tokenizer.json"
        if tok_path.is_file():
            return list(Tokenizer.from_file(str(tok_path)).encode(text).ids)
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(fp_repo, trust_remote_code=True)
        return list(tok.encode(text, add_special_tokens=False))
    except Exception as e:
        raise RuntimeError(f"plain encode failed for {fp_repo!r}: {e}") from e


def build_exact_length_ids(
    fp_repo: str,
    length: int,
    *,
    seed: str = "Hello, who are you?",
) -> list[int]:
    """Return exactly ``length`` token ids (≥1).

    Starts from the same chat-template encode as the CLI for ``seed``. If still
    short, tiles plain-text filler tokens (real vocab ids, no pad_token) to
    reach ``length`` efficiently (works for multi-k context sweeps).
    """
    if length <= 0:
        raise ValueError(f"length must be > 0, got {length}")
    seed = (seed or "").strip() or "Hello, who are you?"
    # Grow chat body a few times for modest lengths (keeps coherent prefix).
    parts: list[str] = [seed]
    ids = encode_prompt(fp_repo, " ".join(parts))
    if len(ids) > length:
        raise ValueError(
            f"seed alone encodes to {len(ids)} tokens > target {length}; "
            f"use a shorter --seed or larger --length"
        )
    fi = 0
    for _ in range(32):
        if len(ids) >= length:
            break
        parts.append(_FILLER_PARAS[fi % len(_FILLER_PARAS)])
        fi += 1
        ids = encode_prompt(fp_repo, " ".join(parts))
    if len(ids) < length:
        # Bulk tile: plain encode of a filler paragraph (no pad_id).
        fill = " " + " ".join(_FILLER_PARAS)
        tile = _plain_encode(fp_repo, fill)
        if not tile:
            raise RuntimeError("empty filler tile from tokenizer")
        ids = list(ids)
        while len(ids) < length:
            need = length - len(ids)
            ids.extend(tile[:need] if need < len(tile) else tile)
    out = list(ids[:length])
    if len(out) != length:
        raise RuntimeError(f"internal: len={len(out)} != {length}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fp_repo",
        default="/workspace/research/projects/reft-ai/models/HuggingFaceTB/"
        "SmolVLM2-500M-Video-Instruct",
        help="HF SmolVLM root (tokenizer + chat template).",
    )
    ap.add_argument(
        "--length",
        type=int,
        required=True,
        help="Exact token count (e.g. 64 or 128 for HMX prefill bands).",
    )
    ap.add_argument(
        "--seed",
        default="Hello, who are you?",
        help="Seed user text before filler paragraphs.",
    )
    ap.add_argument(
        "--csv",
        action="store_true",
        help="Print only comma-separated ids (for shell --ids=).",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Print JSON object {length,ids,seed}.",
    )
    args = ap.parse_args(argv)
    if not Path(args.fp_repo).is_dir():
        print(f"[build_ids] fp_repo missing: {args.fp_repo}", file=sys.stderr)
        return 2
    ids = build_exact_length_ids(args.fp_repo, args.length, seed=args.seed)
    if args.csv:
        print(",".join(str(i) for i in ids))
        return 0
    if args.json:
        print(
            json.dumps(
                {
                    "length": len(ids),
                    "seed": args.seed,
                    "ids": ids,
                },
                separators=(",", ":"),
            )
        )
        return 0
    print(f"[build_ids] length={len(ids)} seed={args.seed!r}", file=sys.stderr)
    print(",".join(str(i) for i in ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
