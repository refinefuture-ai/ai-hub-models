#!/usr/bin/env python3
"""Encode prompts for refft-hexagon cli --token_ids.

Chat wrap matches SmolVLM2 / product cli::

    <|im_start|>User: {text}<end_of_utterance>\\nAssistant:

``--target-length N`` returns exactly N real tokens so a prefill program
of size N is just-filled.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def chat_wrap(text: str) -> str:
    return f"<|im_start|>User: {text}<end_of_utterance>\nAssistant:"


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def encode(tk, text: str, *, chat: bool) -> list[int]:
    src = chat_wrap(text) if chat else text
    return list(tk.encode(src).ids)


def exact_length(tk, n: int, seed: str) -> list[int]:
    body = seed
    filler = (
        " Describe the architecture, training data, safety policy, and typical "
        "use cases in complete sentences with concrete examples."
    )
    ids = encode(tk, body, chat=True)
    while len(ids) < n:
        body += filler
        ids = encode(tk, body, chat=True)
    return ids[:n]


def main(argv: list[str] | None = None) -> int:
    default_tok = os.environ.get(
        "TOKENIZER_DIR",
        os.environ.get(
            "QUANT_DIR",
            str(Path(__file__).resolve().parents[1] / ".work" / "tokenizer"),
        ),
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default="", help="tokenizer.json or its parent dir")
    ap.add_argument("--bundle", type=Path, default=None, help="legacy alias for --tokenizer")
    ap.add_argument("--prompt", default="Who are you?")
    ap.add_argument("--target-length", type=int, default=0)
    ap.add_argument("--raw", action="store_true")
    args = ap.parse_args(argv)

    tok_arg = Path(args.tokenizer) if args.tokenizer else (args.bundle or Path(default_tok))
    tok_path = tok_arg if tok_arg.is_file() else tok_arg / "tokenizer.json"
    if not tok_path.is_file():
        print(f"error: tokenizer missing: {tok_path}", file=sys.stderr)
        return 2

    tk = load_tokenizer(tok_path)
    if args.target_length > 0:
        ids = exact_length(tk, args.target_length, args.prompt)
        if len(ids) != args.target_length:
            print(f"error: got {len(ids)} wanted {args.target_length}", file=sys.stderr)
            return 1
    else:
        ids = encode(tk, args.prompt, chat=not args.raw)

    print(",".join(str(i) for i in ids))
    print(f"# n={len(ids)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
