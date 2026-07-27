#!/usr/bin/env python3
"""Encode a prompt to the exact token ids the runtime would see.

Used to pin a benchmark prompt to an exact prefill length. Passing the ids with
``--prompt_token_ids`` bypasses the tokenizer and the chat template on device,
so the prompt lands on a prefill program with zero left-padding and every
prefill token is real work.

Applies the bundle's own ``chat_template.json`` wrapping
(``<|im_start|>User: ... <end_of_utterance>\\nAssistant:``) and encodes with the
bundle's ``tokenizer.json``, so the result matches what ``--prompt`` produces.

Requires ``tokenizers`` (``pip install tokenizers``). Only needed to regenerate
the ids already checked into ``prompts/text_prompts.json``; the harness itself
has no such dependency.

Usage::

    python3 scripts/make_token_ids.py --bundle .work/SmolVLM2-...-w4.refft \\
        --prompt "Answer in one sentence ..." --target-length 64
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def render(text: str) -> str:
    """Chat-template wrapping for a single user turn with a generation prompt."""
    return f"<|im_start|>User: {text}<end_of_utterance>\nAssistant:"


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True,
                    help="serving bundle directory containing tokenizer.json")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--target-length", type=int,
                    help="fail unless the encoding is exactly this many tokens")
    ap.add_argument("--raw", action="store_true",
                    help="encode the prompt verbatim, without chat-template wrapping")
    ap.add_argument("--json", action="store_true", help="emit a JSON array")
    args = ap.parse_args(argv)

    try:
        from tokenizers import Tokenizer  # noqa: PLC0415
    except ImportError:
        print("error: this script needs `pip install tokenizers`", file=sys.stderr)
        return 2

    tokenizer_path = args.bundle / "tokenizer.json"
    if not tokenizer_path.is_file():
        print(f"error: no tokenizer.json under {args.bundle}", file=sys.stderr)
        return 2

    tk = Tokenizer.from_file(str(tokenizer_path))
    text = args.prompt if args.raw else render(args.prompt)
    ids = tk.encode(text, add_special_tokens=False).ids

    if args.target_length is not None and len(ids) != args.target_length:
        print(f"error: encoded to {len(ids)} tokens, wanted exactly "
              f"{args.target_length}; adjust the prompt wording", file=sys.stderr)
        print(json.dumps(ids), file=sys.stderr)
        return 1

    print(json.dumps(ids) if args.json else ",".join(str(i) for i in ids))
    print(f"# {len(ids)} tokens", file=sys.stderr)
    _ = root
    return 0


if __name__ == "__main__":
    sys.exit(main())
