#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""LFM2.5-8B-A1B VISA CLI — Python-orchestrated DSP inference only.

Mirrors ``models.qwen3.cli`` / ``models.smolvlm.cli``: host embeds + packs
weights; DSP runs the hybrid decoder via ``visa_server``
(``lfm2_5_8b_a1b.modeling.create_model``). No host-CPU forward path.

Example::

    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python3 -m lfm2_5_8b_a1b.cli \\
        --host 10.10.0.213 --port 5599 \\
        --repo /workspace/refinefuture-ai/LFM2.5-8B-A1B.refft_aimet_pcq_best \\
        --new_tokens 16 --prompt "Who are you?"
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent  # .../hexagon/python
_SRC = _PY / "src"
for _p in (str(_SRC), str(_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from refft.client import Device  # noqa: E402

from lfm2_5_8b_a1b.config import DEFAULT_PROMPT_IDS, EOS_TOKEN_ID  # noqa: E402


def _chat_string(text: str) -> str:
    """The LFM2.5 chat template for a single user turn (chat_template.jinja)."""
    return f"<|startoftext|><|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def encode_prompt(fp_repo: str, text: str) -> list[int]:
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError:
        Tokenizer = None  # type: ignore
    if Tokenizer is not None:
        tok_path = Path(fp_repo) / "tokenizer.json"
        if tok_path.is_file():
            tok = Tokenizer.from_file(str(tok_path))
            ids = list(tok.encode(_chat_string(text)).ids)
            if len(ids) >= 2:
                return ids
    raise RuntimeError(
        f"no tokenizer for {fp_repo!r} (install `tokenizers`; refusing dummy "
        f"ids -- they produce garbage generations and hide real bugs)"
    )


def try_decode(fp_repo: str, ids: Sequence[int]) -> str:
    try:
        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_file(str(Path(fp_repo) / "tokenizer.json"))
        return tok.decode(list(ids))
    except Exception:
        return ",".join(str(i) for i in ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo",
        default="/workspace/refinefuture-ai/LFM2.5-8B-A1B.refft_aimet_pcq_best",
        help="Checkpoint dir (tokenizer.json + model.safetensors).",
    )
    ap.add_argument("--host", default="10.10.0.213", help="visa_server host (IQ-9075).")
    ap.add_argument("--port", type=int, default=5599, help="visa_server port")
    ap.add_argument("--new_tokens", type=int, default=16)
    ap.add_argument("--prompt", default="Who are you?")
    ap.add_argument("--ids", default="", help="comma-separated token id override")
    ap.add_argument(
        "--layers",
        default="",
        help="optional comma-separated layer indices (e.g. 0,1 dense smoke). "
        "Default: all 24 layers.",
    )
    ap.add_argument(
        "--device_world",
        type=int,
        default=0,
        help="1 = single HTP, 2 = dual-HTP TP (default: env LFM25_DEVICE_WORLD "
        "or 1). Requires visa_server REFFT_HEXAGON_PHYSICAL_HTP_COUNT=2.",
    )
    ap.add_argument(
        "--decode-mode", default="", help="prog_run (default) or auto_decode."
    )
    args = ap.parse_args(argv)

    if not (Path(args.repo) / "model.safetensors").is_file():
        print(f"[cli] model.safetensors missing under {args.repo}", flush=True)
        return 2

    layer_list = None
    if args.layers.strip():
        layer_list = [int(x) for x in args.layers.split(",") if x.strip()]
        if not layer_list:
            print("[cli] empty --layers", flush=True)
            return 2

    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        try:
            ids = encode_prompt(args.repo, args.prompt)
        except RuntimeError as e:
            ids = list(DEFAULT_PROMPT_IDS)
            print(
                f"[cli] tokenizer unavailable ({e}); DEFAULT_PROMPT_IDS n={len(ids)}",
                flush=True,
            )

    print(
        f"[cli] visa={args.host}:{args.port} prompt_ids={len(ids)} "
        f"new_tokens={args.new_tokens} eos={EOS_TOKEN_ID} "
        f"layers={layer_list if layer_list is not None else 'all'}",
        flush=True,
    )

    import os

    from lfm2_5_8b_a1b.modeling import create_model

    dev = Device(args.host, args.port)
    m = None
    gen: list[int] = list(ids)
    world = (
        int(args.device_world)
        if int(args.device_world) > 0
        else int(os.environ.get("LFM25_DEVICE_WORLD", "1"))
    )
    try:
        t0 = time.time()
        m = create_model(
            dev,
            repo=args.repo,
            max_new=args.new_tokens,
            layers=layer_list,
            device_world=world,
        )
        t_load = time.time() - t0
        print(f"[cli] create_model {t_load:.1f}s device_world={world}", flush=True)
        t1 = time.time()
        gen = m.generate(
            ids,
            max_new_tokens=args.new_tokens,
            decode_mode=(args.decode_mode.strip() or None),
        )
        dt = time.time() - t1
        new = gen[len(ids) :]
        n = max(1, len(new))
        print(
            f"[cli] generate: {len(new)} new tokens in {dt:.1f}s "
            f"({dt / n:.2f}s/tok incl. prefill)",
            flush=True,
        )
    finally:
        if m is not None:
            try:
                m.free()
            except Exception:
                pass
        dev.close()

    new = gen[len(ids) :]
    print(f"[cli] generated_ids={new}", flush=True)
    print(f"[cli] generated_text={try_decode(args.repo, new)!r}", flush=True)
    if not new:
        print("[cli] no tokens generated (first sampled token was EOS?)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
