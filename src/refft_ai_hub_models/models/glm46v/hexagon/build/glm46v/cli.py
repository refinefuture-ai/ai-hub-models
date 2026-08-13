#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""GLM-4.6V-Flash VISA text CLI (Qwen3-style TP / program construction).

**Device default is always 10.10.0.213** — never 151. Quant weights default to
the W4DA16 e2e-KL export under ``/workspace/research/tmp/``.

Example::

    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python3 -m glm46v.cli \\
        --host 10.10.0.213 --port 5599 \\
        --fp_repo /workspace/research/projects/reft-ai/models/ZhipuAI/GLM-4.6V-Flash \\
        --quant_dir /workspace/research/tmp/GLM-4.6V-Flash-W4DA16 \\
        --layers 40 --new_tokens 16 \\
        --prompt "Who are you?"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from refft.client import Device  # noqa: E402

from glm46v.config import (  # noqa: E402
    DEFAULT_FP_REPO,
    DEFAULT_QUANT_DIR,
    DEFAULT_VISA_HOST,
    DEFAULT_VISA_PORT,
)
from glm46v.modeling import (  # noqa: E402
    DEFAULT_LINEAR_MODE,
    create_model,
)


def _try_encode_with_tokenizers(fp_repo: str, text: str) -> list[int] | None:
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError:
        return None
    tok_path = Path(fp_repo) / "tokenizer.json"
    if not tok_path.is_file():
        return None
    tok = Tokenizer.from_file(str(tok_path))
    # GLM chat-ish fallback without full template.
    return list(tok.encode(text).ids)


def _as_id_list(ids: object) -> list[int] | None:
    """Normalize tokenizer outputs (list / BatchEncoding / tensor) → list[int]."""
    if ids is None:
        return None
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        raw = ids["input_ids"] if isinstance(ids, dict) else ids.input_ids  # type: ignore[index]
        return _as_id_list(raw)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list):
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]
    return None


def _try_encode_with_transformers(fp_repo: str, text: str) -> list[int] | None:
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(fp_repo, trust_remote_code=True)
        if hasattr(tok, "apply_chat_template"):
            messages = [{"role": "user", "content": text}]
            ids = tok.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors=None
            )
            out = _as_id_list(ids)
            if out is not None and len(out) >= 2:
                return out
        enc = tok(text, return_tensors=None, add_special_tokens=True)
        return _as_id_list(enc)
    except Exception:
        return None


def encode_prompt(fp_repo: str, text: str) -> list[int]:
    ids = _try_encode_with_transformers(fp_repo, text)
    if ids is not None and len(ids) >= 2:
        return ids
    ids = _try_encode_with_tokenizers(fp_repo, text)
    if ids is not None and len(ids) >= 2:
        return ids
    raise RuntimeError(
        f"no tokenizer available for {fp_repo!r} "
        f"(install transformers or tokenizers; refuse dummy ids)"
    )


def try_decode(fp_repo: str, ids: Sequence[int]) -> str:
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(fp_repo, trust_remote_code=True)
        return tok.decode(list(ids), skip_special_tokens=True)
    except Exception:
        pass
    try:
        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_file(str(Path(fp_repo) / "tokenizer.json"))
        return tok.decode(list(ids))
    except Exception:
        return ",".join(str(i) for i in ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # HARD default: 10.10.0.213 only — do not inherit 151 from other models.
    ap.add_argument(
        "--host",
        default=os.environ.get("REFFT_GLM46V_HOST", DEFAULT_VISA_HOST),
        help="visa_server host (default 10.10.0.213; never use 151 for glm46v)",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("REFFT_GLM46V_PORT", str(DEFAULT_VISA_PORT))),
    )
    ap.add_argument("--fp_repo", default=DEFAULT_FP_REPO)
    ap.add_argument("--quant_dir", default=DEFAULT_QUANT_DIR)
    ap.add_argument(
        "--repo",
        default="",
        help="If set, used as both fp_repo and quant_dir when those empty.",
    )
    ap.add_argument(
        "--layers",
        type=int,
        default=int(os.environ.get("REFFT_GLM46V_LAYERS", "40")),
        help="Text layers (default 40 full model; ring window=2, page fill ≥960MiB ≤1G).",
    )
    ap.add_argument("--new_tokens", type=int, default=16)
    ap.add_argument("--max_prompt", type=int, default=128)
    ap.add_argument("--prompt", default="Who are you?")
    ap.add_argument("--ids", default="", help="Comma token ids override.")
    ap.add_argument(
        "--linear",
        default=os.environ.get("REFFT_LINEAR", DEFAULT_LINEAR_MODE),
        help="Linear path: hmx/mma (default) or tp for HVX N-shard.",
    )
    ap.add_argument(
        "--no_repack",
        action="store_true",
        help="Prefer server page_N.bin cache.",
    )
    ap.add_argument(
        "--force_repack",
        action="store_true",
        help="Ignore server bins; host-pack WH-I4 and re-upload.",
    )
    ap.add_argument(
        "--bin_dir",
        default=os.environ.get("REFFT_GLM46V_BIN_DIR", ""),
        help="Server-local packed bin root.",
    )
    args = ap.parse_args(argv)

    # Safety: refuse accidental 151.
    if str(args.host).strip() in ("10.10.0.151", "151") or str(args.host).endswith(
        ".151"
    ):
        print(
            "[glm46v-cli] REFUSED: host must not be 10.10.0.151 "
            f"(got {args.host!r}). Use 10.10.0.213.",
            flush=True,
        )
        return 2

    if args.repo:
        if not args.fp_repo:
            args.fp_repo = args.repo
        if not args.quant_dir:
            args.quant_dir = args.repo
    fp_repo = args.fp_repo or DEFAULT_FP_REPO
    quant_dir = args.quant_dir or DEFAULT_QUANT_DIR

    if args.bin_dir:
        os.environ["REFFT_GLM46V_BIN_DIR"] = args.bin_dir
    os.environ["REFFT_LINEAR"] = str(args.linear)
    # Remote mkdir/scp target for packed bins — 213 only.
    os.environ.setdefault("REFFT_REMOTE_HOST", "root@10.10.0.213")
    os.environ.setdefault("REFFT_SSH_PASSWORD", "oelinux123")

    if args.ids.strip():
        prompt_ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        prompt_ids = encode_prompt(fp_repo, args.prompt)
    if len(prompt_ids) > args.max_prompt:
        prompt_ids = prompt_ids[: args.max_prompt]

    print(
        f"[glm46v-cli] host={args.host}:{args.port} "
        f"layers={args.layers} linear={args.linear}",
        flush=True,
    )
    print(f"[glm46v-cli] quant_dir={quant_dir}", flush=True)
    print(f"[glm46v-cli] prompt_ids={len(prompt_ids)} {prompt_ids[:12]}…", flush=True)

    t0 = time.time()
    dev = Device(args.host, args.port)
    print(f"[glm46v-cli] connected in {time.time() - t0:.2f}s", flush=True)

    t0 = time.time()
    model = create_model(
        dev,
        repo=fp_repo,
        layers=args.layers,
        max_prompt=args.max_prompt,
        max_new=args.new_tokens,
        quant_dir=quant_dir,
        repack=not args.no_repack,
        force_repack=args.force_repack,
    )
    print(f"[glm46v-cli] model ready in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    toks = model.generate(prompt_ids, max_new_tokens=args.new_tokens)
    dt = time.time() - t0
    text = try_decode(fp_repo, toks)
    print(f"[glm46v-cli] generated_ids={list(toks)}", flush=True)
    print(f"[glm46v-cli] text={text!r}", flush=True)
    print(
        f"[glm46v-cli] wall={dt:.2f}s ({1000 * dt / max(len(toks), 1):.0f} ms/tok)",
        flush=True,
    )
    timing = getattr(model, "last_timing", None) or {}
    if timing:
        # Prefer explicit vision vs LLM keys (see build_vlm_metrics).
        from glm46v.modeling import format_vlm_metrics_line

        print(
            f"[glm46v-cli] metrics  {format_vlm_metrics_line(timing)}",
            flush=True,
        )
        print(f"[glm46v-cli] timing={timing}", flush=True)
    try:
        model.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
