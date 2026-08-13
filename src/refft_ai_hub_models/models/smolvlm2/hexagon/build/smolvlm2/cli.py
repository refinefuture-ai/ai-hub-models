#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""SmolVLM2 VISA CLI — text decoder on DSP, optional host vision.

Weights are expected from refft-quantize **weight-only** PCQ export
(``--quant_dir``). Host dequants PCQ → float, then packs WH-I4 for VISA.

Example::

    # Server already up on :5599; use an env with transformers (e.g. conda torch)
    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python -m smolvlm2.cli \\
        --host 127.0.0.1 --port 5599 \\
        --fp_repo /path/to/SmolVLM2-500M-Video-Instruct \\
        --quant_dir /path/to/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8 \\
        --layers 32 --new_tokens 24 \\
        --prompt "Hello, who are you?"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent  # .../visa/python
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from refft.client import Device  # noqa: E402

from smolvlm2.modeling_smolvlm import (  # noqa: E402
    DEFAULT_LINEAR_MODE,
    create_model,
)

# Minimal chat-style token ids without transformers (fallback).
# "<|im_start|>User: {text}<end_of_utterance>\nAssistant:"
# Built at runtime from vocab when possible; else hard-coded short ids.


def _try_encode_with_tokenizers(fp_repo: str, text: str) -> list[int] | None:
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError:
        return None
    tok_path = Path(fp_repo) / "tokenizer.json"
    if not tok_path.is_file():
        return None
    tok = Tokenizer.from_file(str(tok_path))
    # Chat template simplified (text-only):
    prompt = f"<|im_start|>User: {text}<end_of_utterance>\nAssistant:"
    return list(tok.encode(prompt).ids)


def _try_encode_with_transformers(fp_repo: str, text: str) -> list[int] | None:
    try:
        from transformers import AutoProcessor  # type: ignore
    except ImportError:
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(fp_repo, trust_remote_code=True)
            messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
            # Prefer apply_chat_template if present
            if hasattr(tok, "apply_chat_template"):
                ids = tok.apply_chat_template(
                    messages, add_generation_prompt=True, return_tensors=None
                )
                if isinstance(ids, list):
                    return list(ids)
            enc = tok(text, return_tensors=None, add_special_tokens=True)
            return list(enc["input_ids"])
        except Exception:
            return None
    try:
        proc = AutoProcessor.from_pretrained(fp_repo, trust_remote_code=True)
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": text}],
            }
        ]
        prompt = proc.apply_chat_template(messages, add_generation_prompt=True)
        ids = proc.tokenizer.encode(prompt, add_special_tokens=False)
        return list(ids)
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
        f"(install transformers or tokenizers; refuse dummy ids — "
        f"they produce garbage generations and hide real bugs)"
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
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument(
        "--fp_repo",
        default="/workspace/research/projects/reft-ai/models/HuggingFaceTB/"
        "SmolVLM2-500M-Video-Instruct",
        help="Original HF model dir (tokenizer + dense norms / embed if needed).",
    )
    ap.add_argument(
        "--quant_dir",
        default="/workspace/research/tmp/"
        "SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8",
        help="refft-quantize weight-only PCQ export directory.",
    )
    ap.add_argument(
        "--repo",
        default="",
        help="Alias: single dir used as both fp_repo and quant source. "
        "If set, overrides --fp_repo for weights when --quant_dir empty.",
    )
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--new_tokens", type=int, default=8)
    ap.add_argument(
        "--max_prompt",
        type=int,
        default=128,
        help="Max prompt tokens (KV capacity). Prefill is chunked by "
        "PREFILL_CHUNK=128; each full chunk's expected TTFT on sm8850 "
        "is ~78 ms when prompt_ids==128 (one chunk).",
    )
    ap.add_argument("--prompt", default="Hello, who are you?")
    ap.add_argument("--ids", default="", help="Comma-separated token ids override.")
    ap.add_argument("--image", default="", help="Optional image path (host vision).")
    ap.add_argument(
        "--linear",
        default=os.environ.get("REFFT_LINEAR", DEFAULT_LINEAR_MODE),
        help="Decode Linear path: hmx/mma (default, HMX dual-buffer MMA, "
        "device gate TPS≥20), tp (HVX launch.async N-shard A/B), "
        "or vrmpy (single-thread HVX). Prefill uses HMX when hmx/mma/tp.",
    )
    ap.add_argument(
        "--profile",
        action="store_true",
        help="After generate, rebind decode with DSP PROFILE_MARK and report "
        "per-stage us (load/attn_in/rope/kv/sdpa/o/mlp/final).",
    )
    ap.add_argument(
        "--profile_steps",
        type=int,
        default=4,
        help="Number of profiled decode steps to average (default 4).",
    )
    ap.add_argument(
        "--no_repack",
        action="store_true",
        help="Prefer server page_N.bin via metadata hash (default behaviour). "
        "Kept for compatibility; cache is tried unless --force_repack.",
    )
    ap.add_argument(
        "--force_repack",
        action="store_true",
        help="Ignore existing server bins; host-pack WH-I4 and re-upload "
        "page_N.bin + metadata.json.",
    )
    ap.add_argument(
        "--bin_dir",
        default=os.environ.get("REFFT_SMOLVLM_BIN_DIR", ""),
        help="Server-local directory for page_N.bin "
        "(sets REFFT_SMOLVLM_BIN_DIR; default device visa/smolvlm_bins).",
    )
    ap.add_argument(
        "--host_bin_dir",
        default=os.environ.get("REFFT_SMOLVLM_HOST_BIN_DIR", ""),
        help="Host directory for pack metadata.json (sets REFFT_SMOLVLM_HOST_BIN_DIR).",
    )
    args = ap.parse_args(argv)

    os.environ["REFFT_LINEAR"] = args.linear
    if args.bin_dir:
        os.environ["REFFT_SMOLVLM_BIN_DIR"] = args.bin_dir
    if args.host_bin_dir:
        os.environ["REFFT_SMOLVLM_HOST_BIN_DIR"] = args.host_bin_dir

    fp_repo = args.fp_repo
    quant_dir = args.quant_dir
    if args.repo:
        # Allow --repo=quant_dir when export is complete
        if (Path(args.repo) / "refft_quantization_metadata.json").is_file():
            quant_dir = args.repo
        else:
            fp_repo = args.repo

    meta = Path(quant_dir) / "refft_quantization_metadata.json"
    if not meta.is_file():
        print(f"[cli] quant metadata missing: {meta}", flush=True)
        print("[cli] run: models/smolvlm/scripts/quantize_smolvlm_pcq.sh", flush=True)
        return 2
    if not Path(fp_repo).is_dir():
        print(f"[cli] fp_repo missing: {fp_repo}", flush=True)
        return 2

    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        ids = encode_prompt(fp_repo, args.prompt)
    print(
        f"[cli] prompt_ids={len(ids)} layers={args.layers} linear={args.linear}",
        flush=True,
    )
    print(f"[cli] quant_dir={quant_dir}", flush=True)

    t0 = time.time()
    dev = Device(args.host, args.port)
    m = None
    try:
        m = create_model(
            dev,
            repo=fp_repo,
            quant_dir=quant_dir,
            layers=args.layers,
            max_prompt=max(args.max_prompt, len(ids) + 8),
            max_new=args.new_tokens,
            repack=False,
            force_repack=bool(args.force_repack),
        )
        print(
            f"[cli] model ready in {time.time() - t0:.1f}s "
            f"(force_repack={bool(args.force_repack)})",
            flush=True,
        )

        gen = m.generate(
            ids,
            max_new_tokens=args.new_tokens,
            image_path=args.image or None,
        )
        print(f"[cli] generated_ids={gen}", flush=True)
        text = try_decode(fp_repo, gen)
        print(f"[cli] generated_text={text!r}", flush=True)
        # Prefer detailed timing from generate() (TTFT vs decode TPS).
        timing = getattr(m, "last_timing", None) or {}
        if timing:
            print(
                f"[cli] TTFT={timing.get('ttft_ms', float('nan')):.1f} ms  "
                f"prompt={timing.get('prompt_tokens')}  "
                f"new={timing.get('new_tokens')}",
                flush=True,
            )
            if timing.get("prefill_tok_s") is not None:
                print(
                    f"[cli] prefill_tok/s={timing['prefill_tok_s']:.1f}  "
                    f"prefill_ms={timing.get('prefill_ms', 0):.1f}  "
                    f"chunk={timing.get('prefill_chunk_sz', '?')}",
                    flush=True,
                )
            if timing.get("decode_steps", 0) > 0:
                extra = ""
                if "tps_dsp" in timing:
                    extra = f"  (decode_only; TPS_dsp={timing['tps_dsp']:.2f})"
                elif timing.get("mode") == "server_auto_generate":
                    extra = (
                        f"  (server_auto; rpc={timing.get('client_rpc_ms', 0):.0f}ms)"
                    )
                print(
                    f"[cli] decode_tok/s={timing['tps']:.2f}  "
                    f"ms/tok={timing['ms_per_tok']:.1f}{extra}",
                    flush=True,
                )
                st = timing.get("decode_stage_ms_per_tok") or {}
                if st:
                    print(
                        f"[cli] host profile ms/tok: "
                        f"embed={st.get('embed', 0):.1f} "
                        f"pack={st.get('pack_io', 0):.1f} "
                        f"write={st.get('page_write', 0):.1f} "
                        f"dsp={st.get('dsp', 0):.1f} "
                        f"read={st.get('page_read', 0):.1f}",
                        flush=True,
                    )

        if args.profile:
            from smolvlm2.modeling_smolvlm import (
                PROF_NAMES,
                pack_norm_gammas_f16,
            )

            print("[cli] DSP op-level profile (profiled decode rebind)…", flush=True)
            # Rebind with marks; keep KV from generate so SDPA sees a real cache.
            m.bind_programs(len(ids), m._weight_map, profile_decode=True)
            norms = pack_norm_gammas_f16(m.pkg, m.layout)
            # Use last generated tokens as continuing decode steps.
            seed = gen[-1] if gen else ids[-1]
            pos0 = len(ids) + max(0, len(gen) - 1)
            n_prof = max(1, args.profile_steps)
            agg = {name: 0.0 for name in PROF_NAMES.values()}
            walls = []
            tok = seed
            for s in range(n_prof):
                r = m.profile_decode_step(pos0 + s, tok, norms)
                walls.append(r["wall_ms"])
                tok = r["next_token"]
                for row in r["regions"]:
                    agg[row["name"]] = agg.get(row["name"], 0.0) + row["ms"]
                print(
                    f"[cli] prof step {s + 1}/{n_prof} wall={r['wall_ms']:.1f} ms "
                    f"dsp_sum={r['dsp_total_ms']:.1f} ms next={tok}",
                    flush=True,
                )
            print(
                f"[cli] DSP region ms/tok (avg over {n_prof} steps, "
                f"all {args.layers} layers summed):",
                flush=True,
            )
            order = [
                "load_io",
                "attn_in",
                "rope",
                "kv_export",
                "sdpa",
                "o_proj",
                "mlp",
                "final",
                "lm_head",
                "whole",
            ]
            total = sum(agg[n] for n in order if n != "whole") / n_prof
            print(f"{'region':>12} {'ms/tok':>10} {'%dsp':>7}  bar", flush=True)
            for name in order:
                ms = agg.get(name, 0.0) / n_prof
                pct = (100.0 * ms / total) if total > 0 and name != "whole" else 0.0
                bar = "#" * int(round(min(40, pct / 2.5))) if name != "whole" else ""
                print(
                    f"{name:>12} {ms:10.2f} {pct:6.1f}%  {bar}",
                    flush=True,
                )
            print(
                f"[cli] DSP stages total={total:.1f} ms/tok  "
                f"wall_avg={sum(walls) / len(walls):.1f} ms",
                flush=True,
            )
            m.last_dsp_profile = {
                "steps": n_prof,
                "layers": args.layers,
                "ms_per_tok": {k: v / n_prof for k, v in agg.items()},
                "dsp_stages_total_ms": total,
                "wall_ms_avg": sum(walls) / len(walls),
            }

        return 0
    finally:
        if m is not None:
            try:
                m.free()
            except Exception:
                pass
        dev.close()


if __name__ == "__main__":
    raise SystemExit(main())
