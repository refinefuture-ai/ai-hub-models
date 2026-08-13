#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Qwen3-4B VISA CLI — same structure as ``models.smolvlm.cli``.

Weights are hexagon w4 planar I8 + f16 scale (``model.safetensors``). Host
re-packs WH-I4. **Embed is host-only**. DSP runs decoder + lm_head argmax.

**VA ownership (client-only, ``qwen3_4b_cli_fast`` partition)::**

* weight pack: **3×12-layer parts**, real 2 MiB-aligned pages (~582+582+954 MiB)
* arenas sized to **layout need** (not forced full 1 GiB cache for short prompts)
* embed host-only; pin-all under 3.5 GiB plan / 3.8 GiB DMA window

Example::

    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python3 -m qwen3_4b.cli \\
        --host 10.10.0.151 --port 5599 \\
        --repo /workspace/research/tmp/qwen3_4b_instruct_2507_w4a16_pcq_safetensors \\
        --layers 36 --new_tokens 16 \\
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
_PY = _HERE.parent.parent  # .../visa/python
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from refft.client import Device  # noqa: E402

from qwen3_4b.config import DEFAULT_PROMPT_IDS  # noqa: E402
from qwen3_4b.modeling import (  # noqa: E402
    CACHE_PAGE_BYTES,
    DEFAULT_LINEAR_MODE,
    FASTRPC_DMA_WINDOW_BYTES,
    FASTRPC_VA_CAP_BYTES,
    FASTRPC_VA_PLAN_BYTES,
    IO_PAGE_BYTES,
    LAYERS_PER_PART,
    NATIVE_ARENA_BYTES,
    PROF_FA_NAMES,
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
    prompt = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    return list(tok.encode(prompt).ids)


def _try_encode_with_transformers(fp_repo: str, text: str) -> list[int] | None:
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(fp_repo, trust_remote_code=True)
        if hasattr(tok, "apply_chat_template"):
            messages = [{"role": "user", "content": text}]
            ids = tok.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors=None
            )
            if isinstance(ids, list):
                return list(ids)
        enc = tok(text, return_tensors=None, add_special_tokens=True)
        return list(enc["input_ids"])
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
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument(
        "--fp_repo",
        default="",
        help="HF / tokenizer root (defaults to --repo).",
    )
    ap.add_argument(
        "--quant_dir",
        default="",
        help="Weight root (hexagon w4 I8+f16). Defaults to --repo.",
    )
    ap.add_argument(
        "--repo",
        default="/workspace/research/tmp/qwen3_4b_instruct_2507_w4a16_pcq_safetensors",
        help="Alias: single dir for tokenizer + weights when "
        "--fp_repo/--quant_dir empty.",
    )
    ap.add_argument("--layers", type=int, default=36)
    ap.add_argument("--new_tokens", type=int, default=16)
    ap.add_argument(
        "--max_prompt",
        type=int,
        default=128,
        help="Max prompt tokens (KV capacity). Prefill chunked by "
        "PREFILL_CHUNK (default auto→64).",
    )
    ap.add_argument(
        "--prefill_only",
        action="store_true",
        help="Register prefill only and stop after the first token. Each "
        "prog_register maps the whole pin-all weight set, so at 36 "
        "layers (~2.1 GiB) registering prefill and decode both walks "
        "past the FastRPC window (err=1 on the last weight page).",
    )
    ap.add_argument("--prompt", default="Who are you?")
    ap.add_argument("--ids", default="", help="Comma-separated token ids override.")
    ap.add_argument(
        "--linear",
        default=os.environ.get("REFFT_LINEAR", DEFAULT_LINEAR_MODE),
        help="Linear path for HMX decode: hmx/mma (default).",
    )
    ap.add_argument(
        "--profile",
        action="store_true",
        help="After generate, rebind decode with DSP PROFILE_MARK and report "
        "per-stage us.",
    )
    ap.add_argument(
        "--profile_steps",
        type=int,
        default=4,
        help="Profiled decode steps to average (default 4).",
    )
    ap.add_argument(
        "--no_repack",
        action="store_true",
        help="Prefer server page_N.bin cache (default).",
    )
    ap.add_argument(
        "--force_repack",
        action="store_true",
        help="Ignore server bins; host-pack WH-I4 and re-upload.",
    )
    ap.add_argument(
        "--bin_dir",
        default=os.environ.get("REFFT_QWEN3_BIN_DIR", ""),
        help="Server-local page_N.bin dir (REFFT_QWEN3_BIN_DIR).",
    )
    ap.add_argument(
        "--host_bin_dir",
        default=os.environ.get("REFFT_QWEN3_HOST_BIN_DIR", ""),
        help="Host metadata.json dir (REFFT_QWEN3_HOST_BIN_DIR).",
    )
    args = ap.parse_args(argv)

    os.environ["REFFT_LINEAR"] = args.linear
    if args.profile:
        # Bind decode with PROFILE_MARK from the start (no post-generate rebind).
        os.environ["REFFT_PROFILE_DECODE"] = "1"
    if args.bin_dir:
        os.environ["REFFT_QWEN3_BIN_DIR"] = args.bin_dir
    if args.host_bin_dir:
        os.environ["REFFT_QWEN3_HOST_BIN_DIR"] = args.host_bin_dir

    # NATIVE only: create_model sizes cache/io from layout need (CLI_fast).
    # Do not force REFFT_CACHE_MB=1024 here — that steals pin-all VA.
    os.environ.setdefault("REFFT_NATIVE_MB", str(NATIVE_ARENA_BYTES >> 20))

    fp_repo = args.fp_repo or args.repo
    quant_dir = args.quant_dir or args.repo
    if not Path(quant_dir).is_dir():
        print(f"[cli] weight repo missing: {quant_dir}", flush=True)
        return 2
    if not Path(fp_repo).is_dir():
        print(f"[cli] fp_repo missing: {fp_repo}", flush=True)
        return 2
    if not (Path(quant_dir) / "model.safetensors").is_file():
        print(f"[cli] model.safetensors missing under {quant_dir}", flush=True)
        return 2

    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        try:
            ids = encode_prompt(fp_repo, args.prompt)
        except RuntimeError as e:
            ids = list(DEFAULT_PROMPT_IDS)
            print(
                f"[cli] tokenizer unavailable ({e}); DEFAULT_PROMPT_IDS n={len(ids)}",
                flush=True,
            )

    print(
        f"[cli] prompt_ids={len(ids)} layers={args.layers} linear={args.linear}",
        flush=True,
    )
    print(f"[cli] quant_dir={quant_dir}", flush=True)
    print(
        "[cli] smol-aligned  dsp_lmhead=always  "
        "(pf+dc retain=1 shared weights / sess.generate; "
        "SDPA flash→decode fused_fp16)",
        flush=True,
    )
    print(
        f"[cli] VA plan {FASTRPC_VA_PLAN_BYTES >> 20} MiB / "
        f"dma window {FASTRPC_DMA_WINDOW_BYTES >> 20} MiB / "
        f"cap {FASTRPC_VA_CAP_BYTES >> 20} MiB; "
        f"weight parts={LAYERS_PER_PART}L "
        f"(cache/io caps {CACHE_PAGE_BYTES >> 20}/{IO_PAGE_BYTES >> 20} MiB, "
        f"sized to need in create_model)",
        flush=True,
    )

    t0 = time.time()
    # runtime_config is applied inside create_model (before any alloc).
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
            ids, max_new_tokens=args.new_tokens, prefill_only=args.prefill_only
        )
        print(f"[cli] generated_ids={gen}", flush=True)
        text = try_decode(fp_repo, gen)
        print(f"[cli] generated_text={text!r}", flush=True)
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
                if timing.get("mode") == "host_embed_decode":
                    extra = (
                        f"  (host_embed; rpc={timing.get('client_rpc_ms', 0):.0f}ms)"
                    )
                print(
                    f"[cli] decode_tok/s={timing['tps']:.2f}  "
                    f"ms/tok={timing['ms_per_tok']:.1f}{extra}",
                    flush=True,
                )

        if args.profile:
            from qwen3_4b.modeling import (
                PROF_NAMES,
                pack_norm_gammas_f16,
            )

            # Decode must be bound with profile_decode=True from generate
            # (REFFT_PROFILE_DECODE=1). Never rebind after pin-all (mmap err=26).
            print("[cli] DSP op-level profile…", flush=True)
            if not getattr(m, "_dc_profiled", False):
                print(
                    "[cli] profile skipped: decode not profile-bound. "
                    "Use --profile (sets REFFT_PROFILE_DECODE=1 before generate).",
                    flush=True,
                )
            else:
                norms = pack_norm_gammas_f16(m.pkg, m.layout)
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
                        agg[row["name"]] = agg.get(row["name"], 0.0) + row["mcyc"]
                    agg["__qtimer__"] = agg.get("__qtimer__", 0.0) + r.get(
                        "qtimer_ticks", 0
                    )
                    print(
                        f"[cli] prof step {s + 1}/{n_prof} wall={r['wall_ms']:.1f} ms "
                        f"dsp_sum={r['dsp_total_mcyc']:.2f} Mcyc next={tok}",
                        flush=True,
                    )
                print(
                    f"[cli] DSP region Mcyc/tok (avg over {n_prof} steps, "
                    f"all {args.layers} layers summed):",
                    flush=True,
                )
                # The indented names are decode-only sub-regions carved OUT of
                # the row above them (attn_in/o_proj/mlp_down each also cover a
                # norm/quant/residual), so they are siblings in the total, not
                # nested double counting -- they print under their parent to
                # show which part of it is the linear.
                order = [
                    "load_io",
                    "attn_in",
                    "  qkv_linear",
                    "rope",
                    "kv_export",
                    "sdpa",
                    "  o_quant_ah",
                    "o_proj",
                    "  o_linear",
                    "mlp_in",
                    "mlp_gate_up",
                    "mlp_silu",
                    "  down_pack_ah",
                    "mlp_down",
                    "  down_linear",
                    *["  " + n for n in PROF_FA_NAMES],
                    "final",
                    "lm_head",
                    "whole",
                ]
                # Engine-reported DeepK accounting. These overlap the linear
                # marks above (they measure inside them) and are already in us,
                # so they print separately and stay out of the total. Decode is
                # weight-bandwidth bound, so the DMA/compute split and the slot
                # count are what explain the linears.
                # deepk_epi was missing from this list, which is why a newly
                # added bracket read as absent rather than as zero. The list is
                # hand-maintained against the label map; when they drift, the
                # data is fine and only the display lies.
                engine = [
                    "  deepk_wall",
                    "  deepk_dma_wait",
                    "  deepk_compute",
                    "  deepk_open_wave",
                    "  deepk_epi",
                ]
                # PER-PROJECTION, which is the only form in which "is this
                # projection's compute hidden under its own DMA" is answerable.
                # The aggregate above sums all four and cannot say which one
                # is exposed; the marks cannot either, because cross-op
                # prefetch moves bytes outside the mark that names them.
                from qwen3_4b.modeling import PROF_ENG_BASES

                engine += [
                    f"  eng.{nm}.{fld}"
                    for _, nm in PROF_ENG_BASES
                    for fld in ("wall", "dma", "compute", "open")
                ]
                total = sum(agg[n] for n in order if n != "whole") / n_prof
                # Effective clock from the qtimer/pcycles pair, so the Mcyc
                # column can be stated in ms without assuming a frequency.
                _qt = agg.get("__qtimer__", 0.0) / n_prof
                ghz = (total * 1e6 / (_qt / 19.2e6) / 1e9) if _qt > 0 else 0.0
                print(
                    f"{'region':>12} {'Mcyc/tok':>10} {'ms':>9} {'%dsp':>7}  bar",
                    flush=True,
                )
                for name in order:
                    ms = agg.get(name, 0.0) / n_prof  # Mcycles, see PCyclesNow
                    _ms = (ms / ghz) if ghz > 0 else 0.0
                    pct = (100.0 * ms / total) if total > 0 and name != "whole" else 0.0
                    bar = (
                        "#" * int(round(min(40, pct / 2.5))) if name != "whole" else ""
                    )
                    print(
                        f"{name:>12} {ms:10.2f} {_ms:8.2f}ms {pct:6.1f}%  {bar}",
                        flush=True,
                    )
                for name in engine:
                    # Unconditionally, including zero. `if v > 0` hid the
                    # difference between "this region cost nothing" and "this
                    # region was never recorded", which is exactly the question
                    # when a newly added bracket reads empty.
                    v = agg.get(name, 0.0) / n_prof
                    seen = name in agg
                    print(
                        f"{name:>16} {v:10.2f} Mcyc  (engine, overlaps the "
                        f"marks above{'' if seen else '; NOT RECORDED'})",
                        flush=True,
                    )
                # What is left of the DeepK wall once the opening wave and the
                # HMX work are taken out is steady-state weight-DMA wait: the
                # part a cross-op prefetch does NOT reach, because it is
                # exposed only where compute is too small to cover it.
                _w = agg.get("  deepk_wall", 0.0) / n_prof
                _d = agg.get("  deepk_dma_wait", 0.0) / n_prof
                _c = agg.get("  deepk_compute", 0.0) / n_prof
                if _w > 0.0:
                    # If the DMA never idles, it is busy for both the wait and
                    # the compute, so this ratio is its utilisation. At ~100%
                    # the transfer is the wall and no extra buffering helps.
                    print(
                        f"{'  dma_busy_pct':>16} "
                        f"{100.0 * (_d + _c) / _w:10.1f} %  "
                        f"((wait+compute)/wall)",
                        flush=True,
                    )
                    # Self-check the engine's own clock against physics. The
                    # weight bytes are exactly known -- int4, so k*n/2 per
                    # linear per layer -- and this DDR tops out at a measured
                    # 54.4 GB/s. If wall implies more than that, wall is not
                    # covering the whole stream and its split into
                    # wait/compute/open cannot be trusted either. That check is
                    # the point: deepk_wall read 17.28 Mcyc while gate_up, half
                    # the traffic, had no engine timing at all.
                    _cfg = m.cfg
                    _L, _H, _I = m.n_layers, _cfg.hidden, _cfg.intermediate
                    _qw = _cfg.q_width
                    _kvw = _cfg.kv_width
                    _mb = (
                        _L
                        * (
                            _H * (_qw + 2 * _kvw)  # qkv
                            + _qw * _H  # o
                            + 2 * _H * _I  # gate + up
                            + _I * _H
                        )
                        / 2.0
                        / 1e6
                    )  # int4
                    _sec = _w / ghz / 1e3 if ghz > 0 else 0.0  # Mcyc / GHz -> s
                    if _sec > 0.0:
                        print(
                            f"{'  deepk_GBps':>16} {_mb / _sec / 1e3:10.2f} "
                            f"GB/s  ({_mb:.0f} MB / {_sec * 1e3:.1f} ms; "
                            f"DDR wall 54.4)",
                            flush=True,
                        )
                print(
                    f"[cli] DSP stages total_Mcyc={total:.2f}"
                    + (
                        f" = {total / ghz:.2f} ms @ {ghz:.3f} GHz (measured)"
                        if ghz > 0
                        else ""
                    )
                    + f"  wall_avg={sum(walls) / len(walls):.1f} ms",
                    flush=True,
                )
                m.last_dsp_profile = {
                    "steps": n_prof,
                    "layers": args.layers,
                    "ms_per_tok": {k: v / n_prof for k, v in agg.items()},
                    "dsp_stages_total_ms": total,
                    "wall_ms_avg": sum(walls) / len(walls),
                }

        first = gen[0] if gen else -1
        # Hard gate: numpy oracle + DSP agree first_token=40 for "Who are you?".
        # Full 8-tok sequence (host_embed): coherent Qwen
        # reply; legacy id list [40,325,32622,…] decodes as gibberish with this
        # tokenizer and is no longer the gate.
        golden_seq = [40, 1079, 1207, 16948, 11, 264, 3460, 12934]
        seq_ok = len(gen) >= 8 and gen[:8] == golden_seq
        if first == 40 and seq_ok:
            print("GOLDEN PASS (first_token=40, sequence match)")
            return 0
        if first == 40:
            # NOT a pass. first_token only exercises prefill; everything that
            # goes wrong per-layer in decode still produces 40 and then
            # diverges. This branch used to print "GOLDEN PASS ... (rebaseline
            # ...)" and return 0, and it duly reported a pass for a decode that
            # emitted [40, 86932, 67817, 118082, ...] -- a residency claim
            # surviving into the next layer, so QKV read the previous layer's
            # activation. Saying PASS there is how such a change ships.
            print(
                f"GOLDEN FAIL: first_token=40 but sequence diverges\n"
                f"  got      {gen[:8]}\n"
                f"  expected {golden_seq}\n"
                f"  (decode is wrong; prefill may well be fine)"
            )
            return 1
        print(f"GOLDEN FAIL: first_token={first} (golden=40)")
        return 1
    finally:
        if m is not None:
            try:
                m.free()
            except Exception:
                pass
        dev.close()


if __name__ == "__main__":
    raise SystemExit(main())
