#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Export a **Python-VISA-identical** Hexagon serving bundle for GLM-4.6V-Flash.

Hard rule: ``refft-hexagon`` must run the **same** weight pages and **same**
program bytes that Python ``pack_text_weights`` + ``build_prefill_program`` /
``build_decode_program`` produce. No C++ parallel emit on the production path.

GLM L40 does not fit FastRPC pin-all (~5 GiB weights). Programs are emitted as
**multi-part** paged images (one VISA image per weight page / lm_head child)
with ``resident_window=2`` so GenericVisaLmSession can
``RegisterPagedProgram``.

Bundle layout::

  out_dir/
    serving_manifest.json
    metadata.json
    page_0.bin …
    embed_f16.bin
    norms_f16.bin
    programs/
      decode_p{i}.bin
      prefill_C{C}_base0_lm1_p{i}.bin
    tokenizer.json (+ config siblings when present)

Example::

  PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
    python3 -m glm46v.scripts.export_native_bundle \\
      --quant_dir /workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF \\
      --out .tmp/glm46v_bundle_l40 \\
      --layers 40 --prefill_Cs 32,64 --max_new 128 --kv_tokens 4096
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from glm46v import modeling as M


def _f32_to_f16_bits(f: np.ndarray) -> np.ndarray:
    return M.f32_to_f16_bits(np.asarray(f, dtype=np.float32))


def export_embed_f16(pkg: M.SafeTensorsRepo, cfg: M.Glm46vConfig) -> bytes:
    """f16[V][H_pad] embed table for host_ops.embed (dsp_token path)."""
    key = "model.language_model.embed_tokens.weight"
    if not pkg.has(key):
        # Some exports put embed next to dense HF root.
        raise FileNotFoundError(f"missing embed tensor {key}")
    enc = pkg.encoding(key) or {}
    zp = int(enc.get("zero_point", 128))
    codes = pkg.u8(key)
    scales = pkg.scale_f32(key)
    V, Hn = int(codes.shape[0]), int(codes.shape[1])
    Hp = cfg.hidden_pad
    if V != cfg.vocab:
        raise ValueError(f"embed vocab {V} != cfg {cfg.vocab}")
    take = min(Hn, Hp)
    # Stream in chunks to keep peak RSS reasonable.
    out = np.zeros((V, Hp), dtype=np.float32)
    chunk = 4096
    for lo in range(0, V, chunk):
        hi = min(V, lo + chunk)
        q = codes[lo:hi, :take].astype(np.int16) - zp
        rows = q.astype(np.float32) * scales[lo:hi, None]
        out[lo:hi, :take] = rows
    return _f32_to_f16_bits(out).tobytes()


def _part_weight_catalog_ids(lay: M.Layout, part: int) -> list[str]:
    """Catalog weight ids (w0, w1, …) for one paged pipeline child."""
    p0 = int(lay.part_first_page[part])
    p1 = int(lay.part_first_page[part + 1])
    return [f"w{g}" for g in range(p0, p1)]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model_dir",
        default=os.environ.get(
            "MODEL_DIR", "/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF"
        ),
        help="HF / quant root for tokenizer + optional dense assets",
    )
    ap.add_argument(
        "--quant_dir",
        default=os.environ.get(
            "QUANT_DIR", "/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF"
        ),
        help="W4DA16 PCQ root (model.safetensors + refft_quantization_metadata.json)",
    )
    ap.add_argument("--out", required=True, help="output bundle directory")
    ap.add_argument("--layers", type=int, default=int(os.environ.get("LAYERS", "40")))
    ap.add_argument(
        "--max_new", type=int, default=int(os.environ.get("MAX_NEW", "128"))
    )
    ap.add_argument(
        "--prefill_Cs",
        default=os.environ.get("PREFILL_CS", "32,64"),
        help="comma list of single-shot prefill lengths (base_pos=0, lm_head=1)",
    )
    ap.add_argument(
        "--kv_tokens",
        type=int,
        default=int(os.environ.get("KV_TOKENS", "4096")),
        help="KV capacity (0 → max(prefill_Cs)+max_new)",
    )
    ap.add_argument(
        "--prefill_chunk",
        type=int,
        default=int(os.environ.get("PREFILL_CHUNK", "0")),
        help="If >0, also emit multi-chunk reusable graphs (runtime base_pos)",
    )
    ap.add_argument(
        "--sdpa",
        default=os.environ.get("REFFT_SDPA_PATH", "fused_fp16"),
        help="Prefill SDPA path (production IQ-9075: fused_fp16)",
    )
    ap.add_argument(
        "--linear_layout",
        default=os.environ.get("REFFT_GLM_LINEAR_LAYOUT", "wh_dual"),
        help="WH pack: wh | wh_dual (DeepK dual-ACC) | rm",
    )
    ap.add_argument(
        "--resident_window",
        type=int,
        default=int(os.environ.get("REFFT_GLM46V_RESIDENT_WINDOW", "2")),
        help="PagedPipeline resident_window (default 2; never pin-all for L40)",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    # Production path env (match run_cli_on_213.sh).
    sdpa = str(args.sdpa).strip().lower() or "fused_fp16"
    os.environ["REFFT_SDPA_PATH"] = sdpa
    os.environ.setdefault("REFFT_VISA_LINEAR_DEEPK", "1")
    os.environ.setdefault("REFFT_GLM_ROTARY_DIM", "64")
    os.environ.setdefault("REFFT_LMHEAD_F32", "1")
    os.environ["REFFT_GLM46V_RESIDENT_WINDOW"] = str(int(args.resident_window))

    model_dir = os.path.abspath(args.model_dir)
    quant_dir = os.path.abspath(args.quant_dir) if args.quant_dir else model_dir
    weight_root = quant_dir if quant_dir else model_dir
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    prog_dir = os.path.join(out, "programs")
    os.makedirs(prog_dir, exist_ok=True)

    layers = int(args.layers)
    max_new = int(args.max_new)
    prefill_Cs = [int(x) for x in str(args.prefill_Cs).split(",") if x.strip()]
    if not prefill_Cs:
        raise SystemExit("empty --prefill_Cs")
    for c in prefill_Cs:
        if c <= 0 or (c % M.PREFILL_M_ALIGN) != 0:
            raise SystemExit(
                f"prefill C={c} must be >0 and multiple of {M.PREFILL_M_ALIGN}"
            )

    meta_path = os.path.join(weight_root, "refft_quantization_metadata.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(meta_path)
    st_path = os.path.join(weight_root, "model.safetensors")
    if not os.path.isfile(st_path):
        raise FileNotFoundError(st_path)

    cfg = M.Glm46vConfig()
    if layers > cfg.layers:
        raise SystemExit(f"--layers={layers} > cfg.layers={cfg.layers}")
    pkg = M.SafeTensorsRepo(weight_root, quant_meta_path=meta_path)

    layout = str(args.linear_layout).lower()
    print(
        f"[export] pack_text_weights layers={layers} layout={layout} "
        f"from={weight_root} sdpa={sdpa}",
        flush=True,
    )
    pages, layer_map, lm_meta = M.pack_text_weights(pkg, cfg, layers, layout=layout)
    for i, blob in enumerate(pages):
        path = os.path.join(out, f"page_{i}.bin")
        with open(path, "wb") as f:
            f.write(blob)
        print(f"[export] page_{i}.bin {len(blob) / 1e6:.1f} MB", flush=True)

    prefill_chunk = int(args.prefill_chunk)
    if prefill_chunk < 0:
        raise SystemExit("--prefill_chunk must be >= 0")
    if prefill_chunk > 0 and (prefill_chunk % M.PREFILL_CHUNK_ALIGN) != 0:
        raise SystemExit(
            f"--prefill_chunk={prefill_chunk} must be multiple of "
            f"{M.PREFILL_CHUNK_ALIGN}"
        )

    kv_tokens = int(args.kv_tokens)
    if kv_tokens <= 0:
        kv_tokens = max(prefill_Cs) + max_new
        if prefill_chunk > 0:
            kv_tokens = max(kv_tokens, prefill_chunk * 4 + max_new)

    resident_window = max(1, int(args.resident_window))

    dec_lay = M.make_layouts(cfg, layers, max(prefill_Cs), max_new, kv_tokens=kv_tokens)
    M.attach_weight_parts(dec_lay, layer_map, lm_meta)
    n_parts = dec_lay.num_parts

    print(
        f"[export] build_decode multi-part n_parts={n_parts} "
        f"kv_cap={dec_lay.kv_capacity} window={resident_window}",
        flush=True,
    )
    decode_parts: list[dict[str, Any]] = []
    decode_total = 0
    for p in range(n_parts):
        img = M.build_decode_program(dec_lay, part=p)
        name = f"decode_p{p}.bin"
        with open(os.path.join(prog_dir, name), "wb") as f:
            f.write(img)
        wids = _part_weight_catalog_ids(dec_lay, p)
        decode_parts.append(
            {
                "path": f"programs/{name}",
                "bytes": len(img),
                "weights": wids,
                "part": p,
            }
        )
        decode_total += len(img)
        print(f"[export] {name} {len(img)} B weights={wids}", flush=True)

    programs: list[dict[str, Any]] = [
        {
            "id": "decode",
            "kind": "decode",
            "path": decode_parts[0]["path"],
            "bytes": decode_total,
            "kv_capacity": dec_lay.kv_capacity,
            "retain": False,
            "resident_window": resident_window,
            "parts": decode_parts,
            "weights": [f"w{i}" for i in range(len(pages))],
        }
    ]

    def _emit_prefill(C: int, *, base: int = 0, run_lm: bool = True) -> None:
        pf_lay = M.make_layouts(cfg, layers, C, max_new, kv_tokens=kv_tokens)
        M.attach_weight_parts(pf_lay, layer_map, lm_meta)
        part_list: list[dict[str, Any]] = []
        total = 0
        for p in range(pf_lay.num_parts):
            do_lm = bool(
                M.is_lm_head_only_part(pf_lay, p)
                or (
                    not any(
                        M.is_lm_head_only_part(pf_lay, q)
                        for q in range(pf_lay.num_parts)
                    )
                    and p == pf_lay.num_parts - 1
                    and run_lm
                )
            )
            img = M.build_prefill_program(
                pf_lay, C, base_pos=base, run_lm_head=do_lm, part=p
            )
            name = f"prefill_C{C}_base{base}_lm{1 if run_lm else 0}_p{p}.bin"
            with open(os.path.join(prog_dir, name), "wb") as f:
                f.write(img)
            wids = _part_weight_catalog_ids(pf_lay, p)
            part_list.append(
                {
                    "path": f"programs/{name}",
                    "bytes": len(img),
                    "weights": wids,
                    "part": p,
                }
            )
            total += len(img)
            print(f"[export] {name} {len(img)} B weights={wids}", flush=True)
        pid = f"prefill_c{C}_lm{1 if run_lm else 0}"
        programs.append(
            {
                "id": pid,
                "kind": "prefill",
                "path": part_list[0]["path"],
                "bytes": total,
                "C": C,
                "base_pos": base,
                "run_lm_head": run_lm,
                "runtime_base_pos": False,
                "pf_base_pos": 0,
                "pf_token_out": pf_lay.pf_token_out,
                "pf_lm_token_row": int(pf_lay.pf_lm_token_row),
                "runtime_lm_token_row": True,
                "pf_in": pf_lay.pf_in,
                "pf_out": pf_lay.pf_out,
                "kv_capacity": pf_lay.kv_capacity,
                "retain": False,
                "resident_window": resident_window,
                "parts": part_list,
                "weights": [f"w{i}" for i in range(len(pages))],
            }
        )

    for C in prefill_Cs:
        print(f"[export] build_prefill C={C} multi-part…", flush=True)
        _emit_prefill(C, base=0, run_lm=True)

    if prefill_chunk > 0:
        print(
            f"[export] multi-chunk graphs C={prefill_chunk} "
            f"(lm0 + lm1) — baked base_pos=0 only; host re-binds for long ctx",
            flush=True,
        )
        _emit_prefill(prefill_chunk, base=0, run_lm=False)
        _emit_prefill(prefill_chunk, base=0, run_lm=True)

    print("[export] embed_f16 + norms…", flush=True)
    emb = export_embed_f16(pkg, cfg)
    with open(os.path.join(out, "embed_f16.bin"), "wb") as f:
        f.write(emb)
    norms = M.pack_norm_gammas_f16(pkg, dec_lay)
    with open(os.path.join(out, "norms_f16.bin"), "wb") as f:
        f.write(norms)

    man: dict[str, Any] = {
        "version": 1,
        "identity": "python_visa_modeling_only",
        "rule": (
            "Native serving loads serving_manifest.json + metadata.json + "
            "page_*.bin + programs/*_p{i}.bin via RegisterPagedProgram. "
            "No C++ program emit."
        ),
        "sdpa_path": sdpa,
        "sdpa_prefill": sdpa,
        "sdpa_decode": "fused_fp16",
        "linear_layout": layout,
        "layers": layers,
        "max_new": max_new,
        "kv_tokens": kv_tokens,
        "kv_capacity": dec_lay.kv_capacity,
        "source": weight_root,
        "model_dir": model_dir,
        "model_family": "glm46v",
        "hidden": cfg.hidden,
        "hidden_pad": cfg.hidden_pad,
        "head_dim": cfg.head_dim,
        "head_dim_pad": cfg.head_dim_pad,
        "heads": cfg.heads,
        "kv_heads": cfg.kv_heads,
        "vocab": cfg.vocab,
        "eos_token_id": cfg.eos_token_id,
        "pad_token_id": cfg.pad_token_id,
        "rope_theta": float(cfg.rope_theta),
        "partial_rotary_factor": float(cfg.partial_rotary_factor),
        "page_count": len(pages),
        "page_sizes": [len(p) for p in pages],
        "weight_map": M._weight_map_to_json(layer_map),
        "lm_meta": {
            k: int(v) for k, v in lm_meta.items() if isinstance(v, (int, np.integer))
        },
        "dc_hidden_out": dec_lay.dc_hidden_out,
        # DSP lm_head argmax path — no host sampling plane.
        "dc_final_hidden": -1,
        "dc_pos": dec_lay.dc_pos,
        "dc_rope": dec_lay.dc_rope,
        "dc_norms": dec_lay.dc_norms,
        "dc_in": dec_lay.dc_in,
        "embed_bytes": len(emb),
        "norms_bytes": len(norms),
        "resident_window": resident_window,
        "num_parts": n_parts,
        "programs": programs,
    }
    catalog_pages = [
        {"id": f"w{i}", "path": f"page_{i}.bin", "role": "weight"}
        for i in range(len(pages))
    ]
    man["catalog"] = {
        "pages": catalog_pages,
        "programs": [
            {
                "id": p.get("id", p["kind"]),
                "kind": p["kind"],
                "path": p["path"],
                "retain": p.get("retain", False),
                "weights": p.get("weights", []),
                "parts": p.get("parts", []),
                "resident_window": p.get("resident_window", resident_window),
            }
            for p in programs
        ],
    }
    man["recipe"] = {
        "type": "causal_lm_generate",
        "select_prefill": "pad_to_nearest_C",
        "decode_prog": "decode",
        "eos_token_id": int(cfg.eos_token_id),
    }
    man["host_ops"] = {
        "embed": {
            "blob": "embed_f16.bin",
            "placement": "host_only",
            "dtype": "fp16",
            "gather": "token_row",
        },
        "norms": {"blob": "norms_f16.bin"},
        "rope": {"source": "host_table"},
        "logits": {"mode": "dsp_token"},
        "prefill_chunk_align": int(M.PREFILL_M_ALIGN),
    }

    with open(os.path.join(out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
        f.write("\n")

    serving = {
        "version": 1,
        "format": "refft.hexagon.serving.v1",
        "model": "glm46v",
        "generation_kind": "causal",
        "task": "causal_lm",
        "backend": "hexagon",
        "identity": "python_visa_modeling_only",
        "metadata": "metadata.json",
        "tokenizer_dir": ".",
        "has_vision": False,
        "rule": (
            "Native serving loads serving_manifest.json + metadata.json + "
            "page_*.bin + multi-part programs/*.bin. No C++ program emit."
        ),
    }
    with open(os.path.join(out, "serving_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(serving, f, indent=2)
        f.write("\n")

    tok_roots = (model_dir, quant_dir, weight_root)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.json",
        "chat_template.jinja",
        "generation_config.json",
        "config.json",
    ):
        for root in tok_roots:
            src = os.path.join(root, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(out, name))
                print(f"[export] serving resource {name}", flush=True)
                break

    # Embed Jinja into tokenizer_config.json so RFTB staging (which may only
    # materialize the two JSON files) still applies GLM chat template.
    cfg_path = os.path.join(out, "tokenizer_config.json")
    jinja_path = os.path.join(out, "chat_template.jinja")
    if os.path.isfile(cfg_path) and os.path.isfile(jinja_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                tcfg = json.load(f)
            if not tcfg.get("chat_template"):
                with open(jinja_path, encoding="utf-8") as f:
                    tcfg["chat_template"] = f.read()
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump(tcfg, f, ensure_ascii=False, indent=2)
                    f.write("\n")
                print(
                    "[export] embedded chat_template.jinja into tokenizer_config.json",
                    flush=True,
                )
        except (OSError, json.JSONDecodeError) as e:
            print(f"[export] warn: could not embed chat_template: {e}", flush=True)

    print(f"[export] done → {out}", flush=True)
    print(
        f"[export] serving_manifest causal dsp_token parts={n_parts} "
        f"window={resident_window}",
        flush=True,
    )
    print(f"[export] programs: {[p['id'] for p in programs]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
