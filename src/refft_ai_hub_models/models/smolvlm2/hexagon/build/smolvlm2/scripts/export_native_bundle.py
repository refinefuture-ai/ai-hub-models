#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Export a **Python-VISA-identical** native CLI bundle.

Hard rule: native smolvlm_cli must run the **same** weight pages and **same**
program bytes that Python ``pack_text_weights`` + ``build_prefill_program`` /
``build_decode_program`` (+ optional ``build_vision_encoder_program``) produce.
No C++ parallel emit on the production path.

Bundle layout::

  out_dir/
    metadata.json          # weight_map, lm_meta, geometry, program index
    page_0.bin …
    embed_f16.bin          # f16[V][H_pad] — Python _ensure_embed_page
    norms_f16.bin          # decode/prefill γ blob for ``layers``
    programs/
      decode.bin
      prefill_C{C}_base{B}_lm{0|1}.bin
      vision_encoder.bin   # optional (--with_vision)
    vision_page_0.bin      # optional WH-I4 ViT weights
    vision_meta_f16.bin    # optional IO meta plane (LN + bias + post)
    vision_host_*.bin      # optional patch/pos/connector host front/back

Example::

  PYTHONPATH=…/vm/visa/python/src:…/vm/visa/python \\
    python3 -m smolvlm2.scripts.export_native_bundle \\
      --model_dir /path/HF/SmolVLM2-500M-Video-Instruct \\
      --out /tmp/smolvlm_bundle_l32 \\
      --layers 32 --prefill_Cs 14,64,78 --max_new 32 --with_vision
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

# smolvlm2 is on PYTHONPATH via tasks env (PY_DIR + PY_SRC).
from smolvlm2 import modeling_smolvlm as M
from smolvlm2.vision_encoder import (
    HostVisionEncoder,
    geometry_from_smolvlm_cfg,
)
from smolvlm2.vision_program import (
    VisionProgramConfig,
    build_vision_connector_program,
    build_vision_encoder_program,
    pack_vision_production_bundle,
    program_stats,
    resolve_vision_sdpa_path,
)


def _f32_to_f16_bits(f: np.ndarray) -> np.ndarray:
    return M.f32_to_f16_bits(np.asarray(f, dtype=np.float32))


def export_embed_f16(pkg: M.SafeTensorsRepo, cfg: M.SmolVLMConfig) -> bytes:
    """Python ``_ensure_embed_page`` payload (no page alloc)."""
    emb = pkg.f32("model.text_model.embed_tokens.weight")  # [V, H]
    V, Hn = int(emb.shape[0]), int(emb.shape[1])
    Hp = cfg.hidden_pad
    if V != cfg.vocab:
        raise ValueError(f"embed vocab {V} != cfg {cfg.vocab}")
    pad = np.zeros((V, Hp), dtype=np.float32)
    pad[:, : min(Hn, Hp)] = emb[:, : min(Hn, Hp)]
    return _f32_to_f16_bits(pad).tobytes()


def export_norms_f16(pkg: M.SafeTensorsRepo, lay: M.Layout) -> bytes:
    return M.pack_norm_gammas_f16(pkg, lay)


def export_vision(
    pkg: M.SafeTensorsRepo,
    cfg: M.SmolVLMConfig,
    out: str,
    prog_dir: str,
    *,
    vision_chunk: int = 0,
    vision_intermediate: int = 3072,
) -> dict[str, Any]:
    """Pack full DSP ViT: patch+encoder+connector programs + WH-I4 page.

    Production split (native CLI)::
      host: preprocess + im2col patches → f16[T, K]
      DSP:  vision_encoder.bin (patch linear+pos + 12L + post-LN)
      host: pixel_shuffle only → f16[Tv, Cin]
      DSP:  vision_connector.bin → f16[Tv, text_hidden]
      host: f16→f32 inject into text embeds
    """
    geo = geometry_from_smolvlm_cfg(cfg)
    ve = HostVisionEncoder(pkg, geo)
    # Infer MLP width from first layer when available.
    inter = int(vision_intermediate)
    if ve.layers:
        inter = int(ve.layers[0]["fc1_b"].shape[0])

    vcfg = VisionProgramConfig.from_geo(
        geo,
        layers=geo.vision_layers,
        intermediate=inter,
        tokens=geo.num_patches,
        sdpa_path=resolve_vision_sdpa_path(),
        chunk_tokens=int(vision_chunk),
    )
    chunk = vcfg.resolved_chunk()
    print(
        f"[export] vision DSP full T={vcfg.tokens} H={vcfg.hidden} "
        f"L={vcfg.layers} I={vcfg.intermediate} chunk={chunk} "
        f"sdpa={vcfg.sdpa_path} patch+encoder+connector",
        flush=True,
    )

    packed = pack_vision_production_bundle(
        ve.layers,
        ve.post_w,
        ve.post_b,
        ve.patch_w,
        ve.patch_b,
        ve.pos,
        ve.conn_w,
        vcfg,
        text_hidden=geo.text_hidden,
    )
    weight_blob = packed["weight_blob"]
    layer_ws = packed["layer_weights"]
    io = packed["io"]
    post_io = packed["post_ln_affine_io"]
    meta_blob = packed["meta_blob"]

    img = build_vision_encoder_program(
        vcfg,
        layer_ws,
        post_ln_affine_io=post_io,
        io=io,
        patch=packed["patch"],
        pos_io=packed["pos_io"],
    )
    st = program_stats(img)

    tv = geo.vision_tokens_after_shuffle
    cin = geo.connector_in
    conn = packed["connector"]
    # Connector IO: in [0, Tv*Cin*2), out right after.
    conn_in_io = 0
    conn_out_io = tv * cin * 2
    # K=12288 needs tiny M for HVX act-broadcast scratch (m*(k/4)*128).
    # m=1 uses decode-style schedule and stays under 8 MiB VTCM.
    conn_chunk = 1
    conn_img = build_vision_connector_program(
        tokens=tv,
        k=conn.k,
        n=conn.n,
        conn=conn,
        in_io=conn_in_io,
        out_io=conn_out_io,
        chunk_rows=conn_chunk,
        native_n=packed["connector_n_native"],
        engine="hvx",
    )
    st_conn = program_stats(conn_img)

    vpage = os.path.join(out, "vision_page_0.bin")
    with open(vpage, "wb") as f:
        f.write(weight_blob)
    vmeta = os.path.join(out, "vision_meta_f16.bin")
    with open(vmeta, "wb") as f:
        f.write(meta_blob)
    vprog_name = "vision_encoder.bin"
    with open(os.path.join(prog_dir, vprog_name), "wb") as f:
        f.write(img)
    cprog_name = "vision_connector.bin"
    with open(os.path.join(prog_dir, cprog_name), "wb") as f:
        f.write(conn_img)

    # IO page capacity: resid|q|kv|meta (+ connector staging reuse max).
    meta_end = int(packed["meta_end"])
    conn_io_need = conn_out_io + tv * packed["connector_n_native"] * 2
    io_bytes = max(
        int(io.meta + len(meta_blob) + (256 << 10)), conn_io_need + (256 << 10), 8 << 20
    )

    # Host f32 connector (and optional patch) for device fallback / debug.
    def _write_f32(name: str, arr: np.ndarray) -> str:
        path = f"vision_host_{name}_f32.bin"
        a = np.ascontiguousarray(arr, dtype=np.float32)
        with open(os.path.join(out, path), "wb") as f:
            f.write(a.tobytes())
        return path

    patch_w_2d = np.asarray(ve.patch_w, dtype=np.float32).reshape(geo.vision_hidden, -1)
    host_files = {
        "patch_w": _write_f32("patch_w", patch_w_2d),
        "patch_b": _write_f32("patch_b", ve.patch_b),
        "pos": _write_f32("pos", ve.pos),
        "conn_w": _write_f32("conn_w", ve.conn_w),
    }

    man_vis: dict[str, Any] = {
        "enabled": True,
        "dsp_full": True,
        "host": host_files,
        "tokens": vcfg.tokens,
        "hidden": vcfg.hidden,
        "heads": vcfg.heads,
        "layers": vcfg.layers,
        "intermediate": vcfg.intermediate,
        "chunk_tokens": chunk,
        "sdpa_path": vcfg.sdpa_path,
        "ln_eps": float(vcfg.ln_eps),
        "image_size": geo.image_size,
        "patch_size": geo.patch_size,
        "scale_factor": geo.scale_factor,
        "text_hidden": geo.text_hidden,
        "vision_tokens_after_shuffle": tv,
        "connector_in": cin,
        "io_resid": io.resid,
        "io_q": io.q,
        "io_kv": io.kv,
        "io_meta": io.meta,
        "io_bytes": io_bytes,
        "meta_bytes": len(meta_blob),
        "meta_end": meta_end,
        "post_ln_affine_io": post_io,
        "pos_io": packed["pos_io"],
        "patch_bias_io": packed["patch"].bias_io_offset,
        "patch_k": packed["patch_k_native"],
        "patch_n": packed["patch_n_native"],
        "page_path": "vision_page_0.bin",
        "page_bytes": len(weight_blob),
        "meta_path": "vision_meta_f16.bin",
        "program_path": f"programs/{vprog_name}",
        "program_bytes": len(img),
        "program_instrs": st["instrs"],
        "connector_program_path": f"programs/{cprog_name}",
        "connector_program_bytes": len(conn_img),
        "connector_program_instrs": st_conn["instrs"],
        "connector_in_io": conn_in_io,
        "connector_out_io": conn_out_io,
        "connector_n": packed["connector_n_native"],
        "connector_k": packed["connector_k_native"],
        "connector_n_pad": conn.n,
        "connector_k_pad": conn.k,
        "split": {
            "host_front": "im2col_patches_f16",
            "dsp": "patch_embed+pos+encoder_layers+post_layernorm",
            "host_mid": "pixel_shuffle_f16",
            "dsp_connector": "connector_linear_wh_i4",
            "host_back": "f16_to_f32_inject",
        },
    }
    print(
        f"[export] vision_page_0.bin {len(weight_blob) / 1e6:.1f} MB "
        f"meta={len(meta_blob)} B encoder={len(img)} B "
        f"connector={len(conn_img)} B instrs={st['instrs']}+{st_conn['instrs']} "
        f"flash={st['has_flash']}",
        flush=True,
    )
    return man_vis


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_dir", required=True, help="HF root (dense or with embed)")
    ap.add_argument("--quant_dir", default="", help="optional PCQ text weights")
    ap.add_argument("--out", required=True, help="output bundle directory")
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--max_new", type=int, default=32)
    ap.add_argument(
        "--prefill_Cs",
        default="14,64",
        help="comma list of single-shot prefill lengths (base_pos=0, lm_head=1)",
    )
    ap.add_argument(
        "--kv_tokens",
        type=int,
        default=0,
        help="KV capacity (0 → max(prefill_Cs, multi_chunk span)+max_new)",
    )
    ap.add_argument(
        "--prefill_chunk",
        type=int,
        default=0,
        help="If >0, also emit multi-chunk full slices of this length at "
        "base_pos=0,chunk,2*chunk,... covering kv_tokens. Enables long "
        "context (e.g. 4096) without a single C=kv program (VTCM limit). "
        "Must be multiple of 64 (HMX band).",
    )
    ap.add_argument(
        "--sdpa",
        default="flash_fp16",
        help="SDPA path for program emit (production: flash_fp16 / flash_hmx)",
    )
    ap.add_argument(
        "--with_vision",
        action="store_true",
        help="Export ViT encoder program + WH-I4 page + host patch/connector",
    )
    ap.add_argument(
        "--vision_chunk",
        type=int,
        default=0,
        help="Vision token chunk (0=auto; production often 64)",
    )
    ap.add_argument(
        "--vision_intermediate",
        type=int,
        default=3072,
        help="ViT MLP intermediate (default 3072; overridden by weight shape)",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    # Force identical graph to production: flash_fp16 == flash_hmx (sdpa_flash_fp16).
    sdpa = str(args.sdpa).strip().lower()
    if sdpa in ("flash_fp16", "flash", "fa", "auto", ""):
        sdpa = "flash_hmx"
    os.environ["REFFT_SDPA_PATH"] = sdpa
    print(
        f"[export] REFFT_SDPA_PATH={sdpa} (prefill graph must match Python)", flush=True
    )

    model_dir = os.path.abspath(args.model_dir)
    quant_dir = os.path.abspath(args.quant_dir) if args.quant_dir else ""
    weight_root = quant_dir if quant_dir else model_dir
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    prog_dir = os.path.join(out, "programs")
    os.makedirs(prog_dir, exist_ok=True)

    layers = int(args.layers)
    max_new = int(args.max_new)
    prefill_Cs = [int(x) for x in args.prefill_Cs.split(",") if x.strip()]
    if not prefill_Cs:
        raise SystemExit("empty --prefill_Cs")

    cfg = M.SmolVLMConfig()
    meta_path = None
    if quant_dir:
        meta_path = os.path.join(quant_dir, "refft_quantization_metadata.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(meta_path)
    pkg = M.SafeTensorsRepo(weight_root, quant_meta_path=meta_path)

    print(f"[export] pack_text_weights layers={layers} from={weight_root}", flush=True)
    pages, layer_map, lm_meta = M.pack_text_weights(pkg, cfg, layers)
    for i, blob in enumerate(pages):
        path = os.path.join(out, f"page_{i}.bin")
        with open(path, "wb") as f:
            f.write(blob)
        print(f"[export] page_{i}.bin {len(blob) / 1e6:.1f} MB", flush=True)

    prefill_chunk = int(args.prefill_chunk)
    if prefill_chunk < 0:
        raise SystemExit("--prefill_chunk must be >= 0")
    if prefill_chunk > 0 and (prefill_chunk % 64) != 0:
        raise SystemExit(
            f"--prefill_chunk={prefill_chunk} must be a multiple of 64 (HMX band)"
        )

    kv_tokens = int(args.kv_tokens)
    if kv_tokens <= 0:
        kv_tokens = max(prefill_Cs) + max_new
        if prefill_chunk > 0:
            # At least one full multi-chunk span for long-context decode headroom.
            kv_tokens = max(kv_tokens, prefill_chunk * 4 + max_new)
    # Decode layout (full capacity) — same as bind_programs.
    # Sequence window for make_layouts first arg is max single-shot C; KV uses
    # kv_tokens for capacity.
    dec_lay = M.make_layouts(cfg, layers, max(prefill_Cs), max_new, kv_tokens=kv_tokens)
    dec_lay.weights = layer_map
    dec_lay.lm_page = int(lm_meta.get("page", -1))
    dec_lay.lm_codes_off = int(lm_meta.get("codes_off", 0))
    dec_lay.lm_nsum_off = int(lm_meta.get("nsum_off", 0))
    dec_lay.lm_scale_off = int(lm_meta.get("scale_off", 0))

    # Decode graph: production fused_fp16 int8-KV (explicit; independent of
    # prefill flash). build_decode_program enforces this when path is flash_*.
    print(
        f"[export] build_decode_program kv_cap={dec_lay.kv_capacity} "
        f"sdpa=fused_fp16 (production decode; flash is prefill-only)",
        flush=True,
    )
    dc = M.build_decode_program(dec_lay)
    with open(os.path.join(prog_dir, "decode.bin"), "wb") as f:
        f.write(dc)
    print(f"[export] decode.bin {len(dc)} B", flush=True)

    programs: list[dict[str, Any]] = [
        {
            "id": "decode",
            "kind": "decode",
            "path": "programs/decode.bin",
            "bytes": len(dc),
            "kv_capacity": dec_lay.kv_capacity,
            "retain": True,
            "weights": [f"w{i}" for i in range(len(pages))],
        }
    ]

    def _emit_prefill(
        C: int, *, base: int = 0, run_lm: bool = True, runtime_base_pos: bool = False
    ) -> None:
        pf_lay = M.make_layouts(cfg, layers, C, max_new, kv_tokens=kv_tokens)
        pf_lay.weights = layer_map
        pf_lay.lm_page = dec_lay.lm_page
        pf_lay.lm_codes_off = dec_lay.lm_codes_off
        pf_lay.lm_nsum_off = dec_lay.lm_nsum_off
        pf_lay.lm_scale_off = dec_lay.lm_scale_off
        # File name: multi-chunk reusable graphs use base0 + runtime flag.
        name = f"prefill_C{C}_base{base}_lm{1 if run_lm else 0}.bin"
        if runtime_base_pos:
            name = f"prefill_C{C}_rtbase_lm{1 if run_lm else 0}.bin"
        print(
            f"[export] build_prefill_program C={C} base={base} "
            f"lm={run_lm} runtime_base_pos={runtime_base_pos}…",
            flush=True,
        )
        pf = M.build_prefill_program(
            pf_lay,
            C,
            base_pos=base,
            run_lm_head=run_lm,
            runtime_base_pos=runtime_base_pos,
        )
        with open(os.path.join(prog_dir, name), "wb") as f:
            f.write(pf)
        pid = (
            f"prefill_c{C}"
            + ("_rtbase" if runtime_base_pos else "")
            + (f"_lm{1 if run_lm else 0}")
        )
        programs.append(
            {
                "id": pid,
                "kind": "prefill",
                "path": f"programs/{name}",
                "bytes": len(pf),
                "C": C,
                "base_pos": base,
                "run_lm_head": run_lm,
                "runtime_base_pos": bool(runtime_base_pos),
                "pf_base_pos": pf_lay.pf_base_pos,
                "pf_token_out": pf_lay.pf_token_out,
                "pf_in": pf_lay.pf_in,
                "pf_out": pf_lay.pf_out,
                "kv_capacity": pf_lay.kv_capacity,
                "retain": True,
                "weights": [f"w{i}" for i in range(len(pages))],
            }
        )
        print(
            f"[export] {name} {len(pf)} B pf_token_out={pf_lay.pf_token_out}",
            flush=True,
        )

    for C in prefill_Cs:
        # Single-shot TTFT / short prompts: baked base_pos=0 + lm_head.
        _emit_prefill(C, base=0, run_lm=True, runtime_base_pos=False)

    if prefill_chunk > 0:
        # Long context: **two** reusable graphs only. Host writes base_pos into
        # pf_base_pos each chunk (CausalLM / ConditionalGeneration path).
        print(
            f"[export] multi-chunk reusable graphs C={prefill_chunk} "
            f"runtime_base_pos=1 kv={kv_tokens} (2 programs: lm0 + lm1)",
            flush=True,
        )
        _emit_prefill(prefill_chunk, base=0, run_lm=False, runtime_base_pos=True)
        _emit_prefill(prefill_chunk, base=0, run_lm=True, runtime_base_pos=True)

    print("[export] embed_f16 + norms…", flush=True)
    emb = export_embed_f16(pkg, cfg)
    with open(os.path.join(out, "embed_f16.bin"), "wb") as f:
        f.write(emb)
    norms = export_norms_f16(pkg, dec_lay)
    with open(os.path.join(out, "norms_f16.bin"), "wb") as f:
        f.write(norms)

    vision_meta: dict[str, Any] | None = None
    if bool(args.with_vision):
        # Vision weights always come from dense HF model_dir (not PCQ text).
        vis_pkg = pkg
        if quant_dir and os.path.abspath(weight_root) != model_dir:
            vis_pkg = M.SafeTensorsRepo(model_dir, quant_meta_path=None)
        vision_meta = export_vision(
            vis_pkg,
            cfg,
            out,
            prog_dir,
            vision_chunk=int(args.vision_chunk),
            vision_intermediate=int(args.vision_intermediate),
        )
        programs.append(
            {
                "id": "vision_encoder",
                "kind": "vision_encoder",
                "path": vision_meta["program_path"],
                "bytes": vision_meta["program_bytes"],
                "tokens": vision_meta["tokens"],
                "layers": vision_meta["layers"],
                "chunk_tokens": vision_meta["chunk_tokens"],
                "dsp_full": vision_meta.get("dsp_full", False),
                "retain": True,
                "weights": ["vision_w0"],
            }
        )
        if vision_meta.get("connector_program_path"):
            programs.append(
                {
                    "id": "vision_connector",
                    "kind": "vision_connector",
                    "path": vision_meta["connector_program_path"],
                    "bytes": vision_meta["connector_program_bytes"],
                    "tokens": vision_meta["vision_tokens_after_shuffle"],
                    "k": vision_meta["connector_k_pad"],
                    "n": vision_meta["connector_n_pad"],
                    "retain": True,
                    "weights": ["vision_w0"],
                }
            )

    man: dict[str, Any] = {
        "version": 1,
        "identity": "python_visa_modeling_only",
        "rule": (
            "Native CLI must load these program bytes and weight pages. "
            "C++ program_builder emit is forbidden on the production path."
        ),
        "sdpa_path": sdpa,
        "sdpa_prefill": "flash_hmx / flash_fp16 → SDPA_FLASH_FP16",
        "sdpa_decode": "fused_fp16 → SDPA_FP16 + DEQUANT_U8 (production fixed)",
        "layers": layers,
        "max_new": max_new,
        "kv_tokens": kv_tokens,
        "kv_capacity": dec_lay.kv_capacity,
        "source": weight_root,
        "model_dir": model_dir,
        "hidden": cfg.hidden,
        "hidden_pad": cfg.hidden_pad,
        "head_dim": cfg.head_dim,
        "head_dim_pad": cfg.head_dim_pad,
        "heads": cfg.heads,
        "kv_heads": cfg.kv_heads,
        "vocab": cfg.vocab,
        "eos_token_id": cfg.eos_token_id,
        "image_token_id": cfg.image_token_id,
        "rope_theta": float(cfg.rope_theta),
        "page_count": len(pages),
        "page_sizes": [len(p) for p in pages],
        "weight_map": M._weight_map_to_json(layer_map),
        "lm_meta": {k: int(v) for k, v in lm_meta.items()},
        "dc_hidden_out": dec_lay.dc_hidden_out,
        "dc_final_hidden": int(getattr(dec_lay, "dc_final_hidden", -1)),
        "dc_pos": dec_lay.dc_pos,
        "dc_rope": dec_lay.dc_rope,
        "dc_norms": dec_lay.dc_norms,
        "dc_in": dec_lay.dc_in,
        "embed_bytes": len(emb),
        "norms_bytes": len(norms),
        "programs": programs,
    }
    if vision_meta is not None:
        man["vision"] = vision_meta

    # v1 extension: catalog + recipe for generic TaskAdapters (dual-write;
    # legacy fields above remain the primary wire format).
    catalog_pages = [
        {"id": f"w{i}", "path": f"page_{i}.bin", "role": "weight"}
        for i in range(len(pages))
    ]
    if vision_meta is not None:
        catalog_pages.append(
            {
                "id": "vision_w0",
                "path": vision_meta.get("page_path", "vision_page_0.bin"),
                "role": "weight",
            }
        )
    man["catalog"] = {
        "pages": catalog_pages,
        "programs": [
            {
                "id": p.get("id", p["kind"]),
                "kind": p["kind"],
                "path": p["path"],
                "retain": p.get("retain", True),
                "weights": p.get("weights", []),
            }
            for p in programs
        ],
    }
    man["recipe"] = {
        "type": (
            "conditional_lm_generate"
            if vision_meta is not None
            else "causal_lm_generate"
        ),
        "select_prefill": "pad_to_nearest_C",
        "decode_prog": "decode",
        "eos_token_id": int(cfg.eos_token_id),
    }
    # Explicit host_ops so GenericVisaLmSession never guesses by model name.
    man["model_family"] = "smolvlm"
    dc_fh = int(getattr(dec_lay, "dc_final_hidden", -1))
    man["host_ops"] = {
        "embed": {
            "blob": "embed_f16.bin",
            # Small vocab: weight_page allowed; host_only also works.
            "placement": "host_only",
            "dtype": "fp16",
            "gather": "token_row",
        },
        "norms": {"blob": "norms_f16.bin"},
        "rope": {"source": "host_table"},
        "logits": {
            "mode": ("tied_embed_from_hidden" if dc_fh >= 0 else "dsp_token"),
        },
        "prefill_chunk_align": 64,
    }

    with open(os.path.join(out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
        f.write("\n")

    # Serving layout entry (HexagonModelRunner / refft_cli / refft_server).
    # Distinct from legacy `.refft` packages — programs are Python-VISA bytes.
    gen_kind = "conditional" if vision_meta is not None else "causal"
    serving = {
        "version": 1,
        "format": "refft.hexagon.serving.v1",
        "model": "smolvlm",
        "generation_kind": gen_kind,
        "task": ("conditional_lm" if vision_meta is not None else "causal_lm"),
        "backend": "hexagon",
        "identity": "python_visa_modeling_only",
        "metadata": "metadata.json",
        "tokenizer_dir": ".",
        "has_vision": vision_meta is not None,
        "rule": (
            "Native serving loads serving_manifest.json + metadata.json + "
            "page_*.bin + programs/*.bin. No C++ program emit. No .refft packages."
        ),
    }
    with open(os.path.join(out, "serving_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(serving, f, indent=2)
        f.write("\n")
    # Best-effort copy tokenizer for CLI/server prompt path (optional).
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.json"):
        src = os.path.join(model_dir, name)
        if os.path.isfile(src):
            import shutil

            shutil.copy2(src, os.path.join(out, name))
            print(f"[export] serving resource {name}", flush=True)

    print(f"[export] done → {out}", flush=True)
    print(
        f"[export] serving_manifest generation_kind={serving['generation_kind']}",
        flush=True,
    )
    print(f"[export] programs: {[p['path'] for p in programs]}", flush=True)
    if vision_meta is not None:
        print(
            f"[export] vision enabled: T={vision_meta['tokens']} "
            f"Tv={vision_meta['vision_tokens_after_shuffle']} "
            f"chunk={vision_meta['chunk_tokens']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
