#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Export a Python-VISA Qwen3 serving bundle (hexagon.serving.v1).

Same contract as SmolVLM export: page_*.bin + programs/*.bin + embed/norms +
metadata.json + serving_manifest.json. No C++ program emit on the product path.

Example::

  PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
    python3 -m qwen3_0_6b.export.export_native_bundle \\
      --quant_dir /path/to/Qwen3-0.6B.refft_aimet_pcq_w4w8_dynamic \\
      --out .tmp/qwen3_0_6b_bundle \\
      --layers 36 --prefill_Cs 16,32,64,128,256 --kv_tokens 4096 \\
      --reuse_pages_dir .tmp/qwen3_pages_wh_dual
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from qwen3_0_6b import modeling as M

# Product contract (1× and 2×): pin-all weights + one VISA image per
# program. Never emit GLM/LFM paged ``parts`` / resident_window>=1.
_WEIGHT_SCHEDULE = "pin_all"
_PROGRAM_IMPL = "single_image"


def _export_embed_f16_to(
    path: str, pkg: M.SafeTensorsRepo, cfg: M.Qwen3Config, *, batch: int = 2048
) -> int:
    """Dequant int8 embed → f16[V][H_pad], streamed to ``path`` (no full table)."""
    raw = pkg._raw_array("model.embed_tokens.weight")  # [V, H]
    if raw.dtype == np.int8:
        codes = raw
    elif raw.dtype == np.uint8:
        codes = (raw.astype(np.int16) - 128).astype(np.int8)
    else:
        raise TypeError(f"embed dtype {raw.dtype}")
    scale = pkg._raw_array("model.embed_tokens.weight.scale").astype(np.float32)
    V, Hn = int(codes.shape[0]), int(codes.shape[1])
    Hp = cfg.hidden_pad
    if V != cfg.vocab:
        raise ValueError(f"embed vocab {V} != cfg {cfg.vocab}")
    sc = np.asarray(scale, dtype=np.float32).reshape(-1)
    if sc.size == 1:
        sc = np.full((V,), float(sc[0]), dtype=np.float32)
    if sc.size != V:
        raise ValueError(f"embed scale len {sc.size} != V {V}")
    nbytes = 0
    with open(path, "wb") as f:
        for i0 in range(0, V, batch):
            i1 = min(V, i0 + batch)
            block = np.zeros((i1 - i0, Hp), dtype=np.float32)
            block[:, :Hn] = codes[i0:i1, :Hn].astype(np.float32) * sc[i0:i1, None]
            bits = M.f32_to_f16_bits(block)
            raw = bits.tobytes()
            f.write(raw)
            nbytes += len(raw)
    del codes
    return nbytes


def _write_collective(
    path: str, *, world: int, hidden: int, mt_plane: int
) -> tuple[int, int]:
    """SPMD collective arena (same header as LFM2 dual-HTP).

    Returns ``(arena_bytes, collective_max_slot)``.
    """
    collective_max_slot = max(8192, int(hidden) * 4, int(mt_plane))
    flag_bytes = 128
    max_world = 4
    header_raw = 32 + 2 * max_world * flag_bytes
    header_bytes = (header_raw + 127) & ~127
    slot_stride = (collective_max_slot + 127) & ~127
    arena_bytes = header_bytes + slot_stride * world
    arena_bytes = max(arena_bytes, 64 << 10)
    hdr = bytearray(header_bytes)
    struct.pack_into(
        "<8I",
        hdr,
        0,
        0x44434F4C,
        3,
        world,
        collective_max_slot,
        slot_stride,
        header_bytes,
        0,
        0,
    )
    with open(path, "wb") as f:
        f.write(bytes(hdr) + b"\x00" * (arena_bytes - header_bytes))
    return arena_bytes, collective_max_slot


def _pinall_single_program(**fields: Any) -> dict[str, Any]:
    """One RegisterProgram image, pin-all weights. No paged ``parts``."""
    if fields.get("parts"):
        raise ValueError("Qwen3-0.6B forbids multi-part paged programs")
    entry = {
        "retain": True,
        "resident_window": 0,
        "weight_schedule": _WEIGHT_SCHEDULE,
        "program_impl": _PROGRAM_IMPL,
    }
    entry.update(fields)
    entry.pop("parts", None)
    entry["retain"] = True
    entry["resident_window"] = 0
    return entry


def _assert_pinall_single(programs: Sequence[dict[str, Any]]) -> None:
    if not programs:
        raise RuntimeError("no programs to export")
    for p in programs:
        if p.get("parts"):
            raise RuntimeError(
                f"program {p.get('id')} has parts; Qwen3-0.6B is pin-all "
                "single-image only (1× and 2×)"
            )
        if int(p.get("resident_window") or 0) != 0:
            raise RuntimeError(
                f"program {p.get('id')} resident_window="
                f"{p.get('resident_window')}; must be 0 (pin-all)"
            )
        if p.get("retain") is False:
            raise RuntimeError(
                f"program {p.get('id')} retain=false; pin-all requires retain"
            )


def _export_world2(
    pkg: M.SafeTensorsRepo,
    cfg: M.Qwen3Config,
    *,
    dest: str,
    layers: int,
    max_new: int,
    prefill_Cs: list[int],
    kv_tokens: int,
    weight_layout: str,
) -> dict[str, Any]:
    """Pack rank0/rank1 WH-I4 pages + SPMD programs (2 all-reduces / layer)."""
    os.makedirs(os.path.join(dest, "programs"), exist_ok=True)
    world = 2
    pages0, layer_map, lm_meta = M.pack_text_weights(
        pkg, cfg, layers, layout=weight_layout, device_rank=0, device_world=world
    )
    pages1, _, _ = M.pack_text_weights(
        pkg, cfg, layers, layout=weight_layout, device_rank=1, device_world=world
    )
    if len(pages0) != len(pages1):
        raise RuntimeError("world2 rank page count mismatch")
    for i, blob in enumerate(pages0):
        with open(os.path.join(dest, f"page_{i}.bin"), "wb") as f:
            f.write(blob)
        print(f"[export w2] page_{i}.bin {len(blob) / 1e6:.1f} MB", flush=True)
    for i, blob in enumerate(pages1):
        with open(os.path.join(dest, f"page_{i}_r1.bin"), "wb") as f:
            f.write(blob)
        print(f"[export w2] page_{i}_r1.bin {len(blob) / 1e6:.1f} MB", flush=True)

    dec_lay = M.make_layouts(
        cfg, layers, max(prefill_Cs), max_new, kv_tokens=kv_tokens, device_world=world
    )
    dec_lay.weights = layer_map
    dec_lay.lm_page = int(lm_meta.get("page", -1))
    dec_lay.lm_codes_off = int(lm_meta.get("codes_off", 0))
    dec_lay.lm_nsum_off = int(lm_meta.get("nsum_off", 0))
    dec_lay.lm_scale_off = int(lm_meta.get("scale_off", 0))

    dc = M.build_decode_program(dec_lay, device_world=world)
    with open(os.path.join(dest, "programs", "decode.bin"), "wb") as f:
        f.write(dc)
    print(f"[export w2] decode.bin {len(dc)} B", flush=True)

    n_pages = len(pages0)
    wids = [f"w{i}" for i in range(n_pages)] + ["wc"]
    programs: list[dict[str, Any]] = [
        _pinall_single_program(
            id="decode",
            kind="decode",
            path="programs/decode.bin",
            bytes=len(dc),
            kv_capacity=dec_lay.kv_capacity,
            weights=wids,
        )
    ]

    for C in prefill_Cs:
        pf_lay = M.make_layouts(
            cfg, layers, C, max_new, kv_tokens=kv_tokens, device_world=world
        )
        pf_lay.weights = layer_map
        pf_lay.lm_page = dec_lay.lm_page
        pf_lay.lm_codes_off = dec_lay.lm_codes_off
        pf_lay.lm_nsum_off = dec_lay.lm_nsum_off
        pf_lay.lm_scale_off = dec_lay.lm_scale_off
        name = f"prefill_C{C}_base0_lm1.bin"
        pf = M.build_prefill_program(
            pf_lay, C, base_pos=0, run_lm_head=True, device_world=world
        )
        with open(os.path.join(dest, "programs", name), "wb") as f:
            f.write(pf)
        programs.append(
            _pinall_single_program(
                id=f"prefill_c{C}_lm1",
                kind="prefill",
                path=f"programs/{name}",
                bytes=len(pf),
                C=C,
                base_pos=0,
                run_lm_head=True,
                runtime_base_pos=False,
                pf_token_out=pf_lay.pf_token_out,
                pf_in=pf_lay.pf_in,
                pf_out=pf_lay.pf_out,
                kv_capacity=pf_lay.kv_capacity,
                weights=wids,
            )
        )
        print(f"[export w2] {name} {len(pf)} B", flush=True)
    _assert_pinall_single(programs)

    mt_plane = max(prefill_Cs) * cfg.hidden_pad * 2
    coll_bytes, collective_max_slot = _write_collective(
        os.path.join(dest, "collective.bin"),
        world=world,
        hidden=cfg.hidden_pad,
        mt_plane=mt_plane,
    )
    print(
        f"[export w2] collective.bin {coll_bytes} B max_slot={collective_max_slot}",
        flush=True,
    )

    catalog_pages = [
        {
            "id": f"w{i}",
            "path": f"page_{i}.bin",
            "path_rank1": f"page_{i}_r1.bin",
            "role": "weight",
            "bytes": len(pages0[i]),
        }
        for i in range(n_pages)
    ]
    catalog_pages.append(
        {
            "id": "wc",
            "path": "collective.bin",
            "role": "collective",
            "bytes": coll_bytes,
            "uncached": True,
        }
    )
    return {
        "device_world": 2,
        "page_count": n_pages,
        "page_sizes": [len(p) for p in pages0],
        "catalog_pages": catalog_pages,
        "programs": programs,
        "kv_capacity": dec_lay.kv_capacity,
        "dc_pos": dec_lay.dc_pos,
        "dc_rope": dec_lay.dc_rope,
        "dc_norms": dec_lay.dc_norms,
        "dc_in": dec_lay.dc_in,
        "dc_hidden_out": dec_lay.dc_hidden_out,
        "weight_map": M._weight_map_to_json(layer_map),
        "lm_meta": {k: int(v) for k, v in lm_meta.items()},
        "collective_bytes": coll_bytes,
        "collective_max_slot": collective_max_slot,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--quant_dir",
        required=True,
        help="PCQ safetensors root (model.safetensors + tokenizer)",
    )
    ap.add_argument(
        "--model_dir",
        default="",
        help="Optional HF dense root for tokenizer if not in quant_dir",
    )
    ap.add_argument("--out", required=True, help="output bundle directory")
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument(
        "--prefill_Cs",
        default="16,32,64,128,256",
        help="comma list of single-shot prefill lengths (base_pos=0, lm_head=1)",
    )
    ap.add_argument(
        "--kv_tokens",
        type=int,
        default=4096,
        help="KV capacity tokens (aligned to KV_TILE=128)",
    )
    ap.add_argument(
        "--prefill_chunk",
        type=int,
        default=0,
        help="If >0, also emit multi-chunk graphs at base=0,chunk,... "
        "(baked base_pos; expensive). 0 = single-shot only.",
    )
    ap.add_argument(
        "--weight_layout",
        default="wh_dual",
        choices=("wh", "wh_dual", "dual"),
        help="Must match program emit DeepK path (default wh_dual)",
    )
    ap.add_argument(
        "--reuse_pages_dir",
        default="",
        help="Directory with page_*.bin + metadata.json (skip pack_text_weights)",
    )
    ap.add_argument(
        "--sdpa",
        default="flash_hmx",
        help="Prefill SDPA path env REFFT_SDPA_PATH",
    )
    ap.add_argument(
        "--worlds",
        default="1",
        help="exactly one device_world: 1 (1×HTP, no collectives) or "
        "2 (2×HTP rank-sharded + collectives). Do not mix.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    worlds = sorted({int(x) for x in str(args.worlds).split(",") if x.strip()})
    for w in worlds:
        if w not in (1, 2):
            raise SystemExit(f"device_world {w} not in {{1,2}}")
    if not worlds:
        raise SystemExit("empty --worlds")
    if worlds not in ([1], [2]):
        raise SystemExit(
            "export 1×HTP and 2×HTP separately (--worlds 1 or --worlds 2); "
            "do not mix them in one RFTB"
        )

    sdpa = str(args.sdpa).strip().lower()
    if sdpa in ("flash_fp16", "flash", "fa", "auto", ""):
        sdpa = "flash_hmx"
    os.environ["REFFT_SDPA_PATH"] = sdpa
    # Keep pack layout and program emit aligned with DeepK default.
    lay = str(args.weight_layout).lower()
    if lay in ("wh_dual", "dual"):
        os.environ["REFFT_VISA_LINEAR_DEEPK"] = "1"
    else:
        os.environ["REFFT_VISA_LINEAR_DEEPK"] = "0"
    print(
        f"[export] REFFT_SDPA_PATH={sdpa} REFFT_VISA_LINEAR_DEEPK="
        f"{os.environ['REFFT_VISA_LINEAR_DEEPK']} layout={lay}",
        flush=True,
    )

    quant_dir = os.path.abspath(args.quant_dir)
    model_dir = os.path.abspath(args.model_dir) if args.model_dir else quant_dir
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    prog_dir = os.path.join(out, "programs")
    os.makedirs(prog_dir, exist_ok=True)

    layers = int(args.layers)
    max_new = int(args.max_new)
    prefill_Cs = [int(x) for x in args.prefill_Cs.split(",") if x.strip()]
    if not prefill_Cs:
        raise SystemExit("empty --prefill_Cs")

    cfg = M.Qwen3Config()
    cfg.layers = layers
    pkg = M.SafeTensorsRepo(quant_dir)

    layer_map: list[dict[str, tuple]]
    lm_meta: dict[str, int]
    page_nbytes: list[int]
    n_pages: int
    programs = []

    kv_tokens = int(args.kv_tokens)
    if kv_tokens <= 0:
        kv_tokens = max(prefill_Cs) + max_new

    skip_w1 = 1 not in worlds
    if skip_w1:
        print("[export] skip 1×HTP pack (--worlds has no 1)", flush=True)
        n_pages = 0
        page_nbytes = []
        layer_map = []
        lm_meta = {}
        dec_lay = M.make_layouts(
            cfg, layers, max(prefill_Cs), max_new, kv_tokens=kv_tokens
        )
        reuse = ""
    else:
        reuse = str(args.reuse_pages_dir).strip()
    if not skip_w1 and reuse:
        reuse = os.path.abspath(reuse)
        meta_path = os.path.join(reuse, "metadata.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(meta_path)
        with open(meta_path, encoding="utf-8") as f:
            rmeta = json.load(f)
        page_sizes = rmeta.get("page_sizes") or []
        n_pages = len(page_sizes) if page_sizes else int(rmeta.get("page_count", 0))
        if n_pages <= 0:
            n_pages = 0
            while os.path.isfile(os.path.join(reuse, f"page_{n_pages}.bin")):
                n_pages += 1
        page_nbytes = []
        for i in range(n_pages):
            src = os.path.join(reuse, f"page_{i}.bin")
            dst = os.path.join(out, f"page_{i}.bin")
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy2(src, dst)
            page_nbytes.append(os.path.getsize(dst))
            print(
                f"[export] reuse page_{i}.bin {page_nbytes[-1] / 1e6:.1f} MB",
                flush=True,
            )
        if "weight_map" not in rmeta or "lm_meta" not in rmeta:
            raise RuntimeError(
                f"reuse metadata missing weight_map/lm_meta: {meta_path}"
            )
        layer_map = M._weight_map_from_json(rmeta["weight_map"])
        lm_meta = {k: int(v) for k, v in rmeta["lm_meta"].items()}
        if len(layer_map) < layers:
            raise RuntimeError(
                f"weight_map layers {len(layer_map)} < --layers {layers}"
            )
        layer_map = layer_map[:layers]
    elif not skip_w1:
        print(
            f"[export] pack_text_weights layers={layers} from={quant_dir}", flush=True
        )
        pages, layer_map, lm_meta = M.pack_text_weights(pkg, cfg, layers, layout=lay)
        page_nbytes = [len(blob) for blob in pages]
        for i, blob in enumerate(pages):
            path = os.path.join(out, f"page_{i}.bin")
            with open(path, "wb") as f:
                f.write(blob)
            print(f"[export] page_{i}.bin {len(blob) / 1e6:.1f} MB", flush=True)
        n_pages = len(pages)
        del pages

    prefill_chunk = int(args.prefill_chunk)
    if prefill_chunk < 0:
        raise SystemExit("--prefill_chunk must be >= 0")
    if prefill_chunk > 0 and (prefill_chunk % 64) != 0:
        raise SystemExit(f"--prefill_chunk={prefill_chunk} must be multiple of 64")

    if not skip_w1:
        dec_lay = M.make_layouts(
            cfg, layers, max(prefill_Cs), max_new, kv_tokens=kv_tokens
        )
        dec_lay.weights = layer_map
        dec_lay.lm_page = int(lm_meta.get("page", -1))
        dec_lay.lm_codes_off = int(lm_meta.get("codes_off", 0))
        dec_lay.lm_nsum_off = int(lm_meta.get("nsum_off", 0))
        dec_lay.lm_scale_off = int(lm_meta.get("scale_off", 0))

    if skip_w1:
        dc = b""
    else:
        print(
            f"[export] build_decode_program kv_cap={dec_lay.kv_capacity}",
            flush=True,
        )
        dc = M.build_decode_program(dec_lay)
        with open(os.path.join(prog_dir, "decode.bin"), "wb") as f:
            f.write(dc)
        print(f"[export] decode.bin {len(dc)} B", flush=True)
        programs = [
            _pinall_single_program(
                id="decode",
                kind="decode",
                path="programs/decode.bin",
                bytes=len(dc),
                kv_capacity=dec_lay.kv_capacity,
                weights=[f"w{i}" for i in range(n_pages)],
            )
        ]

    def _emit_prefill(C: int, *, base: int = 0, run_lm: bool = True) -> None:
        pf_lay = M.make_layouts(cfg, layers, C, max_new, kv_tokens=kv_tokens)
        pf_lay.weights = layer_map
        pf_lay.lm_page = dec_lay.lm_page
        pf_lay.lm_codes_off = dec_lay.lm_codes_off
        pf_lay.lm_nsum_off = dec_lay.lm_nsum_off
        pf_lay.lm_scale_off = dec_lay.lm_scale_off
        name = f"prefill_C{C}_base{base}_lm{1 if run_lm else 0}.bin"
        print(
            f"[export] build_prefill_program C={C} base={base} lm={run_lm}…",
            flush=True,
        )
        pf = M.build_prefill_program(pf_lay, C, base_pos=base, run_lm_head=run_lm)
        with open(os.path.join(prog_dir, name), "wb") as f:
            f.write(pf)
        # Qwen3 layout has no pf_base_pos field; host must not invent base u32.
        programs.append(
            _pinall_single_program(
                id=f"prefill_c{C}_lm{1 if run_lm else 0}",
                kind="prefill",
                path=f"programs/{name}",
                bytes=len(pf),
                C=C,
                base_pos=base,
                run_lm_head=run_lm,
                runtime_base_pos=False,
                pf_base_pos=0,
                pf_token_out=pf_lay.pf_token_out,
                pf_lm_token_row=pf_lay.pf_lm_token_row,
                runtime_lm_token_row=True,
                pf_in=pf_lay.pf_in,
                pf_out=pf_lay.pf_out,
                kv_capacity=pf_lay.kv_capacity,
                weights=[f"w{i}" for i in range(n_pages)],
            )
        )
        print(f"[export] {name} {len(pf)} B pf_in={pf_lay.pf_in}", flush=True)

    if not skip_w1:
        for C in prefill_Cs:
            _emit_prefill(C, base=0, run_lm=True)
        _assert_pinall_single(programs)

    if (not skip_w1) and prefill_chunk > 0:
        # Baked multi-chunk ladder (base multiples of chunk).
        n_bases = max(1, (kv_tokens + prefill_chunk - 1) // prefill_chunk)
        print(
            f"[export] multi-chunk ladder C={prefill_chunk} n_bases={n_bases}",
            flush=True,
        )
        for bi in range(n_bases):
            base = bi * prefill_chunk
            if base + prefill_chunk > dec_lay.kv_capacity:
                break
            is_last = bi + 1 == n_bases
            _emit_prefill(prefill_chunk, base=base, run_lm=is_last)

    print("[export] embed_f16 + norms…", flush=True)
    embed_path = os.path.join(out, "embed_f16.bin")
    embed_bytes = _export_embed_f16_to(embed_path, pkg, cfg)
    print(f"[export] embed_f16.bin {embed_bytes / 1e6:.1f} MB", flush=True)
    norms = M.pack_norm_gammas_f16(pkg, dec_lay)
    with open(os.path.join(out, "norms_f16.bin"), "wb") as f:
        f.write(norms)

    man: dict[str, Any] = {
        "version": 1,
        "identity": "python_visa_modeling_only",
        "model_family": "qwen3",
        "layout_kind": "qwen3_qk_norm",
        "rule": (
            "Native serving loads these program bytes and weight pages. "
            "C++ program emit is forbidden on the production path. "
            "1× and 2× are pin-all + single-image RegisterProgram "
            "(retain=true, resident_window=0, no paged parts)."
        ),
        "sdpa_path": sdpa,
        "weight_layout": lay,
        "layers": layers,
        "max_new": max_new,
        "kv_tokens": kv_tokens,
        "kv_capacity": dec_lay.kv_capacity,
        "source": quant_dir,
        "model_dir": model_dir,
        "hidden": cfg.hidden,
        "hidden_pad": cfg.hidden_pad,
        "head_dim": cfg.head_dim,
        "head_dim_pad": cfg.head_dim_pad,
        "heads": cfg.heads,
        "kv_heads": cfg.kv_heads,
        "vocab": cfg.vocab,
        "eos_token_id": cfg.eos_token_id,
        "pad_token_id": cfg.pad_token_id,
        "image_token_id": -1,
        "rope_theta": float(cfg.rope_theta),
        "page_count": n_pages,
        "page_sizes": page_nbytes,
        "weight_map": M._weight_map_to_json(layer_map),
        "lm_meta": {k: int(v) for k, v in lm_meta.items()},
        "dc_hidden_out": dec_lay.dc_hidden_out,
        "dc_final_hidden": -1,
        "dc_pos": dec_lay.dc_pos,
        "dc_rope": dec_lay.dc_rope,
        "dc_norms": dec_lay.dc_norms,
        "dc_in": dec_lay.dc_in,
        "embed_bytes": embed_bytes,
        "norms_bytes": len(norms),
        "weight_schedule": _WEIGHT_SCHEDULE,
        "program_impl": _PROGRAM_IMPL,
        "resident_window": 0,
        "programs": programs,
    }
    man["catalog"] = {
        "pages": [
            {"id": f"w{i}", "path": f"page_{i}.bin", "role": "weight"}
            for i in range(n_pages)
        ],
        "programs": [
            {
                "id": p.get("id", p["kind"]),
                "kind": p["kind"],
                "path": p["path"],
                "retain": True,
                "resident_window": 0,
                "weight_schedule": _WEIGHT_SCHEDULE,
                "program_impl": _PROGRAM_IMPL,
                "weights": p.get("weights", []),
            }
            for p in programs
        ],
    }
    man["recipe"] = {
        "type": "causal_lm_generate",
        "select_prefill": "pad_to_nearest_C",
        "decode_prog": "decode",
        "eos_token_id": int(cfg.eos_token_id),
        "weight_schedule": _WEIGHT_SCHEDULE,
        "program_impl": _PROGRAM_IMPL,
    }

    profiles: dict[str, Any] = {}
    if 1 in worlds:
        profiles["1"] = {
            "device_world": 1,
            "page_count": n_pages,
            "page_sizes": page_nbytes,
            "catalog_pages": man["catalog"]["pages"],
            "programs": programs,
        }
    if 2 in worlds:
        print("[export] device_world=2 rank-sharded pack + programs…", flush=True)
        profiles["2"] = _export_world2(
            pkg,
            cfg,
            dest=out,
            layers=layers,
            max_new=max_new,
            prefill_Cs=prefill_Cs,
            kv_tokens=kv_tokens,
            weight_layout=lay,
        )
    if profiles:
        man["device_world_default"] = 1 if "1" in profiles else 2
        man["device_world_profiles"] = profiles
        if "2" in profiles and "1" not in profiles:
            # Standalone 2× pack: top-level metadata is the world2 profile.
            w2 = profiles["2"]
            man["programs"] = w2["programs"]
            man["catalog"]["pages"] = w2["catalog_pages"]
            for key in (
                "page_count",
                "page_sizes",
                "kv_capacity",
                "dc_pos",
                "dc_rope",
                "dc_norms",
                "dc_in",
                "dc_hidden_out",
                "weight_map",
                "lm_meta",
                "collective_bytes",
                "collective_max_slot",
            ):
                if key in w2:
                    man[key] = w2[key]
            man["device_world"] = 2
    # Host ops: large tied embed stays host-only (no DSP weight map).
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
        "prefill_chunk_align": 64,
    }

    _assert_pinall_single(man.get("programs") or [])
    print(
        f"[export] schedule={_WEIGHT_SCHEDULE} impl={_PROGRAM_IMPL} "
        f"programs={len(man['programs'])} resident_window=0 (1× and 2×)",
        flush=True,
    )
    with open(os.path.join(out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
        f.write("\n")

    serving = {
        "version": 1,
        "format": "refft.hexagon.serving.v1",
        "model": "Qwen3-0.6B",
        "generation_kind": "causal",
        "task": "causal_lm",
        "backend": "hexagon",
        "identity": "python_visa_modeling_only",
        "metadata": "metadata.json",
        "tokenizer_dir": ".",
        "has_vision": False,
        "rule": (
            "Native serving loads serving_manifest.json + metadata.json + "
            "page_*.bin + programs/*.bin. No C++ program emit."
        ),
    }
    with open(os.path.join(out, "serving_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(serving, f, indent=2)
        f.write("\n")

    tok_root = model_dir if os.path.isdir(model_dir) else quant_dir
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.json",
        "vocab.json",
        "merges.txt",
    ):
        src = os.path.join(tok_root, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out, name))
            print(f"[export] serving resource {name}", flush=True)

    print(f"[export] done → {out}", flush=True)
    print(f"[export] programs: {[p['path'] for p in programs]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
