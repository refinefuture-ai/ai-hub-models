#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Export LFM2.5-8B-A1B Python-VISA serving bundle (hexagon.serving.v1).

Writes weight pages + multi-part paged programs for device_world=1 and/or 2
so ``refft-hexagon cli --model … --world_size {1,2}`` can load offline.

Layout::

  <out>/
    serving_manifest.json
    metadata.json
    embed_f16.bin
    tokenizer* (copied from quant/repo)
    world1/   # device_world=1 (single HTP, Fan MoE)
      page_*.bin
      programs/decode_p*.bin
    world2/   # device_world=2 (dual HTP TP)
      page_*.bin          # rank0 layout sizes
      page_*_r1.bin       # rank1 shards (same sizes)
      programs/decode_p*.bin
      programs/prefill_mt_p*.bin
      programs/lm_only.bin

Example::

  PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
    python3 -m lfm2_5_8b_a1b.scripts.export_native_bundle \\
      --quant_dir /workspace/refinefuture-ai/LFM2.5-8B-A1B.refft_aimet_pcq_best \\
      --out .tmp/LFM2.5-8B-A1B-w4.refft \\
      --worlds 1,2 --max_new 128 --kv_tokens 4096
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.cross_program_contract import CrossProgramResidRole
from lfm2_5_8b_a1b.modeling import make_layout, resolve_resident_window
from lfm2_5_8b_a1b.pack_wh import pack_model_pages
from lfm2_5_8b_a1b.pack_wh_single import pack_model_pages as pack_model_pages_single
from lfm2_5_8b_a1b.program_wh import build_token_program_wh
from lfm2_5_8b_a1b.program_wh_single import (
    build_token_program_wh as build_token_program_wh_single,
)
from lfm2_5_8b_a1b.weights import SafeTensors

WMap = dict[str, tuple[int, int, int]]


def _f32_to_f16_bytes(arr: np.ndarray) -> bytes:
    return np.asarray(arr, dtype=np.float32).astype(np.float16).tobytes()


def export_embed_f16(st: SafeTensors, cfg: Lfm25Config) -> bytes:
    """Dequant U8 zp128 embed → f16[V][H] row-major (host gather)."""
    codes = st.u8("model.embed_tokens.weight")
    scale = st.f32("model.embed_tokens.weight.scale")
    v, h = int(codes.shape[0]), int(codes.shape[1])
    if h != cfg.hidden:
        raise ValueError(f"embed H={h} != cfg.hidden={cfg.hidden}")
    out = np.empty((v, h), dtype=np.float32)
    sc = np.asarray(scale, dtype=np.float32).reshape(-1)
    if sc.size == 1:
        sc = np.full((v,), float(sc[0]), dtype=np.float32)
    for i in range(v):
        out[i] = (codes[i].astype(np.float32) - 128.0) * float(sc[i])
    return _f32_to_f16_bytes(out)


def _rebase_maps_local(
    layer_maps: Sequence[WMap],
    layer_ids: Sequence[int],
    *,
    global_page: int,
) -> list[WMap]:
    """Map global page indices to local 0 for a single weight child."""
    out: list[WMap] = [{} for _ in range(len(layer_maps))]
    for li in layer_ids:
        m = layer_maps[int(li)]
        local: WMap = {}
        for name, (pg, off, nb) in m.items():
            if int(pg) != int(global_page):
                raise ValueError(
                    f"layer {li} name {name}: page {pg} != part page {global_page}"
                )
            local[name] = (0, int(off), int(nb))
        out[int(li)] = local
    return out


def _copy_tokenizer(src: Path, dst: Path) -> None:
    names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "chat_template.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "config.json",
    )
    for n in names:
        p = src / n
        if p.is_file():
            shutil.copy2(p, dst / n)


def _write_pages(out_dir: Path, pages: Sequence[bytes], *, rank: int = 0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, blob in enumerate(pages):
        name = f"page_{i}.bin" if rank == 0 else f"page_{i}_r{rank}.bin"
        (out_dir / name).write_bytes(blob)


def _export_world1(
    st: SafeTensors,
    cfg: Lfm25Config,
    layer_list: list[int],
    out: Path,
    *,
    max_new: int,
    kv_tokens: int,
) -> dict[str, Any]:
    """Pack + emit multi-part decode (full + lm_head) for device_world=1."""
    pages, layer_maps, lm_meta, part_ranges = pack_model_pages_single(
        st, cfg, layer_list
    )
    _write_pages(out, pages, rank=0)

    lay = make_layout(
        cfg, cfg.n_layers, 1, max_new, kv_tokens=kv_tokens, device_world=1
    )
    window = resolve_resident_window(device_world=1)
    prog_dir = out / "programs"
    prog_dir.mkdir(parents=True, exist_ok=True)

    decode_parts: list[dict[str, Any]] = []
    for pi, (lo, hi) in enumerate(part_ranges):
        layer_ids = [li for li in range(lo, hi) if li in set(layer_list)]
        if not layer_ids:
            continue
        local_maps = _rebase_maps_local(layer_maps, layer_ids, global_page=pi)
        img = build_token_program_wh_single(
            lay,
            cfg,
            layer_ids,
            local_maps,
            lm_meta=None,
            run_lm_head=False,
            phase="decode",
        )
        name = f"decode_p{pi}.bin"
        (prog_dir / name).write_bytes(img)
        decode_parts.append(
            {
                "path": f"world1/programs/{name}",
                "bytes": len(img),
                "weights": [f"w{pi}"],
                "part": pi,
            }
        )
        print(f"[export w1] {name} {len(img)}B layers=[{lo},{hi})", flush=True)

    # lm-only child
    lm_page = int(lm_meta["page"])
    lm_local = {
        "page": 0,
        "codes_off": int(lm_meta["codes_off"]),
        "nsum_off": int(lm_meta.get("nsum_off", -1)),
        "scale_off": int(lm_meta["scale_off"]),
        "vocab": int(lm_meta["vocab"]),
        "hidden": int(lm_meta["hidden"]),
        "tile_rows": int(lm_meta.get("tile_rows", 1024)),
        "nsum_is_f32": int(lm_meta.get("nsum_is_f32", 0)),
        "scale_is_f32": int(lm_meta.get("scale_is_f32", 0)),
        "embedding_norm_page": 0,
        "embedding_norm_off": int(lm_meta["embedding_norm_off"]),
    }
    empty_maps: list[WMap] = [{} for _ in range(cfg.n_layers)]
    img_lm = build_token_program_wh_single(
        lay, cfg, [], empty_maps, lm_meta=lm_local, run_lm_head=True, phase="decode"
    )
    name_lm = f"decode_p{lm_page}.bin"
    (prog_dir / name_lm).write_bytes(img_lm)
    decode_parts.append(
        {
            "path": f"world1/programs/{name_lm}",
            "bytes": len(img_lm),
            "weights": [f"w{lm_page}"],
            "part": lm_page,
        }
    )
    print(f"[export w1] {name_lm} {len(img_lm)}B lm_head", flush=True)

    catalog_pages = [
        {
            "id": f"w{i}",
            "path": f"world1/page_{i}.bin",
            "role": "weight",
            "bytes": len(pages[i]),
        }
        for i in range(len(pages))
    ]
    program = {
        "id": "decode",
        "kind": "decode",
        "path": decode_parts[0]["path"],
        "bytes": sum(int(p["bytes"]) for p in decode_parts),
        "kv_capacity": lay.kv_capacity,
        "retain": False,
        "resident_window": window,
        "parts": decode_parts,
        "weights": [f"w{i}" for i in range(len(pages))],
    }
    return {
        "device_world": 1,
        "page_count": len(pages),
        "page_sizes": [len(p) for p in pages],
        "catalog_pages": catalog_pages,
        "programs": [program],
        "layout": {
            "dc_hidden": lay.dc_hidden,
            "dc_pos": lay.dc_pos,
            "dc_rope": lay.dc_rope,
            "dc_norms": lay.dc_norms,
            "dc_conv_hist": lay.dc_conv_hist,
            "dc_in": lay.dc_in,
            "dc_hidden_out": lay.dc_hidden_out,
            "kv_capacity": lay.kv_capacity,
            "kv_width": lay.kv_width,
            "kv_layer_bytes": lay.kv_layer_bytes,
            "n_attn": lay.n_attn,
        },
        "lm_meta": {
            k: int(v) for k, v in lm_meta.items() if isinstance(v, (int, np.integer))
        },
        "part_ranges": [[int(a), int(b)] for a, b in part_ranges],
        "resident_window": window,
    }


def _export_world2(
    st: SafeTensors,
    cfg: Lfm25Config,
    layer_list: list[int],
    out: Path,
    *,
    max_new: int,
    kv_tokens: int,
    prefill_chunk: int,
) -> dict[str, Any]:
    """Pack dual-rank pages + decode/prefill_mt/lm_only programs."""
    world = 2
    pages0, layer_maps, lm_meta, part_ranges, part_op_specs = pack_model_pages(
        st, cfg, layer_list, device_rank=0, device_world=world
    )
    pages1, _, _, _, _ = pack_model_pages(
        st, cfg, layer_list, device_rank=1, device_world=world
    )
    if len(pages0) != len(pages1):
        raise RuntimeError("rank0/rank1 page count mismatch")
    for i, (a, b) in enumerate(zip(pages0, pages1)):
        if len(a) != len(b):
            raise RuntimeError(f"page {i} size mismatch rank0/1")
    _write_pages(out, pages0, rank=0)
    for i, blob in enumerate(pages1):
        (out / f"page_{i}_r1.bin").write_bytes(blob)

    lay = make_layout(
        cfg,
        cfg.n_layers,
        prefill_chunk,
        max_new,
        kv_tokens=kv_tokens,
        device_world=world,
    )
    window = resolve_resident_window(device_world=world)
    prog_dir = out / "programs"
    prog_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic weight ids 0..N-1; collective is extra catalog page "wc".
    n_pages = len(pages0)
    # Collective arena (same geometry as modeling.create_model).
    mt_plane = max(0, int(lay.mt_cap)) * int(cfg.hidden) * 2
    collective_max_slot = max(8192, int(cfg.hidden) * 4, mt_plane)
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
    coll_blob = bytes(hdr) + b"\x00" * (arena_bytes - header_bytes)
    (out / "collective.bin").write_bytes(coll_blob)

    def _local_maps_for_steps(
        steps: Sequence[tuple[str, int]], page_idx: int
    ) -> list[WMap]:
        layer_ids = sorted({int(li) for _k, li in steps})
        # Maps already local page 0 for atom pack.
        out_maps: list[WMap] = [{} for _ in range(cfg.n_layers)]
        for li in layer_ids:
            m = layer_maps[int(li)]
            local: WMap = {}
            for name, (pg, off, nb) in m.items():
                # Atom pack uses local page indices already (0).
                local[name] = (0, int(off), int(nb))
            out_maps[int(li)] = local
        del page_idx
        return out_maps

    decode_parts: list[dict[str, Any]] = []

    # Prefill C ladder: Python dual rebuilds exact prompt C each generate.
    # Product cannot re-compile on device → export powers-of-two up to
    # prefill_chunk and select min C >= real_n (pad_to_nearest). Matches
    # Python dual TTFT class for short prompts (n≈13 → C=16 not 128).
    def _prefill_c_ladder(max_c: int) -> list[int]:
        out_cs: list[int] = []
        c = 16
        while c < int(max_c):
            out_cs.append(c)
            c *= 2
        out_cs.append(int(max_c))
        # Dedup + sort
        return sorted({int(x) for x in out_cs if int(x) >= 2})

    prefill_ladder = _prefill_c_ladder(prefill_chunk)
    # ladder_c → list of part dicts for multi-child body
    prefill_by_c: dict[int, list[dict[str, Any]]] = {c: [] for c in prefill_ladder}

    for pi, steps in enumerate(part_op_specs):
        steps_t = [(str(k), int(li)) for k, li in steps]
        layer_ids = sorted({int(li) for _k, li in steps_t})
        local_maps = _local_maps_for_steps(steps_t, pi)
        # Decode M=1 full with resid roles
        is_first = pi == 0
        is_last = pi == len(part_op_specs) - 1
        # last body page may collocate lm_head
        has_lm = is_last and int(lm_meta.get("page", -1)) == pi
        if has_lm:
            role = CrossProgramResidRole.LM_HEAD
            lm = {
                "page": 0,
                "codes_off": int(lm_meta["codes_off"]),
                "nsum_off": int(lm_meta.get("nsum_off", -1)),
                "scale_off": int(lm_meta["scale_off"]),
                "vocab": int(lm_meta["vocab"]),
                "vocab_base": int(lm_meta.get("vocab_base", 0)),
                "hidden": int(lm_meta["hidden"]),
                "tile_rows": int(lm_meta.get("tile_rows", 1024)),
                "nsum_is_f32": int(lm_meta.get("nsum_is_f32", 0)),
                "scale_is_f32": int(lm_meta.get("scale_is_f32", 0)),
                "embedding_norm_page": 0,
                "embedding_norm_off": int(lm_meta["embedding_norm_off"]),
            }
            run_lm = True
        else:
            role = (
                CrossProgramResidRole.FIRST
                if is_first
                else (
                    CrossProgramResidRole.LAST_BODY
                    if is_last
                    else CrossProgramResidRole.MIDDLE
                )
            )
            lm = None
            run_lm = False

        img_dec = build_token_program_wh(
            lay,
            cfg,
            layer_ids,
            local_maps,
            lm_meta=lm,
            run_lm_head=run_lm,
            phase="decode",
            device_world=world,
            num_tokens=1,
            resid_role=role,
            layer_steps=steps_t,
        )
        name = f"decode_p{pi}.bin"
        (prog_dir / name).write_bytes(img_dec)
        wids = [f"w{pi}", "wc"]
        decode_parts.append(
            {
                "path": f"world2/programs/{name}",
                "bytes": len(img_dec),
                "weights": wids,
                "part": pi,
            }
        )
        print(f"[export w2] {name} {len(img_dec)}B role={role.name}", flush=True)

        # Multi-token prefill body ladder (no lm) — one image set per C.
        for n_tok in prefill_ladder:
            img_pf = build_token_program_wh(
                lay,
                cfg,
                layer_ids,
                local_maps,
                lm_meta=None,
                run_lm_head=False,
                phase="prefill",
                device_world=world,
                num_tokens=int(n_tok),
                resid_role=None,
                layer_steps=steps_t,
            )
            name_pf = f"prefill_c{n_tok}_p{pi}.bin"
            (prog_dir / name_pf).write_bytes(img_pf)
            prefill_by_c[n_tok].append(
                {
                    "path": f"world2/programs/{name_pf}",
                    "bytes": len(img_pf),
                    "weights": wids,
                    "part": pi,
                }
            )
            print(f"[export w2] {name_pf} {len(img_pf)}B n_tok={n_tok}", flush=True)

    # lm_only: used after multi-token prefill AND as the final decode child
    # when lm_head lives on a dedicated weight page (not collocated on body).
    lm_page = int(lm_meta["page"])
    lm_local = {
        "page": 0,
        "codes_off": int(lm_meta["codes_off"]),
        "nsum_off": int(lm_meta.get("nsum_off", -1)),
        "scale_off": int(lm_meta["scale_off"]),
        "vocab": int(lm_meta["vocab"]),
        "vocab_base": int(lm_meta.get("vocab_base", 0)),
        "hidden": int(lm_meta["hidden"]),
        "tile_rows": int(lm_meta.get("tile_rows", 1024)),
        "nsum_is_f32": int(lm_meta.get("nsum_is_f32", 0)),
        "scale_is_f32": int(lm_meta.get("scale_is_f32", 0)),
        "embedding_norm_page": 0,
        "embedding_norm_off": int(lm_meta["embedding_norm_off"]),
    }
    img_lm = build_token_program_wh(
        lay,
        cfg,
        layers=[],
        layer_maps=[],
        lm_meta=lm_local,
        run_lm_head=True,
        phase="decode",
        device_world=world,
        num_tokens=1,
        resid_role=CrossProgramResidRole.LM_ONLY_EXTERNAL,
    )
    (prog_dir / "lm_only.bin").write_bytes(img_lm)
    print(f"[export w2] lm_only.bin {len(img_lm)}B", flush=True)

    lm_collocated = any(
        int(lm_meta.get("page", -1)) == int(p.get("part", -1)) for p in decode_parts
    )
    if not lm_collocated:
        # Token-serial product decode must end with lm_head child.
        decode_parts.append(
            {
                "path": "world2/programs/lm_only.bin",
                "bytes": len(img_lm),
                "weights": [f"w{lm_page}", "wc"],
                "part": lm_page,
            }
        )
        print(
            f"[export w2] decode appends lm_only as final part "
            f"(dedicated lm_page={lm_page})",
            flush=True,
        )

    catalog_pages = []
    for i in range(n_pages):
        catalog_pages.append(
            {
                "id": f"w{i}",
                "path": f"world2/page_{i}.bin",
                "path_rank1": f"world2/page_{i}_r1.bin",
                "role": "weight",
                "bytes": len(pages0[i]),
            }
        )
    catalog_pages.append(
        {
            "id": "wc",
            "path": "world2/collective.bin",
            "role": "collective",
            "bytes": arena_bytes,
            "uncached": True,
        }
    )

    programs: list[dict[str, Any]] = [
        {
            "id": "decode",
            "kind": "decode",
            "path": decode_parts[0]["path"],
            "bytes": sum(int(p["bytes"]) for p in decode_parts),
            "kv_capacity": lay.kv_capacity,
            "retain": False,
            "resident_window": window,
            "parts": decode_parts,
            "weights": [f"w{i}" for i in range(n_pages)] + ["wc"],
        },
    ]
    for n_tok in prefill_ladder:
        parts_c = prefill_by_c[n_tok]
        if not parts_c:
            continue
        programs.append(
            {
                "id": f"prefill_c{n_tok}_lm0",
                "kind": "prefill",
                "path": parts_c[0]["path"],
                "bytes": sum(int(p["bytes"]) for p in parts_c),
                # C = baked program token count (Python generate num_tokens).
                "C": int(n_tok),
                "base_pos": 0,
                "run_lm_head": False,
                "runtime_base_pos": False,
                "kv_capacity": lay.kv_capacity,
                "retain": False,
                "resident_window": window,
                "parts": parts_c,
                "weights": [f"w{i}" for i in range(n_pages)] + ["wc"],
                # Plane geometry is always layout capacity (mt_cap); program
                # only consumes the first C rows.
                "mt_resid_off": lay.mt_resid_off,
                "mt_rope_off": lay.mt_rope_off,
                "mt_cap": int(n_tok),
            }
        )
    programs.append(
        {
            "id": "lm_only",
            "kind": "decode",
            "path": "world2/programs/lm_only.bin",
            "bytes": len(img_lm),
            "kv_capacity": lay.kv_capacity,
            "retain": False,
            "resident_window": 1,
            "parts": [
                {
                    "path": "world2/programs/lm_only.bin",
                    "bytes": len(img_lm),
                    "weights": [f"w{lm_page}", "wc"],
                    "part": 0,
                }
            ],
            "weights": [f"w{lm_page}", "wc"],
        }
    )
    print(f"[export w2] prefill ladder C={prefill_ladder}", flush=True)
    return {
        "device_world": 2,
        "page_count": n_pages,
        "page_sizes": [len(p) for p in pages0],
        "catalog_pages": catalog_pages,
        "programs": programs,
        "collective_max_slot": collective_max_slot,
        "collective_bytes": arena_bytes,
        "layout": {
            "dc_hidden": lay.dc_hidden,
            "dc_pos": lay.dc_pos,
            "dc_rope": lay.dc_rope,
            "dc_norms": lay.dc_norms,
            "dc_conv_hist": lay.dc_conv_hist,
            "dc_in": lay.dc_in,
            "dc_hidden_out": lay.dc_hidden_out,
            "kv_capacity": lay.kv_capacity,
            "kv_width": lay.kv_width,
            "kv_layer_bytes": lay.kv_layer_bytes,
            "n_attn": lay.n_attn,
            "mt_cap": lay.mt_cap,
            "mt_resid_off": lay.mt_resid_off,
            "mt_rope_off": lay.mt_rope_off,
        },
        "lm_meta": {
            k: int(v) for k, v in lm_meta.items() if isinstance(v, (int, np.integer))
        },
        "part_ranges": [[int(a), int(b)] for a, b in part_ranges],
        "resident_window": window,
        "prefill_chunk": int(prefill_chunk),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quant_dir", required=True)
    ap.add_argument("--out", required=True, help="output bundle directory")
    ap.add_argument(
        "--worlds",
        default="1,2",
        help="comma list of device_world to export (1 and/or 2)",
    )
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument(
        "--kv_tokens",
        type=int,
        default=512,
        help="KV capacity tokens (align up). 512 fits 8MiB VTCM kv_scratch.",
    )
    ap.add_argument(
        "--prefill_chunk",
        type=int,
        default=0,
        help="world2 multi-token prefill C (0=cfg.prefill_chunk)",
    )
    ap.add_argument(
        "--layers", default="", help="optional comma layer list (default all 24)"
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    worlds = sorted({int(x) for x in args.worlds.split(",") if x.strip()})
    for w in worlds:
        if w not in (1, 2):
            print(f"error: world {w} not in {{1,2}}", file=sys.stderr)
            return 2

    quant = Path(args.quant_dir)
    if not (quant / "model.safetensors").is_file():
        print(f"error: missing model.safetensors under {quant}", file=sys.stderr)
        return 2

    out = Path(args.out)
    # Incremental re-export: keep other world profiles already on disk.
    keep_profiles: dict[str, Any] = {}
    if out.is_dir() and (out / "metadata.json").is_file():
        try:
            prev = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            keep_profiles = dict(prev.get("device_world_profiles") or {})
        except Exception:
            keep_profiles = {}
    if out.exists() and set(worlds) >= {1, 2}:
        shutil.rmtree(out)
        keep_profiles = {}
    out.mkdir(parents=True, exist_ok=True)

    cfg = Lfm25Config.from_env()
    layer_list = (
        [int(x) for x in args.layers.split(",") if x.strip()]
        if args.layers.strip()
        else list(range(cfg.n_layers))
    )
    prefill_chunk = (
        int(args.prefill_chunk)
        if int(args.prefill_chunk) > 0
        else int(cfg.prefill_chunk)
    )
    kv_tokens = max(int(args.kv_tokens), prefill_chunk + int(args.max_new))

    st = SafeTensors(str(quant))
    emb_path = out / "embed_f16.bin"
    if not emb_path.is_file():
        print("[export] embed_f16…", flush=True)
        emb = export_embed_f16(st, cfg)
        emb_path.write_bytes(emb)
    else:
        emb = emb_path.read_bytes()
        print(f"[export] reuse embed_f16 {len(emb)}B", flush=True)
    # LFM norms are weight-page gamma DMAs inside programs; host norms optional.
    if not (out / "norms_f16.bin").is_file():
        (out / "norms_f16.bin").write_bytes(b"")
    _copy_tokenizer(quant, out)

    rebuild_keys = {str(w) for w in worlds}
    profiles: dict[str, Any] = {
        k: v for k, v in keep_profiles.items() if k not in rebuild_keys
    }
    if 1 in worlds:
        if (out / "world1").exists():
            shutil.rmtree(out / "world1")
        print("[export] device_world=1 pack+programs…", flush=True)
        profiles["1"] = _export_world1(
            st,
            cfg,
            layer_list,
            out / "world1",
            max_new=int(args.max_new),
            kv_tokens=kv_tokens,
        )
    if 2 in worlds:
        if (out / "world2").exists():
            shutil.rmtree(out / "world2")
        print("[export] device_world=2 pack+programs…", flush=True)
        profiles["2"] = _export_world2(
            st,
            cfg,
            layer_list,
            out / "world2",
            max_new=int(args.max_new),
            kv_tokens=kv_tokens,
            prefill_chunk=prefill_chunk,
        )

    # Default profile for loaders that ignore --world_size: prefer 1.
    default_w = "1" if "1" in profiles else next(iter(profiles))
    def_prof = profiles[default_w]
    lay = def_prof["layout"]

    programs = def_prof["programs"]
    catalog_pages = def_prof["catalog_pages"]

    metadata: dict[str, Any] = {
        "version": 1,
        "identity": "python_visa_modeling_only",
        "model_family": "lfm25",
        "model": "LFM2.5-8B-A1B",
        "rule": (
            "Native serving loads world{N}/ pages+programs via "
            "RegisterPagedProgram. Select device_world with --world_size."
        ),
        "source": str(quant),
        "layers": int(cfg.n_layers),  # count (not index list)
        "max_new": int(args.max_new),
        "kv_tokens": kv_tokens,
        "kv_capacity": int(lay["kv_capacity"]),
        "hidden": cfg.hidden,
        "hidden_pad": cfg.hidden,  # LFM uses unpadded H for embed row
        "head_dim": cfg.head_dim,
        "head_dim_pad": cfg.head_dim,
        "heads": cfg.q_heads,
        "kv_heads": cfg.kv_heads,
        "vocab": cfg.vocab,
        "eos_token_id": 124900,
        "pad_token_id": 0,
        "rope_theta": float(cfg.rope_theta),
        "page_count": int(def_prof["page_count"]),
        "page_sizes": def_prof["page_sizes"],
        "dc_hidden": int(lay["dc_hidden"]),
        "dc_pos": int(lay["dc_pos"]),
        "dc_rope": int(lay["dc_rope"]),
        "dc_norms": int(lay["dc_norms"]),
        "dc_in": int(lay["dc_in"]),
        "dc_hidden_out": int(lay["dc_hidden_out"]),
        "dc_final_hidden": -1,
        "embed_bytes": len(emb),
        "norms_bytes": 0,
        "resident_window": int(def_prof["resident_window"]),
        "device_world_default": int(default_w),
        "device_world_profiles": profiles,
        "programs": programs,
        "catalog": {
            "pages": catalog_pages,
            "programs": [
                {
                    "id": p.get("id", p["kind"]),
                    "kind": p["kind"],
                    "path": p["path"],
                    "retain": p.get("retain", False),
                    "weights": p.get("weights", []),
                    "parts": p.get("parts", []),
                    "resident_window": p.get(
                        "resident_window", def_prof["resident_window"]
                    ),
                }
                for p in programs
            ],
        },
        "recipe": {
            # auto = Python dual/single default:
            #   device_world>1 + mt prefill present → mt_ring (body+lm_only)
            #   else → token_serial_decode
            "type": "causal_lm_generate",
            "select_prefill": "auto",
            "decode_prog": "decode",
            # Ladder: session picks min C>=real_n among prefill_c*_lm0.
            "prefill_prog": "",
            "lm_only_prog": "lm_only" if "2" in profiles else "",
            "eos_token_id": 124900,
        },
        "host_ops": {
            "embed": {
                "blob": "embed_f16.bin",
                "placement": "host_only",
                "dtype": "fp16",
                "gather": "token_row",
                "io_offset_field": "dc_hidden",
            },
            "rope": {"source": "host_table"},
            "logits": {"mode": "dsp_token"},
            "prefill_chunk_align": 1,
        },
        "lm_meta": def_prof.get("lm_meta", {}),
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "format": "refft.hexagon.serving.v1",
        "identity": "python_visa_modeling_only",
        "backend": "hexagon",
        "model": "LFM2.5-8B-A1B-w4",
        "metadata": "metadata.json",
        "device_world_profiles": sorted(int(k) for k in profiles.keys()),
    }
    (out / "serving_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[export] done → {out}", flush=True)
    print(f"[export] worlds={list(profiles.keys())} embed={len(emb)}B", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
