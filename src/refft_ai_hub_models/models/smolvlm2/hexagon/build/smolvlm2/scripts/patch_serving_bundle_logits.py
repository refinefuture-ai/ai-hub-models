#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Patch an existing python_visa serving bundle for host logits export.

Rebuilds ``programs/decode.bin`` (and optionally prefill programs that run
lm_head) using the current ``build_decode_program`` / ``build_prefill_program``
graphs that DMA final RMSNorm hidden for host sampling. Updates
``metadata.json`` with ``dc_final_hidden``.

Does **not** repack weight pages — reuses ``weight_map`` + ``lm_meta`` from the
bundle so a device-side patch only needs this repo's Python + visa.

Example::

  PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
    python3 -m smolvlm2.scripts.patch_serving_bundle_logits \\
      --bundle /path/to/SmolVLM2-....refft \\
      --also_prefill_lm

  # Then run refft-hexagon with do_sample=true temperature=0.8
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Sequence
from typing import Any

from smolvlm2 import modeling_smolvlm as M


def _weight_map_from_meta(raw: Any) -> list[dict[str, tuple[int, int]]]:
    if not isinstance(raw, list):
        raise ValueError("metadata.weight_map must be a list")
    out: list[dict[str, tuple[int, int]]] = []
    for layer in raw:
        if not isinstance(layer, dict):
            raise ValueError("weight_map layer must be object")
        entry: dict[str, tuple[int, int]] = {}
        for k, v in layer.items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                entry[str(k)] = (int(v[0]), int(v[1]))
            else:
                raise ValueError(f"weight_map[{k}] expected [page,off]")
        out.append(entry)
    return out


def _cfg_from_meta(meta: dict[str, Any]) -> M.SmolVLMConfig:
    cfg = M.SmolVLMConfig()
    # Only set real fields (hidden_pad / head_dim_pad are @property).
    for name in (
        "hidden",
        "heads",
        "kv_heads",
        "head_dim",
        "vocab",
        "eos_token_id",
        "image_token_id",
        "rope_theta",
        "intermediate",
    ):
        if name in meta:
            setattr(cfg, name, meta[name])
    return cfg


def _layout_for_decode(
    cfg: M.SmolVLMConfig,
    meta: dict[str, Any],
    layer_map: list[dict[str, tuple[int, int]]],
) -> M.Layout:
    layers = int(meta["layers"])
    max_new = int(meta.get("max_new", 128))
    kv_cap = int(meta.get("kv_capacity", meta.get("kv_tokens", 4096)))
    # Single-shot C for layout window: max prefill C in programs, else 256.
    max_c = 256
    for p in meta.get("programs", []):
        if p.get("kind") == "prefill" and int(p.get("C", 0)) > max_c:
            max_c = int(p["C"])
    lay = M.make_layouts(cfg, layers, max_c, max_new, kv_tokens=kv_cap)
    lay.weights = layer_map
    lm = meta.get("lm_meta") or {}
    lay.lm_page = int(lm.get("page", -1))
    lay.lm_codes_off = int(lm.get("codes_off", 0))
    lay.lm_nsum_off = int(lm.get("nsum_off", lm.get("side_off", 0)))
    lay.lm_scale_off = int(lm.get("scale_off", 0))
    return lay


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bundle",
        required=True,
        help="Existing serving bundle root (serving_manifest.json + metadata)",
    )
    ap.add_argument(
        "--also_prefill_lm",
        action="store_true",
        help="Also rebuild prefill programs with run_lm_head=true (first-token "
        "host logits)",
    )
    ap.add_argument(
        "--backup",
        action="store_true",
        default=True,
        help="Backup decode.bin / prefill bins before overwrite (default on)",
    )
    ap.add_argument(
        "--no_backup",
        action="store_true",
        help="Do not write *.bak beside programs",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Allow large size change vs existing decode.bin (default: refuse "
        "if new program is <50%% or >200%% of old size — usually means a "
        "graph mismatch with the weight pack)",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    bundle = os.path.abspath(args.bundle)
    meta_path = os.path.join(bundle, "metadata.json")
    man_path = os.path.join(bundle, "serving_manifest.json")
    if not os.path.isfile(meta_path):
        raise SystemExit(f"missing {meta_path}")
    if not os.path.isfile(man_path):
        raise SystemExit(f"missing {man_path} (not a serving bundle)")

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("identity") != "python_visa_modeling_only":
        raise SystemExit(
            "metadata.identity must be python_visa_modeling_only; "
            f"got {meta.get('identity')!r}"
        )

    layer_map = _weight_map_from_meta(meta["weight_map"])
    cfg = _cfg_from_meta(meta)
    dec_lay = _layout_for_decode(cfg, meta, layer_map)

    # Match production decode SDPA env when unset.
    if not os.environ.get("REFFT_SDPA_PATH"):
        os.environ["REFFT_SDPA_PATH"] = "flash_hmx"

    prog_dir = os.path.join(bundle, "programs")
    os.makedirs(prog_dir, exist_ok=True)
    do_backup = bool(args.backup) and not bool(args.no_backup)

    def _write_prog(rel: str, blob: bytes) -> None:
        path = os.path.join(bundle, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if do_backup and os.path.isfile(path):
            bak = path + ".bak"
            if not os.path.isfile(bak):
                shutil.copy2(path, bak)
                print(f"[patch] backup {bak}", flush=True)
        with open(path, "wb") as f:
            f.write(blob)
        print(f"[patch] wrote {rel} ({len(blob)} B)", flush=True)

    print(
        f"[patch] build_decode_program kv_cap={dec_lay.kv_capacity} "
        f"dc_final_hidden={dec_lay.dc_final_hidden}",
        flush=True,
    )
    dc = M.build_decode_program(dec_lay)
    old_decode = os.path.join(bundle, "programs", "decode.bin")
    if os.path.isfile(old_decode) and not args.force:
        old_sz = os.path.getsize(old_decode)
        new_sz = len(dc)
        if old_sz > 0:
            ratio = new_sz / float(old_sz)
            if ratio < 0.5 or ratio > 2.0:
                raise SystemExit(
                    f"[patch] refuse size change decode.bin "
                    f"{old_sz} → {new_sz} B (ratio={ratio:.2f}). "
                    f"This usually means the emit graph no longer matches the "
                    f"weight pack that produced the original program. "
                    f"Re-export a full matching bundle, or pass --force after "
                    f"numeric validation."
                )
    _write_prog("programs/decode.bin", dc)

    # Refresh decode entry bytes in programs list.
    programs = meta.get("programs") or []
    for p in programs:
        if p.get("kind") == "decode" or p.get("path", "").endswith("decode.bin"):
            p["bytes"] = len(dc)
            p["path"] = p.get("path") or "programs/decode.bin"

    if args.also_prefill_lm:
        for p in programs:
            if p.get("kind") != "prefill":
                continue
            if not p.get("run_lm_head", True):
                continue
            C = int(p["C"])
            base = int(p.get("base_pos", 0))
            run_lm = bool(p.get("run_lm_head", True))
            runtime_base = bool(p.get("runtime_base_pos", False))
            pf_lay = M.make_layouts(
                cfg,
                int(meta["layers"]),
                C,
                int(meta.get("max_new", 128)),
                kv_tokens=int(meta.get("kv_capacity", 4096)),
            )
            pf_lay.weights = layer_map
            pf_lay.lm_page = dec_lay.lm_page
            pf_lay.lm_codes_off = dec_lay.lm_codes_off
            pf_lay.lm_nsum_off = dec_lay.lm_nsum_off
            pf_lay.lm_scale_off = dec_lay.lm_scale_off
            print(
                f"[patch] build_prefill_program C={C} base={base} lm={int(run_lm)}",
                flush=True,
            )
            blob = M.build_prefill_program(
                pf_lay,
                C=C,
                base_pos=base,
                run_lm_head=run_lm,
                runtime_base_pos=runtime_base,
            )
            rel = (
                p.get("path") or f"programs/prefill_C{C}_base{base}_lm{int(run_lm)}.bin"
            )
            _write_prog(rel, blob)
            p["bytes"] = len(blob)
            # Keep pf_* offsets from layout for C++ runner.
            p["pf_in"] = pf_lay.pf_in
            p["pf_out"] = pf_lay.pf_out
            p["pf_token_out"] = pf_lay.pf_token_out
            p["pf_base_pos"] = pf_lay.pf_base_pos

    meta["dc_hidden_out"] = int(dec_lay.dc_hidden_out)
    meta["dc_final_hidden"] = int(dec_lay.dc_final_hidden)
    meta["dc_in"] = int(dec_lay.dc_in)
    meta["dc_pos"] = int(dec_lay.dc_pos)
    meta["dc_rope"] = int(dec_lay.dc_rope)
    meta["dc_norms"] = int(dec_lay.dc_norms)
    meta["programs"] = programs
    meta["logits_export"] = {
        "dc_final_hidden": int(dec_lay.dc_final_hidden),
        "host_sample": True,
        "note": "do_sample uses host SampleToken over tied-embed logits",
    }

    meta_bak = meta_path + ".bak"
    if do_backup and not os.path.isfile(meta_bak):
        shutil.copy2(meta_path, meta_bak)
        print(f"[patch] backup {meta_bak}", flush=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(
        f"[patch] metadata dc_final_hidden={meta['dc_final_hidden']} "
        f"dc_hidden_out={meta['dc_hidden_out']}",
        flush=True,
    )
    print("[patch] done — restart refft-hexagon to pick up new decode.bin", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
