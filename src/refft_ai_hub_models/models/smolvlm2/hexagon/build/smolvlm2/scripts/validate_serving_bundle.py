#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Strict validation for Hexagon serving bundles (formal release gate).

Always fails closed with detailed ERROR lines. Optional gates:
  --require-logits   metadata.dc_final_hidden >= 0 (host sampling)
  --require-vision   vision assets + has_vision
  --require-tokenizer tokenizer.json + tokenizer_config.json

Usage:
  python3 -m smolvlm2.scripts.validate_serving_bundle /path/to/bundle \\
    --require-logits --require-vision --require-tokenizer
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import traceback
from collections.abc import Sequence
from typing import Any

VISA_MAGIC = 0x41534956  # 'VISA' little-endian

# Production DeepK decode after 2026-08 graph lean-down is ~126 KiB.
# Refuse ancient 471 KiB decode when --require-logits (mismatched pair risk).
DECODE_MIN_BYTES = 50_000
DECODE_MAX_BYTES_LOGITS = 350_000
PAGE_MIN_BYTES = 1_000_000
EMBED_MIN_BYTES = 1_000_000


class BundleValidationError(Exception):
    """Raised with a human-readable multi-line message."""


def _err(msg: str) -> None:
    print(f"[validate] ERROR: {msg}", file=sys.stderr)


def _ok(msg: str) -> None:
    print(f"[validate] OK: {msg}")


def _info(msg: str) -> None:
    print(f"[validate] INFO: {msg}")


def _fail(msg: str) -> None:
    _err(msg)
    raise BundleValidationError(msg)


def _load_json(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        _fail(
            f"missing JSON file\n"
            f"  path={path}\n"
            f"  abs={os.path.abspath(path)}\n"
            f"  parent_exists={os.path.isdir(os.path.dirname(path))}"
        )
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        _fail(
            f"invalid JSON\n"
            f"  path={path}\n"
            f"  error={e.msg} line={e.lineno} col={e.colno}\n"
            f"  pos={e.pos}"
        )
    except OSError as e:
        _fail(f"cannot read JSON path={path} errno={e}")
    if not isinstance(data, dict):
        _fail(f"JSON root must be object path={path} type={type(data).__name__}")
    return data


def _file_size(path: str) -> int:
    try:
        return int(os.path.getsize(path))
    except OSError as e:
        _fail(f"stat failed path={path} err={e}")
    return 0


def _require_file(path: str, *, min_bytes: int = 1, label: str = "file") -> int:
    if not os.path.isfile(path):
        parent = os.path.dirname(path)
        listing = ""
        if os.path.isdir(parent):
            try:
                names = sorted(os.listdir(parent))[:40]
                listing = " parent_listing=" + ",".join(names)
            except OSError:
                listing = " parent_listing=<unreadable>"
        _fail(f"missing {label}\n  path={path}{listing}")
    sz = _file_size(path)
    if sz < min_bytes:
        _fail(f"{label} too small\n  path={path}\n  size={sz} min_required={min_bytes}")
    return sz


def _check_visa(path: str) -> tuple[int, int]:
    """Return (file_size, instr_count_if_known)."""
    sz = _require_file(path, min_bytes=64, label="VISA program")
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) < 8:
        _fail(f"program header too short path={path} read={len(head)}")
    magic = struct.unpack_from("<I", head, 0)[0]
    if magic != VISA_MAGIC:
        _fail(
            f"bad VISA magic\n"
            f"  path={path}\n"
            f"  got=0x{magic:08x} expected=0x{VISA_MAGIC:08x} ('VISA')\n"
            f"  head_hex={head[:16].hex()}"
        )
    # Common layout: magic u32, version u32, instr_count u32 (best-effort).
    instr = struct.unpack_from("<I", head, 8)[0] if len(head) >= 12 else 0
    if instr == 0 and sz > 1000:
        _info(f"VISA instr_count field is 0 (may be alternate header) path={path}")
    return sz, instr


def validate(
    bundle: str,
    *,
    require_logits: bool = False,
    require_vision: bool = False,
    require_tokenizer: bool = False,
) -> None:
    root = os.path.abspath(bundle)
    _info(f"validating root={root}")
    if not os.path.isdir(root):
        _fail(f"bundle root is not a directory: {root}")

    man_path = os.path.join(root, "serving_manifest.json")
    man = _load_json(man_path)
    if man.get("format") != "refft.hexagon.serving.v1":
        _fail(
            f"serving_manifest.format invalid\n"
            f"  got={man.get('format')!r}\n"
            f"  expected='refft.hexagon.serving.v1'\n"
            f"  path={man_path}"
        )
    if man.get("identity") != "python_visa_modeling_only":
        _fail(
            f"serving_manifest.identity invalid\n"
            f"  got={man.get('identity')!r}\n"
            f"  expected='python_visa_modeling_only'"
        )
    if man.get("backend") != "hexagon":
        _fail(f"backend must be hexagon, got={man.get('backend')!r}")
    if not man.get("model"):
        _fail("serving_manifest.model is empty")
    task = man.get("task") or (
        "conditional_lm" if man.get("generation_kind") == "conditional" else "causal_lm"
    )
    _ok(
        f"manifest model={man['model']} task={task} generation_kind={man.get('generation_kind')}"
    )

    meta_rel = man.get("metadata", "metadata.json")
    meta_path = os.path.join(root, meta_rel)
    meta = _load_json(meta_path)
    if meta.get("identity") != "python_visa_modeling_only":
        _fail(
            f"metadata.identity invalid\n"
            f"  got={meta.get('identity')!r}\n"
            f"  path={meta_path}"
        )

    required_meta = (
        "layers",
        "kv_capacity",
        "page_count",
        "programs",
        "dc_hidden_out",
        "dc_pos",
        "dc_rope",
        "dc_norms",
        "dc_in",
        "vocab",
        "hidden",
        "hidden_pad",
    )
    missing = [k for k in required_meta if k not in meta]
    if missing:
        _fail(
            f"metadata missing keys: {missing}\n"
            f"  path={meta_path}\n"
            f"  present={sorted(meta.keys())[:40]}"
        )

    page_count = int(meta["page_count"])
    if page_count <= 0:
        _fail(f"page_count must be >0, got={page_count}")
    page_sizes_meta = meta.get("page_sizes")
    for i in range(page_count):
        p = os.path.join(root, f"page_{i}.bin")
        sz = _require_file(p, min_bytes=PAGE_MIN_BYTES, label=f"weight page_{i}")
        if isinstance(page_sizes_meta, list) and i < len(page_sizes_meta):
            expect = int(page_sizes_meta[i])
            if expect > 0 and sz != expect:
                _fail(
                    f"page size mismatch\n"
                    f"  path={p}\n"
                    f"  on_disk={sz}\n"
                    f"  metadata.page_sizes[{i}]={expect}"
                )
        _ok(f"page_{i}.bin size={sz}")

    embed = os.path.join(root, "embed_f16.bin")
    norms = os.path.join(root, "norms_f16.bin")
    emb_sz = _require_file(embed, min_bytes=EMBED_MIN_BYTES, label="embed_f16.bin")
    nrm_sz = _require_file(norms, min_bytes=1000, label="norms_f16.bin")
    vocab = int(meta["vocab"])
    hp = int(meta["hidden_pad"])
    expect_embed = vocab * hp * 2
    if emb_sz != expect_embed:
        _fail(
            f"embed_f16.bin size mismatch\n"
            f"  path={embed}\n"
            f"  on_disk={emb_sz}\n"
            f"  expected=vocab*hidden_pad*2={vocab}*{hp}*2={expect_embed}"
        )
    _ok(f"embed_f16.bin size={emb_sz} norms_f16.bin size={nrm_sz}")

    programs: list[dict[str, Any]] = meta["programs"]
    if not isinstance(programs, list) or not programs:
        _fail("metadata.programs must be a non-empty list")

    kinds = set()
    decode_sz = 0
    for idx, p in enumerate(programs):
        if not isinstance(p, dict):
            _fail(f"programs[{idx}] not an object: {type(p).__name__}")
        kind = p.get("kind", "")
        kinds.add(kind)
        rel = p.get("path")
        if not rel:
            _fail(f"programs[{idx}] missing path kind={kind!r}")
        path = os.path.join(root, rel)
        sz, instr = _check_visa(path)
        meta_bytes = int(p.get("bytes", 0) or 0)
        if meta_bytes > 0 and sz != meta_bytes:
            _fail(
                f"program size mismatch\n"
                f"  path={path}\n"
                f"  on_disk={sz}\n"
                f"  metadata.programs[].bytes={meta_bytes}\n"
                f"  kind={kind} instr≈{instr}"
            )
        if kind == "decode":
            decode_sz = sz
            if sz < DECODE_MIN_BYTES:
                _fail(f"decode program too small size={sz} path={path}")
        if kind == "prefill":
            for k in ("C", "pf_token_out", "pf_in", "pf_out"):
                if k not in p:
                    _fail(
                        f"prefill entry missing {k}\n"
                        f"  path={rel}\n"
                        f"  keys={sorted(p.keys())}"
                    )
            if int(p["C"]) <= 0:
                _fail(f"prefill C must be >0 path={rel} C={p.get('C')}")
        _ok(f"program kind={kind} path={rel} size={sz} instr≈{instr}")

    if "decode" not in kinds:
        _fail(f"no decode program; kinds={sorted(kinds)}")
    if "prefill" not in kinds:
        _fail(f"no prefill program; kinds={sorted(kinds)}")
    _ok(f"program kinds={sorted(kinds)}")

    # Logits / host sampling gate
    dc_final = int(meta.get("dc_final_hidden", -1))
    dc_hout = int(meta["dc_hidden_out"])
    dc_in = int(meta["dc_in"])
    if dc_hout < 0 or dc_in < 0:
        _fail(f"invalid dc offsets dc_hidden_out={dc_hout} dc_in={dc_in}")
    if require_logits:
        if dc_final < 0:
            _fail(
                "require-logits: metadata.dc_final_hidden missing or <0\n"
                "  host temperature/top_p sampling will NOT work\n"
                "  fix: full export with current modeling_smolvlm "
                "(export_serving_refft / patch only if size-safe)\n"
                f"  path={meta_path}"
            )
        if dc_final <= dc_hout:
            _fail(
                f"require-logits: dc_final_hidden must be > dc_hidden_out "
                f"(token)\n  dc_final_hidden={dc_final} dc_hidden_out={dc_hout}"
            )
        # Guard against pairing new logits metadata with ancient decode graph.
        if decode_sz > DECODE_MAX_BYTES_LOGITS:
            _fail(
                f"require-logits: decode.bin size={decode_sz} looks like an "
                f"old graph (>{DECODE_MAX_BYTES_LOGITS}).\n"
                f"  Do not mix dc_final_hidden metadata with pre-DeepK-lean "
                f"decode (historically ~471KiB).\n"
                f"  Re-export a full matching bundle."
            )
        _ok(f"logits export dc_final_hidden={dc_final} decode_size={decode_sz}")
    else:
        if dc_final >= 0:
            _ok(f"logits optional present dc_final_hidden={dc_final}")
        else:
            _info("logits not required; dc_final_hidden absent (argmax-only)")

    # Tokenizer
    tok = os.path.join(root, "tokenizer.json")
    tok_cfg = os.path.join(root, "tokenizer_config.json")
    if require_tokenizer or os.path.isfile(tok):
        if require_tokenizer:
            _require_file(tok, min_bytes=1000, label="tokenizer.json")
            _require_file(tok_cfg, min_bytes=10, label="tokenizer_config.json")
        elif os.path.isfile(tok):
            _require_file(tok, min_bytes=1000, label="tokenizer.json")
        _ok("tokenizer assets")
    elif require_tokenizer:
        _fail("require-tokenizer but tokenizer.json missing")

    # Vision
    has_vision_man = bool(man.get("has_vision"))
    vis = meta.get("vision") if isinstance(meta.get("vision"), dict) else {}
    vis_enabled = bool(vis.get("enabled"))
    if require_vision or has_vision_man or vis_enabled:
        if not vis_enabled:
            _fail(
                "vision required/enabled in manifest but metadata.vision.enabled "
                f"is false\n  has_vision={has_vision_man} vision_keys={list(vis.keys())}"
            )
        for k in ("page_path", "meta_path", "program_path"):
            if k not in vis:
                _fail(f"vision missing {k}; keys={sorted(vis.keys())}")
            p = os.path.join(root, vis[k])
            _require_file(p, min_bytes=100, label=f"vision.{k}")
        _check_visa(os.path.join(root, vis["program_path"]))
        if vis.get("connector_program_path"):
            _check_visa(os.path.join(root, vis["connector_program_path"]))
        for host_key in (
            "vision_host_patch_w_f32.bin",
            "vision_host_patch_b_f32.bin",
            "vision_host_pos_f32.bin",
            "vision_host_conn_w_f32.bin",
        ):
            # host assets may be listed under vision.host or root files
            root_host = os.path.join(root, host_key)
            if os.path.isfile(root_host):
                _require_file(root_host, min_bytes=10, label=host_key)
        _ok("vision assets")
    else:
        _info("vision not required / not enabled")

    if "catalog" in meta:
        cat = meta["catalog"]
        if not isinstance(cat, dict) or "pages" not in cat or "programs" not in cat:
            _fail("catalog must be object with pages + programs")
        _ok(f"catalog pages={len(cat['pages'])} progs={len(cat['programs'])}")

    if "recipe" in meta:
        r = meta["recipe"]
        if not isinstance(r, dict) or not r.get("type"):
            _fail(f"recipe invalid: {r!r}")
        _ok(f"recipe type={r['type']}")

    print(f"[validate] PASS {root}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", help="serving bundle directory")
    ap.add_argument(
        "--require-logits",
        action="store_true",
        help="require metadata.dc_final_hidden for host sampling",
    )
    ap.add_argument(
        "--require-vision",
        action="store_true",
        help="require full vision assets",
    )
    ap.add_argument(
        "--require-tokenizer",
        action="store_true",
        help="require tokenizer.json + tokenizer_config.json",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        validate(
            args.bundle,
            require_logits=args.require_logits,
            require_vision=args.require_vision,
            require_tokenizer=args.require_tokenizer,
        )
        return 0
    except BundleValidationError:
        print("[validate] FAIL", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 — release gate must never swallow
        _err(f"internal validation exception: {type(e).__name__}: {e}")
        traceback.print_exc()
        print("[validate] FAIL", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
