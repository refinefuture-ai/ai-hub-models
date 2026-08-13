#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Export a clean Hexagon serving package named ``*.refft`` for GLM-4.6V-Flash.

Layout::

  <out_root>/
    GLM-4.6V-Flash-W4DA16-PERF.refft/   # clean package only
      serving_manifest.json
      metadata.json
      page_*.bin
      embed_f16.bin
      norms_f16.bin
      programs/*.bin
      tokenizer.json …

Example::

  python -m glm46v.scripts.export_serving_refft \\
    --quant_dir /workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF \\
    --variant W4DA16-PERF \\
    --out_root .tmp/hf_glm46v_refft
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from glm46v.scripts import export_native_bundle as enb

_BUNDLE_ROOT_GLOBS: Sequence[str] = (
    "serving_manifest.json",
    "metadata.json",
    "page_*.bin",
    "embed_f16.bin",
    "norms_f16.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.json",
    "chat_template.jinja",
    "generation_config.json",
    "config.json",
    "RELEASE_STAMP.txt",
)
_PROGRAM_GLOBS: Sequence[str] = ("*.bin",)
_DENY_NAMES = frozenset(
    {
        ".git",
        ".gitattributes",
        ".gitignore",
        "__pycache__",
        ".DS_Store",
        "Thumbs.db",
    }
)


def _matches_any(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def collect_clean_relpaths(staging: Path) -> list[str]:
    keep: list[str] = []
    if not staging.is_dir():
        raise FileNotFoundError(f"staging bundle missing: {staging}")
    for root, dirs, files in os.walk(staging):
        dirs[:] = [d for d in dirs if d not in _DENY_NAMES]
        rel_root = os.path.relpath(root, staging)
        if rel_root == ".":
            rel_root = ""
        for name in files:
            if name in _DENY_NAMES:
                continue
            rel = name if not rel_root else f"{rel_root}/{name}"
            if rel_root == "programs" or rel_root.endswith("/programs"):
                if _matches_any(name, _PROGRAM_GLOBS):
                    keep.append(rel.replace("\\", "/"))
                continue
            if rel_root in ("", "."):
                if _matches_any(name, _BUNDLE_ROOT_GLOBS):
                    keep.append(rel.replace("\\", "/"))
    keep.sort()
    required = ("serving_manifest.json", "metadata.json", "page_0.bin")
    missing = [r for r in required if r not in keep]
    if missing:
        raise RuntimeError(
            f"clean package incomplete, missing {missing}; staging={staging}"
        )
    if not any(p.startswith("programs/") for p in keep):
        raise RuntimeError(f"no programs/*.bin under {staging}")
    return keep


def materialize_clean_package(staging: Path, package_dir: Path) -> list[str]:
    rels = collect_clean_relpaths(staging)
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)
    for rel in rels:
        src = staging / rel
        dst = package_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return rels


def default_package_name(variant: str) -> str:
    base = "GLM-4.6V-Flash"
    tag = variant.strip().lstrip("-_")
    if not tag:
        tag = "W4DA16-PERF"
    return f"{base}-{tag}.refft"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model_dir",
        default=os.environ.get(
            "MODEL_DIR", "/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF"
        ),
    )
    ap.add_argument(
        "--quant_dir",
        default=os.environ.get(
            "QUANT_DIR", "/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF"
        ),
    )
    ap.add_argument(
        "--variant",
        default=os.environ.get("VARIANT", "W4DA16-PERF"),
    )
    ap.add_argument("--package_name", default="")
    ap.add_argument(
        "--out_root",
        default=os.environ.get(
            "OUT_ROOT", str(Path.cwd() / ".tmp" / "hf_glm46v_refft")
        ),
    )
    ap.add_argument("--staging_dir", default="")
    ap.add_argument("--layers", type=int, default=int(os.environ.get("LAYERS", "40")))
    ap.add_argument(
        "--max_new", type=int, default=int(os.environ.get("MAX_NEW", "128"))
    )
    ap.add_argument(
        "--prefill_Cs",
        default=os.environ.get("PREFILL_CS", "32,64"),
    )
    ap.add_argument(
        "--kv_tokens",
        type=int,
        default=int(os.environ.get("KV_TOKENS", "4096")),
    )
    ap.add_argument(
        "--prefill_chunk",
        type=int,
        default=int(os.environ.get("PREFILL_CHUNK", "0")),
    )
    ap.add_argument(
        "--sdpa",
        default=os.environ.get("REFFT_SDPA_PATH", "fused_fp16"),
    )
    ap.add_argument(
        "--linear_layout",
        default=os.environ.get("REFFT_GLM_LINEAR_LAYOUT", "wh_dual"),
    )
    ap.add_argument(
        "--resident_window",
        type=int,
        default=int(os.environ.get("REFFT_GLM46V_RESIDENT_WINDOW", "2")),
    )
    ap.add_argument("--skip_export", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    package_name = args.package_name.strip() or default_package_name(args.variant)
    if not package_name.endswith(".refft"):
        package_name = f"{package_name}.refft"
    package_dir = out_root / package_name

    if args.staging_dir:
        staging = Path(args.staging_dir).resolve()
    else:
        staging = out_root / f".staging_{package_name}"

    if not args.skip_export:
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        export_argv: list[str] = [
            "--model_dir",
            str(Path(args.model_dir).resolve()),
            "--quant_dir",
            str(Path(args.quant_dir).resolve()),
            "--out",
            str(staging),
            "--layers",
            str(args.layers),
            "--max_new",
            str(args.max_new),
            "--prefill_Cs",
            str(args.prefill_Cs),
            "--kv_tokens",
            str(args.kv_tokens),
            "--prefill_chunk",
            str(args.prefill_chunk),
            "--sdpa",
            str(args.sdpa),
            "--linear_layout",
            str(args.linear_layout),
            "--resident_window",
            str(args.resident_window),
        ]
        print(f"[export_serving_refft] export_native_bundle → {staging}", flush=True)
        rc = enb.main(export_argv)
        if rc != 0:
            return int(rc)
    elif not staging.is_dir():
        print(f"[export_serving_refft] missing staging: {staging}", file=sys.stderr)
        return 2

    rels = materialize_clean_package(staging, package_dir)
    print(f"[export_serving_refft] package={package_dir}", flush=True)
    print(f"[export_serving_refft] files={len(rels)}", flush=True)
    for r in rels:
        p = package_dir / r
        print(f"  {r}  ({p.stat().st_size} B)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
