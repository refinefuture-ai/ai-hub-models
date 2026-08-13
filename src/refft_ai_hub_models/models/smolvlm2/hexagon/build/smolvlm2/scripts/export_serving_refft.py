#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Export a clean Hexagon serving bundle named ``*.refft`` for HF publish.

Layout (local staging)::

  <out_root>/
    SmolVLM2-500M-Video-Instruct-w4.refft/   # clean package only
      serving_manifest.json
      metadata.json
      page_*.bin
      embed_f16.bin
      norms_f16.bin
      programs/*.bin
      tokenizer.json
      tokenizer_config.json
      chat_template.json          # optional if present
      vision_*                    # when --with_vision

Multiple quant variants live as sibling ``*.refft`` dirs under the same
HuggingFace repo (see ``upload_serving_refft_hf.py``).

Example::

  python -m smolvlm2.scripts.export_serving_refft \\
    --model_dir /path/to/SmolVLM2-500M-Video-Instruct \\
    --quant_dir /path/to/pcq_w4w8 \\
    --variant w4 \\
    --with_vision \\
    --out_root .tmp/hf_smolvlm_refft
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

# Reuse production export entry.
from smolvlm2.scripts import export_native_bundle as enb

# Files required for refft_cli / refft_server Hexagon serving.
_BUNDLE_ROOT_GLOBS: Sequence[str] = (
    "serving_manifest.json",
    "metadata.json",
    "page_*.bin",
    "embed_f16.bin",
    "norms_f16.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.json",
    # Vision (optional; only copied if export produced them).
    "vision_page_*.bin",
    "vision_meta_f16.bin",
    "vision_host_*.bin",
)
_PROGRAM_GLOBS: Sequence[str] = ("*.bin",)

# Explicit denylist — never publish these even if present.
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
    """Return relative paths under staging that belong in a publishable bundle."""
    keep: list[str] = []
    if not staging.is_dir():
        raise FileNotFoundError(f"staging bundle missing: {staging}")

    for root, dirs, files in os.walk(staging):
        # Prune denied directories.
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
            # Root of bundle only for non-program assets.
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
    """Copy allowlisted files from staging into package_dir (replaced)."""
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
    base = "SmolVLM2-500M-Video-Instruct"
    tag = variant.strip().lstrip("-_")
    if not tag:
        tag = "w4"
    if not tag.startswith("w") and tag.isdigit():
        tag = f"w{tag}"
    return f"{base}-{tag}.refft"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model_dir",
        default=os.environ.get(
            "MODEL_DIR",
            "/workspace/research/projects/reft-ai/models/"
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        ),
        help="HF dense model root (tokenizer + vision weights)",
    )
    ap.add_argument(
        "--quant_dir",
        default=os.environ.get("QUANT_DIR", ""),
        help="Optional PCQ/W4 quant root (refft_quantization_metadata.json)",
    )
    ap.add_argument(
        "--variant",
        default=os.environ.get("VARIANT", "w4"),
        help="Quant tag in package name, e.g. w4 → …-w4.refft",
    )
    ap.add_argument(
        "--package_name",
        default="",
        help="Override package directory name (default from --variant)",
    )
    ap.add_argument(
        "--out_root",
        default=os.environ.get(
            "OUT_ROOT", str(Path.cwd() / ".tmp" / "hf_smolvlm_refft")
        ),
        help="Local root that will contain the named *.refft package",
    )
    ap.add_argument(
        "--staging_dir",
        default="",
        help="Optional existing export staging; if empty, export is run first",
    )
    ap.add_argument("--layers", type=int, default=int(os.environ.get("LAYERS", "32")))
    ap.add_argument(
        "--max_new", type=int, default=int(os.environ.get("MAX_NEW", "128"))
    )
    ap.add_argument(
        "--prefill_Cs",
        default=os.environ.get("PREFILL_CS", "14,64,78,96,128,192,256"),
    )
    ap.add_argument(
        "--kv_tokens",
        type=int,
        default=int(os.environ.get("KV_TOKENS", "4096")),
    )
    ap.add_argument(
        "--prefill_chunk",
        type=int,
        default=int(os.environ.get("PREFILL_CHUNK", "128")),
        help="0 disables multi-chunk reusable graphs",
    )
    ap.add_argument("--sdpa", default=os.environ.get("SDPA", "flash_fp16"))
    ap.add_argument(
        "--with_vision",
        action="store_true",
        default=os.environ.get("WITH_VISION", "1") not in ("0", "false", "False"),
    )
    ap.add_argument(
        "--no_vision",
        action="store_true",
        help="Disable vision even if WITH_VISION=1",
    )
    ap.add_argument(
        "--vision_chunk",
        type=int,
        default=int(os.environ.get("VISION_CHUNK", "64") or "64"),
    )
    ap.add_argument(
        "--skip_export",
        action="store_true",
        help="Only re-package --staging_dir (no export_native_bundle)",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    with_vision = bool(args.with_vision) and not bool(args.no_vision)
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
        ]
        if args.quant_dir:
            export_argv.extend(["--quant_dir", str(Path(args.quant_dir).resolve())])
        if with_vision:
            export_argv.append("--with_vision")
            if args.vision_chunk > 0:
                export_argv.extend(["--vision_chunk", str(args.vision_chunk)])
        print(f"[export_serving_refft] export_native_bundle → {staging}", flush=True)
        rc = enb.main(export_argv)
        if rc != 0:
            return int(rc)
    elif not staging.is_dir():
        print(f"[export_serving_refft] missing staging: {staging}", file=sys.stderr)
        return 2

    rels = materialize_clean_package(staging, package_dir)

    print(f"[export_serving_refft] package={package_dir}", flush=True)
    print(
        f"[export_serving_refft] files={len(rels)} (runtime-necessary only)", flush=True
    )
    for r in rels:
        p = package_dir / r
        print(f"  {r}  ({p.stat().st_size} B)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
