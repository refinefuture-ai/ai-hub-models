#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Export a Qwen3 serving package: directory bundle + single-file RFTB.

``scripts/export.sh`` is the product entry. It writes one ``*.refft`` file
(magic ``RFTB``) that contains weight pages **and** prefill/decode programs.

Example::

  python -m qwen3_4b.export.export_serving_refft \\
    --quant_dir /path/to/qwen3_…_pcq_safetensors \\
    --variant w4 \\
    --reuse_pages_dir .work/pages \\
    --out_root .work
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from qwen3_4b.export import export_native_bundle as enb
from qwen3_4b.export import rftb

_BUNDLE_ROOT_GLOBS: Sequence[str] = (
    "serving_manifest.json",
    "metadata.json",
    "page_*.bin",
    "embed_f16.bin",
    "norms_f16.bin",
    "collective.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.json",
    "vocab.json",
    "merges.txt",
)
_PROGRAM_GLOBS: Sequence[str] = ("*.bin",)
_DENY_NAMES = frozenset(
    {
        ".git",
        ".gitattributes",
        ".gitignore",
        "__pycache__",
        ".DS_Store",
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
            rel = rel.replace("\\", "/")
            if rel_root == "programs" or rel_root.endswith("/programs"):
                if _matches_any(name, _PROGRAM_GLOBS):
                    keep.append(rel)
                continue
            if rel_root in ("", "."):
                if _matches_any(name, _BUNDLE_ROOT_GLOBS):
                    keep.append(rel)
    keep.sort()
    required = ("serving_manifest.json", "metadata.json")
    missing = [r for r in required if r not in keep]
    if missing:
        raise RuntimeError(
            f"clean package incomplete, missing {missing}; staging={staging}"
        )
    has_prog = any(p.startswith("programs/") for p in keep)
    has_w2 = (
        "page_0.bin" in keep
        and "page_0_r1.bin" in keep
        and "collective.bin" in keep
        and has_prog
    )
    has_w1 = "page_0.bin" in keep and has_prog and not has_w2
    if has_w1 and "collective.bin" in keep:
        raise RuntimeError("1×HTP pack must not include collective.bin")
    if not has_w1 and not has_w2:
        raise RuntimeError(f"no 1× or 2×HTP weight/program files under {staging}")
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
    base = "Qwen3-4B-Instruct-2507"
    tag = variant.strip().lstrip("-_")
    if not tag or tag in ("default", "base", "-"):
        return f"{base}.refft"
    if not tag.startswith("w") and tag.isdigit():
        tag = f"w{tag}"
    return f"{base}-{tag}.refft"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quant_dir", required=True)
    ap.add_argument("--model_dir", default="")
    ap.add_argument("--variant", default=os.environ.get("VARIANT", ""))
    ap.add_argument("--package_name", default="")
    ap.add_argument(
        "--out_root",
        default=os.environ.get("OUT_ROOT", str(Path.cwd() / ".tmp" / "hf_qwen3_refft")),
    )
    ap.add_argument("--staging_dir", default="")
    ap.add_argument("--layers", type=int, default=36)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--prefill_Cs", default="16,32,64,128,256")
    ap.add_argument("--kv_tokens", type=int, default=4096)
    ap.add_argument("--prefill_chunk", type=int, default=0)
    ap.add_argument("--weight_layout", default="wh_dual")
    ap.add_argument("--reuse_pages_dir", default="")
    ap.add_argument("--sdpa", default="flash_hmx")
    ap.add_argument(
        "--worlds",
        default=os.environ.get("WORLDS", "1"),
        help="exactly one of 1 (1×HTP) or 2 (2×HTP). Do not mix.",
    )
    ap.add_argument("--skip_export", action="store_true")
    ap.add_argument(
        "--rftb_out",
        default="",
        help="Single-file RFTB path (default: <out_root>/<package_name>)",
    )
    ap.add_argument(
        "--no_pack",
        action="store_true",
        help="Leave a directory bundle only; do not write the RFTB file",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    package_name = args.package_name.strip() or default_package_name(args.variant)
    if not package_name.endswith(".refft"):
        package_name = f"{package_name}.refft"
    package_dir = out_root / f".bundle_{package_name.removesuffix('.refft')}"
    rftb_out = (
        Path(args.rftb_out).resolve()
        if str(args.rftb_out).strip()
        else out_root / package_name
    )

    if args.staging_dir:
        staging = Path(args.staging_dir).resolve()
    else:
        staging = out_root / f".staging_{package_name}"

    if not args.skip_export:
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        export_argv: list[str] = [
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
            "--weight_layout",
            str(args.weight_layout),
            "--sdpa",
            str(args.sdpa),
            "--worlds",
            str(args.worlds),
        ]
        if args.model_dir:
            export_argv.extend(["--model_dir", str(Path(args.model_dir).resolve())])
        if args.reuse_pages_dir:
            export_argv.extend(
                ["--reuse_pages_dir", str(Path(args.reuse_pages_dir).resolve())]
            )
        print(f"[export_serving_refft] export_native_bundle → {staging}", flush=True)
        rc = enb.main(export_argv)
        if rc != 0:
            return int(rc)
    elif not staging.is_dir():
        print(f"[export_serving_refft] missing staging: {staging}", file=sys.stderr)
        return 2

    rels = collect_clean_relpaths(staging)
    print(f"[export_serving_refft] staging={staging}", flush=True)
    print(f"[export_serving_refft] files={len(rels)}", flush=True)
    for r in rels:
        p = staging / r
        print(f"  {r}  ({p.stat().st_size} B)", flush=True)
    if args.no_pack:
        materialize_clean_package(staging, package_dir)
        print(f"[export_serving_refft] bundle_dir={package_dir}", flush=True)
        return 0
    if rftb_out.exists() and rftb_out.is_dir():
        shutil.rmtree(rftb_out)
    print(f"[export_serving_refft] pack RFTB → {rftb_out}", flush=True)
    arch = rftb.pack_directory(
        staging,
        rftb_out,
        name=package_name.removesuffix(".refft"),
        scheme=rftb.SCHEME_HEXAGON_SERVING_V1,
    )
    errs = rftb.check_archive(arch)
    if errs:
        for e in errs:
            print(f"[export_serving_refft] RFTB check FAIL: {e}", file=sys.stderr)
        return 2
    print(
        f"[export_serving_refft] rftb={rftb_out}  "
        f"{rftb_out.stat().st_size / (1 << 20):.1f} MiB  OK",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
