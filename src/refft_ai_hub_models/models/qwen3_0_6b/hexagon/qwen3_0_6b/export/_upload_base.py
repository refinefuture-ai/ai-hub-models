#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Upload a clean ``*.refft`` serving package to Hugging Face.

Supports:
  * **Directory** bundle (legacy multi-file layout)
  * **Single-file RFTB** (``RFTB`` magic, scheme-driven container)

Repo hierarchy::

  refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT/
    README.md
    SmolVLM2-500M-Video-Instruct-w4.refft   # single RFTB file (preferred)
    # or legacy:
    # SmolVLM2-500M-Video-Instruct-w4.refft/  # directory of blobs

Example::

  # Single-file RFTB (replaces remote directory of the same name if present)
  python -m models.smolvlm.scripts.upload_serving_refft_hf \\
    --package .tmp/smolvlm_scheme_v1.refft \\
    --path_in_repo SmolVLM2-500M-Video-Instruct-w4.refft \\
    --repo_id refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT \\
    --replace_path

  # Directory pack
  python -m models.smolvlm.scripts.upload_serving_refft_hf \\
    --package .tmp/hf_smolvlm_refft/SmolVLM2-500M-Video-Instruct-w4.refft \\
    --repo_id refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path


def _require_hub():
    try:
        from huggingface_hub import HfApi, create_repo, login
    except ImportError as e:
        raise SystemExit(
            "huggingface_hub is required: pip install huggingface_hub"
        ) from e
    return HfApi, create_repo, login


def _default_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(key, "").strip()
        if v:
            return v
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.is_file():
        return tok_path.read_text(encoding="utf-8").strip() or None
    return None


def _is_rftb_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return f.read(4) == b"RFTB"


def _ensure_readme(local_dir: Path, repo_id: str) -> Path:
    readme = local_dir / "README.md"
    body = f"""---
license: apache-2.0
tags:
  - refft
  - hexagon
  - smolvlm
  - vision-language
  - rftb
---

# {repo_id.split("/")[-1]}

Hexagon HTP **serving bundles** for
[SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct).

Each artifact ending in `.refft` is one quant / packaging variant for
`refft-hexagon` (`cli` | `serve`).

## Preferred layout (single-file RFTB)

```text
SmolVLM2-500M-Video-Instruct-w4.refft   # one RFTB file (magic RFTB)
```

- Container: scheme-driven RFTB (`general.scheme=hexagon.serving.v1`)
- Load: mmap BlobStore (no extract). Directory multi-file packs still work.

```bash
refft-hexagon cli --model /path/to/SmolVLM2-500M-Video-Instruct-w4.refft \\
  --backend hexagon --prompt "Hello"
```

See: `docs/guides/refft_serving_bundle_rftb.md`,
`docs/guides/refft_generic_execution_contract.md`.
"""
    # Always refresh local staging README so single-file docs stay current.
    readme.write_text(body, encoding="utf-8")
    return readme


def _delete_remote_path(
    api,
    *,
    repo_id: str,
    repo_type: str,
    path_in_repo: str,
    token: str,
    commit_message: str,
) -> None:
    """Remove a remote file or folder at path_in_repo if present."""
    files = list(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))
    exact = path_in_repo in files
    under = [f for f in files if f.startswith(path_in_repo.rstrip("/") + "/")]
    if not exact and not under:
        print(f"[upload] remote path absent (nothing to delete): {path_in_repo}")
        return
    if under:
        print(
            f"[upload] delete remote folder {path_in_repo}/ ({len(under)} files)",
            flush=True,
        )
        api.delete_folder(
            path_in_repo=path_in_repo.rstrip("/"),
            repo_id=repo_id,
            repo_type=repo_type,
            token=token,
            commit_message=commit_message,
        )
    elif exact:
        print(f"[upload] delete remote file {path_in_repo}", flush=True)
        api.delete_file(
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            token=token,
            commit_message=commit_message,
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--package",
        required=True,
        help="Path to local *.refft directory OR single RFTB file",
    )
    ap.add_argument(
        "--repo_id",
        default=os.environ.get(
            "HF_REPO_ID", "refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT"
        ),
        help="Hugging Face dataset/model repo id",
    )
    ap.add_argument(
        "--repo_type",
        default=os.environ.get("HF_REPO_TYPE", "model"),
        choices=("model", "dataset"),
    )
    ap.add_argument(
        "--path_in_repo",
        default="",
        help="Remote path (default: package file/dir name)",
    )
    ap.add_argument(
        "--token",
        default="",
        help="HF token (default: HF_TOKEN env or cached login)",
    )
    ap.add_argument(
        "--create_repo",
        action="store_true",
        help="Create the repo if it does not exist (private=False)",
    )
    ap.add_argument(
        "--private",
        action="store_true",
        help="Create as private repo when --create_repo",
    )
    ap.add_argument(
        "--replace_path",
        action="store_true",
        help="Delete existing remote file/folder at path_in_repo before upload",
    )
    ap.add_argument(
        "--commit_message",
        default="",
        help="Commit message for the upload",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    HfApi, create_repo, _login = _require_hub()
    package = Path(args.package).resolve()
    is_file = package.is_file()
    is_dir = package.is_dir()
    if not is_file and not is_dir:
        print(f"[upload] path not found: {package}", file=sys.stderr)
        return 2
    if is_file and not _is_rftb_file(package):
        print(
            f"[upload] file is not RFTB (magic RFTB): {package}",
            file=sys.stderr,
        )
        return 2
    if is_dir and not (package / "serving_manifest.json").is_file():
        print(
            f"[upload] missing serving_manifest.json under {package}",
            file=sys.stderr,
        )
        return 2

    token = (args.token or "").strip() or _default_token()
    if not token:
        print(
            "[upload] no HF token (set HF_TOKEN or huggingface-cli login)",
            file=sys.stderr,
        )
        return 3

    path_in_repo = (args.path_in_repo or package.name).strip().strip("/")
    api = HfApi(token=token)

    if args.create_repo:
        print(
            f"[upload] ensure repo {args.repo_id} type={args.repo_type} "
            f"private={args.private}",
            flush=True,
        )
        create_repo(
            repo_id=args.repo_id,
            repo_type=args.repo_type,
            private=bool(args.private),
            exist_ok=True,
            token=token,
        )

    staging_root = package.parent if is_file else package.parent
    readme = _ensure_readme(staging_root, args.repo_id)
    kind = "RFTB file" if is_file else "directory"
    msg = args.commit_message or (
        f"Replace with single-file RFTB {path_in_repo}"
        if is_file
        else f"Add serving package {path_in_repo}"
    )

    if args.replace_path:
        _delete_remote_path(
            api,
            repo_id=args.repo_id,
            repo_type=args.repo_type,
            path_in_repo=path_in_repo,
            token=token,
            commit_message=f"Remove previous {path_in_repo} before {kind} upload",
        )

    print(
        f"[upload] {package} ({kind}) → hf://{args.repo_id}/{path_in_repo} "
        f"(repo_type={args.repo_type})",
        flush=True,
    )
    if is_file:
        api.upload_file(
            path_or_fileobj=str(package),
            path_in_repo=path_in_repo,
            repo_id=args.repo_id,
            repo_type=args.repo_type,
            token=token,
            commit_message=msg,
        )
    else:
        api.upload_folder(
            folder_path=str(package),
            path_in_repo=path_in_repo,
            repo_id=args.repo_id,
            repo_type=args.repo_type,
            token=token,
            commit_message=msg,
            ignore_patterns=[
                "**/.git*",
                "**/__pycache__/**",
                "**/*.pyc",
                "**/.DS_Store",
            ],
        )

    if readme.is_file():
        api.upload_file(
            path_or_fileobj=str(readme),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type=args.repo_type,
            token=token,
            commit_message=f"{msg} (README)",
        )

    url = f"https://huggingface.co/{args.repo_id}/blob/main/{path_in_repo}"
    if is_dir:
        url = f"https://huggingface.co/{args.repo_id}/tree/main/{path_in_repo}"
    print(f"[upload] done: {url}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
