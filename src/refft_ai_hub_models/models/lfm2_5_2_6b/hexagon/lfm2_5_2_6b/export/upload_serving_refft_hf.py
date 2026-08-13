#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Upload Qwen3 serving package to Hugging Face (single-file RFTB preferred).

Reuses the SmolVLM uploader for file/dir transport + ``--replace_path``,
but writes a Qwen3-specific repo README.

Example::

  python -m lfm2_5_2_6b.export.upload_serving_refft_hf \\
    --package .tmp/Qwen3-4B-Instruct-2507.refft \\
    --path_in_repo Qwen3-4B-Instruct-2507.refft \\
    --repo_id refinefuture-ai/Qwen3-4B-Instruct-2507-REFFT \\
    --replace_path --create_repo
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from lfm2_5_2_6b.export import _upload_base as base

_DEFAULT_REPO = "refinefuture-ai/Qwen3-4B-Instruct-2507-REFFT"


def _ensure_qwen3_readme(local_dir: Path, repo_id: str) -> Path:
    """Write a Qwen3 card into staging (overwrites SmolVLM default text)."""
    readme = local_dir / "README.md"
    body = f"""---
license: apache-2.0
tags:
  - refft
  - hexagon
  - qwen3
  - text-generation
  - rftb
---

# {repo_id.split("/")[-1]}

Hexagon HTP **serving bundles** for
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

Each artifact ending in `.refft` is one packaging variant for
`refft-hexagon` (`cli` | `serve`).

## Preferred layout (single-file RFTB)

```text
Qwen3-4B-Instruct-2507.refft   # one RFTB file (magic RFTB)
```

- Container: scheme-driven RFTB (`general.scheme=hexagon.serving.v1`)
- Load: mmap BlobStore (no extract)
- Runtime: generic Visa LM path (`host_ops.embed.placement=host_only`,
  multi weight-page pin-all)

```bash
# Device smoke (IQ-9075 / ubuntu-arm64-v73)
PUSH=1 PUSH_MODEL=1 \\
  MODEL_LOCAL=./Qwen3-4B-Instruct-2507.refft \\
  PROMPT='Who are you?' NEW_TOKENS=32 \\
  tasks/refft-hexagon/ubuntu-arm64-v73/run_qwen3_on_151.sh
```

Or after the file is already on device:

```bash
refft-hexagon cli --model /path/to/Qwen3-4B-Instruct-2507.refft \\
  --backend hexagon --prompt "Who are you?" --max_new_tokens 32
```

See: `docs/guides/refft_serving_bundle_rftb.md`,
`docs/guides/refft_generic_execution_contract.md`,
`docs/guides/refft_serving_pack_test_upload.md`.
"""
    readme.write_text(body, encoding="utf-8")
    return readme


def main(argv: Sequence[str] | None = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    if "--repo_id" not in args:
        args = ["--repo_id", _DEFAULT_REPO, *args]

    # Monkey-patch README writer so base.main stages a Qwen3 card.
    base._ensure_readme = _ensure_qwen3_readme  # type: ignore[attr-defined]
    return int(base.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
