#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Upload LFM2.5-VL-3B serving package to Hugging Face (single-file RFTB).

Example::

  python -m lfm2_5_vl_3b.export.upload_serving_refft_hf \\
    --package .work/LFM2.5-VL-3B-w4.refft \\
    --path_in_repo LFM2.5-VL-3B-w4-1xHTP.refft \\
    --repo_id refinefuture-ai/LFM2.5-VL-3B-REFFT \\
    --replace_path --create_repo
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from lfm2_5_vl_3b.export import _upload_base as base

_DEFAULT_REPO = "refinefuture-ai/LFM2.5-VL-3B-REFFT"


def _ensure_lfm_readme(local_dir: Path, repo_id: str) -> Path:
    readme = local_dir / "README.md"
    body = f"""---
license: other
license_name: lfm1.0
tags:
  - refft
  - hexagon
  - lfm
  - lfm2.5
  - text-generation
  - rftb
base_model: LiquidAI/LFM2.5-VL-3B
---

# {repo_id.split("/")[-1]}

Hexagon HTP **serving bundles** for
[LiquidAI/LFM2.5-VL-3B](https://huggingface.co/LiquidAI/LFM2.5-VL-3B).

Each artifact ending in `.refft` is one packaging variant for
`refft-hexagon` (`cli` | `serve`). Weights follow the base model's
LFM 1.0 license.

## Layout (single-file RFTB)

```text
LFM2.5-VL-3B-w4-1xHTP.refft   # pin-all 1×HTP (magic RFTB)
```

- Container: scheme-driven RFTB (`general.scheme=hexagon.serving.v1`)
- Load: mmap BlobStore (no extract)
- Weight schedule: pin-all single-image programs (decode + prefill_C16/32/64/128)

```bash
refft-hexagon cli --model /path/to/LFM2.5-VL-3B-w4-1xHTP.refft \\
  --prompt "Who are you?" --max_new_tokens 32 --print_perf_metrics
```
"""
    readme.write_text(body, encoding="utf-8")
    return readme


def main(argv: Sequence[str] | None = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    if "--repo_id" not in args:
        args = ["--repo_id", _DEFAULT_REPO, *args]

    base._ensure_readme = _ensure_lfm_readme  # type: ignore[attr-defined]
    return int(base.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
