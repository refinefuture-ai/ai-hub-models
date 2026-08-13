#!/usr/bin/env python3
"""Stream-copy LFM2.5-VL-3B language tensors onto LFM2.5-2.6B key names.

HF VL stores the backbone as ``model.language_model.*``. The 2.6B
quantizer and VISA pack expect ``model.*``. This writes a new
safetensors without loading tensors into RAM.

Does not copy SigLIP2 / projector. rope_theta in the emitted config is
the VL value (1e6), not 2.6B's 1e7.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

_VL_LM = "model.language_model."
_BARE = "model."


def _read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        meta = json.loads(fh.read(n))
        return meta, 8 + n


def extract(src_dir: Path, dst_dir: Path) -> None:
    src_st = src_dir / "model.safetensors"
    if not src_st.is_file():
        raise SystemExit(f"missing {src_st}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    meta, data0 = _read_header(src_st)

    tensors: list[tuple[str, dict, str]] = []
    for old, info in meta.items():
        if old == "__metadata__":
            continue
        if not old.startswith(_VL_LM):
            continue
        tensors.append((_BARE + old[len(_VL_LM) :], info, old))
    if not tensors:
        raise SystemExit(f"no {_VL_LM}* tensors in {src_st}")

    new_meta: dict = {}
    if "__metadata__" in meta:
        new_meta["__metadata__"] = meta["__metadata__"]
    offset = 0
    layout: list[tuple[str, dict, int, int]] = []
    for new_name, info, _old in tensors:
        o0, o1 = info["data_offsets"]
        size = int(o1) - int(o0)
        pad = (8 - (offset % 8)) % 8
        offset += pad
        entry = dict(info)
        entry["data_offsets"] = [offset, offset + size]
        new_meta[new_name] = entry
        layout.append((new_name, info, pad, size))
        offset += size

    header = json.dumps(new_meta, separators=(",", ":")).encode("utf-8")
    header += b" " * ((8 - (len(header) % 8)) % 8)
    dst_st = dst_dir / "model.safetensors"
    with src_st.open("rb") as fin, dst_st.open("wb") as fout:
        fout.write(struct.pack("<Q", len(header)))
        fout.write(header)
        for _name, info, pad, size in layout:
            if pad:
                fout.write(b"\x00" * pad)
            o0 = int(info["data_offsets"][0])
            fin.seek(data0 + o0)
            left = size
            while left:
                chunk = fin.read(min(left, 8 * 1024 * 1024))
                if not chunk:
                    raise SystemExit(f"short read copying {_name}")
                fout.write(chunk)
                left -= len(chunk)

    # 2.6B-shaped config so refft-quantize loads Lfm2ForCausalLM, not the VLM.
    src_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    text = dict(src_cfg.get("text_config") or {})
    text["architectures"] = ["Lfm2ForCausalLM"]
    text["model_type"] = "lfm2"
    text["tie_word_embeddings"] = True
    rope = text.get("rope_parameters") or {}
    rope["rope_theta"] = float(rope.get("rope_theta", 1.0e6))
    text["rope_parameters"] = rope
    (dst_dir / "config.json").write_text(
        json.dumps(text, indent=2) + "\n", encoding="utf-8"
    )

    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "LICENSE",
        "README.md",
    ):
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, dst_dir / name)
    print(f"wrote {len(tensors)} LM tensors → {dst_st} ({dst_st.stat().st_size} B)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        type=Path,
        default=Path(
            "/workspace/research/projects/refinefuture-ai/models/LiquidAI/LFM2.5-VL-3B"
        ),
    )
    ap.add_argument(
        "--dst",
        type=Path,
        default=Path("/workspace/research/tmp/LFM2.5-VL-3B.lm_remapped"),
    )
    args = ap.parse_args()
    extract(args.src, args.dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
