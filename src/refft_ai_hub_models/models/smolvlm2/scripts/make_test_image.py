#!/usr/bin/env python3
"""Generate the P6 PPM tile consumed by the SmolVLM2 vision prompts.

The refft-hexagon CLI takes native image formats only (P6 PPM or CHWF); PNG and
JPEG must be converted offline. This script produces a 512x512 P6 PPM, which is
exactly one SmolVLM2 vision tile (image_size=512, patch=16 -> 1024 patches ->
64 tokens after pixel-shuffle).

Two modes:

  * default: a deterministic synthetic tile (grey field, centred orange square)
    so a clean machine needs no image library and no network to run the tests.
  * ``--from-image``: convert any Pillow-readable file (letterboxed to 512x512).

Usage::

    python3 make_test_image.py --out vision_test_512.ppm
    python3 make_test_image.py --from-image ../samples/cat_sketch.png --out cat.ppm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SIZE = 512

# Matches the refft device smoke reference tile.
BACKGROUND = (0x78, 0x78, 0x78)
FOREGROUND = (0xC8, 0x50, 0x28)
SQUARE_INSET = 97  # square spans [97, 402] on both axes


def write_ppm(path: Path, width: int, height: int, pixels: bytes) -> None:
    expected = width * height * 3
    if len(pixels) != expected:
        raise ValueError(f"pixel buffer is {len(pixels)} bytes, expected {expected}")
    with path.open("wb") as fh:
        fh.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        fh.write(pixels)


def synth_tile() -> bytes:
    """Grey field with a centred orange square and a 2 px anti-aliased edge."""
    lo, hi = SQUARE_INSET, SIZE - SQUARE_INSET - 1
    row_bg = bytes(BACKGROUND) * SIZE
    buf = bytearray()
    for y in range(SIZE):
        if y < lo - 1 or y > hi + 1:
            buf += row_bg
            continue
        row = bytearray()
        for x in range(SIZE):
            if lo <= x <= hi and lo <= y <= hi:
                row += bytes(FOREGROUND)
            elif lo - 1 <= x <= hi + 1 and lo - 1 <= y <= hi + 1:
                # one-pixel blend so the edge is not a hard aliasing step
                row += bytes((b + f) // 2 for b, f in zip(BACKGROUND, FOREGROUND))
            else:
                row += bytes(BACKGROUND)
        buf += row
    return bytes(buf)


def convert_tile(src: Path) -> bytes:
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        raise SystemExit(
            "--from-image needs Pillow (pip install pillow); "
            "omit it to generate the synthetic tile instead"
        )
    img = Image.open(src).convert("RGB")
    canvas = Image.new("RGB", (SIZE, SIZE), BACKGROUND)
    img.thumbnail((SIZE, SIZE), Image.LANCZOS)
    canvas.paste(img, ((SIZE - img.width) // 2, (SIZE - img.height) // 2))
    return canvas.tobytes()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path, help="output .ppm path")
    ap.add_argument("--from-image", type=Path, help="source image to convert (needs Pillow)")
    args = ap.parse_args(argv)

    pixels = convert_tile(args.from_image) if args.from_image else synth_tile()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_ppm(args.out, SIZE, SIZE, pixels)
    print(f"wrote {args.out} ({SIZE}x{SIZE} P6, {args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
