#!/usr/bin/env bash
# Build the SmolVLM2 refft-hexagon serving bundle end to end. Operator layer =
# the refft python package (refft.hexagon.ir / refft.hexagon.ops).
#   pip install -e .           # this package (pulls refft + torch)
#   ./build_bundle.sh          # quantize -> build -> export *.refft/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[smolvlm2] refft = $(python3 -c 'import refft; print(refft.__version__)')"
python3 -m smolvlm2.scripts.export_serving_refft "$@"
