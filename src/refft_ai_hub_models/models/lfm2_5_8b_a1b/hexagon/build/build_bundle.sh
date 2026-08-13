#!/usr/bin/env bash
# Build the LFM2.5-8B-A1B refft-hexagon serving bundle end to end. Shared
# operators = the refft python package (refft.hexagon.ir / refft.hexagon.ops);
# LFM-only MoE + short-conv are in this package.
#   pip install -e .           # this package (pulls refft + torch)
#   ./build_bundle.sh          # pack weights -> build program -> export *.refft/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[lfm2_5_8b_a1b] refft = $(python3 -c 'import refft; print(refft.__version__)')"
python3 -m lfm2_5_8b_a1b.scripts.export_serving_refft "$@"
