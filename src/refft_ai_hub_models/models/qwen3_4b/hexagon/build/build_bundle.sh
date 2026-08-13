#!/usr/bin/env bash
# Build the Qwen3-4B refft-hexagon serving bundle end to end. Operator layer +
# WH-I4 weight-pack helpers = the refft python package.
#   pip install -e .           # this package (pulls refft + torch)
#   ./build_bundle.sh          # pack weights -> build program -> export *.refft/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[qwen3_4b] refft = $(python3 -c 'import refft; print(refft.__version__)')"
python3 -m qwen3_4b.scripts.export_serving_refft "$@"
