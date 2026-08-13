#!/usr/bin/env bash
# Build the GLM-4.6V refft-hexagon serving bundle end to end, using the refft
# python package for the operator layer (refft.hexagon.ir / refft.hexagon.ops).
#
#   pip install -e .            # this package (pulls refft + torch)
#   scripts/build_bundle.sh     # quantize -> build -> export .refft bundle
#
# Stages (each is a standalone script in this dir):
#   1) quantize_glm46v_w4da16.sh   w4a16 per-channel quant of the HF weights
#   2) export_serving_refft.py     emit VISA programs + pack pages -> *.refft/
#      (export_native_bundle.py for the native/legacy bundle)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[build_bundle] refft = $(python3 -c 'import refft; print(refft.__version__)')"
echo "[build_bundle] 1/2 quantize"; bash "${HERE}/quantize_glm46v_w4da16.sh" "$@"
echo "[build_bundle] 2/2 export serving bundle"; python3 "${HERE}/export_serving_refft.py" "$@"
echo "[build_bundle] OK — bundle under this model's .work/ (see export_serving_refft.py)"
