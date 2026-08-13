# Qwen3-1.7B quantization (hub)

Weight-only AIMET-style W4/W8 PCQ. Do **not** pass `--sensitivity_metric e2e_kl`.

```bash
DEVICE=cuda src/refft_ai_hub_models/models/qwen3_1_7b/hexagon/quantization/scripts/quantize_pcq.sh
```

Writes `/workspace/research/tmp/Qwen3-1.7B.refft_aimet_pcq_w4w8_dynamic`.
Requires `REFFT_QUANTIZATION_ROOT` (auto-resolved on this workstation).
