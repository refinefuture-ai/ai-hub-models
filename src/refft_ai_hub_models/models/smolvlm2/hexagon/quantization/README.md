# SmolVLM2 quantization (hub)

```bash
export REFFT_QUANTIZATION_ROOT=/workspace/research/ssd/projects/refinefuture-ai/refft-quantization
DEVICE=cuda src/refft_ai_hub_models/models/smolvlm2/hexagon/quantization/scripts/quantize_pcq.sh
```

Recipes: `recipes/aimet_pcq_w4w8_smolvlm*.json`.
