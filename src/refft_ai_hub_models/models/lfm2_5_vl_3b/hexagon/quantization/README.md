# LFM2.5-VL-3B quantization (hub)

Tool: `REFFT_QUANTIZATION_ROOT` → standalone **refft-quantization**.

The HF checkpoint is a VLM (`model.language_model.*` + SigLIP2). The
text-first pack remaps the language backbone to 2.6B key names, then
runs the same weight-only W4/W8 PCQ recipe. Do not point the quantizer
at the raw VL directory — it would try to load the vision tower.

```bash
# CPU, OMP=2. Never e2e-KL (reloads full FP and can freeze the host).
src/refft_ai_hub_models/models/lfm2_5_vl_3b/hexagon/quantization/scripts/quantize_pcq.sh
```

W4-PCQ is the default for linears (attn, dense FFN, conv pointwise).
Embed / first+last layer are W8; norms and the depthwise short-conv kernel
stay dense. Recipe: `recipes/aimet_genailab_lfm2_5_vl_3b_dynamic_pcq_w4w8.json`.
