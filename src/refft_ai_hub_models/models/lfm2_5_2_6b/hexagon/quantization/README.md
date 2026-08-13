# LFM2.5-2.6B quantization (hub)

Tool: `REFFT_QUANTIZATION_ROOT` → standalone **refft-quantization**.

```bash
DEVICE=cuda src/refft_ai_hub_models/models/lfm2_5_2_6b/hexagon/quantization/scripts/quantize_pcq.sh
```

W4-PCQ is the default for linears (attn, dense FFN, conv pointwise).
Embed / first+last layer are W8; norms and the depthwise short-conv kernel
stay dense. Recipe: `recipes/aimet_genailab_lfm2_5_2_6b_dynamic_pcq_w4w8.json`.

Do **not** enable e2e-KL sensitivity promote on this box — it reloads the
full FP model on CPU and can swap the host to a halt. The script caps
`OMP_NUM_THREADS` and `ulimit -v`.
