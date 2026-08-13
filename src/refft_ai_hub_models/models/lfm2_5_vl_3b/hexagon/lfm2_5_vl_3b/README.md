# `lfm2_5_vl_3b` VISA package

Importable Python package for this hardware tree. The user-facing flow is
[`../README.md`](../README.md).

| path | role |
|------|------|
| `config.py` | Geometry (H=2560, heads=32/8, I=9728) |
| `modeling.py` | Layout / pack / `create_model` / `generate` via `refft.hexagon.ops` |
| `cli.py` | `python -m lfm2_5_vl_3b.cli` |
| `benches/` | Per-op microbenchmarks against `refft.hexagon.ops` |

**Rule:** modeling and benches emit only through `refft.hexagon.ops`.

```bash
python -m lfm2_5_vl_3b.cli \
  --host 10.10.0.151 --port 5599 \
  --repo /workspace/research/tmp/lfm2_5_vl_3b_instruct_2507_w4a16_pcq_safetensors \
  --layers 36 --new_tokens 16 \
  --prompt "Who are you?"
```

`generate()` returns `tokens`, `ttft_ms`, `tpot_ms`, `tps`, plus the
prefill/decode breakdown. Golden `"Who are you?"`: first token `40`.
