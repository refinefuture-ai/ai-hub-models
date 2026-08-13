# `qwen3_0_6b` VISA package

Importable Python package for this hardware tree. The user-facing flow is
[`../README.md`](../README.md).

| path | role |
|------|------|
| `config.py` | Geometry (H=2560, heads=32/8, I=9728) |
| `modeling.py` | Layout / pack / `create_model` / `generate` via `refft.hexagon.ops` |
| `cli.py` | `python -m qwen3_0_6b.cli` |
| `benches/` | Per-op microbenchmarks against `refft.hexagon.ops` |

**Rule:** modeling and benches emit only through `refft.hexagon.ops`.

```bash
python -m qwen3_0_6b.cli \
  --host 10.10.0.151 --port 5599 \
  --repo /workspace/research/tmp/Qwen3-0.6B.refft_aimet_pcq_w4w8_dynamic \
  --layers 36 --new_tokens 16 \
  --prompt "Who are you?"
```

`generate()` returns `tokens`, `ttft_ms`, `tpot_ms`, `tps`, plus the
prefill/decode breakdown. Golden `"Who are you?"`: first token `151667` (`<think>`).
