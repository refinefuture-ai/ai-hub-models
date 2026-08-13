# LFM2.5-2.6B / hexagon

Copied from `qwen3_4b/hexagon` and adapted for LiquidAI LFM2.5-2.6B
(hybrid short-conv + GQA). Product path is on-device
`refft-hexagon {cli|serve} --model` with a **single-file RFTB**.
`refft-hexagon vm` is debug only.

This package's product board is Snapdragon 8 Elite Gen 5 (SM8850 / v81)
over `adb`. IQ-9075 uses `scripts/debug_iq9075.sh` only.

Weight serving matches **qwen3-4b pin-all**, not 8B-A1B paging: all WH-I4
pages stay mapped, and each decode/prefill binary is one program for all
30 layers. 1.5 GiB of weights fits the FastRPC window.

```text
hexagon/
  pyproject.toml
  lfm2_5_2_6b/              VISA modeling + export
  scripts/
    install.sh              uv venv + push android-v81 runtime (sm8850)
    export.sh               pack page_*.bin + programs/*.bin → *.refft
    cli.sh                  refft-hexagon cli --model
    serve.sh                refft-hexagon serve --model
    perf.sh                 C=64/128 just-fill + Who are you? TTFT/TPS
    debug_sm8850.sh         adb vm + python -m lfm2_5_2_6b.cli
    debug_iq9075.sh         ssh vm + python -m lfm2_5_2_6b.cli
```

## Flow

Bring-up order: **quantize safetensors → debug on `refft-hexagon vm` → only then
`export.sh` (RFTB)**. Programs go into the RFTB after generate works.

```bash
cd src/refft_ai_hub_models/models/lfm2_5_2_6b/hexagon
scripts/install.sh
# 1. device VISA VM
scripts/debug_sm8850.sh vm start
# 2. host Python against QUANT_DIR safetensors
scripts/debug_sm8850.sh cli --prompt "Who are you?"
# 3. after debug generate is clean:
scripts/export.sh --push
scripts/cli.sh --prompt "Who are you?"
scripts/perf.sh
```

IQ-9075 (ssh / v73):

```bash
scripts/debug_iq9075.sh vm start
scripts/debug_iq9075.sh cli --prompt "Who are you?"
```

## Rules

1. Do not export `REFFT_*` model knobs from shipped scripts.
2. Official TTFT / TPOT / TPS come from `refft-hexagon cli --print_perf_metrics`
   (`[metrics.genie.*]`).
3. Modeling / export emit programs only through `refft.hexagon.ops`.
4. Hexagon DSP is exclusive. `cli` / `serve` / `perf` stop our `vm`;
   `debug_sm8850.sh vm start` stops our product serve. Ask before killing anyone else.

## SM8850 (2026-08-13)

Product `LFM2.5-2.6B-w4.refft` (1965 MiB) on PLK110 / v81:

Official clocks are **three runs**, same split as qwen3-4b:

| Run | What it measures | Field |
|-----|------------------|--------|
| just-filled C=64 | prefill speed | `prompt_processing_rate` |
| just-filled C=128 | prefill speed | `prompt_processing_rate` |
| "Who are you?" max_new=12 ignore_eos | TTFT + decode TPS | `time_to_first_token_ms` / `token_generation_rate` |

Do not report a 13-token padded-to-C=16 chat prompt's `prompt_processing_rate` as prefill speed.

Latest (`reports/runs/20260813_003333.json`):

| Axis | Value | Run |
|------|-------|-----|
| prefill C=64 | 143.27 tok/s | just-filled 64 |
| prefill C=128 | 149.96 tok/s | just-filled 128 |
| TTFT | 127.0 ms | Who are you? (13→C=16) |
| decode TPS | 31.82 | same, max_new=12 ignore_eos |
| TPOT | 31.4 ms | same |

Bring-up notes:

* v81 skel: f16 `VZIP MUL` returns `AEE_UNKNOWN`; short-conv muls go
  f16→f32 `vzip_f32`→f16. f16 `VZIP ADD` is fine.
* Conv history rings live on IO page 0 (8B contract), past the prefill window.
* `cli.sh` wraps `"Who are you?"` in the LFM chat template; native serving
  does not apply `chat_template.jinja` by itself.

