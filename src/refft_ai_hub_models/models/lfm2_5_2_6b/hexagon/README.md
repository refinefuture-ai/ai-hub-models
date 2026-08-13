# LFM2.5-2.6B / hexagon

Copied from `qwen3_4b/hexagon` and adapted for LiquidAI LFM2.5-2.6B
(hybrid short-conv + GQA). Product path is on-device
`refft-hexagon {cli|serve} --model` with a **single-file RFTB**.
`refft-hexagon vm` is debug only.

Product boards are **suffixed scripts** (no BOARD switch):

* SM8850 / adb / v81 — `*_sm8850.sh`
* IQ-9075 / ssh / v73 — `*_iq9075.sh`

Weight serving matches **qwen3-4b pin-all**, not 8B-A1B paging: all WH-I4
pages stay mapped, and each decode/prefill binary is one program for all
30 layers. 1.5 GiB of weights fits the FastRPC window.

```text
hexagon/
  pyproject.toml
  lfm2_5_2_6b/              VISA modeling + export
  scripts/
    install_sm8850.sh       uv venv + push android-v81 runtime
    install_iq9075.sh       uv venv + push ubuntu-v73 runtime
    export_sm8850.sh        pack RFTB + adb push
    export_iq9075.sh        pack RFTB + ssh push
    cli_sm8850.sh / cli_iq9075.sh
    serve_sm8850.sh / serve_iq9075.sh
    perf_sm8850.sh / perf_iq9075.sh
    debug_sm8850.sh         adb vm + python -m lfm2_5_2_6b.cli
    debug_iq9075.sh         ssh vm + python -m lfm2_5_2_6b.cli
```

## Flow

Bring-up order: **quantize safetensors → debug on `refft-hexagon vm` → only then
export (RFTB)**. Programs go into the RFTB after generate works.

SM8850:

```bash
cd src/refft_ai_hub_models/models/lfm2_5_2_6b/hexagon
scripts/install_sm8850.sh
scripts/debug_sm8850.sh vm start
scripts/debug_sm8850.sh cli --prompt "Who are you?"
scripts/export_sm8850.sh --push
scripts/cli_sm8850.sh --prompt "Who are you?"
scripts/perf_sm8850.sh
```

IQ-9075 (`ubuntu@10.10.0.151`):

```bash
scripts/install_iq9075.sh
scripts/debug_iq9075.sh vm start
scripts/debug_iq9075.sh cli --prompt "Who are you?"
scripts/export_iq9075.sh --push
scripts/cli_iq9075.sh --prompt "Who are you?"
scripts/perf_iq9075.sh
```

## Rules

1. Do not export `REFFT_*` model knobs from shipped scripts.
2. Official TTFT / TPOT / TPS come from `refft-hexagon cli --print_perf_metrics`
   (`[metrics.genie.*]`).
3. Modeling / export emit programs only through `refft.hexagon.ops`.
4. Hexagon DSP is exclusive. `cli` / `serve` / `perf` stop our `vm`;
   `debug_*.sh vm start` stops our product serve. Ask before killing anyone else.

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

## IQ-9075 (2026-08-13)

Same RFTB, product `refft-hexagon` ubuntu-aarch64-v73 on `ubuntu@10.10.0.151`.
CPU already at performance 2.36 GHz. Latest (`reports/runs/20260813_005123.json`):

| Axis | Value | Run |
|------|-------|-----|
| prefill C=64 | 110.86 tok/s | just-filled 64 |
| prefill C=128 | 116.92 tok/s | just-filled 128 |
| TTFT | 206.2 ms | Who are you? (13→C=16) |
| decode TPS | 27.07 | same, max_new=12 ignore_eos |
| TPOT | 36.9 ms | same |

Bring-up notes:

* v81 skel: f16 `VZIP MUL` returns `AEE_UNKNOWN`; short-conv muls go
  f16→f32 `vzip_f32`→f16. f16 `VZIP ADD` is fine.
* Conv history rings live on IO page 0 (8B contract), past the prefill window.
* `cli.sh` wraps `"Who are you?"` in the LFM chat template; native serving
  does not apply `chat_template.jinja` by itself.

