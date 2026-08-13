# SmolVLM2-500M-Video-Instruct / hexagon

Product path is on-device `refft-hexagon {cli|serve} --model` with a
**single-file RFTB**. `refft-hexagon vm` is debug only.

Board scripts are **suffixed** (no `TARGET_PLATFORM` switch):

* SM8850 / adb / v81 — `*_sm8850.sh`
* IQ-9075 / ssh / v73 — `*_iq9075.sh`

The short onboard contract is [`docs/ADDING_A_MODEL.md`](../../../../../docs/ADDING_A_MODEL.md).
The LFM2.5-2.6B worked example is
[`docs/ADAPTING_LFM2_5_2_6B.md`](../../../../../docs/ADAPTING_LFM2_5_2_6B.md).

```text
hexagon/
  pyproject.toml            uv project (package lives in build/smolvlm2)
  build/smolvlm2/           VISA modeling + export
  scripts/
    install_sm8850.sh / install_iq9075.sh
    export_sm8850.sh / export_iq9075.sh
    cli_sm8850.sh / cli_iq9075.sh
    serve_sm8850.sh / serve_iq9075.sh
    perf_sm8850.sh / perf_iq9075.sh
    debug_sm8850.sh / debug_iq9075.sh
```

## Flow

```bash
cd src/refft_ai_hub_models/models/smolvlm2/hexagon
scripts/install_sm8850.sh
scripts/export_sm8850.sh --push     # reuses .work/*.refft if present
scripts/cli_sm8850.sh --prompt "Who are you?"
scripts/perf_sm8850.sh
```

IQ-9075 (`ubuntu@10.10.0.151`):

```bash
scripts/install_iq9075.sh
scripts/export_iq9075.sh --push
scripts/cli_iq9075.sh --prompt "Who are you?"
scripts/perf_iq9075.sh
```

Official clocks are three runs (same split as qwen3-4b / LFM2.5-2.6B):

| Run | What it measures | Field |
|-----|------------------|--------|
| just-filled C=64 | prefill speed | `prompt_processing_rate` |
| just-filled C=128 | prefill speed | `prompt_processing_rate` |
| "Who are you?" max_new=12 ignore_eos | TTFT + decode TPS | `time_to_first_token_ms` / `token_generation_rate` |

Do not report a 12-token padded-to-C=14 chat prompt's `prompt_processing_rate`
as prefill speed.

## Rules

1. Do not export `REFFT_*` model knobs from shipped scripts.
2. Official TTFT / TPOT / TPS come from `refft-hexagon cli --print_perf_metrics`.
3. Modeling / export emit programs through `refft.hexagon.ops` (local `ops/`
   modules are shims; do not add new emitters there).
4. Hexagon DSP is exclusive. Ask before killing another process.

## Official numbers (2026-08-13)

Same re-exported RFTB, `refft-hexagon` 0.6.5.dev672+gbc3f6c0ac.

| Axis | SM8850 | IQ-9075 |
|------|--------|---------|
| prefill C=64 | 1578.07 tok/s | 656.3 tok/s |
| prefill C=128 | 1724.7 tok/s | 883.39 tok/s |
| TTFT (Who are you?) | 28.71 ms | 76.08 ms |
| decode TPS | 92.34 | 99.79 |
| TPOT | 10.83 ms | 10.02 ms |

Source runs: `reports/runs/20260813_011553.json` (SM8850),
`reports/runs/20260813_011623.json` (IQ-9075).

Published pack:
https://huggingface.co/refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT/blob/main/SmolVLM2-500M-Video-Instruct-w4-1xHTP.refft

## Bring-up notes

* The July 2026 packed RFTB from `refft.cpp` v2026.07.26.00 fails on current
  `refft-hexagon` with `HtpRuntime paged part verify: bad-header`. Re-export
  programs + pages with this package, then pack a new single-file RFTB.
* Native `cli` does not apply the SmolVLM chat template; `cli_*.sh` wraps
  `"Who are you?"` as `<|im_start|>User: …<end_of_utterance>\\nAssistant:`.
* Vision: `cli_*.sh --image path.ppm` (PPM/CHWF tiles).
