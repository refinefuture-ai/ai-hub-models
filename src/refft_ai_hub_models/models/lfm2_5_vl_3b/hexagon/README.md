# LFM2.5-VL-3B / hexagon

Copied from `lfm2_5_2_6b/hexagon`. Language backbone is the same hybrid
short-conv + GQA stack; HF keys live under `model.language_model.*` and
`rope_theta` is `1e6` (2.6B is `1e7`). This pack is **text-first**:
SigLIP2 + projector are not exported yet.

Product path is on-device `refft-hexagon {cli|serve} --model` with a
**single-file RFTB**. `refft-hexagon vm` is debug only.

Product boards are **suffixed scripts** (no BOARD switch):

* SM8850 / adb / v81 — `*_sm8850.sh`
* IQ-9075 / ssh / v73 — `*_iq9075.sh`

Weight serving matches **qwen3-4b pin-all**, not 8B-A1B paging: all WH-I4
pages stay mapped, and each decode/prefill binary is one program for all
30 layers. 1.5 GiB of weights fits the FastRPC window.

```text
hexagon/
  pyproject.toml
  lfm2_5_vl_3b/              VISA modeling + export
  scripts/
    install_sm8850.sh       uv venv + push android-v81 runtime
    install_iq9075.sh       uv venv + push ubuntu-v73 runtime
    export_sm8850.sh        pack RFTB + adb push
    export_iq9075.sh        pack RFTB + ssh push
    cli_sm8850.sh / cli_iq9075.sh
    serve_sm8850.sh / serve_iq9075.sh
    perf_sm8850.sh / perf_iq9075.sh
    debug_sm8850.sh         adb vm + python -m lfm2_5_vl_3b.cli
    debug_iq9075.sh         ssh vm + python -m lfm2_5_vl_3b.cli
```

## Flow

Bring-up order: **quantize safetensors → debug on `refft-hexagon vm` → only then
export (RFTB)**. Programs go into the RFTB after generate works.

SM8850:

```bash
cd src/refft_ai_hub_models/models/lfm2_5_vl_3b/hexagon
scripts/install_sm8850.sh
scripts/debug_sm8850.sh vm start
scripts/debug_sm8850.sh cli --prompt "Who are you?"
scripts/debug_sm8850.sh cli --image samples/stripes_rgb.ppm \
  --prompt "What colors are in this image?"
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

## SM8850 / v81 (2026-08-13)

Runtime `0.6.5.dev691+gdf361427b` (run
[31700766343](https://github.com/refinefuture-ai/refft/actions/runs/31700766343)).
Debug generate on `refft-hexagon vm` printed
`I'm LFM2.5-VL-3B, a vision-language` (first token 49). Official product
`cli --print_perf_metrics` used the **directory bundle** — single-file
RFTB hits [refft#26](https://github.com/refinefuture-ai/refft/issues/26)
(`byte_level_tokenizer requires tokenizer_config.json`; same regression
on the already-shipped 2.6B RFTB).

Latest (`reports/runs/20260813_062325.json`):

| Run | What it measures | Field |
|-----|------------------|--------|
| just-filled C=64 | prefill speed | `prompt_processing_rate` |
| just-filled C=128 | prefill speed | `prompt_processing_rate` |
| "Who are you?" max_new=12 ignore_eos | TTFT + decode TPS | `time_to_first_token_ms` / `token_generation_rate` |

Do not report a 13-token padded-to-C=16 chat prompt's `prompt_processing_rate` as prefill speed.

| Axis | Value | Run |
|------|-------|-----|
| prefill C=64 | 152.64 tok/s | just-filled 64 |
| prefill C=128 | 159.03 tok/s | just-filled 128 |
| TTFT | 116.89 ms | Who are you? (13→C=16, first=49) |
| decode TPS | 33.44 | same, max_new=12 ignore_eos |
| TPOT | 29.9 ms | same |

Text-first pack plus **host** SigLIP2+projector inject (`--image`). DSP
ViT is blocked on [refft#27](https://github.com/refinefuture-ai/refft/issues/27)
(SigLIP2 `hd=72`, flash/fused SDPA need `hd % 64 == 0`).

```bash
scripts/debug_sm8850.sh vm start
scripts/debug_sm8850.sh cli --image samples/stripes_rgb.ppm \
  --prompt "What colors are in this image?"
```

## IQ-9075

Not measured yet. Same RFTB, ubuntu-aarch64-v73.

Bring-up notes:

* v81 skel: f16 `VZIP MUL` returns `AEE_UNKNOWN`; short-conv muls go
  f16→f32 `vzip_f32`→f16. f16 `VZIP ADD` is fine.
* Conv history rings live on IO page 0 (8B contract), past the prefill window.
* `cli.sh` wraps `"Who are you?"` in the LFM chat template; native serving
  does not apply `chat_template.jinja` by itself.

