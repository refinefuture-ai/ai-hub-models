# Qwen3-1.7B / hexagon

1×HTP pin-all package copied from `qwen3_4b/hexagon`. Product path is
on-device `refft-hexagon {cli|serve} --model` with a **single-file RFTB**
(weights + programs). `refft-hexagon vm` is debug only.

Default board: Dragonwing IQ-9075 (`ubuntu@10.10.0.151`).

Official 1×HTP clocks (`reports/runs/20260813_045110.json`):

| Axis | Value |
|------|-------|
| prefill C=64 | 510.08 tok/s |
| prefill C=128 | 668.12 tok/s |
| TTFT | 88.79 ms |
| decode TPS | 38.46 |
| TPOT | 26.00 ms |

Published pack:
https://huggingface.co/refinefuture-ai/Qwen3-1.7B-REFFT/blob/main/Qwen3-1.7B-w4-1xHTP.refft

Thinking-model `"Who are you?"` (12-token chat wrap) starts with
`<think>` (`151667`), then `Okay, the user is asking, "Who are you?"`.
Same pack contract as LFM2.5-2.6B / Qwen3-0.6B: ufixed8 embed is
`U8-128` plus the original scale; prefill scores `resid.slice((C-1)*H*2)`
on a just-filled C=12 image. The 4B I8 amax/127 requant and
`memcpy+index_last` last-row select both emit `.` as the first token.

```text
hexagon/
  pyproject.toml              uv project (env at .venv/)
  qwen3_1_7b/                   VISA modeling + RFTB export
  scripts/                    all entry points below
  reports/logs/               cli / perf stdout
  reports/runs/               parsed genie KPIs
  perf.yaml                   published 1×HTP numbers
  quantization/               optional AIMET recipes
```

## Scripts

| Script | What it does |
|--------|----------------|
| `scripts/install.sh` | Create `hexagon/.venv`, install the pinned `refft` wheel, push `refft-hexagon` to the board |
| `scripts/export.sh` | Emit `page_*.bin` + `programs/*.bin` and pack one `*.refft` (magic `RFTB`) |
| `scripts/cli.sh` | On-device `refft-hexagon cli --model <RFTB>` |
| `scripts/serve.sh` | On-device `refft-hexagon serve --model <RFTB>` |
| `scripts/perf.sh` | Official split: prefill C=64/C=128 + Who are you? TTFT/TPS |
| `scripts/debug.sh` | VISA VM + host `python -m qwen3_1_7b.cli` (not official numbers) |
| `scripts/prefill.sh` | Per-op bring-up against the VM (also `debug.sh prefill`) |
| `scripts/make_token_ids.py` | Chat-wrap / pin exact token lengths for `--token-ids` |
| `scripts/env.sh` | Shared paths; sourced by the others, do not run it |

## End-to-end

```bash
cd src/refft_ai_hub_models/models/qwen3_1_7b/hexagon

scripts/install.sh
scripts/export.sh --push
scripts/cli.sh --prompt "Who are you?"
scripts/perf.sh
scripts/serve.sh start
```

Override the board with `SSH_HOST=ubuntu@<ip>`. Weights default to
`QUANT_DIR=/workspace/research/tmp/Qwen3-1.7B.refft_aimet_pcq_w4w8_dynamic`.

## `install.sh`

Creates `hexagon/.venv` (Python 3.10 via `uv`), editable-installs this
package plus the pinned `refft` wheel, downloads
`refft-hexagon-*-ubuntu-aarch64-v73`, and pushes `bin/` + skel to
`DEVICE_ROOT` (`/tmp/refft_hexagon_qwen3_1_7b`). Does **not** start vm or
serve.

```bash
scripts/install.sh
scripts/install.sh --gh-run 31664968368
scripts/install.sh --ssh-host ubuntu@10.10.0.151
scripts/install.sh --skip-python          # runtime only
scripts/install.sh --skip-runtime         # local venv only
scripts/install.sh --force                # recreate venv / re-download
```

## `export.sh`

Writes `.work/Qwen3-1.7B-w4.refft` (~1.6 GiB): weight pages,
`programs/decode.bin`, `programs/prefill_C{12,16,32,64,128}.bin`, embed,
norms, tokenizer. `--push` copies it to
`${DEVICE_ROOT}/Qwen3-1.7B-w4.refft`.

```bash
scripts/export.sh                         # 1×HTP pack (default)
scripts/export.sh --worlds 1 --push
scripts/export.sh --worlds 2 --push        # separate 2×HTP RFTB
scripts/export.sh --reuse-pages /path/to/page_bins   # 1× pages only
scripts/export.sh --prefill-Cs 12,16,32,64,128 --kv-tokens 1024
```

1× and 2× are **separate RFTBs**. Do not mix them. Both use **pin-all +
a single VISA image per program** (`retain=true`, `resident_window=0`,
no paged `parts`). 1× programs contain **no** device collective ops. 2×
cannot reuse 1× pages: each rank gets its own WH-I4 shard (`page_i.bin`
+ `page_i_r1.bin`) and two all-reduces per layer (after `o_proj` and
after `down`).

```bash
scripts/cli.sh --world-size 1 --prompt "Who are you?"
scripts/cli.sh --world-size 2 --prompt "Who are you?"
```

If `--reuse-pages` is unset, the script reuses `.work/pages` or pulls
cached `page_*.bin` from the board, otherwise it re-packs WH-I4 from
`QUANT_DIR`.

## `cli.sh`

One-shot generate on the board. Stops our `vm` / `serve` first (DSP is
exclusive). Needs `install.sh` + `export.sh --push`.

```bash
scripts/cli.sh
scripts/cli.sh --prompt "Who are you?" --max-new-tokens 12
scripts/cli.sh --ignore-eos --prompt "Who are you?" --max-new-tokens 12
scripts/cli.sh --token-ids 151644,872,198,... --max-new-tokens 1
scripts/cli.sh --print-perf-metrics --log reports/logs/who.log
scripts/cli.sh --ssh-host ubuntu@10.10.0.151
```

`--ignore-eos` is implemented as chat-templated `--token_ids` (this
`refft-hexagon` build has no `--ignore_eos` flag; `--token_ids` sets
`ignore_eos=true`). Extra flags after `--` go to the binary.

## `serve.sh`

HTTP OpenAI-compatible server on the board (`--port`, default 8080).

```bash
scripts/serve.sh start
scripts/serve.sh start --port 8080
scripts/serve.sh status
scripts/serve.sh logs
scripts/serve.sh restart
scripts/serve.sh stop
```

## `perf.sh`

Three separate `refft-hexagon cli --model` runs. Writes
`reports/logs/{prefill_c64,prefill_c128,who_are_you}_w{1|2}_<stamp>.log` and
`reports/runs/<stamp>.json` (also `latest.json`). Rebuild `perf.yaml`
from that JSON. 1×HTP and 2×HTP are filed as **two devices** (same
field layout as `lfm2_5_8b_a1b`, including `system_info`).

| Run | Input | Metric |
|-----|--------|--------|
| Prefill C=64 | exactly 64 `--token-ids`, `max_new=1` | `prompt_processing_rate` |
| Prefill C=128 | exactly 128 `--token-ids`, `max_new=1` | `prompt_processing_rate` |
| TTFT + TPS | `"Who are you?"`, `max_new=12`, ignore_eos | `time_to_first_token_ms`, `token_generation_rate` |

```bash
scripts/perf.sh
scripts/perf.sh --world-size 1
scripts/perf.sh --world-size 2
scripts/perf.sh --ssh-host ubuntu@10.10.0.151
```

Official numbers are `[metrics.genie.query.kpis]`. Init
(`GenieDialog_create`) is not TTFT.

## `debug.sh` / `prefill.sh`

Host Python VISA client against `refft-hexagon vm`. Not used for published
TTFT / TPS.

```bash
scripts/debug.sh vm start
scripts/debug.sh vm status
scripts/debug.sh vm logs
scripts/debug.sh cli --prompt "Who are you?" --max-new-tokens 16
scripts/debug.sh prefill
scripts/debug.sh prefill --only rmsnorm,rope --m 12
scripts/debug.sh vm stop

# same as debug.sh prefill:
scripts/prefill.sh
scripts/prefill.sh --smoke
scripts/prefill.sh --only rmsnorm,rope --m 12
```

`debug.sh vm start` stops our product serve. `cli` / `serve` / `perf`
stop our vm.

## `make_token_ids.py`

```bash
scripts/make_token_ids.py --prompt "Who are you?"
scripts/make_token_ids.py --target-length 64
scripts/make_token_ids.py --target-length 128
scripts/make_token_ids.py --tokenizer /path/to/tokenizer.json --raw
```

Chat wrap is `<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n`.
`--target-length` returns that many real tokens (no pad id) so a prefill
program of that C is just-filled.

## Environment

Sourced from `scripts/env.sh`. Common overrides:

| Variable | Default | Meaning |
|----------|---------|---------|
| `SSH_HOST` | `ubuntu@10.10.0.151` | Board |
| `QUANT_DIR` | PCQ safetensors tree | Tokenizer + weight repo |
| `DEVICE_ROOT` | `/tmp/refft_hexagon_qwen3_1_7b` | On-device runtime + model |
| `DEVICE_MODEL` | `${DEVICE_ROOT}/Qwen3-1.7B-w4.refft` | RFTB on the board |
| `SERVE_PORT` | `8080` | `serve.sh` |
| `VM_HOST` / `VM_PORT` | `10.10.0.151` / `5599` | debug vm only |
| `REFFT_GH_RUN` | `31664968368` | Wheel + runtime artifact |

Do not export `REFFT_*` model knobs from these scripts.

## Quantization (optional)

```bash
DEVICE=cuda quantization/scripts/quantize_pcq.sh
```

See [`quantization/README.md`](quantization/README.md).
