# refft-ai-hub-models

Per-model packages for running models on Qualcomm Hexagon NPUs through the
[`refft-hexagon`](https://github.com/refinefuture-ai/refft.cpp) runtime.

Each model directory is **self-contained and reproducible**: on a clean machine
with a device attached, its `scripts/install.sh` downloads the pinned runtime
release and the model's serving bundle, and its `scripts/run_perf.sh`
regenerates that model's `perf.yaml` from real measurements. Nothing in this
repository is hand-written performance data.

## Layout

```text
src/refft_ai_hub_models/models/<model_id>/
  README.md            what the model is, how to install / test / benchmark it
  info.yaml            model card: geometry, quantization, supported platforms
  perf.yaml            generated: measured performance + the frozen config
  prompts/*.json       the prompts the tests and the benchmark run
  samples/             any binary test asset (image tiles, ...)
  scripts/             install / run / test / benchmark
  reports/             generated: per-device runs, raw device logs, test report
```

## Models

| Model | Id | Status |
|-------|----|--------|
| [SmolVLM2-500M-Video-Instruct](src/refft_ai_hub_models/models/smolvlm2/) | `smolvlm2` | Measured on Snapdragon 8 Elite Gen 5 (SM8850) |

## Quick start

```bash
cd src/refft_ai_hub_models/models/smolvlm2
scripts/install.sh          # download runtime + bundle, push to device
scripts/run_cli.sh --prompt "Hello, who are you?"
scripts/run_tests.sh        # functional tests and throughput gates
scripts/run_perf.sh         # regenerates perf.yaml
```

Targeting an arm64 Linux board instead of an Android phone:

```bash
scripts/install.sh --target linux --ssh-host ubuntu@10.0.0.5
TARGET_PLATFORM=linux SSH_HOST=ubuntu@10.0.0.5 scripts/run_perf.sh
```

## Rules every model package follows

These are not style preferences; they are what makes the numbers in this
repository trustworthy and comparable.

1. **The measured configuration is the refft production configuration.** No
   `REFFT_*` environment variable is ever exported. refft's rule
   (`PRODUCTION_DEFAULTS.md`) is that the in-code defaults are the
   device-calibrated optimum and every `REFFT_*` knob is A/B-only, so setting
   none of them *is* the optimal schedule. The sampler stays at the binary
   default (`greedy`) so runs are deterministic and comparable across devices.
2. **The frozen configuration is written into `perf.yaml`.** A published number
   that cannot be tied back to how it was produced is not useful.
3. **Reported values come from the runtime's own `[metrics.genie.*]` lines.**
   These are the Genie-aligned counters, so `tokens_per_second`
   (`token_generation_rate`) and `time_to_first_token_milliseconds` are directly
   comparable with Qualcomm Genie / AI Hub published figures. Every other
   `[metrics.*]` family the runtime prints is also stored verbatim, per prompt,
   so a consumer can read whichever family it trusts.
4. **`perf.yaml` is generated, never hand-edited.** It is rebuilt from
   `reports/runs/<device>.json`, one file per device, so measuring a second
   board appends to the record instead of replacing it.
5. **A platform that does not work is a result.** A device whose sweep fails
   outright is recorded under `blocked_devices` with the runtime's own error and
   the diagnosed cause, not omitted.

## Adding a model

See **[docs/ADDING_A_MODEL.md](docs/ADDING_A_MODEL.md)** for the full playbook,
or run the `add-refft-model` skill in Claude Code, which walks the same steps.
