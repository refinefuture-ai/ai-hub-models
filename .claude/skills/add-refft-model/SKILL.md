---
name: add-refft-model
description: Onboard a new model into refft-ai-hub-models — create its package under src/refft_ai_hub_models/models/<id>/, adapt the install/test/benchmark scripts, write the prompt set against the bundle's prefill ladder, bring it up on a real Hexagon device, and generate perf.yaml. Use when asked to add, adapt, onboard, or port a model to refft-hexagon / ai-hub-models, to benchmark a model on a Hexagon NPU, or to measure a new device for a model that already exists here.
---

# Adding a model to refft-ai-hub-models

The full written playbook is [docs/ADDING_A_MODEL.md](../../../docs/ADDING_A_MODEL.md)
and `src/refft_ai_hub_models/models/smolvlm2/` is the reference implementation —
copy from it. This skill is the operating procedure for doing it well.

## What "done" means

A model is onboarded when someone else, on their own device, can run
`scripts/install.sh && scripts/run_tests.sh && scripts/run_perf.sh` and get the
same shape of result. Not when the files exist.

## Non-negotiables

These are what make the numbers trustworthy. Do not quietly relax them.

1. **Never export a `REFFT_*` variable.** refft's rule is that unset defaults
   are the device-calibrated optimum and every `REFFT_*` knob is A/B-only.
   Setting none of them *is* the optimal configuration. If you think an override
   improves things, that is a finding to report, not a default to ship.
2. **Reported numbers come from `[metrics.genie.*]`.** They are the
   Genie-aligned counters and therefore comparable with Qualcomm's published
   figures. Store every other `[metrics.*]` family verbatim too, per prompt, and
   let the consumer choose. Never let a model's own progress line override
   genie.
3. **`perf.yaml` is generated.** Never hand-write or hand-fix a number in it. It
   is rebuilt from `reports/runs/<device>.json`, one per device, so a new device
   appends rather than replaces.
4. **Measure before claiming.** A platform is `verified` only if it was
   measured. Otherwise its status says `package-available` or `blocked`.
5. **A failure is a result.** A device that cannot run the model gets recorded
   under `blocked_devices` with the runtime's own error and the diagnosed cause.

## Procedure

### 1. Read the bundle first

Fetch `metadata.json` from the model's Hugging Face `*.refft` package before
writing any code. It gives you the layer count, KV capacity, vision geometry,
and — most importantly — the **prefill ladder**, which decides the whole prompt
set. Also list the repo's files; `install.sh` downloads an explicit list and it
must match exactly.

### 2. Copy `smolvlm2`, then change only what is model-specific

`env.sh` (repo/package/tag/arch), `install.sh` (`ASSET_SHA256` pins,
`BUNDLE_FILES`), `bench_<id>.py` (the `[<model>]` progress-line regexes,
`SOC_TABLE`). The metrics parsing, aggregation, `best` selection, YAML emitter
and multi-device merge are generic — leave them alone.

Pin the release asset digests from `gh release view <tag> --repo
refinefuture-ai/refft.cpp --json assets`.

### 3. Write prompts against the ladder, iterating on the device

One prompt per prefill program, plus one that overflows the largest single-shot
program to exercise the multi-chunk path. Do not guess token counts — run each
candidate and read `first_token=... C=...` and `num_prompt_tokens=` from the
output.

Two traps, both of which will silently corrupt your numbers:

* **A prompt that immediately emits EOS measures no decode rate.** Check
  `num_generated_tokens > 0` for every prompt. Rewrite the phrasing; ending on a
  direct question usually fixes it.
* **A half-empty prefill program understates the prefill rate**, because padding
  is work but is not counted as prompt tokens. Pin the peak-prefill prompt to an
  exact length with `scripts/make_token_ids.py --target-length <C>` and store the
  `token_ids` in the prompt entry.

Determine the fastest C empirically. It is not always the largest program.

### 4. Bring up in order

`install.sh` → `run_cli.sh` → `run_tests.sh` → `run_perf.sh`. Each step has a
distinct failure mode; running them in order tells you where the problem is.

If `install.sh` works but `run_cli.sh` fails, the runtime or bundle is at fault,
not the harness. Escalate in this order: the error line →
`REFFT_CLI_STARTUP_TRACE=1` for the failing startup phase → `strace -e
trace=openat` for the last file touched → `gdb -batch -ex 'catch throw' -ex run
-ex bt` for a backtrace. Only write a `KNOWN_FAILURES` entry once you have an
actual root cause; an entry there is a claim, not a guess.

### 5. Record what you found

`info.yaml` is hand-written (identity, geometry, per-platform `status`).
`perf.yaml` generates itself. The model `README.md` and `perf.yaml`'s
`known_issues` carry the bring-up findings: a teardown crash, a pathologically
slow prefill program, a platform that cannot load the bundle. These findings are
the most valuable output of a bring-up and the first thing lost if nobody writes
them down.

Finally, add the model to the table in the root `README.md`.

## Device etiquette

Hexagon DSP access is exclusive. If the runtime reports `dsp_iface_open failed`,
another process is holding it — check `ps -A | grep -Ei 'refft|visa'`. **Ask
before killing it**; it may be someone else's running work.

## Adding a device to an existing model

Just measure it: `scripts/install.sh` (with `--target linux --ssh-host ...` for
an arm64 board) then `scripts/run_perf.sh`. The sweep writes a new
`reports/runs/<device>.json` and `perf.yaml` is rebuilt from all of them, so the
existing device's numbers are preserved. Add the SoC to `SOC_TABLE` first so the
device is keyed by its marketing name.
