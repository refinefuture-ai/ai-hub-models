# Adding a model

How to onboard a new model into `refft-ai-hub-models`, end to end, so that it
ends up with a generated `perf.yaml` that anyone can reproduce on their own
device.

`smolvlm2` is the reference implementation. Copy from it; it exists to be
copied.

Throughout, `<id>` is the new model's directory name (lowercase, underscores:
`qwen3_4b`, `smolvlm2`).

---

## 0. Before you start: what you need

| Thing | Why | How to check |
|-------|-----|--------------|
| A **Hexagon serving bundle** for the model | The runtime loads `serving_manifest.json` + `metadata.json` + `page_*.bin` + `programs/*.bin`. Without one there is nothing to run. | The bundle's `serving_manifest.json` has `"format": "refft.hexagon.serving.v1"` |
| A **published location** for it | `install.sh` must be able to download it on a clean machine | Usually a Hugging Face repo, e.g. `refinefuture-ai/<Model>-REFFT` holding a `<Model>-<variant>.refft/` directory |
| A **device** | Nothing is published without being measured | `adb devices`, or ssh to an arm64 board |
| The **runtime release** to pin | Reproducibility | <https://github.com/refinefuture-ai/refft.cpp/releases> |

If the runtime's `cli --list_models` does not mention the model, that is fine:
the serving-bundle path is separate from the built-in model registry. What
matters is whether the binary contains the model's serving factory
(`strings bin/refft-hexagon | grep -i <model>`).

---

## 1. Learn the bundle before writing anything

Almost every model-specific value in the package comes from the bundle's
`metadata.json`. Download it first and read it:

```bash
curl -fsSL "https://huggingface.co/<repo>/resolve/main/<pkg>.refft/metadata.json" \
  | python3 -m json.tool | head -60
```

Write down:

* `layers`, `hidden`, `heads` / `kv_heads`, `head_dim`, `vocab`, `rope_theta`
* `kv_tokens` / `kv_capacity` — the context length
* `programs` — **the prefill ladder**. This determines your prompt set.
* `vision.*` if the model is multimodal: `image_size`, `patch_size`,
  `vision_tokens_after_shuffle`, `chunk_tokens`

Then list the bundle's files — `install.sh` downloads an explicit list, so it
must match:

```bash
curl -fsSL "https://huggingface.co/api/models/<repo>" \
  | python3 -c "import json,sys; [print(s['rfilename']) for s in json.load(sys.stdin)['siblings']]"
```

---

## 2. Create the directory from the reference model

```bash
cd src/refft_ai_hub_models/models
mkdir -p <id>
cp -r smolvlm2/scripts <id>/scripts
mkdir -p <id>/prompts <id>/samples
```

Rename the two model-specific Python files and their references:

```bash
cd <id>/scripts
git mv bench_smolvlm2.py bench_<id>.py
git mv test_smolvlm2.py  test_<id>.py
sed -i 's/bench_smolvlm2/bench_<id>/g; s/test_smolvlm2/test_<id>/g' *.py *.sh
```

---

## 3. Adjust the scripts

Most of the harness is runtime-generic and needs no change. These are the parts
that are model-specific.

### `scripts/env.sh`

* `HF_REPO_ID`, `MODEL_VARIANT`, `MODEL_PKG` — where the bundle comes from.
* `REFFT_TAG` — the runtime release to pin.
* `HEXAGON_VERSION` per target — check which arch variants the release actually
  ships; they differ per platform.
* `DEVICE_ASSET_DIR` — rename `refft-smolvlm2-assets` to something for `<id>`.

Leave the "run knobs" block alone. Those defaults are the production
configuration and the comment explaining why is the point.

### `scripts/install.sh`

* `ASSET_SHA256` — pin the digests of the release assets you support:

  ```bash
  gh release view <tag> --repo refinefuture-ai/refft.cpp --json assets \
    | python3 -c "import json,sys; [print(a['digest'], a['name']) for a in json.load(sys.stdin)['assets']]"
  ```

* `BUNDLE_FILES` — the exact file list from step 1. Getting this wrong is the
  most common failure: a missing `programs/*.bin` shows up much later as a
  prefill length that silently falls back to another program.

### `scripts/bench_<id>.py`

* `RE_FIRST_TOKEN`, `RE_GENERATE`, `RE_LOADBUNDLE`, `RE_VISION` — these match the
  runtime's `[<model>]` progress lines. The prefix and the field list are
  per-model. Run one prompt by hand first and write the regexes against the
  actual output:

  ```bash
  scripts/run_cli.sh --prompt "Hello" | tee /tmp/one.log
  ```

* `SOC_TABLE` — add the SoC you are measuring on, so the device key is a
  marketing name rather than a part number.
* `KNOWN_FAILURES` — only after you have actually debugged a failure. An entry
  here is a claim about root cause; do not guess.
* The `[metrics.*]` parsing, aggregation, `best` selection, YAML emission and
  multi-device merge are generic. Leave them.

Keep `parse_log` sourcing its **reported** values from `[metrics.genie.*]` and
the model's own progress line under `runtime_internal`. See rule 3 in the root
[README](../README.md).

### `scripts/test_<id>.py`

* `bundle_load` — assert the geometry from step 1 (layer count, KV capacity,
  program count).
* `prefill_sentinel_first_token` — run the short chat prompt under greedy
  sampling and record the first token id it produces. This is the cheapest
  numeric-quality regression check you get; a change here means the prefill math
  changed.
* Gates — set the floor **below** what you measure, with margin, and say where
  the number came from. A gate nobody can explain gets deleted the first time it
  fails.

---

## 4. Write the prompts

`prompts/text_prompts.json`, and `prompts/vision_prompts.json` if the model
takes images.

**One prompt per prefill program**, plus one that exceeds the largest
single-shot program so the multi-chunk ladder is exercised. The CLI left-pads a
prompt up to the next available program, so prompt length decides which program
runs.

Iterate against the device — do not guess token counts:

```bash
scripts/run_cli.sh --prompt "..." | grep -E "first_token=|num_prompt_tokens="
```

Two things to watch for:

* **A prompt that immediately emits EOS measures no decode rate.** Small
  quantized models do this on some phrasings. If `num_generated_tokens=0`,
  rewrite the prompt; ending on a direct question usually fixes it.
* **The peak-prefill prompt should fill its program exactly.** Padding is
  counted as prefill work but not as prompt tokens, so a half-empty program
  understates the rate. Pin it with token ids:

  ```bash
  python3 scripts/make_token_ids.py --bundle .work/<pkg>.refft \
    --prompt "..." --target-length 64
  ```

  Put the resulting array in the prompt entry's `token_ids`; the harness then
  passes `--prompt_token_ids`, bypassing the tokenizer and the chat template.

Find which C is fastest empirically — it is not always the largest program.

---

## 5. Bring it up on a device

In order, because each step's failure mode is distinct:

```bash
scripts/install.sh                       # download, verify, push, `version`
scripts/run_cli.sh --prompt "Hello"      # does the bundle load and generate?
scripts/run_tests.sh                     # geometry, programs, sentinel, gates
scripts/run_perf.sh                      # writes reports/runs/<device>.json + perf.yaml
```

If `install.sh` succeeds but `run_cli.sh` fails, the problem is the bundle or
the runtime, not the harness. Useful next steps, in increasing cost: check the
runtime's error line, run with `REFFT_CLI_STARTUP_TRACE=1` to see which startup
phase throws, `strace -e trace=openat` to see the last file touched, and `gdb
-batch -ex 'catch throw' -ex run -ex bt` for a backtrace. All four were needed
to diagnose the v73 failure recorded in `smolvlm2/perf.yaml`.

---

## 6. Write `spec.yaml` and per-hardware `info.yaml`

### `spec.yaml` (model root) — introduction only

Hardware-agnostic model card. Mirror the field set in `smolvlm2/spec.yaml`:

* Identity: `name`, `id`, `headline`, `description`, `use_case`, `tags`,
  `applicable_scenarios`, `form_factors`
* `architecture` — geometry from step 1 (params, heads, vocab, context)
* License and paper links
* `hardwares` — list of packages under this model (`hexagon/`, `cuda/`, …)

Do **not** put runtimes, chipsets, or measured platforms in `spec.yaml`.

### `<hardware>/info.yaml` — hardware card

One file per compute backend (`hexagon/info.yaml`, `cuda/info.yaml`, …):

* `hardware` / `runtime` (`refft-hexagon` | `refft-cuda` | `refft-mlx` | `refft-amd`)
* `supported_platforms` — one entry per release package, each with a `status`:
  `verified` (measured, has a `perf.yaml` entry), `package-available` (should
  work, not measured — say so), `blocked` (tested, does not work — say why)
* `supported_chipsets` / `blocked_chipsets`
* `runtime` / `model_package` — the pinned release and bundle for this backend

Do not claim a platform is supported because it plausibly should be. Either it
was measured, or its status says it was not.

---

## 7. `perf.yaml` generates itself (under the hardware dir)

`cd hexagon && scripts/run_perf.sh` writes
`<hardware>/perf.yaml`. Never edit it by hand. The directory name **is** the
hardware — do not add a `hardware:` field inside the file.

* One device per sweep, recorded as `<hardware>/reports/runs/<device>.json`;
  `perf.yaml` is rebuilt from all of them, so a second device appends.
* Layout-only changes: `python3 <hardware>/scripts/bench_<id>.py --rebuild`
* A sweep where every prompt fails records the device as `blocked` with the
  runtime's error. A sweep where only *some* prompts fail writes nothing, so a
  partial run cannot overwrite a good record.

---

## 8. Write the model README

`README.md` in the model directory, covering: what the model is, requirements,
install, running a prompt, tests, benchmark, what `perf.yaml` contains, the
frozen configuration and why, platform support, known issues, license.

**Record known issues.** If the runtime segfaults on exit, if one prefill
program is four times slower than its neighbours, if a platform cannot load the
bundle — write it down, in the README and in `perf.yaml`'s `known_issues`. These
are the most valuable output of a bring-up, and they are the first thing lost if
nobody writes them down.

---

## Checklist

- [ ] Bundle geometry read from `metadata.json`; prefill ladder written down
- [ ] `env.sh`: repo, package, release tag, arch per target
- [ ] `install.sh`: asset digests pinned, `BUNDLE_FILES` matches the repo
- [ ] `bench_<id>.py`: progress-line regexes match real output; SoC in `SOC_TABLE`
- [ ] Prompts: one per prefill program, one multi-chunk, peak-prefill pinned by token ids
- [ ] Every prompt generates a non-empty completion
- [ ] `test_<id>.py`: geometry assertions, first-token sentinel, explainable gates
- [ ] Under `<hardware>/scripts/`: `install.sh` → `run_cli.sh` → `run_tests.sh` → `run_perf.sh` all pass on a clean device
- [ ] `spec.yaml` written (model intro only)
- [ ] `<hardware>/info.yaml` written; every platform's `status` reflects what was done
- [ ] `<hardware>/perf.yaml` generated under that hardware dir, not edited
- [ ] Known issues recorded in the README and in `<hardware>/perf.yaml`
- [ ] Model added to the table in the root [README](../README.md)
