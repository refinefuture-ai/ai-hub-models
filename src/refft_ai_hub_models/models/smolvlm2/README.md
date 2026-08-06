# SmolVLM2-500M-Video-Instruct on refft-hexagon

[SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
running entirely on a Qualcomm Hexagon NPU through the
[`refft-hexagon`](https://github.com/refinefuture-ai/refft.cpp) runtime: vision
encoder, connector, prefill, decode, output projection and argmax all execute on
the DSP. The host only tokenizes, loads the image tile, and reads back a 4-byte
token id.

This directory is self-contained. On a clean machine with `adb` and a Hexagon
v81 device attached, `scripts/install.sh` downloads everything and
`scripts/run_perf.sh` regenerates [`perf.yaml`](perf.yaml) from real
measurements. An arm64 Linux board is reached the same way over ssh with
`--target linux`.

| File | Role |
|------|------|
| [`info.yaml`](info.yaml) | Model card: geometry, quantization, and the platforms the runtime supports |
| [`perf.yaml`](perf.yaml) | Measured performance plus the frozen configuration it was measured under |
| [`prompts/text_prompts.json`](prompts/text_prompts.json) | Text prompts, one per prefill program plus a multi-chunk case |
| [`prompts/vision_prompts.json`](prompts/vision_prompts.json) | Image prompts for the DSP vision path |
| [`scripts/install.sh`](scripts/install.sh) | Download runtime + model bundle, verify, push to device |
| [`scripts/run_cli.sh`](scripts/run_cli.sh) | Run one prompt (text or image) |
| [`scripts/run_perf.sh`](scripts/run_perf.sh) | Performance sweep; regenerates `perf.yaml` |
| [`scripts/run_tests.sh`](scripts/run_tests.sh) | Functional tests and throughput gates |
| [`scripts/make_test_image.py`](scripts/make_test_image.py) | Produce the 512x512 P6 PPM tile the vision prompts use |
| [`scripts/make_token_ids.py`](scripts/make_token_ids.py) | Encode a prompt to exact token ids, to pin a benchmark to an exact prefill length |

## Requirements

* A Hexagon **v81** device (Snapdragon 8 Elite Gen 5 / SM8850 or newer) in
  `adb devices` state, or a Windows-on-Snapdragon v81 machine. An arm64 Linux
  board (v73) can be targeted over ssh, but the v73 package in the pinned
  release cannot load the model -- see [Platform support](#platform-support).
* `adb`, `curl`, `tar`, `bash` and Python 3.9+ on the host. No Python packages
  are required; Pillow is optional and only used by `--from-image`.
* About 500 MB of host disk and 500 MB on the device.

## Install

```bash
scripts/install.sh
```

This downloads the pinned `refft-hexagon` release asset
(`refft-hexagon_android-aarch64-v81.tar.xz` from
[v2026.07.26.00](https://github.com/refinefuture-ai/refft.cpp/releases/tag/v2026.07.26.00)),
checks it against a pinned sha256, downloads the SmolVLM2 Hexagon serving bundle
from
[`refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT`](https://huggingface.co/refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT),
pushes both to the device, installs the HTP skel alias, generates and pushes the
test image, and smoke-runs `refft-hexagon version`.

Useful options:

```bash
scripts/install.sh --tag v2026.07.26.00 --hexagon-version v81
scripts/install.sh --serial <adb-serial>     # pick a device
scripts/install.sh --skip-model              # runtime only
scripts/install.sh --force                   # re-download and re-push
```

### Targeting an arm64 Linux board

`TARGET_PLATFORM=linux` installs over ssh, picks the
`refft-hexagon_ubuntu-arm64-v73` package, and adds the system FastRPC skel
directories to `ADSP_LIBRARY_PATH`.

**Prefer on-device weights** (no HF download):

```bash
export TARGET_PLATFORM=linux
export SSH_HOST=root@10.10.0.213          # IQ-9075 (primary re-test)
export SSH_PASSWORD=oelinux123              # if needed
export SKIP_DOWNLOAD=1
# Prefer single-file RFTB (directory --model needs a fixed refft-hexagon):
export DEVICE_ROOT=/var/refft_smolvlm2
export DEVICE_MODEL_DIR=/var/refft_smolvlm2/SmolVLM2-500M-Video-Instruct-w4.packed.refft
export DEVICE_ASSET_DIR=/var/refft_smolvlm2
export REFFT_HEXAGON_MODULE_PATH=/librefft_hexagon_v73.so
export REFFT_HEXAGON_ARCH_VERSION=73

scripts/run_perf.sh --skip-vision   # regenerates perf.yaml
scripts/run_cli.sh --prompt "Hello, who are you?"
```

On lab **151** the bundle often lives at
`/workspace/refinefuture-ai/SmolVLM2-500M-Video-Instruct-w4.refft` with
runtime under `/workspace/refinefuture-ai/refft-hexagon`. Set
`DEVICE_ROOT` / `DEVICE_MODEL_DIR` accordingly; ensure `libcdsprpc` is on
`LD_LIBRARY_PATH` and prefer a **packed** `.refft` if the installed binary
still rejects directory models.

Device layout after install:

```text
/data/local/tmp/refft-hexagon/bin/refft-hexagon
/data/local/tmp/refft-hexagon/lib/librefft_hexagon_v81.so
/data/local/tmp/refft-hexagon/lib/librefft_hexagon_skel_v81.so
/data/local/tmp/SmolVLM2-500M-Video-Instruct-w4.refft/{serving_manifest.json,metadata.json,page_*.bin,programs/*.bin,...}
/data/local/tmp/refft-smolvlm2-assets/vision_test_512.ppm
```

## Run a prompt

```bash
scripts/run_cli.sh --prompt "Hello, who are you?"
scripts/run_cli.sh --prompt "Can you describe this image?" --image vision_test_512.ppm
```

`--image` takes a name relative to the pushed asset directory or an absolute
on-device path. Only native tiles are accepted (P6 PPM or CHWF); convert PNG or
JPEG offline:

```bash
python3 scripts/make_test_image.py --from-image samples/cat_sketch.png --out cat.ppm
adb push cat.ppm /data/local/tmp/refft-smolvlm2-assets/
scripts/run_cli.sh --prompt "What is in this picture?" --image cat.ppm
```

Multiple tiles (or video frames) are comma-separated: `--image f0.ppm,f1.ppm`.

## Test

```bash
scripts/run_tests.sh
```

Asserts bundle geometry (32 layers, 4096-token KV, 9 prefill programs, vision on
DSP), that every prompt lands on its intended prefill program and produces a
non-empty completion, that the short chat prompt reproduces refft's first-token
sentinel, that an over-long prompt is served by the multi-chunk C=128 ladder,
that image prompts run `path=dsp_full` and inject 64 tokens per tile, and that
decode and prefill throughput clear their gates. Report:
`reports/test_report.json`.

## Benchmark

```bash
scripts/run_perf.sh                       # 1 discarded warmup + 3 recorded iterations
scripts/run_perf.sh --iters 5 --warmup-iters 2
scripts/run_perf.sh --only chat_short,vision_describe
```

Rewrites `perf.yaml` and keeps every parsed iteration in
`reports/runs/<device>.json` with the raw device logs under `reports/logs/`. If
some prompts fail but not all, `perf.yaml` is left untouched so a partially
failed sweep can never overwrite a good record.

### What `perf.yaml` contains

* `llm_metrics` / `vision_metrics` — the headline aggregates, plus the TTFT
  range across the prefill ladder.
* `best` — the peak prefill and peak decode measurement with the prompt each
  came from. These are different prompts by nature: prefill rate peaks at the
  prompt that fills the fastest program (C=64), decode rate peaks at the
  shortest prompt because the rate falls as the KV cache grows.
* `measurements` — per prompt, including **every `[metrics.*]` family the
  runtime printed, verbatim** (`genie.*`, `vllm.*`, `runner`), so a consumer can
  read whichever family it trusts, plus `runtime_internal` with the `[smolvlm]`
  host-pack / DSP-launch split that genie does not report.
* `configuration` — the frozen production configuration, the metric-source
  mapping, and `known_issues`.

The derived top-level fields are taken from **`metrics.genie.*`**: these are the
Genie-aligned counters, so `tokens_per_second` (`token_generation_rate`) and
`time_to_first_token_milliseconds` are directly comparable with Qualcomm Genie /
AI Hub published figures.

### Peak prefill and the C=64 pin

SmolVLM2's fastest prefill program is **C=64**. The `prefill_peak_c64` prompt is
pinned to exactly 64 tokens: its `token_ids` are the chat-templated encoding of
its text, passed with `--prompt_token_ids`, which bypasses the tokenizer and
leaves zero left-padding. Every prefill token is then real work, so the reported
`prompt_processing_rate` is the true C=64 program rate rather than a padded one.
Regenerate the ids after a tokenizer or template change:

```bash
python3 scripts/make_token_ids.py \
  --bundle .work/SmolVLM2-500M-Video-Instruct-w4.refft \
  --prompt "Answer in one sentence ... Be brief." --target-length 64
```

### Multiple devices

Each sweep writes `reports/runs/<device>.json` and `perf.yaml` is rebuilt from
**all** of them, so benchmarking a second board appends to the record instead of
replacing it. A device whose sweep fails outright is still recorded, under
`blocked_devices`, with the runtime's own error and the diagnosed cause -- a
platform that does not work is a result, not an absence. To re-emit `perf.yaml`
from what is already recorded:

```bash
python3 scripts/bench_smolvlm2.py --rebuild
```

### Known issues (recorded in `perf.yaml`)

* **Teardown segfault** — `refft-hexagon` v2026.07.26.00 exits with signal 11
  (shell exit code 139) after generation. All output and all `[metrics.*]` lines
  are emitted first, so measurements are unaffected, but the process exit status
  is not a usable success signal. `run_tests.sh` asserts the exit code matches
  the known value instead of gating each functional check on it.
* **Slow C=128 prefill program** — C=128 runs at roughly a quarter of the rate of
  its neighbours (C=64/96/192/256 all land near 1100 tok/s; C=128 near 290).
  Since the multi-chunk ladder replays 128-token chunks, every prompt longer
  than C=256 inherits it. Exporting the ladder at chunk=64 would avoid this.
* **arm64 Linux (v73) cannot load a serving bundle** — on the Dragonwing IQ-9075
  EVK (QCS9075, Hexagon v73) the runtime installs and `refft-hexagon version`
  runs, but `cli` and `serve` both abort with `basic_string::_M_create` during
  shared component resolution, before any model or DSP work. Under gdb the throw
  is `ResolveLmApplicationComponentDefaults` → `ReadTextFileOnce` called with the
  **bundle directory** as its path, and strace shows an `openat` of that
  directory immediately before. No flag combination avoids it. The same bundle
  loads on the android-aarch64-v81 package, so it is a per-platform build
  divergence rather than a bundle problem.

## Configuration

The scripts pass the refft **production** configuration, and `perf.yaml` records
it under `configuration:` so a published number can always be tied back to how
it was produced:

| Setting | Value | Why |
|---------|-------|-----|
| `REFFT_*` overrides | none | refft's rule is that unset defaults are the device-calibrated optimum and every `REFFT_*` knob is A/B-only. Setting none of them selects the HMX dual-buffer WH-I4 MMA linear, `flash_hmx` prefill SDPA, fused fp16 + int8-KV decode SDPA, DSP lm_head with on-device argmax, and max-performance power mode. |
| `--sampler` | `greedy` | Binary default; keeps runs deterministic and comparable across devices. |
| `--warmup` | `false` | The SmolVLM2 serving path pins every program and weight page at `LoadBundle`, so the CLI's internal warmup only adds a hidden C=256 generation. The harness discards its own warmup iterations instead. |
| `--backend` | `hexagon` | NPU execution. |
| Iterations | 1 discarded + 3 recorded, mean | Absorbs first-touch effects without hiding thermal drift. |

Environment overrides for all scripts live in
[`scripts/env.sh`](scripts/env.sh) (`REFFT_TAG`, `HEXAGON_VERSION`,
`HF_REPO_ID`, `MODEL_VARIANT`, `DEVICE_ROOT`, `BENCH_ITERS`, `ANDROID_SERIAL`,
...).

## Serving

The same bundle serves an OpenAI-compatible endpoint:

```bash
adb shell 'cd /data/local/tmp/refft-hexagon && \
  LD_LIBRARY_PATH=$PWD/lib ADSP_LIBRARY_PATH=$PWD/lib \
  ./bin/refft-hexagon serve --model /data/local/tmp/SmolVLM2-500M-Video-Instruct-w4.refft \
    --backend hexagon --port 8080'
adb forward tcp:8080 tcp:8080

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smolvlm","messages":[{"role":"user","content":"Who are you?"}],"max_tokens":64}'
```

## Platform support

See `supported_platforms` in [`info.yaml`](info.yaml).

| Platform | Package | Status |
|----------|---------|--------|
| Android aarch64, Hexagon v81 | `refft-hexagon_android-aarch64-v81.tar.xz` | **Verified.** Measured on Snapdragon 8 Elite Gen 5 (SM8850); see `perf.yaml`. |
| Windows arm64, Hexagon v81 | `refft-hexagon_windows-arm64-v81.zip` | Package available, same bundle and CLI surface. Not measured here, so no `perf.yaml` entry is published. |
| arm64 Linux, Hexagon v73 | `refft-hexagon_ubuntu-arm64-v73.tar.xz` | **Blocked.** Tested on a Dragonwing IQ-9075 EVK (QCS9075): the runtime installs and runs, the model does not load. See Known issues. |

## License

* SmolVLM2-500M-Video-Instruct is Apache-2.0; see the
  [model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct).
* The `refft-hexagon` runtime is distributed as a binary release by
  [refinefuture-ai/refft.cpp](https://github.com/refinefuture-ai/refft.cpp).

## References

* [SmolVLM: Redefining small and efficient multimodal models](https://arxiv.org/abs/2504.05299)
* [Source model implementation](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
* [Hexagon serving bundle](https://huggingface.co/refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT)
* [refft.cpp](https://github.com/refinefuture-ai/refft.cpp)
