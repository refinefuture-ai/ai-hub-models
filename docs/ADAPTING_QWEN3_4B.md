# Adapting a model to refft-hexagon

Worked example: **Qwen3-4B-Instruct-2507** → `models/qwen3_4b`.

The short contract is [`ADDING_A_MODEL.md`](ADDING_A_MODEL.md). This
document is the long playbook for the **hub standard** package: what we
actually did, in order, including quantization, 1×HTP vs 2×HTP, debug vs
product, official reports, and Hugging Face. Copy the *order* and the
*rules*. Copy the Qwen3 geometry only if you are porting another dense
GQA decoder of similar size.

A hybrid (short-conv + attention) port that *copied this package* is
[`ADAPTING_LFM2_5_2_6B.md`](ADAPTING_LFM2_5_2_6B.md). Dual-HTP *ideas*
(rank shards, `page_i` + `page_i_r1`, `PHYSICAL_HTP_COUNT`) come from
LFM2.5-8B-A1B — **do not copy that tree**. Qwen3-4B is pin-all +
single-image on both 1× and 2×; 8B-A1B is paged.

Finished package:
[`src/refft_ai_hub_models/models/qwen3_4b/`](../src/refft_ai_hub_models/models/qwen3_4b/).

This package exists to be copied. The next dense GQA model (another
Qwen3, a 3–7B decoder) should start here, then change only
model-specific bits.

---

## 1. What “done” means

Someone else, on their own IQ-9075, can:

1. Quantize (or reuse the published PCQ tree).
2. `scripts/install.sh`
3. `scripts/export.sh --worlds 1 --push`
4. `scripts/cli.sh --world-size 1 --prompt "Who are you?"`
5. `scripts/perf.sh --world-size 1`

and, independently:

6. `scripts/export.sh --worlds 2 --push`
7. `scripts/cli.sh --world-size 2 --prompt "Who are you?"`
8. `scripts/perf.sh --world-size 2`

and get official TTFT / TPOT / TPS from `[metrics.genie.query.kpis]`
written into `hexagon/reports/runs/` and `hexagon/perf.yaml`, with
**1×HTP and 2×HTP filed as two devices**.

The package existing on disk is **not** done. A platform is `verified`
only after it was measured. Everything else is `package-available` or
`blocked`. SM8850 / Windows v81 on this model are still
`package-available`.

---

## 2. Two paths (do not mix)

| Path | Binary | Weights | Purpose | Official numbers? |
|------|--------|---------|---------|-------------------|
| **Debug** | `refft-hexagon vm` on the board + host `python -m qwen3_4b.cli` | quantized **safetensors** | Prove modeling / ops / generate | No |
| **Product** | on-device `refft-hexagon cli\|serve --model <file.refft>` | single-file **RFTB** (weights + programs) | Ship and measure | Yes |

Rules that follow from this split:

* Do **not** export an RFTB until debug generate prints real tokens.
* `scripts/debug.sh` is the only place that starts `refft-hexagon vm`.
* Product `cli` / `serve` / `perf` stop *this package’s* hexagon
  process. They do not kill someone else’s `refft-hexagon` / `visa_server`.
* Official clocks come only from `refft-hexagon cli --print_perf_metrics`.
  Host Python timings, `GenieDialog_create` init, and a short chat
  prompt’s padded prefill rate are **not** official prefill speed.

---

## 3. Non-negotiables

1. **Never export a `REFFT_*` model knob** from shipped scripts. Unset
   defaults are the device-calibrated optimum. A useful override is a
   finding to report, not a default to ship.
2. **Modeling emits only through `refft.hexagon.ops`.** No local op
   copies and no import from another model’s `ops/` tree.
3. **Do not freeze the host.** Cap `OMP_NUM_THREADS` (use 2). Full-model
   CPU e2e-KL / sensitivity promote reloads FP weights and can swap the
   box to a halt.
4. **Hexagon DSP is exclusive.** If you see `dsp_iface_open failed`,
   `ps` first. Ask before killing another `refft-hexagon` / `visa_server`.
5. **1× and 2× are separate RFTBs.** Never `--worlds 1,2`. 2× cannot
   reuse 1× converted pages. 1× programs must not emit any device
   collective op; 2× programs must (two f16 SUM all-reduces per layer).
6. **Both worlds are pin-all + one VISA image per program**
   (`retain=true`, `resident_window=0`, no paged `parts`). Do not copy
   GLM / LFM 8B paging onto a 4B just because dual-HTP exists there.
7. **1×HTP and 2×HTP are two devices in `perf.yaml`**, same field layout
   as LFM2.5-8B-A1B (including `system_info`). Not nested under one
   device.
8. **A failure is a result.** Record the runtime’s own error and the
   diagnosed cause. Missing ops / skel crashes go to
   [refinefuture-ai/refft](https://github.com/refinefuture-ai/refft) issues.

---

## 4. Prerequisites

### Host

* This repo, plus a checkout of
  [`refft-quantization`](https://github.com/refinefuture-ai/refft-quantization)
  (set `REFFT_QUANTIZATION_ROOT` or rely on
  `src/refft_ai_hub_models/quantization/env.sh`).
* `uv`, `gh` (to pull the pinned `refft` wheel + `refft-hexagon`
  tarball), `ssh` (IQ-9075). `adb` only if you later add SM8850
  suffixed scripts.
* Hugging Face token only if you will upload the RFTB (`HF_TOKEN` or
  `huggingface-cli login`). Never commit a token or an SSH password.
  `env.sh` may read `SSH_PASSWORD` / `REFFT_SSH_PASSWORD` from the
  environment for `sshpass`; those stay in the shell.

### Weights

FP checkpoint we used:

```text
/workspace/research/projects/refinefuture-ai/models/Qwen/Qwen3-4B-Instruct-2507
```

Published product tree that `env.sh` `QUANT_DIR` points at (must contain
`model.safetensors` + `tokenizer.json`):

```text
/workspace/research/tmp/qwen3_4b_instruct_2507_w4a16_pcq_safetensors
```

The wrapper script’s default output name is different
(`$TMP_ROOT/Qwen3-4B-Instruct-2507.refft_aimet_pcq_w4w8_dynamic`). Point
`QUANT_DIR` at whichever tree actually has the safetensors.

### Board used in this port

| Board | Transport | Arch | Runtime asset | Device root |
|-------|-----------|------|---------------|-------------|
| Dragonwing IQ-9075 (QCS9075) `ubuntu@10.10.0.151` | `ssh` | v73 | `refft-hexagon-*-ubuntu-aarch64-v73.tar.xz` | `/tmp/refft_hexagon_qwen3_4b` |

Give each model its own `DEVICE_ROOT` and `VM_PORT`. This package uses
`5599` so it does not collide with LFM 8B (`5600`) or LFM 2.6B (`5602` /
`5611`).

The skel basename is the **package** name `librefft_hexagon_v73.so`
(from the ubuntu-v73 tarball). A copied `*_qwen.so` is only a FastRPC
alias, not a file that belongs in the product package.

Pinned runtime for the numbers in `perf.yaml`:
`refft 0.6.5.dev682+g9833e0505`
([Actions run 31679317150](https://github.com/refinefuture-ai/refft/actions/runs/31679317150)).
Older `dev672` ubuntu-v73 skels are missing `ExecDeviceCollective` and
cannot run 2×HTP.

---

## 5. Read the source model first

Before writing code, write down geometry from `config.json`. For
Qwen3-4B-Instruct-2507:

| Item | Value |
|------|-------|
| Layers | 36, all dense full-attention |
| Hidden / FFN / vocab | 2560 / 9728 / 151936 |
| Heads | 32 query / 8 KV, `head_dim=128` |
| GQA group | 4 |
| RoPE / RMS | θ = 5e6, eps = 1e-6 |
| Embed | tied lm_head in the HF card; we still emit a packed lm_head page |
| Chat | `<\|im_start\|>user\n…<\|im_end\|>\n<\|im_start\|>assistant\n` |
| Golden `"Who are you?"` first token | `40` |

`config.py` is the single source of those numbers. `DECODE_TP_THREADS`
must be 4 here: 3 leaves uneven shards and diverges from the golden
sequence.

Decide **weight schedule** before modeling:

* **~3 GiB WH-I4, dense** → **pin-all + one program per prefill/decode
  binary**. This is what 4B uses on *both* 1× and 2×.
* **Larger / MoE that does not fit the FastRPC window** → paged
  pipeline (LFM 8B-A1B). Do not copy 8B paging onto a 4B just because
  you want 2×HTP.

Decide **tensor parallel** the same day:

* 1×: full widths. `_tp_allreduce_f16` is a no-op. Export asserts the
  program has **no** `CAP_DEVICE_COLLECTIVE`.
* 2×: Q/K/V/gate/up column-shard, O/down row-shard, **full lm_head
  replicated**. Two f16 SUM all-reduces per layer, after `o_proj` and
  after `down`. Heads / KV heads / intermediate must divide by 2
  (32 / 8 / 9728 all do).

---

## 6. Package layout (this *is* the tree others copy)

```text
src/refft_ai_hub_models/models/qwen3_4b/
  spec.yaml                          hardware-agnostic identity
  README.md                          pointer at hexagon/
  hexagon/
    pyproject.toml                   uv project (env at .venv/)
    info.yaml                        hardware card
    perf.yaml                        published 1× / 2× devices
    qwen3_4b/                        importable VISA package
      config.py                      geometry
      modeling.py                    refft.hexagon.ops only
      cli.py                         debug client
      export/                        RFTB + HF upload
    scripts/
      env.sh                         sourced, not run
      install.sh                     uv + pinned wheel + push runtime
      export.sh                      --worlds 1 | 2  (never mixed)
      cli.sh / serve.sh / perf.sh    product path
      debug.sh / prefill.sh          VISA VM only
      make_token_ids.py              chat wrap / just-filled C
      write_perf_yaml.py             merge run JSON → perf.yaml
    reports/logs/                    raw cli stdout (commit these)
    reports/runs/                    parsed genie KPIs
    quantization/
      recipes/                       AIMET PCQ JSON
      scripts/quantize_pcq.sh
      scripts/eval_pcq.sh
```

For a *new* dense GQA model, copy this tree and rename. Do **not**
invent a `BOARD=` switch. This package currently has one board
(IQ-9075), so scripts are unsuffixed (`install.sh`, not
`install_iq9075.sh`). When a second board is needed, duplicate and
suffix (`install_sm8850.sh` / `install_iq9075.sh`) the way LFM 2.6B
does.

Model-specific strings to change on a copy:

* `spec.yaml` — identity, architecture, license/tags. No chip names.
* `hexagon/info.yaml` — hardware card. Platforms start as
  `package-available` until measured.
* `hexagon/pyproject.toml` — package name / entry points. Do **not**
  list `refft` on PyPI; `install.sh` installs the Actions wheel.
* `hexagon/scripts/env.sh` — `QUANT_DIR`, `LAYERS`, `PACKAGE_NAME_1` /
  `PACKAGE_NAME_2`, `DEVICE_ROOT`, skel / arch, ports, `REFFT_GH_RUN`.
* `config.py` — geometry.
* `modeling.py` — layer graph. Still only `refft.hexagon.ops`.
* `cli.py` / `make_token_ids.py` — tokenizer + chat wrap.

---

## 7. Quantization

Tool lives in **refft-quantization**. This repo only owns the recipe and
the wrapper scripts.

```text
hexagon/quantization/
  recipes/aimet_genailab_qwen3_4b_instruct_2507_dynamic_pcq_w4w8.json
  recipes/aimet_genailab_qwen3_4b_dynamic_pcq_w4w8.json   # base (not the product)
  scripts/quantize_pcq.sh
  scripts/eval_pcq.sh
```

### Recipe we shipped for Instruct-2507 (W4-primary INT4+INT8 / PCQ)

* Linears (attn + SwiGLU): **W4 PCQ** (`ufixed4x2`, channel scale, zp=8).
* Embed, lm_head, **first and last layer (0 and 35)**: **W8**.
* Norms stay dense.
* Activations stay runtime fp16 on Hexagon; the recipe’s AIMET-style
  “A16” is a GenAILab mapping note, not an on-HTP activation dtype.
* **AdaScale-lite: OFF** on Instruct-2507. STE channel fine-tune raised
  instruct-prompt PPL× from ~1.13 to ~1.62. Use act-weighted PCQ only.
* The JSON still *records* Unsloth Dynamic Quant 2.0
  `sensitivity_promote_*` fields (fraction 0.08, max W8 0.30). The
  wrapper currently passes `--sensitivity_promote --sensitivity_metric
  e2e_kl`. On a shared login node that reload of the FP model can OOM
  or freeze the host — same reason LFM 2.6B turned it **off**. Prefer
  a CUDA box, `OMP_NUM_THREADS=2`, and skip e2e-KL unless you have the
  RAM and the time. The published product tree we export from is the
  existing `qwen3_4b_instruct_2507_w4a16_pcq_safetensors` dump, not a
  half-written e2e-KL run.

The base `Qwen3-4B` recipe still has AdaScale marked enabled. Do not
use it for the Instruct-2507 product pack.

### How to run

```bash
# Instruct-2507 only (skip the base Qwen3-4B):
MODELS=Qwen3-4B-Instruct-2507 DEVICE=cuda \
  MODEL_DIR=/workspace/research/projects/refinefuture-ai/models/Qwen/Qwen3-4B-Instruct-2507 \
  src/refft_ai_hub_models/models/qwen3_4b/hexagon/quantization/scripts/quantize_pcq.sh
```

`quantize_pcq.sh` copies the recipe next to the output as
`refft_recipe_used.json`. Then either:

```bash
# if you will export from the wrapper’s default tree:
QUANT_DIR=/workspace/research/tmp/Qwen3-4B-Instruct-2507.refft_aimet_pcq_w4w8_dynamic

# or, as this package does today:
QUANT_DIR=/workspace/research/tmp/qwen3_4b_instruct_2507_w4a16_pcq_safetensors
```

You need `model.safetensors` (or shards) plus `tokenizer.json` /
`tokenizer_config.json` / chat template.

Optional quality check (also host-heavy — keep thread caps):

```bash
MODELS=Qwen3-4B-Instruct-2507 DEVICE=cuda \
  src/refft_ai_hub_models/models/qwen3_4b/hexagon/quantization/scripts/eval_pcq.sh
```

### Quantization cautions

* Do not set `ulimit -v` if you might use CUDA: the VAS check kills the
  process with `ENOMEM`.
* Do not “just turn on AdaScale to be safer.” On this instruct checkpoint
  it regressed PPL.
* Do not quantize by allocating every CPU core. Two OpenMP threads is
  enough and keeps the login node usable.
* A failed first attempt that wrote a half tree: delete `OUTPUT_DIR`
  and start clean. Do not export from a partial PCQ dump.
* Do not commit the safetensors tree. `QUANT_DIR` stays on the host
  `/tmp` / research disk.

---

## 8. Modeling

`modeling.py` builds prefill / decode programs from
`refft.hexagon.ops` only.

Qwen3-4B is a **dense GQA**. There is no short-conv, no MoE router, no
vision tower. The non-rename work was tensor-parallel + the pin-all
export contract.

What we had to get right:

1. **Geometry** in `config.py` — H=2560, hd=128, 32/8 heads, I=9728,
   V=151936, 36 layers, RoPE 5e6, RMS 1e-6.
2. **WH-I4 `wh_dual` pack.** Product export always uses
   `--weight_layout wh_dual`.
3. **`tp_geometry(cfg, device_world)`.** World 1 = full widths. World 2
   splits heads / KV heads / FFN. Widths must be divisible.
4. **Two all-reduces per layer, only when `world > 1`.** After `o_proj`
   (attention residual) and after `down` (MLP residual). `_tp_allreduce_f16`
   returns immediately for world≤1, so a 1× program physically cannot
   carry `device_collective_all_reduce`.
5. **`_assert_collective_policy` at program finish.** 1× forbids
   `CAP_DEVICE_COLLECTIVE`; 2× requires it. Fail export, do not ship a
   mixed graph.
6. **lm_head is fully replicated on 2×.** Do not shard it — that would
   need a third collective on the logits.
7. **Pin-all + single image is hardcoded in export**, not a flag.
   `_pinall_single_program` forces `retain=true`, `resident_window=0`,
   and rejects `parts`. `_assert_pinall_single` re-checks the manifest.
8. **Chat wrap on the product `cli`.** Native `refft-hexagon` does
   **not** apply the Qwen chat template. `cli.sh --ignore-eos` encodes
   `"Who are you?"` to `--token_ids` because this `refft-hexagon` has
   no `--ignore_eos` flag; `--token_ids` is what sets
   `sampling_params.ignore_eos = true`.

If an op is missing from the wheel, **stop and open a
[refft issue](https://github.com/refinefuture-ai/refft/issues)**. Do not
vendor a local copy. This port filed:

* [#11](https://github.com/refinefuture-ai/refft/issues/11) — 2×HTP
  pin-all generate fail (`AEE_UNKNOWN 0x80000100` on old skel)
* [#12](https://github.com/refinefuture-ai/refft/issues/12) —
  ubuntu-v73 `0.6.5.dev672` skel missing `ExecDeviceCollective`
* [#13](https://github.com/refinefuture-ai/refft/issues/13) — pin-all
  leftover FastRPC mmap `err=1`

`dev682` (run `31679317150`, skel ~950688 B, `ExecDeviceCollective=4`)
fixed #11 / #12. #13 is still a leftover-mapping retry: stop this
package’s hexagon and rerun.

---

## 9. Install the runtime (before debug or product)

```bash
cd src/refft_ai_hub_models/models/qwen3_4b/hexagon

scripts/install.sh
# pin a newer Actions run when you must:
scripts/install.sh --gh-run 31679317150
scripts/install.sh --ssh-host ubuntu@10.10.0.151
scripts/install.sh --skip-python          # runtime only
scripts/install.sh --skip-runtime         # local venv only
scripts/install.sh --force                # recreate venv / re-download
```

This creates `hexagon/.venv` (Python 3.10 via `uv`), editable-installs
`qwen3_4b` plus the pinned `refft` wheel, downloads
`refft-hexagon-*-ubuntu-aarch64-v73`, and pushes `bin/` +
`lib/librefft_hexagon_v73.so` to `DEVICE_ROOT`. It does **not** start
vm or serve.

Confirm on the board:

```text
/tmp/refft_hexagon_qwen3_4b/bin/refft-hexagon
/tmp/refft_hexagon_qwen3_4b/lib/librefft_hexagon_v73.so
```

`refft-hexagon version` should report `0.6.5.dev682+g9833e0505` (or
whatever `REFFT_VERSION` you pinned).

Always `pkill -x visa_server` (or ask the owner to) before product
runs. `visa_server` and `refft-hexagon` share the DSP.

---

## 10. Debug generate (required before export)

```bash
cd src/refft_ai_hub_models/models/qwen3_4b/hexagon

scripts/install.sh
scripts/debug.sh vm start
scripts/debug.sh cli --prompt "Who are you?"
```

Success looks like the model answering as Qwen (“What a great
question! I’m Qwen…”). First generated token id is `40`. Silence, a
stuck RPC, or a skel crash is **not** success.

If the VM is wedged: `debug.sh vm restart`. That only stops *this*
package’s `refft-hexagon`. If another model’s vm holds the DSP, ask
before killing it.

Per-op probes (optional, still debug):

```bash
scripts/debug.sh prefill --only rmsnorm,rope
scripts/prefill.sh --smoke
```

Debug numbers are **not** published. Do not paste `sess.generate`
TTFT into `perf.yaml`.

---

## 11. Export the single-file RFTB

Only after debug generate works. Export **one world at a time**.

```bash
# 1×HTP: full WH-I4, no collectives
scripts/export.sh --worlds 1 --push
# writes .work/Qwen3-4B-Instruct-2507-w4.refft   (~2.9 GiB, 3,021,900,545 B)

# 2×HTP: own rank shards from QUANT_DIR (not the 1× pages)
scripts/export.sh --worlds 2 --push
# writes .work/Qwen3-4B-Instruct-2507-w4-2htp.refft   (~3.2 GiB, 3,421,721,729 B)
```

`--worlds 1,2` is rejected on purpose.

| | 1× RFTB | 2× RFTB |
|--|---------|---------|
| Local name | `Qwen3-4B-Instruct-2507-w4.refft` | `Qwen3-4B-Instruct-2507-w4-2htp.refft` |
| Weights | `page_i.bin` (full) | `page_i.bin` + `page_i_r1.bin` (rank shards) |
| Collectives | none | `collective.bin` + 2 AR/layer |
| Programs | `decode` + `prefill_C{16,32,64,128}` | same ladder, SPMD |
| Schedule | pin-all, `retain=true`, `resident_window=0` | same |
| Reuse 1× pages? | optional `--reuse-pages` | **never** |

The file is magic `RFTB` (`general.scheme=hexagon.serving.v1`): WH-I4
pages + programs + embed / norms + tokenizer. Load is mmap BlobStore
(no extract).

`--reuse-pages` is 1× only. A half-written `.work/pages` will look like
a cache hit and then fail in confusing ways — copy complete `page_*.bin`
+ `metadata.json` first, or delete the staging dir and let export pack
from `QUANT_DIR`.

Push needs free disk on the board for `<name>.refft.new` **and** the
final name. 1× + 2× together is ~6.1 GiB. IQ-9075 `/tmp` is often 100%
full. Check `df -h` before `scp`. If needed, delete *this* package’s
`.new` leftover or one of the two RFTBs — do not delete another
model’s product file.

2× also needs `cdsp1`: `prep_dual_htp` chmods `/dev/fastrpc-cdsp1*` and
starts `cdsprpcd rootpd cdsp1`. `cli.sh --world-size 2` already does
this.

---

## 12. Product `cli`

```bash
scripts/cli.sh --world-size 1 --prompt "Who are you?" --max-new-tokens 12
scripts/cli.sh --world-size 2 --prompt "Who are you?" --max-new-tokens 12

# official Who-are-you (ignore_eos via --token_ids):
scripts/cli.sh --world-size 1 --ignore-eos --prompt "Who are you?" --max-new-tokens 12
scripts/cli.sh --print-perf-metrics --log reports/logs/who.log
```

This is on-device `refft-hexagon cli --model … --world_size {1|2}`. It
is the same path perf uses. If debug worked and product dies, the bug
is in export / program layout / leftover FastRPC maps — not “the board
is different” until proven.

`--world-size` selects `PACKAGE_NAME_1` vs `PACKAGE_NAME_2` through
`apply_world_paths`. Do not point a 1× binary at the 2× file.

On-device env (set by `device_product_prefix`, not by you) includes
`REFFT_HEXAGON_PHYSICAL_HTP_COUNT` and `REFFT_HEXAGON_DEVICE_WORLD`
equal to the world size, plus `ADSP_LIBRARY_PATH` that lists both
`/usr/lib/dsp/cdsp` and `.../cdsp1`. Those are runtime placement
knobs, not model knobs.

---

## 13. Official perf and how to write the report

### What to measure (three separate runs, per world)

Do **not** take all clocks from one short chat. Prefill speed, TTFT,
and decode TPS are different measurements. Run the trio once for
`--world-size 1` and once for `--world-size 2`.

| Run | Input | `max_new` | Official field |
|-----|-------|-----------|----------------|
| Prefill C=64 | exactly 64 real token ids (just-filled) | 1 | `prompt_processing_rate` |
| Prefill C=128 | exactly 128 real token ids | 1 | `prompt_processing_rate` |
| Who are you? | chat-wrapped, ignore_eos | 12 | `time_to_first_token_ms`, `token_generation_rate` |

`scripts/make_token_ids.py --target-length N` produces the just-filled
ids. `perf.sh` already does this and refuses to record a run that is
not just-filled or that did not emit 12 new tokens.

Init (`[metrics.genie.create] GenieDialog_create init_time_ms`) is
**model load**, not TTFT.

A 12-token “Who are you?” padded to C=16 will print a
`prompt_processing_rate` (~95 tok/s on 1×). That number is **not**
prefill speed. Only the just-filled C=64 / C=128 runs are.

### Board prep (every official run)

```bash
# on the IQ-9075, if you have write access:
pkill -x visa_server
bash /tmp/set_max_performance.sh
# CPU governor performance, min_freq = max_freq = 2.36 GHz
```

`stop_our_hexagon` already runs before each `cli.sh`. If the first
C=64 dies with `paged pipeline weight mmap failed … err=1`, leftover
FastRPC maps are still up (#13). Retry after another stop. Do not
publish that failed log as the official stamp; keep it in
`reports/logs/` as a failure record.

### How to run

```bash
scripts/perf.sh --world-size 1
scripts/perf.sh --world-size 2
```

Each invocation:

1. Stops this package’s hexagon process.
2. Preps `cdsp1` when world=2.
3. Runs the three `cli.sh --print-perf-metrics` invocations.
4. Parses `[metrics.genie.query.kpis]` / `[metrics.vllm.*]` into
   `reports/runs/YYYYMMDD_HHMMSS.json` and `reports/runs/latest.json`.
5. Calls `scripts/write_perf_yaml.py --world-size {1|2}` which
   **merges** that world as its own device. It must not wipe the other
   world. Fragments live in `reports/runs/device_w1.json` /
   `device_w2.json`. Live `system_info` is collected over SSH.

### Files that constitute the report

```text
hexagon/
  perf.yaml                          published card (1× and 2× devices)
  info.yaml                          hand-written identity + platform status
  README.md                          bring-up notes + script table
  reports/logs/prefill_c64_w{1,2}_*.log
  reports/logs/prefill_c128_w{1,2}_*.log
  reports/logs/who_are_you_w{1,2}_*.log
  reports/runs/YYYYMMDD_HHMMSS.json  parsed metrics
  reports/runs/device_w1.json        fragment used to rebuild perf.yaml
  reports/runs/device_w2.json
  reports/runs/system_info.json      board dump
  reports/runs/latest.json           last stamp (either world)
```

`perf.yaml` field layout must match LFM2.5-8B-A1B / GLM key for key
(`system_info`, `configuration`, nested `genie.*` / `vllm.throughput`,
three measurements). Values differ by world. Empty lists are YAML
`[]`, not the string `"[]"`.

After a successful IQ-9075 run, set that Linux platform in `info.yaml`
to `verified` and keep `qualcomm-qcs9075` in `supported_chipsets`.
`runtime.release` / `release_url` must match the wheel you actually
measured.

Commit **all** logs under `reports/`, including failed intermediate
stamps. They are how the next person sees #11 / #13 instead of only
the happy path.

### Numbers from this port (2026-08-13, `dev682`)

| Axis | 1×HTP | 2×HTP |
|------|-------|-------|
| prefill C=64 | 334.56 tok/s | 421.0 tok/s |
| prefill C=128 | 400.33 tok/s | 544.8 tok/s |
| TTFT (Who are you?) | 126.78 ms | 113.32 ms |
| decode TPS | 20.40 | 22.82 |
| TPOT | 49.02 ms | 43.82 ms |
| model load (Who-are-you) | 3042 ms | 3494 ms |

Source runs: `reports/runs/20260813_010614.json` (1×),
`reports/runs/20260813_010648.json` (2×).

Who-are-you text on 1× product was
`What a great question! I'm Qwen, a large`.
2× clocks are valid genie KPIs; the decoded text on this stamp was
garbled (`typings #,`). Treat 2× **quality** as still open even though
2× **throughput** is published.

---

## 14. Dual HTP as a second *device*, not a second board

Same IQ-9075, same `DEVICE_ROOT`, same `write_perf_yaml.py`. The
device key is:

```text
Dragonwing IQ-9075 (QCS9075) 1×HTP
Dragonwing IQ-9075 (QCS9075) 2×HTP
```

Do not fold 2× into the 1× entry. 2× `system_info.dsp` must list
`cdsp` **and** `cdsp1`, both FastRPC nodes, and
`physical_htp_count: 2`.

Seed `device_w1.json` before measuring 2× (or vice versa), or the
rewrite will drop the other world.

A second *board* (SM8850) is a different job: suffix the scripts,
add a new `write_perf_yaml.py --device` profile, measure again. This
package has not done that yet — Android v81 stays `package-available`.

---

## 15. Upload the RFTB to Hugging Face

Local names and Hub names differ on purpose (Hub uses the public
`{1,2}xHTP` spelling):

```bash
cd src/refft_ai_hub_models/models/qwen3_4b/hexagon
PYTHONPATH="$PWD" .venv/bin/python -m qwen3_4b.export.upload_serving_refft_hf \
  --package .work/Qwen3-4B-Instruct-2507-w4.refft \
  --path_in_repo Qwen3-4B-Instruct-2507-w4-1xHTP.refft \
  --repo_id refinefuture-ai/Qwen3-4B-Instruct-2507-REFFT \
  --replace_path --create_repo

PYTHONPATH="$PWD" .venv/bin/python -m qwen3_4b.export.upload_serving_refft_hf \
  --package .work/Qwen3-4B-Instruct-2507-w4-2htp.refft \
  --path_in_repo Qwen3-4B-Instruct-2507-w4-2xHTP.refft \
  --repo_id refinefuture-ai/Qwen3-4B-Instruct-2507-REFFT \
  --replace_path
```

Auth is `HF_TOKEN` / cached `huggingface-cli login`. The uploader
never hard-codes a token. The README template in
`upload_serving_refft_hf.py` lists both filenames.

Published files:

* https://huggingface.co/refinefuture-ai/Qwen3-4B-Instruct-2507-REFFT/blob/main/Qwen3-4B-Instruct-2507-w4-1xHTP.refft
* https://huggingface.co/refinefuture-ai/Qwen3-4B-Instruct-2507-REFFT/blob/main/Qwen3-4B-Instruct-2507-w4-2xHTP.refft

License on the card follows the base model (Apache-2.0). Delete old
Hub names (`Qwen3-4B-Instruct-2507.refft`) after the rename so
callers do not pick up a mixed pack. To rename without re-uploading
3 GiB: Hub `copy_files` then `delete_file`.

---

## 16. What we actually broke (so you do not)

| Symptom | Cause | Fix |
|---------|--------|-----|
| Host swap / unusable | Full-FP e2e-KL on CPU | Weight-only PCQ, `OMP=2`; skip e2e-KL on a login node |
| Instruct PPL× 1.13 → 1.62 | AdaScale-lite STE | Leave AdaScale **off** on Instruct-2507 |
| `export --worlds 1,2` | mixed pack | reject; export 1 then 2 |
| 2× generate `AEE_UNKNOWN 0x80000100` | ubuntu-v73 skel without `ExecDeviceCollective` (dev672, 915936 B) | install run `31679317150` (dev682, ~950688 B) — [#11](https://github.com/refinefuture-ai/refft/issues/11) [#12](https://github.com/refinefuture-ai/refft/issues/12) |
| 2× `InvalidParams 0x17c19` on `pipe2` | even a newer *LFM* so can be the wrong package | use `librefft_hexagon_v73.so` from the matching tarball |
| 1× first C=64 `weight mmap … err=1` | leftover FastRPC maps after a previous pin-all | `stop_our_hexagon` and retry — [#13](https://github.com/refinefuture-ai/refft/issues/13) |
| 2× decode text `typings #,` | quality still open on this stamp | clocks are still valid genie KPIs; do not hide the text |
| `scp: Failure` / push hangs | IQ-9075 `/tmp` 100% full (1× 2.9G + 2× 3.2G) | `df -h`; delete `.new` or one of *this* model’s RFTBs |
| `*_qwen.so` missing on device | that name is a FastRPC alias, not the package so | `SKEL_BASENAME=librefft_hexagon_v73.so` |
| Product `cli --ignore-eos` ignored | this binary has no such flag | encode to `--token_ids` (`cli.sh` already does) |
| Official prefill looks like ~95 tok/s | used Who-are-you padded C=16 rate | three-run `perf.sh` |
| `perf.yaml` lost the other world | `write_perf_yaml.py` rewrite without the fragment | keep `device_w1.json` / `device_w2.json` |
| `resolve_weight_handles` `stoi("c")` | catalog id `wc` | latent today because pin-all binds every page |
| DSP already held | another `refft-hexagon` / `visa_server` | `ps`; **ask** before kill |
| Golden first token ≠ 40 | `DECODE_TP_THREADS=3` or wrong chat wrap | keep threads=4; use `make_token_ids.py` |

---

## 17. Commit and docs

Commit **only this model**. Do not sweep unrelated `lfm2_*` / `glm46v`
/ `smolvlm2` / `qwen3_8b` dirty files.

Include:

* package code + scripts (`env`, `install`, `export`, `cli`, `serve`,
  `perf`, `debug`, `write_perf_yaml`, `make_token_ids`)
* `quantization/recipes` + wrapper scripts
* `reports/logs/*` and `reports/runs/*` (official **and** failed stamps)
* `perf.yaml` / `info.yaml` / hardware `README.md`
* `upload_serving_refft_hf.py` README template (no tokens)

Exclude:

* `hexagon/.work/` (RFTB, pages, downloads)
* `hexagon/.venv/`
* host `/tmp` quant trees
* any file with an SSH password, `HF_TOKEN`, or a cookie

Then add the model to the table in the repo root `README.md`.

---

## 18. Checklist for the next dense GQA model

- [ ] Geometry written down; pin-all vs paged decided by size, not by family name
- [ ] 1× vs 2× decided; heads / KV / FFN divisible by 2 if 2× is in scope
- [ ] Copied from `qwen3_4b/hexagon`; package renamed; no `BOARD` switch
- [ ] Recipe is W4-primary PCQ; AdaScale off unless you re-measure PPL; thread cap 2
- [ ] `QUANT_DIR` has `model.safetensors` + tokenizer
- [ ] Modeling only `refft.hexagon.ops`; 1× emits no collectives; 2× emits two AR/layer
- [ ] Export asserts pin-all single-image and the collective policy
- [ ] Debug `cli` prints real tokens on the target board
- [ ] 1× RFTB exported **after** that; product `cli --world-size 1` also prints tokens
- [ ] 2× RFTB packed from QUANT_DIR (not 1× pages); `cdsp1` prepared
- [ ] Runtime skel has `ExecDeviceCollective` before claiming 2× works
- [ ] `perf.sh` three runs **per world**; just-filled C=64/128 ≠ Who-are-you TTFT/TPS
- [ ] `perf.yaml` has two devices (1×HTP / 2×HTP); empty lists are `[]`
- [ ] `info.yaml` platform is `verified` only for boards you measured
- [ ] Logs + run JSON committed, including failures; `.work` / `.venv` not committed
- [ ] No secrets in the commit
- [ ] Optional: Hugging Face `<name>-w4-1xHTP.refft` and `<name>-w4-2xHTP.refft`

That is the whole path. The Qwen3-specific work was dense GQA
geometry, the 1×/2× split (no mixed pack, no 1× collectives), and
pin-all single-image on both worlds. Everything else is this contract
applied to a new checkpoint.
