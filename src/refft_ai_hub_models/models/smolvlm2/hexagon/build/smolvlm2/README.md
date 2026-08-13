# SmolVLM2 on VISA + refft-quantize

## Quantization (W4/W8 + PCQ)

Uses the shared tool `tools/quantization/refft-quantize` with a **SmolVLM layout
policy** (`model_type=smolvlm`) and recipes under `recipes/`.

| Artifact | Role |
|----------|------|
| `recipes/aimet_pcq_w4w8_smolvlm.json` | Full PCQ recipe (calib + sensitivity promote) |
| `recipes/aimet_pcq_w4w8_smolvlm_weight_only.json` | Fast weight-only smoke |
| `scripts/quantize_smolvlm_pcq.sh` | Export mixed `model.safetensors` + metadata |
| `scripts/eval_smolvlm_pcq.sh` / `eval_smolvlm_pcq.py` | FP vs quant PPL/KL report |
| `scripts/run_quantize_and_eval.sh` | Quantize then evaluate |

### Bitwidth rules

* **W8-PCQ**: `embed_tokens`, `lm_head`, protected first/last text layers, and any
  linear whose **K is not a multiple of 256** (SmolVLM `hidden=960` → most text
  q/k/v/o/gate/up become W8 automatically).
* **W4-PCQ** (`ufixed4x2`): linears with `K % 256 == 0` (e.g. `down_proj` K=2560,
  connector K=12288, many vision linears with K=768/3072).
* **Dense**: norms, biases, patch/position embeddings.

### Quantize

```bash
# Plan only (no write)
PRINT_PLAN=1 \
  refft/native/hexagon/python/models/smolvlm/scripts/quantize_smolvlm_pcq.sh

# Full export (GPU preferred)
DEVICE=cuda \
  refft/native/hexagon/python/models/smolvlm/scripts/quantize_smolvlm_pcq.sh

# Weight-only smoke on CPU
WEIGHT_ONLY=1 DEVICE=cpu \
  refft/native/hexagon/python/models/smolvlm/scripts/quantize_smolvlm_pcq.sh
```

Default paths:

* FP model: `/workspace/research/projects/reft-ai/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
* Output: `/workspace/research/tmp/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8/`

Product dir contains:

```text
model.safetensors
refft_quantization_metadata.json   # explicit PCQ encodings (no implicit dtype)
refft_recipe_used.json
quant_plan.json
smolvlm_recipes/                   # copied recipes
```

### Evaluate (required after quant)

```bash
DEVICE=cuda MAX_SAMPLES=16 \
  refft/native/hexagon/python/models/smolvlm/scripts/eval_smolvlm_pcq.sh
```

Or one-shot:

```bash
DEVICE=cuda \
  refft/native/hexagon/python/models/smolvlm/scripts/run_quantize_and_eval.sh
```

**Report**: `$QUANT_DIR/eval_report.json`

| Field | Meaning |
|-------|---------|
| `fp.loss` / `fp.ppl` | FP teacher next-token NLL / perplexity |
| `quant.loss` / `quant.ppl` | Weight-only dequant student |
| `delta_ppl` / `ppl_ratio` | Quant degradation |
| `distance.kl_fp_to_q` | Unsloth-style `KL(P_fp ‖ P_q)` |
| `distance.top1_agree` | Argmax agreement |
| `config.apply_counts` | How many W4/W8/dense params replaced |

### Native production CLI (`smolvlm_cli`)

C++ twin under `refft/native/hexagon/cmd/smolvlm/` — full modeling + host ViT +
VISA text. See `VLM_COMPLETENESS.md`.

```bash
tasks/hexagon/v81/sm8850/visa/build_smolvlm_cli.sh
MODEL_DIR=... QUANT_DIR=... TOKEN_IDS=1,2,3 \
  tasks/hexagon/v81/sm8850/visa/run_smolvlm_cli.sh
```

### Python VISA CLI (DSP text decoder — debug / perf)

Requires a running `visa_server` (e.g. port 5599) and an env with
**transformers** (conda `torch`). Do not use dummy token ids.

```bash
# Restart server if prior runs left HTP dirty (kErrBadMem / NaNs)
adb shell 'killall visa_server' || true
adb shell 'cd /data/local/tmp/refft_hexagon_v81_ops/visa && (
  LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. REFFT_HEXAGON_ARCH_VERSION=81 \
  ./visa_server --runtime=htp 5599 >server.log 2>&1 &)'
adb forward tcp:5599 tcp:5599

# First run: host pack WH-I4 (~100s for 32L) + upload page_N.bin to server
PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \
  python -m models.smolvlm.cli \
    --host 127.0.0.1 --port 5599 \
    --layers 32 --new_tokens 24 \
    --prompt "Hello, who are you?"

# Later runs: skip pack, load server bins (qwen3 --no_repack pattern)
PYTHONPATH=… python -m models.smolvlm.cli … --layers 32 --no_repack

# Per-op benches (optimize before full TTFT/TPS)
PYTHONPATH=… python -m models.smolvlm.benches.run_all --host 127.0.0.1 --port 5610
```

**Ops isolation**: all decoder emitters live under `models/smolvlm/ops/` and
depend only on `refft.visa` — **not** `visa_ops` / `refft.ops`. Benches under
`models/smolvlm/benches/` use real SmolVLM workloads (see `benches/README.md`).

Packed bins default to server path
`/data/local/tmp/refft_hexagon_v81_ops/visa/smolvlm_bins/<key>/page_*.bin`
(override `REFFT_SMOLVLM_BIN_DIR` / `--bin_dir`). Host-side
`manifest.json` (weight map + sizes) lives under
`.tmp/smolvlm_bins/` (`REFFT_SMOLVLM_HOST_BIN_DIR` / `--host_bin_dir`).

Geometry notes (Python pads; kernels see aligned widths only):

* H 960→1024, head_dim 64 (native; no RoPE pad to 128)
* SDPA scale `1/sqrt(64)`
* **Linear (default DeepK dual-ACC)**: prefill + decode share dual-interleaved
  WH-I4 (`REFFT_VISA_LINEAR_DEEPK=1`). Writes f16 RM directly (no AH→RM).
  Opt-out strip MMA: `REFFT_VISA_LINEAR_DEEPK=0`. Device gate: `first_token=339`,
  decode **TPS≥31**. Opt-in HVX N-shard: `REFFT_LINEAR=tp` (strip path only).
* **Prefill Linear**: DeepK dual-ACC (default); strip dual-buffer MMA when DeepK off
* **Decode int8-KV SDPA (default)**: HMX `u8i8` Q@K + P@V (`REFFT_SDPA_HMX=1`);
  set `0` for f16-dequant + `DotF16Tile`
* **Native GQA** (15q/5kv, group=3): K/V stay kv-width; multi-col Q batch packs
  `group` Q heads as WH columns → **one** K→AH + MMA per KV head (5 vs 15 QK
  MMAs/layer). Score col-gather via `dma_async_2d`.
* **DSP lm_head + argmax (always)**: HVX `matvec_u8_i8` over int8 codes with
  **HMX-linear dual-buffer rhythm** (`issue #0+#1`, then
  `wait #t + compute #t + issue #(t+2)`). Pack v6:
  `codes || tile-major (f32 nsum_neg || f32 scale)`, tile=2464 (20 tiles).
  Prefill token → `pf_token_out`; decode → `dc_hidden_out`. Host reads **4 B
  only** — no host matvec/argmax path exists.
* Prefill / f16 KV SDPA: f32 scores (`DotF16Tile` + `SoftmaxOnlineMerge`)
* Legacy f16 exp2-gather: `REFFT_SDPA_F16_SCORES=1` (weak on large |Q|)

Numeric checks: `python -m models.smolvlm.scripts.test_visa_numeric --level ops,layer`

**Timing (CLI / `generate`)**

| Metric | Definition |
|--------|------------|
| **TTFT** | Host embed+pack + DSP prefill + first-token **DSP** lm_head argmax |
| **TPS** | Decode loop only (after first token); excludes TTFT and program bind |
| **TPS_dsp** | Same as TPS but only `prog_run` wall time (no host embed) |

**Baseline capture (three cases, every time)**

```bash
# Restarts visa_server before each case (stable FastRPC VA; avoids hang/mmap).
tasks/hexagon/v81/sm8850/visa/run_smolvlm_python_baseline_all.sh
```

| Case | Input | Gate |
|------|-------|------|
| who | prompt `Who are you?` | quality `first_token` |
| c64 | exact 64 chat ids | prefill ≥1600 tok/s |
| c128 | exact 128 chat ids | prefill ≥1630 / TTFT ≤78 ms |

Policy: **restart server per case** (load bins after each restart — required
once the server is killed; avoids FastRPC hang / mmap err=26). Implementation:
`python -m models.smolvlm.scripts.run_python_baseline --cases <one>`.
Exact C=64/128 ids from `build_fixed_prompt_ids` (real chat tokens, no pad_id).
Reports: `reports/hexagon/v81/sm8850/visa/smolvlm_baseline/<stamp>/summary.md`.

### Latest device numbers (v81 sm8850, 2026-08-03, qwen3-aligned decode)

| case | C | first_token | TTFT ms | prefill tok/s | decode tok/s |
|------|---|-------------|---------|---------------|--------------|
| who | 12 | 339 | 15.6 | 770 | **120.2** |
| c64 | 64 | — | 35.1 | 1826 | **97.7** |
| c128 | 128 | — | 68.9 | 1859 | **85.9** |

Source: `reports/.../smolvlm_baseline/20260803_041745/summary.md`.
See `PRODUCTION_DEFAULTS.md` for gates and notes.

### Decode TPS vs context (up to M=4096, flash_i8 prefill+decode)

```bash
# Default ladder stops at 4096 (1 GiB KV still allocated full for max_ctx)
# Multi-chunk: PREFILL_CHUNK_AUTO=128 + flash_i8 cache SDPA; decode flash_i8
tasks/hexagon/v81/sm8850/visa/run_smolvlm_python_decode_tps_ctx_sweep.sh
```

| M | 1 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 3072 | 4096 |
|--:|--:|---:|---:|----:|----:|----:|-----:|-----:|-----:|-----:|
| decode tok/s | **114** | **103** | **103** | **92** | **71** | **50** | 27.7 | 12.3 | 7.4 | 5.6 |
| prefill_ms | 9 | 22 | 34 | 67 | 176 | 398 | 991 | 2909 | 6052 | 10336 |

Report: `reports/.../smolvlm_decode_tps_ctx/20260803_041905/`.

Program registration is outside TTFT so re-runs at the same prompt length are comparable.

**DSP op profile** (PROFILE_MARK aggregate over all layers per decode token):

```bash
python -m models.smolvlm.cli ... --layers 32 --new_tokens 16 \
  --profile --profile_steps 4
```

Regions: `load_io`, `attn_in` (RMS+QKV), `rope`, `kv_export`, `sdpa`, `o_proj`, `mlp`, `final`.

### PyTorch weight integrity (`torch_cli.py`)

Pure-torch path that **does not need VISA/DSP**. Implements packing-equivalent
dequant (`torch_quant_ops.py`) and installs dequantized weights into HF SmolVLM
to prove export packing is not corrupted.

```bash
# conda activate torch
cd refft  # repo root
PYTHONPATH=refft/native/hexagon/python \
  python -m models.smolvlm.torch_cli \
    --fp_repo /workspace/research/projects/reft-ai/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
    --quant_dir /workspace/research/tmp/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8 \
    --prompt "Hello, who are you?" --new_tokens 32 \
    --device cuda --compare_fp --check_weights
```

| Module | Role |
|--------|------|
| `torch_quant_ops.py` | `dequantize_ufixed4x2_per_channel` / `ufixed8` / `QuantWeightLoader` |
| `torch_cli.py` | Load export → dequant → HF generate + optional FP compare |

**Report**: `$QUANT_DIR/torch_cli_report.json` (`verdict`, weight rel-frob by kind,
first-token KL, generate text).

Expected healthy ranges (weight-only PCQ): dense `rel≈0`, W8 median rel `~1e-2`,
W4 median rel `~0.1–0.2`, first-token top1 often agrees with FP.

Eval is **text-only language-path** (calibration prompts); vision tower weights
are still quant-applied when present in the export.

### Env overrides

| Variable | Default |
|----------|---------|
| `MODEL_DIR` | HF SmolVLM2-500M path |
| `OUTPUT_DIR` / `QUANT_DIR` | under `/workspace/research/tmp/…` |
| `DEVICE` | `cuda` |
| `WEIGHT_ONLY` | `0` |
| `PRINT_PLAN` | `0` |
| `MAX_SAMPLES` / `MAX_LENGTH` | `16` / `256` |
| `QUANT_CONDA_ENV` | `torch` |
| `REFFT_VISA_LINEAR_DEEPK` | `1` (DeepK dual-ACC prefill+decode; `0`=strip MMA) |
| `REFFT_SILU_LUT` | `1` (VTCM gather silu on DeepK MLP) |
| `REFFT_PREFILL_CHUNK` | `auto` (≤128 → real length; else **128**) |
| `REFFT_SDPA_CACHE` | `flash_i8` (multi-chunk int8-KV flash; `fused_u8i8` A/B) |
