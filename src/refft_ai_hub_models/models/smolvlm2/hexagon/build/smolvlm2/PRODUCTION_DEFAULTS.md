# SmolVLM production defaults vs env overrides

## Rule (non-negotiable)

| Kind | Role |
|------|------|
| **In-code constants / default branches** | **Production**. Always the performance-optimal schedule measured on target (sm8850). |
| **`REFFT_*` / CLI env** | **Temporary A/B only**. For sweeps, regressions, debug. Must not be required for ship. |

1. **Unset all `REFFT_*` must be the production config.**
2. Promoting an experiment → change the **default constant** in source, do not leave “set env in launch script” as the product path.
3. Prefill and decode use **separate Python emit entry points** so decode experiments cannot regress prefill (≥1600 tok/s @ C=64 gate).

## Production defaults (device-calibrated)

### HMX linear N-chunk (`hmx_u8i4_mma.py`)

| Path | Default pick order | Typical SmolVLM |
|------|--------------------|-----------------|
| Prefill single linear | **16 → 10 → 8…** | Q=10, o/down=16 |
| Prefill gate\|\|up pair IL | **10 → 8…** | nchunk=10 |
| Decode single linear | **16 → 10 → 8…** | classic dual-buffer |
| Decode dual-chunk IL | **off** | `REFFT_DECODE_DUAL_CHUNK_IL=1` experiment only |
| Decode pair IL (K\|\|V, gate\|\|up) | **off** | quality risk on M=1 |

Override for tests: `REFFT_HMX_NCHUNK=<int>|auto`.

### SDPA / linear mode

| Setting | Production default |
|---------|-------------------|
| Prefill linear | **DeepK dual-ACC** (`REFFT_VISA_LINEAR_DEEPK=1`) over dual-interleaved WH-I4 → f16 RM |
| Decode linear | **DeepK dual-ACC** (same dual WH pack as prefill; no AH→RM transpose) |
| Prefill SDPA (first chunk) | **`flash_hmx`** Scratch f16 (`sdpa_flash_fp16`); C&lt;32 falls back to `fused_fp16` |
| Prefill SDPA (multi-chunk / cache) | **`flash_i8`** over int8 KV (`REFFT_SDPA_CACHE=flash_i8` default; A/B `fused_u8i8`) |
| Prefill chunk auto | **128** (`PREFILL_CHUNK_AUTO`; flash_i8 is O(1) VTCM in kv_len) |
| Silu | VTCM gather LUT (`REFFT_SILU_LUT=1`) on DeepK MLP epilogue |
| DSP lm_head | **always** (no host path; scratch budget leaves DeepK VTCM tail) |

Opt-out A/B: `REFFT_VISA_LINEAR_DEEPK=0` → strip-major dual-buffer MMA prefill+decode (old path).

## Prefill / decode ownership

```text
Prefill (DeepK default):
  emit_linear_qkv_u8i4_deepk / emit_linear_gate_up_u8i4_deepk
  emit_linear_u8i4_deepk_dualacc  (mblock-row blocked)

Prefill (strip A/B):
  emit_linear_qkv_u8i4 / emit_linear_gate_up_u8i4
  LinearHmxU8I4Mma  (dual-chunk when M>1)

Decode (DeepK default): same dual WH pack + DeepK dual-ACC → f16 RM
Decode (strip A/B):     emit_linear_*_decode / LinearHmxU8I4MmaDecode
```

## Gate metrics (do not confuse)

| Metric | Meaning |
|--------|---------|
| Prefill **C=64** tok/s | Throughput target (**≥1600**) |
| Prefill **C=128** tok/s | Throughput target (**≥1630** ⇔ TTFT ≤78 ms) |
| Prefill short **C≈12** | Lower tok/s is normal (under-filled HMX band) |
| Decode tok/s | After first token (**≥31**) |
| first_token | Prefill quality sentinel (339 on `Who are you?`) |

## Device baseline (v81 sm8850, 2026-08-03 qwen3-aligned decode)

Config: **32L**, DeepK dual-ACC, `REFFT_LINEAR=hmx`, `REFFT_SDPA_PATH=flash_hmx`,
decode **flash_i8** over int8 KV (qwen3-aligned orchestration), DSP lm_head always.
Capture: `tasks/hexagon/v81/sm8850/visa/run_smolvlm_python_baseline_all.sh`
(restart `visa_server` before each case). Report:
`reports/hexagon/v81/sm8850/visa/smolvlm_baseline/20260803_041745/`.

| case | C | first_token | TTFT ms | prefill tok/s | decode tok/s | gate |
|------|---|-------------|---------|---------------|--------------|------|
| who | 12 | **339** | 15.6 | 770 | **120.2** | quality OK |
| c64 | 64 | 1205 | 35.1 | **1826** | **97.7** | prefill ≥1600 ✓ |
| c128 | 128 | 1962 | **68.9** | **1859** | **85.9** | prefill ≥1630 / TTFT≤78 ✓ |

Notes:

* who: quality gate is `first_token=339`
* who text: `I am a human being, a being with a mind, a body, and`
* c64/c128 `first_token` is not the quality gate (synthetic long chat ids)
* decode **≥31** on all three; short-ctx decode ~2× vs fused_u8i8 era (~66→120)

## Decode TPS / prefill ms vs context (v81 sm8850)

KV full-capacity from **1 GiB** all-layer budget → theoretical max_ctx **49344**.
Ladder hard-cap **M=4096**, `REFFT_PREFILL_CHUNK=128`, flash_i8 multi-chunk +
flash_i8 decode.

### Flash dual-buffer SDPA (2026-08-03)

`flash_attention_f16.h`: VTCM K0|K1 + V0|V1 ping-pong. **L2Fetch ≠ dual-buffer**
— L2Fetch only warms DDR; dual-buffer materialises the next f16 tile on a
role-pool HVX while main runs HMX QK/PV on the current tile. LoadKT(next) is
posted *before* QK and drained *after* PV (full HMX window); Softmax || LoadV
on separate role threads. See header “DUAL-BUFFER DESIGN”.

| M (ctx) | prefill before dbuf | **after dbuf+pipeline** | decode tok/s |
|--------:|--------------------:|------------------------:|-------------:|
| 512 | 398 | **~388** | **~46** |
| 1024 | 991 | **~936** | **~28** |
| 2048 | 2909 | **~2613** | **~11** |
| **4096** | **10336** | **~6520** | **~6.7** |

Pipeline adds: LoadV before QK; Softmax row fan thr2/3; m/l under LoadV.
Short gates: who first=339; c64 pf~1850; c128 pf~1915 / TTFT~67 ms.

### Online causal mask (2026-08-03)

VISA `ExecSdpaFlashI8` / `ExecSdpaFlashFp16` no longer materialise a
`f16[C][align(kv_len,64)]` causal table in VTCM. Softmax keeps
`ki + lane ≤ base_pos + qi` (unsigned halfword iota) when `mask == nullptr`.
Arena: `allocate_mask=false` → FA tiles start at the first 4 KiB-aligned
boundary (frees ~1 MiB at C=128, kv=4096 for dual-buffer tiles / larger Bc
on long-ctx or tight Scratch-tail arenas).

| check | result |
|------:|:-------|
| who first_token | **339** (parity) |
| M=4096 prefill | **~6592 ms** (parity with dbuf ~6520; late-chunk ms unchanged → Bc already not mask-starved on this VTCM budget) |
| M=4096 decode | **~7.6 tok/s** |
| report | `reports/.../smolvlm_decode_tps_ctx/20260803_050816/` |

### FindChunkSize min-blocks + causal kv_end (2026-08-03)

1. **`FindChunkSize`**: search (Br,Bc) under VTCM to minimise
   `ceil(qo/Br)*ceil(kv/Bc)` (ties → larger Br·Bc, then larger Br). Replaces
   “max Br then max Bc”, which can starve Bc when GQA Br' hits `kMaxGBr` and
   VTCM is tight (e.g. G=3, ~512 KiB: 77×128 / 64 blocks → 44×320 / 39).
2. **Causal `kv_end`**: online causal Q-row block only streams
   `j < min(kv_len, base_pos+ir+n_rows)` — drops fully-masked trailing KV
   blocks (helps short ctx / multi-Br; multi-chunk late history still dominates).

| check | result |
|------:|:-------|
| who first_token | **339** |
| M=4096 prefill | **~6552 ms** (parity ~6520–6592; FA arena already large enough that
  min-blocks ≈ old Br-first plan) |
| report | `reports/.../smolvlm_decode_tps_ctx/findchunk_20260803_051536/` |

**Wall-time split (chunk=128 ladder, rough fit):** per-chunk
`T ≈ T_fixed(~69 ms linear/overhead) + T_sdpa·kv_len` with
`T_sdpa≈0.069 ms/token` over 32L → SDPA ~⅔ of M=4096 prefill, fixed ~⅓.

### FlashPhase profile (2026-08-03)

Script: `tasks/.../visa/profile_smolvlm_sdpa_flash_phases.sh`  
(standalone Scratch-f16 FA, GQA 15/5, hd=64, SoftmaxPoly).

| C | kv | wall ms | **Softmax %FA** | QK+PV %FA | LoadKT %FA |
|--:|--:|--------:|----------------:|----------:|-----------:|
| 128 | 128 | ~2.5 | **~58%** | ~1.5% | ~3% |
| 128 | 4096 | ~7.3 | **~90%** | ~2% | ~3% |
| 128 | 4096 base=3968 | ~7.1 | **~90%** | ~2% | ~3% |

Notes:

* HMX QK/PV is already cheap; dual-buffer hid Load well (LoadV submit ~1%).
* Softmax phase includes Softmax + m/l/diag + residual LoadV wait.
* **SoftmaxFast (vgather LUT) A/B regressed** wall ~7.3 → ~12.5 ms @kv=4096;
  production stays SoftmaxPoly until gather path is proven.
* Next Softmax work: fewer Exp2 ops (mask-skip dead lanes earlier), better
  poly, or a *working* LUT — not more Br/Bc search.

Enable FA phases on full-model prefill: `profile=True` now sets
`engine_timing` on flash_i8/flash_hmx; read slots `PROF_FA_BASE..+7`.

### Earlier ladder (pre dual-buffer, still useful for decode TPS curve)

Report: `reports/.../smolvlm_decode_tps_ctx/20260803_041905/`.

| M (ctx) | prefill_ms | decode ms/tok | **decode tok/s** |
|--------:|-----------:|--------------:|-----------------:|
| 1 | 9.2 | 8.8 | **114.1** |
| 32 | 22.1 | 9.7 | **103.5** |
| 64 | 33.7 | 9.7 | **103.3** |
| 128 | 66.9 | 10.9 | **91.8** |
| 256 | 176 | 14.1 | **71.0** |
| 512 | 398 | 19.8 | **50.4** |
| 1024 | 991 | 36.1 | **27.7** |
| 2048 | 2909 | 81.5 | **12.3** |
| 3072 | 6052 | 134.6 | **7.4** |
| 4096 | 10336 | 179.8 | **5.6** |

Notes:

* Decode = **1 step** after prefill first-token (`max_new=2`)
* Decode ≥31 through **M≈512** (was ~256 with fused_u8i8)
* Prefill multi-chunk still ~10–25× faster than old fused_u8i8@chunk64
* Dual-buffer hides load/dequant only; attention FLOPs still \(O(C^2)\)
