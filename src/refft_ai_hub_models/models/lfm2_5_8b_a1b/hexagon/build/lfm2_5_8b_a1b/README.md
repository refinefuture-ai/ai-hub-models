# LFM2.5-8B-A1B — Python VISA orchestration

Runs LiquidAI **LFM2.5-8B-A1B** (`Lfm2MoeForCausalLM`) from the Python layer,
mirroring `models/qwen3` / `models/smolvlm`: host only packs weights + embeds;
**all decoder compute is DSP via `visa_server`**. There is no host-CPU forward.

LFM2 is a *hybrid* decoder: 24 layers, each a token-mixer (short causal conv or
GQA attention) + a feed-forward (dense SwiGLU on layers 0–1, sparse MoE on
2–23). See `config.py` for the exact geometry.

## Layout

| file | role |
|---|---|
| `config.py` | hybrid geometry constants + `Lfm25Config` |
| `weights.py` | mmap'd safetensors reader (U8 planar / ufixed4x2 / bf16) |
| `ops/` | **shared ops from `models.qwen3`**; LFM-only MoE + short-conv |
| `benches/` | **new-op microbenches** (`moe_bench.py` before model wiring) |
| `pack_wh.py` / `program_wh.py` | multi-page pack + token-serial program |
| `modeling.py` | VISA orchestration, `create_model` / generate |
| `cli.py` | entry: `python -m models.lfm25.cli` → `visa_server` |

### Op policy (do not violate)

1. **Already proven Tile-IR** (rmsnorm / DeepK linear / silu / residual / quant /
   lm_head / rope / sdpa) → import from **`models.qwen3.ops`** (same as
   `qwen3/modeling.py`). Do not fork.
2. **New LFM kernels** (MoE router / topk SwiGLU, …) live under `ops/` and **must**
   land a bench in `benches/` first (`python -m models.lfm25.benches.moe_bench`).
3. **MoE product paths** (only these; match `moe_bench`):
   * **hmx** → `kHmxFusedMoEExperts` / `FusedOneTokenMoE_HMX_V73` (DeepK, **M==1 only**)
   * **decode** → `kFusedMoEExperts` + EP / `FusedOneTokenMoE_EP_HVX_V73` (**M==1 only**)
   * `PREFILL_CHUNK=128` is the multi-token MoE target; token-serial generate
     still runs M=1 per token (HMX DeepK M=1 on body, HVX-EP on full/decode).
   * Expert bank **classic full-K WH-I8** (no TP col-shard pack in production).

## Run (device)

```bash
# 1) Install visa_server + v73 skel on IQ-9075 (mirrors glm46v install style)
bash refft/native/hexagon/python/models/lfm25/scripts/start_visa_213_v73.sh
# or on-device: sh /tmp/lfm_visa_install.sh after scp

# 2) Client packs multi-page WH-I4 weights and registers a **paged** program
#    (server PagedPipeline + resident_window; not pin-all).
PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \
  REFFT_LFM25_RESIDENT_WINDOW=1 REFFT_NATIVE_MB=8 REFFT_CACHE_MB=8 REFFT_IO_MB=2 \
  python3 -m models.lfm25.cli \
    --host 10.10.0.213 --port 5599 \
    --repo /workspace/research/tmp/LFM2.5-8B-A1B.refft_aimet_pcq_best \
    --new_tokens 2 --prompt "Who are you?" \
    --layers 0,1   # dense smoke
    --layers 3     # single MoE layer (real moe_router + moe_topk_swiglu_u8)
    # omit --layers for full 24 layers
```

Weights must be reachable on the **client** that packs/uploads pages.
Each layer weight page is one pipeline child; `lm_head` is its own final page.
`resident_window` (default 1) is the server-side map ring width (glm46v-style).

**Paging:** pack default 1 GiB → ~2 MoE layers/page (~12 pages total). Token
prefetch dual-map is the usual pipeline path; `REFFT_HEXAGON_PAGED_PEAK1=1`
forces map→launch→unmap when dual ~700 MiB maps blow FastRPC VA.

**Perf (IQ-9075):** MoE top-k microbench ~9–11 ms (i8×i8 HVX vrmpy + gate/up
dual, 4-way fan). E2E decode ~0.14 s/tok (~7 TPS), TTFT ~1.5 s with body
prefill (no lm_head on intermediate tokens). Prior baseline ~0.65 s/tok.
≥20 TPS still needs more MoE BW (HMX / VTCM DMA) or fewer page transitions.

## Engine pieces

Shared with qwen3 (via ProgramBuilder): RMSNorm, RoPE, GQA SDPA, int8/int4
linear, SiLU-mul, residual, tied lm_head + argmax.

LFM-specific (engine IR, not host):

1. **Short causal depthwise conv** — composed from existing vzip + linear (no
   new opcode); history ring lives in IO/cache.
2. **Sparse MoE** — `kMoeRouterFp16` + expert SwiGLU dispatch opcode in
   `engine/htp/ir/moe_*` (see `PORT_PLAN.md`).


## Full-model decode on IQ-9075 213: blocked by one page, measured 2026-08-10

`models.lfm25.cli` works — it packs, registers 24 layers plus lm_head, and
decodes — but not with all 24 layers on this device.

What runs:

```
--layers 0,1   (dense/short-conv)   weight pages 60 MiB + 254 MiB (lm)
                                     TTFT 146.6 ms (prefill n=13)
                                     decode 8 tokens in 0.21 s = 26 ms/token
```

What does not, and exactly why:

| layers | page 1 | result |
|---|---|---|
| 0,1 | 60 MiB | runs |
| 2 (one MoE layer) | 342 MiB | `weight mmap failed ... err=1` |
| 2,3 | 688 MiB | same |
| all 24 | 782 MiB | same |

The lm page is 254 MiB and maps, so the FastRPC mapping ceiling on this image is
between 254 and 342 MiB. `err=1` is EPERM, not ENOMEM, and the host had ~30 GB
free — this is a DSP-side mapping limit, not memory pressure.

`REFFT_LFM25_PAGE_LIMIT_MIB` cannot work around it: the packer cannot split a
single layer across pages, and one MoE layer alone needs 341.8 MiB —

```
RuntimeError: layer 2 alone needs ~341.8 MiB > PAGE_LIMIT 192 MiB
```

So the resident-window ring (`REFFT_LFM25_RESIDENT_WINDOW`, default 1) does not
help either: the granularity it rotates is already one page, and one page is
already one layer.

Unblocking full-model TPS therefore needs sub-layer page granularity — an MoE
layer split by expert group, so each page is under ~254 MiB — or a larger DSP
mapping. It is a packing/granularity change, not a kernel one.

Meanwhile the dominant per-token cost IS measurable in isolation and does meet
the bandwidth target: `lfm25_moe/run_moe_bench.sh` puts the expert GEMMs at
49.8-56.5 GB/s (gate/up/down), 1.01 ms/token best of six runs. See
tasks/hexagon/v73/IQ-9075/visa/README.md for the measurement protocol and why
single runs are not usable.
