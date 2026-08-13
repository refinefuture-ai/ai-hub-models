# Qwen3-4B 1×HTP slow ops (IQ-9075, 2026-08-13)

Runtime: `refft-hexagon 0.6.5.dev682+g9833e0505`, vm `:5599`, world_size=1.
Bench log captured from shipped `qwen3_4b` benches + `scripts/prefill.sh`.
Official 1× context (not a substitute): `reports/runs/20260813_010614.json`
C=64 334.56 tok/s (191.3 ms), C=128 400.33 tok/s (319.7 ms),
Who-are-you TTFT 126.78 ms / TPS 20.40 / TPOT 49.02 ms.

Isolated `ctx.run` pays FastRPC RTT (~1.05 ms). DSP `PROF_COMPUTE` is often
10–15× the AP wall on DeepK linears (gate M=1: 19.96 ms DSP vs 1.27 ms AP).
Findings below use the **DSP median** from the shipped bench/prefill path
and cite AP wall when the two disagree.

## Findings

### F1. HMX strip MMA (non-DeepK fallback) 3–6× slower than DeepK — prefill
Issue: https://github.com/refinefuture-ai/refft/issues/17
- Phase: prefill (also decode HMX strip)
- Measured (`bench_linear_deepk --bench`):
  - gate M=64: base 62.87 ms vs DeepK 19.95 ms (3.15×)
  - gate M=128: base 122.13 ms vs DeepK 20.30 ms (6.02×)
  - 7-proj sum M=128: base 437.62 ms vs DeepK 89.17 ms (4.91×)
- Basis: same harness, same weights; DeepK is the product prefill emit
  (`emit_linear_u8i4_deepk_dualacc`). Official C=128 is 320 ms / 36L.
  Strip MMA at 122 ms/proj cannot be the live path; `REFFT_VISA_LINEAR_DEEPK=0`
  would destroy official prefill.
- Cause: strip-major dual-buffer MMA does not hide weight DMA; DeepK dual-ACC
  does. Documented in KERNEL_AUDIT §2 (DMA overlap / XOP).

### F2. SiLU×mul 103.55 ms at M=64 vs residual 1.11 ms — prefill+decode
Issue: https://github.com/refinefuture-ai/refft/issues/18
- Phase: both. Product prefill uses `SiluMulBuilder(variant=f16)`.
- Measured (`scripts/prefill.sh`, same 8 MiB `ProgramBuilder` harness):
  - M=1: 2.40 ms
  - M=12: 20.00 ms
  - M=64: **103.55 ms** (residual same run: **1.11 ms**, ~93×)
- `bench_silu_mul`: SiluMul_m1_w9728 2143.4 us; SiluMulQuant 2404.4 us.
- Basis: official 1× C=64 is 191.3 ms for the whole 36-layer model. Isolated
  SiLU at 103 ms is a relative miss vs residual in the same harness, not a
  claim that product C=64 pays 103 ms × 36.
- Not a kernel/frame limit: the M=128 `silu_all16` overflow
  (`7471104+2490368 > 8388608`) is this isolated `case_silu` packing three
  full f16 planes (out/gate/up = 3 × 128 × 9728 × 2 = 7 471 104 B) into the
  8 MiB bench scratch, then the op staging another 2 490 368 B. Official
  C=128 prefill is 400.33 tok/s, so product generate does not hit that
  overflow.
- Cause: 5-op VMAP/VZIP chain (KERNEL_AUDIT §3) vs C++ single
  `SiluMulFp16` worker.

### F3. RMSNorm-heads 12.69 ms at M=64 (32 serial 128-wide norms) — prefill
Issue: https://github.com/refinefuture-ai/refft/issues/19
- Phase: prefill (q_norm); decode m=1 is 872 us (`prefill.sh`).
- Measured (`scripts/prefill.sh`):
  - M=1: rmsnorm H 552 us, q_heads 872 us, k_heads 972 us
  - M=64: H 5.42 ms, q_heads **12.69 ms**, k_heads 3.78 ms
  - M=128: H 10.28 ms, q_heads **24.84 ms**
- Basis: q_heads is 32 × 128 vs one 2560-wide hidden. At M=64 heads cost
  2.3× the full hidden RMS. `emit_rmsnorm_heads` still loops heads.
- Cause: per-head dispatch instead of a fused native rmsnorm over the Q
  plane (KERNEL_AUDIT / rmsnorm.py comment: native op when width%64==0).

### F4. RoPE Q 11.49 ms at M=64 vs residual 1.11 ms — prefill
Issue: https://github.com/refinefuture-ai/refft/issues/20
- Phase: prefill. `scripts/prefill.sh` RopeBuilder / `bench_rope` m=1 804.9 us.
- Measured: rope_q M=1 431 us, M=12 2.45 ms, M=64 **11.49 ms**, M=128 22.44 ms.
- Basis: Q plane is 32×128=4096 f16 vs residual 2560 f16. ~1.6× bytes but
  ~10× time at M=64. Scales linearly with M (almost 2× from 64→128).
- Cause: RoPE is a many-op VMAP/table path, not a single HVX worker
  (KERNEL_AUDIT: glue tax).

### F5. Prefill SDPA flash_hmx 46.77 / 103.00 ms; decode fused_u8i8 1.14–10.6 ms
Issue: https://github.com/refinefuture-ai/refft/issues/21
- Phase: prefill `SDPA_PATH_FLASH_HMX`; decode product `SDPA_PATH_FUSED_U8I8`.
- Prefill measured (`scripts/prefill.sh` sdpa_flash_fp16):
  - M=1: 4.64 ms
  - M=12: 13.09 ms
  - M=64: **46.77 ms**
  - M=128: **103.00 ms**
- Decode measured after packing `K_u8|K_sc|V_u8|V_sc` (270336 B) + scale refs
  (`bench_sdpa.py` / same emit as `bench_all_ops`, IQ-9075 1×, 2026-08-13T09:30Z):
  - pos=1: **1141.1 us**
  - pos=16: **2237.5 us**
  - pos=64: **5989.3 us**
  - pos=127: **10625.5 us**
  Same clocks from the `bench_all_ops` emit: 1.16 / 2.27 / 5.94 / 10.65 ms.
  Earlier `k.nbytes=131072` / `kv_int8=False` rejects were the **pre-fix
  harness** (undersized K plane, no scale refs). Current benches construct
  the pack and run.
- Basis: official C=64 is 191 ms / 36L ≈ 5.3 ms/layer. Isolated flash 46.77 ms
  is 9× that layer budget. Decode fused_u8i8 at Who-are-you length (pos≈16)
  is 2.24 ms isolated vs 49 ms official TPOT; at cap-1 (pos=127) 10.6 ms
  would be SDPA-bound if billed as wall (10.6 × 36 ≈ 382 ms).
- Cause: flash_hmx isolated cost grows ~linear in M (not the C++ streaming
  q-head kernel). fused_u8i8 decode grows with `pos` (~9× from pos=1 to 127).

### F6. Decode HVX column-proj TP 13–31 ms/proj vs DeepK 9–20 ms — decode
Issue: https://github.com/refinefuture-ai/refft/issues/22
- Phase: decode. `bench_linear.py` LinearDecode_* (emit_linear_u8i4_tp).
- Measured DSP median:
  - q 13.17 ms, kv 6.81 ms, o 14.26 ms, gate **24.98 ms**, down **30.55 ms**
  - DeepK m=1 (same machine): q 9.44, kv 3.8, o 9.55, gate 19.96, down 20.24
- Basis: official TPOT 49.02 ms for 36 layers + lm_head. A single HVX-TP
  down at 30.55 ms already exceeds the whole-token budget unless PROF is
  inflated the same way as DeepK (AP wall ~1.4–1.8 ms). Even then HVX-TP is
  slower than DeepK on every shape. Product modeling emits DeepK for decode
  too; this path is still in the shipped decode emitter (`emit_linear_u8i4_tp`).
- Cause: KERNEL_AUDIT §2 — RM HVX GEMV, u8 zp128 act, f32 wscale, weak DMA
  overlap vs DeepK dual-ACC.

### F7. broadcast_act I=9728 is 7.66 ms decode glue
Issue: https://github.com/refinefuture-ai/refft/issues/23
- Phase: decode. `bench_all_ops` broadcast_act_k2560 2.24 ms, k9728 **7.66 ms**.
- Basis: I/H = 3.8; time ratio 3.4. Official 49 ms/tok. 7.66 × 36 = 276 ms
  if additive — so either billed cycles are inflated or this glue is a top
  decode tax when the MLP down quant path broadcasts K=9728.
- Cause: `broadcast_act_u32` materialises a VTCM broadcast of the i8 act
  for HVX TP; width=9728 is a large DMA+shuffle.

### F8. Isolated lm_head f32×i8 ≈ 20 µs/row → ~2.8 s / 151936 vocab
Issue: https://github.com/refinefuture-ai/refft/issues/24
- Phase: decode (once per token). `bench_lm_head.py` fit.
- Measured: V=8192 tile=256 → 160.5 ms; linear fit full vocab **~2775–3112 ms**.
  Thread/tile sweep does not help (all ~2.8–3.3 s).
- Basis: official TPOT 49 ms. Product pack is tile-major vrmpy
  (`emit_lm_head_argmax_vrmpy` / pack-v6), not this f32×i8 planar bench.
  The shipped `emit_lm_head_argmax` path is still ~20 µs/row.
- Cause: HMX-linear dual-buffer over the full vocab with f32 hidden × i8
  codes; no useful TP (thr=1..4 same us/row).

## Not filed as separate issues
- DeepK AP wall ~1.2–1.5 ms/proj is consistent with a ~50 GB/s DMA bound
  on ~12 MB MLP weights; official 20.4 TPS is near that ceiling.
- First pin-all `mmap err=1` is already issue #13.
