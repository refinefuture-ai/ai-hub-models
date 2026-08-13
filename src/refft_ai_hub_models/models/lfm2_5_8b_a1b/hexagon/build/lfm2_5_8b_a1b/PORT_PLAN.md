# LFM2.5-8B-A1B DSP engine port — design & plan

Goal: `models.lfm25.cli` runs LFM2.5-8B-A1B on the device VISA engine only,
orchestrated from Python like `models/qwen3` / `models/smolvlm`. **No host-CPU
forward path.** Device target: `root@10.10.0.213` (iq-9075-evk, v73).

## Execution model

Whole decoder unrolled into VISA program images (prefill + decode, multi-part
paged weights), built with `ProgramBuilder`, reading weight pages — same
control plane as qwen3. Host embeds tokens and packs weights; DSP runs the
24-layer hybrid decoder + tied lm_head argmax. Numeric checks use the engine
**ref interpreter** (`engine/ref/interpreter.h`) and isolated op unit tests —
never a numpy model forward.

## What is already engine-addressable (reused unchanged)

RMSNorm, dynamic int8 quant, Linear U8/U4 (+ PrefillM), SiLU-mul, elementwise
`vzip` MUL/ADD, RoPE fp16, GQA SDPA, tied lm_head + argmax, DMA moves, GPR ALU.
Attention layers (6) and dense-FFN layers (0,1) are essentially the qwen3 path
with LFM dims (H=2048, head_dim=64, kv_heads=8, rope θ=5e6, out_proj naming).

## Short conv block (18 layers) — ZERO new opcodes

Composed in `modeling.py` from existing ops:
1. `operator_norm` RMSNorm → dynamic quant.
2. `conv.in_proj` linear H→3H → fp16 `[3H]`; split B/C/x by offset.
3. `Bx = B * x` via `vzip MUL`.
4. 3-tap depthwise causal FIR as 3×`vzip MUL` + 2×`vzip ADD` (tap-major ker).
5. History ring `[3][H]` in IO/cache; shift by DMA each token.
6. `y = C * conv_out` → quant → `conv.out_proj` → residual.

## MoE block (layers 2–23) — engine opcodes only

1. `ffn_norm` RMSNorm → dynamic quant.
2. `feed_forward.gate` linear H→32 (existing linear).
3. **`kMoeRouterFp16`** (landed): sigmoid + expert_bias top-k → ids/weights.
4. **Expert SwiGLU dispatch** (engine op, not host loop): DMA expert
   w1/w3/w2 by id×stride into VTCM scratch, linear → silu_mul → linear,
   scale by router weight, accumulate top-k into mix. Must live under
   `engine/htp/ir/moe_*` with dispatch + ref interpreter golden.

Correctness-first: U8-planar expert linears; WH/HMX later.

Dense FFN (layers 0,1): SwiGLU intermediate 7168 on the same linear stack.

## modeling.py structure (mirrors qwen3)

`Lfm25Config` + `Layout`/`make_layout` + `pack_weights` (U8/scale pages, expert
repository, conv-kernel repack, tied lm_head) + `build_prefill_program` /
`build_decode_program` (hybrid per-layer) + `Lfm25VisaModel` + `create_model`.

## Milestones

- **M2a** `kMoeRouterFp16` + isolated numeric test. (done)
- **M2b** MoE expert dispatch engine op + ProgramBuilder + ref golden.
- **M3a** weight packing + Layout; attention + dense program emit.
- **M3b** full 24-layer prefill/decode (paged parts, resident_window=2).
- **M3c** device bring-up on 213 (skel + visa_server + cli generate).
