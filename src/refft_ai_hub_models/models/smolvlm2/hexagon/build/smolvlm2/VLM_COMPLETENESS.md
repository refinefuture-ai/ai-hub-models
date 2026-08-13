# SmolVLM as a full VLM — status and ownership

## Absolute rule

**Native `cmd/smolvlm` must fully mirror Python `modeling_smolvlm.py`.**

No alternate linear schedule, no planar Quant+PackActToAh, no MHA expand as a
“C++ workaround”. If Python Tile-IR does X, native emits X (same opcodes,
same AH contract, same nchunk defaults). Divergences are bugs.

## Split of responsibility

| Layer | Role |
|-------|------|
| **Python** (`models/smolvlm/`) | Debug / perf / numeric; full ViT; HF preprocess; DSP text via VISA Tile-IR |
| **Native** (`cmd/smolvlm/`) | Production CLI; same modeling semantics; host ViT; VISA text |

## Tile-IR contract (Python = native)

```text
RMSNorm
  → Quant(U8_PER_TOKEN_AH)     # AH producer — never PackActToAh
  → MMA HMX u8i4 dual-buffer   # emit_linear_u8i4_mma / linear_hmx_u8i4_mma.h
  → TransposeAhToRm            # only at RoPE/SDPA/residual boundary
  → RoPE / SDPA / residual
MLP:
  Quant AH → gate/up MMA → SiluMulQuantAh → down MMA → residual
```

Prefill nchunk default pick: **16 → 10 → …** (C=64 ≥1600 path).  
Decode: separate emit (`EmitLinearU8I4MmaDecode`), dual-chunk IL off by default.

## Implemented

- [x] True GQA (group=3 via `FindUintDivMagic` in SDPA)
- [x] Quant `kU8PerTokenAh` + `MmaHmxU8I4` + `TransposeAhToRm` + `SiluMulQuantAh` on C++ builder
- [x] `linear_hmx_u8i4_mma.h` twin of Python `hmx_u8i4_mma.py` (strip + nchunk)
- [x] `program_builder.h` restructured to Python layer loop
- [x] Multi-chunk prefill + DSP planar lm_head
- [x] Host ViT + embed inject

## Device status (v81 sm8850)

| Run | Result |
|-----|--------|
| 2L C=14 | first=537, runs; decode weak |
| **32L C=14** | **first_token=339** (matches Python quality gate!) prefill≈74 tok/s (short C), decode≈17 tok/s but **continuation stuck on 253** |
| 32L C=64 | not yet (need longer prompt / pad for throughput ≥1600 gate) |

## Remaining parity gaps (must close)

- [x] Pair IL schedule for K\|\|V and gate\|\|up (prefill M>1)
- [ ] Decode quality: 32L first=339 OK, then token 253 loop — debug KV/pos/lm_head
- [ ] Prefill epi thr-fan (`launch_group`) like Python P0a
- [ ] DSP lm_head pack-v6 tile-major sideband + vrmpy dual-buffer
- [ ] C=64 prefill throughput gate (≥1600 tok/s)
- [ ] Native tokenizer / HF chat template
- [ ] PNG/JPEG + multi-tile HF vision

## Build / run

```bash
tasks/hexagon/v81/sm8850/visa/build_smolvlm_cli.sh
# push skel both names: librefft_hexagon_v81.so + librefft_hexagon_skel_v81.so
LAYERS=2 TOKEN_IDS=... tasks/hexagon/v81/sm8850/visa/run_smolvlm_cli.sh
```
