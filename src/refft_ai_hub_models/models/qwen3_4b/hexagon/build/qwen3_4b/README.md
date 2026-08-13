# Qwen3 VISA modeling (SmolVLM-style)

Python-side **Qwen3-4B** text decoder on VISA, rebuilt to match
`models/smolvlm/modeling_smolvlm.py`:

* host WH-I4 pack + embed / RoPE / γ IO
* single prefill+decode programs (chunked prefill, default chunk=64)
* Prefill linears only (`REFFT_VISA_LINEAR_DEEPK`, default **on**):
  * native HMX **DeepK + dual-ACC** over dual-interleaved WH-I4 → f16 RM
  * set `=0` for strip-major dual-buffer MMA prefill
  * **Decode is not touched** by this flag
* Prefill SDPA: flash_hmx / fused_fp16 (hd=128; C&lt;32 forces fused_fp16)
* Decode profiles (`REFFT_DECODE_PROFILE`) — unchanged:
  * `hmx` (default) — AH dual-chunk M=1 + fused_u8i8 SDPA
  * `cli_fast_v063` — HVX column-proj + XOP (switches pin-all to **RM** after
    prefill; works with DeepK dual prefill pack)
* DSP lm_head (tied embed, vrmpy argmax)
* Qwen3 extras: `q_norm` / `k_norm` after QKV

## Layout

| path | role |
|------|------|
| `config.py` | Geometry constants (H=2560, heads=32/8, I=9728, …) |
| `ops/` | Self-contained VISA-only ops (independent SmolVLM copy) |
| `modeling.py` | Layout / pack / `build_*_program` / `create_model` / generate |
| `cli.py` | Inference entry (`python -m models.qwen3.cli`) |
| `benches/` | Per-op microbenchmarks |

**Rule:** operators used by modeling live under `models/qwen3/ops/` and depend
**only on VISA** (`refft.visa`). Do **not** import `visa_ops`, `refft.ops`, or
`models.smolvlm`.

## Inference

```bash
# visa_server on IQ-9075 :5599
PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \
  REFFT_LINEAR=hmx REFFT_SDPA_PATH=flash_hmx \
  REFFT_PREFILL_CHUNK=64 \
  python3 -m models.qwen3.cli \
    --host 10.10.0.151 --port 5599 \
    --repo /workspace/research/tmp/qwen3_4b_instruct_2507_w4a16_pcq_safetensors \
    --layers 36 --new_tokens 16

# cli_fast_v063 decode (v0.6.3 AppendLayer / ~20 TPS target)
REFFT_DECODE_PROFILE=cli_fast_v063 \
  python3 -m models.qwen3.cli ... --decode_profile cli_fast_v063

# Golden (Who are you?): first_token=40  (DSP lm_head only; no host argmax)
```

Environment:

| var | default (from constants) | meaning |
|-----|---------|---------|
| `REFFT_DECODE_PROFILE` | `hmx` | `hmx` or `cli_fast_v063` (HVX column-proj) |
| `REFFT_VISA_LINEAR_DEEPK` | `1` | Prefill DeepK dual-ACC + dual WH pack (`0` = strip MMA) |
| `REFFT_LINEAR` | `hmx` | Tile-IR HMX MMA (HMX profile only) |
| `REFFT_SDPA_PATH` | `flash_hmx` | Prefill flash; decode → fused_u8i8 |
| `REFFT_PREFILL_CHUNK` | `auto` | multi-chunk size (auto→64) |
| `REFFT_TP_THREADS` | `4` | cli_fast_v063 linear ranks |
| `REFFT_VM_NO_XOP_PREFETCH` | unset | set to disable XOP weight handoff |
| `REFFT_NATIVE_MB` | `NATIVE_ARENA_BYTES` (64) | program-image arena only |
| `REFFT_CACHE_MB` | layout need (cap 896 MiB) | client CACHE page |
| `REFFT_IO_MB` | layout need (cap 128 MiB) | client I/O page |

Token ids always come from **DSP vrmpy lm_head+argmax**. Host argmax is deleted.

**FastRPC VA — client owns all pages** (cap 4 GiB / plan 3.5 GiB).  
`create_model` always calls `runtime_config` **before** any alloc; server does
**not** create default pages.

| resident | constant | size |
|----------|----------|-----:|
| 3× weight pin-all | pack `PAGE_LIMIT` spill | ~2.1 GiB |
| CACHE page | `CACHE_PAGE_BYTES` | 1.0 GiB |
| I/O page | `IO_PAGE_BYTES` | 128 MiB |
| NATIVE arena | `NATIVE_ARENA_BYTES` | 64 MiB |
| **total** | | **~3.3 GiB** |

Embed is **host-only** (no DSP map).

## Benches

```bash
cd refft/native/hexagon/python/models/qwen3/benches
./run_all.sh --smoke
```

## KNOWN BROKEN: prompts longer than 16 tokens

`build_prefill_program` produces a zero logit vector for **C >= 17**. Measured
on v81/sm8850, 36 layers, `--ids` of a repeated token so the only variable is
the count:

| C | first_token | rest |
|---|---|---|
| 12 | 40 | correct sequence |
| 16 | 50994 | plausible |
| **17** | **0** | all zero |
| 18, 20, 24, 27, 32 | 0 | all zero |

**NOT INTRODUCED BY THE 2026-08-06 REFACTORS.** Verified on a worktree at
`2fcdac1e7`, the commit before that day's first change: C=20 is all-zero there
too. The bug predates the HMX template work, the per-projection engine
counters and the prefetch plumbing.

WHERE IT IS NOT: the DeepK VTCM tail. That was the first hypothesis, because
the frame high-water grows with C and the tail shrinks with it (C=16 →
2260992 B, C=32 → 2195456 B). But the widest K in the program needs 1581056 B
at slots=3, and both tails clear it. Starvation is ruled out by arithmetic, not
by guessing.

The boundary is 16, which matches nothing structural in this path: the HMX
m-block is 64, the WH tile is 32, KV_TILE is 128. Whatever assumes 16 is not
one of those.

**IT IS NaN, NOT A MISSING WRITE.** With `REFFT_HOST_ARGMAX_CHECK=1
REFFT_QWEN3_DUMP_LAST_NORM=1` (both needed -- the first prints, the second is
what puts the final-norm row in `pf_in` at all):

    C=16   dsp_tok=50994  host_tok=50994  h_norm=46.5241  h_nonzero=2560/2560
    C=17   dsp_tok=0      host_tok=0      h_norm=nan      h_nonzero=2560/2560

The DSP and the host agree on 0, and they agree because the hidden state is
NaN and argmax of NaN lands on index 0. The buffer is fully written
(2560/2560 non-zero), so nothing was skipped. **lm_head is not the bug** -- it
faithfully reduces a NaN vector.

That also explains the depth shape above: a NaN entering the residual stream
propagates, so one layer still produces a token, four have poisoned the KV that
decode reads, and thirty-six have lost the final hidden too.

DEGRADES WITH DEPTH, which is the other half of the shape:

| layers | C=20 result |
|---|---|
| 1 | 77928, then repeats -- prefill and decode both produce something |
| 4 | 91057, then all zero -- prefill survives, decode does not |
| 36 | 0 from the first token -- prefill is gone too |

So decode breaks before prefill does as depth grows, which points at the KV
cache prefill writes rather than at the logits it returns.

WHY IT WAS INVISIBLE: every golden test and every performance number in this
tree uses the default 12-token prompt. The 2026-08-06 decode measurements
(22.87 TPS at 64 new tokens) are all at C=12 and are therefore measurements of
a configuration that happens to work, not of the model.
