# Native qwen3_4b_cli decode → VISA ISA composition map

Reference: `refft/native/hexagon/cmd/qwen3_4b_cli.cc` (decode pipeline + DSP lm_head).

| Native behavior | VISA / Python composition |
|-----------------|---------------------------|
| Dual-buffer WH-I4 weight DMA (`issue 0/1`, wait→mma→issue+t+2→epi) | `refft.ops.linear.hmx_u8i4_mma` (default), `hvx_u8i4_tp` (opt-in) |
| HMX MMA linear (default decode + prefill) | `emit_linear_u8i4_mma` (`REFFT_LINEAR=hmx`) |
| HVX TP column shards + launch.async | `emit_linear_u8i4_tp` (opt-in `REFFT_LINEAR=tp`) |
| int8 KV SDPA (decode) | `emit_sdpa` → `emit_sdpa_hmx_u8i8` (multi-col GQA, dual-buffer-style col gather) |
| DSP lm_head + argmax (vrmpy) | `emit_lm_head_argmax_vrmpy` (tile-major nsum\|\|scale, HMX dual-buffer + vocab TP) |
| Host embed (native CPU) | Server `CMD_GENERATE` embeds from f16 table page (device-local, no AP token loop) |
| Prefill then persistent decode Execute | Server `CMD_GENERATE`: `RunProgram(prefill)` then auto-decode loop |
| Full-page flush each Execute | `RunProgramNoExternalSync` + range flush in `WritePage` for decode tokens |

Gaps closed without tensor-level fused layer opcodes: schedule/DMA/launch only.
