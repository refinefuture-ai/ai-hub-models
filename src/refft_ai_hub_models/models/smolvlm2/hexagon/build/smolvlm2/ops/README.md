# SmolVLM VISA ops (self-contained)

All decoder operators used by SmolVLM live here. They depend **only** on
[`refft.visa`](../../../src/refft/visa) (ProgramBuilder / ISA).

**Do not import** `visa_ops` or `refft.ops` from SmolVLM modeling or benches.

| Module | Role | Production schedule notes |
|--------|------|---------------------------|
| `linear/` | HMX dual-buffer MMA + HVX TP + AH pack | Default decode/prefill = HMX; TPS≥20 gate |
| `rmsnorm.py` | RMSNorm loop / heads | Prefer native `rmsnorm` ISA |
| `rope.py` | RoPE f16 | |
| `quant.py` | U8 per-token quant | |
| `silu_mul.py` | SiLU×mul + quant | MLP |
| `sdpa.py` | HMX u8i8 SDPA + f16 fallback | |
| `lm_head.py` | HVX vrmpy lm_head + argmax | Dual-buffer codes |
| `dump.py` | Debug IO dump | Numeric scripts only |
| `linear_from_quant.py` | WH-I4 vrmpy dual-buffer | Fallback path |

## Workflow

1. **Bench** real workloads under `../benches` (dtype + shapes from SmolVLM).
2. Optimize the op in this tree (VISA composition only).
3. Re-run full model TTFT/TPS via `models.smolvlm.cli` (`REFFT_LINEAR=hmx`).
