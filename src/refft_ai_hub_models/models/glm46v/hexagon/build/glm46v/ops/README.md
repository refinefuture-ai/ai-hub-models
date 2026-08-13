# glm46v ops (VISA-only)

Copied/adapted from `models/qwen3/ops` for isolation (same TP / HMX Linear /
SDPA / RMS / RoPE / SiLU / residual / lm_head contracts).

Import only `models.glm46v.ops` / `refft.visa` — never `visa_ops` / `refft.ops`.
