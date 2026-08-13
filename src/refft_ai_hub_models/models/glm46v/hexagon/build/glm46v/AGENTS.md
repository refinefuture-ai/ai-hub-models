# Agent notes: models/glm46v (GLM-4.6V-Flash)

完整说明见同目录 **[README.md](./README.md)**。此处为强制摘要，防止维护时踩坑。

## 设备

- **仅** `10.10.0.213`；**禁止** `10.10.0.151`
- v73 skel；`REFFT_HEXAGON_ARCH_VERSION=73`

## 正确性（Who are you? / gold ids 10 tok）

- **`first_token` 必须是 151350**（`<think>` + 中文）
- **151361** = skel/RoPE 错（常见：误用 `soft_pair`）
- Prefill：**right-pad** 到 C；**`lm_token_row = C_real-1`**（9）；pack 满 C
- Host RoPE：**interleaved partial**，`rotary_dim=64`，`theta=500000`
- 默认 skel：**`librefft_hexagon_v73_rope_safe_reint.so`**
- **禁止**用 soft_pair 当正确 baseline；`force_execrope`/`postmerge` 会 AEE op=64

## refft-hexagon serving

- Bundle scheme：`hexagon.serving.v1`
- HtpRuntime 常用 **`resident_window=1`**（window=2 易 mmap 失败）
- 脚本：`tasks/refft-hexagon/ubuntu-arm64-v73/run_glm46v_on_213.sh`
- HF：`refinefuture-ai/GLM-4.6V-Flash-REFFT` → `GLM-4.6V-Flash-W4.refft`

## TPS

- ~8.9 tok/s 历史峰值对应 **first_token=220** + window=2 + 旧 RoPE 设定，**不是** 151350 正确路径
- 正确路径 refft-hexagon ≈ **4.5** TPS；Python 正确路径 ≈ **5–5.5** TPS
- 勿为冲 TPS 牺牲 151350 / partial RoPE

## 源码锚点

- Python bind/pack：`modeling.py`
- C++ session：`refft/native/hexagon/runtime/visa_lm/generic_visa_lm_session.cc`
- RoPE 表：`runtime/visa_lm/host/host_math.h`
- visa 启动：`scripts/start_visa_213_v73.sh`
