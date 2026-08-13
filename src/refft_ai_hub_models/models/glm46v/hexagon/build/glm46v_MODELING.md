# GLM-4.6V-Flash — W4DA16 + VISA (Python) + refft-hexagon serving

**W4/W8 + PCQ** 权重量化 + **动态激活 FP16**（不导出 act quant）。  
VISA 文本 decoder 对齐 **qwen3** 的 program / **TP** 构造（ops 独立在 `ops/`）。

> **Agent 维护入口**：本文档是 `models/glm46v` 的唯一操作备忘。改 skel / pad / RoPE / window /
> serving 导出 / HF 上传前先读完「硬约束」与「正确性黄金路径」。

---

## 硬约束（绝对不能违背）

| 项 | 要求 |
|----|------|
| 设备 | **仅** `10.10.0.213`（`root` / 密码脚本默认 `oelinux123`）。**禁止 151**。cli / scripts 会拒 151。 |
| Arch | Hexagon **v73** skel（`REFFT_HEXAGON_ARCH_VERSION=73`）。不要 v81。 |
| 模块路径 | FastRPC 缓存按 **basename**；换 RoPE/实现必须换 SO 名或装到新路径（见 skel 表）。 |
| 量化 Tensor | 禁止无 quant metadata 默认构造量化 Tensor。 |
| DSP | 无 scalar 热路径；4 HVX；DSP 栈 4M。 |

```bash
# 推荐 Python 入口（host 写死 213）
refft/native/hexagon/python/models/glm46v/scripts/run_cli_on_213.sh

# visa_server（213 + 正确 rope skel）
bash refft/native/hexagon/python/models/glm46v/scripts/start_visa_213_v73.sh \
  /workspace/research/tmp/glm46v_skel/librefft_hexagon_v73_rope_safe_reint.so
```

---

## 正确性黄金路径（Agent 必读）

### 判定标准（L40 text）

对 chat 模板下 **「Who are you?」**（token 长度 10，示例 ids）：

```text
151331,151333,151336,198,15179,525,498,30,151337,198
```

| 指标 | 期望 |
|------|------|
| `first_token` | **151350**（`<think>`） |
| 文本前缀 | 中文 thinking，如 `用户现在需要回答…` |
| **错误** `first_token` | **151361**（`<|begin_of_box|>`）→ 几乎总是 **skel/RoPE 错** |

refft-hexagon 与 Python `sess.generate` 在 **同一 skel + 同一 IO** 下 y_last 应对齐；  
不要再假设「HtpRuntime 与 visa_server 执行路径必然分叉」——先查 skel。

### Prefill 语义（serving + Python）

| 点 | 正确做法 | 错误做法 |
|----|----------|----------|
| Pad | **Right-pad** 到 program `C`（如 C=32），pad 用 **pad_token embed** | Left-pad；全 0 pad（会污染 AH 尺度，可改 `REFFT_PREFILL_PAD_ZEROS=1` 做 A/B） |
| `lm_token_row` | **`C_real - 1`**（10 tok → **9**） | 用 `C-1`（31）→ 打到 pad 行 |
| 程序 bake | 导出/bind 时 bake 行索引；host 仍写 `pf_lm_token_row` 作诊断 | 以为 `REFFT_FORCE_LM_TOKEN_ROW` 能改已 bake 的 IR（当前 **无效**） |
| RoPE host | **Interleaved partial**：`partial_rotary_factor=0.5` → `rotary_dim=64`，`rope_theta=500000` | full half-split / `ROTARY_DIM=0` 当“正确文本” |
| Prefill pack | 必须 pack **完整 program C**（resid/rope 长度 = C），不是 real_n | Prefill n=10 却只写 10 行 |
| Decode pos | 从 **real prompt_len** 起，不是 padded C | 从 32 开始 |

相关实现：

- Host session：`runtime/visa_lm/generic_visa_lm_session.cc`（right-pad、checksum、lm_row）
- Host RoPE 表：`runtime/visa_lm/host/host_math.h`（`FillRopeTable` interleaved partial）
- Geometry：`host_geometry.h` / `serving_bundle` 的 `partial_rotary_factor`
- Python：`modeling.py` bind `lm_token_row=C_real-1`，`pack_prefill_io(..., lm_token_row=...)`
- Tokenizer GLM chat fast path：`byte_level_tokenizer.h` / `bundle_tokenizer.cc`

### HTP skel（正确性 vs 能跑）

路径默认：`/workspace/research/tmp/glm46v_skel/`

| Skel | L40 paged | first_token（Who are you?） | 用途 |
|------|-----------|---------------------------|------|
| **`librefft_hexagon_v73_rope_safe_reint.so`** | OK | **151350** | **默认正确** |
| `librefft_hexagon_skel_v73_rope_interleaved_*.so` | OK | **151350** | 正确备选 |
| `always_store` / `pp2_final` / `vtcm_rope` | OK | **151350** | 历史正确集 |
| **`librefft_hexagon_v73_soft_pair.so`** | OK（稳） | **151361** 错误 | **禁止**当正确性 baseline |
| `force_execrope` / `postmerge_*` | **AEE op=64** pipeline | — | 未修前勿作默认 |

脚本默认：

- `scripts/start_visa_213_v73.sh` → `rope_safe_reint`
- `tasks/refft-hexagon/ubuntu-arm64-v73/run_glm46v_on_213.sh` → 优先 `rope_safe_reint`

```bash
export REFFT_HEXAGON_MODULE_PATH=/librefft_hexagon_v73_rope.so   # 装好的 rope skel
export REFFT_HEXAGON_ARCH_VERSION=73
export REFFT_HEXAGON_MAX_PERFORMANCE_MODE=1
export REFFT_HEXAGON_RPC_CONTROL_LATENCY_US=1000
```

### Paged window（refft-hexagon vs Python）

| Runtime | `resident_window` | 说明 |
|---------|-------------------|------|
| **refft-hexagon / HtpRuntime** | 导出常用 **1** | window=2 易 dual-map FastRPC mmap fail |
| **Python visa_server** | 生产可 **2** | TokenPrefetch 双页；更快但与 serving bundle 元数据可能不一致 |

Serving metadata 里 `resident_window` 必须与 HtpRuntime 能力一致；为正确性 gate 优先 **window=1 能跑通**。

### TPS 数字怎么读（避免误判回归）

| 路径 | first_token | 大约 decode TPS | 含义 |
|------|-------------|-----------------|------|
| 历史冲性能 | **220** | **~8.8–8.9** | `ROTARY=0`、window=2、Python 热路径；**不是**中文 gold |
| 正确文本（Python） | **151350** | **~5–5.5** | partial RoPE + 正确 skel |
| 正确文本（refft-hexagon w=1） | **151350** | **~4.5** | 正确 + window=1 page 调度；勿与 8.9 直接比 |

**禁止**为了冲 8+ 把 skel 换回 `soft_pair` 或关掉 interleaved partial RoPE 却仍声称「正确」。

### FastRPC / CDSP 脏状态

症状：`weight mmap ... err=1`、`page_id=N`、iface_open fail。

```bash
# 213 上（无并发 visa_server / refft-hexagon）
pkill -9 visa_server refft-hexagon 2>/dev/null || true
echo stop > /sys/class/remoteproc/remoteproc2/state; sleep 2
echo start > /sys/class/remoteproc/remoteproc2/state; sleep 2
```

禁止无脑 hard-kill `cdsprpcd` 作为首选；优先 remoteproc2（cdsp）重启。

### 调试检查清单（正确性失败时）

1. skel 是否为 **rope_safe_reint** 一类（md5 / 路径 / MODULE_PATH basename 是否缓存旧 SO）
2. log：`right-pad`、`lm_token_row=9`、`prefill_io_checksum`（gold IO 约 **187316815**）
3. `first_token` 是否 151350；151361 → skel
4. 权重 `page_*.bin` / programs 是否与导出一致（本地 vs 设备 md5）
5. 不要用 `FORCE_LM_TOKEN_ROW` 判断 bake 行（当前 IR bake 后 host 写无效）

---

## 设备与 Python CLI

| 机器 | 用途 |
|------|------|
| **10.10.0.213** | 唯一 `visa_server` / refft-hexagon 目标 |
| **10.10.0.151** | **禁止** |

```bash
PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \
  python -m models.glm46v.cli \
    --host 10.10.0.213 --port 5599 \
    --quant_dir /workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF \
    --layers 40 --new_tokens 16 --prompt "Who are you?"

# 固定 gold ids（跳过 tokenizer）
PROMPT_IDS=151331,151333,151336,198,15179,525,498,30,151337,198 \
  refft/native/hexagon/python/models/glm46v/scripts/run_cli_on_213.sh
```

默认 **全 40 层** + ring 权重页。Python 只做 pack/bind/写 IO；**schedule + generate 在 server**
（`sess.generate`）。生产 env 习惯：

| 变量 | 正确文本建议 | 备注 |
|------|--------------|------|
| `REFFT_GLM_ROTARY_DIM` | **64** | partial RoPE |
| `REFFT_SDPA_PATH` | `fused_fp16` | 正确性；`flash_hmx` 曾坏 decode |
| `REFFT_VISA_LINEAR_DEEPK` | `1` | 生产 DeepK |
| `REFFT_LMHEAD_F32` | `1` | lm_head |
| `REFFT_GLM46V_RESIDENT_WINDOW` | Python 可 2；serving 常 1 | 见上 |
| `REFFT_GLM46V_PAGE_LIMIT_MIB` | **768** | 与 p768 导出一致 |
| `REFFT_PREFILL_PAD_ZEROS` | 默认关 | 开则 0-pad A/B |

---

## 产品 / 量化产物

| 字段 | 值 |
|------|-----|
| 名称 | `GLM-4.6V-Flash-W4DA16` / **W4DA16-PERF**（serving 常用） |
| 默认路径 | `/workspace/research/tmp/GLM-4.6V-Flash-W4DA16[-PERF]/` |
| 权重 | `model.safetensors` |
| 布局 | `Glm4vLayoutPolicy`（`model_type=glm4v`） |

```text
GLM-4.6V-Flash-W4DA16*/
  model.safetensors
  refft_quantization_metadata.json   # 可选
  quant_plan.json / eval_report.json
```

## 快速命令（量化 / 评估）

```bash
conda activate torch

PRINT_PLAN=1 tasks/tools/quantization/quantize-glm46v-w4da16.sh
DEVICE=cuda tasks/tools/quantization/quantize-glm46v-w4da16.sh
DEVICE=cuda DTYPE=float16 MAX_SAMPLES=16 \
  tasks/tools/quantization/eval-glm46v-w4da16.sh
DEVICE=cuda CHECK_WEIGHTS=1 \
  tasks/tools/quantization/validate-glm46v-w4da16.sh
```

完整工具文档：  
[`tools/quantization/refft-quantize/USAGE.md`](../../../../../tools/quantization/refft-quantize/USAGE.md)

Recipe：`recipes/w4da16_pcq_glm46v.json` / `w4da16_pcq_glm46v_perf.json`

---

## Serving bundle（refft-hexagon cli|serve）

### 导出 + pack

```bash
# L40 multi-part paged，dsp_token lm_head
LAYERS=40 PREFILL_CS=32,64 KV_TOKENS=... VARIANT=W4DA16-PERF \
  QUANT_DIR=/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF \
  tasks/refft-hexagon/serving/export_glm46v_serving_bundle.sh

DIR=.tmp/hf_glm46v_refft/GLM-4.6V-Flash-W4DA16-PERF-p768.refft   # 以实际 stamp 为准
tasks/refft-hexagon/serving/pack_refftb.sh "$DIR" \
  .tmp/hf_glm46v_refft/GLM-4.6V-Flash-W4.refft
python3 -m tools.rftb check .tmp/hf_glm46v_refft/GLM-4.6V-Flash-W4.refft
```

### 设备 gate（正确 skel）

```bash
tasks/refft-hexagon/ubuntu-arm64-v73/build.sh

HTP_SO=/workspace/research/tmp/glm46v_skel/librefft_hexagon_v73_rope_safe_reint.so \
  MODEL=/path/on/device/or/local/bundle PUSH=1 \
  tasks/refft-hexagon/ubuntu-arm64-v73/run_glm46v_on_213.sh

# 固定 gold ids
# --token_ids 151331,151333,151336,198,15179,525,498,30,151337,198
```

Accept：

- `[visa_lm] LoadBundle ok` + `right-pad` + `lm_token_row=9`
- **`first_token=151350`**
- 中文 `<think>` 前缀可读

### Hugging Face

| 项 | 值 |
|----|-----|
| Repo | `refinefuture-ai/GLM-4.6V-Flash-REFFT` |
| 文件 | `GLM-4.6V-Flash-W4.refft`（单文件 RFTB） |
| URL | https://huggingface.co/refinefuture-ai/GLM-4.6V-Flash-REFFT |

上传前：**同一 artifact** 先 213 refft-hexagon smoke（见 skill `refft-hexagon-serving`）。  
README 须写 **GLM-4.6V-Flash**，勿套 SmolVLM 模板文案。

```bash
# 示例：pack 后上传（需 HF write token）
PACKAGE=.tmp/hf_glm46v_refft/GLM-4.6V-Flash-W4.refft \
HF_REPO_ID=refinefuture-ai/GLM-4.6V-Flash-REFFT \
PATH_IN_REPO=GLM-4.6V-Flash-W4.refft \
REPLACE_PATH=1 CREATE_REPO=1 \
  # 可用 models.smolvlm.scripts.upload_serving_refft_hf 并改 README 为 GLM
  python -m models.smolvlm.scripts.upload_serving_refft_hf \
    --package "$PACKAGE" --repo_id "$HF_REPO_ID" \
    --path_in_repo "$PATH_IN_REPO" --create_repo --replace_path
```

---

## 模块地图

| 路径 | 作用 |
|------|------|
| `modeling.py` | VISA program bind / prefill-decode / pack IO |
| `cli.py` | 213-only Python CLI |
| `config.py` | 几何 / RoPE / pad ids |
| `ops/*` | 模型侧 ops（仅依赖 VISA） |
| `scripts/export_native_bundle.py` | serving 目录导出 |
| `scripts/export_serving_refft.py` | 再包装 RFTB 辅助 |
| `scripts/start_visa_213_v73.sh` | visa_server + skel |
| `scripts/run_cli_on_213.sh` | 设备 CLI 封装 |
| `runtime/visa_lm/*`（C++） | refft-hexagon GenericVisaLmSession |
| `tasks/refft-hexagon/serving/*` | export / pack / validate / upload 任务脚本 |

---

## 策略摘要（量化）

- **编码**：仅 `ufixed4x2` / `ufixed8` PCQ + dense  
- **protect**：embed / lm_head / 层 0&39 → W8；norm/bias → dense  
- **promote**：mid-layer e2e KL 贪心提 W8  
- **运行时激活**：dynamic float16  

---

## 变更时 Agent 自检

- [ ] 设备是否 213；skel 是否 rope 正确类  
- [ ] right-pad + `lm_token_row=C_real-1` + rotary_dim=64  
- [ ] gate 是否拿到 **151350**（不是 151361 / 220 冒充正确）  
- [ ] 未把 window=2 / soft_pair / ROTARY=0 的 TPS 当正确路径 KPI  
- [ ] serving 导出后 `tools.rftb check`；HF README 模型名正确  
- [ ] FastRPC 脏则 remoteproc cdsp 重启后再测  
