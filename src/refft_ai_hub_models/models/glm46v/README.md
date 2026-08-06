# GLM-4.6V-Flash on refft-hexagon (AI Hub model pack)

Self-contained AI Hub entry for **text** serving of
[ZhipuAI/GLM-4.6V-Flash](https://huggingface.co/ZhipuAI/GLM-4.6V-Flash) via
`refft-hexagon` (`hexagon.serving.v1`).

| Path | Role |
|------|------|
| [`spec.yaml`](spec.yaml) | **Model introduction only** (architecture, license; hardware-agnostic) |
| [`hexagon/info.yaml`](hexagon/info.yaml) | **Hexagon hardware card** (refft-hexagon platforms, rope skel, package) |
| [`hexagon/perf.yaml`](hexagon/perf.yaml) | Measured Hexagon numbers (`run_perf.sh` regenerates) |
| [`hexagon/scripts/`](hexagon/scripts/) | Hexagon install / cli / perf / tests (`refft-hexagon` only) |
| [`cuda/`](cuda/), [`mlx/`](mlx/), [`amd/`](amd/) | Other hardware packages (scaffold) |
| [`prompts/text_prompts.json`](prompts/text_prompts.json) | Shared text prompts + gold token_ids |


## Device defaults (no weight download)

Weights and runtime are expected **already on the board**:

| Board | SSH | Bundle | Binary |
|-------|-----|--------|--------|
| **IQ-9075 (primary)** | `root@10.10.0.213` | `/var/refft_glm46v/GLM-4.6V-Flash-W4DA16-PERF-p768.refft` | `/var/refft_glm46v/refft-hexagon` |
| Optional 151 | `ubuntu@10.10.0.151` | copy bundle if needed | local refft-hexagon |

```bash
# Check only (default SKIP_DOWNLOAD=1)
SSH_HOST=root@10.10.0.213 hexagon/scripts/install.sh

# Optional: push host-built binary + rope skel, still no weight download
HOST_BIN=/path/to/refft-hexagon \
HOST_SKEL=/workspace/research/tmp/glm46v_skel/librefft_hexagon_v73_rope_safe_reint.so \
  hexagon/scripts/install.sh --push-runtime
```

Optional slow download (avoid unless necessary):

```bash
SKIP_DOWNLOAD=0 hexagon/scripts/install.sh --download-model
```

## Correctness notes (must)

- Skel: **`rope_safe_reint`** as `/librefft_hexagon_v73_rope.so`  
  **`soft_pair` → first_token=151361 (wrong)**
- Prefill: **right-pad**, **`lm_token_row = C_real-1`**, partial RoPE `rotary_dim=64`
- Gold: `Who are you?` / token_ids in prompts → **first_token=151350**
- HtpRuntime: **`resident_window=1`**
- TPS: ~4.5 on correctness path; do not compare to historical first_token=220 ~8.9

## Run

```bash
export SSH_HOST=root@10.10.0.213
export REFFT_SSH_PASSWORD=oelinux123   # if no ssh key

hexagon/scripts/run_cli.sh --prompt "Who are you?"
hexagon/scripts/run_cli.sh --token-ids 151331,151333,151336,198,15179,525,498,30,151337,198

# regenerate perf.yaml
hexagon/scripts/run_perf.sh --iters 3 --warmup-iters 1
hexagon/scripts/run_perf.sh --only gold_who_are_you,chat_short
```

## HF artifact

- Repo: https://huggingface.co/refinefuture-ai/GLM-4.6V-Flash-REFFT  
- File: `GLM-4.6V-Flash-W4.refft`  
- Local maintainer notes: `refft/.../python/models/glm46v/README.md` + `AGENTS.md`
