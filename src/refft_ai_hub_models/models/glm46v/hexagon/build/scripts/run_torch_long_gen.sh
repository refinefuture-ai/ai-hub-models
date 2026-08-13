#!/usr/bin/env bash
# Host PyTorch long-generate gate for GLM-4.6V-Flash W4DA16 quant.
#
# Proves whether exported PCQ weights stay coherent for long greedy decode
# (independent of Hexagon / DSP). Uses text tower only (vision stays meta)
# to fit a 24GB GPU.
#
# Usage (from repo root):
#   bash refft/native/hexagon/python/models/glm46v/scripts/run_torch_long_gen.sh
#   NEW_TOKENS=128 PROMPT="Who are you?" bash .../run_torch_long_gen.sh
#
# Env:
#   QUANT_DIR   default /workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF
#   FP_REPO     HF skeleton (config/tokenizer); auto-downloaded if missing
#   NEW_TOKENS  default 256
#   PROMPT      default "Who are you?"
#   PYTHON      default conda env "torch"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -d refft/native/hexagon/python && "$(pwd)" != / ]]; do cd ..; done; pwd)"
PY_ROOT="${REPO_ROOT}/refft/native/hexagon/python"

QUANT_DIR="${QUANT_DIR:-/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF}"
FP_REPO="${FP_REPO:-/workspace/research/tmp/GLM-4.6V-Flash-FP}"
NEW_TOKENS="${NEW_TOKENS:-256}"
PROMPT="${PROMPT:-Who are you?}"
PYTHON="${PYTHON:-/home/wxthon/anaconda3/envs/torch/bin/python}"
OUT_JSON="${OUT_JSON:-/tmp/glm46v_torch_long_gen.json}"
HF_HOME="${HF_HOME:-/workspace/research/tmp/hf_home}"
export HF_HOME

if [[ ! -x "${PYTHON}" ]]; then
  echo "[torch_long] PYTHON not executable: ${PYTHON}" >&2
  exit 2
fi
if [[ ! -f "${QUANT_DIR}/model.safetensors" ]]; then
  echo "[torch_long] missing ${QUANT_DIR}/model.safetensors" >&2
  exit 2
fi

if [[ ! -f "${FP_REPO}/config.json" ]]; then
  echo "[torch_long] downloading HF skeleton → ${FP_REPO}"
  mkdir -p "${FP_REPO}"
  "${PYTHON}" - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    "zai-org/GLM-4.6V-Flash",
    local_dir="${FP_REPO}",
    ignore_patterns=["*.safetensors", "*.bin", "*.gguf", "*.msgpack", "*.h5", "*.ot", "*.pth"],
)
print("ok")
PY
fi

export QUANT_DIR FP_REPO NEW_TOKENS PROMPT OUT_JSON
export PYTHONPATH="${PY_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON}" - <<'PY'
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, Glm4vConfig, Glm4vForConditionalGeneration

from glm46v.torch_cli import apply_dequant_weights
from glm46v.torch_quant_ops import QuantWeightLoader

repo = os.environ["FP_REPO"]
quant = os.environ["QUANT_DIR"]
prompt = os.environ["PROMPT"]
new_tokens = int(os.environ["NEW_TOKENS"])
out_json = Path(os.environ["OUT_JSON"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32

print(f"[torch_long] device={device} dtype={dtype}", flush=True)
print(f"[torch_long] quant={quant}", flush=True)
print(f"[torch_long] fp_repo={repo}", flush=True)
print(f"[torch_long] prompt={prompt!r} new_tokens={new_tokens}", flush=True)

cfg = Glm4vConfig.from_pretrained(repo)
with torch.device("meta"):
    model = Glm4vForConditionalGeneration(cfg)
# Text tower only — vision stays on meta to fit ~24GB.
model.model.language_model.to_empty(device=device)
model.lm_head.to_empty(device=device)
for mod in (model.model.language_model, model.lm_head):
    for p in mod.parameters():
        if p.is_floating_point():
            p.data = p.data.to(dtype=dtype)
model.eval()
print(
    f"[torch_long] lang params="
    f"{sum(p.numel() for p in model.model.language_model.parameters())/1e9:.3f}B "
    f"cuda_alloc={torch.cuda.memory_allocated()/1e9:.2f}GB"
    if device.type == "cuda"
    else "[torch_long] cpu",
    flush=True,
)

tok = AutoTokenizer.from_pretrained(quant, trust_remote_code=True)
loader = QuantWeightLoader(quant)
t0 = time.time()
counts = apply_dequant_weights(model, loader, device, dtype)
print(f"[torch_long] dequant applied={counts} in {time.time()-t0:.1f}s", flush=True)
loader.close()
if counts.get("applied", 0) < 100:
    print("[torch_long] ERROR: too few weights applied", flush=True)
    sys.exit(3)

messages = [{"role": "user", "content": prompt}]
try:
    text_in = tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
except Exception:
    text_in = prompt
inputs = tok(text_in, return_tensors="pt")
input_ids = inputs["input_ids"].to(device)
attn = inputs.get("attention_mask")
if attn is not None:
    attn = attn.to(device)
print(f"[torch_long] prompt_ids={input_ids[0].tolist()}", flush=True)


def make_pos_ids(seq_len: int, start: int = 0) -> torch.Tensor:
    """(3,1,S) mrope positions — text axes identical."""
    pos = torch.arange(start, start + seq_len, device=device).view(1, 1, -1)
    return pos.expand(3, 1, seq_len)


print(f"[torch_long] greedy generate…", flush=True)
t0 = time.time()
generated: list[int] = []
past = None
cur = input_ids
pos_start = 0
with torch.no_grad():
    for step in range(new_tokens):
        seq = cur.shape[1]
        if past is None:
            position_ids = make_pos_ids(seq, 0)
            ids_in = cur
            attn_mask = attn
        else:
            position_ids = make_pos_ids(1, pos_start)
            ids_in = cur[:, -1:]
            attn_mask = None
        out = model.model.language_model(
            input_ids=ids_in,
            attention_mask=attn_mask,
            position_ids=position_ids,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        past = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1, :])
        next_id = int(logits.argmax(dim=-1).item())
        generated.append(next_id)
        if step == 0:
            topv, topi = torch.topk(logits[0], 5)
            print(
                "[torch_long] first_top5="
                + str(list(zip(topi.tolist(), [round(float(x), 3) for x in topv]))),
                flush=True,
            )
        pos_start = (pos_start + seq) if step == 0 else (pos_start + 1)
        cur = torch.tensor([[next_id]], device=device, dtype=input_ids.dtype)
        if next_id in (tok.eos_token_id, 151329):
            break
        if (step + 1) % 64 == 0:
            print(f"[torch_long] step={step+1} tail={generated[-8:]}", flush=True)

dt = time.time() - t0
text = tok.decode(generated, skip_special_tokens=False)

max_run = 1
run = 1
for i in range(1, len(generated)):
    if generated[i] == generated[i - 1]:
        run += 1
        max_run = max(max_run, run)
    else:
        run = 1
tri = Counter(tuple(generated[i : i + 3]) for i in range(max(0, len(generated) - 2)))
worst = tri.most_common(1)[0] if tri else ((), 0)
collapse_at = None
for L in range(4, 16):
    seen: dict = {}
    for i in range(len(generated) - L):
        g = tuple(generated[i : i + L])
        if g in seen and i - seen[g] == L:
            collapse_at = i
            break
        seen[g] = i
    if collapse_at is not None:
        break

has_think = 151350 in generated or "<think>" in text
has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in text)
uniq = len(set(generated)) / max(len(generated), 1)
# "short coherent head": first 48 tokens not collapsed
head_ok = collapse_at is None or collapse_at >= 48

out = {
    "prompt": prompt,
    "prompt_ids": input_ids[0].tolist(),
    "new_tokens_req": new_tokens,
    "n_generated": len(generated),
    "first_token": generated[0] if generated else None,
    "time_s": dt,
    "ms_per_tok": 1000 * dt / max(len(generated), 1),
    "generated_ids": generated,
    "generated_text": text,
    "max_same_token_run": max_run,
    "worst_trigram_count": int(worst[1]),
    "unique_ratio": uniq,
    "has_think": has_think,
    "has_chinese": has_zh,
    "collapse_at_approx": collapse_at,
    "apply_counts": counts,
    "verdict": {
        "first_token_ok": generated[:1] == [151350],
        "head_coherent": bool(has_zh and has_think and head_ok),
        "long_ok": bool(
            has_zh
            and has_think
            and head_ok
            and max_run < 6
            and worst[1] < 8
            and (collapse_at is None or collapse_at > 128)
        ),
    },
}
out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2))
print(f"[torch_long] first_token={out['first_token']}", flush=True)
print(f"[torch_long] text={text!r}", flush=True)
print(
    f"[torch_long] SUMMARY first_ok={out['verdict']['first_token_ok']} "
    f"head_ok={out['verdict']['head_coherent']} long_ok={out['verdict']['long_ok']} "
    f"collapse_at={collapse_at} uniq={uniq:.3f} max_run={max_run}",
    flush=True,
)
print(f"[torch_long] wrote {out_json}", flush=True)
sys.exit(0 if out["verdict"]["first_token_ok"] and out["verdict"]["head_coherent"] else 1)
PY
