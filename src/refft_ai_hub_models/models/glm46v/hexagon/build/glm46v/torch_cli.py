#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""PyTorch CLI: dequant W4DA16 PCQ weights → HF forward / generate.

Purpose
-------
Prove the **exported quantized weights are not corrupted** by:

1. Loading packing-equivalent dequant ops (``torch_quant_ops``).
2. Materializing float weights and installing into a HF Glm4v model.
3. Running generate (and optional FP side-by-side + weight MSE stats).

W4DA16 contract:

* Weights from ``*-W4DA16/model.safetensors`` (AIMET PCQ W4/W8).
* Activations are **dynamic FP16** (no activation quantization).
* Default compute dtype is ``float16``.

Example::

  # conda activate torch
  PYTHONPATH=refft/native/hexagon/python \\
    python3 -m glm46v.torch_cli \\
      --fp_repo /path/to/GLM-4.6V-Flash \\
      --quant_dir /path/to/GLM-4.6V-Flash-W4DA16 \\
      --prompt "Hello, who are you?" --new_tokens 32 \\
      --device cuda --dtype float16 --compare_fp --check_weights
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent  # .../hexagon/python
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from glm46v.torch_quant_ops import QuantWeightLoader  # noqa: E402


def _load_glm4v(fp_repo: str, dtype: torch.dtype, device: torch.device):
    """Load Glm4vForConditionalGeneration (transformers ImageTextToText)."""
    kwargs = dict(
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map={"": str(device)} if device.type == "cuda" else None,
    )
    last = None
    for attr in (
        "AutoModelForImageTextToText",
        "Glm4vForConditionalGeneration",
        "AutoModelForVision2Seq",
        "AutoModelForCausalLM",
    ):
        try:
            import transformers as tf

            cls = getattr(tf, attr, None)
            if cls is None:
                continue
            model = cls.from_pretrained(fp_repo, **kwargs)
            print(f"[torch_cli] loaded {attr}: {type(model).__name__}", flush=True)
            if device.type == "cpu":
                model = model.to(device)
            model.eval()
            return model
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"[torch_cli] {attr} failed: {exc}", flush=True)
    raise RuntimeError(f"failed to load GLM-4.6V from {fp_repo}: {last}")


def apply_dequant_weights(
    model: torch.nn.Module,
    loader: QuantWeightLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, int]:
    """Replace matching parameters with dequantized float tensors."""
    counts = {
        "ufixed4x2": 0,
        "ufixed8": 0,
        "dense": 0,
        "applied": 0,
        "cropped": 0,
        "skipped_missing": 0,
        "shape_mismatch": 0,
        "nonfinite": 0,
    }
    name_to_param = dict(model.named_parameters())
    with torch.no_grad():
        for name, enc in loader.encodings.items():
            kind = str(enc.get("quant_dtype", "dense"))
            if name not in name_to_param:
                counts["skipped_missing"] += 1
                continue
            try:
                deq = loader.dequant(name)
            except Exception as exc:  # noqa: BLE001
                print(f"[torch_cli] dequant fail {name}: {exc}", flush=True)
                counts["skipped_missing"] += 1
                continue
            if not torch.isfinite(deq).all():
                counts["nonfinite"] += 1
                print(f"[torch_cli] NONFINITE dequant {name}", flush=True)
                continue
            param = name_to_param[name]
            if tuple(param.shape) != tuple(deq.shape):
                # PERF W4 pads K to multiple of 256 (e.g. down_proj 13696→13824).
                # Crop extra pad so host oracle still applies the real columns.
                if (
                    deq.ndim == 2
                    and param.ndim == 2
                    and deq.shape[0] == param.shape[0]
                    and deq.shape[1] > param.shape[1]
                ):
                    deq = deq[:, : param.shape[1]].contiguous()
                    counts["cropped"] += 1
                elif (
                    deq.ndim == 2
                    and param.ndim == 2
                    and deq.shape[1] == param.shape[1]
                    and deq.shape[0] > param.shape[0]
                ):
                    deq = deq[: param.shape[0], :].contiguous()
                    counts["cropped"] += 1
                else:
                    counts["shape_mismatch"] += 1
                    print(
                        f"[torch_cli] shape mismatch {name}: "
                        f"deq {tuple(deq.shape)} vs model {tuple(param.shape)}",
                        flush=True,
                    )
                    continue
            param.copy_(deq.to(device=param.device, dtype=param.dtype))
            counts[kind] = counts.get(kind, 0) + 1
            counts["applied"] += 1
    return counts


@torch.no_grad()
def check_weights_vs_fp(
    model_fp: torch.nn.Module,
    loader: QuantWeightLoader,
    max_tensors: int = 0,
) -> dict[str, Any]:
    """Compare dequant(export) vs FP model params (sample or all)."""
    import math as _m

    fp_params = dict(model_fp.named_parameters())
    rows = []
    kinds: dict[str, list[float]] = {"ufixed4x2": [], "ufixed8": [], "dense": []}
    n = 0
    for name, enc in loader.encodings.items():
        if name not in fp_params:
            continue
        kind = str(enc.get("quant_dtype", "dense"))
        deq = loader.dequant(name).float()
        fp = fp_params[name].detach().float().cpu()
        if tuple(deq.shape) != tuple(fp.shape):
            continue
        diff = deq - fp
        rel = float(diff.norm() / (fp.norm() + 1e-12))
        cos = float(
            torch.nn.functional.cosine_similarity(
                deq.reshape(1, -1), fp.reshape(1, -1)
            ).item()
        )
        snr = 10.0 * _m.log10(
            float(fp.pow(2).mean().clamp_min(1e-30))
            / float(diff.pow(2).mean().clamp_min(1e-30))
        )
        kinds.setdefault(kind, []).append(rel)
        rows.append(
            {
                "name": name,
                "kind": kind,
                "rel_frob": rel,
                "cos": cos,
                "snr_db": snr,
                "max_abs": float(diff.abs().max()),
            }
        )
        n += 1
        if max_tensors > 0 and n >= max_tensors:
            break

    def _agg(xs: list[float]) -> dict[str, float]:
        if not xs:
            return {}
        t = torch.tensor(xs)
        return {
            "n": len(xs),
            "median_rel": float(t.median()),
            "mean_rel": float(t.mean()),
            "max_rel": float(t.max()),
        }

    worst = sorted(rows, key=lambda r: -r["rel_frob"])[:10]
    return {
        "num_compared": len(rows),
        "by_kind": {k: _agg(v) for k, v in kinds.items() if v},
        "worst10": worst,
        "all_finite_dequant": all(
            torch.isfinite(loader.dequant(r["name"])).all() for r in rows[:50]
        ),
    }


@torch.no_grad()
def generate_text(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[int], str]:
    """Chat-style generate; falls back to plain encode if no chat template."""
    messages = [{"role": "user", "content": prompt}]
    try:
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        else:
            text = prompt
    except Exception:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attn = inputs.get("attention_mask")
    if attn is not None:
        attn = attn.to(device)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    if attn is not None:
        gen_kwargs["attention_mask"] = attn
    try:
        out = model.generate(input_ids, **gen_kwargs)
    except TypeError:
        out = model.generate(input_ids=input_ids, **gen_kwargs)
    new_ids = out[0, input_ids.shape[1] :].tolist()
    decoded = tokenizer.decode(new_ids, skip_special_tokens=True)
    return new_ids, decoded


@torch.no_grad()
def first_step_logits(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    device: torch.device,
) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
    except Exception:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    out = model(input_ids=input_ids, use_cache=False)
    return out.logits[0, -1, :].float().cpu()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fp_repo",
        default="/workspace/research/projects/reft-ai/models/ZhipuAI/GLM-4.6V-Flash",
    )
    ap.add_argument(
        "--quant_dir",
        default="/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF",
        help="W4DA16 product dir containing model.safetensors",
    )
    ap.add_argument("--prompt", default="Hello, who are you?")
    ap.add_argument("--new_tokens", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
        help="Dynamic activation / compute dtype (W4DA16 default: float16).",
    )
    ap.add_argument(
        "--compare_fp",
        action="store_true",
        help="Also run FP generate and first-token KL/top1 vs quant.",
    )
    ap.add_argument(
        "--check_weights",
        action="store_true",
        help="Compare dequant(export) vs FP parameter tensors (MSE/cos).",
    )
    ap.add_argument(
        "--max_weight_check",
        type=int,
        default=0,
        help="Limit weight comparison tensors (0=all).",
    )
    ap.add_argument(
        "--report",
        default="",
        help="Write JSON report (default: quant_dir/torch_cli_report.json).",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    fp_repo = args.fp_repo
    quant_dir = args.quant_dir
    if not Path(quant_dir).is_dir():
        print(f"[torch_cli] quant_dir missing: {quant_dir}", flush=True)
        return 2
    if not (Path(quant_dir) / "model.safetensors").is_file():
        print(
            f"[torch_cli] missing model.safetensors under {quant_dir}",
            flush=True,
        )
        return 2
    if not Path(fp_repo).is_dir():
        print(f"[torch_cli] fp_repo missing: {fp_repo}", flush=True)
        return 2

    print(
        f"[torch_cli] scheme=W4DA16 device={device} dtype={args.dtype} "
        f"(dynamic act, no act quant)",
        flush=True,
    )
    print(f"[torch_cli] quant_dir={quant_dir}", flush=True)
    print(f"[torch_cli] fp_repo={fp_repo}", flush=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(fp_repo, trust_remote_code=True)

    loader = QuantWeightLoader(quant_dir)
    print(
        f"[torch_cli] encodings={len(loader.encodings)} "
        f"scheme={loader.meta.get('scheme')} "
        f"calib={loader.meta.get('calibration')}",
        flush=True,
    )

    report: dict[str, Any] = {
        "scheme": "W4DA16",
        "quant_dir": quant_dir,
        "weight_file": str(Path(quant_dir) / "model.safetensors"),
        "fp_repo": fp_repo,
        "device": str(device),
        "dtype": args.dtype,
        "activation": {
            "mode": "dynamic",
            "dtype": args.dtype,
            "quantized": False,
        },
        "prompt": args.prompt,
        "new_tokens": args.new_tokens,
    }

    model_fp = None
    if args.check_weights or args.compare_fp:
        print("[torch_cli] load FP model…", flush=True)
        model_fp = _load_glm4v(fp_repo, dtype, device)

    if args.check_weights:
        print("[torch_cli] dequant vs FP weight stats…", flush=True)
        wstats = check_weights_vs_fp(
            model_fp, loader, max_tensors=args.max_weight_check
        )
        report["weight_check"] = wstats
        print(
            f"[torch_cli] compared {wstats['num_compared']} tensors "
            f"by_kind={wstats['by_kind']}",
            flush=True,
        )
        if wstats["worst10"]:
            w = wstats["worst10"][0]
            print(
                f"[torch_cli] worst rel={w['rel_frob']:.4e} cos={w['cos']:.6f} "
                f"snr={w['snr_db']:.1f}dB {w['name']} ({w['kind']})",
                flush=True,
            )

    fp_text = None
    fp_ids = None
    fp_logits = None
    if args.compare_fp and model_fp is not None:
        print("[torch_cli] FP generate…", flush=True)
        t0 = time.time()
        fp_ids, fp_text = generate_text(
            model_fp, tokenizer, args.prompt, args.new_tokens, device
        )
        print(
            f"[torch_cli] FP text={fp_text!r} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        fp_logits = first_step_logits(model_fp, tokenizer, args.prompt, device)
        report["fp"] = {"generated_ids": fp_ids, "generated_text": fp_text}

    print("[torch_cli] load model for quant weights…", flush=True)
    if model_fp is not None and not args.compare_fp:
        model_q = model_fp
    elif model_fp is not None and args.compare_fp:
        del model_fp
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model_q = _load_glm4v(fp_repo, dtype, device)
    else:
        model_q = _load_glm4v(fp_repo, dtype, device)

    print("[torch_cli] apply dequant PCQ weights…", flush=True)
    t0 = time.time()
    counts = apply_dequant_weights(model_q, loader, device, dtype)
    print(
        f"[torch_cli] applied={counts} in {time.time() - t0:.1f}s",
        flush=True,
    )
    report["apply_counts"] = counts

    if counts["applied"] == 0:
        print("[torch_cli] ERROR: no weights applied — check key mapping", flush=True)
        loader.close()
        return 3
    if counts["nonfinite"] > 0 or counts["shape_mismatch"] > 0:
        print(
            f"[torch_cli] WARNING: nonfinite={counts['nonfinite']} "
            f"shape_mismatch={counts['shape_mismatch']}",
            flush=True,
        )

    print("[torch_cli] quant generate…", flush=True)
    t0 = time.time()
    q_ids, q_text = generate_text(
        model_q, tokenizer, args.prompt, args.new_tokens, device
    )
    dt = time.time() - t0
    print(f"[torch_cli] quant text={q_text!r}", flush=True)
    print(
        f"[torch_cli] quant ids={q_ids} time={dt:.2f}s "
        f"({1000 * dt / max(len(q_ids), 1):.0f} ms/tok)",
        flush=True,
    )
    report["quant"] = {
        "generated_ids": q_ids,
        "generated_text": q_text,
        "gen_time_s": dt,
    }

    if fp_logits is not None:
        q_logits = first_step_logits(model_q, tokenizer, args.prompt, device)
        p = F.softmax(fp_logits.double(), dim=-1)
        log_q = F.log_softmax(q_logits.double(), dim=-1)
        kl = float((p * (p.clamp_min(1e-12).log() - log_q)).sum())
        top1_fp = int(fp_logits.argmax())
        top1_q = int(q_logits.argmax())
        report["distance"] = {
            "kl_fp_to_q_first_token": kl,
            "top1_fp": top1_fp,
            "top1_q": top1_q,
            "top1_agree": top1_fp == top1_q,
        }
        print(
            f"[torch_cli] first-token KL(fp||q)={kl:.6f} "
            f"top1_fp={top1_fp} top1_q={top1_q} agree={top1_fp == top1_q}",
            flush=True,
        )
        if fp_text is not None:
            print(f"[torch_cli] FP  : {fp_text!r}", flush=True)
            print(f"[torch_cli] QUANT: {q_text!r}", flush=True)

    verdict = {
        "weights_applied": counts["applied"] > 0,
        "no_nonfinite": counts["nonfinite"] == 0,
        "no_shape_mismatch": counts["shape_mismatch"] == 0,
        "generated_nonempty": len(q_ids) > 0 and bool(q_text.strip() or q_ids),
    }
    if "weight_check" in report and report["weight_check"].get("by_kind"):
        verdict["weight_check_ok"] = True
        for kind, agg in report["weight_check"]["by_kind"].items():
            if kind == "dense" and agg.get("max_rel", 0) > 1e-5:
                verdict["weight_check_ok"] = False
            if kind == "ufixed8" and agg.get("median_rel", 1) > 0.05:
                verdict["weight_check_ok"] = False
            if kind == "ufixed4x2" and agg.get("median_rel", 1) > 0.35:
                verdict["weight_check_ok"] = False
    report["verdict"] = verdict
    print(f"[torch_cli] verdict={verdict}", flush=True)

    out = args.report or str(Path(quant_dir) / "torch_cli_report.json")
    Path(out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"[torch_cli] wrote {out}", flush=True)

    loader.close()
    del model_q
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ok = (
        verdict["weights_applied"]
        and verdict["no_nonfinite"]
        and verdict["no_shape_mismatch"]
        and verdict["generated_nonempty"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
