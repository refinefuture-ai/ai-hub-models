#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Evaluate GLM-4.6V-Flash W4DA16 export vs FP (PPL + KL).

Contract
--------
* Weights: dequantized AIMET PCQ W4/W8 from ``*-W4DA16/model.safetensors``.
* Activations: **dynamic FP16** (no activation quantization / no fake-quant hooks).
* Compute dtype for teacher + student: ``float16`` by default.

Example::

    python models/glm46v/scripts/eval_glm46v_w4da16.py \\
      --fp_model_dir /path/to/GLM-4.6V-Flash \\
      --quant_dir /path/to/GLM-4.6V-Flash-W4DA16 \\
      --device cuda --dtype float16
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F


def _repo_and_tool_roots() -> tuple[Path, Path]:
    here = Path(__file__).resolve()
    cur = here.parent
    while cur != cur.parent:
        candidate = cur / "tools" / "quantization" / "refft-quantize"
        if candidate.is_dir():
            return cur, candidate
        cur = cur.parent
    raise SystemExit("cannot locate tools/quantization/refft-quantize from script")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp_model_dir", type=Path, required=True)
    p.add_argument("--quant_dir", type=Path, required=True)
    p.add_argument("--calibration_file", type=Path, default=None)
    p.add_argument("--max_samples", type=int, default=16)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
        help="Dynamic activation / compute dtype (W4DA16 default: float16).",
    )
    p.add_argument("--output_json", type=Path, default=None)
    p.add_argument("--trust_remote_code", action="store_true", default=True)
    return p


def _cuda_load_kwargs(device: torch.device) -> dict:
    """Build HF load kwargs that fit limited GPU (auto offload when needed)."""
    kwargs: dict = {"low_cpu_mem_usage": True}
    if device.type != "cuda" or not torch.cuda.is_available():
        return kwargs
    free_b, total_b = torch.cuda.mem_get_info(device)
    # Leave headroom for activations / fragmentation (~1.5 GiB).
    free_gib = max(2.0, free_b / (1024**3) - 1.5)
    total_gib = total_b / (1024**3)
    # Full fp16 GLM-4.6V-Flash ~19 GiB weights; if free < 20 GiB use auto offload.
    if free_gib < 20.0:
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {
            0: f"{free_gib:.1f}GiB",
            "cpu": "28GiB",
        }
        print(
            f"[glm46v-w4da16-eval] GPU free={free_gib + 1.5:.1f}GiB/"
            f"{total_gib:.1f}GiB → device_map=auto max_memory[0]={free_gib:.1f}GiB",
            flush=True,
        )
    else:
        kwargs["device_map"] = {"": str(device)}
        print(
            f"[glm46v-w4da16-eval] GPU free={free_gib + 1.5:.1f}GiB → full GPU load",
            flush=True,
        )
    return kwargs


def _load_model(
    fp_model_dir: Path,
    dtype: torch.dtype,
    device: torch.device,
    trust_remote_code: bool,
) -> torch.nn.Module:
    """Load Glm4v; activations stay native FP (no act quant hooks)."""
    kwargs = dict(
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        **_cuda_load_kwargs(device),
    )
    loaders = (
        ("AutoModelForImageTextToText", "AutoModelForImageTextToText"),
        ("Glm4vForConditionalGeneration", "Glm4vForConditionalGeneration"),
        ("AutoModelForVision2Seq", "AutoModelForVision2Seq"),
    )
    last_exc: Exception | None = None
    for label, attr in loaders:
        try:
            import transformers as _tf

            cls = getattr(_tf, attr, None)
            if cls is None:
                continue
            model = cls.from_pretrained(fp_model_dir, **kwargs)
            print(f"[glm46v-w4da16-eval] loaded {label}: {type(model)}", flush=True)
            return model
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"[glm46v-w4da16-eval] {label} load failed ({exc})", flush=True)
            if device.type == "cuda" and "out of memory" in str(exc).lower():
                # Retry with tighter auto offload budget.
                free_b, _ = torch.cuda.mem_get_info(device)
                free_gib = max(2.0, free_b / (1024**3) - 2.0)
                kwargs["device_map"] = "auto"
                kwargs["max_memory"] = {0: f"{free_gib:.1f}GiB", "cpu": "28GiB"}
                print(
                    f"[glm46v-w4da16-eval] OOM retry device_map=auto "
                    f"max_memory[0]={free_gib:.1f}GiB",
                    flush=True,
                )
                try:
                    model = cls.from_pretrained(fp_model_dir, **kwargs)
                    print(
                        f"[glm46v-w4da16-eval] loaded {label} after OOM retry: "
                        f"{type(model)}",
                        flush=True,
                    )
                    return model
                except Exception as exc2:  # noqa: BLE001
                    last_exc = exc2
                    print(
                        f"[glm46v-w4da16-eval] OOM retry failed ({exc2})",
                        flush=True,
                    )
    raise RuntimeError(f"failed to load GLM-4.6V from {fp_model_dir}: {last_exc}")


@torch.no_grad()
def _forward_logits(model: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(
        input_ids=input_ids,
        use_cache=False,
        return_dict=True,
    )
    if hasattr(out, "logits") and out.logits is not None:
        return out.logits
    raise RuntimeError(f"model {type(model)} produced no logits")


def _model_input_device(model: torch.nn.Module, fallback: torch.device) -> torch.device:
    """Prefer HF first-device for device_map models."""
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device):
        return dev
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


@torch.no_grad()
def collect_logits_and_nll(
    model: torch.nn.Module,
    sequences: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[dict, list[torch.Tensor]]:
    total_nll = 0.0
    total_tokens = 0
    logits_list: list[torch.Tensor] = []
    model.eval()
    in_device = _model_input_device(model, device)
    for ids in sequences:
        input_ids = ids.unsqueeze(0).to(in_device)
        logits = _forward_logits(model, input_ids)
        shift_logits = logits[..., :-1, :].contiguous().float()
        shift_labels = input_ids[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tokens += int(shift_labels.numel())
        logits_list.append(logits.detach().to(dtype=torch.float16, device="cpu"))
        del logits, input_ids, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
    mean_loss = total_nll / max(total_tokens, 1)
    metrics = {
        "loss": mean_loss,
        "ppl": float(math.exp(min(mean_loss, 50.0))),
        "num_tokens": total_tokens,
        "num_sequences": len(sequences),
    }
    return metrics, logits_list


def main(argv: list[str] | None = None) -> int:
    repo_root, tool_dir = _repo_and_tool_roots()
    if str(tool_dir) not in sys.path:
        sys.path.insert(0, str(tool_dir))

    from refft_quantize.eval_metrics import (  # noqa: E402
        CorpusMetrics,
        EvalReport,
        apply_quant_weights_inplace,
        distance_from_logit_pairs,
        read_text_samples,
        tokenize_samples,
    )
    from transformers import AutoTokenizer  # noqa: E402

    args = build_parser().parse_args(argv)
    calib = args.calibration_file or (
        repo_root / "data/calibration/wikitext2_valid_prompts_64.txt"
    )
    if not calib.exists():
        raise SystemExit(f"calibration file not found: {calib}")
    if not args.fp_model_dir.exists():
        raise SystemExit(f"fp_model_dir not found: {args.fp_model_dir}")
    if not args.quant_dir.exists():
        raise SystemExit(f"quant_dir not found: {args.quant_dir}")
    st = args.quant_dir / "model.safetensors"
    if not st.is_file():
        raise SystemExit(f"W4DA16 product requires safetensors weights: {st}")

    device_t = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    samples = read_text_samples(calib, limit=args.max_samples)
    tokenizer = AutoTokenizer.from_pretrained(
        args.fp_model_dir, trust_remote_code=args.trust_remote_code
    )
    sequences = tokenize_samples(tokenizer, samples, max_length=args.max_length)
    print(
        f"[glm46v-w4da16-eval] {len(sequences)} sequences on {device_t} "
        f"dtype={args.dtype} (dynamic act, no act quant)",
        flush=True,
    )

    model = _load_model(args.fp_model_dir, dtype, device_t, args.trust_remote_code)
    # Only force full .to(cpu) when we did not already shard via device_map.
    if device_t.type == "cpu" and not hasattr(model, "hf_device_map"):
        model = model.to(device_t)
    model.eval()

    print("[glm46v-w4da16-eval] FP forward (dynamic FP16 act)…", flush=True)
    fp_metrics_d, fp_logits = collect_logits_and_nll(model, sequences, device_t)
    print(
        f"[glm46v-w4da16-eval] FP loss={fp_metrics_d['loss']:.6f} "
        f"ppl={fp_metrics_d['ppl']:.4f}",
        flush=True,
    )

    print(
        f"[glm46v-w4da16-eval] apply dequant W4 weights from {args.quant_dir}",
        flush=True,
    )
    apply_counts = apply_quant_weights_inplace(
        model, args.quant_dir, device=device_t, dtype=dtype
    )
    print(f"[glm46v-w4da16-eval] applied: {apply_counts}", flush=True)

    print(
        "[glm46v-w4da16-eval] quant-weight forward (dynamic FP16 act)…",
        flush=True,
    )
    q_metrics_d, q_logits = collect_logits_and_nll(model, sequences, device_t)
    print(
        f"[glm46v-w4da16-eval] quant loss={q_metrics_d['loss']:.6f} "
        f"ppl={q_metrics_d['ppl']:.4f}",
        flush=True,
    )

    distance = distance_from_logit_pairs(fp_logits, q_logits)
    print(
        f"[glm46v-w4da16-eval] KL(fp||q)={distance.kl_fp_to_q:.6f} "
        f"top1_agree={distance.top1_agree:.4f}",
        flush=True,
    )

    fp_m = CorpusMetrics(**fp_metrics_d)
    q_m = CorpusMetrics(**q_metrics_d)
    report = EvalReport(
        fp=fp_m,
        quant=q_m,
        distance=distance,
        delta_loss=q_m.loss - fp_m.loss,
        delta_ppl=q_m.ppl - fp_m.ppl,
        ppl_ratio=q_m.ppl / max(fp_m.ppl, 1e-12),
        config={
            "scheme": "W4DA16",
            "fp_model_dir": str(args.fp_model_dir),
            "quant_dir": str(args.quant_dir),
            "weight_file": str(st),
            "calibration_file": str(calib),
            "max_samples": args.max_samples,
            "max_length": args.max_length,
            "device": str(device_t),
            "dtype": args.dtype,
            "activation": {
                "mode": "dynamic",
                "dtype": args.dtype,
                "quantized": False,
            },
            "apply_counts": apply_counts,
            "model_class": type(model).__name__,
            "metric_sources": {
                "ppl_loss": (
                    "next-token NLL on text calibration; "
                    "W4 weights + dynamic FP16 activations"
                ),
                "kl": "token-level KL(P_fp || P_q) after weight-only dequant",
            },
        },
    )

    out = args.output_json or (args.quant_dir / "eval_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\n[glm46v-w4da16-eval] wrote {out}", flush=True)

    del model, fp_logits, q_logits
    if device_t.type == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
