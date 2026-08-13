#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Evaluate SmolVLM refft-quantize W4/W8+PCQ export vs FP (PPL + KL).

SmolVLM is ``SmolVLMForConditionalGeneration`` (Vision2Seq), not a plain
CausalLM. This script:

1. Loads FP via AutoModelForVision2Seq / AutoModelForCausalLM fallback.
2. Runs next-token NLL on text-only calibration prompts (language path).
3. Applies dequantized AIMET PCQ weights in-place (``apply_quant_weights_inplace``).
4. Re-runs the same corpus and writes ``eval_report.json``.

Example::

    python models/smolvlm/scripts/eval_smolvlm_pcq.py \\
      --fp_model_dir /path/to/SmolVLM2-500M-Video-Instruct \\
      --quant_dir /path/to/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8 \\
      --device cuda --output_json /path/to/eval_report.json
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
    # Climb until tools/quantization/refft-quantize exists.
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
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    p.add_argument("--output_json", type=Path, default=None)
    p.add_argument("--trust_remote_code", action="store_true", default=True)
    return p


def _load_model(
    fp_model_dir: Path,
    dtype: torch.dtype,
    device: torch.device,
    trust_remote_code: bool,
) -> torch.nn.Module:
    """Load SmolVLM or generic causal LM; return module with .forward(input_ids=).

    Transformers ≥4.49 renamed / removed AutoModelForVision2Seq for SmolVLM;
    prefer AutoModelForImageTextToText, then SmolVLMForConditionalGeneration.
    """
    kwargs = dict(
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        device_map={"": str(device)} if device.type == "cuda" else None,
    )
    loaders = (
        ("AutoModelForImageTextToText", "AutoModelForImageTextToText"),
        ("SmolVLMForConditionalGeneration", "SmolVLMForConditionalGeneration"),
        ("AutoModelForVision2Seq", "AutoModelForVision2Seq"),
        ("AutoModelForCausalLM", "AutoModelForCausalLM"),
    )
    last_exc: Exception | None = None
    for label, attr in loaders:
        try:
            import transformers as _tf

            cls = getattr(_tf, attr, None)
            if cls is None:
                continue
            model = cls.from_pretrained(fp_model_dir, **kwargs)
            print(f"[smolvlm-eval] loaded {label}: {type(model)}", flush=True)
            return model
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"[smolvlm-eval] {label} load failed ({exc})", flush=True)
    raise RuntimeError(f"failed to load SmolVLM from {fp_model_dir}: {last_exc}")


@torch.no_grad()
def _forward_logits(model: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Return logits [1,T,V] for text-only LM head."""
    # Prefer language_model / text_model path if present (VLM wrappers).
    if hasattr(model, "model") and hasattr(model.model, "text_model"):
        # SmolVLM: embed + text decoder + lm_head
        out = model(
            input_ids=input_ids,
            use_cache=False,
            return_dict=True,
        )
        if hasattr(out, "logits") and out.logits is not None:
            return out.logits
    out = model(input_ids=input_ids, use_cache=False, return_dict=True)
    if hasattr(out, "logits") and out.logits is not None:
        return out.logits
    raise RuntimeError(f"model {type(model)} produced no logits")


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
    for ids in sequences:
        input_ids = ids.unsqueeze(0).to(device)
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

    device_t = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    samples = read_text_samples(calib, limit=args.max_samples)
    tokenizer = AutoTokenizer.from_pretrained(
        args.fp_model_dir, trust_remote_code=args.trust_remote_code
    )
    sequences = tokenize_samples(tokenizer, samples, max_length=args.max_length)
    print(f"[smolvlm-eval] {len(sequences)} sequences on {device_t}", flush=True)

    model = _load_model(args.fp_model_dir, dtype, device_t, args.trust_remote_code)
    if device_t.type == "cpu":
        model = model.to(device_t)
    model.eval()

    print("[smolvlm-eval] FP forward…", flush=True)
    fp_metrics_d, fp_logits = collect_logits_and_nll(model, sequences, device_t)
    print(
        f"[smolvlm-eval] FP loss={fp_metrics_d['loss']:.6f} "
        f"ppl={fp_metrics_d['ppl']:.4f}",
        flush=True,
    )

    print(f"[smolvlm-eval] apply dequant weights from {args.quant_dir}", flush=True)
    apply_counts = apply_quant_weights_inplace(
        model, args.quant_dir, device=device_t, dtype=dtype
    )
    print(f"[smolvlm-eval] applied: {apply_counts}", flush=True)

    print("[smolvlm-eval] quant forward…", flush=True)
    q_metrics_d, q_logits = collect_logits_and_nll(model, sequences, device_t)
    print(
        f"[smolvlm-eval] quant loss={q_metrics_d['loss']:.6f} "
        f"ppl={q_metrics_d['ppl']:.4f}",
        flush=True,
    )

    distance = distance_from_logit_pairs(fp_logits, q_logits)
    print(
        f"[smolvlm-eval] KL(fp||q)={distance.kl_fp_to_q:.6f} "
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
            "fp_model_dir": str(args.fp_model_dir),
            "quant_dir": str(args.quant_dir),
            "calibration_file": str(calib),
            "max_samples": args.max_samples,
            "max_length": args.max_length,
            "device": str(device_t),
            "dtype": args.dtype,
            "apply_counts": apply_counts,
            "model_class": type(model).__name__,
            "metric_sources": {
                "ppl_loss": "next-token NLL on text calibration (language path)",
                "kl": "token-level KL(P_fp || P_q) after weight-only dequant",
            },
        },
    )

    out = args.output_json or (args.quant_dir / "eval_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\n[smolvlm-eval] wrote {out}", flush=True)

    del model, fp_logits, q_logits
    if device_t.type == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
