# Copyright 2026 REFFT authors.
"""Bench SmolVLM SDPA paths (device microbench A/B).

Compares fused SdpaFp16 vs multi-step Dot+SoftmaxOnlineMerge on real SmolVLM
geometry (GQA 15/5, hd=64) at decode m=1 and prefill C in {14, 36, 64}.

Also measures contiguous [K|V] zero-copy vs separate K/V + memcpy pack for the
fused path (production prefill layout).

Usage::

    PYTHONPATH=refft/native/hexagon/python/src:\\
               refft/native/hexagon/python \\
      python -m smolvlm2.benches.bench_sdpa --host 127.0.0.1 --port 5610

    # subset
    python -m smolvlm2.benches.bench_sdpa --tokens 14,36 --paths fused_fp16,steps_f32
"""

from __future__ import annotations

import argparse
import math
import sys

from refft.visa import HVX_VEC_BYTES, ProgramBuilder

from smolvlm2.benches.harness import (
    add_device_args,
    connect,
    print_results,
    run_builder_bench,
)
from smolvlm2.benches.workloads import DEFAULT_WL
from smolvlm2.ops.sdpa import (
    SDPA_PATH_F16_SCORES,
    SDPA_PATH_FUSED_FP16,
    SDPA_PATH_STEPS_F32,
    emit_sdpa,
)

# Prefill chunk sizes of interest: gate C=14, AUTO=36, longer tail.
_DEFAULT_TOKENS = (1, 14, 36, 64)
_DEFAULT_PATHS = (
    SDPA_PATH_FUSED_FP16,
    SDPA_PATH_STEPS_F32,
    SDPA_PATH_F16_SCORES,
)
# Contig layout only meaningful for fused_fp16 (zero-copy vs memcpy pack).
_LAYOUTS = ("contig", "split")


def _parse_csv_ints(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_csv_str(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _scratch_for(tokens: int, path: str) -> int:
    """Scratch budget: multi-step + f16 table needs more headroom."""
    base = 8 << 20
    if path == SDPA_PATH_F16_SCORES:
        # Softmax exp2 table is 256 KiB + align + scores/w/acc.
        return max(base, 12 << 20)
    if tokens >= 64 and path == SDPA_PATH_STEPS_F32:
        return max(base, 12 << 20)
    return base


def _build_case(
    b: ProgramBuilder,
    *,
    tokens: int,
    path: str,
    layout: str,
    hd: int,
    qh: int,
    kvh: int,
    scale: float,
) -> None:
    qw = qh * hd
    kvw = kvh * hd
    q_bytes = tokens * qw * 2
    kv_half = tokens * kvw * 2
    q = b.frame.alloc_bytes(q_bytes, "q")
    attn = b.frame.alloc_bytes(q_bytes, "attn")
    b.load_gpr_f32(3, scale)

    if layout == "contig":
        # Production prefill: contiguous [K|V] for fused zero-copy.
        kv = b.frame.alloc_bytes(2 * kv_half, "kv", align=HVX_VEC_BYTES)
        k = kv.slice(0, kv_half)
        v = kv.slice(kv_half, kv_half)
    else:
        k = b.frame.alloc_bytes(kv_half, "k")
        v = b.frame.alloc_bytes(kv_half, "v")

    emit_sdpa(b, attn, q, k, v, hd, qh, kvh, tokens, scale_gpr=3, kv_tile=0, path=path)


def _case_name(path: str, tokens: int, layout: str) -> str:
    return f"sdpa.{path}.c{tokens}.{layout}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_device_args(ap)
    ap.add_argument(
        "--tokens",
        default=",".join(str(t) for t in _DEFAULT_TOKENS),
        help="Comma list of token counts (m / prefill C).",
    )
    ap.add_argument(
        "--paths",
        default=",".join(_DEFAULT_PATHS),
        help="Comma list: fused_fp16,steps_f32,f16_scores.",
    )
    ap.add_argument(
        "--layouts",
        default="contig,split",
        help="K/V layout: contig=[K|V] pack, split=separate buffers.",
    )
    args = ap.parse_args(argv)

    tokens_list = _parse_csv_ints(args.tokens)
    paths = _parse_csv_str(args.paths)
    layouts = _parse_csv_str(args.layouts)
    for p in paths:
        if p not in (SDPA_PATH_FUSED_FP16, SDPA_PATH_STEPS_F32, SDPA_PATH_F16_SCORES):
            print(f"unknown path {p!r} (scratch f16 A/B only)", file=sys.stderr)
            return 2
    for lay in layouts:
        if lay not in _LAYOUTS:
            print(f"unknown layout {lay!r}", file=sys.stderr)
            return 2

    wl = DEFAULT_WL
    hd, qh, kvh = wl.head_dim, wl.heads, wl.kv_heads
    scale = 1.0 / math.sqrt(float(hd))
    layers = wl.layers

    # Case matrix: skip f16_scores×split redundancy (layout does not change
    # multi-step much; still run both for fused). Prefer one layout for steps
    # unless user asked only for split.
    cases: list[tuple[str, int, str]] = []
    for T in tokens_list:
        for path in paths:
            if path == SDPA_PATH_FUSED_FP16:
                for lay in layouts:
                    cases.append((path, T, lay))
            else:
                # Multi-step: layout only affects if fused pack runs; force
                # steps never packs — use contig alloc for locality consistency.
                lay = "contig" if "contig" in layouts else layouts[0]
                cases.append((path, T, lay))

    dev = connect(args.host, args.port)
    results = []
    print(
        f"# SmolVLM SDPA A/B  GQA={qh}/{kvh} hd={hd} layers={layers}  "
        f"iters={args.iters} warmup={args.warmup}",
        flush=True,
    )
    print(f"# tokens={tokens_list} paths={paths} layouts={layouts}", flush=True)
    print("# wall = single op (one layer). ×32 ≈ full-model sdpa region.", flush=True)

    for path, T, layout in cases:
        name = _case_name(path, T, layout)

        def build(b: ProgramBuilder, _T=T, _path=path, _lay=layout) -> None:
            _build_case(
                b,
                tokens=_T,
                path=_path,
                layout=_lay,
                hd=hd,
                qh=qh,
                kvh=kvh,
                scale=scale,
            )

        try:
            r = run_builder_bench(
                dev,
                name,
                build,
                iters=args.iters,
                warmup=args.warmup,
                scratch=_scratch_for(T, path),
            )
            # Annotate projected 32-layer cost.
            proj_ms = r.us_mean * layers / 1000.0
            r.notes = f"~{proj_ms:.1f}ms×{layers}L"
            results.append(r)
            print(r.line(), flush=True)
        except Exception as e:
            print(f"SKIP {name}: {e}", file=sys.stderr)

    print_results("SmolVLM SDPA path A/B", results)

    # Summary table: best path per C.
    by_c: dict = {}
    for r in results:
        # name: sdpa.{path}.c{T}.{layout}
        parts = r.name.split(".")
        if len(parts) < 4:
            continue
        path, ctag, lay = parts[1], parts[2], parts[3]
        T = int(ctag[1:])
        by_c.setdefault(T, []).append((path, lay, r.us_mean))

    if by_c:
        print("\n=== best per C (us/layer, lower better) ===")
        print(f"{'C':>4}  {'path':16s}  {'layout':8s}  {'us/L':>10}  {'ms×32L':>10}")
        for T in sorted(by_c):
            best = min(by_c[T], key=lambda x: x[2])
            path, lay, us = best
            print(
                f"{T:4d}  {path:16s}  {lay:8s}  {us:10.1f}  "
                f"{us * layers / 1000.0:10.2f}"
            )
            # Also print ratio vs fused_fp16 contig if present.
            fused = [
                x for x in by_c[T] if x[0] == SDPA_PATH_FUSED_FP16 and x[1] == "contig"
            ]
            if fused and best[0] != SDPA_PATH_FUSED_FP16:
                base = fused[0][2]
                print(
                    f"      vs fused_fp16.contig: "
                    f"{best[2] / base:.2f}× ({best[2] - base:+.1f} us)"
                )

        print("\n=== fused_fp16 contig vs split (memcpy pack cost) ===")
        for T in sorted(by_c):
            contig = [
                x for x in by_c[T] if x[0] == SDPA_PATH_FUSED_FP16 and x[1] == "contig"
            ]
            split = [
                x for x in by_c[T] if x[0] == SDPA_PATH_FUSED_FP16 and x[1] == "split"
            ]
            if contig and split:
                cu, su = contig[0][2], split[0][2]
                print(
                    f"C={T:3d}  contig={cu:8.1f} us  split={su:8.1f} us  "
                    f"Δ={su - cu:+.1f} us ({su / cu:.2f}×)"
                )

        print("\n=== fused_fp16 vs steps_f32 (contig) ===")
        for T in sorted(by_c):
            fused = [
                x for x in by_c[T] if x[0] == SDPA_PATH_FUSED_FP16 and x[1] == "contig"
            ]
            steps = [x for x in by_c[T] if x[0] == SDPA_PATH_STEPS_F32]
            if fused and steps:
                fu, st = fused[0][2], steps[0][2]
                print(
                    f"C={T:3d}  fused={fu:8.1f} us  steps={st:8.1f} us  "
                    f"steps/fused={st / fu:.2f}×  "
                    f"Δ={st - fu:+.1f} us/L  "
                    f"Δ×32={(st - fu) * layers / 1000.0:+.1f} ms"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
