# Copyright 2026 REFFT authors.
"""Bench SmolVLM HMX dual-buffer Linear on real (m,k,n) workloads.

Default mode (production): emit_linear_u8i4_mma. Target decode layer sum
supports full-model TPS≥20.

Usage::

    PYTHONPATH=refft/.../python/src:refft/.../python \\
      python -m smolvlm2.benches.bench_linear_hmx --host 127.0.0.1 --port 5610
"""

from __future__ import annotations

import argparse
import sys

from refft.visa import HMX_AH_KTILE_BYTES, HMX_CONFIG_BYTES, ProgramBuilder

from smolvlm2.benches.harness import (
    add_device_args,
    connect,
    print_results,
    random_wh_i4_page,
    run_builder_bench,
)
from smolvlm2.benches.workloads import DEFAULT_WL
from smolvlm2.ops import (
    ah_act_bytes,
    emit_linear_u8i4_mma,
    fused_ah_out_elems,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_device_args(ap)
    ap.add_argument(
        "--which",
        default="decode",
        choices=("decode", "prefill", "all"),
        help="Subset of linear shapes.",
    )
    args = ap.parse_args(argv)

    wl = DEFAULT_WL
    shapes = wl.linear_shapes()
    if args.which == "decode":
        shapes = [s for s in shapes if s[0].endswith("_decode")]
    elif args.which == "prefill":
        shapes = [s for s in shapes if s[0].endswith("_prefill")]

    dev = connect(args.host, args.port)
    results = []
    for name, m, k, n in shapes:
        wblob = random_wh_i4_page(n, k, seed=hash(name) & 0xFFFF)

        def build(b: ProgramBuilder, m=m, k=k, n=n) -> None:
            # Weight page external. Act is **host-prepacked** AH (no DSP pack).
            ah_sz = ah_act_bytes(m, k)
            ah = b.frame.alloc_bytes(ah_sz, "ah", align=HMX_AH_KTILE_BYTES)
            scales = b.frame.alloc_bytes(m * 4, "scales")
            out = b.frame.alloc_bytes(fused_ah_out_elems(m, n) * 2, "out_ah")
            cfg = b.frame.alloc_bytes(HMX_CONFIG_BYTES, "hmx", align=HMX_AH_KTILE_BYTES)
            b.hmx_setup(cfg)
            # DMA host AH (zeros) — layout already AH, never pack_act_to_ah.
            emit_linear_u8i4_mma(b, out, ah, scales, m, k, n, 0, 0, hmx_config=cfg)

        try:
            r = run_builder_bench(
                dev,
                f"linear_hmx.{name}_m{m}_k{k}_n{n}",
                build,
                weight_blob=wblob,
                iters=args.iters,
                warmup=args.warmup,
                scratch=8 << 20,
            )
            results.append(r)
            print(r.line(), flush=True)
        except Exception as e:
            print(f"SKIP {name}: {e}", file=sys.stderr, flush=True)

    print_results("SmolVLM HMX Linear", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
