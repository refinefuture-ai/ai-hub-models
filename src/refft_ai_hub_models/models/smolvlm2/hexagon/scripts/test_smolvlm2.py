#!/usr/bin/env python3
"""Functional + gate tests for SmolVLM2 on a Hexagon device.

Driven by ``scripts/run_tests.sh``. Reuses the device driver and log parser from
``bench_smolvlm2`` so the tests exercise exactly the same production launch path
as the benchmark: no ``REFFT_*`` override, greedy sampler, CLI warmup off.

Checks, in order:

  bundle_load        LoadBundle reports the expected geometry (32 layers,
                     4096 KV, 9 prefill programs, vision on DSP)
  text_generation    every text prompt lands on a prefill program, produces a
                     non-empty completion and reports TTFT + decode rate
  prefill_sentinel   the short chat prompt reproduces refft's first-token
                     sentinel, which is the prefill numeric-quality gate
  multi_chunk        an over-long prompt is served by the C=128 rtbase ladder
  vision_dsp         image prompts run the encoder and connector on the DSP
                     (path=dsp_full) and inject 64 tokens per 512px tile
  decode_gate        decode throughput clears the refft device gate
  prefill_gate       prefill throughput clears the configured floor

Exit code is 0 only when every selected check passes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_smolvlm2 import (  # noqa: E402
    AdbTransport, Device, SshTransport, Transport, load_prompts, parse_log,
)

# Gates, all measured against the Genie KPI counters.
#
#   decode_tokens_per_second   refft device gate for the SmolVLM2 decode path
#   prefill_tokens_per_second  floor across the whole prefill ladder; the
#                              multi-chunk case is the slowest per-token path
#   first_token_id             refft prefill quality sentinel for the short chat
#                              prompt under greedy sampling
DEFAULT_GATES = {
    "decode_tokens_per_second": 20.0,
    "prefill_tokens_per_second": 200.0,
    "vision_encode_max_ms": 2000.0,
    "prefill_sentinel_prompt_id": "chat_short",
    "prefill_sentinel_first_token": 339,
    # v2026.07.26.00 segfaults during teardown after emitting every metric. The
    # exit code is therefore tracked as its own check instead of gating each
    # functional assertion; set to None once a release exits cleanly.
    "known_exit_code": 139,
}


@dataclass
class Result:
    name: str
    passed: bool
    detail: str


class Runner:
    def __init__(self, dev: Device, args: argparse.Namespace, log_dir: Path):
        self.dev = dev
        self.args = args
        self.log_dir = log_dir
        self.cache: dict[str, dict[str, Any]] = {}

    def run(self, spec) -> dict[str, Any]:
        if spec.id in self.cache:
            return self.cache[spec.id]
        text, rc = self.dev.run_cli(
            prompt=spec.prompt,
            max_new_tokens=spec.max_new_tokens,
            image=spec.image,
            sampler=self.args.sampler,
            warmup=self.args.cli_warmup,
            device_id=self.args.device_id,
            timeout=self.args.timeout,
            token_ids=spec.token_ids,
        )
        (self.log_dir / f"{spec.id}.test.log").write_text(text, encoding="utf-8")
        rec = parse_log(text)
        rec["returncode"] = rc
        rec["spec"] = spec
        self.cache[spec.id] = rec
        return rec


def check(results: list[Result], name: str, ok: bool, detail: str) -> None:
    results.append(Result(name, ok, detail))
    mark = "\033[1;32mPASS\033[0m" if ok else "\033[1;31mFAIL\033[0m"
    print(f"  [{mark}] {name}: {detail}")


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    env = os.environ.get

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adb", default=env("ADB", "adb"))
    ap.add_argument("--serial", default=env("ANDROID_SERIAL", ""))
    ap.add_argument("--device-root", default=env("DEVICE_ROOT", "/data/local/tmp/refft-hexagon"))
    ap.add_argument("--device-model-dir", default=env("DEVICE_MODEL_DIR", ""))
    ap.add_argument("--device-asset-dir", default=env("DEVICE_ASSET_DIR", ""))
    ap.add_argument("--prompts-dir", type=Path,
                    default=Path(env("PROMPTS_DIR", str(root / "prompts"))))
    ap.add_argument("--report-dir", type=Path,
                    default=Path(env("REPORT_DIR", str(root / "reports"))))
    ap.add_argument("--sampler", default=env("SAMPLER", "greedy"))
    ap.add_argument("--cli-warmup", default=env("WARMUP", "false"))
    ap.add_argument("--device-id", type=int, default=int(env("RUNNER_DEVICE_ID", "0")))
    ap.add_argument("--timeout", type=int, default=int(env("BENCH_TIMEOUT", "900")))
    ap.add_argument("--target", default=env("TARGET_PLATFORM", "android"),
                    choices=["android", "linux"])
    ap.add_argument("--ssh-host", default=env("SSH_HOST", ""))
    ap.add_argument("--extra-adsp-paths", default=env("EXTRA_ADSP_PATHS", ""))
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args(argv)

    if not args.device_model_dir:
        print("error: DEVICE_MODEL_DIR is required (run through scripts/run_tests.sh)",
              file=sys.stderr)
        return 2

    gates = dict(DEFAULT_GATES)
    if args.target == "linux":
        if not args.ssh_host:
            print("error: --target linux needs --ssh-host user@host", file=sys.stderr)
            return 2
        transport: Transport = SshTransport(host=args.ssh_host)
    else:
        transport = AdbTransport(adb=args.adb, serial=args.serial)
    dev = Device(transport=transport, root=args.device_root,
                 model_dir=args.device_model_dir, asset_dir=args.device_asset_dir,
                 extra_adsp_paths=tuple(p for p in args.extra_adsp_paths.split(":") if p))

    text_specs = load_prompts(args.prompts_dir / "text_prompts.json", "text")
    vision_specs = ([] if args.skip_vision
                    else load_prompts(args.prompts_dir / "vision_prompts.json", "vision"))

    log_dir = args.report_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    runner = Runner(dev, args, log_dir)
    results: list[Result] = []

    # -------------------------------------------------------- bundle_load --
    print("==> bundle_load")
    first = runner.run(text_specs[0])
    bundle = first.get("bundle", {})
    check(results, "bundle_load",
          bundle.get("layers") == 32
          and bundle.get("kv_capacity") == 4096
          and bundle.get("prefill_programs", 0) >= 9
          and bundle.get("vision_on_dsp") is True,
          f"layers={bundle.get('layers')} kv={bundle.get('kv_capacity')} "
          f"prefills={bundle.get('prefill_programs')} vision_dsp={bundle.get('vision_on_dsp')}")

    # ---------------------------------------------------- text_generation --
    print("==> text_generation")
    for spec in text_specs:
        rec = runner.run(spec)
        ok = (rec["ok"]
              and bool(rec.get("completion"))
              and rec.get("generated_tokens", 0) > 0)
        check(results, f"text:{spec.id}", ok,
              f"C={rec.get('prefill_c')} tokens={rec.get('prompt_tokens')} "
              f"TTFT={rec.get('ttft_ms', float('nan')):.1f} ms "
              f"decode={rec.get('decode_tokens_per_second', float('nan')):.1f} tok/s "
              f"-> {rec.get('completion', '')[:60]!r}")
        if spec.target_prefill_c is not None:
            check(results, f"prefill_program:{spec.id}",
                  rec.get("prefill_c") == spec.target_prefill_c,
                  f"expected C={spec.target_prefill_c}, got C={rec.get('prefill_c')}")

    # --------------------------------------------------- prefill_sentinel --
    print("==> prefill_sentinel")
    sentinel_id = gates["prefill_sentinel_prompt_id"]
    sentinel = runner.cache.get(sentinel_id, {})
    check(results, "prefill_sentinel",
          sentinel.get("first_token_id") == gates["prefill_sentinel_first_token"],
          f"{sentinel_id} first_token={sentinel.get('first_token_id')} "
          f"(expected {gates['prefill_sentinel_first_token']})")

    # ---------------------------------------------------------- multi_chunk --
    print("==> multi_chunk")
    multi = next((r for r in runner.cache.values() if r.get("multi_chunk_prefill")), None)
    if multi:
        mc = multi["multi_chunk_prefill"]
        check(results, "multi_chunk", mc["chunk"] == 128 and mc["n_chunks"] >= 2,
              f"n_chunks={mc['n_chunks']} chunk={mc['chunk']} total_c={mc['total_c']}")
    else:
        check(results, "multi_chunk", False,
              "no prompt exercised the multi-chunk prefill ladder")

    # ----------------------------------------------------------- vision_dsp --
    if vision_specs:
        print("==> vision_dsp")
        for spec in vision_specs:
            rec = runner.run(spec)
            vis = rec.get("vision", {})
            ok = (rec["ok"]
                  and bool(rec.get("completion"))
                  and vis.get("path") == "dsp_full"
                  and vis.get("tokens") == 64
                  and rec.get("vision_tokens") == 64
                  and vis.get("total_ms", 1e9) <= gates["vision_encode_max_ms"])
            check(results, f"vision:{spec.id}", ok,
                  f"C={rec.get('prefill_c')} vision_tokens={rec.get('vision_tokens')} "
                  f"encode={vis.get('total_ms')} ms path={vis.get('path')} "
                  f"-> {rec.get('completion', '')[:60]!r}")

    # ---------------------------------------------------------------- gates --
    print("==> throughput gates")
    decodes = [(k, r["decode_tokens_per_second"]) for k, r in runner.cache.items()
               if "decode_tokens_per_second" in r]
    worst_decode = min(decodes, key=lambda kv: kv[1]) if decodes else None
    check(results, "decode_gate",
          bool(worst_decode) and worst_decode[1] >= gates["decode_tokens_per_second"],
          f"worst {worst_decode[0]}={worst_decode[1]:.1f} tok/s "
          f">= {gates['decode_tokens_per_second']} tok/s" if worst_decode else "no data")

    # Text only: for an image prompt the genie prompt_processing_rate divides the
    # text token count by a TTFT that is dominated by the vision encode, so it
    # measures the vision path, not the prefill programs. That path has its own
    # vision_encode_max_ms gate above.
    text_ids = {s.id for s in text_specs}
    prefills = [(k, r["prefill_tokens_per_second"]) for k, r in runner.cache.items()
                if k in text_ids and "prefill_tokens_per_second" in r]
    worst_prefill = min(prefills, key=lambda kv: kv[1]) if prefills else None
    check(results, "prefill_gate",
          bool(worst_prefill) and worst_prefill[1] >= gates["prefill_tokens_per_second"],
          f"worst text {worst_prefill[0]}={worst_prefill[1]:.1f} tok/s "
          f">= {gates['prefill_tokens_per_second']} tok/s" if worst_prefill else "no data")

    peak_prefill = max(prefills, key=lambda kv: kv[1]) if prefills else None
    check(results, "prefill_peak_at_c64",
          bool(peak_prefill) and runner.cache[peak_prefill[0]].get("prefill_c") == 64,
          f"peak text prefill {peak_prefill[0]}={peak_prefill[1]:.1f} tok/s at "
          f"C={runner.cache[peak_prefill[0]].get('prefill_c')} (expected C=64)"
          if peak_prefill else "no data")

    # ------------------------------------------------------------ exit_code --
    # Tracked separately so a teardown crash is visible without masking the
    # functional results, which are all produced before the process exits.
    print("==> process exit")
    codes = sorted({r.get("returncode") for r in runner.cache.values()})
    expected = gates["known_exit_code"]
    if expected is None:
        check(results, "clean_exit", codes == [0], f"exit codes {codes}, expected [0]")
    else:
        check(results, "known_exit_code", codes == [expected],
              f"exit codes {codes} match the known teardown segfault "
              f"({expected}); metrics are emitted before it")

    # --------------------------------------------------------------- report --
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "gates": gates,
        "checks": [{"name": r.name, "passed": r.passed, "detail": r.detail} for r in results],
        "runs": {
            k: {kk: vv for kk, vv in v.items() if kk != "spec"}
            for k, v in runner.cache.items()
        },
    }
    out = args.report_dir / "test_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    failed = [r.name for r in results if not r.passed]
    print()
    print(f"==> {len(results) - len(failed)}/{len(results)} checks passed; report: {out}")
    if failed:
        print(f"==> failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
