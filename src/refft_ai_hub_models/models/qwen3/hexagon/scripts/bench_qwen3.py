#!/usr/bin/env python3
"""Measure Qwen3-4B-Instruct-2507 on a Hexagon device and emit ``perf.yaml``.

Driven by ``scripts/run_perf.sh`` (which sources ``scripts/env.sh`` and exports
the configuration); it can also be called directly with explicit flags.

For every prompt in ``prompts/*.json`` the harness runs the on-device
``refft-hexagon cli`` (serving RFTB / directory bundle only -- never model-specific
``*_cli`` binaries) ``--bench-warmup-iters`` times to discard, then ``--iters``
times to record, parses the runtime's own metric lines, and writes:

  reports/runs/<device>.json   every parsed iteration
  reports/logs/*.log           the raw device output per iteration
  perf.yaml                    the aggregated, checked-in performance record

Production path: ``refft-hexagon cli --model <serving.v1 bundle>``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
import shutil
from pathlib import Path
from typing import Any

# Marketing names for the SoCs this model has been brought up on. Unknown parts
# fall back to the raw ro.soc.model string rather than guessing.
SOC_TABLE: dict[str, tuple[str, str]] = {
    "SM8850": ("Snapdragon 8 Elite Gen 5", "qualcomm-snapdragon-8-elite-gen5"),
    "SM8750": ("Snapdragon 8 Elite", "qualcomm-snapdragon-8-elite"),
    "SM8650": ("Snapdragon 8 Gen 3", "qualcomm-snapdragon-8gen3"),
    "QCS9075": ("Dragonwing IQ-9075", "qualcomm-qcs9075"),
}

# Runtime errors whose root cause has been established by debugging, so a
# blocked device records why it is blocked rather than just what it printed.
KNOWN_FAILURES: dict[str, str] = {
    "basic_string::_M_create": (
        "refft::app::ResolveLmApplicationComponentDefaults passes the --model "
        "serving-bundle directory straight to refft::utils::ReadTextFileOnce, "
        "which sizes a std::string from a directory handle and throws "
        "std::length_error. Confirmed under gdb (breakpoint on "
        "ReadTextFileOnce shows the bundle directory as its argument) and with "
        "strace (openat of the bundle directory immediately before the throw). "
        "It happens during shared CLI/server component resolution, before any "
        "model or DSP work, and affects both `cli` and `serve`; passing "
        "--token_ids, explicit --tokenizer/--preprocessor/"
        "--postprocessor, or a different tokenizer_dir does not avoid it. The "
        "same release's android-aarch64 package loads the same bundle fine, so "
        "this is a per-platform build divergence, not a bundle problem."
    ),
}

# ------------------------------------------------------------------ parsing --

# Full progress line (smol/glm-style). Qwen3 currently prints a shorter form.
RE_FIRST_TOKEN = re.compile(
    r"\[visa_lm\] first_token=(?P<first_token>-?\d+) C=(?P<prefill_c>\d+) "
    r"prefill=(?P<prefill_tps>[\d.]+) tok/s \((?P<prefill_ms>[\d.]+) ms\) "
    r"vision=(?P<vision_ms>[\d.]+) ms pack=(?P<pack_ms>[\d.]+) ms "
    r"launch=(?P<launch_ms>[\d.]+) ms TTFT=(?P<ttft_s>[\d.]+)s "
    r"vision_tokens=(?P<vision_tokens>\d+) multi=(?P<multi>\d+)"
)
# Qwen3 short form: first_token=N pack_n=C real_n=R
RE_FIRST_TOKEN_SHORT = re.compile(
    r"\[visa_lm\] first_token=(?P<first_token>-?\d+)"
    r"(?:\s+pack_n=(?P<prefill_c>\d+))?"
    r"(?:\s+real_n=(?P<real_n>\d+))?"
)
RE_RIGHT_PAD = re.compile(
    r"\[visa_lm\] right-pad prompt (?P<real_n>\d+) → C=(?P<prefill_c>\d+)"
)
RE_GENERATE = re.compile(
    r"\[visa_lm\] generate new=(?P<new_tokens>\d+) decode=(?P<decode_tps>[\d.]+) tok/s "
    r"\(pack=(?P<pack_ms>[\d.]+) ms launch=(?P<launch_ms>[\d.]+) ms / (?P<steps>\d+) steps\)"
)
RE_VISION = re.compile(
    r"\[visa_lm\] vision encode tokens=\[(?P<tokens>\d+),(?P<hidden>\d+)\] "
    r"(?P<total_ms>[\d.]+) ms \(dsp=(?P<dsp_ms>[\d.]+) ms host=(?P<host_ms>[\d.]+) ms "
    r"path=(?P<path>\w+)\)"
)
RE_MULTI_CHUNK = re.compile(
    r"\[visa_lm\] multi-chunk prefill n_chunks=(?P<n_chunks>\d+) "
    r"chunk=(?P<chunk>\d+) C=(?P<total_c>\d+)"
)
RE_KPIS = re.compile(
    r"\[metrics\.genie\.query\.kpis\] num_prompt_tokens=(?P<prompt_tokens>\d+) "
    r"prompt_processing_rate=(?P<prefill_rate>[\d.]+) "
    r"time_to_first_token_ms=(?P<ttft_ms>[\d.]+) "
    r"num_generated_tokens=(?P<generated_tokens>\d+) "
    r"token_generation_rate=(?P<decode_rate>[\d.]+) "
    r"token_generation_time_ms=(?P<decode_ms>[\d.]+)"
)
RE_LATENCY = re.compile(
    r"\[metrics\.vllm\.latency\] mean_ttft_ms=(?P<ttft_ms>[\d.]+) "
    r"mean_tpot_ms=(?P<tpot_ms>[\d.]+) mean_itl_ms=(?P<itl_ms>[\d.]+) "
    r"mean_e2el_ms=(?P<e2e_ms>[\d.]+)"
)
RE_INIT = re.compile(
    r"\[metrics\.genie\.create\] event=GenieDialog_create init_time_ms=(?P<init_ms>[\d.]+)"
)
RE_QUERY = re.compile(
    r"\[metrics\.genie\.query\] event=GenieDialog_query duration_ms=(?P<duration_ms>[\d.]+)"
)
RE_LOADBUNDLE = re.compile(
    r"\[visa_lm\] LoadBundle ok layers=(?P<layers>\d+) kv_cap=(?P<kv_cap>\d+) "
    r"prefills=(?P<prefills>\d+) vision_dsp=(?P<vision_dsp>\d+)"
)
# Strips the CLI spinner frames that share a line with real output.
RE_SPINNER = re.compile(r"\[(?:generating|warmup)\s*\]\s*[|/\\-]?")

# Generic capture of every `[metrics.<namespace>] k=v k=v ...` line the runtime
# prints, so perf.yaml can carry all of them verbatim and the consumer decides
# which family to read.
RE_VISA_FIRST = re.compile(
    r"\[visa_lm\] first_token=(?P<first_token>-?\d+)"
)
RE_VISA_LOAD = re.compile(
    r"\[visa_lm\] LoadBundle ok layers=(?P<layers>\d+) kv_cap=(?P<kv_cap>\d+) "
    r"prefills=(?P<prefills>\d+) vision_dsp=(?P<vision_dsp>\d+)"
)
RE_ERROR = re.compile(r"refft_(?:cli|server) error: .*")
RE_METRIC_LINE = re.compile(r"\[metrics\.([\w.]+)\]\s+(.*)")
RE_METRIC_KV = re.compile(r"([A-Za-z_][\w.]*)=([^\s]+)")


def parse_metric_lines(text: str) -> dict[str, dict[str, Any]]:
    """Collect every `[metrics.*]` line into {namespace: {key: value}}.

    Values are converted to int/float when they look numeric and left as
    strings otherwise. Later lines in the same namespace update earlier ones,
    which matters only for the repeated per-request families.
    """
    out: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        m = RE_METRIC_LINE.search(line)
        if not m:
            continue
        ns, body = m.group(1), m.group(2)
        bucket = out.setdefault(ns, {})
        for key, raw in RE_METRIC_KV.findall(body):
            bucket[key] = coerce(raw)
    return out


def coerce(raw: str) -> Any:
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_log(text: str) -> dict[str, Any]:
    """Turn one device run's stdout into a metric dict.

    The reported metrics -- the ones that reach ``perf.yaml`` -- come from the
    ``[metrics.genie.*]`` lines, which are the runtime's own KPI surface. The
    ``[visa_lm]`` progress lines are kept under ``runtime_internal`` because
    they carry information genie does not report (the prefill program that was
    selected, the sampled first token, the vision encode split) and are useful
    when a number needs to be explained, but they never override genie.
    """
    rec: dict[str, Any] = {}
    internal: dict[str, Any] = {}

    vf = RE_VISA_FIRST.search(text)
    if vf:
        rec["first_token_id"] = int(vf["first_token"])
    vl = RE_VISA_LOAD.search(text)
    if vl:
        rec["bundle"] = {
            "layers": int(vl["layers"]),
            "kv_capacity": int(vl["kv_cap"]),
            "prefill_programs": int(vl["prefills"]),
            "vision_on_dsp": bool(int(vl["vision_dsp"])),
        }
    ft = RE_FIRST_TOKEN.search(text)
    if ft:
        # Full progress line (when the runtime prints TTFT/prefill rates).
        rec["first_token_id"] = int(ft["first_token"])
        rec["prefill_c"] = int(ft["prefill_c"])
        rec["vision_ms"] = float(ft["vision_ms"])
        rec["vision_tokens"] = int(ft["vision_tokens"])
        rec["multi_chunk"] = bool(int(ft["multi"]))
        internal["prefill_tokens_per_second"] = float(ft["prefill_tps"])
        internal["prefill_ms"] = float(ft["prefill_ms"])
        internal["prefill_pack_ms"] = float(ft["pack_ms"])
        internal["prefill_launch_ms"] = float(ft["launch_ms"])
        internal["ttft_ms"] = float(ft["ttft_s"]) * 1000.0
        launch = float(ft["launch_ms"])
        if launch > 0:
            internal["prefill_tokens_per_second_dsp_only"] = round(
                int(ft["prefill_c"]) / launch * 1000.0, 4)
    else:
        # Qwen3 short progress form + right-pad line.
        fts = RE_FIRST_TOKEN_SHORT.search(text)
        if fts:
            rec["first_token_id"] = int(fts["first_token"])
            if fts.group("prefill_c"):
                rec["prefill_c"] = int(fts["prefill_c"])
        rp = RE_RIGHT_PAD.search(text)
        if rp:
            rec["prefill_c"] = int(rp["prefill_c"])
            rec["real_prompt_tokens"] = int(rp["real_n"])

    gen = RE_GENERATE.search(text)
    if gen:
        rec["decode_steps"] = int(gen["steps"])
        internal["generated_tokens"] = int(gen["new_tokens"])
        internal["decode_tokens_per_second"] = float(gen["decode_tps"])

    vis = RE_VISION.search(text)
    if vis:
        rec["vision"] = {
            "tokens": int(vis["tokens"]),
            "hidden": int(vis["hidden"]),
            "total_ms": float(vis["total_ms"]),
            "dsp_ms": float(vis["dsp_ms"]),
            "host_ms": float(vis["host_ms"]),
            "path": vis["path"],
        }

    chunks = RE_MULTI_CHUNK.search(text)
    if chunks:
        rec["multi_chunk_prefill"] = {
            "n_chunks": int(chunks["n_chunks"]),
            "chunk": int(chunks["chunk"]),
            "total_c": int(chunks["total_c"]),
        }

    # [metrics.genie.query.kpis] -- authoritative for everything it reports.
    kpi = RE_KPIS.search(text)
    if kpi:
        rec["prompt_tokens"] = int(kpi["prompt_tokens"])
        rec["generated_tokens"] = int(kpi["generated_tokens"])
        rec["ttft_ms"] = float(kpi["ttft_ms"])
        rec["prefill_tokens_per_second"] = float(kpi["prefill_rate"])
        rec["decode_tokens_per_second"] = float(kpi["decode_rate"])
        rec["decode_ms"] = float(kpi["decode_ms"])

    lat = RE_LATENCY.search(text)
    if lat:
        rec["mean_tpot_ms"] = float(lat["tpot_ms"])
        internal["end_to_end_ms"] = float(lat["e2e_ms"])

    query = RE_QUERY.search(text)
    if query:
        rec["end_to_end_ms"] = float(query["duration_ms"])

    init = RE_INIT.search(text)
    if init:
        rec["model_init_ms"] = float(init["init_ms"])

    if internal:
        rec["runtime_internal"] = internal

    load = RE_LOADBUNDLE.search(text)
    if load:
        rec["bundle"] = {
            "layers": int(load["layers"]),
            "kv_capacity": int(load["kv_cap"]),
            "prefill_programs": int(load["prefills"]),
            "vision_on_dsp": bool(int(load["vision_dsp"])),
        }

    # Every [metrics.*] family, verbatim, so nothing the runtime reported is
    # lost on the way to perf.yaml.
    rec["metrics"] = parse_metric_lines(text)

    err = RE_ERROR.search(text)
    if err:
        rec["error"] = err.group(0).strip()

    rec["completion"] = extract_completion(text)
    # A run counts only when the genie KPI line was emitted, i.e. generation
    # completed and the runtime reported its own numbers.
    rec["ok"] = bool(kpi)
    return rec


def extract_completion(text: str) -> str:
    """Recover the generated text, which the CLI prints between the progress
    spinner and the metrics block."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if "[generating] done" in line:
            start = i
            break
    if start is None:
        return ""
    out: list[str] = []
    for i, line in enumerate(lines[start:]):
        if line.lstrip().startswith("[metrics."):
            break
        if i == 0:
            # The "done" marker shares its line with the leading completion text.
            line = line.split("[generating] done", 1)[1]
        cleaned = RE_SPINNER.sub("", line).strip()
        if cleaned:
            out.append(cleaned)
    return " ".join(out).strip()


# -------------------------------------------------------------------- device --


class Transport:
    """How a shell command reaches the device under test."""

    def shell(self, cmd: str, timeout: int | None = None) -> tuple[str, int]:
        raise NotImplementedError


@dataclass
class AdbTransport(Transport):
    """Android target reached over adb."""

    adb: str = "adb"
    serial: str = ""

    def _argv(self, cmd: str) -> list[str]:
        argv = [self.adb]
        if self.serial:
            argv += ["-s", self.serial]
        return argv + ["shell", cmd]

    def _env(self) -> dict[str, str]:
        # An empty ANDROID_SERIAL makes adb fail with "device '' not found".
        env = dict(os.environ)
        if not env.get("ANDROID_SERIAL"):
            env.pop("ANDROID_SERIAL", None)
        return env

    def shell(self, cmd: str, timeout: int | None = None) -> tuple[str, int]:
        proc = subprocess.run(self._argv(cmd), capture_output=True, text=True,
                              check=False, timeout=timeout, env=self._env())
        return proc.stdout + proc.stderr, proc.returncode

    def ensure_display_awake(self) -> None:
        """Phone HTP clocks need an interactive (screen-on) power rail."""
        self.shell(
            "input keyevent KEYCODE_WAKEUP; "
            "input keyevent KEYCODE_MENU; "
            "svc power stayon true; "
            "settings put system screen_off_timeout 1800000; "
            "input swipe 500 1800 500 800 200"
        )

    def free_cdsp_clients(self) -> None:
        """Drop leftover refft-hexagon / visa_server FastRPC holders."""
        self.shell(
            "for p in $(ps -A 2>/dev/null | "
            "grep -iE 'refft-hexagon|visa_server' | grep -v grep | "
            "awk '{print $2}'); do kill -9 $p 2>/dev/null; done; true"
        )


@dataclass
class SshTransport(Transport):
    """arm64 Linux target (e.g. Dragonwing IQ-9075) reached over ssh."""

    host: str = ""
    ssh: str = "ssh"
    opts: tuple[str, ...] = (
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=20",
    )
    password: str = ""

    def shell(self, cmd: str, timeout: int | None = None) -> tuple[str, int]:
        # Force bash -lc so `export VAR=... && binary` works on all boards.
        remote = ["bash", "-lc", cmd]
        argv = [self.ssh, *self.opts, self.host, " ".join(shlex.quote(x) for x in remote)]
        password = self.password or os.environ.get("SSH_PASSWORD") or os.environ.get(
            "REFFT_SSH_PASSWORD", "")
        if password and shutil.which("sshpass"):
            argv = ["sshpass", "-p", password, *argv]
        else:
            argv = [self.ssh, "-o", "BatchMode=yes", *self.opts, self.host,
                    " ".join(shlex.quote(x) for x in remote)]
        proc = subprocess.run(argv, capture_output=True, text=True,
                              check=False, timeout=timeout)
        return proc.stdout + proc.stderr, proc.returncode

@dataclass
class Device:
    transport: Transport
    root: str = "/data/local/tmp/refft-hexagon"
    model_dir: str = ""
    asset_dir: str = ""
    hexagon_version: str = "v81"
    # Extra ADSP search paths. On arm64 Linux the FastRPC skels live in system
    # directories, unlike Android where everything sits next to the binary.
    extra_adsp_paths: tuple[str, ...] = ()

    def identity(self) -> dict[str, str]:
        """Best-effort SoC / OS identification, per platform."""
        if isinstance(self.transport, AdbTransport):
            def prop(name: str) -> str:
                out, _ = self.transport.shell(f"getprop {name}")
                return out.strip()
            return {
                "device_model": prop("ro.product.model") or "unknown",
                "soc": prop("ro.soc.model") or "unknown",
                "os": f"Android {prop('ro.build.version.release') or 'unknown'}",
            }
        out, _ = self.transport.shell(
            "cat /sys/devices/soc0/machine 2>/dev/null; echo ---; "
            "grep -m1 PRETTY_NAME /etc/os-release 2>/dev/null; echo ---; uname -m")
        machine, os_release, arch = (out.split("---") + ["", "", ""])[:3]
        pretty = os_release.strip().split("=", 1)[-1].strip().strip('"')
        return {
            "device_model": machine.strip() or "unknown",
            "soc": machine.strip() or "unknown",
            "os": f"{pretty or 'Linux'} ({arch.strip()})",
        }

    def env_prefix(self) -> str:
        """Environment for pure ``refft-hexagon`` (serving) launches.

        On Linux IQ-9075 the FastRPC client (libcdsprpc) often lives under a
        pkg-root next to the board SDK, and the HTP skel is resolved via
        ADSP_LIBRARY_PATH including ``/`` and ``<install>/lib``.
        """
        pkg = os.environ.get(
            "PKG_ROOT",
            "/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu",
        )
        adsp_parts = ["/", f"{self.root}/lib", f"{self.root}", *self.extra_adsp_paths]
        adsp = ":".join(p for p in adsp_parts if p)
        default_mod = ("/librefft_hexagon_skel_v81.so"
                       if self.hexagon_version in ("v81", "81")
                       else "/librefft_hexagon_v73.so")
        mod = os.environ.get("REFFT_HEXAGON_MODULE_PATH", default_mod)
        arch = os.environ.get("REFFT_HEXAGON_ARCH_VERSION",
                              self.hexagon_version.lstrip("v") or "73")
        # Prefer install/lib first (may contain libcdsprpc.so); then pkg-root.
        # On Android leave pkg empty (fastrpc is system-provided).
        ld_parts = [f"{self.root}/lib", self.root]
        if pkg and not isinstance(self.transport, AdbTransport):
            ld_parts.append(pkg)
        ld = ":".join(ld_parts)
        # Use export so vars survive `&&` chains under /bin/sh and bash.
        return (
            f"cd {self.root} && "
            f"export LD_LIBRARY_PATH={ld} "
            f"ADSP_LIBRARY_PATH={adsp} "
            f"DSP_LIBRARY_PATH={adsp} "
            f"REFFT_HEXAGON_MODULE_PATH={mod} "
            f"REFFT_HEXAGON_ARCH_VERSION={arch}"
        )

    def run_cli(self, prompt: str, max_new_tokens: int, image: str | None,
                sampler: str, warmup: str, device_id: int, timeout: int,
                token_ids: list[int] | None = None) -> tuple[str, int]:
        """Invoke **only** ``refft-hexagon cli --model <serving bundle>``."""
        # Prefer flat ./refft-hexagon (linux smoke); android uses ./bin/refft-hexagon.
        bin_name = os.environ.get("REFFT_HEXAGON_BIN", "")
        if not bin_name:
            if isinstance(self.transport, AdbTransport):
                bin_name = "./bin/refft-hexagon"
            else:
                bin_name = "./refft-hexagon"
        logs = f"{self.root}/logs"
        # Android multi-component packages reject --device_id; use --runner_device_id.
        # Linux SRT package accepts --device_id and rejects --runner_device_id.
        device_flag = (["--runner_device_id", str(device_id)]
                       if isinstance(self.transport, AdbTransport)
                       else ["--device_id", str(device_id)])
        # Android uses --prompt_token_ids; linux SRT uses --token_ids.
        if token_ids:
            if isinstance(self.transport, AdbTransport):
                prompt_args = ["--prompt_token_ids", ",".join(str(i) for i in token_ids)]
            else:
                prompt_args = ["--token_ids", ",".join(str(i) for i in token_ids)]
        else:
            prompt_args = ["--prompt", shlex.quote(prompt)]
        args = [
            bin_name, "cli",
            "--model", self.model_dir,
            "--backend", "hexagon",
            *prompt_args,
            "--max_new_tokens", str(max_new_tokens),
            "--warmup", warmup,
            *device_flag,
            "--logs_dir", logs,
            "--print_perf_metrics",
        ]
        if image:
            tiles = [t if t.startswith("/") else f"{self.asset_dir}/{t}"
                     for t in (s.strip() for s in image.split(",")) if t]
            args += ["--image", ",".join(tiles)]
        _ = sampler  # greedy is the binary default; no --sampler on SRT path
        cmd = (
            f"{self.env_prefix()} && mkdir -p {logs} && "
            f"{' '.join(args)}"
        )
        return self.transport.shell(cmd, timeout=timeout)


# ------------------------------------------------------------------ harness --


@dataclass
class PromptSpec:
    id: str
    prompt: str
    kind: str
    max_new_tokens: int
    image: str | None = None
    tags: list[str] = field(default_factory=list)
    target_prefill_c: int | None = None
    token_ids: list[int] | None = None


def load_prompts(path: Path, kind: str) -> list[PromptSpec]:
    data = json.loads(path.read_text(encoding="utf-8"))
    specs = []
    for entry in data["prompts"]:
        specs.append(PromptSpec(
            id=entry["id"],
            prompt=entry["prompt"],
            kind=kind,
            max_new_tokens=int(entry.get("max_new_tokens", 32)),
            image=entry.get("image"),
            tags=list(entry.get("tags", [])),
            target_prefill_c=entry.get("target_prefill_c"),
            token_ids=entry.get("token_ids"),
        ))
    return specs


def bench_prompt(dev: Device, spec: PromptSpec, args: argparse.Namespace,
                 log_dir: Path) -> dict[str, Any]:
    if isinstance(dev.transport, AdbTransport):
        dev.transport.ensure_display_awake()
    iters: list[dict[str, Any]] = []
    total = args.warmup_iters + args.iters
    for i in range(total):
        is_warmup = i < args.warmup_iters
        label = "warmup" if is_warmup else f"iter{i - args.warmup_iters}"
        text, rc = dev.run_cli(
            prompt=spec.prompt,
            max_new_tokens=spec.max_new_tokens,
            image=spec.image,
            sampler=args.sampler,
            warmup=args.cli_warmup,
            device_id=args.device_id,
            timeout=args.timeout,
            token_ids=spec.token_ids,
        )
        (log_dir / f"{spec.id}.{label}.log").write_text(text, encoding="utf-8")
        rec = parse_log(text)
        rec["returncode"] = rc
        rec["label"] = label
        if not rec["ok"]:
            print(f"    [{spec.id}] {label}: FAILED (rc={rc}) -> "
                  f"{log_dir / f'{spec.id}.{label}.log'}", file=sys.stderr)
        else:
            print(f"    [{spec.id}] {label}: C={rec.get('prefill_c')} "
                  f"TTFT={rec['ttft_ms']:.1f} ms "
                  f"decode={rec['decode_tokens_per_second']:.1f} tok/s")
        if not is_warmup:
            iters.append(rec)
    good = [r for r in iters if r["ok"]]
    summary: dict[str, Any] = {
        "id": spec.id,
        "kind": spec.kind,
        "tags": spec.tags,
        "prompt": spec.prompt,
        "image": spec.image,
        "max_new_tokens": spec.max_new_tokens,
        "target_prefill_c": spec.target_prefill_c,
        "iterations": iters,
        "ok": bool(good),
    }
    if good:
        summary["prefill_c"] = good[0].get("prefill_c")
        summary["prompt_tokens"] = good[0].get("prompt_tokens")
        summary["generated_tokens"] = good[0].get("generated_tokens")
        summary["first_token_id"] = good[0].get("first_token_id")
        summary["completion"] = good[0].get("completion", "")
        summary["exit_codes"] = sorted({r.get("returncode") for r in good})
        for key, out in (
            ("ttft_ms", "ttft_ms"),
            ("prefill_tokens_per_second", "prefill_tokens_per_second"),
            ("decode_tokens_per_second", "decode_tokens_per_second"),
            ("mean_tpot_ms", "tpot_ms"),
            ("end_to_end_ms", "end_to_end_ms"),
            ("vision_ms", "vision_ms"),
        ):
            values = [r[key] for r in good if key in r]
            if values:
                summary[f"{out}_mean"] = round(statistics.fmean(values), 3)
                summary[f"{out}_min"] = round(min(values), 3)
                summary[f"{out}_max"] = round(max(values), 3)
        if any("vision" in r for r in good):
            summary["vision_stage"] = next(r["vision"] for r in good if "vision" in r)
        if any("multi_chunk_prefill" in r for r in good):
            summary["multi_chunk_prefill"] = next(
                r["multi_chunk_prefill"] for r in good if "multi_chunk_prefill" in r)
        init = [r["model_init_ms"] for r in good if "model_init_ms" in r]
        if init:
            summary["model_init_ms_mean"] = round(statistics.fmean(init), 3)
        summary["metrics"] = mean_metrics([r.get("metrics", {}) for r in good])
        summary["runtime_internal"] = mean_metrics(
            [{"x": r.get("runtime_internal", {})} for r in good]).get("x", {})
    return summary


def mean_metrics(per_iteration: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Average every numeric metric across iterations, keeping the runtime's own
    namespaces and key names untouched. Non-numeric values take the first run's."""
    merged: dict[str, dict[str, Any]] = {}
    for run in per_iteration:
        for ns, values in run.items():
            bucket = merged.setdefault(ns, {})
            for key, value in values.items():
                bucket.setdefault(key, []).append(value)
    out: dict[str, dict[str, Any]] = {}
    for ns, values in merged.items():
        out[ns] = {}
        for key, seq in values.items():
            numeric = [v for v in seq if isinstance(v, (int, float))
                       and not isinstance(v, bool)]
            if numeric and len(numeric) == len(seq):
                mean = statistics.fmean(numeric)
                out[ns][key] = (int(round(mean)) if all(isinstance(v, int) for v in seq)
                                else round(mean, 4))
            else:
                out[ns][key] = seq[0]
    return out


# ------------------------------------------------------------------- output --


def yaml_dump(value: Any, indent: int = 0) -> str:
    """Minimal YAML emitter (no PyYAML dependency on a clean machine)."""
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return pad + "{}\n"
        out = []
        for key, val in value.items():
            if isinstance(val, (dict, list)) and val:
                out.append(f"{pad}{key}:\n{yaml_dump(val, indent + 1)}")
            else:
                out.append(f"{pad}{key}: {scalar(val)}\n")
        return "".join(out)
    if isinstance(value, list):
        if not value:
            return pad + "[]\n"
        out = []
        for item in value:
            if isinstance(item, dict):
                body = yaml_dump(item, indent + 1)
                first, rest = body.split("\n", 1)
                out.append(f"{pad}- {first.strip()}\n{rest}")
            else:
                out.append(f"{pad}- {scalar(item)}\n")
        return "".join(out)
    return pad + scalar(value) + "\n"


def scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, list):
        return "[]"  # only reached for empty lists; non-empty go through yaml_dump
    if isinstance(value, dict):
        return "{}"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if text == "" or re.search(r'[:#\-\[\]{}",\n]', text) or text.strip() != text:
        return json.dumps(text)
    return text


def best_of(runs: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    candidates = [r for r in runs if r.get(key) is not None]
    return max(candidates, key=lambda r: r[key]) if candidates else None


def best_entry(run: dict[str, Any] | None, axis: str) -> dict[str, Any] | None:
    """Describe the winning run for one axis, with enough context to reproduce
    it: which prompt, which prefill program, and how long the prompt was."""
    if not run:
        return None
    entry = {
        "prompt_id": run["id"],
        "kind": run["kind"],
        "prompt_tokens": run.get("prompt_tokens"),
        "prefill_c": run.get("prefill_c"),
        "generated_tokens": run.get("generated_tokens"),
    }
    if axis == "prefill":
        entry["prefill_tokens_per_second"] = run.get("prefill_tokens_per_second_mean")
        entry["time_to_first_token_milliseconds"] = run.get("ttft_ms_mean")
        if run.get("vision_ms_mean"):
            entry["vision_encode_milliseconds"] = run["vision_ms_mean"]
    else:
        entry["tokens_per_second"] = run.get("decode_tokens_per_second_mean")
        entry["time_per_output_token_milliseconds"] = run.get("tpot_ms_mean")
    return entry


def build_perf(results: list[dict[str, Any]], meta: dict[str, Any],
               config: dict[str, Any]) -> dict[str, Any]:
    text_runs = [r for r in results if r["kind"] == "text" and r["ok"]]
    vision_runs = [r for r in results if r["kind"] == "vision" and r["ok"]]
    all_runs = text_runs + vision_runs

    device_key = meta["device"]
    ttfts = [r["ttft_ms_mean"] for r in text_runs]
    decodes = [r["decode_tokens_per_second_mean"] for r in text_runs]

    best_text_prefill = best_of(text_runs, "prefill_tokens_per_second_mean")
    best_text_decode = best_of(text_runs, "decode_tokens_per_second_mean")
    best_vision_decode = best_of(vision_runs, "decode_tokens_per_second_mean")

    llm_metrics: dict[str, Any] = {
        "context_length": meta["context_length"],
        "tokens_per_second": round(statistics.fmean(decodes), 4) if decodes else None,
        "tokens_per_second_peak": (
            round(best_text_decode["decode_tokens_per_second_mean"], 4)
            if best_text_decode else None),
        "time_to_first_token_range_milliseconds": {
            "min": round(min(ttfts), 4) if ttfts else None,
            "max": round(max(ttfts), 4) if ttfts else None,
        },
        "prefill_tokens_per_second_peak": (
            round(best_text_prefill["prefill_tokens_per_second_mean"], 4)
            if best_text_prefill else None),
        "model_load_milliseconds": round(statistics.fmean(
            [r["model_init_ms_mean"] for r in all_runs if "model_init_ms_mean" in r]
        ), 4) if any("model_init_ms_mean" in r for r in all_runs) else None,
    }

    # Peak prefill and peak decode generally come from different prompts:
    # prefill rate rises with the prompt length that fills a single-shot
    # program, while decode rate falls as the KV cache grows. Both are reported
    # with the prompt that produced them.
    best: dict[str, Any] = {
        "note": ("Best single measurement per axis, taken from the mean over "
                 "recorded iterations of each prompt. Peak prefill and peak "
                 "decode come from different prompts by nature."),
        "text_prefill": best_entry(best_text_prefill, "prefill"),
        "text_decode": best_entry(best_text_decode, "decode"),
    }
    if best_vision_decode:
        best["vision_decode"] = best_entry(best_vision_decode, "decode")
        best_vision_prefill = best_of(vision_runs, "prefill_tokens_per_second_mean")
        best["vision_prefill"] = best_entry(best_vision_prefill, "prefill")

    vision_metrics = None
    if vision_runs:
        v_ttfts = [r["ttft_ms_mean"] for r in vision_runs]
        v_decode = [r["decode_tokens_per_second_mean"] for r in vision_runs]
        v_encode = [r["vision_ms_mean"] for r in vision_runs if "vision_ms_mean" in r]
        stage = next((r["vision_stage"] for r in vision_runs if "vision_stage" in r), {})
        vision_metrics = {
            "tiles": 1,
            "image_size": 512,
            "vision_tokens_per_tile": stage.get("tokens", 64),
            "encode_milliseconds": {
                "mean": round(statistics.fmean(v_encode), 4) if v_encode else None,
                "min": round(min(v_encode), 4) if v_encode else None,
                "max": round(max(v_encode), 4) if v_encode else None,
            },
            "encode_path": stage.get("path"),
            "time_to_first_token_range_milliseconds": {
                "min": round(min(v_ttfts), 4),
                "max": round(max(v_ttfts), 4),
            },
            "tokens_per_second": round(statistics.fmean(v_decode), 4),
        }

    measurements = []
    for r in all_runs:
        entry: dict[str, Any] = {
            "id": r["id"],
            "kind": r["kind"],
            "prompt_tokens": r.get("prompt_tokens"),
            "prefill_c": r.get("prefill_c"),
            "max_new_tokens": r["max_new_tokens"],
            "generated_tokens": r.get("generated_tokens"),
            "time_to_first_token_milliseconds": r.get("ttft_ms_mean"),
            "prefill_tokens_per_second": r.get("prefill_tokens_per_second_mean"),
            "decode_tokens_per_second": r.get("decode_tokens_per_second_mean"),
            "time_per_output_token_milliseconds": r.get("tpot_ms_mean"),
            "end_to_end_milliseconds": r.get("end_to_end_ms_mean"),
        }
        if r.get("vision_ms_mean"):
            entry["vision_encode_milliseconds"] = r["vision_ms_mean"]
        if r.get("multi_chunk_prefill"):
            entry["multi_chunk_prefill"] = r["multi_chunk_prefill"]
        # Every metric family the runtime printed, mean over the recorded
        # iterations, with the runtime's own namespaces and key names. The
        # fields above are derived from metrics.genie.*; consumers that prefer
        # another family can read it straight from here.
        entry["metrics"] = r.get("metrics", {})
        # The [visa_lm] progress line's own numbers, including the host
        # pack / DSP launch split that genie does not report.
        entry["runtime_internal"] = r.get("runtime_internal", {})
        measurements.append(entry)

    return {
        "llm_metrics": [llm_metrics],
        "best": best,
        **({"vision_metrics": [vision_metrics]} if vision_metrics else {}),
        "measurements": measurements,
    }


def device_slug(device_key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", device_key.lower()).strip("-")


def device_record(meta: dict[str, Any]) -> dict[str, Any]:
    """The provenance block for one device."""
    record = {
        "status": meta.get("status", "measured"),
        "device_model": meta["device_model"],
        "soc": meta["soc"],
        "os": meta["os"],
        "chipset": meta["chipset"],
        "hexagon_arch": meta["hexagon_arch"],
        "target": meta.get("target", "android"),
        "runtime": meta["runtime"],
        "runtime_release": meta["runtime_release"],
        "model_package": meta["model_package"],
        "model_repository": meta["model_repository"],
        "date_utc": meta["date_utc"],
    }
    if meta.get("status", "measured") == "measured":
        record["iterations_per_prompt"] = meta["iterations"]
        record["warmup_iterations_per_prompt"] = meta["warmup_iterations"]
    return record


def write_merged_perf(runs_dir: Path, path: Path) -> None:
    """Rebuild perf.yaml from every per-device run file under ``runs_dir``.

    Devices accumulate: benchmarking a second board writes a new run file and
    this merge picks it up, so an existing device's numbers are never dropped by
    a sweep that did not touch it.
    """
    payloads = []
    for run_file in sorted(runs_dir.glob("*.json")):
        payloads.append(json.loads(run_file.read_text(encoding="utf-8")))
    if not payloads:
        raise SystemExit(f"no device run files under {runs_dir}")

    devices: dict[str, Any] = {}
    chipsets: list[str] = []
    per_component: dict[str, dict[str, Any]] = {}

    for payload in payloads:
        meta, config = payload["meta"], payload["configuration"]
        key = meta["device"]
        devices[key] = {
            **device_record(meta),
            "configuration": config,
        }
        # Only a device the model actually ran on counts as supported.
        if (meta.get("status", "measured") == "measured"
                and meta["chipset"] not in chipsets):
            chipsets.append(meta["chipset"])
        component = meta["component"]
        metrics = per_component.setdefault(component, {})
        if meta.get("status", "measured") == "measured":
            metrics[key] = {"refft": build_perf(payload["results"], meta, config)}
        else:
            # Recorded, but with no numbers: the runtime could not load the model
            # on this platform. Kept so the failure is visible rather than absent.
            metrics[key] = {"refft": {
                "status": meta["status"],
                "reason": meta.get("reason", ""),
                **({"diagnosis": meta["diagnosis"]} if meta.get("diagnosis") else {}),
                "prompts_attempted": len(payload["results"]),
                "llm_metrics": [],
                "measurements": [],
            }}

    measured_keys = sorted(k for k, v in devices.items() if v["status"] == "measured")
    blocked_keys = sorted(k for k, v in devices.items() if v["status"] != "measured")

    return_value = {
        "supported_devices": measured_keys,
        "supported_chipsets": chipsets,
        # Devices that were tested but on which the model could not be run.
        # Listed so the attempt and its cause are visible, not silently absent.
        **({"blocked_devices": blocked_keys} if blocked_keys else {}),
        "devices": devices,
        "precisions": {
            "w4+fp16": {
                "components": {
                    name: {"performance_metrics": metrics}
                    for name, metrics in per_component.items()
                }
            }
        },
    }
    header = (
        "# Qwen3-4B-Instruct-2507 on refft-hexagon (serving RFTB).\n"
        "#\n"
        "# Generated by scripts/run_perf.sh -- do not hand-edit. Every number below\n"
        "# was measured on the device it is filed under via pure refft-hexagon cli\n"
        "# --model <serving.v1>. Devices accumulate under reports/runs/.\n"
        f"# Measured: {', '.join(measured_keys) if measured_keys else 'none'}\n"
        + (f"# Blocked:  {', '.join(blocked_keys)}\n" if blocked_keys else "")
    )
    path.write_text(header + yaml_dump(return_value), encoding="utf-8")


# --------------------------------------------------------------------- main --


def main(argv: list[str] | None = None) -> int:
    # scripts/ → hardware root; prompts live at model root (../prompts).
    hardware_root = Path(__file__).resolve().parent.parent
    model_root = hardware_root.parent
    root = hardware_root
    env = os.environ.get

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adb", default=env("ADB", "adb"))
    ap.add_argument("--serial", default=env("ANDROID_SERIAL", ""))
    ap.add_argument("--device-root", default=env(
        "DEVICE_ROOT", "/home/ubuntu/refft_qwen3_smoke"))
    ap.add_argument("--device-model-dir", default=env(
        "DEVICE_MODEL_DIR",
        "/home/ubuntu/refft_qwen3_smoke/Qwen3-4B-Instruct-2507.refft"))
    ap.add_argument("--device-asset-dir", default=env("DEVICE_ASSET_DIR", ""))
    ap.add_argument("--hexagon-version", default=env("HEXAGON_VERSION", "v73"))
    ap.add_argument("--runtime-release", default=env("REFFT_TAG", "local-host-build"))
    ap.add_argument("--runtime-asset", default=env("REFFT_ASSET", "host-built-refft-hexagon"))
    ap.add_argument("--model-package", default=env(
        "MODEL_PKG", "Qwen3-4B-Instruct-2507.refft"))
    ap.add_argument("--model-repository", default=env(
        "HF_REPO_ID", "refinefuture-ai/Qwen3-4B-Instruct-2507-REFFT"))
    ap.add_argument("--prompts-dir", type=Path, default=Path(env("PROMPTS_DIR", str(model_root / "prompts"))))
    ap.add_argument("--report-dir", type=Path, default=Path(env("REPORT_DIR", str(root / "reports"))))
    ap.add_argument("--perf-yaml", type=Path, default=root / "perf.yaml")
    ap.add_argument("--iters", type=int, default=int(env("BENCH_ITERS", "3")))
    ap.add_argument("--warmup-iters", type=int, default=int(env("BENCH_WARMUP_ITERS", "1")))
    ap.add_argument("--sampler", default=env("SAMPLER", "greedy"))
    ap.add_argument("--cli-warmup", default=env("WARMUP", "false"))
    ap.add_argument("--device-id", type=int, default=int(env("RUNNER_DEVICE_ID", "0")))
    ap.add_argument("--timeout", type=int, default=int(env("BENCH_TIMEOUT", "900")))
    ap.add_argument("--device-label", default=env("DEVICE_LABEL", ""))
    ap.add_argument("--with-vision", action="store_true",
                    help="also run vision prompts if present (default: text only)")
    ap.add_argument("--only", default="", help="comma-separated prompt ids to run")
    ap.add_argument("--target", default=env("TARGET_PLATFORM", "linux"),
                    choices=["android", "linux"],
                    help="android = adb, linux = ssh to an arm64 Linux board")
    ap.add_argument("--ssh-host", default=env("SSH_HOST", "ubuntu@10.10.0.151"),
                    help="user@host for --target linux")
    ap.add_argument("--extra-adsp-paths", default=env(
        "EXTRA_ADSP_PATHS", "/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp"),
                    help="colon-separated extra ADSP_LIBRARY_PATH entries (linux)")
    ap.add_argument("--rebuild", action="store_true",
                    help="regenerate perf.yaml from every recorded device under "
                         "reports/runs/ instead of measuring again")
    ap.add_argument("--rebuild-from", type=Path,
                    help="deprecated alias for --rebuild, kept for a single run file")
    args = ap.parse_args(argv)

    if args.rebuild or args.rebuild_from:
        return rebuild(args)

    if not args.device_model_dir:
        return fail("DEVICE_MODEL_DIR is required (run through scripts/run_perf.sh)")

    if args.target == "linux":
        if not args.ssh_host:
            return fail("--target linux needs --ssh-host user@host (SSH_HOST)")
        transport: Transport = SshTransport(host=args.ssh_host)
    else:
        transport = AdbTransport(adb=args.adb, serial=args.serial)
        transport.free_cdsp_clients()
        transport.ensure_display_awake()
        print("==> android: screen forced on (svc power stayon true)")

    dev = Device(
        transport=transport, root=args.device_root,
        model_dir=args.device_model_dir, asset_dir=args.device_asset_dir,
        hexagon_version=args.hexagon_version,
        extra_adsp_paths=tuple(p for p in args.extra_adsp_paths.split(":") if p),
    )

    ident = dev.identity()
    soc, product, os_release = ident["soc"], ident["device_model"], ident["os"]
    marketing, chipset = SOC_TABLE.get(soc, (soc, f"qualcomm-{soc.lower()}"))
    device_key = args.device_label or f"{marketing} ({soc})"

    print(f"==> device: {product} / {soc} / {os_release} -> {device_key}")
    print(f"==> runtime: refft-hexagon {args.runtime_release} ({args.hexagon_version})")
    print(f"==> model:   {args.model_package}")

    specs = load_prompts(args.prompts_dir / "text_prompts.json", "text")
    if args.with_vision:
        vis = args.prompts_dir / "vision_prompts.json"
        if vis.is_file():
            specs += load_prompts(vis, "vision")
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        specs = [s for s in specs if s.id in wanted]
    if not specs:
        return fail("no prompts selected")

    log_dir = args.report_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for spec in specs:
        print(f"==> [{spec.kind}] {spec.id}")
        results.append(bench_prompt(dev, spec, args, log_dir))

    failed = [r["id"] for r in results if not r["ok"]]

    # The frozen optimal configuration, mirrored into perf.yaml.
    bundle = next((it.get("bundle") for r in results for it in r["iterations"]
                   if it.get("bundle")), {})
    config = {
        "runtime_flags": {
            "backend": "hexagon",
            "binary": "refft-hexagon cli",
            "model_flag": "--model <serving RFTB or directory>",
            "sampler": args.sampler,
            "warmup": args.cli_warmup == "true",
            "print_perf_metrics": True,
            "max_new_tokens_by_prompt": True,
            "note": "Never uses model-specific *_cli binaries; serving path only.",
        },
        "runtime_environment": {
            "LD_LIBRARY_PATH": "<pkg-root>:<install>/lib:<install>",
            "ADSP_LIBRARY_PATH": "/:<install>/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp",
            "REFFT_HEXAGON_MODULE_PATH": os.environ.get(
                "REFFT_HEXAGON_MODULE_PATH", "/librefft_hexagon_v73.so"),
            "REFFT_HEXAGON_ARCH_VERSION": args.hexagon_version.lstrip("v"),
            "PKG_ROOT": os.environ.get(
                "PKG_ROOT",
                "/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu"),
            "refft_overrides": [],
        },
        "schedule": {
            "note": ("refft production serving path: refft-hexagon cli loads "
                     "hexagon.serving.v1 RFTB (python_visa identity). Host embed + "
                     "pin-all multi weight pages; DSP prefill/decode + lm_head."),
            "linear": "hmx dual-buffer WH-I4 MMA (prefill and decode)",
            "prefill_sdpa": "flash_hmx / fused_fp16 (bundle default)",
            "decode_sdpa": "fused_fp16 + dequant_u8 (int8 KV)",
            "lm_head": "DSP matvec + argmax",
            "attention": "GQA 32q/8kv, head_dim=128, full rotary",
            "power_mode": "board default (no REFFT_* override)",
            "vision": "text-only (Qwen3 LLM serving pack)",
        },
        "bundle": {
            "quantization": "mixed W4/W8 per-channel (PCQ), fp16 activations",
            "layers": bundle.get("layers"),
            "kv_capacity_tokens": bundle.get("kv_capacity"),
            "prefill_programs": bundle.get("prefill_programs"),
            "prefill_programs_exported": "C=16,32,64,128 single-shot right-pad",
            "prefill_chunk_tokens_optimal": 64,
            "vision_on_dsp": bool(bundle.get("vision_on_dsp", False)),
            "identity": "python_visa",
            "format": "refft.hexagon.serving.v1 (single-file RFTB or directory)",
        },
        "harness": {
            "iterations_recorded": args.iters,
            "warmup_iterations_discarded": args.warmup_iters,
            "aggregation": "mean over recorded iterations",
            "prompts": ["prompts/text_prompts.json"],
            "binary": "refft-hexagon",
        },
        "metrics_source": {
            "note": ("Every reported number comes from the runtime's own "
                     "[metrics.genie.*] KPI lines (Genie-aligned). "
                     "[visa_lm] progress lines are under runtime_internal."),
            "tokens_per_second": "metrics.genie.query.kpis token_generation_rate",
            "time_to_first_token_milliseconds": "metrics.genie.query.kpis time_to_first_token_ms",
            "prefill_tokens_per_second": "metrics.genie.query.kpis prompt_processing_rate",
            "prompt_tokens": "metrics.genie.query.kpis num_prompt_tokens",
            "generated_tokens": "metrics.genie.query.kpis num_generated_tokens",
            "end_to_end_milliseconds": "metrics.genie.query GenieDialog_query duration_ms",
            "model_load_milliseconds": "metrics.genie.create GenieDialog_create init_time_ms",
        },
        "known_issues": [
            {
                "id": "require-full-refft-hexagon-binary",
                "summary": ("Stock release tarball binaries can fail FastRPC weight "
                            "mmap for pin-all multi-page Qwen3 (~2.1 GiB). Use the "
                            "host-built refft-hexagon that matches the serving path "
                            "(same binary that runs SmolVLM2 RFTB)."),
            },
            {
                "id": "need-libcdsprpc-on-linux",
                "summary": ("LD_LIBRARY_PATH must include pkg-root libcdsprpc "
                            "(e.g. /workspace/refinefuture-ai/pkg-root/usr/lib/"
                            "aarch64-linux-gnu) or htpdrv_init fails."),
            },
            {
                "id": "free-cdsp-before-run",
                "summary": ("Stale visa_server / refft-hexagon holds HAP compute; "
                            "killall before perf or dsp_iface_start times out."),
            },
        ],
    }

    meta = {
        "device": device_key,
        "device_model": product,
        "soc": soc,
        "os": os_release,
        "target": args.target,
        "chipset": chipset,
        "hexagon_arch": args.hexagon_version,
        "runtime": f"refft-hexagon ({args.runtime_asset})",
        "runtime_release": args.runtime_release,
        "model_package": args.model_package,
        "model_repository": args.model_repository,
        "component": "Qwen3-4B-Instruct-2507",
        "context_length": bundle.get("kv_capacity", 1024),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "iterations": args.iters,
        "warmup_iterations": args.warmup_iters,
    }

    # One run file per device. perf.yaml is always rebuilt from all of them, so
    # measuring a second board appends to the record instead of replacing it.
    runs_dir = args.report_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "configuration": config, "results": results}
    runs_path = runs_dir / f"{device_slug(device_key)}.json"
    runs_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print(f"==> raw runs: {runs_path}")

    if failed and len(failed) < len(results):
        print(f"==> {len(failed)} of {len(results)} prompt(s) failed: "
              f"{', '.join(failed)}", file=sys.stderr)
        print("==> perf.yaml not rewritten from a partially failed sweep",
              file=sys.stderr)
        return 1

    if failed:
        # Nothing ran at all. Record the device as blocked, with the runtime's
        # own error, so the platform's status is visible in perf.yaml instead of
        # simply missing.
        reason = next((it["error"] for r in results for it in r["iterations"]
                       if it.get("error")), "every prompt failed; see reports/logs")
        payload["meta"]["status"] = "blocked"
        payload["meta"]["reason"] = reason
        diagnosis = next((v for k, v in KNOWN_FAILURES.items() if k in reason), "")
        if diagnosis:
            payload["meta"]["diagnosis"] = diagnosis
        runs_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
        write_merged_perf(runs_dir, args.perf_yaml)
        print(f"==> all {len(results)} prompt(s) failed on {device_key}",
              file=sys.stderr)
        print(f"==> recorded as blocked in {args.perf_yaml}: {reason}", file=sys.stderr)
        return 1

    write_merged_perf(runs_dir, args.perf_yaml)
    print(f"==> perf.yaml: {args.perf_yaml}")
    return 0


def rebuild(args: argparse.Namespace) -> int:
    """Re-emit perf.yaml from the recorded per-device run files.

    Useful when only the output layout changes: the measurements are exactly the
    ones already recorded, so nothing is re-run and nothing is invented.
    """
    runs_dir = args.report_dir / "runs"
    if args.rebuild_from and args.rebuild_from.is_file():
        # Legacy single-file layout: migrate it into reports/runs/ first.
        data = json.loads(args.rebuild_from.read_text(encoding="utf-8"))
        runs_dir.mkdir(parents=True, exist_ok=True)
        target = runs_dir / f"{device_slug(data['meta']['device'])}.json"
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        print(f"==> migrated {args.rebuild_from} -> {target}")
    write_merged_perf(runs_dir, args.perf_yaml)
    print(f"==> rebuilt {args.perf_yaml} from {runs_dir}")
    return 0


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
