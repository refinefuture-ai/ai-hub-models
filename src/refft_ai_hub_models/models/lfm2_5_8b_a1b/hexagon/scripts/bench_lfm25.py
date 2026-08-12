#!/usr/bin/env python3
"""Measure LFM2.5-8B-A1B via refft-hexagon on device and write perf.yaml.

Product path only (no Python visa_server client). Sweeps device_world and the
large programs shipped in LFM2.5-8B-A1B-w4.refft:
  world1: decode (token-serial prefill+decode)
  world2: prefill_c16/32/64/128 + lm_only + decode (recipe auto by prompt len)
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- regex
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
RE_THROUGHPUT = re.compile(
    r"\[metrics\.vllm\.throughput\].*decode_tps_from_tpot=(?P<decode_tps>[\d.]+)"
)
RE_INIT = re.compile(
    r"\[metrics\.genie\.create\] event=GenieDialog_create init_time_ms=(?P<init_ms>[\d.]+)"
)
RE_QUERY = re.compile(
    r"\[metrics\.genie\.query\] event=GenieDialog_query duration_ms=(?P<duration_ms>[\d.]+)"
)
RE_LOAD = re.compile(
    r"\[visa_lm\] LoadBundle ok layers=(?P<layers>\d+) kv_cap=(?P<kv_cap>\d+) "
    r"prefills=(?P<prefills>\d+)"
)
RE_WORLD = re.compile(r"\[visa_lm\] device_world=(?P<world>\d+)")
RE_MT_RING = re.compile(
    r"\[visa_lm\] mt_ring select C=(?P<prefill_c>\d+) for real_n=(?P<real_n>\d+)"
)
RE_PREFILL_MODE = re.compile(
    r"\[visa_lm\] prefill=(?P<mode>[^\s]+)"
)
RE_APPLIED = re.compile(
    r"\[serving_bundle\] applied device_world_profiles\[(?P<world>\d+)\] "
    r"programs=(?P<nprog>\d+) pages=(?P<npages>\d+)"
)
RE_METRIC_LINE = re.compile(r"\[metrics\.([\w.]+)\]\s+(.*)")
RE_METRIC_KV = re.compile(r"([A-Za-z_][\w.]*)=([^\s]+)")
RE_ERROR = re.compile(r"refft_(?:cli|server) error: .*|error: .*", re.I)

# Prompts: dual recipe picks min C in {16,32,64,128} with C >= real_n.
# Use token_ids length to force ladder steps when chat-template length is fuzzy.
DEFAULT_PROMPTS = [
    {
        "id": "chat_short_c16",
        "kind": "text",
        "prompt": "Who are you?",
        "max_new_tokens": 32,
        "target_prefill_c": 16,
        "worlds": [1, 2],
        "tags": ["chat", "prefill_c16"],
    },
    {
        "id": "force_c32",
        "kind": "text",
        # 24 ids → dual selects C=32
        "token_ids": list(range(1000, 1024)),
        "max_new_tokens": 24,
        "target_prefill_c": 32,
        "worlds": [2],
        "tags": ["prefill_c32", "forced_ids"],
    },
    {
        "id": "force_c64",
        "kind": "text",
        "token_ids": list(range(1000, 1048)),
        "max_new_tokens": 24,
        "target_prefill_c": 64,
        "worlds": [2],
        "tags": ["prefill_c64", "forced_ids"],
    },
    {
        "id": "force_c128",
        "kind": "text",
        "token_ids": list(range(1000, 1100)),
        "max_new_tokens": 24,
        "target_prefill_c": 128,
        "worlds": [2],
        "tags": ["prefill_c128", "forced_ids"],
    },
]


def coerce(raw: str) -> Any:
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_metric_lines(text: str) -> dict[str, dict[str, Any]]:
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


def parse_log(text: str) -> dict[str, Any]:
    rec: dict[str, Any] = {"ok": False}
    kpi = RE_KPIS.search(text)
    if kpi:
        rec["prompt_tokens"] = int(kpi["prompt_tokens"])
        rec["generated_tokens"] = int(kpi["generated_tokens"])
        rec["ttft_ms"] = float(kpi["ttft_ms"])
        rec["prefill_tokens_per_second"] = float(kpi["prefill_rate"])
        rec["decode_tokens_per_second"] = float(kpi["decode_rate"])
        rec["decode_ms"] = float(kpi["decode_ms"])
        rec["ok"] = True
    lat = RE_LATENCY.search(text)
    if lat:
        rec["mean_tpot_ms"] = float(lat["tpot_ms"])
        rec["end_to_end_ms"] = float(lat["e2e_ms"])
        if "ttft_ms" not in rec:
            rec["ttft_ms"] = float(lat["ttft_ms"])
    thr = RE_THROUGHPUT.search(text)
    if thr:
        rec["decode_tps_from_tpot"] = float(thr["decode_tps"])
        # Prefer tpot-derived decode TPS when present (product gate metric).
        rec["decode_tokens_per_second"] = float(thr["decode_tps"])
    init = RE_INIT.search(text)
    if init:
        rec["model_init_ms"] = float(init["init_ms"])
    query = RE_QUERY.search(text)
    if query:
        rec["end_to_end_ms"] = float(query["duration_ms"])
    load = RE_LOAD.search(text)
    if load:
        rec["bundle"] = {
            "layers": int(load["layers"]),
            "kv_capacity": int(load["kv_cap"]),
            "prefill_programs": int(load["prefills"]),
        }
    w = RE_WORLD.search(text)
    if w:
        rec["device_world"] = int(w["world"])
    mt = RE_MT_RING.search(text)
    if mt:
        rec["prefill_c"] = int(mt["prefill_c"])
        rec["real_n"] = int(mt["real_n"])
    pm = RE_PREFILL_MODE.search(text)
    if pm:
        rec["prefill_mode"] = pm["mode"]
    ap = RE_APPLIED.search(text)
    if ap:
        rec["programs_registered"] = int(ap["nprog"])
        rec["pages_registered"] = int(ap["npages"])
    rec["metrics"] = parse_metric_lines(text)
    err = RE_ERROR.search(text)
    if err and not rec["ok"]:
        rec["error"] = err.group(0).strip()
    return rec


def ssh_shell(host: str, cmd: str, password: str = "", timeout: int = 1800) -> tuple[str, int]:
    argv = [
        "ssh",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=20",
        "-o", "BatchMode=yes",
        host,
        cmd,
    ]
    if password:
        import shutil
        if shutil.which("sshpass"):
            argv = ["sshpass", "-p", password, "ssh",
                    "-o", "StrictHostKeyChecking=accept-new",
                    "-o", "ConnectTimeout=20", host, cmd]
    proc = subprocess.run(
        argv, capture_output=True, timeout=timeout, check=False,
    )
    # Device logs can include non-UTF8 spinner / binary noise.
    stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
    stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
    return stdout + stderr, proc.returncode


def yaml_dump(value: Any, indent: int = 0) -> str:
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
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if text == "" or re.search(r'[:#\[\]{}",\n]', text) or text.strip() != text:
        return json.dumps(text)
    return text


def mean_nums(vals: list[float]) -> float | None:
    return round(statistics.fmean(vals), 4) if vals else None


def build_remote_cmd(
    *,
    device_root: str,
    model_dir: str,
    world: int,
    prompt: str | None,
    token_ids: list[int] | None,
    max_new: int,
    device_id: int,
    pkg_lib: str,
    module_path: str,
    arch: str,
    max_perf: str,
) -> str:
    dsp = f"{device_root}:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1:/usr/lib/rfsa/adsp"
    adsp = f"/usr/lib/rfsa/adsp:{dsp}"
    if token_ids:
        prompt_arg = f"--token_ids {','.join(str(i) for i in token_ids)}"
    else:
        prompt_arg = f"--prompt {shlex.quote(prompt or 'Who are you?')}"
    return (
        f"cd {shlex.quote(device_root)} && "
        f"LD_LIBRARY_PATH={shlex.quote(device_root)}:{shlex.quote(pkg_lib)} "
        f"DSP_LIBRARY_PATH={shlex.quote(dsp)} "
        f"ADSP_LIBRARY_PATH={shlex.quote(adsp)} "
        f"REFFT_HEXAGON_MODULE_PATH={shlex.quote(module_path)} "
        f"REFFT_HEXAGON_ARCH_VERSION={shlex.quote(arch)} "
        f"REFFT_HEXAGON_MAX_PERFORMANCE_MODE={shlex.quote(max_perf)} "
        f"REFFT_HEXAGON_PHYSICAL_HTP_COUNT={world} "
        f"REFFT_HEXAGON_DEVICE_WORLD={world} "
        f"./refft-hexagon cli "
        f"--model {shlex.quote(model_dir)} "
        f"--world_size {world} "
        f"{prompt_arg} "
        f"--max_new_tokens {max_new} "
        f"--device_id {device_id} "
        f"--print_perf_metrics"
    )


def collect_system_info(
    host: str,
    password: str,
    *,
    device_root: str,
    model_dir: str,
    host_ip_hint: str = "",
) -> dict[str, Any]:
    """SSH to the board and collect system_info for perf.yaml devices.*."""
    # Remote Python dumps a single JSON object (best-effort fields).
    remote_py = r'''
import json, os, platform, re, subprocess
from pathlib import Path

def read_text(p, default=""):
    try:
        return Path(p).read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return default

def read_first(paths, default=""):
    for p in paths:
        t = read_text(p)
        if t:
            return t
    return default

def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""

os_pretty = ""
for line in read_text("/etc/os-release").splitlines():
    if line.startswith("PRETTY_NAME="):
        os_pretty = line.split("=", 1)[1].strip().strip('"')
        break

# cpufreq policies
policies = []
for pol in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
    if not pol.is_dir():
        continue
    def rf(name):
        return read_text(pol / name)
    policies.append({
        "name": pol.name,
        "governor": rf("scaling_governor"),
        "cur_hz": int(rf("scaling_cur_freq") or 0) or None,
        "min_hz": int(rf("scaling_min_freq") or 0) or None,
        "max_hz": int(rf("scaling_max_freq") or 0) or None,
    })

# remoteproc
remoteproc = []
rp = Path("/sys/class/remoteproc")
if rp.is_dir():
    for d in sorted(rp.glob("remoteproc*")):
        remoteproc.append({
            "name": read_text(d / "name") or d.name,
            "state": read_text(d / "state"),
        })

# lscpu key fields
lscpu = {}
for line in sh("lscpu").splitlines():
    if ":" not in line:
        continue
    k, v = line.split(":", 1)
    lscpu[k.strip()] = v.strip()

mem_total_kib = 0
for line in read_text("/proc/meminfo").splitlines():
    if line.startswith("MemTotal:"):
        parts = line.split()
        if len(parts) >= 2:
            mem_total_kib = int(parts[1])
        break

# fastrpc nodes present
fastrpc = []
for n in ("/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp1",
          "/dev/fastrpc-cdsp-secure", "/dev/fastrpc-cdsp1-secure"):
    if Path(n).exists():
        fastrpc.append(n)

cdsp_ps = sh("pgrep -a cdsprpcd || true")
has_cdsp1 = "cdsp1" in cdsp_ps

device_root = os.environ.get("COLLECT_DEVICE_ROOT", "/tmp/refft_lfm25_product")
model_dir = os.environ.get("COLLECT_MODEL_DIR", "/tmp/LFM2.5-8B-A1B-w4.refft")
bin_path = str(Path(device_root) / "refft-hexagon")
skel_path = str(Path(device_root) / "librefft_hexagon_v73.so")

# optional pack metadata
pack = {}
meta_path = Path(model_dir) / "metadata.json"
if meta_path.is_file():
    try:
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        pack = {
            "model": m.get("model"),
            "layers": m.get("layers"),
            "kv_capacity": m.get("kv_capacity"),
            "device_world_profiles": list((m.get("device_world_profiles") or {}).keys()),
        }
    except Exception:
        pack = {}

# hostname / board
board = read_text("/proc/device-tree/model") or sh("cat /proc/device-tree/model 2>/dev/null")
# device-tree model may contain NULs
board = board.replace("\x00", "").strip()

info = {
    "board_model": board or None,
    "hostname": sh("hostname") or platform.node(),
    "host_ip_hint": os.environ.get("COLLECT_HOST_IP", ""),
    "soc_machine": read_text("/sys/devices/soc0/machine") or None,
    "soc_family": read_text("/sys/devices/soc0/family") or None,
    "soc_id": read_text("/sys/devices/soc0/soc_id") or None,
    "os_pretty_name": os_pretty or None,
    "os": (f"{os_pretty} ({platform.machine()})" if os_pretty else platform.platform()),
    "arch": platform.machine(),
    "kernel_release": platform.release(),
    "kernel": sh("uname -a") or None,
    "cpu": {
        "model_name": lscpu.get("Model name") or lscpu.get("Model"),
        "vendor": lscpu.get("Vendor ID"),
        "cores": int(float(lscpu["CPU(s)"])) if lscpu.get("CPU(s)") else None,
        "threads_per_core": (
            int(float(lscpu["Thread(s) per core"]))
            if lscpu.get("Thread(s) per core") else None
        ),
        "clusters": (
            int(float(lscpu["Cluster(s)"])) if lscpu.get("Cluster(s)") else None
        ),
        "max_mhz": (
            float(lscpu["CPU max MHz"]) if lscpu.get("CPU max MHz") else None
        ),
        "min_mhz": (
            float(lscpu["CPU min MHz"]) if lscpu.get("CPU min MHz") else None
        ),
        "scaling_governor_at_measure": (
            policies[0]["governor"] if policies else None
        ),
        "scaling_cur_freq_hz": policies[0]["cur_hz"] if policies else None,
        "scaling_min_freq_hz": policies[0]["min_hz"] if policies else None,
        "scaling_max_freq_hz": policies[0]["max_hz"] if policies else None,
        "cpufreq_policies": policies,
    },
    "memory": {
        "mem_total_kib": mem_total_kib or None,
        "mem_total_gib": round(mem_total_kib / 1024 / 1024, 1) if mem_total_kib else None,
        "swap_total_kib": 0,
    },
    "dsp": {
        "hexagon_arch": "v73",
        "remoteproc": remoteproc,
        "fastrpc_nodes": fastrpc,
        "cdsprpcd": cdsp_ps.splitlines() if cdsp_ps else [],
        "cdsp1_daemon": has_cdsp1,
    },
    "runtime": {
        "binary": bin_path if Path(bin_path).exists() else None,
        "skel": skel_path if Path(skel_path).exists() else None,
        "binary_size_bytes": (
            Path(bin_path).stat().st_size if Path(bin_path).is_file() else None
        ),
    },
    "model_pack": pack,
    "power_prep": (
        "set_max_performance.sh (CPU performance, min_freq=max_freq, "
        "devfreq, remoteproc on)"
    ),
}
print(json.dumps(info, ensure_ascii=False))
'''
    # Pass paths via env on remote
    ip = host_ip_hint
    if not ip and "@" in host:
        ip = host.split("@", 1)[1]
    cmd = (
        f"COLLECT_DEVICE_ROOT={shlex.quote(device_root)} "
        f"COLLECT_MODEL_DIR={shlex.quote(model_dir)} "
        f"COLLECT_HOST_IP={shlex.quote(ip)} "
        f"python3 - <<'PY'\n{remote_py}\nPY"
    )
    text, rc = ssh_shell(host, cmd, password=password, timeout=60)
    # Last non-empty line should be JSON
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    print(f"[sysinfo] WARN: collect failed rc={rc}\n{text[-500:]}", file=sys.stderr)
    return {}


def system_info_for_world(sysinfo: dict[str, Any], world: int) -> dict[str, Any]:
    """Clone board sysinfo and set HTP-domain specifics for this device entry."""
    if not sysinfo:
        return {}
    info = json.loads(json.dumps(sysinfo))  # deep copy
    dsp = info.setdefault("dsp", {})
    if world >= 2:
        dsp["domains_used"] = ["cdsp", "cdsp1"]
        dsp["hexagon_arch"] = "v73"
    else:
        dsp["domains_used"] = ["cdsp"]
        dsp["hexagon_arch"] = "v73"
    return info


def prepare_remote(host: str, password: str, device_root: str) -> None:
    prep = r"""
set -euo pipefail
# kill visa_server (holds CDSP) and stale product CLI
if pgrep -x visa_server >/dev/null 2>&1; then
  echo "[prep] kill visa_server"
  pkill -x visa_server 2>/dev/null || true
  sleep 1
  pkill -9 -x visa_server 2>/dev/null || true
fi
if pgrep -x refft-hexagon >/dev/null 2>&1; then
  echo "[prep] kill refft-hexagon"
  pkill -x refft-hexagon 2>/dev/null || true
  sleep 1
  pkill -9 -x refft-hexagon 2>/dev/null || true
fi
for s in /tmp/set_max_performance.sh /tmp/refft_hexagon_ops_iq9075/visa_server/set_max_performance.sh; do
  if [[ -x "$s" ]]; then
    echo "[prep] max_perf $s"
    sudo -n bash "$s" 2>&1 | tail -12 || true
    break
  fi
done
echo -n "[prep] cpu0 "; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
echo -n " cur="; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq
echo -n " min="; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq
echo -n " max="; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq
echo
so='""" + device_root + r"""/librefft_hexagon_v73.so'
if [[ -f "$so" ]]; then
  for d in /usr/lib/rfsa/adsp /usr/lib/dsp/cdsp /usr/lib/dsp/cdsp1; do
    sudo -n install -m 0755 "$so" "$d/librefft_hexagon_v73.so" 2>/dev/null || true
  done
fi
sudo -n chmod 666 /dev/fastrpc-cdsp /dev/fastrpc-cdsp-secure \
  /dev/fastrpc-cdsp1 /dev/fastrpc-cdsp1-secure 2>/dev/null || true
if [[ -x /usr/sbin/cdsprpcd ]]; then
  pgrep -x cdsprpcd >/dev/null 2>&1 || sudo -n /usr/sbin/cdsprpcd >/dev/null 2>&1 &
  sudo -n /usr/sbin/cdsprpcd rootpd cdsp1 >/dev/null 2>&1 &
  sleep 1 || true
fi
pgrep -x visa_server >/dev/null && echo "[prep] WARN visa still up" || echo "[prep] no visa_server"
"""
    out, rc = ssh_shell(host, prep, password=password, timeout=120)
    print(out)
    if rc != 0:
        print(f"[prep] warn rc={rc}", file=sys.stderr)


def load_prompts(path: Path | None) -> list[dict[str, Any]]:
    if path and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        out = []
        for p in data.get("prompts", []):
            entry = {
                "id": p["id"],
                "kind": p.get("kind", "text"),
                "prompt": p.get("prompt"),
                "token_ids": p.get("token_ids"),
                "max_new_tokens": int(p.get("max_new_tokens", 32)),
                "target_prefill_c": p.get("target_prefill_c"),
                "tags": list(p.get("tags", [])),
                "worlds": [1, 2],
            }
            # Respect tags: world1 only for prompts that include world1 or lack world2-only markers
            tags = set(entry["tags"])
            if "world2" in tags and "world1" not in tags and "prefill_c16" not in tags:
                # still allow world2-only long ladder unless chat_short
                if any(t.startswith("prefill_c") and t != "prefill_c16" for t in tags):
                    entry["worlds"] = [2]
            out.append(entry)
        # Ensure forced ladder coverage for dual large programs
        ids = {e["id"] for e in out}
        for extra in DEFAULT_PROMPTS:
            if extra["id"] not in ids and extra["id"].startswith("force_"):
                out.append(extra)
        return out
    return list(DEFAULT_PROMPTS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssh-host", default=os.environ.get("SSH_HOST", "ubuntu@10.10.0.151"))
    ap.add_argument("--device-root", default=os.environ.get("DEVICE_ROOT", "/tmp/refft_lfm25_product"))
    ap.add_argument(
        "--device-model-dir",
        default=os.environ.get("DEVICE_MODEL_DIR", "/tmp/LFM2.5-8B-A1B-w4.refft"),
    )
    ap.add_argument("--world-sizes", default=os.environ.get("WORLD_SIZES", "1,2"))
    ap.add_argument("--iters", type=int, default=int(os.environ.get("BENCH_ITERS", "2")))
    ap.add_argument(
        "--warmup-iters",
        type=int,
        default=int(os.environ.get("BENCH_WARMUP_ITERS", "1")),
    )
    ap.add_argument("--only", default="")
    ap.add_argument("--device-label", default="Dragonwing IQ-9075 (QCS9075)")
    ap.add_argument("--perf-yaml", default="")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    scripts = Path(__file__).resolve().parent
    hardware = scripts.parent
    model_root = hardware.parent
    prompts_path = Path(os.environ.get("PROMPTS_DIR", model_root / "prompts")) / "text_prompts.json"
    report_dir = Path(os.environ.get("REPORT_DIR", hardware / "reports"))
    log_dir = report_dir / "logs"
    runs_dir = report_dir / "runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    perf_path = Path(args.perf_yaml) if args.perf_yaml else hardware / "perf.yaml"

    worlds = [int(x) for x in args.world_sizes.split(",") if x.strip()]
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    prompts = load_prompts(prompts_path if prompts_path.is_file() else None)
    if only:
        prompts = [p for p in prompts if p["id"] in only]

    password = os.environ.get("SSH_PASSWORD") or os.environ.get("REFFT_SSH_PASSWORD") or ""
    pkg_lib = os.environ.get(
        "PKG_LIB_DIR",
        "/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu",
    )
    module_path = os.environ.get("REFFT_HEXAGON_MODULE_PATH", "/librefft_hexagon_v73.so")
    arch = os.environ.get("REFFT_HEXAGON_ARCH_VERSION", "73")
    max_perf = os.environ.get("REFFT_HEXAGON_MAX_PERFORMANCE_MODE", "1")
    device_id = int(os.environ.get("RUNNER_DEVICE_ID", "0"))

    print(f"[bench] host={args.ssh_host} model={args.device_model_dir}")
    print(f"[bench] worlds={worlds} iters={args.iters} warmup={args.warmup_iters}")
    print(f"[bench] prompts={[p['id'] for p in prompts]}")
    prepare_remote(args.ssh_host, password, args.device_root)

    all_results: list[dict[str, Any]] = []
    for world in worlds:
        # Re-assert max perf + no visa between worlds
        prepare_remote(args.ssh_host, password, args.device_root)
        for spec in prompts:
            allowed = spec.get("worlds") or [1, 2]
            if world not in allowed:
                print(f"[bench] skip {spec['id']} world={world} (allowed={allowed})")
                continue
            print(f"\n========== world={world} prompt={spec['id']} ==========")
            iters_rec: list[dict[str, Any]] = []
            total = args.warmup_iters + args.iters
            for i in range(total):
                is_warmup = i < args.warmup_iters
                label = "warmup" if is_warmup else f"iter{i - args.warmup_iters}"
                cmd = build_remote_cmd(
                    device_root=args.device_root,
                    model_dir=args.device_model_dir,
                    world=world,
                    prompt=spec.get("prompt"),
                    token_ids=spec.get("token_ids"),
                    max_new=int(spec["max_new_tokens"]),
                    device_id=device_id,
                    pkg_lib=pkg_lib,
                    module_path=module_path,
                    arch=arch,
                    max_perf=max_perf,
                )
                text, rc = ssh_shell(args.ssh_host, cmd, password=password, timeout=args.timeout)
                log_name = f"w{world}_{spec['id']}.{label}.log"
                (log_dir / log_name).write_text(text, encoding="utf-8")
                rec = parse_log(text)
                rec["returncode"] = rc
                rec["label"] = label
                rec["world"] = world
                if rec["ok"]:
                    print(
                        f"  [{spec['id']}] {label}: world={rec.get('device_world', world)} "
                        f"C={rec.get('prefill_c')} mode={rec.get('prefill_mode')} "
                        f"TTFT={rec['ttft_ms']:.1f}ms "
                        f"decode={rec['decode_tokens_per_second']:.2f} tok/s "
                        f"n_in={rec.get('prompt_tokens')} n_out={rec.get('generated_tokens')}"
                    )
                else:
                    print(
                        f"  [{spec['id']}] {label}: FAILED rc={rc} "
                        f"→ {log_dir / log_name}",
                        file=sys.stderr,
                    )
                    # print last lines for debug
                    lines = [ln for ln in text.splitlines() if "error" in ln.lower() or "ERROR" in ln]
                    for ln in lines[-5:]:
                        print(f"    {ln}", file=sys.stderr)
                if not is_warmup:
                    iters_rec.append(rec)

            good = [r for r in iters_rec if r.get("ok")]
            summary: dict[str, Any] = {
                "id": spec["id"],
                "kind": spec.get("kind", "text"),
                "tags": list(spec.get("tags") or []),
                "world": world,
                "target_prefill_c": spec.get("target_prefill_c"),
                "max_new_tokens": int(spec["max_new_tokens"]),
                "prompt": spec.get("prompt"),
                "ok": bool(good),
                "iterations": iters_rec,
            }
            if good:
                summary["prompt_tokens"] = good[0].get("prompt_tokens")
                summary["generated_tokens"] = good[0].get("generated_tokens")
                summary["prefill_c"] = good[0].get("prefill_c")
                summary["prefill_mode"] = good[0].get("prefill_mode")
                summary["device_world"] = good[0].get("device_world", world)
                summary["programs_registered"] = good[0].get("programs_registered")
                for key, out in (
                    ("ttft_ms", "ttft_ms"),
                    ("prefill_tokens_per_second", "prefill_tokens_per_second"),
                    ("decode_tokens_per_second", "decode_tokens_per_second"),
                    ("mean_tpot_ms", "tpot_ms"),
                    ("end_to_end_ms", "end_to_end_ms"),
                    ("model_init_ms", "model_init_ms"),
                ):
                    vals = [float(r[key]) for r in good if key in r]
                    if vals:
                        summary[f"{out}_mean"] = mean_nums(vals)
                        summary[f"{out}_min"] = round(min(vals), 4)
                        summary[f"{out}_max"] = round(max(vals), 4)
            all_results.append(summary)

    # Persist raw runs
    run_payload = {
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": args.device_label,
        "model": args.device_model_dir,
        "results": all_results,
    }
    slug = re.sub(r"[^a-z0-9]+", "-", args.device_label.lower()).strip("-")
    run_file = runs_dir / f"{slug}.json"
    run_file.write_text(json.dumps(run_payload, indent=2), encoding="utf-8")
    print(f"[bench] wrote {run_file}")

    ok_runs = [r for r in all_results if r.get("ok")]
    if not ok_runs:
        print("[bench] ERROR: no successful measurements", file=sys.stderr)
        return 2

    print("[bench] collecting board system_info…")
    sysinfo = collect_system_info(
        args.ssh_host,
        password,
        device_root=args.device_root,
        model_dir=args.device_model_dir,
    )
    if sysinfo:
        print(
            f"[bench] system_info: board={sysinfo.get('board_model')} "
            f"os={sysinfo.get('os_pretty_name')} "
            f"kernel={sysinfo.get('kernel_release')} "
            f"cpu={((sysinfo.get('cpu') or {}).get('model_name'))} "
            f"mem_gib={((sysinfo.get('memory') or {}).get('mem_total_gib'))}"
        )
        # Keep a copy next to runs for offline re-emit.
        (runs_dir / "system_info.json").write_text(
            json.dumps(sysinfo, indent=2), encoding="utf-8"
        )
    else:
        print("[bench] WARN: system_info empty; writing without board facts",
              file=sys.stderr)

    device_key = args.device_label
    write_perf_yaml(
        perf_path=perf_path,
        device_key=device_key,
        run_payload=run_payload,
        ok_runs=ok_runs,
        worlds=worlds,
        args=args,
        arch=arch,
        module_path=module_path,
        max_perf=max_perf,
        device_id=device_id,
        system_info=sysinfo,
    )
    return 0


# Programs shipped in LFM2.5-8B-A1B-w4.refft (metadata device_world_profiles).
PROGRAMS_BY_WORLD: dict[int, list[str]] = {
    1: [
        "decode (12 parts; token-serial prefill+decode; no C ladder)",
    ],
    2: [
        "decode (12 parts)",
        "prefill_c16_lm0",
        "prefill_c32_lm0",
        "prefill_c64_lm0",
        "prefill_c128_lm0",
        "lm_only",
    ],
}


def device_name_for_world(world: int) -> str:
    """Single/dual HTP are two devices (same field layout as glm46v)."""
    if world == 1:
        return "Dragonwing IQ-9075 (QCS9075) 1×HTP"
    if world == 2:
        return "Dragonwing IQ-9075 (QCS9075) 2×HTP"
    return f"Dragonwing IQ-9075 (QCS9075) {world}×HTP"


def device_entry_for_world(
    *,
    world: int,
    runs: list[dict[str, Any]],
    run_payload: dict[str, Any],
    args: argparse.Namespace,
    arch: str,
    module_path: str,
    max_perf: str,
    device_id: int,
    model_dir: str,
    system_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One glm46v-style devices.<name> block for a fixed HTP count."""
    name = device_name_for_world(world)
    sysinfo = system_info_for_world(system_info or {}, world)
    # Prefer live board facts; fall back to QCS9075 defaults.
    soc = (sysinfo.get("soc_machine") or "QCS9075")
    os_str = sysinfo.get("os") or "Linux (aarch64)"
    kernel = sysinfo.get("kernel") or sysinfo.get("kernel_release") or ""
    runtime_bin = (sysinfo.get("runtime") or {}).get("binary")
    runtime_skel = (sysinfo.get("runtime") or {}).get("skel")
    pack = sysinfo.get("model_pack") or {}
    layers = pack.get("layers") or 24
    kv_cap = pack.get("kv_capacity") or 512

    decodes = [r["decode_tokens_per_second_mean"] for r in runs
               if r.get("decode_tokens_per_second_mean") is not None]
    prefills = [r["prefill_tokens_per_second_mean"] for r in runs
                if r.get("prefill_tokens_per_second_mean") is not None]
    ttfts = [r["ttft_ms_mean"] for r in runs if r.get("ttft_ms_mean") is not None]
    inits = [r["model_init_ms_mean"] for r in runs if r.get("model_init_ms_mean") is not None]
    best_dec = max(runs, key=lambda x: x.get("decode_tokens_per_second_mean") or 0)
    best_pf = max(
        (r for r in runs if r.get("prefill_tokens_per_second_mean") is not None),
        key=lambda x: x.get("prefill_tokens_per_second_mean") or 0,
        default=None,
    )
    measurements = []
    for r in runs:
        measurements.append({
            "id": r["id"],
            "kind": r.get("kind", "text"),
            "prompt_tokens": r.get("prompt_tokens"),
            "prefill_c": r.get("prefill_c"),
            "prefill_mode": r.get("prefill_mode"),
            "max_new_tokens": r.get("max_new_tokens"),
            "generated_tokens": r.get("generated_tokens"),
            "time_to_first_token_milliseconds": r.get("ttft_ms_mean"),
            "prefill_tokens_per_second": r.get("prefill_tokens_per_second_mean"),
            "decode_tokens_per_second": r.get("decode_tokens_per_second_mean"),
            "time_per_output_token_milliseconds": r.get("tpot_ms_mean"),
            "end_to_end_milliseconds": r.get("end_to_end_ms_mean"),
        })
    return {
        "_name": name,
        "status": "measured",
        "device_model": soc,
        "soc": soc,
        "board": sysinfo.get("board_model"),
        "hostname": sysinfo.get("hostname"),
        "host_ip": sysinfo.get("host_ip_hint") or None,
        "os": os_str,
        "os_pretty_name": sysinfo.get("os_pretty_name"),
        "kernel": kernel or None,
        "kernel_release": sysinfo.get("kernel_release"),
        "arch": sysinfo.get("arch") or "aarch64",
        "chipset": "qualcomm-qcs9075",
        "soc_family": sysinfo.get("soc_family"),
        "soc_id": sysinfo.get("soc_id"),
        "hexagon_arch": "v73",
        "target": "linux",
        "runtime": "refft-hexagon (product binary + LFM2.5-8B-A1B-w4.refft)",
        "runtime_release": "product-local",
        "runtime_binary": runtime_bin,
        "runtime_skel": runtime_skel,
        "model_package": "LFM2.5-8B-A1B-w4.refft",
        "model_repository": f"device:{model_dir}",
        "date_utc": run_payload["date_utc"],
        "iterations_per_prompt": args.iters,
        "warmup_iterations_per_prompt": args.warmup_iters,
        "multi_htp": world > 1,
        "device_world": world,
        "physical_htp_count": world,
        "system_info": sysinfo,
        "configuration": {
            "runtime_flags": {
                "cli": "refft-hexagon cli",
                "model": model_dir,
                "world_size": world,
                "print_perf_metrics": True,
                "device_id": device_id,
            },
            "runtime_environment": {
                "REFFT_HEXAGON_ARCH_VERSION": arch,
                "REFFT_HEXAGON_MODULE_PATH": module_path,
                "REFFT_HEXAGON_MAX_PERFORMANCE_MODE": max_perf,
                "REFFT_HEXAGON_PHYSICAL_HTP_COUNT": world,
                "REFFT_HEXAGON_DEVICE_WORLD": world,
                "prep": [
                    "pkill -x visa_server",
                    "set_max_performance.sh (CPU performance min=max=2.36GHz)",
                    *(["cdsprpcd on cdsp + cdsp1"] if world > 1 else []),
                ],
            },
            "schedule": {
                "note": (
                    "1×HTP: token-serial via decode program."
                    if world == 1
                    else "2×HTP: mt_ring prefill C ladder + lm_only + decode."
                ),
            },
            "bundle": {
                "device_world_profile": world,
                "programs": list(PROGRAMS_BY_WORLD.get(world, [])),
                "layers": layers,
                "kv_capacity_tokens": kv_cap,
                "multi_htp_pack": True,
            },
            "metrics_source": {
                "tokens_per_second": "metrics.vllm.throughput decode_tps_from_tpot",
                "time_to_first_token_milliseconds": (
                    "metrics.genie.query.kpis time_to_first_token_ms"
                ),
                "prefill_tokens_per_second": (
                    "metrics.genie.query.kpis prompt_processing_rate"
                ),
            },
        },
        # performance_metrics fragment for this device (glm46v-compatible)
        "_refft": {
            "llm_metrics": [
                {
                    "context_length": 512,
                    "tokens_per_second": mean_nums(decodes),
                    "tokens_per_second_peak": best_dec.get(
                        "decode_tokens_per_second_mean"
                    ),
                    "time_to_first_token_range_milliseconds": {
                        "min": round(min(ttfts), 4) if ttfts else None,
                        "max": round(max(ttfts), 4) if ttfts else None,
                    },
                    "prefill_tokens_per_second_peak": (
                        best_pf.get("prefill_tokens_per_second_mean")
                        if best_pf else mean_nums(prefills)
                    ),
                    "model_load_milliseconds": mean_nums(
                        [float(x) for x in inits]
                    ),
                }
            ],
            "best": {
                "note": f"Best axis for this device only ({world}×HTP).",
                "text_decode": {
                    "prompt_id": best_dec["id"],
                    "kind": "text",
                    "prompt_tokens": best_dec.get("prompt_tokens"),
                    "prefill_c": best_dec.get("prefill_c"),
                    "prefill_mode": best_dec.get("prefill_mode"),
                    "generated_tokens": best_dec.get("generated_tokens"),
                    "tokens_per_second": best_dec.get(
                        "decode_tokens_per_second_mean"
                    ),
                    "time_per_output_token_milliseconds": best_dec.get(
                        "tpot_ms_mean"
                    ),
                },
                **(
                    {
                        "text_prefill": {
                            "prompt_id": best_pf["id"],
                            "kind": "text",
                            "prompt_tokens": best_pf.get("prompt_tokens"),
                            "prefill_c": best_pf.get("prefill_c"),
                            "prefill_mode": best_pf.get("prefill_mode"),
                            "generated_tokens": best_pf.get("generated_tokens"),
                            "prefill_tokens_per_second": best_pf.get(
                                "prefill_tokens_per_second_mean"
                            ),
                            "time_to_first_token_milliseconds": best_pf.get(
                                "ttft_ms_mean"
                            ),
                        }
                    }
                    if best_pf
                    else {}
                ),
            },
            "measurements": measurements,
        },
        "_name": name,
    }


def write_perf_yaml(
    *,
    perf_path: Path,
    device_key: str,
    run_payload: dict[str, Any],
    ok_runs: list[dict[str, Any]],
    worlds: list[int],
    args: argparse.Namespace,
    arch: str,
    module_path: str,
    max_perf: str,
    device_id: int,
    system_info: dict[str, Any] | None = None,
) -> None:
    """Write perf.yaml: 1×HTP and 2×HTP as two devices (glm46v field layout)."""
    del device_key  # unused; names come from world
    by_world: dict[int, list[dict[str, Any]]] = {}
    for r in ok_runs:
        by_world.setdefault(int(r["world"]), []).append(r)

    devices: dict[str, Any] = {}
    perf_metrics: dict[str, Any] = {}
    for w in sorted(by_world.keys()):
        entry = device_entry_for_world(
            world=w,
            runs=by_world[w],
            run_payload=run_payload,
            args=args,
            arch=arch,
            module_path=module_path,
            max_perf=max_perf,
            device_id=device_id,
            model_dir=args.device_model_dir,
            system_info=system_info,
        )
        name = entry.pop("_name")
        refft = entry.pop("_refft")
        devices[name] = entry
        perf_metrics[name] = {"refft": refft}

    perf: dict[str, Any] = {
        "supported_devices": list(devices.keys()),
        "supported_chipsets": ["qualcomm-qcs9075"],
        "devices": devices,
        "precisions": {
            "w4+fp16": {
                "components": {
                    "LFM2.5-8B-A1B": {
                        "performance_metrics": perf_metrics,
                    }
                }
            }
        },
    }

    header = (
        "# LFM2.5-8B-A1B on refft-hexagon (product path only).\n"
        "# Generated by scripts/bench_lfm25.py — do not hand-edit.\n"
        f"# Measured date={run_payload['date_utc']}\n"
        "# 1×HTP and 2×HTP are two devices (same field layout as glm46v).\n"
        "# Prep: kill visa_server; set_max_performance; then\n"
        "#   refft-hexagon cli --model LFM2.5-8B-A1B-w4.refft --world_size {1|2}.\n"
    )
    perf_path.write_text(header + yaml_dump(perf), encoding="utf-8")
    print(f"[bench] wrote {perf_path}")
    print("[bench] devices (1×HTP / 2×HTP separated):")
    for name, block in perf_metrics.items():
        lm = block["refft"]["llm_metrics"][0]
        print(
            f"  {name}: mean_decode={lm['tokens_per_second']} "
            f"peak={lm['tokens_per_second_peak']} "
            f"ttft=[{lm['time_to_first_token_range_milliseconds']['min']},"
            f"{lm['time_to_first_token_range_milliseconds']['max']}]"
        )



if __name__ == "__main__":
    raise SystemExit(main())
