#!/usr/bin/env python3
"""Merge a scripts/perf.sh run JSON into hexagon/perf.yaml.

Same field layout as qwen3_4b: prefill C=64 / C=128 are just-filled
``prompt_processing_rate``; TTFT and decode TPS come only from
"Who are you?" max_new=12 ignore_eos. Init is not TTFT.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


COMPONENT = "SmolVLM2-500M-Video-Instruct"
PACKAGE_NAME = "SmolVLM2-500M-Video-Instruct-w4.refft"
DEFAULT_RUNTIME_RELEASE = "0.6.5.dev672+gbc3f6c0ac"
DEFAULT_RUNTIME_RUN = (
    "https://github.com/refinefuture-ai/refft/actions/runs/31664968368"
)
PROGRAMS = [
    "decode",
    "prefill_C14",
    "prefill_C64",
    "prefill_C78",
    "prefill_C96",
    "prefill_C128",
    "prefill_C192",
    "prefill_C256",
]
PROFILES: dict[str, dict[str, Any]] = {
    "sm8850": {
        "key": "Snapdragon 8 Elite Gen 5 (SM8850) 1×HTP",
        "chipset": "qualcomm-sm8850",
        "hexagon_arch": "v81",
        "arch_version": "81",
        "target": "android",
        "skel": "librefft_hexagon_skel_v81.so",
        "collect": "adb",
        "sysinfo_name": "system_info_sm8850.json",
        "frag_name": "device_sm8850.json",
    },
    "iq9075": {
        "key": "Dragonwing IQ-9075 (QCS9075) 1×HTP",
        "chipset": "qualcomm-qcs9075",
        "hexagon_arch": "v73",
        "arch_version": "73",
        "target": "linux",
        "skel": "librefft_hexagon_v73.so",
        "collect": "ssh",
        "sysinfo_name": "system_info_iq9075.json",
        "frag_name": "device_iq9075.json",
        "pkg_lib": "/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu",
    },
}


def _rel(path: str, hardware: Path) -> str:
    if not path:
        return ""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(hardware.resolve()))
    except ValueError:
        return str(p)


def yaml_dump(value: Any, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return pad + "{}\n"
        out = []
        for key, val in value.items():
            if isinstance(val, dict) and val:
                out.append(f"{pad}{key}:\n{yaml_dump(val, indent + 1)}")
            elif isinstance(val, list):
                if not val:
                    out.append(f"{pad}{key}: []\n")
                else:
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



# --- per-length section and refft-lane devices -----------------------------
#
# Every device's refft block also carries `per_length`: one row per measured
# prompt (n = prompt tokens) with the best / mean TTFT and decode TPS over its
# runs, the run count and the provenance, rebuilt from the run records on every
# write (the report tool, src/refft_ai_hub_models/report_tool, reads it).
# Measurements of the refft lane (the refft repository's Hexagon pipeline,
# board-run CSVs) are kept apart from the product-binary devices under their
# own device keys, as run records in hexagon/perf/runs/*.json written by
# report_tool.sh; every write merges them back (`devices`, `precisions` and the
# list `refft_lane_devices`), so a perf.sh run never drops them.

# The per-length rows of a product run; the refft lane's rows are its own.
PER_LENGTH_PRODUCT_GROUP = "product"
# Where a hardware package keeps its refft-lane run records.
LANE_RUNS_DIR = Path("perf") / "runs"


class _ExactText(str):
    """A string of the per-length / lane sections: written quoted when a YAML
    loader would otherwise read it as another type (e.g. an all-digit boot id)."""


# Strings a YAML loader would type: ints / floats / dates / bools / null.
_YAML_AMBIGUOUS = re.compile(
    r"^(?:[-+]?[0-9][0-9_]*|[-+]?(?:[0-9][0-9_]*)?\.[0-9_]*(?:[eE][-+]?[0-9]+)?"
    r"|[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}(?:[Tt ].*)?|0x[0-9a-fA-F_]+|0o?[0-7_]+"
    r"|(?:y|Y|yes|Yes|YES|n|N|no|No|NO|true|True|TRUE|false|False|FALSE"
    r"|on|On|ON|off|Off|OFF|null|Null|NULL|~)|\.(?:inf|Inf|INF|nan|NaN|NAN))$")


def _exact(value: Any) -> Any:
    """@p value with every string an _ExactText (dicts and lists recursively)."""
    if isinstance(value, str):
        return _ExactText(value)
    if isinstance(value, dict):
        return {k: _exact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_exact(v) for v in value]
    return value


def per_length_section(lengths: list[dict[str, Any]], *, commit: Any, date: Any,
                       writer: str, sources: list[str]) -> dict[str, Any]:
    """The per_length block: its provenance and its rows (empty values as null)."""
    return _exact({
        "provenance": {
            "commit": commit,
            "date": date,
            "writer": writer,
            "sources": sources or None,
            "boot_ids": None,
            "platform": None,
            "manifest": None,
        },
        "lengths": lengths,
    })


def per_length_row(*, n: Any, prompt_id: Any, runs: Any, ttft_best: Any, ttft_mean: Any,
                   tps_best: Any, tps_mean: Any, decode_tokens: Any) -> dict[str, Any]:
    """One per-length row of a product measurement."""
    return {
        "n": n,
        "prompt_id": prompt_id,
        "group": PER_LENGTH_PRODUCT_GROUP,
        "runs": runs,
        "ttft_ms": {"best": ttft_best, "mean": ttft_mean},
        "tps": {"best": tps_best, "mean": tps_mean},
        "decode_tokens": decode_tokens,
        "context": None,
        "accepted": True,
    }


def load_lane_records(hardware: Path) -> list[dict[str, Any]]:
    """The hardware package's refft-lane run records (hexagon/perf/runs/*.json)."""
    out = []
    for p in sorted((hardware / LANE_RUNS_DIR).glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        for key in ("name", "precision", "component", "entry", "refft"):
            if key not in rec:
                raise SystemExit(f"{p}: lane run record lacks {key!r}")
        out.append(rec)
    return out


def merge_lane_records(doc: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """@p doc with the refft-lane devices appended (devices, precisions and
    refft_lane_devices); every existing key and value is left as it was."""
    if not records:
        return doc
    for rec in records:
        doc["devices"][rec["name"]] = _exact(rec["entry"])
        components = doc["precisions"].setdefault(rec["precision"], {"components": {}})["components"]
        metrics = components.setdefault(rec["component"], {"performance_metrics": {}})
        metrics["performance_metrics"][rec["name"]] = {"refft": _exact(rec["refft"])}
    names = [rec["name"] for rec in records]
    date = doc.pop("_date_utc", None)
    doc["refft_lane_devices"] = names
    if date is not None:
        doc["_date_utc"] = date
    return doc


def product_per_length(frag: dict[str, Any]) -> dict[str, Any]:
    """The per_length block of one product device fragment (its measurements,
    one row each; a prefill-only prompt has no decode TPS)."""
    entry, refft = frag["entry"], frag["refft"]
    runs = entry.get("iterations_per_prompt")
    lengths = [per_length_row(
        n=m.get("prompt_tokens"), prompt_id=m.get("id"), runs=runs,
        ttft_best=m.get("time_to_first_token_milliseconds"),
        ttft_mean=m.get("time_to_first_token_milliseconds"),
        tps_best=m.get("decode_tokens_per_second"),
        tps_mean=m.get("decode_tokens_per_second"),
        decode_tokens=m.get("generated_tokens")) for m in refft.get("measurements", [])]
    return per_length_section(
        lengths, commit=entry.get("runtime_release"), date=entry.get("date_utc"),
        writer="scripts/write_perf_yaml.py", sources=[entry["source_run"]] if entry.get("source_run") else [])


def scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if isinstance(value, _ExactText) and _YAML_AMBIGUOUS.match(text):
        return json.dumps(text, ensure_ascii=False)
    if text == "" or re.search(r'[:#\[\]{}",()\n]', text) or text.strip() != text:
        return json.dumps(text, ensure_ascii=False)
    return text


def adb_shell(cmd: str, serial: str = "", timeout: int = 30) -> str:
    argv = [os.environ.get("ADB") or "adb"]
    if serial:
        argv += ["-s", serial]
    argv += ["shell", cmd]
    proc = subprocess.run(argv, capture_output=True, timeout=timeout, check=False)
    out = (proc.stdout or b"").decode("utf-8", errors="replace")
    return out.replace("\r", "").strip()


def collect_system_info_adb(
    *,
    serial: str,
    device_root: str,
    model_path: str,
) -> dict[str, Any]:
    def gp(key: str) -> str:
        return adb_shell(f"getprop {key}", serial)

    def rf(path: str) -> str:
        return adb_shell(f"cat {path} 2>/dev/null || true", serial)

    mem_total_kib = 0
    swap_total_kib = 0
    for line in rf("/proc/meminfo").splitlines():
        parts = line.split()
        if line.startswith("MemTotal:") and len(parts) >= 2:
            mem_total_kib = int(parts[1])
        elif line.startswith("SwapTotal:") and len(parts) >= 2:
            swap_total_kib = int(parts[1])

    policies = []
    pol_list = adb_shell(
        "ls -1 /sys/devices/system/cpu/cpufreq 2>/dev/null || true", serial
    )
    for name in pol_list.splitlines():
        name = name.strip()
        if not name.startswith("policy"):
            continue
        base = f"/sys/devices/system/cpu/cpufreq/{name}"
        def ri(fn: str, _b=base) -> int | None:
            raw = rf(f"{_b}/{fn}")
            try:
                return int(raw)
            except ValueError:
                return None
        policies.append(
            {
                "name": name,
                "governor": rf(f"{base}/scaling_governor") or None,
                "cur_hz": ri("scaling_cur_freq"),
                "min_hz": ri("scaling_min_freq"),
                "max_hz": ri("scaling_max_freq"),
            }
        )

    bin_path = f"{device_root}/bin/refft-hexagon"
    skel = os.environ.get("SKEL_BASENAME", "librefft_hexagon_skel_v81.so")
    skel_path = f"{device_root}/lib/{skel}"
    pack: dict[str, Any] = {}
    size_raw = adb_shell(f"stat -c%s {model_path} 2>/dev/null || echo 0", serial)
    try:
        nbytes = int(size_raw)
    except ValueError:
        nbytes = 0
    if nbytes > 0:
        pack = {
            "model": "smolvlm2",
            "package": Path(model_path).name,
            "bytes": nbytes,
            "kind": "rftb",
        }

    soc = gp("ro.soc.model") or "SM8850"
    model = gp("ro.product.model") or "PLK110"
    android = gp("ro.build.version.release")
    return {
        "board_model": model,
        "soc_machine": soc,
        "soc_family": gp("ro.soc.manufacturer") or "Qualcomm",
        "soc_id": gp("ro.soc.model") or soc,
        "os_pretty_name": f"Android {android}".strip() if android else "Android",
        "os": f"Android {android} (aarch64)" if android else "Android (aarch64)",
        "arch": "aarch64",
        "kernel_release": rf("/proc/version").split()[2] if rf("/proc/version") else None,
        "kernel": rf("/proc/version") or None,
        "cpu": {
            "model_name": gp("ro.soc.model") or soc,
            "vendor": "Qualcomm",
            "cores": None,
            "threads_per_core": None,
            "clusters": None,
            "max_mhz": None,
            "min_mhz": None,
            "scaling_governor_at_measure": (
                policies[0]["governor"] if policies else None
            ),
            "scaling_cur_freq_hz": policies[0]["cur_hz"] if policies else None,
            "scaling_min_freq_hz": policies[0]["min_hz"] if policies else None,
            "scaling_max_freq_hz": policies[0]["max_hz"] if policies else None,
            "cpufreq_policies": policies,
        },
        "hostname": gp("net.hostname") or gp("ro.product.device") or None,
        "host_ip_hint": None,
        "memory": {
            "mem_total_kib": mem_total_kib or None,
            "mem_total_gib": (
                round(mem_total_kib / 1024 / 1024, 1) if mem_total_kib else None
            ),
            "swap_total_kib": swap_total_kib,
        },
        "dsp": {
            "hexagon_arch": "v81",
            "domains_used": ["cdsp"],
            "remoteproc": [],
            "fastrpc_nodes": [],
            "cdsprpcd": None,
        },
        "runtime": {
            "binary": bin_path,
            "skel": skel_path,
        },
        "model_pack": pack,
        "power_prep": "adb product cli; Android performance-mode writes often denied",
    }


def ssh_shell(host: str, cmd: str, password: str = "", timeout: int = 60) -> tuple[str, int]:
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
            argv = [
                "sshpass", "-p", password, "ssh",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ConnectTimeout=20",
                host,
                cmd,
            ]
    proc = subprocess.run(argv, capture_output=True, timeout=timeout, check=False)
    stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
    stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
    return stdout + stderr, proc.returncode


def collect_system_info_ssh(
    host: str,
    password: str,
    *,
    device_root: str,
    model_path: str,
    host_ip_hint: str = "",
) -> dict[str, Any]:
    remote_py = r'''
import json, os, platform, subprocess
from pathlib import Path

def read_text(p, default=""):
    try:
        return Path(p).read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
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

policies = []
for pol in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
    if not pol.is_dir():
        continue
    def rf(name, _pol=pol):
        return read_text(_pol / name)
    policies.append({
        "name": pol.name,
        "governor": rf("scaling_governor"),
        "cur_hz": int(rf("scaling_cur_freq") or 0) or None,
        "min_hz": int(rf("scaling_min_freq") or 0) or None,
        "max_hz": int(rf("scaling_max_freq") or 0) or None,
    })

remoteproc = []
rp = Path("/sys/class/remoteproc")
if rp.is_dir():
    for d in sorted(rp.glob("remoteproc*")):
        remoteproc.append({
            "name": read_text(d / "name") or d.name,
            "state": read_text(d / "state"),
        })

lscpu = {}
for line in sh("lscpu").splitlines():
    if ":" not in line:
        continue
    k, v = line.split(":", 1)
    lscpu[k.strip()] = v.strip()

mem_total_kib = 0
swap_total_kib = 0
for line in read_text("/proc/meminfo").splitlines():
    parts = line.split()
    if line.startswith("MemTotal:") and len(parts) >= 2:
        mem_total_kib = int(parts[1])
    elif line.startswith("SwapTotal:") and len(parts) >= 2:
        swap_total_kib = int(parts[1])

fastrpc = []
for n in ("/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp1",
          "/dev/fastrpc-cdsp-secure", "/dev/fastrpc-cdsp1-secure"):
    if Path(n).exists():
        fastrpc.append(n)

cdsp_ps = sh("pgrep -a cdsprpcd || true")
device_root = os.environ.get("COLLECT_DEVICE_ROOT", "/tmp/refft_hexagon_smolvlm2")
model_path = os.environ.get("COLLECT_MODEL_PATH", "")
bin_path = str(Path(device_root) / "bin" / "refft-hexagon")
skel_path = str(Path(device_root) / "lib" / "librefft_hexagon_v73.so")

pack = {}
mp = Path(model_path) if model_path else None
if mp and mp.is_file():
    pack = {
        "model": "smolvlm2",
        "package": mp.name,
        "bytes": mp.stat().st_size,
        "kind": "rftb",
    }

board = read_text("/proc/device-tree/model") or sh("cat /proc/device-tree/model 2>/dev/null")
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
        "swap_total_kib": swap_total_kib,
    },
    "dsp": {
        "hexagon_arch": "v73",
        "domains_used": ["cdsp"],
        "remoteproc": remoteproc,
        "fastrpc_nodes": [n for n in fastrpc if n == "/dev/fastrpc-cdsp"],
        "cdsprpcd": "running" if cdsp_ps else None,
    },
    "runtime": {
        "binary": bin_path if Path(bin_path).exists() else None,
        "skel": skel_path if Path(skel_path).exists() else None,
    },
    "model_pack": pack,
    "power_prep": (
        "set_max_performance.sh (CPU performance, min_freq=max_freq, "
        "devfreq, remoteproc on)"
    ),
}
print(json.dumps(info, ensure_ascii=False))
'''
    ip = host_ip_hint
    if not ip and "@" in host:
        ip = host.split("@", 1)[1]
    cmd = (
        f"COLLECT_DEVICE_ROOT={shlex.quote(device_root)} "
        f"COLLECT_MODEL_PATH={shlex.quote(model_path)} "
        f"COLLECT_HOST_IP={shlex.quote(ip)} "
        f"python3 - <<'PY'\n{remote_py}\nPY"
    )
    text, rc = ssh_shell(host, cmd, password=password, timeout=60)
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    print(f"[sysinfo] WARN: collect failed rc={rc}\n{text[-800:]}", file=sys.stderr)
    return {}


def infer_date_utc(rec: dict[str, Any], run_path: Path) -> str:
    if rec.get("date_utc"):
        return str(rec["date_utc"])
    try:
        return (
            datetime.strptime(run_path.stem, "%Y%m%d_%H%M%S")
            .replace(tzinfo=timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%SZ")
        )
    except ValueError:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _nested_metrics(rec: dict[str, Any]) -> dict[str, Any]:
    m = rec.get("metrics") or {}
    out: dict[str, Any] = {}
    for key in ("genie.create", "genie.query", "genie.query.kpis", "vllm.throughput"):
        if m.get(key):
            out[key] = m[key]
    return out


def _decode_tps(rec: dict[str, Any]) -> float | None:
    thr = (rec.get("metrics") or {}).get("vllm.throughput") or {}
    if thr.get("decode_tps_from_tpot"):
        return float(thr["decode_tps_from_tpot"])
    tps = rec.get("tps")
    if tps in (None, 0, 0.0):
        return None
    return float(tps)


def _e2e_ms(rec: dict[str, Any]) -> float | None:
    q = (rec.get("metrics") or {}).get("genie.query") or {}
    if q.get("duration_ms") is not None:
        return q["duration_ms"]
    lat = (rec.get("metrics") or {}).get("vllm.latency") or {}
    return lat.get("mean_e2el_ms")


def _init_ms(rec: dict[str, Any]) -> float | None:
    c = (rec.get("metrics") or {}).get("genie.create") or {}
    return c.get("init_time_ms")


def measurement_from_rec(
    rec: dict[str, Any],
    *,
    mid: str,
    max_new: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    just = rec.get("just_filled")
    item: dict[str, Any] = {
        "id": mid,
        "kind": "text",
        "prompt_tokens": rec.get("prompt_tokens"),
        "prefill_c": rec.get("selected_c"),
        "prefill_mode": "just_filled" if just else "padded_prefill_C",
        "max_new_tokens": max_new,
        "generated_tokens": rec.get("new_tokens"),
        "time_to_first_token_milliseconds": rec.get("ttft_ms"),
        "prefill_tokens_per_second": rec.get("prefill_tok_s"),
        "decode_tokens_per_second": _decode_tps(rec) if mid == "who_are_you" else None,
        "time_per_output_token_milliseconds": rec.get("tpot_ms")
        if mid == "who_are_you"
        else None,
        "end_to_end_milliseconds": _e2e_ms(rec),
        "log": extra.pop("log", None) if extra else None,
        "metrics": _nested_metrics(rec),
    }
    if extra:
        for k, v in extra.items():
            if v is not None:
                item[k] = v
    if not item.get("log"):
        item.pop("log", None)
    return item


def device_entry(
    rec: dict[str, Any],
    *,
    hardware: Path,
    sysinfo_raw: dict[str, Any],
    device_root: str,
    model_path: str,
    runtime_release: str,
    runtime_run: str,
    profile: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    who = rec.get("who_are_you") or {}
    c64 = (rec.get("prefill") or {}).get("c64") or {}
    c128 = (rec.get("prefill") or {}).get("c128") or {}
    date = rec.get("date_utc") or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    soc = sysinfo_raw.get("soc_machine") or (
        "QCS9075" if profile["target"] == "linux" else "SM8850"
    )
    model_name = Path(str(rec.get("model") or model_path or PACKAGE_NAME)).name
    skel = os.environ.get("SKEL_BASENAME", profile["skel"])
    runtime_bin = (sysinfo_raw.get("runtime") or {}).get("binary") or (
        f"{device_root}/bin/refft-hexagon"
    )
    runtime_skel = (sysinfo_raw.get("runtime") or {}).get("skel") or (
        f"{device_root}/lib/{skel}"
    )

    m64 = measurement_from_rec(
        c64,
        mid="prefill_c64",
        max_new=1,
        extra={
            "just_filled": c64.get("just_filled"),
            "log": _rel(str(c64.get("log") or ""), hardware),
            "source": "metrics.genie.query.kpis",
        },
    )
    m128 = measurement_from_rec(
        c128,
        mid="prefill_c128",
        max_new=1,
        extra={
            "just_filled": c128.get("just_filled"),
            "log": _rel(str(c128.get("log") or ""), hardware),
            "source": "metrics.genie.query.kpis",
        },
    )
    mwho = measurement_from_rec(
        who,
        mid="who_are_you",
        max_new=12,
        extra={
            "prompt": "Who are you?",
            "ignore_eos": True,
            "log": _rel(str(who.get("log") or ""), hardware),
            "source": "metrics.genie.query.kpis",
        },
    )
    measurements = [m64, m128, mwho]
    decode_tps = _decode_tps(who) or rec.get("tps")
    ttft = who.get("ttft_ms") or rec.get("ttft_ms")
    tpot = who.get("tpot_ms") or rec.get("tpot_ms")
    prefill_peak = rec.get("prefill_tok_s_c128") or c128.get("prefill_tok_s")
    init = _init_ms(who) or _init_ms(c64) or _init_ms(c128)
    best_pf = (
        m128
        if (m128.get("prefill_tokens_per_second") or 0)
        >= (m64.get("prefill_tokens_per_second") or 0)
        else m64
    )
    pack = sysinfo_raw.get("model_pack") or {}

    cpu = dict(sysinfo_raw.get("cpu") or {})
    for key in (
        "model_name",
        "vendor",
        "cores",
        "threads_per_core",
        "clusters",
        "max_mhz",
        "min_mhz",
        "scaling_governor_at_measure",
        "scaling_cur_freq_hz",
        "scaling_min_freq_hz",
        "scaling_max_freq_hz",
        "cpufreq_policies",
    ):
        cpu.setdefault(key, [] if key == "cpufreq_policies" else None)
    mem = dict(sysinfo_raw.get("memory") or {})
    mem.setdefault("mem_total_kib", None)
    mem.setdefault("mem_total_gib", None)
    mem.setdefault("swap_total_kib", 0)
    dsp = dict(sysinfo_raw.get("dsp") or {})
    dsp.setdefault("hexagon_arch", profile["hexagon_arch"])
    dsp.setdefault("domains_used", ["cdsp"])
    dsp.setdefault("remoteproc", [])
    dsp.setdefault("fastrpc_nodes", [])
    dsp.setdefault("cdsprpcd", None)

    sysinfo = {
        "board_model": sysinfo_raw.get("board_model"),
        "soc_machine": sysinfo_raw.get("soc_machine"),
        "soc_family": sysinfo_raw.get("soc_family"),
        "soc_id": sysinfo_raw.get("soc_id"),
        "cpu": cpu,
        "memory": mem,
        "dsp": dsp,
        "kernel": {
            "release": sysinfo_raw.get("kernel_release"),
            "uname": sysinfo_raw.get("kernel"),
        },
        "power_prep": sysinfo_raw.get("power_prep"),
    }

    if profile["target"] == "linux":
        pkg_lib = profile.get(
            "pkg_lib", "/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu"
        )
        runtime_env = {
            "LD_LIBRARY_PATH": f"{device_root}/lib:{pkg_lib}:<host LD_LIBRARY_PATH>",
            "DSP_LIBRARY_PATH": f"{device_root}/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp",
            "ADSP_LIBRARY_PATH": (
                f"/:{device_root}/lib:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1"
            ),
            "REFFT_HEXAGON_MODULE_PATH": f"/{skel}",
            "REFFT_HEXAGON_ARCH_VERSION": profile["arch_version"],
            "REFFT_HEXAGON_TEST_DEVICE_ID": 0,
            "REFFT_HEXAGON_PHYSICAL_HTP_COUNT": 1,
            "REFFT_HEXAGON_DEVICE_WORLD": 1,
            "prep": [
                "pkill -x visa_server",
                "set_max_performance.sh (CPU performance min=max=2.36GHz)",
            ],
        }
        default_os = "Ubuntu 24.04.3 LTS (aarch64)"
        default_board = "Advantech Technologies, Inc. AFE-A503"
        known_summary = "Always kill visa_server before refft-hexagon product runs."
    else:
        runtime_env = {
            "LD_LIBRARY_PATH": f"{device_root}/lib",
            "DSP_LIBRARY_PATH": f"{device_root}/lib",
            "ADSP_LIBRARY_PATH": f"/:{device_root}/lib",
            "REFFT_HEXAGON_MODULE_PATH": f"/{skel}",
            "REFFT_HEXAGON_ARCH_VERSION": profile["arch_version"],
            "REFFT_HEXAGON_TEST_DEVICE_ID": 0,
            "REFFT_HEXAGON_PHYSICAL_HTP_COUNT": 1,
            "REFFT_HEXAGON_DEVICE_WORLD": 1,
            "prep": ["stop this package's refft-hexagon vm"],
        }
        default_os = "Android (aarch64)"
        default_board = "PLK110"
        known_summary = (
            "Always stop this package's refft-hexagon vm before product cli/perf."
        )

    entry = {
        "status": "measured",
        "device_model": sysinfo_raw.get("board_model") or default_board,
        "soc": soc,
        "board": sysinfo_raw.get("board_model"),
        "hostname": sysinfo_raw.get("hostname"),
        "host_ip": sysinfo_raw.get("host_ip_hint"),
        "os": sysinfo_raw.get("os") or default_os,
        "os_pretty_name": sysinfo_raw.get("os_pretty_name"),
        "kernel": sysinfo_raw.get("kernel_release"),
        "kernel_release": sysinfo_raw.get("kernel_release"),
        "arch": sysinfo_raw.get("arch") or "aarch64",
        "chipset": profile["chipset"],
        "soc_family": sysinfo_raw.get("soc_family"),
        "soc_id": sysinfo_raw.get("soc_id"),
        "hexagon_arch": profile["hexagon_arch"],
        "target": profile["target"],
        "runtime": f"refft-hexagon (product binary + {model_name})",
        "runtime_release": runtime_release,
        "runtime_run": runtime_run,
        "runtime_binary": runtime_bin,
        "runtime_skel": runtime_skel,
        "model_package": model_name,
        "model_repository": f"device:{model_path or rec.get('model')}",
        "date_utc": date,
        "iterations_per_prompt": 1,
        "warmup_iterations_per_prompt": 0,
        "multi_htp": False,
        "device_world": 1,
        "physical_htp_count": 1,
        "source_run": _rel(str(rec.get("run_json") or ""), hardware)
        if rec.get("run_json")
        else None,
        "system_info": sysinfo,
        "configuration": {
            "runtime_flags": {
                "cli": "refft-hexagon cli",
                "model": model_path or rec.get("model"),
                "world_size": 1,
                "print_perf_metrics": True,
                "device_id": 0,
            },
            "runtime_environment": runtime_env,
            "schedule": {
                "note": (
                    "1×HTP product path: prefill_C{16,32,64,128} + decode. "
                    "Official prefill at just-filled C=64/128; TTFT+TPS from "
                    '"Who are you?" max_new=12 ignore_eos.'
                ),
                "prefill": "pin-all single-image prefill_C*; just-filled token_ids at C=64 and C=128",
                "decode": 'pin-all single-image decode; "Who are you?" chat-templated token_ids, ignore_eos',
                "weight_schedule": "pin_all",
                "program_impl": "single_image",
                "power_mode": "max performance",
            },
            "bundle": {
                "device_world_profile": 1,
                "programs": list(PROGRAMS),
                "layers": 32,
                "kv_capacity_tokens": 1024,
                "prefill_programs": 4,
                "prefill_chunk_tokens_in_bundle": [16, 32, 64, 128],
                "multi_htp_pack": False,
                "multi_htp_note": "This device entry is world_size=1 only (no 2×HTP pack).",
            },
            "harness": {
                "iterations_recorded": 1,
                "warmup_iterations_discarded": 0,
                "aggregation": "single measurement",
                "prompts": [
                    "just-filled token_ids C=64",
                    "just-filled token_ids C=128",
                    '"Who are you?" (chat-templated token_ids, ignore_eos)',
                ],
            },
            "metrics_source": {
                "note": "Product [metrics.*] lines only (Genie / vLLM-aligned). Init is not TTFT.",
                "tokens_per_second": "metrics.vllm.throughput decode_tps_from_tpot / metrics.genie.query.kpis token_generation_rate",
                "time_to_first_token_milliseconds": "metrics.genie.query.kpis time_to_first_token_ms",
                "prefill_tokens_per_second": "metrics.genie.query.kpis prompt_processing_rate",
                "prompt_tokens": "metrics.genie.query.kpis num_prompt_tokens",
                "generated_tokens": "metrics.genie.query.kpis num_generated_tokens",
                "end_to_end_milliseconds": "metrics.genie.query GenieDialog_query duration_ms",
                "model_load_milliseconds": "metrics.genie.create GenieDialog_create init_time_ms",
            },
            "known_issues": [
                {
                    "id": "visa_server_mutex",
                    "summary": known_summary,
                },
            ],
        },
    }
    entry["configuration"]["bundle"]["package_bytes"] = pack.get("bytes")

    refft = {
        "llm_metrics": [
            {
                "context_length": 1024,
                "tokens_per_second": decode_tps,
                "tokens_per_second_peak": decode_tps,
                "time_to_first_token_range_milliseconds": {"min": ttft, "max": ttft},
                "prefill_tokens_per_second_peak": prefill_peak,
                "model_load_milliseconds": init,
            }
        ],
        "best": {
            "note": "Best single measurement per axis for this device (1×HTP only).",
            "text_prefill": {
                "prompt_id": best_pf["id"],
                "kind": "text",
                "prompt_tokens": best_pf.get("prompt_tokens"),
                "prefill_c": best_pf.get("prefill_c"),
                "prefill_mode": best_pf.get("prefill_mode"),
                "generated_tokens": best_pf.get("generated_tokens"),
                "prefill_tokens_per_second": best_pf.get("prefill_tokens_per_second"),
                "time_to_first_token_milliseconds": best_pf.get(
                    "time_to_first_token_milliseconds"
                ),
            },
            "text_decode": {
                "prompt_id": "who_are_you",
                "kind": "text",
                "prompt_tokens": who.get("prompt_tokens"),
                "prefill_c": who.get("selected_c"),
                "prefill_mode": mwho.get("prefill_mode"),
                "generated_tokens": who.get("new_tokens"),
                "tokens_per_second": decode_tps,
                "time_per_output_token_milliseconds": tpot,
                "time_to_first_token_milliseconds": ttft,
            },
        },
        "measurements": measurements,
    }
    return entry, refft


def write_perf_yaml(perf_path: Path, doc: dict[str, Any], date: str) -> None:
    names = ", ".join(doc.get("supported_devices") or [])
    header = (
        "# SmolVLM2-500M-Video-Instruct on refft-hexagon (product path only).\n"
        "#\n"
        "# Generated from device runs of:\n"
        "#   refft-hexagon cli --model SmolVLM2-500M-Video-Instruct-w4.refft --print_perf_metrics\n"
        "# Official clocks are [metrics.genie.query.kpis]. Init is not TTFT.\n"
        "# Prefill C=64 / C=128 use just-filled --token_ids (no pad).\n"
        '# TTFT and decode TPS use "Who are you?" max_new_tokens=12 ignore_eos.\n'
        "# Those are different runs — do not mix a short-prompt prefill rate "
        "into official prefill speed.\n"
        f"#\n# Measured: {date}  devices: {names}\n"
    )
    perf_path.write_text(header + yaml_dump(doc), encoding="utf-8")


def load_fragments(runs_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for slug, profile in PROFILES.items():
        p = runs_dir / profile["frag_name"]
        if p.is_file():
            try:
                out[slug] = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
    return out


def assemble_doc(fragments: dict[str, dict[str, Any]], date_utc: str) -> dict[str, Any]:
    devices: dict[str, Any] = {}
    perf_metrics: dict[str, Any] = {}
    chipsets: list[str] = []
    for slug in ("sm8850", "iq9075"):
        frag = fragments.get(slug)
        if not frag:
            continue
        name = frag["name"]
        devices[name] = frag["entry"]
        perf_metrics[name] = {"refft": {**frag["refft"], "per_length": product_per_length(frag)}}
        chipset = (frag.get("entry") or {}).get("chipset")
        if chipset and chipset not in chipsets:
            chipsets.append(chipset)
    return {
        "supported_devices": list(devices.keys()),
        "supported_chipsets": chipsets,
        "devices": devices,
        "precisions": {
            "w4+fp16": {
                "components": {
                    COMPONENT: {
                        "performance_metrics": perf_metrics,
                    }
                }
            }
        },
        "_date_utc": date_utc,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-json", required=True)
    ap.add_argument("--perf-yaml", required=True)
    ap.add_argument("--hardware-root", required=True)
    ap.add_argument("--device", choices=sorted(PROFILES), default="sm8850")
    ap.add_argument("--ssh-host", default=os.environ.get("SSH_HOST", "ubuntu@10.10.0.151"))
    ap.add_argument(
        "--device-root",
        default=os.environ.get(
            "DEVICE_ROOT", "/data/local/tmp/refft_hexagon_smolvlm2"
        ),
    )
    ap.add_argument(
        "--device-model",
        default=os.environ.get(
            "DEVICE_MODEL",
            "/data/local/tmp/refft_hexagon_smolvlm2/SmolVLM2-500M-Video-Instruct-w4.refft",
        ),
    )
    ap.add_argument("--system-info-json", default="")
    ap.add_argument("--skip-sysinfo", action="store_true")
    args = ap.parse_args(argv)

    rec = json.loads(Path(args.run_json).read_text(encoding="utf-8"))
    rec["run_json"] = str(Path(args.run_json).resolve())
    rec["date_utc"] = infer_date_utc(rec, Path(args.run_json))
    rec["device_world"] = 1

    hardware = Path(args.hardware_root)
    runs_dir = hardware / "reports" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    profile = PROFILES[args.device]
    cached = (
        Path(args.system_info_json)
        if args.system_info_json
        else runs_dir / profile["sysinfo_name"]
    )
    # First-time: reuse the unsuffixed SM8850 dump if the new name is missing.
    if args.device == "sm8850" and not cached.is_file():
        legacy = runs_dir / "system_info.json"
        if legacy.is_file():
            cached = legacy
    sysinfo: dict[str, Any] = {}
    if args.system_info_json and cached.is_file():
        sysinfo = json.loads(cached.read_text(encoding="utf-8"))
    elif not args.skip_sysinfo:
        if profile["collect"] == "ssh":
            password = (
                os.environ.get("SSH_PASSWORD")
                or os.environ.get("REFFT_SSH_PASSWORD")
                or ""
            )
            print("[perf-yaml] collecting ssh system_info…", flush=True)
            sysinfo = collect_system_info_ssh(
                args.ssh_host,
                password,
                device_root=args.device_root,
                model_path=args.device_model or str(rec.get("model") or ""),
            )
        else:
            print("[perf-yaml] collecting adb system_info…", flush=True)
            sysinfo = collect_system_info_adb(
                serial=os.environ.get("ANDROID_SERIAL", ""),
                device_root=args.device_root,
                model_path=args.device_model or str(rec.get("model") or ""),
            )
        if sysinfo:
            dest = runs_dir / profile["sysinfo_name"]
            dest.write_text(json.dumps(sysinfo, indent=2) + "\n", encoding="utf-8")
            if args.device == "sm8850":
                (runs_dir / "system_info.json").write_text(
                    json.dumps(sysinfo, indent=2) + "\n", encoding="utf-8"
                )
    elif cached.is_file():
        sysinfo = json.loads(cached.read_text(encoding="utf-8"))

    entry, refft = device_entry(
        rec,
        hardware=hardware,
        sysinfo_raw=sysinfo,
        device_root=args.device_root,
        model_path=args.device_model or str(rec.get("model") or ""),
        runtime_release=str(rec.get("runtime_release") or DEFAULT_RUNTIME_RELEASE),
        runtime_run=str(rec.get("runtime_run") or DEFAULT_RUNTIME_RUN),
        profile=profile,
    )
    frag = {
        "name": profile["key"],
        "entry": entry,
        "refft": refft,
        "date_utc": rec["date_utc"],
    }
    (runs_dir / profile["frag_name"]).write_text(
        json.dumps(frag, indent=2) + "\n", encoding="utf-8"
    )

    fragments = load_fragments(runs_dir)
    fragments[args.device] = frag
    doc = merge_lane_records(assemble_doc(fragments, rec["date_utc"]), load_lane_records(hardware))
    date = doc.pop("_date_utc", rec["date_utc"])
    write_perf_yaml(Path(args.perf_yaml), doc, date)
    print(f"updated {args.perf_yaml}  key={profile['key']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
