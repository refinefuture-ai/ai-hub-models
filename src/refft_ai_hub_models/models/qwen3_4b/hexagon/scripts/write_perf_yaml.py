#!/usr/bin/env python3
"""Merge a scripts/perf.sh run JSON into hexagon/perf.yaml.

Field layout (the Hub perf.yaml format):
1×HTP and 2×HTP are two devices, each with system_info + configuration +
precisions.w4+fp16 measurements. Official clocks stay
[metrics.genie.query.kpis].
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


COMPONENT = "Qwen3-4B-Instruct-2507"
PACKAGE_NAME = "Qwen3-4B-Instruct-2507-w4.refft"
CHIPSET = "qualcomm-qcs9075"
DEFAULT_RUNTIME_RELEASE = "0.6.5.dev682+g9833e0505"
DEFAULT_RUNTIME_RUN = (
    "https://github.com/refinefuture-ai/refft/actions/runs/31679317150"
)

PROGRAMS_BY_WORLD: dict[int, list[str]] = {
    1: [
        "decode",
        "prefill_C16",
        "prefill_C32",
        "prefill_C64",
        "prefill_C128",
    ],
    2: [
        "decode",
        "prefill_C16",
        "prefill_C32",
        "prefill_C64",
        "prefill_C128",
    ],
}


def device_key(world: int) -> str:
    return f"Dragonwing IQ-9075 (QCS9075) {int(world)}×HTP"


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


def collect_system_info(
    host: str,
    password: str,
    *,
    device_root: str,
    model_path: str,
    host_ip_hint: str = "",
) -> dict[str, Any]:
    """SSH to the board and collect system_info for perf.yaml devices.*."""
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
has_cdsp1 = "cdsp1" in cdsp_ps

device_root = os.environ.get("COLLECT_DEVICE_ROOT", "/tmp/refft_hexagon_qwen3_4b")
model_path = os.environ.get("COLLECT_MODEL_PATH", "")
bin_cands = [
    Path(device_root) / "bin" / "refft-hexagon",
    Path(device_root) / "refft-hexagon",
]
skel_cands = [
    Path(device_root) / "lib" / "librefft_hexagon_v73.so",
    Path(device_root) / "librefft_hexagon_v73.so",
]
bin_path = next((str(p) for p in bin_cands if p.is_file()), str(bin_cands[0]))
skel_path = next((str(p) for p in skel_cands if p.is_file()), str(skel_cands[0]))

pack = {}
mp = Path(model_path) if model_path else None
if mp and mp.is_file():
    pack = {
        "model": "qwen3_4b",
        "package": mp.name,
        "bytes": mp.stat().st_size,
        "kind": "rftb",
    }
elif mp and mp.is_dir():
    meta_path = mp / "metadata.json"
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


def _kernel_short(uname: str | None, hostname: str | None) -> str | None:
    if not uname:
        return None
    text = uname
    if hostname:
        prefix = f"Linux {hostname} "
        if text.startswith(prefix):
            text = text[len(prefix) :]
    elif text.startswith("Linux "):
        parts = text.split(" ", 2)
        if len(parts) == 3:
            text = parts[2]
    text = re.sub(r"(?:\s+aarch64)+\s+GNU/Linux$", " aarch64", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def infer_date_utc(rec: dict[str, Any], run_path: Path) -> str:
    if rec.get("date_utc"):
        return str(rec["date_utc"])
    stem = run_path.stem
    try:
        return (
            datetime.strptime(stem, "%Y%m%d_%H%M%S")
            .replace(tzinfo=timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%SZ")
        )
    except ValueError:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def system_info_for_world(sysinfo: dict[str, Any], world: int) -> dict[str, Any]:
    """Published LFM2.5 system_info shape, with HTP-domain specifics."""
    if not sysinfo:
        return {}
    info = json.loads(json.dumps(sysinfo))
    dsp_raw = info.get("dsp") or {}
    fastrpc = list(dsp_raw.get("fastrpc_nodes") or [])
    if world >= 2:
        domains = ["cdsp", "cdsp1"]
        cdsprpcd = "running (cdsp + rootpd cdsp1)"
        keep = {"/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp1"}
    else:
        domains = ["cdsp"]
        cdsprpcd = "running"
        keep = {"/dev/fastrpc-cdsp"}
    fastrpc = [n for n in fastrpc if n in keep]
    return {
        "board_model": info.get("board_model"),
        "soc_machine": info.get("soc_machine"),
        "soc_family": info.get("soc_family"),
        "soc_id": str(info["soc_id"]) if info.get("soc_id") is not None else None,
        "cpu": info.get("cpu") or {},
        "memory": info.get("memory") or {},
        "dsp": {
            "hexagon_arch": "v73",
            "domains_used": domains,
            "remoteproc": dsp_raw.get("remoteproc") or [],
            "fastrpc_nodes": fastrpc,
            "cdsprpcd": cdsprpcd,
        },
        "kernel": {
            "release": info.get("kernel_release"),
            "uname": info.get("kernel"),
        },
        "power_prep": info.get("power_prep")
        or "set_max_performance.sh (CPU performance, min_freq=max_freq, devfreq, remoteproc on)",
    }


def _nested_metrics(rec: dict[str, Any]) -> dict[str, Any]:
    m = rec.get("metrics") or {}
    out: dict[str, Any] = {}
    for key in ("genie.create", "genie.query", "genie.query.kpis", "vllm.throughput"):
        if m.get(key):
            out[key] = m[key]
    return out


def _decode_tps(rec: dict[str, Any]) -> float | None:
    thr = ((rec.get("metrics") or {}).get("vllm.throughput") or {})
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


def _prefill_mode(rec: dict[str, Any], *, world: int, just_filled: bool | None) -> str:
    if just_filled:
        return "just_filled"
    if world >= 2:
        return "prefill_C_ladder"
    return "padded_prefill_C"


def measurement_from_rec(
    rec: dict[str, Any],
    *,
    mid: str,
    world: int,
    max_new: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    just = rec.get("just_filled")
    item: dict[str, Any] = {
        "id": mid,
        "kind": "text",
        "prompt_tokens": rec.get("prompt_tokens"),
        "prefill_c": rec.get("selected_c"),
        "prefill_mode": _prefill_mode(rec, world=world, just_filled=just),
        "max_new_tokens": max_new,
        "generated_tokens": rec.get("new_tokens"),
        "time_to_first_token_milliseconds": rec.get("ttft_ms"),
        "prefill_tokens_per_second": rec.get("prefill_tok_s"),
        "decode_tokens_per_second": _decode_tps(rec),
        "time_per_output_token_milliseconds": rec.get("tpot_ms") or None,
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
    world: int,
    sysinfo_raw: dict[str, Any],
    device_root: str,
    model_path: str,
    runtime_release: str,
    runtime_run: str,
    skel_basename: str,
    pkg_lib: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    who = rec.get("who_are_you") or {}
    c64 = (rec.get("prefill") or {}).get("c64") or {}
    c128 = (rec.get("prefill") or {}).get("c128") or {}
    date = rec.get("date_utc") or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    sysinfo = system_info_for_world(sysinfo_raw, world)
    soc = (sysinfo_raw.get("soc_machine") or sysinfo.get("soc_machine") or "QCS9075")
    os_str = sysinfo_raw.get("os") or "Linux (aarch64)"
    kernel = _kernel_short(sysinfo_raw.get("kernel"), sysinfo_raw.get("hostname"))
    runtime_bin = (sysinfo_raw.get("runtime") or {}).get("binary") or (
        f"{device_root}/bin/refft-hexagon"
    )
    runtime_skel = (sysinfo_raw.get("runtime") or {}).get("skel") or (
        f"{device_root}/lib/{skel_basename}"
    )
    pack = sysinfo_raw.get("model_pack") or {}
    model_name = Path(str(rec.get("model") or model_path or PACKAGE_NAME)).name or PACKAGE_NAME

    m64 = measurement_from_rec(
        c64,
        mid="prefill_c64",
        world=world,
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
        world=world,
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
        world=world,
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

    best_pf = m128 if (m128.get("prefill_tokens_per_second") or 0) >= (
        m64.get("prefill_tokens_per_second") or 0
    ) else m64

    env_prep = [
        "pkill -x visa_server",
        "set_max_performance.sh (CPU performance min=max=2.36GHz)",
    ]
    if world > 1:
        env_prep.append("cdsprpcd on cdsp + cdsp1")

    entry = {
        "status": "measured",
        "device_model": soc,
        "soc": soc,
        "board": sysinfo_raw.get("board_model") or sysinfo.get("board_model"),
        "hostname": sysinfo_raw.get("hostname"),
        "host_ip": sysinfo_raw.get("host_ip_hint") or None,
        "os": os_str,
        "os_pretty_name": sysinfo_raw.get("os_pretty_name"),
        "kernel": kernel,
        "kernel_release": sysinfo_raw.get("kernel_release"),
        "arch": sysinfo_raw.get("arch") or "aarch64",
        "chipset": CHIPSET,
        "soc_family": sysinfo_raw.get("soc_family"),
        "soc_id": (
            str(sysinfo_raw["soc_id"]) if sysinfo_raw.get("soc_id") is not None else None
        ),
        "hexagon_arch": "v73",
        "target": "linux",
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
        "multi_htp": world > 1,
        "device_world": int(world),
        "physical_htp_count": int(world),
        "source_run": _rel(str(rec.get("run_json") or ""), hardware)
        if rec.get("run_json")
        else None,
        "system_info": sysinfo,
        "configuration": {
            "runtime_flags": {
                "cli": "refft-hexagon cli",
                "model": model_path or rec.get("model"),
                "world_size": int(world),
                "print_perf_metrics": True,
                "device_id": 0,
            },
            "runtime_environment": {
                "LD_LIBRARY_PATH": f"{device_root}/lib:{pkg_lib}:<host LD_LIBRARY_PATH>",
                "DSP_LIBRARY_PATH": f"{device_root}/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp",
                "ADSP_LIBRARY_PATH": (
                    f"/:{device_root}/lib:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1"
                ),
                "REFFT_HEXAGON_MODULE_PATH": f"/{skel_basename}",
                "REFFT_HEXAGON_ARCH_VERSION": "73",
                "REFFT_HEXAGON_TEST_DEVICE_ID": 0,
                "REFFT_HEXAGON_PHYSICAL_HTP_COUNT": int(world),
                "REFFT_HEXAGON_DEVICE_WORLD": int(world),
                "prep": env_prep,
            },
            "schedule": {
                "note": (
                    "1×HTP product path: prefill_C{16,32,64,128} + decode. "
                    "Official prefill at just-filled C=64/128; TTFT+TPS from "
                    '"Who are you?" max_new=12 ignore_eos.'
                    if world == 1
                    else "2×HTP product path: rank-sharded WH-I4 + same C ladder; "
                    "2 all-reduces/layer (after o_proj and down); TP across cdsp+cdsp1."
                ),
                "prefill": "pin-all single-image prefill_C*; just-filled token_ids at C=64 and C=128",
                "decode": 'pin-all single-image decode; "Who are you?" chat-templated token_ids, ignore_eos',
                "weight_schedule": "pin_all",
                "program_impl": "single_image",
                "power_mode": "max performance",
            },
            "bundle": {
                "device_world_profile": int(world),
                "programs": list(PROGRAMS_BY_WORLD.get(world, [])),
                "layers": 36,
                "kv_capacity_tokens": 1024,
                "prefill_programs": 4,
                "prefill_chunk_tokens_in_bundle": [16, 32, 64, 128],
                "multi_htp_pack": True,
                "multi_htp_note": (
                    "Same pack may also ship world2 (2×HTP); this device entry is "
                    f"world_size={world} only."
                    if world == 1
                    else "standalone 2×HTP RFTB: page_i + page_i_r1 + "
                    "collective.bin; this device entry is world_size=2 only."
                ),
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
                    "summary": "Always kill visa_server before refft-hexagon product runs.",
                },
            ],
        },
    }
    if pack:
        entry["configuration"]["bundle"]["package_bytes"] = pack.get("bytes")

    refft = {
        "llm_metrics": [
            {
                "context_length": 1024,
                "tokens_per_second": decode_tps,
                "tokens_per_second_peak": decode_tps,
                "time_to_first_token_range_milliseconds": {
                    "min": ttft,
                    "max": ttft,
                },
                "prefill_tokens_per_second_peak": prefill_peak,
                "model_load_milliseconds": init,
            }
        ],
        "best": {
            "note": f"Best single measurement per axis for this device ({world}×HTP only).",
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


def assemble_doc(
    fragments: dict[int, dict[str, Any]],
    date_utc: str,
) -> dict[str, Any]:
    devices: dict[str, Any] = {}
    perf_metrics: dict[str, Any] = {}
    for w in (1, 2):
        frag = fragments.get(w)
        if not frag:
            continue
        name = frag["name"]
        devices[name] = frag["entry"]
        perf_metrics[name] = {"refft": {**frag["refft"], "per_length": product_per_length(frag)}}
    return {
        "supported_devices": list(devices.keys()),
        "supported_chipsets": [CHIPSET],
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


def load_fragments(runs_dir: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for w in (1, 2):
        p = runs_dir / f"device_w{w}.json"
        if p.is_file():
            try:
                out[w] = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
    return out


def write_perf_yaml(perf_path: Path, doc: dict[str, Any]) -> None:
    date = doc.pop("_date_utc", "")
    header = (
        "# Qwen3-4B-Instruct-2507 on refft-hexagon (product path only).\n"
        "#\n"
        "# Generated from device runs of:\n"
        "#   refft-hexagon cli --model Qwen3-4B-Instruct-2507-w4.refft --world_size {1|2}\n"
        "# Prep: kill visa_server; set_max_performance (CPU performance min=max=2.36GHz).\n"
        "#\n"
        "# Single HTP and dual HTP are filed as **two devices** (each with the full\n"
        "# Hub field layout). Pack may ship world1/ + world2/ programs.\n"
        "# Official clocks are [metrics.genie.query.kpis]. Init is not TTFT.\n"
        "# Prefill C=64 / C=128 use just-filled --token_ids (no pad).\n"
        '# TTFT and decode TPS use "Who are you?" max_new_tokens=12 ignore_eos.\n'
        f"#\n# Measured: {date} on IQ-9075\n"
    )
    perf_path.write_text(header + yaml_dump(doc), encoding="utf-8")


LANE_ONLY_HEADER = (
    "# Qwen3-4B-Instruct-2507 on Qualcomm Hexagon: refft-lane measurements only\n"
    "# (no product-binary device run is published; perf.sh adds one when run).\n"
    "#\n"
    "# Generated by scripts/write_perf_yaml.py --rebuild from hexagon/perf/runs/*.json\n"
    "# -- do not hand-edit. Device keys: \"Dragonwing IQ-9075 EVK (QCS9075) N×cDSP\n"
    "# — refft lane\" per cDSP count.\n"
)


def rebuild(hardware: Path, perf_path: Path) -> int:
    """perf.yaml from the recorded fragments and lane records alone; with no
    product fragment (reports/runs/device_w*.json), the lane records alone."""
    fragments = load_fragments(hardware / "reports" / "runs")
    lane = load_lane_records(hardware)
    if not fragments:
        if not lane:
            raise SystemExit(f"no device_w*.json under {hardware / 'reports' / 'runs'} "
                             f"and no lane record under {hardware / LANE_RUNS_DIR}")
        doc = merge_lane_records({
            "supported_devices": [rec["name"] for rec in lane],
            "supported_chipsets": sorted({rec["chipset"] for rec in lane}),
            "devices": {}, "precisions": {}}, lane)
        perf_path.write_text(LANE_ONLY_HEADER + yaml_dump(doc), encoding="utf-8")
        print(f"rebuilt {perf_path} (refft lane only)", flush=True)
        return 0
    date = max(str(f.get("date_utc") or "") for f in fragments.values())
    doc = merge_lane_records(assemble_doc(fragments, date), lane)
    write_perf_yaml(perf_path, doc)
    print(f"rebuilt {perf_path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-json", default="",
                    help="The perf.sh run to merge (omit with --rebuild).")
    ap.add_argument("--perf-yaml", required=True)
    ap.add_argument("--hardware-root", required=True)
    ap.add_argument("--rebuild", action="store_true",
                    help="Rebuild perf.yaml from reports/runs/device_w*.json and the "
                         "refft-lane records in perf/runs/ only (no run, no board).")
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--ssh-host", default=os.environ.get("SSH_HOST", "ubuntu@10.10.0.151"))
    ap.add_argument(
        "--device-root",
        default=os.environ.get("DEVICE_ROOT", "/tmp/refft_hexagon_qwen3_4b"),
    )
    ap.add_argument(
        "--device-model",
        default=os.environ.get(
            "DEVICE_MODEL",
            "/tmp/refft_hexagon_qwen3_4b/Qwen3-4B-Instruct-2507-w4.refft",
        ),
    )
    ap.add_argument(
        "--system-info-json",
        default="",
        help="Reuse a previously collected board dump; skip SSH if present.",
    )
    ap.add_argument("--skip-sysinfo", action="store_true")
    args = ap.parse_args(argv)
    if args.rebuild:
        return rebuild(Path(args.hardware_root), Path(args.perf_yaml))
    if not args.run_json:
        ap.error("--run-json is required unless --rebuild")

    rec = json.loads(Path(args.run_json).read_text(encoding="utf-8"))
    rec["run_json"] = str(Path(args.run_json).resolve())
    rec["date_utc"] = infer_date_utc(rec, Path(args.run_json))
    rec["device_world"] = int(args.world_size)

    hardware = Path(args.hardware_root)
    runs_dir = hardware / "reports" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    perf_path = Path(args.perf_yaml)
    world = int(args.world_size)

    sysinfo: dict[str, Any] = {}
    cached = Path(args.system_info_json) if args.system_info_json else runs_dir / "system_info.json"
    if args.system_info_json and cached.is_file():
        sysinfo = json.loads(cached.read_text(encoding="utf-8"))
    elif not args.skip_sysinfo:
        password = os.environ.get("SSH_PASSWORD") or os.environ.get("REFFT_SSH_PASSWORD") or ""
        print("[perf-yaml] collecting board system_info…", flush=True)
        sysinfo = collect_system_info(
            args.ssh_host,
            password,
            device_root=args.device_root,
            model_path=args.device_model or str(rec.get("model") or ""),
        )
        if sysinfo:
            print(
                f"[perf-yaml] system_info: board={sysinfo.get('board_model')} "
                f"os={sysinfo.get('os_pretty_name')} "
                f"kernel={sysinfo.get('kernel_release')} "
                f"cpu={((sysinfo.get('cpu') or {}).get('model_name'))} "
                f"mem_gib={((sysinfo.get('memory') or {}).get('mem_total_gib'))}",
                flush=True,
            )
            (runs_dir / "system_info.json").write_text(
                json.dumps(sysinfo, indent=2) + "\n", encoding="utf-8"
            )
        else:
            print("[perf-yaml] WARN: system_info empty", file=sys.stderr)
            if cached.is_file():
                sysinfo = json.loads(cached.read_text(encoding="utf-8"))
                print("[perf-yaml] reused reports/runs/system_info.json", flush=True)
    elif cached.is_file():
        sysinfo = json.loads(cached.read_text(encoding="utf-8"))

    entry, refft = device_entry(
        rec,
        hardware=hardware,
        world=world,
        sysinfo_raw=sysinfo,
        device_root=args.device_root,
        model_path=args.device_model or str(rec.get("model") or ""),
        runtime_release=str(rec.get("runtime_release") or DEFAULT_RUNTIME_RELEASE),
        runtime_run=str(rec.get("runtime_run") or DEFAULT_RUNTIME_RUN),
        skel_basename=os.environ.get("SKEL_BASENAME", "librefft_hexagon_v73.so"),
        pkg_lib=os.environ.get(
            "PKG_LIB_DIR",
            "/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu",
        ),
    )
    frag = {
        "name": device_key(world),
        "world": world,
        "entry": entry,
        "refft": refft,
        "date_utc": rec["date_utc"],
    }
    (runs_dir / f"device_w{world}.json").write_text(
        json.dumps(frag, indent=2) + "\n", encoding="utf-8"
    )

    fragments = load_fragments(runs_dir)
    fragments[world] = frag
    doc = merge_lane_records(assemble_doc(fragments, rec["date_utc"]), load_lane_records(hardware))
    write_perf_yaml(perf_path, doc)
    print(f"updated {perf_path}  key={device_key(world)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
