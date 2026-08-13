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
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


COMPONENT = "LFM2.5-2.6B"
PACKAGE_NAME = "LFM2.5-2.6B-w4.refft"
CHIPSET = "qualcomm-sm8850"
DEVICE_NAME = "Snapdragon 8 Elite Gen 5 (SM8850) 1×HTP"
DEFAULT_RUNTIME_RELEASE = "0.6.5.dev672+gbc3f6c0ac"
DEFAULT_RUNTIME_RUN = (
    "https://github.com/refinefuture-ai/refft/actions/runs/31664968368"
)
PROGRAMS = ["decode", "prefill_C16", "prefill_C32", "prefill_C64", "prefill_C128"]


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


def scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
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
            "model": "lfm2_5_2_6b",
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
) -> tuple[dict[str, Any], dict[str, Any]]:
    who = rec.get("who_are_you") or {}
    c64 = (rec.get("prefill") or {}).get("c64") or {}
    c128 = (rec.get("prefill") or {}).get("c128") or {}
    date = rec.get("date_utc") or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    soc = sysinfo_raw.get("soc_machine") or "SM8850"
    model_name = Path(str(rec.get("model") or model_path or PACKAGE_NAME)).name
    skel = os.environ.get("SKEL_BASENAME", "librefft_hexagon_skel_v81.so")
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
    dsp.setdefault("hexagon_arch", "v81")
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

    entry = {
        "status": "measured",
        "device_model": sysinfo_raw.get("board_model") or "PLK110",
        "soc": soc,
        "board": sysinfo_raw.get("board_model"),
        "hostname": sysinfo_raw.get("hostname"),
        "host_ip": sysinfo_raw.get("host_ip_hint"),
        "os": sysinfo_raw.get("os") or "Android (aarch64)",
        "os_pretty_name": sysinfo_raw.get("os_pretty_name"),
        "kernel": sysinfo_raw.get("kernel_release"),
        "kernel_release": sysinfo_raw.get("kernel_release"),
        "arch": "aarch64",
        "chipset": CHIPSET,
        "soc_family": sysinfo_raw.get("soc_family"),
        "soc_id": sysinfo_raw.get("soc_id"),
        "hexagon_arch": "v81",
        "target": "android",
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
            "runtime_environment": {
                "LD_LIBRARY_PATH": f"{device_root}/lib",
                "DSP_LIBRARY_PATH": f"{device_root}/lib",
                "ADSP_LIBRARY_PATH": f"/:{device_root}/lib",
                "REFFT_HEXAGON_MODULE_PATH": f"/{skel}",
                "REFFT_HEXAGON_ARCH_VERSION": "81",
                "REFFT_HEXAGON_TEST_DEVICE_ID": 0,
                "REFFT_HEXAGON_PHYSICAL_HTP_COUNT": 1,
                "REFFT_HEXAGON_DEVICE_WORLD": 1,
                "prep": ["stop this package's refft-hexagon vm"],
            },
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
                "layers": 30,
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
                    "summary": "Always stop this package's refft-hexagon vm before product cli/perf.",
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
    header = (
        "# LFM2.5-2.6B on refft-hexagon (product path only).\n"
        "#\n"
        "# Generated from device runs of:\n"
        "#   refft-hexagon cli --model LFM2.5-2.6B-w4.refft --print_perf_metrics\n"
        "# Official clocks are [metrics.genie.query.kpis]. Init is not TTFT.\n"
        "# Prefill C=64 / C=128 use just-filled --token_ids (no pad).\n"
        '# TTFT and decode TPS use "Who are you?" max_new_tokens=12 ignore_eos.\n'
        "# Those are different runs — do not mix a short-prompt prefill rate "
        "into official prefill speed.\n"
        f"#\n# Measured: {date} on SM8850\n"
    )
    perf_path.write_text(header + yaml_dump(doc), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-json", required=True)
    ap.add_argument("--perf-yaml", required=True)
    ap.add_argument("--hardware-root", required=True)
    ap.add_argument(
        "--device-root",
        default=os.environ.get(
            "DEVICE_ROOT", "/data/local/tmp/refft_hexagon_lfm2_5_2_6b"
        ),
    )
    ap.add_argument(
        "--device-model",
        default=os.environ.get(
            "DEVICE_MODEL",
            "/data/local/tmp/refft_hexagon_lfm2_5_2_6b/LFM2.5-2.6B-w4.refft",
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
    cached = (
        Path(args.system_info_json)
        if args.system_info_json
        else runs_dir / "system_info.json"
    )
    sysinfo: dict[str, Any] = {}
    if args.system_info_json and cached.is_file():
        sysinfo = json.loads(cached.read_text(encoding="utf-8"))
    elif not args.skip_sysinfo:
        print("[perf-yaml] collecting adb system_info…", flush=True)
        sysinfo = collect_system_info_adb(
            serial=os.environ.get("ANDROID_SERIAL", ""),
            device_root=args.device_root,
            model_path=args.device_model or str(rec.get("model") or ""),
        )
        if sysinfo:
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
    )
    doc = {
        "supported_devices": [DEVICE_NAME],
        "supported_chipsets": [CHIPSET],
        "devices": {DEVICE_NAME: entry},
        "precisions": {
            "w4+fp16": {
                "components": {
                    COMPONENT: {
                        "performance_metrics": {DEVICE_NAME: {"refft": refft}}
                    }
                }
            }
        },
    }
    write_perf_yaml(Path(args.perf_yaml), doc, rec["date_utc"])
    print(f"updated {args.perf_yaml}  key={DEVICE_NAME}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
