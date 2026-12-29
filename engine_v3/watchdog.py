"""A02.3 — Live Health, Thermal & Power Watchdog for zerolattice-engine.service."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from typing import Any, Callable

import httpx

from engine_v3.telemetry import GPUSample, NVMLMonitor, ThermalPowerAbortError, ThermalPowerGuard


def check_once(
    url: str,
    *,
    timeout_s: float = 5.0,
    max_core_temp_c: float = 78.0,
    max_mem_temp_c: float = 92.0,
    max_power_limit_w: float = 420.5,
    gpu_sampler: Callable[[], GPUSample] | None = None,
    http_get: Callable[[str, float], dict[str, Any]] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run one health + thermal/power guardrail check. Returns (healthy, report)."""
    report: dict[str, Any] = {"url": url, "ts": time.time(), "issues": []}

    # 1. Local GPU thermal/power guard (graceful when NVML mem_temp returns rc=2)
    own_mon: NVMLMonitor | None = None
    try:
        if gpu_sampler is None:
            own_mon = NVMLMonitor()
            sample = own_mon.sample()
        else:
            sample = gpu_sampler()
        report["gpu"] = {
            "core_temp_c": sample.core_temp_c,
            "mem_temp_c": sample.mem_temp_c,
            "mem_temp_status": sample.mem_temp_status,
            "power_w": round(sample.power_w, 1),
            "power_limit_w": round(sample.power_limit_w, 1),
            "vram_used_mib": sample.vram_used_mib,
            "thermal_throttle_active": sample.thermal_throttle_active,
        }
        guard = ThermalPowerGuard(
            max_power_limit_w=max_power_limit_w,
            max_core_temp_c=max_core_temp_c,
            max_mem_temp_c=max_mem_temp_c,
            sampler=lambda: sample,
        )
        try:
            guard.assert_safe()
        except ThermalPowerAbortError as exc:
            report["issues"].append(str(exc))
    except Exception as exc:
        report["issues"].append(f"nvml_error: {type(exc).__name__}: {exc}")
    finally:
        if own_mon is not None:
            own_mon.close()

    # 2. HTTP /health check
    health_url = f"{url.rstrip('/')}/health"
    try:
        if http_get is not None:
            data = http_get(health_url, timeout_s)
        else:
            with httpx.Client(timeout=timeout_s) as cli:
                r = cli.get(health_url)
                r.raise_for_status()
                data = r.json()
        report["health"] = data
        if not data.get("ready"):
            report["issues"].append(f"server_not_ready: stage={data.get('stage')} error={data.get('error')}")
    except Exception as exc:
        report["issues"].append(f"http_error: {type(exc).__name__}: {exc}")

    healthy = len(report["issues"]) == 0
    report["healthy"] = healthy
    return healthy, report


def main() -> int:
    ap = argparse.ArgumentParser(description="Watchdog for ZeroLattice Mistral 5 Nano Engine")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--interval-s", type=float, default=15.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--auto-restart", action="store_true")
    ap.add_argument("--service", default="zerolattice-engine.service")
    ap.add_argument("--min-restart-gap-s", type=float, default=120.0)
    args = ap.parse_args()

    last_restart_s = 0.0
    while True:
        ok, rep = check_once(args.url)
        print(json.dumps(rep), flush=True)
        if args.once:
            return 0 if ok else 1
        if not ok and args.auto_restart:
            issues = " ".join(rep["issues"])
            # Never auto-restart on thermal/power violation — alert loudly instead!
            if "thermal abort" in issues.lower() or "power limit violation" in issues.lower():
                print("[watchdog] CRITICAL thermal/power abort — refusing auto-restart!", flush=True)
            elif (time.time() - last_restart_s) >= args.min_restart_gap_s:
                last_restart_s = time.time()
                print(f"[watchdog] Restarting {args.service}...", flush=True)
                subprocess.run(["systemctl", "restart", args.service], check=False)
        time.sleep(args.interval_s)


if __name__ == "__main__":
    raise SystemExit(main())
