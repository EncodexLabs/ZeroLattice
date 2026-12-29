"""Native-Linux /proc memory + safe NVML GPU telemetry & thermal/power guardrails."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


class ThermalPowerAbortError(RuntimeError):
    """Raised when RTX 5090 exceeds locked longevity power or thermal limits."""


def linux_host_memory_gib() -> dict[str, float]:
    """Read real Linux RAM/swap headroom from /proc/meminfo and process RSS from /proc/self/status."""
    meminfo_path = Path("/proc/meminfo")
    status_path = Path("/proc/self/status")
    vals: dict[str, int] = {}
    if meminfo_path.exists():
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                try:
                    vals[key] = int(parts[1])  # KiB
                except ValueError:
                    pass
    rss_kib = 0
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    rss_kib = int(parts[1])
                break
    kib_to_gib = 1.0 / (1024.0 * 1024.0)
    phys_total = vals.get("MemTotal", 0) * kib_to_gib
    phys_avail = vals.get("MemAvailable", vals.get("MemFree", 0)) * kib_to_gib
    swap_total = vals.get("SwapTotal", 0) * kib_to_gib
    swap_free = vals.get("SwapFree", 0) * kib_to_gib
    return {
        "phys_total_gib": round(phys_total, 3),
        "phys_avail_gib": round(phys_avail, 3),
        "swap_total_gib": round(swap_total, 3),
        "swap_free_gib": round(swap_free, 3),
        "commit_total_gib": round(phys_total + swap_total, 3),
        "commit_avail_gib": round(phys_avail + swap_free, 3),
        "process_rss_mib": round(rss_kib / 1024.0, 2),
    }


def _try_hwmon_mem_temp() -> float | None:
    """Best-effort check for GPU memory temperature in Linux sysfs hwmon (if driver exposes it)."""
    hwmon_root = Path("/sys/class/hwmon")
    if not hwmon_root.exists():
        return None
    for d in hwmon_root.iterdir():
        name_p = d / "name"
        if not name_p.exists():
            continue
        try:
            name = name_p.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if "nvidia" not in name:
            continue
        for lbl in d.glob("temp*_label"):
            try:
                text = lbl.read_text(encoding="utf-8").strip().lower()
                if "mem" in text or "vram" in text or "gddr" in text:
                    val_p = d / lbl.name.replace("_label", "_input")
                    if val_p.exists():
                        return float(val_p.read_text(encoding="utf-8").strip()) / 1000.0
            except (OSError, ValueError):
                continue
    return None


@dataclass(frozen=True)
class GPUSample:
    timestamp_s: float
    core_temp_c: float
    mem_temp_c: float | None
    power_w: float
    power_limit_w: float
    vram_used_mib: float
    vram_total_mib: float
    thermal_throttle_active: bool
    clock_event_flags: int
    mem_temp_status: str = "ok"


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


# NVML clock event reason thermal bits
_NVML_THERMAL_BITS = (
    0x0000000000000020  # SwThermalSlowdown
    | 0x0000000000000040  # HwThermalSlowdown
    | 0x0000000000000080  # HwPowerBrakeSlowdown
)


class NVMLMonitor:
    """Safe libnvidia-ml.so.1 reader handling nvidia-open 620.70.10 mem_temp rc=2 gracefully (Trap #34)."""

    def __init__(self, device_index: int = 0):
        self.device_index = int(device_index)
        self._lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self._lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed with rc={rc}")
        self._handle = ctypes.c_void_p()
        rc = self._lib.nvmlDeviceGetHandleByIndex_v2(self.device_index, ctypes.byref(self._handle))
        if rc != 0:
            self._lib.nvmlShutdown()
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({device_index}) failed rc={rc}")
        self._closed = False
        self._has_clock_events = hasattr(self._lib, "nvmlDeviceGetCurrentClocksEventReasons")
        self._has_clock_throttle = hasattr(self._lib, "nvmlDeviceGetCurrentClocksThrottleReasons")

    def sample(self) -> GPUSample:
        t_gpu = ctypes.c_uint()
        rc_gpu = self._lib.nvmlDeviceGetTemperature(self._handle, 0, ctypes.byref(t_gpu))
        core_temp = float(t_gpu.value) if rc_gpu == 0 else -1.0

        # Trap #34: NVML_TEMPERATURE_MEMORY (sensor=1) returns rc=2 on nvidia-open 620.70.10 RTX 5090.
        t_mem = ctypes.c_uint()
        rc_mem = self._lib.nvmlDeviceGetTemperature(self._handle, 1, ctypes.byref(t_mem))
        if rc_mem == 0 and t_mem.value > 0:
            mem_temp: float | None = float(t_mem.value)
            mem_status = "nvml"
        else:
            hw_mem = _try_hwmon_mem_temp()
            if hw_mem is not None and hw_mem > 0:
                mem_temp = hw_mem
                mem_status = "hwmon"
            else:
                mem_temp = None
                mem_status = f"unavailable_rc{rc_mem}"

        pwr_mw = ctypes.c_uint()
        rc_pwr = self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pwr_mw))
        power_w = (float(pwr_mw.value) / 1000.0) if rc_pwr == 0 else -1.0

        lim_mw = ctypes.c_uint()
        rc_lim = self._lib.nvmlDeviceGetPowerManagementLimit(self._handle, ctypes.byref(lim_mw))
        power_limit_w = (float(lim_mw.value) / 1000.0) if rc_lim == 0 else -1.0

        mem = _NvmlMemory()
        rc_m = self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem))
        if rc_m == 0:
            used_mib = float(mem.used) / (1024.0 * 1024.0)
            total_mib = float(mem.total) / (1024.0 * 1024.0)
        else:
            used_mib, total_mib = -1.0, -1.0

        flags = ctypes.c_ulonglong(0)
        if self._has_clock_events:
            rc_ev = self._lib.nvmlDeviceGetCurrentClocksEventReasons(self._handle, ctypes.byref(flags))
            if rc_ev != 0:
                flags.value = 0
        elif self._has_clock_throttle:
            rc_ev = self._lib.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle, ctypes.byref(flags))
            if rc_ev != 0:
                flags.value = 0

        throttle_active = bool(flags.value & _NVML_THERMAL_BITS)
        return GPUSample(
            timestamp_s=time.time(),
            core_temp_c=core_temp,
            mem_temp_c=mem_temp,
            power_w=power_w,
            power_limit_w=power_limit_w,
            vram_used_mib=round(used_mib, 1),
            vram_total_mib=round(total_mib, 1),
            thermal_throttle_active=throttle_active,
            clock_event_flags=int(flags.value),
            mem_temp_status=mem_status,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lib.nvmlShutdown()

    def __enter__(self) -> "NVMLMonitor":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class ThermalPowerGuard:
    """Enforces RTX 5090 longevity limits: power_limit <= 420 W, core <= 78 C, mem <= 92 C (if exposed)."""

    def __init__(
        self,
        *,
        max_power_limit_w: float = 420.5,
        max_core_temp_c: float = 78.0,
        max_mem_temp_c: float = 92.0,
        sampler: Callable[[], GPUSample] | None = None,
    ):
        self.max_power_limit_w = float(max_power_limit_w)
        self.max_core_temp_c = float(max_core_temp_c)
        self.max_mem_temp_c = float(max_mem_temp_c)
        self._own_mon: NVMLMonitor | None = None
        if sampler is not None:
            self._sampler = sampler
        else:
            self._own_mon = NVMLMonitor()
            self._sampler = self._own_mon.sample

    def check_sample(self, s: GPUSample) -> None:
        if s.power_limit_w > self.max_power_limit_w:
            raise ThermalPowerAbortError(
                f"Power limit violation: {s.power_limit_w:.1f} W > {self.max_power_limit_w:.1f} W cap!"
            )
        if s.core_temp_c > self.max_core_temp_c:
            raise ThermalPowerAbortError(
                f"GPU core thermal abort: {s.core_temp_c:.1f} C > {self.max_core_temp_c:.1f} C limit!"
            )
        if s.mem_temp_c is not None and s.mem_temp_c > self.max_mem_temp_c:
            raise ThermalPowerAbortError(
                f"GPU memory thermal abort: {s.mem_temp_c:.1f} C > {self.max_mem_temp_c:.1f} C limit!"
            )

    def assert_safe(self) -> GPUSample:
        s = self._sampler()
        self.check_sample(s)
        return s

    def close(self) -> None:
        if self._own_mon is not None:
            self._own_mon.close()
            self._own_mon = None

    def __enter__(self) -> "ThermalPowerGuard":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


@dataclass
class VramThermalTracker:
    """Background polling tracker capturing peak NVML VRAM, torch VRAM, core temp, power, and /proc RSS."""

    poll_interval_s: float = 0.25
    abort_on_violation: bool = True
    max_power_limit_w: float = 420.5
    max_core_temp_c: float = 78.0
    max_mem_temp_c: float = 92.0
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    peak_nvsmi_mib: float = 0.0
    peak_torch_alloc_mib: float = 0.0
    peak_torch_reserved_mib: float = 0.0
    peak_core_temp_c: float = 0.0
    peak_mem_temp_c: float | None = None
    peak_power_w: float = 0.0
    max_power_limit_seen_w: float = 0.0
    thermal_throttle_seen: bool = False
    mem_temp_status: str = "unpolled"
    violation_error: str | None = None
    samples: int = 0

    def _poll_loop(self) -> None:
        try:
            import torch
        except Exception:
            torch = None
        mon = NVMLMonitor()
        guard = ThermalPowerGuard(
            max_power_limit_w=self.max_power_limit_w,
            max_core_temp_c=self.max_core_temp_c,
            max_mem_temp_c=self.max_mem_temp_c,
            sampler=mon.sample,
        )
        try:
            while not self._stop.is_set():
                s = mon.sample()
                self.samples += 1
                self.peak_nvsmi_mib = max(self.peak_nvsmi_mib, s.vram_used_mib)
                self.peak_core_temp_c = max(self.peak_core_temp_c, s.core_temp_c)
                if s.mem_temp_c is not None:
                    self.peak_mem_temp_c = s.mem_temp_c if self.peak_mem_temp_c is None else max(self.peak_mem_temp_c, s.mem_temp_c)
                self.mem_temp_status = s.mem_temp_status
                self.peak_power_w = max(self.peak_power_w, s.power_w)
                self.max_power_limit_seen_w = max(self.max_power_limit_seen_w, s.power_limit_w)
                if s.thermal_throttle_active:
                    self.thermal_throttle_seen = True
                if torch is not None and torch.cuda.is_available():
                    self.peak_torch_alloc_mib = max(self.peak_torch_alloc_mib, torch.cuda.max_memory_allocated() / 1048576.0)
                    self.peak_torch_reserved_mib = max(self.peak_torch_reserved_mib, torch.cuda.max_memory_reserved() / 1048576.0)
                try:
                    guard.check_sample(s)
                except ThermalPowerAbortError as exc:
                    self.violation_error = str(exc)
                    if self.abort_on_violation:
                        break
                self._stop.wait(self.poll_interval_s)
        finally:
            mon.close()

    def __enter__(self) -> "VramThermalTracker":
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        # Final sample of torch peak after exit
        try:
            import torch
            if torch.cuda.is_available():
                self.peak_torch_alloc_mib = max(self.peak_torch_alloc_mib, torch.cuda.max_memory_allocated() / 1048576.0)
                self.peak_torch_reserved_mib = max(self.peak_torch_reserved_mib, torch.cuda.max_memory_reserved() / 1048576.0)
        except Exception:
            pass

    def snapshot(self) -> dict[str, Any]:
        hm = linux_host_memory_gib()
        return {
            "vram_peak_nvsmi_mib": round(self.peak_nvsmi_mib, 1),
            "vram_peak_pytorch_mib": round(self.peak_torch_reserved_mib, 1),
            "vram_peak_torch_alloc_mib": round(self.peak_torch_alloc_mib, 1),
            "core_temp_peak_c": round(self.peak_core_temp_c, 1),
            "mem_temp_peak_c": None if self.peak_mem_temp_c is None else round(self.peak_mem_temp_c, 1),
            "mem_temp_status": self.mem_temp_status,
            "power_peak_w": round(self.peak_power_w, 1),
            "power_limit_w": round(self.max_power_limit_seen_w, 1),
            "thermal_throttle_seen": self.thermal_throttle_seen,
            "violation_error": self.violation_error,
            "host_ram_rss_mib": hm["process_rss_mib"],
            "host_mem": hm,
            "samples": self.samples,
        }
