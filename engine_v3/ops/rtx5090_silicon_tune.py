#!/usr/bin/env python3
"""UUID-keyed RTX 5090 longevity-first silicon tuner (420 W cap, NVML clock offsets, NO -lmc).

Supports Zero Lock-In: if the detected GPU UUID does not match --uuid, exits 0 as a safe no-op.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from typing import Any

DEFAULT_UUID = ""  # Pass --uuid <GPU-UUID> explicitly for Zero Lock-In safety
HARD_MAX_POWER_W = 420
NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_MEM = 2
NVML_CLOCK_ID_CURRENT = 0


class _ClockOffsetV1(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("pstate", ctypes.c_uint32),
        ("clockOffsetMHz", ctypes.c_int32),
        ("minClockOffsetMHz", ctypes.c_int32),
        ("maxClockOffsetMHz", ctypes.c_int32),
    ]


class _NvmlHandle:
    def __init__(self, index: int = 0) -> None:
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self.lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed rc={rc}")
        self.dev = ctypes.c_void_p()
        rc = self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.dev))
        if rc != 0:
            self.lib.nvmlShutdown()
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({index}) failed rc={rc}")

    def close(self) -> None:
        try:
            self.lib.nvmlShutdown()
        except Exception:
            pass

    def uuid(self) -> str:
        buf = ctypes.create_string_buffer(96)
        rc = self.lib.nvmlDeviceGetUUID(self.dev, buf, 96)
        if rc != 0:
            raise RuntimeError(f"nvmlDeviceGetUUID failed rc={rc}")
        return buf.value.decode("utf-8")

    def get_offset(self, clock_type: int, pstate: int) -> dict[str, int]:
        co = _ClockOffsetV1(version=(1 << 24) | ctypes.sizeof(_ClockOffsetV1), type=clock_type, pstate=pstate)
        rc = self.lib.nvmlDeviceGetClockOffsets(self.dev, ctypes.byref(co))
        return {
            "rc": int(rc),
            "cur": int(co.clockOffsetMHz),
            "min": int(co.minClockOffsetMHz),
            "max": int(co.maxClockOffsetMHz),
        }

    def set_offset(self, clock_type: int, pstate: int, offset_mhz: int) -> int:
        co = _ClockOffsetV1(
            version=(1 << 24) | ctypes.sizeof(_ClockOffsetV1),
            type=clock_type,
            pstate=pstate,
            clockOffsetMHz=int(offset_mhz),
        )
        return int(self.lib.nvmlDeviceSetClockOffsets(self.dev, ctypes.byref(co)))


def _query_nvsmi(index: int = 0) -> dict[str, Any]:
    fields = (
        "uuid,name,pstate,clocks.gr,clocks.mem,clocks.max.gr,clocks.max.mem,"
        "power.draw,power.limit,temperature.gpu,fan.speed,"
        "clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,"
        "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,"
        "clocks_event_reasons.hw_power_brake_slowdown"
    )
    out = subprocess.check_output(
        ["nvidia-smi", f"-i", str(index), f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    names = fields.split(",")
    return dict(zip(names, parts))


def _parse_pstates(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="UUID-keyed RTX 5090 silicon tuner (never uses -lmc).")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--uuid", type=str, default=DEFAULT_UUID)
    ap.add_argument("--pstates", type=str, default="0", help="Comma-separated P-states (e.g. 0 or 0,2)")
    ap.add_argument("--gpc-offset", type=int, default=None, help="Graphics clock offset in MHz")
    ap.add_argument("--mem-offset", type=int, default=None, help="Memory clock offset in NVML MHz units")
    ap.add_argument("--max-gr-clock", type=int, default=None, help="Applies nvidia-smi -lgc 180,<max>; 0 resets")
    ap.add_argument("--power-limit", type=int, default=420, help="Hard-clamped <= 420 W")
    ap.add_argument("--reset", action="store_true", help="Reset -rgc and P0/P2 graphics & mem offsets to 0")
    ap.add_argument("--status", action="store_true", help="Print JSON status")
    args = ap.parse_args()

    if args.power_limit > HARD_MAX_POWER_W:
        print(f"REFUSED: --power-limit {args.power_limit} exceeds hard cap {HARD_MAX_POWER_W} W", file=sys.stderr)
        return 2

    nh = _NvmlHandle(args.index)
    try:
        gpu_uuid = nh.uuid()
        if args.uuid and gpu_uuid != args.uuid:
            print(json.dumps({"skipped": True, "reason": "uuid_mismatch", "expected": args.uuid, "found": gpu_uuid}))
            return 0

        if args.reset:
            subprocess.check_call(["nvidia-smi", "-i", str(args.index), "-rgc"], stdout=subprocess.DEVNULL)
            for ps in (0, 1, 2):
                rc_g = nh.set_offset(NVML_CLOCK_GRAPHICS, ps, 0)
                rc_m = nh.set_offset(NVML_CLOCK_MEM, ps, 0)
                if rc_g != 0 or rc_m != 0:
                    raise RuntimeError(f"reset failed on P{ps}: gpc_rc={rc_g} mem_rc={rc_m}")
            subprocess.check_call(["nvidia-smi", "-i", str(args.index), "-pl", str(args.power_limit)], stdout=subprocess.DEVNULL)
        else:
            if args.power_limit > 0:
                subprocess.check_call(["nvidia-smi", "-i", str(args.index), "-pl", str(args.power_limit)], stdout=subprocess.DEVNULL)
            pstates = _parse_pstates(args.pstates)
            if args.gpc_offset is not None:
                if not (-500 <= args.gpc_offset <= 350):
                    raise ValueError(f"gpc_offset out of safe bounds: {args.gpc_offset}")
                for ps in pstates:
                    rc = nh.set_offset(NVML_CLOCK_GRAPHICS, ps, args.gpc_offset)
                    if rc != 0:
                        raise RuntimeError(f"nvmlDeviceSetClockOffsets(GRAPHICS, P{ps}, {args.gpc_offset}) rc={rc}")
            if args.mem_offset is not None:
                if not (-1000 <= args.mem_offset <= 4500):
                    raise ValueError(f"mem_offset out of safe bounds: {args.mem_offset}")
                for ps in pstates:
                    rc = nh.set_offset(NVML_CLOCK_MEM, ps, args.mem_offset)
                    if rc != 0:
                        raise RuntimeError(f"nvmlDeviceSetClockOffsets(MEM, P{ps}, {args.mem_offset}) rc={rc}")
            if args.max_gr_clock is not None:
                if args.max_gr_clock == 0:
                    subprocess.check_call(["nvidia-smi", "-i", str(args.index), "-rgc"], stdout=subprocess.DEVNULL)
                else:
                    if not (1500 <= args.max_gr_clock <= 3090):
                        raise ValueError(f"max_gr_clock out of safe bounds: {args.max_gr_clock}")
                    # NEVER pass -lmc (Landmine #1). Keep min at 180 MHz so idle drops to P8 ~15 W!
                    subprocess.check_call(
                        ["nvidia-smi", "-i", str(args.index), "-lgc", f"180,{args.max_gr_clock}"],
                        stdout=subprocess.DEVNULL,
                    )

        info: dict[str, Any] = _query_nvsmi(args.index)
        info["offsets"] = {
            "P0_gpc": nh.get_offset(NVML_CLOCK_GRAPHICS, 0),
            "P0_mem": nh.get_offset(NVML_CLOCK_MEM, 0),
            "P1_gpc": nh.get_offset(NVML_CLOCK_GRAPHICS, 1),
            "P1_mem": nh.get_offset(NVML_CLOCK_MEM, 1),
            "P2_gpc": nh.get_offset(NVML_CLOCK_GRAPHICS, 2),
            "P2_mem": nh.get_offset(NVML_CLOCK_MEM, 2),
        }
        print(json.dumps(info, indent=2))
        return 0
    finally:
        nh.close()


if __name__ == "__main__":
    raise SystemExit(main())
