"""W6 — Unprivileged Bubblewrap + tmpfs OverlayFS 4-Slot Parallel Sandbox Pool (CCD1)."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_TMPFS_ROOT = Path("/mnt/zl-sandbox-tmpfs")
CCD1_CORES: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31)
SLOT_CORE_GROUPS: tuple[tuple[int, ...], ...] = (
    (8, 9, 24, 25),
    (10, 11, 26, 27),
    (12, 13, 28, 29),
    (14, 15, 30, 31),
)


@dataclass
class SandboxResult:
    slot_id: int
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float
    timed_out: bool
    used_overlay: bool
    tmpfs_used_bytes: int
    tmpfs_total_bytes: int


def _chmod_tree_writable(root: Path) -> None:
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        for name in dirnames:
            try:
                os.chmod(os.path.join(dirpath, name), 0o700)
            except OSError:
                pass
        for name in filenames:
            try:
                os.chmod(os.path.join(dirpath, name), 0o600)
            except OSError:
                pass


def _clear_dir_contents(path: Path) -> None:
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        return
    with os.scandir(path) as it:
        for entry in it:
            p = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    try:
                        shutil.rmtree(p)
                    except PermissionError:
                        _chmod_tree_writable(p)
                        shutil.rmtree(p)
                else:
                    p.unlink(missing_ok=True)
            except FileNotFoundError:
                pass


class SandboxPool:
    """4 reusable OverlayFS + bubblewrap (--unshare-net) slots pinned to CCD1."""

    def __init__(
        self,
        root: str | Path = DEFAULT_TMPFS_ROOT,
        *,
        num_slots: int = 4,
        use_overlay: bool = True,
    ) -> None:
        self.root = Path(root)
        self.num_slots = int(num_slots)
        self.use_overlay = bool(use_overlay)
        self.root.mkdir(parents=True, exist_ok=True)
        self._slots: list[Path] = []
        for i in range(self.num_slots):
            sd = self.root / f"slot_{i}"
            (sd / "upper").mkdir(parents=True, exist_ok=True)
            (sd / "work").mkdir(parents=True, exist_ok=True)
            (sd / "copy").mkdir(parents=True, exist_ok=True)
            self._slots.append(sd)

    def tmpfs_usage_bytes(self) -> tuple[int, int]:
        st = os.statvfs(self.root)
        total = int(st.f_blocks * st.f_frsize)
        avail = int(st.f_bavail * st.f_frsize)
        return max(0, total - avail), total

    def reset_slot(self, slot_id: int) -> float:
        t0 = time.perf_counter_ns()
        sd = self._slots[slot_id]
        _clear_dir_contents(sd / "upper")
        _clear_dir_contents(sd / "work")
        _clear_dir_contents(sd / "copy")
        return (time.perf_counter_ns() - t0) / 1e6

    def slot_upper_dir(self, slot_id: int) -> Path:
        return self._slots[slot_id] / "upper"

    def _build_bwrap_cmd(
        self,
        slot_id: int,
        lower_dir: Path,
        cmd: Sequence[str],
        *,
        chdir: str = "/tmp/workspace",
        env: dict[str, str] | None = None,
    ) -> list[str]:
        sd = self._slots[slot_id]
        args = [
            "bwrap",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--dir", "/tmp/workspace",
            "--unshare-net",
            "--die-with-parent",
        ]
        if self.use_overlay:
            args += [
                "--overlay-src", str(lower_dir),
                "--overlay", str(sd / "upper"), str(sd / "work"), "/tmp/workspace",
            ]
        else:
            copy_dir = sd / "copy"
            _clear_dir_contents(copy_dir)
            shutil.copytree(lower_dir, copy_dir, symlinks=True, dirs_exist_ok=True)
            args += ["--bind", str(copy_dir), "/tmp/workspace"]
        args += ["--chdir", chdir, "--setenv", "HOME", "/tmp", "--setenv", "TMPDIR", "/tmp"]
        if env:
            for k, v in env.items():
                args += ["--setenv", str(k), str(v)]
        args += ["--", *map(str, cmd)]
        return args

    def run_in_slot(
        self,
        slot_id: int,
        lower_dir: str | Path,
        cmd: Sequence[str],
        *,
        timeout_s: float = 30.0,
        env: dict[str, str] | None = None,
        reset_before: bool = False,
        chdir: str = "/tmp/workspace",
    ) -> SandboxResult:
        if reset_before:
            self.reset_slot(slot_id)
        lower = Path(lower_dir).resolve()
        bwrap_cmd = self._build_bwrap_cmd(slot_id, lower, cmd, chdir=chdir, env=env)
        cores = set(SLOT_CORE_GROUPS[slot_id % len(SLOT_CORE_GROUPS)])

        def _pin() -> None:
            if hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, cores)
                except OSError:
                    pass

        t0 = time.perf_counter_ns()
        timed_out = False
        try:
            proc = subprocess.run(
                bwrap_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_pin,
                check=False,
            )
            rc = proc.returncode
            out = proc.stdout
            err = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -9
            out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        used, total = self.tmpfs_usage_bytes()
        return SandboxResult(
            slot_id=slot_id,
            returncode=rc,
            stdout=out,
            stderr=err,
            elapsed_ms=elapsed_ms,
            timed_out=timed_out,
            used_overlay=self.use_overlay,
            tmpfs_used_bytes=used,
            tmpfs_total_bytes=total,
        )

    def run_parallel_4(
        self,
        lower_dir: str | Path,
        cmds: Sequence[Sequence[str]],
        *,
        timeout_s: float = 30.0,
        env: dict[str, str] | None = None,
    ) -> list[SandboxResult]:
        if len(cmds) > self.num_slots:
            raise ValueError(f"Expected <= {self.num_slots} commands, got {len(cmds)}")
        for i in range(len(cmds)):
            self.reset_slot(i)
        with ThreadPoolExecutor(max_workers=len(cmds)) as ex:
            futs = [
                ex.submit(self.run_in_slot, i, lower_dir, c, timeout_s=timeout_s, env=env, reset_before=False)
                for i, c in enumerate(cmds)
            ]
            return [f.result() for f in futs]

    def close(self) -> None:
        for i in range(self.num_slots):
            self.reset_slot(i)
