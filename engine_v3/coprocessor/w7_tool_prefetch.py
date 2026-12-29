"""W7 — Speculative Read-Only Tool Prefetcher (CCD1, strict mtime/args commit gate)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import blake3 as _blake3  # type: ignore
except ImportError:
    _blake3 = None

READ_ONLY_TOOLS: frozenset[str] = frozenset({"read_file", "rg", "glob", "git_diff", "git_status"})
_PREFETCH_CORES: set[int] = {8, 9}
_THINK_PATH_RE = re.compile(
    r"(?:^|[\s`'\"(\[,])([A-Za-z0-9_./-]+\.(?:py|cpp|cu|h|hpp|md|yaml|yml|json|toml|rs|ts|js))(?:$|[\s`'\"\)\],:])"
)
_STREAM_READ_RE = re.compile(
    r'"(?:tool|name)"\s*:\s*"(read_file|rg|glob|git_diff|git_status)".*?"path"\s*:\s*"([^"]+)"',
    re.DOTALL,
)


def canonical_args_hash(args: dict[str, Any]) -> str:
    payload = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if _blake3 is not None:
        return _blake3.blake3(payload).hexdigest()
    return hashlib.sha256(payload).hexdigest()


@dataclass
class PrefetchEntry:
    tool: str
    args_hash: str
    target_path: str
    mtime_ns: int
    value: Any
    created_ns: int
    tier: str


class SpeculativeToolPrefetcher:
    """2-thread CCD1 read-only prefetcher with Tier-A JSON stream + Tier-B <think> prewarm."""

    def __init__(self, repo_root: str | Path, *, max_workers: int = 2, max_bytes_read: int = 512 * 1024) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.max_bytes_read = int(max_bytes_read)
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], PrefetchEntry] = {}
        self._pending: dict[tuple[str, str], Future[PrefetchEntry | None]] = {}
        self._stream_buf: str = ""
        self._seen_tier_a: set[tuple[str, str]] = set()
        self._seen_tier_b: set[str] = set()
        self.stats: dict[str, int] = {
            "submitted_a": 0,
            "submitted_b": 0,
            "hits": 0,
            "misses": 0,
            "stale_evicts": 0,
            "rejected_mutating": 0,
        }
        self._pool = ThreadPoolExecutor(max_workers=max_workers, initializer=self._pin_worker, thread_name_prefix="w7-pref")

    @staticmethod
    def _pin_worker() -> None:
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, _PREFETCH_CORES)
            except OSError:
                pass

    def _safe_resolve(self, raw_path: str | None) -> Path | None:
        if not raw_path:
            return None
        p = Path(raw_path)
        full = (p if p.is_absolute() else (self.repo_root / p)).resolve()
        try:
            full.relative_to(self.repo_root)
        except ValueError:
            return None
        return full

    def _target_mtime_ns(self, tool: str, args: dict[str, Any]) -> tuple[str, int]:
        if tool in ("read_file",):
            p = self._safe_resolve(str(args.get("path", "")))
            if p is None or not p.exists():
                return "", -1
            return str(p), p.stat().st_mtime_ns
        if tool in ("rg", "glob"):
            sub = args.get("path") or "."
            p = self._safe_resolve(str(sub))
            if p is None or not p.exists():
                return "", -1
            return str(p), p.stat().st_mtime_ns
        # git_diff / git_status track .git/index + HEAD + repo root mtime
        parts: list[int] = [self.repo_root.stat().st_mtime_ns]
        for rel in (".git/index", ".git/HEAD"):
            gp = self.repo_root / rel
            if gp.exists():
                parts.append(gp.stat().st_mtime_ns)
        return str(self.repo_root), max(parts)

    def _exec_readonly(self, tool: str, args: dict[str, Any], tier: str) -> PrefetchEntry | None:
        tpath, mtime = self._target_mtime_ns(tool, args)
        if mtime < 0:
            return None
        ah = canonical_args_hash(args)
        val: Any
        if tool == "read_file":
            p = Path(tpath)
            data = p.read_bytes()[: self.max_bytes_read]
            val = data.decode("utf-8", errors="replace")
        elif tool == "glob":
            pattern = str(args.get("pattern", "*"))
            base = Path(tpath)
            val = sorted(str(m.relative_to(self.repo_root)) for m in base.rglob(pattern) if m.is_file())[:500]
        elif tool == "rg":
            pattern = str(args.get("pattern", ""))
            if not pattern:
                return None
            proc = subprocess.run(
                ["rg", "--no-heading", "-n", "--max-count", "100", pattern, tpath],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            val = proc.stdout
        elif tool == "git_status":
            proc = subprocess.run(
                ["git", "-C", str(self.repo_root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            val = proc.stdout
        elif tool == "git_diff":
            proc = subprocess.run(
                ["git", "-C", str(self.repo_root), "diff", "--stat"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            val = proc.stdout
        else:
            return None

        # Re-verify mtime did not shift mid-read
        _, mtime_after = self._target_mtime_ns(tool, args)
        if mtime_after != mtime:
            return None
        entry = PrefetchEntry(
            tool=tool,
            args_hash=ah,
            target_path=tpath,
            mtime_ns=mtime,
            value=val,
            created_ns=time.monotonic_ns(),
            tier=tier,
        )
        with self._lock:
            self._cache[(tool, ah)] = entry
        return entry

    def submit(self, tool: str, args: dict[str, Any], *, tier: str = "A") -> Future[PrefetchEntry | None] | None:
        if tool not in READ_ONLY_TOOLS:
            with self._lock:
                self.stats["rejected_mutating"] += 1
            return None
        ah = canonical_args_hash(args)
        key = (tool, ah)
        with self._lock:
            if tier == "A":
                self.stats["submitted_a"] += 1
            else:
                self.stats["submitted_b"] += 1
            fut = self._pool.submit(self._exec_readonly, tool, dict(args), tier)
            self._pending[key] = fut
            return fut

    def feed_tool_call_delta(self, chunk: str) -> list[tuple[str, dict[str, Any]]]:
        """Tier A: detect read-only tool args mid-stream and eagerly submit."""
        self._stream_buf = (self._stream_buf + chunk)[-4096:]
        fired: list[tuple[str, dict[str, Any]]] = []
        for m in _STREAM_READ_RE.finditer(self._stream_buf):
            tool, raw_path = m.group(1), m.group(2)
            key = (tool, raw_path)
            if key in self._seen_tier_a:
                continue
            self._seen_tier_a.add(key)
            args = {"path": raw_path}
            if self.submit(tool, args, tier="A") is not None:
                fired.append((tool, args))
        return fired

    def feed_thinking_delta(self, think_text: str) -> list[str]:
        """Tier B: prewarm OS page cache for repo file paths mentioned inside <think>."""
        warmed: list[str] = []
        for m in _THINK_PATH_RE.finditer(think_text):
            rel = m.group(1)
            if rel in self._seen_tier_b:
                continue
            p = self._safe_resolve(rel)
            if p is None or not p.is_file():
                continue
            self._seen_tier_b.add(rel)
            self.submit("read_file", {"path": rel}, tier="B")
            warmed.append(rel)
        return warmed

    def get_if_fresh(self, tool: str, args: dict[str, Any], *, wait_s: float = 0.0) -> PrefetchEntry | None:
        """Strict commit gate: requires exact (tool, canonical_args_sha256, live mtime_ns)."""
        if tool not in READ_ONLY_TOOLS:
            with self._lock:
                self.stats["rejected_mutating"] += 1
            return None
        ah = canonical_args_hash(args)
        key = (tool, ah)
        fut: Future[PrefetchEntry | None] | None = None
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                fut = self._pending.get(key)
        if entry is None and fut is not None and wait_s > 0.0:
            try:
                entry = fut.result(timeout=wait_s)
            except Exception:
                entry = None
        if entry is None:
            with self._lock:
                self.stats["misses"] += 1
            return None
        tpath_now, mtime_now = self._target_mtime_ns(tool, args)
        if entry.args_hash != ah or entry.target_path != tpath_now or entry.mtime_ns != mtime_now:
            with self._lock:
                self._cache.pop(key, None)
                self.stats["stale_evicts"] += 1
            return None
        with self._lock:
            self.stats["hits"] += 1
        return entry

    def wait_all(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            futs = list(self._pending.values())
        for f in futs:
            try:
                f.result(timeout=timeout_s)
            except Exception:
                pass

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=False)
