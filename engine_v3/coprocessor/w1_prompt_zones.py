"""W1 — Stability-sorted 3-Zone Prompt Builder with tail git diff (95-99% prefix hits)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import blake3

_SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".mypy_cache", "dist", "build", "target", ".next", ".build_zlcpp", "results",
}
_SKIP_EXTS = {
    ".bin", ".pt", ".pth", ".safetensors", ".gguf", ".zlbin", ".so", ".o", ".a",
    ".pyc", ".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".pdf", ".zip", ".gz",
}


def _git(repo: Path, args: list[str], timeout_s: float = 10.0) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
        )
    except Exception:
        return ""


@dataclass(frozen=True)
class Zone2Snapshot:
    repo_root: str
    head_sha: str
    branch: str
    files: tuple[str, ...]
    content: str
    blake3_hex: str
    char_count: int


class ThreeZonePromptBuilder:
    """Separates immutable system/tools (Zone 1), cold-to-hot repo (Zone 2), and volatile tail (Zone 3)."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        system_prompt: str = "",
        tools: list[dict] | None = None,
        max_zone2_chars: int = 240_000,
        max_file_chars: int = 40_000,
        diff_rebuild_tokens: int = 16_384,
        include_exts: Iterable[str] | None = None,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.system_prompt = system_prompt
        self.canonical_tools_json = json.dumps(tools or [], sort_keys=True, separators=(",", ":"))
        self.max_zone2_chars = int(max_zone2_chars)
        self.max_file_chars = int(max_file_chars)
        self.diff_rebuild_tokens = int(diff_rebuild_tokens)
        self.include_exts = set(include_exts) if include_exts is not None else None
        self._snapshot: Zone2Snapshot | None = None

    def _file_edit_frequencies(self) -> dict[str, int]:
        log_out = _git(self.repo_root, ["log", "-n", "200", "--name-only", "--pretty=format:"])
        freq: dict[str, int] = {}
        for line in log_out.splitlines():
            rel = line.strip()
            if rel:
                freq[rel] = freq.get(rel, 0) + 1
        return freq

    def _iter_candidate_files(self) -> list[str]:
        tracked = _git(self.repo_root, ["ls-files"])
        rels = [ln.strip() for ln in tracked.splitlines() if ln.strip()]
        if not rels:
            for p in self.repo_root.rglob("*"):
                if not p.is_file():
                    continue
                if any(part in _SKIP_DIRS for part in p.parts):
                    continue
                rels.append(str(p.relative_to(self.repo_root)))
        out: list[str] = []
        for rel in rels:
            p = Path(rel)
            if any(part in _SKIP_DIRS for part in p.parts):
                continue
            if p.suffix.lower() in _SKIP_EXTS:
                continue
            if self.include_exts is not None and p.suffix.lower() not in self.include_exts:
                continue
            full = self.repo_root / p
            if not full.is_file():
                continue
            out.append(rel)
        return out

    def build_zone1(self) -> str:
        """Zone 1: strictly immutable system prompt + canonical sorted tool schemas."""
        if self.canonical_tools_json == "[]":
            return self.system_prompt
        return f"{self.system_prompt}\n\n[CANONICAL_TOOLS]\n{self.canonical_tools_json}"

    def build_zone2_snapshot(self, force: bool = False) -> Zone2Snapshot:
        """Zone 2: cold-to-hot stability-sorted repo snapshot (coldest files first, hottest last)."""
        if self._snapshot is not None and not force:
            return self._snapshot
        head_sha = _git(self.repo_root, ["rev-parse", "HEAD"]).strip() or "NO_HEAD"
        branch = _git(self.repo_root, ["rev-parse", "--abbrev-ref", "HEAD"]).strip() or "detached"
        freq = self._file_edit_frequencies()
        rels = self._iter_candidate_files()

        def _sort_key(rel: str) -> tuple[int, float, str]:
            f = freq.get(rel, 0)
            try:
                mt = (self.repo_root / rel).stat().st_mtime
            except OSError:
                mt = 0.0
            # Coldest first: lowest edit frequency, oldest mtime, deterministic lexicographic tie-break.
            return (f, mt, rel)

        rels.sort(key=_sort_key)
        parts: list[str] = [f"=== REPO_SNAPSHOT head={head_sha} branch={branch} ===\n"]
        kept: list[str] = []
        used = len(parts[0])
        for rel in rels:
            full = self.repo_root / rel
            try:
                raw = full.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if len(raw) > self.max_file_chars:
                continue
            block = f"--- FILE: {rel} (freq={freq.get(rel, 0)}) ---\n{raw}\n"
            if used + len(block) > self.max_zone2_chars:
                continue
            parts.append(block)
            kept.append(rel)
            used += len(block)
        content = "".join(parts)
        digest = blake3.blake3(content.encode("utf-8")).hexdigest()
        self._snapshot = Zone2Snapshot(
            repo_root=str(self.repo_root),
            head_sha=head_sha,
            branch=branch,
            files=tuple(kept),
            content=content,
            blake3_hex=digest,
            char_count=len(content),
        )
        return self._snapshot

    def build_zone3_tail(
        self,
        user_prompt: str,
        *,
        snapshot: Zone2Snapshot | None = None,
        extra_diff: str | None = None,
        timestamp_utc: str | None = None,
    ) -> str:
        """Zone 3: volatile tail (HEAD, branch, timestamp, live git diff, user request)."""
        snap = snapshot or self.build_zone2_snapshot()
        cur_head = _git(self.repo_root, ["rev-parse", "HEAD"]).strip() or snap.head_sha
        cur_branch = _git(self.repo_root, ["rev-parse", "--abbrev-ref", "HEAD"]).strip() or snap.branch
        ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        diff_txt = extra_diff if extra_diff is not None else (
            _git(self.repo_root, ["diff", snap.head_sha]) if snap.head_sha != "NO_HEAD" else ""
        )
        tail = [
            f"=== VOLATILE_TAIL head={cur_head} branch={cur_branch} ts={ts} ===",
        ]
        if diff_txt.strip():
            tail.append(f"```diff\n{diff_txt}\n```")
        tail.append(f"=== TASK ===\n{user_prompt}")
        return "\n".join(tail)

    def needs_zone2_rebuild(self, diff_tokens: int) -> bool:
        return int(diff_tokens) >= self.diff_rebuild_tokens

    def build_messages(
        self,
        user_prompt: str,
        *,
        extra_diff: str | None = None,
        timestamp_utc: str | None = None,
        force_rebuild_zone2: bool = False,
    ) -> tuple[list[dict[str, str]], Zone2Snapshot]:
        snap = self.build_zone2_snapshot(force=force_rebuild_zone2)
        z1 = self.build_zone1()
        z3 = self.build_zone3_tail(user_prompt, snapshot=snap, extra_diff=extra_diff, timestamp_utc=timestamp_utc)
        msgs: list[dict[str, str]] = []
        if z1:
            msgs.append({"role": "system", "content": z1})
        msgs.append({"role": "user", "content": snap.content + "\n" + z3})
        return msgs, snap
