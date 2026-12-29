"""W2 — Idle-only git post-commit / post-checkout Tier-3 pre-prefill warmup."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import httpx

from engine_v3.coprocessor.w1_prompt_zones import ThreeZonePromptBuilder


def _resolve_api_key(explicit: str | None = None) -> str:
    if explicit:
        return explicit.strip()
    env_k = os.environ.get("ZEROLATTICE_API_KEY", "").strip()
    if env_k:
        return env_k
    env_p = Path("/etc/zerolattice/engine.env")
    if env_p.is_file():
        for line in env_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("ZEROLATTICE_API_KEYS=") or line.startswith("ZEROLATTICE_API_KEY="):
                raw = line.split("=", 1)[1].strip().strip('"').strip("'")
                return raw.split(",")[0].strip()
    return ""


def run_idle_warmup(
    repo_root: str | Path,
    *,
    server_url: str = "http://127.0.0.1:8000",
    api_key: str | None = None,
    project_id: str = "warmup",
    system_prompt: str = "You are a coding assistant.",
    max_zone2_chars: int = 240_000,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Send max_tokens=1 low-priority Tier-3 checkpoint warmup strictly when engine is idle."""
    url = server_url.rstrip("/")
    key = _resolve_api_key(api_key)
    headers: dict[str, str] = {
        "X-Priority": "low",
        "X-Tier3-Checkpoint": "1",
        "X-Project-Id": project_id,
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"

    with httpx.Client(timeout=timeout_s) as cli:
        h = cli.get(f"{url}/health").json()
        if not h.get("ready"):
            return {"status": "skipped_not_ready", "health_stage": h.get("stage")}
        busy = int(h.get("active_requests", 0)) + int(h.get("pending_requests", 0)) + int(h.get("swapped_requests", 0))
        if busy > 0:
            return {"status": "skipped_busy", "busy": busy}

        builder = ThreeZonePromptBuilder(
            repo_root,
            system_prompt=system_prompt,
            max_zone2_chars=max_zone2_chars,
        )
        snap = builder.build_zone2_snapshot(force=True)
        msgs = []
        z1 = builder.build_zone1()
        if z1:
            msgs.append({"role": "system", "content": z1})
        msgs.append({"role": "user", "content": snap.content + "\n=== WARMUP ===\nOK"})

        r = cli.post(
            f"{url}/v1/chat/completions",
            headers=headers,
            json={
                "messages": msgs,
                "reasoning_effort": "low",
                "max_tokens": 1,
                "grace_tokens": 0,
                "temperature": 0.0,
            },
        )
        r.raise_for_status()
        d = r.json()
        return {
            "status": "warmed",
            "head_sha": snap.head_sha,
            "zone2_chars": snap.char_count,
            "zone2_files": len(snap.files),
            "zone2_blake3": snap.blake3_hex,
            "usage": d.get("usage", {}),
            "timings": d.get("timings", {}),
        }


def install_git_hooks(
    repo_path: str | Path,
    *,
    python_bin: str = "python3",
    lab_root: str = ".",
    server_url: str = "http://127.0.0.1:8000",
) -> list[str]:
    """Install non-blocking background post-commit and post-checkout idle warmup hooks."""
    repo = Path(repo_path).resolve()
    hooks_dir = repo / ".git" / "hooks"
    if not hooks_dir.is_dir():
        raise FileNotFoundError(f"Not a git repo hooks dir: {hooks_dir}")
    script = (
        "#!/usr/bin/env bash\n"
        "# ZeroLattice W2 idle Tier-3 pre-prefill warmup hook (non-blocking)\n"
        f'REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"\n'
        f'PYTHONPATH="{lab_root}" nohup "{python_bin}" -m engine_v3.coprocessor.w2_idle_warmup '
        f'--repo "$REPO_ROOT" --url "{server_url}" >/tmp/zerolattice_w2_warmup.log 2>&1 </dev/null &\n'
        "exit 0\n"
    )
    installed: list[str] = []
    for name in ("post-commit", "post-checkout"):
        hp = hooks_dir / name
        hp.write_text(script, encoding="utf-8")
        hp.chmod(hp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        installed.append(str(hp))
    return installed


def main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="W2 idle Tier-3 warmup")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--project-id", default="warmup")
    ap.add_argument("--max-zone2-chars", type=int, default=240_000)
    args = ap.parse_args()
    res = run_idle_warmup(args.repo, server_url=args.url, project_id=args.project_id, max_zone2_chars=args.max_zone2_chars)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
