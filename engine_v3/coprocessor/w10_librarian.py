"""W10 — Free Idle CCD1 Librarian Sidecar (CPU llama-cli, Qwen3-1.7B Q4_K_M, nice -n 19, 0% VRAM)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_LLAMA_CLI = Path(os.environ.get("LLAMA_CPU_CLI", "llama-cli"))
DEFAULT_GGUF = Path(os.environ.get("LIBRARIAN_GGUF", "models/Qwen3-1.7B-Q4_K_M.gguf"))
_TOK_SPEED_RE = re.compile(r"(?:Generation:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s|([0-9]+(?:\.[0-9]+)?)\s*tokens per second)", re.I)


def _clean_llama_cli_output(raw: str) -> str:
    """Strip llama-cli 1.2.x ASCII banner, echoed prompt, perf footer, and Exiting... lines."""
    txt = raw
    if "Bullets:\n-" in txt:
        txt = txt.split("Bullets:\n-", 1)[1]
    elif "Bullets:" in txt:
        txt = txt.split("Bullets:", 1)[1]
    for marker in ("\n[ Prompt:", "\nExiting..."):
        if marker in txt:
            txt = txt.split(marker, 1)[0]
    lines = [ln.rstrip() for ln in txt.splitlines() if ln.strip()]
    cleaned: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s == "-":
            continue
        cleaned.append(s if s.startswith("-") else f"- {s}")
    return "\n".join(cleaned).strip()


@dataclass
class FailureCluster:
    signature: str
    error_kind: str
    module: str
    count: int
    samples: list[dict[str, Any]]


def cluster_failed_traces(traces: list[dict[str, Any]]) -> list[FailureCluster]:
    """Group failed traces (incl. SubAgentCircuitBreaker dpo_failure_trace) by (error_kind, module)."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for t in traces:
        err = str(t.get("error_kind") or t.get("reason") or t.get("status") or "unknown").strip().lower()
        mod = str(t.get("module") or t.get("file") or t.get("signature") or "global").strip()
        buckets[(err, mod)].append(t)
    clusters = [
        FailureCluster(signature=f"{k}::{m}", error_kind=k, module=m, count=len(v), samples=v[:3])
        for (k, m), v in sorted(buckets.items(), key=lambda kv: -len(kv[1]))
    ]
    return clusters


class IdleLibrarian:
    """Runs CPU-only Qwen3-1.7B-Q4_K_M on CCD1 at nice 19 with 0% VRAM to emit HARD_FAILS briefs."""

    def __init__(
        self,
        llama_cli: str | Path = DEFAULT_LLAMA_CLI,
        model_path: str | Path = DEFAULT_GGUF,
        *,
        threads: int = 8,
    ) -> None:
        self.llama_cli = Path(llama_cli)
        self.model_path = Path(model_path)
        self.threads = int(threads)

    def summarize_clusters(
        self,
        traces: list[dict[str, Any]],
        *,
        out_md: str | Path,
        out_jsonl: str | Path,
        n_predict: int = 128,
        timeout_s: float = 90.0,
    ) -> dict[str, Any]:
        clusters = cluster_failed_traces(traces)
        digest_lines = [
            f"- {c.signature} (count={c.count}): {json.dumps(c.samples[0], ensure_ascii=False)[:220]}"
            for c in clusters[:6]
        ]
        prompt = (
            "/no_think\nSummarize these software test failure clusters into 3 short bullet rules for HARD_FAILS.md. "
            "Be concise, concrete, no preamble:\n" + "\n".join(digest_lines) + "\n\nBullets:\n-"
        )
        cmd = [
            "nice", "-n", "19",
            "taskset", "-c", "8-15,24-31",
            str(self.llama_cli),
            "-m", str(self.model_path),
            "-t", str(self.threads),
            "-c", "2048",
            "-ngl", "0",
            "-n", str(n_predict),
            "--temp", "0.2",
            "--no-display-prompt",
            "--no-warmup",
            "--simple-io",
            "-co", "off",
            "--perf",
            "-st",
            "-p", prompt,
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        t0 = time.perf_counter_ns()
        proc = subprocess.run(
            cmd,
            input="",
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        if proc.returncode != 0:
            # Fallback retry without -st in case llama-cli build uses different flag spelling
            cmd_fb = [a for a in cmd if a != "-st"]
            t0 = time.perf_counter_ns()
            proc = subprocess.run(
                cmd_fb,
                input="",
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                check=False,
            )
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        gen_text = _clean_llama_cli_output(proc.stdout)
        speeds = _TOK_SPEED_RE.findall(proc.stderr + "\n" + proc.stdout)
        eval_tok_s = float(speeds[-1][0] or speeds[-1][1]) if speeds else 0.0

        md_path = Path(out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_lines = [
            "# HARD_FAILS Brief (W10 CPU Librarian)",
            "",
            f"- Clusters analyzed: {len(clusters)} ({len(traces)} failed traces)",
            f"- Model: `{self.model_path.name}` (`-ngl 0 -t {self.threads} nice -n 19`)",
            f"- Decode speed: `{eval_tok_s:.2f} tok/s` (`{elapsed_ms:.1f} ms` wall)",
            "",
            "## Failure Clusters",
            *digest_lines,
            "",
            "## Curated Rules",
            gen_text if gen_text.startswith("-") else ("- " + gen_text if gen_text else "- (no output)"),
            "",
        ]
        md_path.write_text("\n".join(md_lines), encoding="utf-8")

        jl_path = Path(out_jsonl)
        jl_path.parent.mkdir(parents=True, exist_ok=True)
        with jl_path.open("a", encoding="utf-8") as f:
            for c in clusters:
                rec = {
                    "signature": c.signature,
                    "error_kind": c.error_kind,
                    "module": c.module,
                    "count": c.count,
                    "brief_excerpt": gen_text[:300],
                    "eval_tok_s": eval_tok_s,
                    "ts_unix": round(time.time(), 3),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return {
            "returncode": proc.returncode,
            "clusters": len(clusters),
            "traces": len(traces),
            "eval_tok_s": eval_tok_s,
            "elapsed_ms": round(elapsed_ms, 1),
            "output_len": len(gen_text),
            "out_md": str(md_path),
            "out_jsonl": str(jl_path),
        }
