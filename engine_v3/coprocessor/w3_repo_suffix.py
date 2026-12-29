"""W3 — Repository-wide suffix store ingestion helper (feeds POST /v1/suffix/ingest)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from engine_v3.coprocessor.w1_prompt_zones import ThreeZonePromptBuilder


def ingest_repo_suffix(
    repo_root: str | Path,
    *,
    codec: Any,
    server_url: str = "http://127.0.0.1:8001",
    max_zone2_chars: int = 500_000,
    chunk_tokens: int = 65536,
) -> dict[str, Any]:
    """Tokenize cold-to-hot repo files and push raw token IDs into C++20 RepoSuffixStore."""
    builder = ThreeZonePromptBuilder(repo_root, max_zone2_chars=max_zone2_chars)
    snap = builder.build_zone2_snapshot(force=True)
    toks = codec.tok.encode(snap.content) if hasattr(codec, "tok") else codec.encode_raw(snap.content)
    url = server_url.rstrip("/")
    ingested = 0
    with httpx.Client(timeout=30.0) as cli:
        for i in range(0, len(toks), chunk_tokens):
            chunk = [int(x) for x in toks[i : i + chunk_tokens]]
            r = cli.post(f"{url}/v1/suffix/ingest", json={"token_ids": chunk})
            r.raise_for_status()
            ingested += len(chunk)
    return {"files": len(snap.files), "tokens_ingested": ingested, "chars": snap.char_count}
