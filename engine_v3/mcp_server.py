"""Thin MCP Server (mcp 2.x MCPServer) for local ZeroLattice v2 inference."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

DEFAULT_URL = os.environ.get("ZEROLATTICE_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_KEY = os.environ.get("ZEROLATTICE_API_KEY", "")
DEFAULT_PROJECT = os.environ.get("ZEROLATTICE_PROJECT_ID", "default")

mcp = MCPServer("zerolattice-mistral5-nano")


def _headers(project_id: str | None = None) -> dict[str, str]:
    key = os.environ.get("ZEROLATTICE_API_KEY", DEFAULT_KEY)
    hdr = {"X-Project-Id": (project_id or DEFAULT_PROJECT)}
    if key:
        hdr["Authorization"] = f"Bearer {key}"
    return hdr


def _url(path: str) -> str:
    base = os.environ.get("ZEROLATTICE_SERVER_URL", DEFAULT_URL).rstrip("/")
    return f"{base}{path}"


@mcp.tool()
def nano5_health() -> str:
    """Return live health, GPU temperature/power/VRAM, and paged KV headroom from the RTX 5090 server."""
    with httpx.Client(timeout=10.0) as cli:
        r = cli.get(_url("/health"))
        r.raise_for_status()
        return r.text


@mcp.tool()
def nano5_metrics() -> str:
    """Return Prometheus metrics (tokens, TTFT, cache hits, thermal/power) from the RTX 5090 server."""
    with httpx.Client(timeout=10.0) as cli:
        r = cli.get(_url("/metrics"), headers=_headers())
        r.raise_for_status()
        return r.text


@mcp.tool()
def nano5_chat(
    prompt: str,
    system_prompt: str = "You are a concise expert systems engineer.",
    reasoning_effort: str = "low",
    max_tokens: int = 1024,
    temperature: float = 0.0,
    project_id: str = "default",
) -> str:
    """Run a single-turn chat completion on Mistral 5 Nano (95.2B, $0/token on RTX 5090)."""
    payload: dict[str, Any] = {
        "model": "mistral-5-nano-95b-zerolattice",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "reasoning_effort": reasoning_effort,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    with httpx.Client(timeout=300.0) as cli:
        r = cli.post(_url("/v1/chat/completions"), headers=_headers(project_id), json=payload)
        r.raise_for_status()
        return r.text


@mcp.tool()
def nano5_chat_messages(
    messages_json: str,
    tools_json: str = "",
    reasoning_effort: str = "high",
    max_tokens: int = 1024,
    project_id: str = "default",
) -> str:
    """Run a multi-turn (optionally tool-calling) chat completion from JSON messages."""
    msgs = json.loads(messages_json)
    payload: dict[str, Any] = {
        "model": "mistral-5-nano-95b-zerolattice",
        "messages": msgs,
        "reasoning_effort": reasoning_effort,
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if tools_json.strip():
        payload["tools"] = json.loads(tools_json)
    with httpx.Client(timeout=300.0) as cli:
        r = cli.post(_url("/v1/chat/completions"), headers=_headers(project_id), json=payload)
        r.raise_for_status()
        return r.text


def main() -> int:
    mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
