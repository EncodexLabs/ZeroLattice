"""Shared transport and telemetry dataclasses for the ZeroLattice v2 FastAPI gateway."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any

DEFAULT_MODEL_ID = "mistral-5-nano-95b-zerolattice"


@dataclass
class TokenEvent:
    kind: str  # "token" | "done" | "error"
    token_id: int | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    ttft_ms: float | None = None
    cancelled: bool = False
    hit_max_tokens: bool = False
    thinking_truncated: bool = False
    loop_breaker: bool = False
    grace_used: int = 0
    error: str | None = None


@dataclass
class RequestHandle:
    request_id: str
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[TokenEvent]
    runtime: Any
    cancelled: bool = False

    def cancel(self) -> None:
        if not self.cancelled:
            self.cancelled = True
            self.runtime.cancel(self.request_id)


@dataclass
class EngineMetrics:
    requests_total: int = 0
    requests_completed: int = 0
    requests_cancelled: int = 0
    requests_failed: int = 0
    prompt_tokens_total: int = 0
    cached_tokens_total: int = 0
    output_tokens_total: int = 0
    prefill_ms_total: float = 0.0
    decode_ms_total: float = 0.0
    last_ttft_ms: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


def _export_cpp_runtime() -> Any:
    from engine_v3.server.cpp_runtime import CppEngineRuntime
    return CppEngineRuntime


__all__ = [
    "DEFAULT_MODEL_ID",
    "EngineMetrics",
    "RequestHandle",
    "TokenEvent",
    "CppEngineRuntime",
]


def __getattr__(name: str) -> Any:
    if name == "CppEngineRuntime":
        return _export_cpp_runtime()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
