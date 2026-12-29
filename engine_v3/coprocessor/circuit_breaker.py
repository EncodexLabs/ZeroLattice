"""M09 Group 1 — Sub-Agent Circuit Breaker (<=8 tool turns or 2 identical consecutive failures).

Stops base-Nano CLI loops early, escalates cleanly to the Frontier Orchestrator,
and emits a compact failure trace suitable for downstream DPO/RLHF training.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any


_WS_RE = re.compile(r"\s+")
_NUM_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+|\b\d{4,}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\S*\b")


def normalize_failure_signature(output: str) -> str:
    """Normalize volatile timestamps/addresses/whitespace before hashing a failure output."""
    cleaned = _NUM_ADDR_RE.sub("<TS_OR_ADDR>", output.strip())
    cleaned = _WS_RE.sub(" ", cleaned)
    return hashlib.blake2b(cleaned.encode("utf-8", errors="replace"), digest_size=16).hexdigest()


@dataclass
class CircuitDecision:
    action: str  # "continue" | "escalate_to_frontier"
    reason: str
    turn: int
    consecutive_identical_failures: int
    dpo_failure_trace: dict[str, Any] | None = None


@dataclass
class SubAgentCircuitBreaker:
    max_tool_turns: int = 8
    max_identical_failures: int = 2
    _turns: int = 0
    _last_fail_sig: str | None = None
    _consec_same_fail: int = 0
    _history: list[dict[str, Any]] = field(default_factory=list)

    def reset(self) -> None:
        self._turns = 0
        self._last_fail_sig = None
        self._consec_same_fail = 0
        self._history.clear()

    def record_tool_turn(
        self,
        tool_name: str,
        args: Any,
        *,
        exit_code: int = 0,
        output: str = "",
        prompt_summary: str = "",
    ) -> CircuitDecision:
        self._turns += 1
        failed = exit_code != 0
        sig = normalize_failure_signature(output) if failed else None
        if failed:
            if sig == self._last_fail_sig:
                self._consec_same_fail += 1
            else:
                self._last_fail_sig = sig
                self._consec_same_fail = 1
        else:
            self._last_fail_sig = None
            self._consec_same_fail = 0

        self._history.append({
            "turn": self._turns,
            "tool": tool_name,
            "args": str(args)[:400],
            "exit_code": exit_code,
            "output_tail": output[-600:],
            "fail_sig": sig,
        })

        if self._consec_same_fail >= self.max_identical_failures:
            return CircuitDecision(
                action="escalate_to_frontier",
                reason=f"identical_failure_x{self._consec_same_fail}",
                turn=self._turns,
                consecutive_identical_failures=self._consec_same_fail,
                dpo_failure_trace={
                    "prompt_summary": prompt_summary,
                    "reason": "identical_failure",
                    "turns": list(self._history),
                    "last_fail_sig": sig,
                },
            )
        if self._turns > self.max_tool_turns:
            return CircuitDecision(
                action="escalate_to_frontier",
                reason=f"max_tool_turns_exceeded_{self.max_tool_turns}",
                turn=self._turns,
                consecutive_identical_failures=self._consec_same_fail,
                dpo_failure_trace={
                    "prompt_summary": prompt_summary,
                    "reason": "max_tool_turns",
                    "turns": list(self._history),
                },
            )
        return CircuitDecision(
            action="continue",
            reason="ok",
            turn=self._turns,
            consecutive_identical_failures=self._consec_same_fail,
        )
