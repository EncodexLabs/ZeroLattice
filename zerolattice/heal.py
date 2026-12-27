"""Domain-balanced multiplicative log-space H4 micro-healing specification."""

from __future__ import annotations

import math


def multiplicative_scale(init_scale: float, log_delta: float, clamp_abs: float = 0.5) -> float:
    """Multiplicative log-space parameterization: gs0 * exp(clamp(delta, -0.5, +0.5))."""
    d = max(-clamp_abs, min(clamp_abs, float(log_delta)))
    return float(init_scale) * math.exp(d)
