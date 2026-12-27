"""Domain-balanced multiplicative log-space H4 micro-healing specification."""

from __future__ import annotations

import math

import numpy as np


def multiplicative_scale(init_scale: float, log_delta: float, clamp_abs: float = 0.5) -> float:
    """Multiplicative log-space parameterization: gs0 * exp(clamp(delta, -0.5, +0.5))."""
    d = max(-clamp_abs, min(clamp_abs, float(log_delta)))
    return float(init_scale) * math.exp(d)


def apply_log_scale_vector(
    init_scales: np.ndarray,
    log_deltas: np.ndarray,
    clamp_abs: float = 0.5,
) -> np.ndarray:
    """Vectorized multiplicative log-space scale update preventing additive AdamW blow-up (Trap #24)."""
    gs0 = np.asarray(init_scales, dtype=np.float32)
    d = np.clip(np.asarray(log_deltas, dtype=np.float32), -float(clamp_abs), float(clamp_abs))
    if gs0.shape != d.shape:
        raise ValueError(f"Shape mismatch: init_scales={gs0.shape} vs log_deltas={d.shape}")
    return (gs0 * np.exp(d)).astype(np.float32)
