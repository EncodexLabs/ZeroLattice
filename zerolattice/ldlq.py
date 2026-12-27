"""ZeroLattice Trap #31 LDLQ Module — w1-only 8-col Block-LDLQ + w2 3-gain RTN.

On Mistral 5 Nano, `w1` (in_f=768 shared dense latent) benefits strongly from 8-column
Block-LDLQ Hessian error diffusion, whereas `w2` (in_f=4096 post-clamped_relu2 sparse hidden
across 512 disjoint experts) is poisoned by a cross-expert pooled 4096x4096 Hessian.
Keeping w1 = ldlq_8col and switching w2 = rtn_3gain cuts per-block lastKL by -0.18 to -0.20.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

STRATEGY = {
    "w1_quant": "ldlq_8col",
    "w2_quant": "rtn_3gain",
    "block_cols": 8,
    "w2_gains": (0.95, 1.05, 1.15),
    "reason": "Eliminates cross-expert pooled-Hessian poisoning on sparse clamped_relu2(16.0) w2 (Trap #31).",
}


def block_ldlq_update(
    weight: np.ndarray,
    hessian: np.ndarray,
    quant_fn: Callable[[np.ndarray], np.ndarray],
    *,
    block_cols: int = 8,
    damp: float = 1e-4,
) -> np.ndarray:
    """CPU reference 8-column Block-LDLQ error diffusion (for w1 / dense projections).

    Minimizes tr((W - Q) H (W - Q)^T) by quantizing right-to-left (or blockwise) with
    Cholesky-factored Hessian damping. Returns dequantized matrix with shape `(out_f, in_f)`.
    """
    w = np.asarray(weight, dtype=np.float64).copy()
    h = np.asarray(hessian, dtype=np.float64).copy()
    if w.ndim != 2 or h.ndim != 2 or h.shape != (w.shape[1], w.shape[1]):
        raise ValueError(f"Expected weight (out_f, in_f) and hessian (in_f, in_f), got {w.shape} and {h.shape}.")
    in_f = w.shape[1]
    diag_mean = float(np.mean(np.diag(h)))
    h[np.diag_indices(in_f)] += max(damp * diag_mean, 1e-8)
    h_inv = np.linalg.inv(h)

    q_out = np.empty_like(w)
    bs = max(1, int(block_cols))
    for col in range(0, in_f, bs):
        end = min(in_f, col + bs)
        blk = w[:, col:end]
        q_blk = np.asarray(quant_fn(blk.astype(np.float32)), dtype=np.float64)
        q_out[:, col:end] = q_blk
        err = blk - q_blk
        if end < in_f:
            # Exact GPTQ / Block-LDLQ Schur-complement update:
            # W_R <- W_R - (W_B - Q_B) @ (H_inv_BB)^(-1) @ H_inv_BR
            # H_inv_RR <- (H_RR)^(-1) = H_inv_RR - H_inv_RB @ (H_inv_BB)^(-1) @ H_inv_BR
            k = np.linalg.solve(h_inv[col:end, col:end], h_inv[col:end, end:])
            w[:, end:] -= err @ k
            h_inv[end:, end:] -= h_inv[end:, col:end] @ k
    return q_out.astype(np.float32)


def rtn_3gain_quantize(
    weight: np.ndarray,
    quant_fn: Callable[[np.ndarray], np.ndarray],
    gains: tuple[float, ...] = (0.95, 1.05, 1.15),
) -> tuple[np.ndarray, float]:
    """Select the gain in `gains` that minimizes Frobenius MSE for sparse `w2` (Trap #31 fix)."""
    w = np.asarray(weight, dtype=np.float32)
    best_q = w
    best_mse = float("inf")
    best_gain = 1.0
    for g in gains:
        gf = float(g)
        q = np.asarray(quant_fn(w * gf), dtype=np.float32) / max(gf, 1e-12)
        mse = float(np.mean((w - q) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_q = q
            best_gain = gf
    return best_q, best_gain
