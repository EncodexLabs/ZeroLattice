"""Data-free 0-locked 2 KB L1-resident GaussVQ8Z_256 codebook & RHT utilities."""

from __future__ import annotations

import numpy as np

VQ_SEED = 202605


def build_gaussvq8z_256_i8(n_samples: int = 65536, n_iters: int = 25, seed: int = VQ_SEED) -> tuple[np.ndarray, float]:
    """Build exact 256x8 int8 unsigned-magnitude codebook (slot 0 locked at 0^8, 2,048 B L1!)."""
    rng = np.random.default_rng(seed + 256)
    train = np.abs(rng.standard_normal((n_samples, 8)).astype(np.float64))
    centers = np.zeros((256, 8), dtype=np.float64)
    centers[1:] = train[rng.choice(n_samples, 255, replace=False)]
    for _ in range(n_iters):
        cn2 = (centers * centers).sum(axis=1)
        idx = np.empty((n_samples,), dtype=np.int32)
        for s in range(0, n_samples, 16384):
            e = min(n_samples, s + 16384)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                idx[s:e] = np.argmax(train[s:e] @ centers.T - 0.5 * cn2[None, :], axis=1)
        for j in range(1, 256):
            m = idx == j
            if np.any(m):
                centers[j] = train[m].mean(axis=0)
    c_max = float(centers.max())
    c_i8 = np.rint(centers / c_max * 127.0).clip(0, 127).astype(np.int8)
    c_i8[0, :] = 0  # Exact origin deadzone locked!
    return c_i8, float(c_max / 127.0)


def quantize_and_dequant_cpu(w_blk: np.ndarray, cb_i8: np.ndarray, cb_sc: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU reference packer/unpacker for [N_blk, 128] float32 rotated weight blocks."""
    assert w_blk.ndim == 2 and w_blk.shape[1] == 128
    n_blk = w_blk.shape[0]
    cb_f32 = cb_i8.astype(np.float32) * float(cb_sc)
    cn2 = (cb_f32 * cb_f32).sum(axis=1)
    rms = np.sqrt(np.mean(w_blk * w_blk, axis=1, keepdims=True)).clip(min=1e-12)
    z = (w_blk / rms).reshape(-1, 8)
    neg_bits = (z < 0.0).astype(np.int32)
    shifts = np.arange(8, dtype=np.int32)
    neg_mask = (neg_bits << shifts).sum(axis=1)
    sgn = np.where(neg_bits == 1, -1.0, 1.0).astype(np.float32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scores = 2.0 * (np.abs(z) @ cb_f32.T) - cn2[None, :]
    abs_idx = np.argmax(scores, axis=1).astype(np.int32)
    codes = ((abs_idx & 0xFF) | ((neg_mask & 0xFF) << 8)).astype(np.uint16).reshape(n_blk, 16)
    q_unit = (cb_f32[abs_idx] * sgn).reshape(n_blk, 128)
    alpha = (w_blk * q_unit).sum(axis=1) / np.maximum((q_unit * q_unit).sum(axis=1), 1e-12)
    rec = q_unit * alpha[:, None]
    return rec.astype(np.float32), codes, alpha.astype(np.float32)
