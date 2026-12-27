"""ZeroLattice Trap #31 LDLQ Module — w1-only 8-col Block-LDLQ + w2 3-gain RTN.

On Mistral 5 Nano, `w1` (in_f=768 shared dense latent) benefits strongly from 8-column
Block-LDLQ Hessian error diffusion, whereas `w2` (in_f=4096 post-clamped_relu2 sparse hidden
across 512 disjoint experts) is poisoned by a cross-expert pooled 4096x4096 Hessian.
Keeping w1 = ldlq_8col and switching w2 = rtn_3gain cuts per-block lastKL by -0.18 to -0.20.
"""

from __future__ import annotations

STRATEGY = {
    "w1_quant": "ldlq_8col",
    "w2_quant": "rtn_3gain",
    "block_cols": 8,
    "w2_gains": (0.95, 1.05, 1.15),
    "reason": "Eliminates cross-expert pooled-Hessian poisoning on sparse clamped_relu2(16.0) w2 (Trap #31).",
}
