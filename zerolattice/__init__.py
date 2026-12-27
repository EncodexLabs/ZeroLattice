"""Encodex ZeroLattice — Sub-2.2-bit pure-VRAM single-GPU inference for hybrid MoE models.

IMPORTANT (Blackwell / Docker safety safeguard #2):
We configure a writable fallback TRITON_CACHE_DIR *before* any Triton import so read-only
home directories or container builds never fail JIT compilation.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

__version__ = "0.1.0"


def _ensure_writable_triton_cache() -> None:
    if os.environ.get("TRITON_CACHE_DIR"):
        return
    home = Path.home()
    default_dir = home / ".triton" / "cache"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        probe = default_dir / ".zl_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except Exception:
        fallback = Path(tempfile.gettempdir()) / "zerolattice_triton_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TRITON_CACHE_DIR", str(fallback))


_ensure_writable_triton_cache()

# Default allocator hygiene for Windows WDDM & long-context 128k KV caches
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
