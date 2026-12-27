"""Verifiable zero-CPU/disk-offload checker for Encodex ZeroLattice."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def assert_zero_offload(model: Any) -> dict[str, Any]:
    cpu_params: list[str] = []
    cpu_bufs: list[str] = []
    cpu_packed: list[str] = []
    n_params = 0
    n_bufs = 0
    for name, p in model.named_parameters():
        n_params += 1
        if p.device.type != "cuda":
            cpu_params.append(name)
    for name, b in model.named_buffers():
        n_bufs += 1
        if b.device.type != "cuda":
            cpu_bufs.append(name)
    for name, mod in model.named_modules():
        for attr in ("w1_b", "w2_b", "cold_w1_b", "cold_w2_b"):
            pb = getattr(mod, attr, None)
            if pb is not None and pb.payload.device.type != "cuda":
                cpu_packed.append(f"{name}.{attr}")
    has_store = getattr(model, "store", None) is not None
    ok = (not cpu_params) and (not cpu_bufs) and (not cpu_packed) and (not has_store)
    res = {
        "zero_offload_ok": ok,
        "total_params": n_params,
        "total_bufs": n_bufs,
        "cpu_params": cpu_params,
        "cpu_bufs": cpu_bufs,
        "cpu_packed": cpu_packed,
        "has_open_disk_store": has_store,
    }
    if not ok:
        raise RuntimeError(f"Zero-offload audit FAILED: {res}")
    return res


def audit_safetensors_dir(model_dir: str | Path) -> dict[str, Any]:
    d = Path(model_dir)
    st_files = sorted(p.name for p in d.glob("*.safetensors"))
    bad_files = sorted(p.name for p in list(d.glob("*.pt")) + list(d.glob("*.pth")) + list(d.glob("*.bin")))
    idx_path = d / "model.safetensors.index.json"
    cfg_path = d / "config.json"
    idx_ok = False
    total_size = 0
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        total_size = int(idx.get("metadata", {}).get("total_size", 0))
        mapped = set(idx.get("weight_map", {}).values())
        idx_ok = mapped.issubset(set(st_files)) and len(mapped) > 0
    return {
        "dir": d.name,
        "num_safetensors_shards": len(st_files),
        "unsafe_pickle_files": bad_files,
        "index_valid": idx_ok,
        "total_size_bytes": total_size,
        "has_quantization_config": cfg_path.exists() and "quantization_config" in json.loads(cfg_path.read_text(encoding="utf-8")),
        "has_chat_template": (d / "chat_template.jinja").exists(),
        "valid_safetensors_only": len(st_files) > 0 and len(bad_files) == 0 and idx_ok,
    }
