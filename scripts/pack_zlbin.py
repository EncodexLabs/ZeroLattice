#!/usr/bin/env python3
"""Self-contained ZLBN v1 Packer & Format Verifier (Apache-2.0).

Matches the exact 80-byte binary header (`zl::ZLBinHeader`), 256-byte tensor alignment,
FNV-1a64 metadata checksum, and section layout (`base`, `shortlist`, `mtp`) consumed by
`zerolattice_cpp/src/zlbin_loader.cpp`.

Important provenance note:
  The released Hugging Face SafeTensors shards store the base 2.18 bpw ZeroLattice export
  (`dense_ffn` / `shared_w1` in FP8). The shipped RTX 5090 runtime binary
  `zerolattice_m5.zlbin` (SHA-256 in RELEASE_MANIFEST.json) additionally applies the
  GPU-repacked `dense_ffn` + `shared_w1` NVFP4 quantization (`G2+G1a`) and precomputes the
  NVFP4_g16 `lm_head` shortlist payload plus conservative FP16 per-row residual norms.

Usage:
  python3 scripts/pack_zlbin.py --verify /path/to/zerolattice_m5.zlbin
  python3 scripts/pack_zlbin.py --safetensors-dir /path/to/hf_shards \
      --mtp /path/to/mtp_1bit.safetensors --out /tmp/model.zlbin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

HEADER_FMT = "<4sIIIQQQQQQQQ"  # 4 + 12 + 64 = 80 bytes exact match to zl::ZLBinHeader
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 80, f"Unexpected ZLBinHeader size: {HEADER_SIZE}"
ALIGN = 256
MAGIC = b"ZLBN"
VERSION = 1

_DTYPE_MAP = {
    "BF16": "bf16",
    "F16": "f16",
    "F32": "f32",
    "F8_E4M3": "fp8_e4m3",
    "U8": "u8",
    "I8": "i8",
    "U16": "u16",
    "I16": "i16",
    "I32": "i32",
    "I64": "i64",
    "BOOL": "bool_u8",
}


def align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def fnv1a64(data: bytes) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def pack_from_safetensors(
    safetensors_dir: Path,
    out_path: Path,
    *,
    mtp_path: Path | None = None,
    shortlist_path: Path | None = None,
    gvq256_sc: float = 0.023829,
    blocks_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream sharded SafeTensors (+ optional MTP/shortlist SafeTensors) into a ZLBN v1 file."""
    index_path = safetensors_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted({safetensors_dir / fn for fn in index["weight_map"].values()})
    else:
        shard_files = sorted(safetensors_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors shards found in {safetensors_dir}")

    sources: list[tuple[str, Path]] = [("base", p) for p in shard_files]
    if shortlist_path is not None:
        sources.append(("shortlist", shortlist_path))
    if mtp_path is not None:
        sources.append(("mtp", mtp_path))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_data = out_path.with_suffix(out_path.suffix + ".data.tmp")
    tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")

    entries: list[dict[str, Any]] = []
    sec_bytes = {"base": 0, "shortlist": 0, "mtp": 0}
    cur_rel = 0
    pad_zero = b"\x00" * ALIGN

    try:
        with tmp_data.open("wb") as df:
            for section, sp in sources:
                if not sp.exists():
                    raise FileNotFoundError(f"Missing SafeTensors input for section={section}: {sp}")
                with safe_open(str(sp), framework="numpy") as f:
                    for key in sorted(f.keys()):
                        arr = np.ascontiguousarray(f.get_tensor(key))
                        dtype_tag = str(arr.dtype)
                        raw = arr.tobytes()
                        df.write(raw)
                        pad = align_up(len(raw)) - len(raw)
                        if pad:
                            df.write(pad_zero[:pad])
                        entries.append({
                            "name": key,
                            "dtype": _DTYPE_MAP.get(dtype_tag.upper(), dtype_tag),
                            "shape": [int(d) for d in arr.shape],
                            "section": section,
                            "offset": cur_rel,
                            "nbytes": len(raw),
                            "sha256_8": hashlib.sha256(raw).hexdigest()[:8],
                            "head_fnv1a64": str(fnv1a64(raw[:4096])),
                        })
                        sec_bytes[section] += len(raw)
                        cur_rel += len(raw) + pad

        # Compute final offsets once metadata JSON length is known
        meta_obj: dict[str, Any] = {
            "format": "zlbn_v1",
            "source_safetensors_dir": safetensors_dir.name,
            "gvq256_sc": float(gvq256_sc),
            "blocks": blocks_meta or {},
            "tensors": entries,
        }
        # First pass to get stable offset alignment
        meta_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
        data_offset = align_up(HEADER_SIZE + len(meta_bytes))
        for e in entries:
            e["offset"] += data_offset
        meta_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
        new_data_offset = align_up(HEADER_SIZE + len(meta_bytes))
        if new_data_offset != data_offset:
            delta = new_data_offset - data_offset
            for e in entries:
                e["offset"] += delta
            data_offset = new_data_offset
            meta_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
            assert HEADER_SIZE + len(meta_bytes) <= data_offset

        meta_hash = fnv1a64(meta_bytes)
        total_file_bytes = data_offset + cur_rel
        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            VERSION,
            len(entries),
            0,
            HEADER_SIZE,
            len(meta_bytes),
            data_offset,
            total_file_bytes,
            sec_bytes["base"],
            sec_bytes["shortlist"],
            sec_bytes["mtp"],
            meta_hash,
        )
        with tmp_out.open("wb") as of:
            of.write(header)
            of.write(meta_bytes)
            pad = data_offset - (HEADER_SIZE + len(meta_bytes))
            if pad:
                of.write(b"\x00" * pad)
            with tmp_data.open("rb") as df:
                for chunk in iter(lambda: df.read(1 << 20), b""):
                    of.write(chunk)
        tmp_out.replace(out_path)
    finally:
        if tmp_data.exists():
            tmp_data.unlink()
        if tmp_out.exists():
            tmp_out.unlink()

    return {
        "out_path": str(out_path),
        "num_tensors": len(entries),
        "total_file_bytes": total_file_bytes,
        "section_bytes": sec_bytes,
        "meta_fnv1a64": meta_hash,
    }


def verify_zlbin(path: Path) -> dict[str, Any]:
    """Validate ZLBN v1 header magic, version, metadata FNV-1a64 checksum, and tensor bounds."""
    if not path.exists():
        raise FileNotFoundError(f"Missing ZLBN file: {path}")
    file_size = path.stat().st_size
    if file_size < HEADER_SIZE:
        raise ValueError(f"Truncated ZLBN header ({file_size} < {HEADER_SIZE})")
    with path.open("rb") as f:
        raw_hdr = f.read(HEADER_SIZE)
        magic, ver, num_tensors, flags, meta_off, meta_sz, data_off, total_bytes, base_b, sl_b, mtp_b, meta_fnv = (
            struct.unpack(HEADER_FMT, raw_hdr)
        )
        if magic != MAGIC:
            raise ValueError(f"Invalid ZLBN magic: {magic!r} (expected {MAGIC!r})")
        if ver != VERSION:
            raise ValueError(f"Unsupported ZLBN version: {ver}")
        if total_bytes != file_size:
            raise ValueError(f"File size mismatch: header={total_bytes} actual={file_size}")
        if meta_off + meta_sz > data_off or data_off > file_size:
            raise ValueError("Invalid metadata/data offset layout in ZLBN header")
        f.seek(meta_off)
        meta_bytes = f.read(meta_sz)
    got_fnv = fnv1a64(meta_bytes)
    if got_fnv != meta_fnv:
        raise ValueError(f"ZLBN metadata FNV-1a64 mismatch: got={got_fnv} expected={meta_fnv}")
    meta = json.loads(meta_bytes.decode("utf-8"))
    tensors = meta.get("tensors", [])
    if len(tensors) != num_tensors:
        raise ValueError(f"Tensor count mismatch: meta={len(tensors)} header={num_tensors}")
    for t in tensors:
        off = int(t["offset"])
        nb = int(t["nbytes"])
        if off % ALIGN != 0:
            raise ValueError(f"Unaligned tensor offset for {t['name']}: {off}")
        if off < data_off or off + nb > file_size:
            raise ValueError(f"Out-of-bounds tensor {t['name']}: [{off}, {off + nb}) vs {file_size}")
    return {
        "valid": True,
        "version": ver,
        "num_tensors": num_tensors,
        "flags": flags,
        "total_file_bytes": total_bytes,
        "section_bytes": {"base": base_b, "shortlist": sl_b, "mtp": mtp_b},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack or verify ZeroLattice ZLBN v1 binary archives.")
    parser.add_argument("--verify", type=Path, help="Verify an existing .zlbin file's header, checksum, and alignment.")
    parser.add_argument("--safetensors-dir", type=Path, help="Directory with sharded .safetensors files.")
    parser.add_argument("--mtp", type=Path, default=None, help="Optional mtp_1bit.safetensors path.")
    parser.add_argument("--shortlist", type=Path, default=None, help="Optional precomputed shortlist .safetensors path.")
    parser.add_argument("--out", type=Path, help="Output .zlbin path.")
    args = parser.parse_args()

    if args.verify is not None:
        res = verify_zlbin(args.verify)
        print(json.dumps(res, indent=2))
        return 0
    if args.safetensors_dir is None or args.out is None:
        parser.error("Provide --verify <file.zlbin> OR both --safetensors-dir and --out.")
    res = pack_from_safetensors(
        args.safetensors_dir,
        args.out,
        mtp_path=args.mtp,
        shortlist_path=args.shortlist,
    )
    verify = verify_zlbin(args.out)
    assert verify["valid"] is True
    print(json.dumps({"pack": res, "verify": verify}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
