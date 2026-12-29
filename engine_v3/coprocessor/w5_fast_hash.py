"""W5 — Raw-buffer xxHash3 (prefix cache) & BLAKE3 (Tier-3 content key) hashing."""

from __future__ import annotations

import array
import hashlib
import struct
from pathlib import Path
from typing import Sequence

_ZERO_PARENT = b"\x00" * 32


def tokens_to_i32_bytes(tokens: bytes | bytearray | memoryview | array.array | Sequence[int]) -> bytes | memoryview:
    """Return contiguous little-endian int32 buffer as u8 bytes/memoryview (compatible with blake3 & xxhash)."""
    if isinstance(tokens, (bytes, bytearray)):
        return tokens
    if isinstance(tokens, memoryview):
        mv = tokens if tokens.c_contiguous else memoryview(tokens.tobytes())
        return mv.cast("B") if mv.format != "B" else mv
    if isinstance(tokens, array.array) and tokens.typecode == "i":
        return memoryview(tokens).cast("B")
    if hasattr(tokens, "dtype") and hasattr(tokens, "tobytes"):
        arr = tokens
        if str(getattr(arr, "dtype")) != "int32":
            arr = arr.astype("int32", copy=False)
        return arr.tobytes()
    a = array.array("i", (int(x) for x in tokens))
    return a.tobytes()


def fast_prefix_hash_xxh3(tokens: bytes | bytearray | memoryview | array.array | Sequence[int]) -> bytes:
    """Compute raw-buffer 128-bit XXH3 digest over contiguous int32 token IDs (<0.5 ms @ 1M tok)."""
    import xxhash
    buf = tokens_to_i32_bytes(tokens)
    return xxhash.xxh3_128_digest(buf)


def fast_prefix_hash_xxh3_hex(tokens: bytes | bytearray | memoryview | array.array | Sequence[int]) -> str:
    return fast_prefix_hash_xxh3(tokens).hex()


def sha256_file_hex(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a tokenizer or config file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tier3_content_key_blake3(
    *,
    weights_fp: bytes | str,
    quant_spec: str,
    kv_codec_ver: str,
    tokenizer_sha256: str,
    project_id: str,
    reasoning_effort: str,
    system_prompt: str,
    tools_json: str,
    token_ids_i32: bytes | bytearray | memoryview | array.array | Sequence[int],
    parent_key: bytes = _ZERO_PARENT,
) -> bytes:
    """Content-addressed 32-byte BLAKE3 key matching C++20 blake3_tier3_key() field order."""
    import blake3
    if len(parent_key) != 32:
        raise ValueError("parent_key must be 32 bytes")
    h = blake3.blake3()

    def _add_str(tag: bytes, val: str) -> None:
        raw = val.encode("utf-8")
        h.update(tag)
        h.update(struct.pack("<Q", len(raw)))
        if raw:
            h.update(raw)

    wf = bytes.fromhex(weights_fp) if isinstance(weights_fp, str) else bytes(weights_fp)
    h.update(b"ZLT3KEY1")
    h.update(struct.pack("<Q", len(wf)))
    h.update(wf)
    _add_str(b"quant", quant_spec)
    _add_str(b"codec", kv_codec_ver)
    _add_str(b"tok", tokenizer_sha256)
    _add_str(b"proj", project_id)
    _add_str(b"eff", reasoning_effort)
    _add_str(b"sys", system_prompt)
    _add_str(b"tools", tools_json)
    h.update(b"parent")
    h.update(parent_key)
    tok_buf = tokens_to_i32_bytes(token_ids_i32)
    h.update(b"toks")
    h.update(struct.pack("<Q", len(tok_buf) // 4))
    h.update(tok_buf)
    return h.digest()
