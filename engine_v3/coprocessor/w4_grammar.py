"""W4 — Full-CFG llguidance (1.11.0) & Tekken V15 grammar engine + piece-table exporter."""

from __future__ import annotations

import base64
import json
import os
import struct
import time
from pathlib import Path
from typing import Any


def export_tekken_pieces_bin(model_dir: str | Path, out_path: str | Path, vocab_size: int = 262144) -> dict[str, Any]:
    """Export raw UTF-8 token pieces for C++20 JsonVocabTables (u32 vocab, then u16 len + bytes)."""
    mdir = Path(model_dir)
    tp = mdir / "tekken.json"
    if not tp.is_file():
        raise FileNotFoundError(f"Missing {tp}")
    data = json.loads(tp.read_text(encoding="utf-8"))
    special = data.get("special_tokens") or []
    vocab = data.get("vocab") or []
    n_spec = 1000
    pieces: list[bytes] = [b""] * vocab_size
    for sp in special:
        rid = int(sp.get("rank", -1))
        if 0 <= rid < vocab_size:
            pieces[rid] = str(sp.get("token_str", "")).encode("utf-8", errors="ignore")
    for idx, entry in enumerate(vocab):
        tid = n_spec + idx
        if tid >= vocab_size:
            break
        raw_b64 = entry.get("token_bytes", "")
        if raw_b64:
            pieces[tid] = base64.b64decode(raw_b64)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<I", vocab_size))
        for p in pieces:
            if len(p) > 65535:
                p = p[:65535]
            f.write(struct.pack("<H", len(p)))
            if p:
                f.write(p)
    return {"path": str(out), "vocab_size": vocab_size, "nbytes": out.stat().st_size, "n_vocab_entries": len(vocab)}


def extract_schema_keys(schema: dict[str, Any] | None) -> list[str]:
    """Extract ordered required/property keys for C++20 deterministic JSON Jump-Forward."""
    if not isinstance(schema, dict):
        return []
    req = schema.get("required")
    if isinstance(req, list) and req:
        return [str(k) for k in req]
    props = schema.get("properties")
    if isinstance(props, dict) and props:
        return [str(k) for k in props.keys()]
    return []


def build_llg_tokenizer(model_dir: str | Path, vocab_size: int = 262144) -> Any:
    """Build LLTokenizer directly from Mistral 5 Nano Tekken V15 tekken.json (262,144 vocab)."""
    import llguidance
    mdir = Path(model_dir)
    tok_json = mdir / "tokenizer.json"
    if tok_json.is_file():
        return llguidance.LLTokenizer(tok_json.read_text(encoding="utf-8"))

    tp = mdir / "tekken.json"
    data = json.loads(tp.read_text(encoding="utf-8"))
    tokens: list[bytes] = [b""] * vocab_size
    special_ids: list[int] = []
    for sp in data.get("special_tokens") or []:
        rid = int(sp.get("rank", -1))
        if 0 <= rid < vocab_size:
            tokens[rid] = str(sp.get("token_str", "")).encode("utf-8", errors="ignore")
            special_ids.append(rid)
    for idx, entry in enumerate(data.get("vocab") or []):
        tid = 1000 + idx
        if tid >= vocab_size:
            break
        raw_b64 = entry.get("token_bytes", "")
        if raw_b64:
            tokens[tid] = base64.b64decode(raw_b64)

    from engine_v3.server.protocol import BOS_ID, EOS_ID, TekkenV15Codec

    codec = TekkenV15Codec(mdir)

    class _TekkenWrap:
        eos_token_id = EOS_ID
        bos_token_id = BOS_ID

        def __init__(self) -> None:
            self.tokens = tokens
            self.special_token_ids = sorted(set(special_ids))

        def __call__(self, s: str) -> list[int]:
            if not isinstance(s, str):
                raise TypeError("Tekken wrap expects str")
            return [int(x) for x in codec.tok.encode(s)]

    return llguidance.LLTokenizer(llguidance.TokenizerWrapper(_TekkenWrap()))


class LLGGrammarEngine:
    """CCD0-pinned llguidance JSON-Schema matcher with 32 KiB bitmask, Jump-Forward, and tree pruning."""

    def __init__(self, tok: Any, schema: dict[str, Any], *, pin_core: int | None = 1):
        import llguidance
        if pin_core is not None and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, {int(pin_core)})
            except OSError:
                pass
        self.tok = tok
        self.schema = schema
        grammar = llguidance.grammar_from("json_schema", json.dumps(schema))
        self.matcher = llguidance.LLMatcher(tok, grammar)
        self._mask_buf = bytearray(self.tok.vocab_size // 8 + 8)
        self._use_bitmask = hasattr(self.matcher, "compute_bitmask")

    def compute_mask_bytes(self) -> bytes:
        if self._use_bitmask:
            res = self.matcher.compute_bitmask()
            if res is None:
                return bytes()
            return bytes(res)
        res = self.matcher.compute_mask()
        if res is None:
            return bytes()
        if isinstance(res, (bytes, bytearray)):
            return bytes(res)
        return bytes(res)

    def compute_ff_tokens(self) -> list[int]:
        ff = self.matcher.compute_ff_tokens()
        return [int(x) for x in (ff or [])]

    def consume_token(self, tid: int) -> bool:
        return bool(self.matcher.consume_token(int(tid)))

    def rollback(self, n: int) -> None:
        if n > 0:
            self.matcher.rollback(int(n))

    def is_stopped(self) -> bool:
        return bool(self.matcher.is_stopped())

    def prune_spec_tree(self, tree_tokens: list[int], parents: list[int]) -> list[int]:
        """Return indices of legal candidate nodes respecting exact parent grammar prefixes."""
        legal: list[int] = [0]
        children: dict[int, list[int]] = {}
        for idx, p in enumerate(parents):
            if p >= 0:
                children.setdefault(p, []).append(idx)

        def _dfs(node: int) -> None:
            for ch in children.get(node, []):
                tid = int(tree_tokens[ch])
                mask = self.compute_mask_bytes()
                allowed = True
                if mask and len(mask) > (tid >> 3):
                    allowed = ((mask[tid >> 3] >> (tid & 7)) & 1) != 0
                if allowed and self.matcher.consume_token(tid):
                    legal.append(ch)
                    _dfs(ch)
                    self.matcher.rollback(1)

        _dfs(0)
        return legal

    def bench_mask_us(self, iters: int = 200) -> float:
        fn = self.matcher.compute_bitmask if self._use_bitmask else self.matcher.compute_mask
        times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            _ = fn()
            times.append((time.perf_counter_ns() - t0) / 1000.0)
        times.sort()
        return times[len(times) // 2]
