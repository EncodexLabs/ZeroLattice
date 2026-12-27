"""Tekken v15 tokenizer & chat/thinking formatter for Mistral 5 Nano (NemoChonk-95B)."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

try:
    import tiktoken
except ImportError:
    tiktoken = None


class Mistral5Tokenizer:
    """Self-contained Tekken v15 tokenizer (exact match to tekken.json special tokens & BPE ranks)."""

    def __init__(self, model_dir: Path | str):
        self.model_dir = Path(model_dir)
        tekken_path = self.model_dir / "tekken.json"
        if not tekken_path.exists():
            raise FileNotFoundError(f"Missing tekken.json at {tekken_path}")
        raw = json.loads(tekken_path.read_text(encoding="utf-8"))
        self.config = raw["config"]
        self.vocab_size = int(self.config["default_vocab_size"])
        self.num_special = int(self.config.get("default_num_special_tokens", 1000))
        self.pattern = self.config["pattern"]

        # Map special token strings <-> IDs
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for entry in raw.get("special_tokens", []):
            rid = int(entry["rank"])
            tstr = str(entry["token_str"])
            self.special_to_id[tstr] = rid
            self.id_to_special[rid] = tstr

        self.bos_token_id = self.special_to_id.get("<s>", 1)
        self.eos_token_id = self.special_to_id.get("</s>", 2)
        self.pad_token_id = self.special_to_id.get("<pad>", 11)
        self.unk_token_id = self.special_to_id.get("<unk>", 0)

        # Build exact tiktoken Encoding over vocab tokens shifted by num_special
        if tiktoken is None:
            raise ImportError("tiktoken is required for Mistral5Tokenizer")
        max_bpe = self.vocab_size - self.num_special
        mergeable_ranks: dict[bytes, int] = {}
        for v in raw["vocab"][:max_bpe]:
            tok_bytes = base64.b64decode(v["token_bytes"])
            rank = int(v["rank"])
            mergeable_ranks[tok_bytes] = rank
        self._enc = tiktoken.Encoding(
            name="tekken_v15_m5",
            pat_str=self.pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )
        # Prefer mistral_common's official encoder if installed & compatible for validation
        self._mc_tok: Any = None
        try:
            from mistral_common.tokens.tokenizers.tekken import Tekkenizer

            self._mc_tok = Tekkenizer.from_file(str(tekken_path))
        except Exception:
            self._mc_tok = None

        # Regex matching known special tokens (longest first so [/INST] beats [INST] etc.)
        # Only match tokens actually present in special_to_id and non-placeholder
        real_specials = [
            k for k in self.special_to_id
            if not k.startswith("<SPECIAL_")
        ]
        real_specials.sort(key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in real_specials) + ")")

    def encode(self, text: str, add_bos: bool = False, parse_special: bool = True) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_bos else []
        if not text:
            return ids
        if not parse_special:
            ids.extend(t + self.num_special for t in self._enc.encode(text, disallowed_special=()))
            return ids
        parts = self._special_re.split(text)
        for p in parts:
            if not p:
                continue
            sid = self.special_to_id.get(p)
            if sid is not None:
                ids.append(sid)
            else:
                ids.extend(t + self.num_special for t in self._enc.encode(p, disallowed_special=()))
        return ids

    def decode(self, token_ids: list[int] | Any, skip_special_tokens: bool = True) -> str:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        out_parts: list[str] = []
        bpe_buf: list[int] = []

        def _flush() -> None:
            if bpe_buf:
                out_parts.append(self._enc.decode(bpe_buf))
                bpe_buf.clear()

        for raw_id in token_ids:
            tid = int(raw_id)
            if tid < self.num_special:
                _flush()
                if not skip_special_tokens:
                    s = self.id_to_special.get(tid, f"<SPECIAL_{tid}>")
                    out_parts.append(s)
                else:
                    # Preserve [THINK] and [/THINK] because is_control=False in tekken.json!
                    if tid in (34, 35):
                        out_parts.append(self.id_to_special[tid])
            else:
                bpe_buf.append(tid - self.num_special)
        _flush()
        return "".join(out_parts)

    def encode_chat_official(
        self,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str = "low",
    ) -> tuple[list[int], str]:
        """Use mistral_common's official chat encoder when available; fall back to exact v15 template."""
        if self._mc_tok is not None:
            try:
                from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
                from mistral_common.protocol.instruct.request import ChatCompletionRequest
                from mistral_common.tokens.tokenizers.mistral import MistralTokenizer as MCTok

                mc = getattr(self, "_mc_wrapper", None)
                if mc is None:
                    mc = MCTok.from_file(str(self.model_dir / "tekken.json"))
                    self._mc_wrapper = mc
                msgs = []
                if system_prompt:
                    msgs.append(SystemMessage(content=system_prompt))
                msgs.append(UserMessage(content=user_prompt))
                kwargs: dict[str, Any] = {"messages": msgs}
                req = ChatCompletionRequest(**kwargs)
                # Try passing reasoning_effort via raw tokens if supported
                enc = mc.encode_chat_completion(req)
                txt = getattr(enc, "text", "") or ""
                if reasoning_effort and "[MODEL_SETTINGS]" not in txt:
                    # Inject reasoning_effort block cleanly using exact v15 special tokens
                    return self.encode_chat_template(system_prompt, user_prompt, reasoning_effort)
                return list(enc.tokens), txt
            except Exception:
                pass
        return self.encode_chat_template(system_prompt, user_prompt, reasoning_effort)

    def encode_chat_template(
        self,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str = "low",
        prefill_empty_think: bool = False,
    ) -> tuple[list[int], str]:
        """Exact mistral_common Tekken v15 chat format:
        <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS][INST]...[/INST]
        (optional prefill_empty_think appends [THINK][/THINK] to emit direct answers with 0% truncation).
        """
        parts = ["<s>"]
        if system_prompt:
            parts.append(f"[SYSTEM_PROMPT]{system_prompt}[/SYSTEM_PROMPT]")
        if reasoning_effort:
            settings_json = json.dumps({"reasoning_effort": reasoning_effort})
            parts.append(f"[MODEL_SETTINGS]{settings_json}[/MODEL_SETTINGS]")
        parts.append(f"[INST]{user_prompt}[/INST]")
        if prefill_empty_think:
            parts.append("[THINK][/THINK]")
        txt = "".join(parts)
        return self.encode(txt, add_bos=False, parse_special=True), txt

    def format_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str = "low",
        prefill_empty_think: bool = False,
    ) -> str:
        _, txt = self.encode_chat_template(
            system_prompt, user_prompt, reasoning_effort, prefill_empty_think=prefill_empty_think
        )
        return txt

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False) -> dict[str, Any]:
        ids = self.encode(text, add_bos=add_special_tokens, parse_special=True)
        if return_tensors == "pt":
            import torch
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


def format_mistral5_chat(
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: str = "low",
    prefill_empty_think: bool = False,
) -> str:
    """Stateless formatter matching official mistral_common Tekken v15 & Mistral5Tokenizer verbatim."""
    parts = ["<s>"]
    if system_prompt:
        parts.append(f"[SYSTEM_PROMPT]{system_prompt}[/SYSTEM_PROMPT]")
    if reasoning_effort:
        settings_json = json.dumps({"reasoning_effort": reasoning_effort})
        parts.append(f"[MODEL_SETTINGS]{settings_json}[/MODEL_SETTINGS]")
    parts.append(f"[INST]{user_prompt}[/INST]")
    if prefill_empty_think:
        parts.append("[THINK][/THINK]")
    return "".join(parts)


def strip_mistral_thinking(text: str) -> tuple[str, int]:
    """Strip [THINK]...[/THINK] reasoning trace from generated output; return (final_text, think_chars)."""
    if not text:
        return "", 0
    end_tag = "[/THINK]"
    start_tag = "[THINK]"
    idx_end = text.rfind(end_tag)
    if idx_end != -1:
        think_part = text[: idx_end + len(end_tag)]
        final_part = text[idx_end + len(end_tag) :].strip()
        # Also remove trailing </s> if leaked
        if final_part.endswith("</s>"):
            final_part = final_part[:-4].strip()
        return final_part, len(think_part)
    # If thinking opened but never closed (truncated!), return empty final so graders count it honestly
    if start_tag in text and end_tag not in text:
        return "", len(text)
    cleaned = text.replace("</s>", "").strip()
    return cleaned, 0
