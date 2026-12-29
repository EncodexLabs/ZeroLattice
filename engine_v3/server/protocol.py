"""A02.1 — Exact Tekken v15 Protocol Codec (mistral_common 1.13.1) & Token-ID Streaming Parser.

Handles:
  - OpenAI /v1/chat/completions messages (system/developer/user/assistant/tool, content lists, tool_calls)
  - Codex CLI v0.160+ /v1/responses input items (message, function_call, function_call_output, instructions)
  - Strict reasoning_effort mapping into mistral_common 1.13.1 set: {'low', 'high', 'max'}
  - Canonical deterministic tool schema JSON for PrefixCache keying
  - Incremental token-ID TekkenStreamParser separating [THINK]...[/THINK] reasoning,
    [TOOL_CALLS]<name>[ARGS]<json> (single or parallel, optional [CALL_ID]), and UTF-8 content
    without leaking raw special tokens or crashing on malformed tool JSON.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from zerolattice.tokenizer_m5 import Mistral5Tokenizer

BOS_ID = 1
EOS_ID = 2
TOOL_CALLS_ID = 9
ARGS_ID = 32
CALL_ID_TOK = 33
THINK_OPEN_ID = 34
THINK_CLOSE_ID = 35
NUM_SPECIAL_TOKENS = 1000

VALID_REASONING_EFFORTS = ("low", "high", "max")


def normalize_reasoning_effort(effort: str | None, default: str = "high") -> str:
    """Map OpenAI/Codex reasoning effort strings onto mistral_common 1.13.1 {'low','high','max'}."""
    if not effort:
        return default
    e = str(effort).strip().lower()
    if e in ("none", "minimal", "low"):
        return "low"
    if e in ("medium", "high"):
        return "high"
    if e in ("max", "xhigh"):
        return "max"
    return default


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("type", "")
                if t in ("text", "input_text", "output_text", "") and "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item and isinstance(item["content"], str):
                    parts.append(item["content"])
        return "".join(parts)
    if isinstance(content, (dict, int, float, bool)):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize both Chat Completions nested tools and Responses API flat function tools."""
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
        elif t.get("type", "function") == "function" and "name" in t:
            fn = t
        else:
            continue
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        params = fn.get("parameters")
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        entry: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": name,
                "description": str(fn.get("description", "") or ""),
                "parameters": params,
            },
        }
        out.append(entry)
    return out


def canonical_tools_json(tools: list[dict[str, Any]]) -> str:
    if not tools:
        return ""
    return json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def normalize_chat_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Extract merged system/developer prompt and normalize chat messages list."""
    sys_parts: list[str] = []
    conv: list[dict[str, Any]] = []
    id_to_name: dict[str, str] = {}

    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user")).strip().lower()
        if role in ("system", "developer"):
            txt = _flatten_content(m.get("content"))
            if txt:
                sys_parts.append(txt)
            continue
        if role == "assistant":
            txt = _flatten_content(m.get("content"))
            reasoning = str(m.get("reasoning_content") or "")
            if reasoning and "[THINK]" not in txt:
                txt = f"[THINK]{reasoning}[/THINK]{txt}"
            tcs_norm: list[dict[str, Any]] = []
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:9]}")
                fn_name = str(fn.get("name") or tc.get("name") or "")
                fn_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", "{}")
                if not isinstance(fn_args, str):
                    fn_args = json.dumps(fn_args, ensure_ascii=False)
                if fn_name:
                    id_to_name[tc_id] = fn_name
                    tcs_norm.append({"id": tc_id, "name": fn_name, "arguments": fn_args})
            conv.append({"role": "assistant", "content": txt, "tool_calls": tcs_norm})
            continue
        if role == "tool":
            tc_id = str(m.get("tool_call_id") or m.get("call_id") or "")
            fn_name = str(m.get("name") or id_to_name.get(tc_id, "tool"))
            txt = _flatten_content(m.get("content"))
            conv.append({"role": "tool", "name": fn_name, "tool_call_id": tc_id, "content": txt})
            continue
        conv.append({"role": "user", "content": _flatten_content(m.get("content"))})

    return "\n\n".join(sys_parts), conv


def normalize_responses_input(
    instructions: str | None,
    inp: str | list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Convert Codex CLI /v1/responses instructions + input items into Chat Completions messages."""
    msgs: list[dict[str, Any]] = []
    if instructions:
        msgs.append({"role": "system", "content": str(instructions)})
    if inp is None:
        return msgs
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
        return msgs

    pending_tcs: list[dict[str, Any]] = []

    def _flush_pending_tcs() -> None:
        nonlocal pending_tcs
        if pending_tcs:
            msgs.append({"role": "assistant", "content": None, "tool_calls": pending_tcs})
            pending_tcs = []

    for item in inp:
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type", "") or "")
        if itype == "function_call":
            cid = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:9]}")
            name = str(item.get("name") or "")
            args = item.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            pending_tcs.append({"id": cid, "type": "function", "function": {"name": name, "arguments": args}})
            continue
        if itype == "function_call_output":
            _flush_pending_tcs()
            cid = str(item.get("call_id") or "")
            out_val = item.get("output", "")
            if not isinstance(out_val, str):
                out_val = json.dumps(out_val, ensure_ascii=False)
            msgs.append({"role": "tool", "tool_call_id": cid, "content": out_val})
            continue
        if itype == "reasoning":
            continue
        if itype == "message" or ("role" in item and "content" in item):
            _flush_pending_tcs()
            role = str(item.get("role", "user")).lower()
            content = _flatten_content(item.get("content"))
            msgs.append({"role": role, "content": content})
            continue
    _flush_pending_tcs()
    return msgs


@dataclass
class PrefixMeta:
    system_prompt: str
    available_tools_json: str
    reasoning_effort: str
    project_id: str
    encoded_text: str = ""
    used_mistral_common: bool = True


class TekkenV15Codec:
    """Authoritative Tekken v15 chat/tool encoder backed by mistral_common 1.13.1 + Mistral5Tokenizer."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.tok = Mistral5Tokenizer(self.model_dir)
        self.tekken_path = self.model_dir / "tekken.json"
        self._mc = None
        try:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer as MCTok
            self._mc = MCTok.from_file(str(self.tekken_path))
        except Exception:
            self._mc = None

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = "high",
        project_id: str = "default",
    ) -> tuple[list[int], PrefixMeta]:
        eff = normalize_reasoning_effort(reasoning_effort)
        norm_tools = normalize_tools(tools)
        tools_json = canonical_tools_json(norm_tools)
        sys_prompt, conv = normalize_chat_messages(messages)

        used_mc = False
        encoded_text = ""
        tokens: list[int] | None = None

        if self._mc is not None:
            try:
                from mistral_common.protocol.instruct.messages import (
                    AssistantMessage,
                    SystemMessage,
                    ToolMessage,
                    UserMessage,
                )
                from mistral_common.protocol.instruct.request import ChatCompletionRequest
                from mistral_common.protocol.instruct.tool_calls import (
                    Function,
                    FunctionCall,
                    Tool,
                    ToolCall,
                )

                mc_msgs: list[Any] = []
                if sys_prompt:
                    mc_msgs.append(SystemMessage(content=sys_prompt))
                for m in conv:
                    r = m["role"]
                    if r == "user":
                        mc_msgs.append(UserMessage(content=m["content"]))
                    elif r == "assistant":
                        mc_tcs = None
                        if m["tool_calls"]:
                            mc_tcs = [
                                ToolCall(
                                    id=tc["id"],
                                    function=FunctionCall(name=tc["name"], arguments=tc["arguments"]),
                                )
                                for tc in m["tool_calls"]
                            ]
                        txt = m["content"] if m["content"] else (None if mc_tcs else "")
                        mc_msgs.append(AssistantMessage(content=txt, tool_calls=mc_tcs))
                    elif r == "tool":
                        mc_msgs.append(ToolMessage(name=m["name"], tool_call_id=m["tool_call_id"], content=m["content"]))

                mc_tools = None
                if norm_tools:
                    mc_tools = [
                        Tool(
                            function=Function(
                                name=t["function"]["name"],
                                description=t["function"]["description"],
                                parameters=t["function"]["parameters"],
                            )
                        )
                        for t in norm_tools
                    ]
                req = ChatCompletionRequest(messages=mc_msgs, tools=mc_tools, reasoning_effort=eff)
                enc = self._mc.encode_chat_completion(req)
                tokens = list(enc.tokens)
                encoded_text = getattr(enc, "text", "") or ""
                used_mc = True
            except Exception:
                tokens = None

        if tokens is None:
            # Exact Tekken v15 manual fallback (matches mistral_common 1.13.1 byte-for-byte!)
            parts = ["<s>"]
            if sys_prompt:
                parts.append(f"[SYSTEM_PROMPT]{sys_prompt}[/SYSTEM_PROMPT]")
            if norm_tools:
                parts.append(f"[AVAILABLE_TOOLS]{json.dumps(norm_tools, ensure_ascii=False)}[/AVAILABLE_TOOLS]")
            parts.append(f"[MODEL_SETTINGS]{json.dumps({'reasoning_effort': eff})}[/MODEL_SETTINGS]")
            for m in conv:
                r = m["role"]
                if r == "user":
                    parts.append(f"[INST]{m['content']}[/INST]")
                elif r == "assistant":
                    body = m["content"] or ""
                    for tc in m["tool_calls"]:
                        body += f"[TOOL_CALLS]{tc['name']}[ARGS]{tc['arguments']}"
                    parts.append(body + "</s>")
                elif r == "tool":
                    parts.append(f"[TOOL_RESULTS]{m['content']}[/TOOL_RESULTS]")
            encoded_text = "".join(parts)
            tokens = self.tok.encode(encoded_text, add_bos=False, parse_special=True)

        return tokens, PrefixMeta(
            system_prompt=sys_prompt,
            available_tools_json=tools_json,
            reasoning_effort=eff,
            project_id=project_id,
            encoded_text=encoded_text,
            used_mistral_common=used_mc,
        )

    def encode_responses(
        self,
        *,
        instructions: str | None,
        inp: str | list[dict[str, Any]] | None,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = "high",
        project_id: str = "default",
    ) -> tuple[list[int], PrefixMeta]:
        msgs = normalize_responses_input(instructions, inp)
        return self.encode_chat(msgs, tools=tools, reasoning_effort=reasoning_effort, project_id=project_id)

    def decode_bpe_bytes(self, bpe_ids_shifted: list[int]) -> bytes:
        if not bpe_ids_shifted:
            return b""
        return self.tok._enc.decode_bytes([tid - NUM_SPECIAL_TOKENS for tid in bpe_ids_shifted])


@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: str
    parsed_ok: bool = True


@dataclass
class ParsedTurn:
    reasoning_content: str
    content: str
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    truncated_think: bool = False
    finish_reason: str = "stop"


@dataclass
class StreamDelta:
    reasoning: str = ""
    content: str = ""


def _safe_parse_args_json(raw: str) -> tuple[str, bool]:
    s = raw.strip()
    if not s:
        return "{}", True
    try:
        obj = json.loads(s)
        return json.dumps(obj, ensure_ascii=False), True
    except Exception:
        pass
    # Attempt balanced {...} recovery if trailing junk exists
    start = s.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = s[start : i + 1]
                    try:
                        obj = json.loads(cand)
                        return json.dumps(obj, ensure_ascii=False), True
                    except Exception:
                        break
    return s, False


def _utf8_split_complete(buf: bytearray) -> tuple[str, bytearray]:
    """Decode longest complete UTF-8 prefix from buf, holding partial multi-byte tail."""
    if not buf:
        return "", buf
    data = bytes(buf)
    try:
        return data.decode("utf-8"), bytearray()
    except UnicodeDecodeError as exc:
        # Hold only incomplete trailing sequence (at most 3 bytes)
        if exc.reason == "unexpected end of data" and exc.start > 0:
            ok = data[: exc.start].decode("utf-8", errors="replace")
            return ok, bytearray(data[exc.start :])
        if exc.reason == "unexpected end of data" and exc.start == 0:
            return "", buf
        return data.decode("utf-8", errors="replace"), bytearray()


class TekkenStreamParser:
    """Zero-leak incremental token-ID parser for Tekken v15 [THINK], [TOOL_CALLS], [ARGS], [CALL_ID], </s>."""

    def __init__(self, codec: TekkenV15Codec):
        self.codec = codec
        self.mode = "content"  # content | think | tool_name | tool_call_id | tool_args | done
        self._utf8_buf = bytearray()
        self.reasoning_parts: list[str] = []
        self.content_parts: list[str] = []
        self._tool_bufs: list[dict[str, str]] = []
        self._saw_think_open = False
        self._saw_think_close = False
        self._saw_eos = False

    def _flush_utf8(self, final: bool = False) -> StreamDelta:
        if not self._utf8_buf:
            return StreamDelta()
        if final:
            txt = bytes(self._utf8_buf).decode("utf-8", errors="replace")
            self._utf8_buf.clear()
        else:
            txt, rem = _utf8_split_complete(self._utf8_buf)
            self._utf8_buf = rem
        if not txt:
            return StreamDelta()
        if self.mode == "think":
            self.reasoning_parts.append(txt)
            return StreamDelta(reasoning=txt)
        if self.mode == "content":
            self.content_parts.append(txt)
            return StreamDelta(content=txt)
        if self._tool_bufs:
            cur = self._tool_bufs[-1]
            if self.mode == "tool_name":
                cur["name"] += txt
            elif self.mode == "tool_call_id":
                cur["id"] += txt
            elif self.mode == "tool_args":
                cur["args"] += txt
        return StreamDelta()

    def push_token(self, token_id: int) -> StreamDelta:
        tid = int(token_id)
        if self.mode == "done":
            return StreamDelta()
        if tid < NUM_SPECIAL_TOKENS:
            d = self._flush_utf8(final=True)
            if tid == EOS_ID:
                self._saw_eos = True
                self.mode = "done"
            elif tid == THINK_OPEN_ID:
                self._saw_think_open = True
                self.mode = "think"
            elif tid == THINK_CLOSE_ID:
                self._saw_think_close = True
                self.mode = "content"
            elif tid == TOOL_CALLS_ID:
                self._tool_bufs.append({"id": "", "name": "", "args": ""})
                self.mode = "tool_name"
            elif tid == CALL_ID_TOK and self._tool_bufs:
                self.mode = "tool_call_id"
            elif tid == ARGS_ID and self._tool_bufs:
                self.mode = "tool_args"
            # Ignore all other special control tokens cleanly
            return d
        self._utf8_buf.extend(self.codec.decode_bpe_bytes([tid]))
        return self._flush_utf8(final=False)

    def finish(self, *, hit_max_tokens: bool = False) -> ParsedTurn:
        self._flush_utf8(final=True)
        tool_calls: list[ParsedToolCall] = []
        for tb in self._tool_bufs:
            name = tb["name"].strip()
            if not name:
                continue
            cid = tb["id"].strip() or f"call_{uuid.uuid4().hex[:9]}"
            args_str, ok = _safe_parse_args_json(tb["args"])
            tool_calls.append(ParsedToolCall(id=cid, name=name, arguments=args_str, parsed_ok=ok))

        reasoning = "".join(self.reasoning_parts)
        truncated_think = self._saw_think_open and not self._saw_think_close
        content = "" if truncated_think else "".join(self.content_parts).strip()

        if tool_calls:
            finish_reason = "tool_calls"
        elif hit_max_tokens and not self._saw_eos:
            finish_reason = "length"
        else:
            finish_reason = "stop"
        return ParsedTurn(
            reasoning_content=reasoning,
            content=content,
            tool_calls=tool_calls,
            truncated_think=truncated_think,
            finish_reason=finish_reason,
        )


def parse_generated_tokens(codec: TekkenV15Codec, token_ids: list[int], *, hit_max_tokens: bool = False) -> ParsedTurn:
    p = TekkenStreamParser(codec)
    for t in token_ids:
        p.push_token(t)
    return p.finish(hit_max_tokens=hit_max_tokens)


# Optional text-level check helper used in unit tests
_SPECIAL_LEAK_RE = re.compile(r"\[(?:THINK|/THINK|TOOL_CALLS|ARGS|CALL_ID|INST|/INST|TOOL_RESULTS|/TOOL_RESULTS)\]")


def has_leaked_special_tag(text: str) -> bool:
    return bool(_SPECIAL_LEAK_RE.search(text))
