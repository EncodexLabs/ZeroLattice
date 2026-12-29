"""Drop-in OpenAI-compatible `/v1/chat/completions` server backed by live SafeTensors ZeroLattice engine.

Supports:
  - True SSE streaming (`"stream": true` -> `text/event-stream` `chat.completion.chunk` + `data: [DONE]\\n\\n`)
  - Full multi-turn `messages` encoding preserving `system`, `user`, `assistant`, and `tool` roles
  - Thinking tag separation (`reasoning_content` for `[THINK]...[/THINK]`, clean `content` for final answer)
  - Optional JSON tool-call parsing (OpenAI `tool_calls` schema)

Blackwell Triton Safeguard #3:
Calls `warmup_kernels(engine)` sequentially *before* binding the HTTP socket so concurrent client
requests (Open WebUI, Cline, Roo Code) never race Triton JIT compilation or corrupt ELF caches.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from zerolattice.tokenizer_m5 import Mistral5Tokenizer, strip_mistral_thinking
from zerolattice.zero_offload_audit import assert_zero_offload


def warmup_kernels(engine: Any | None = None) -> dict[str, Any]:
    """Sequential single-threaded Triton JIT compile & CUDA-Graph capture prior to accepting HTTP traffic."""
    t0 = time.perf_counter()
    if engine is not None and hasattr(engine, "warmup"):
        engine.warmup(bucket=2048)
    return {"warmed": engine is not None, "elapsed_s": round(time.perf_counter() - t0, 3)}


def parse_mistral_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract optional JSON tool calls `[{\"name\": ..., \"arguments\": ...}]` from final content."""
    s = text.strip()
    if s.startswith("[TOOL_CALLS]"):
        s = s[len("[TOOL_CALLS]") :].strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            arr = json.loads(s)
            if isinstance(arr, list) and arr and all(isinstance(x, dict) and "name" in x for x in arr):
                calls = []
                for x in arr:
                    calls.append({
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": str(x["name"]),
                            "arguments": json.dumps(x.get("arguments", {})),
                        },
                    })
                return "", calls
        except Exception:
            pass
    return text, []


def _format_sse_chunk(
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [] if usage is not None and not delta and finish_reason is None else [
            {"index": 0, "delta": delta, "finish_reason": finish_reason}
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n"


class _ThinkingStreamSplitter:
    """Incremental splitter routing `[THINK]...[/THINK]` to `reasoning_content` and final text to `content`."""

    OPEN_TAG = "[THINK]"
    CLOSE_TAG = "[/THINK]"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False
        self._seen_open = False

    def feed(self, text_delta: str) -> list[tuple[str, str]]:
        if not text_delta:
            return []
        self._buf += text_delta
        events: list[tuple[str, str]] = []
        while self._buf:
            tag = self.CLOSE_TAG if self._in_think else self.OPEN_TAG
            idx = self._buf.find(tag)
            if idx != -1:
                before = self._buf[:idx]
                if before:
                    events.append(("reasoning_content" if self._in_think else "content", before))
                self._buf = self._buf[idx + len(tag) :]
                if self._in_think:
                    self._in_think = False
                else:
                    self._in_think = True
                    self._seen_open = True
                continue
            # Keep trailing partial prefix if it could still match `tag`
            hold = 0
            max_check = min(len(self._buf), len(tag) - 1)
            for k in range(max_check, 0, -1):
                if tag.startswith(self._buf[-k:]):
                    hold = k
                    break
            emit_len = len(self._buf) - hold
            if emit_len <= 0:
                break
            chunk = self._buf[:emit_len]
            self._buf = self._buf[emit_len:]
            events.append(("reasoning_content" if self._in_think else "content", chunk))
        return events

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        # Unclosed [THINK] stays inside reasoning_content (matches strip_mistral_thinking truncation rule).
        return [("reasoning_content" if self._in_think else "content", rem)]


def _encode_request_messages(tok: Any, messages: list[dict[str, Any]], reasoning_effort: str) -> list[int]:
    if hasattr(tok, "encode_messages"):
        ids_l, _ = tok.encode_messages(messages, reasoning_effort=reasoning_effort)
        return list(ids_l)
    sys_p = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
    usr_p = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") != "system")
    ids_l, _ = tok.encode_chat_template(sys_p, usr_p, reasoning_effort=reasoning_effort)
    return list(ids_l)


def _iter_generated_tokens(
    engine: Any,
    inp: Any,
    *,
    max_new: int,
    eos_token_ids: tuple[int, ...],
    temp: float,
    top_p: float,
    min_p: float,
) -> Iterator[int]:
    if hasattr(engine, "generate_stream"):
        yield from engine.generate_stream(
            inp,
            max_new_tokens=max_new,
            eos_token_ids=eos_token_ids,
            temperature=temp,
            top_p=top_p,
            min_p=min_p,
        )
        return
    gen, _, _, _ = engine.generate_sampled(
        inp,
        max_new_tokens=max_new,
        eos_token_ids=eos_token_ids,
        temperature=temp,
        top_p=top_p,
        min_p=min_p,
    )
    yield from gen


def create_app(
    engine: Any,
    tok: Any,
    audit: dict[str, Any],
    served_name: str,
    max_ctx: int = 131072,
    reasoning_effort: str = "high",
) -> Any:
    """Create the OpenAI-compatible FastAPI application (isolated for CPU unit tests and live serving)."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(title="Encodex ZeroLattice Server", version="2.0.0")
    gpu_lock = threading.Lock()

    def _to_input_tensor(ids_l: list[int]) -> Any:
        dev = getattr(engine, "dev", None)
        if dev is None:
            return ids_l
        import torch
        return torch.tensor(ids_l, dtype=torch.long, device=dev)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": served_name,
            "max_ctx": max_ctx,
            "zero_offload_ok": bool(audit.get("zero_offload_ok", False)),
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": served_name, "object": "model", "owned_by": "encodex-labs"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict[str, Any]) -> Any:
        eff = str(body.get("reasoning_effort", reasoning_effort))
        msgs = body.get("messages", [])
        if not isinstance(msgs, list):
            return JSONResponse({"error": {"message": "`messages` must be a list."}}, status_code=400)
        max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        temp = float(body.get("temperature", 1.0))
        top_p = float(body.get("top_p", 1.0))
        min_p = float(body.get("min_p", 0.005))
        stream = bool(body.get("stream", False))
        stream_opts = body.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", False)) if isinstance(stream_opts, dict) else False

        ids_l = _encode_request_messages(tok, msgs, eff)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        eos_ids = (int(tok.eos_token_id),)

        if stream:
            def _event_stream() -> Iterator[str]:
                with gpu_lock:
                    t0 = time.perf_counter()
                    inp = _to_input_tensor(ids_l)
                    yield _format_sse_chunk(
                        completion_id,
                        created,
                        served_name,
                        {"role": "assistant", "content": ""},
                    )
                    splitter = _ThinkingStreamSplitter()
                    emitted_gen: list[int] = []
                    prev_decoded = ""
                    final_buf = ""
                    buffering_possible_tool = True
                    saw_any_final = False
                    finish_reason = "stop"
                    tool_calls: list[dict[str, Any]] = []

                    def _handle_final(chunk_text: str) -> Iterator[str]:
                        nonlocal final_buf, buffering_possible_tool, saw_any_final
                        if not chunk_text:
                            return
                        if buffering_possible_tool:
                            final_buf += chunk_text
                            stripped = final_buf.lstrip()
                            if not stripped:
                                return
                            if stripped.startswith("["):
                                # Hold potential JSON / [TOOL_CALLS] payload until complete.
                                return
                            buffering_possible_tool = False
                            saw_any_final = True
                            yield _format_sse_chunk(completion_id, created, served_name, {"content": final_buf})
                            final_buf = ""
                            return
                        saw_any_final = True
                        yield _format_sse_chunk(completion_id, created, served_name, {"content": chunk_text})

                    for tok_id in _iter_generated_tokens(
                        engine,
                        inp,
                        max_new=max_new,
                        eos_token_ids=eos_ids,
                        temp=temp,
                        top_p=top_p,
                        min_p=min_p,
                    ):
                        emitted_gen.append(int(tok_id))
                        decoded = tok.decode(emitted_gen, skip_special_tokens=True)
                        delta_txt = decoded[len(prev_decoded) :] if decoded.startswith(prev_decoded) else decoded
                        prev_decoded = decoded
                        for channel, piece in splitter.feed(delta_txt):
                            if channel == "reasoning_content":
                                yield _format_sse_chunk(
                                    completion_id, created, served_name, {"reasoning_content": piece}
                                )
                            else:
                                yield from _handle_final(piece)

                    for channel, piece in splitter.flush():
                        if channel == "reasoning_content":
                            yield _format_sse_chunk(
                                completion_id, created, served_name, {"reasoning_content": piece}
                            )
                        else:
                            yield from _handle_final(piece)

                    if final_buf:
                        clean_final = final_buf.replace("</s>", "").strip()
                        content, tool_calls = parse_mistral_tool_calls(clean_final)
                        if tool_calls:
                            stream_tcs = [
                                {
                                    "index": i,
                                    "id": tc["id"],
                                    "type": tc["type"],
                                    "function": tc["function"],
                                }
                                for i, tc in enumerate(tool_calls)
                            ]
                            yield _format_sse_chunk(
                                completion_id, created, served_name, {"tool_calls": stream_tcs}
                            )
                            finish_reason = "tool_calls"
                        elif content or not saw_any_final:
                            yield _format_sse_chunk(
                                completion_id, created, served_name, {"content": final_buf}
                            )

                    if not tool_calls and len(emitted_gen) >= max_new and emitted_gen and emitted_gen[-1] not in eos_ids:
                        finish_reason = "length"

                    elapsed_s = max(time.perf_counter() - t0, 1e-6)
                    yield _format_sse_chunk(completion_id, created, served_name, {}, finish_reason=finish_reason)
                    if include_usage:
                        yield _format_sse_chunk(
                            completion_id,
                            created,
                            served_name,
                            {},
                            usage={
                                "prompt_tokens": len(ids_l),
                                "completion_tokens": len(emitted_gen),
                                "total_tokens": len(ids_l) + len(emitted_gen),
                                "elapsed_s": round(elapsed_s, 3),
                            },
                        )
                    yield "data: [DONE]\n\n"

            return StreamingResponse(
                _event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        with gpu_lock:
            inp = _to_input_tensor(ids_l)
            gen, pfs, decs, _ = engine.generate_sampled(
                inp,
                max_new_tokens=max_new,
                eos_token_ids=eos_ids,
                temperature=temp,
                top_p=top_p,
                min_p=min_p,
            )
            raw = tok.decode(gen, skip_special_tokens=True)
            final, _ = strip_mistral_thinking(raw)
            content, tcs = parse_mistral_tool_calls(final)
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            finish_reason = "stop"
            if tcs:
                msg["tool_calls"] = tcs
                finish_reason = "tool_calls"
            elif len(gen) >= max_new and gen and gen[-1] not in eos_ids:
                finish_reason = "length"
            return JSONResponse({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": served_name,
                "usage": {
                    "prompt_tokens": len(ids_l),
                    "completion_tokens": len(gen),
                    "total_tokens": len(ids_l) + len(gen),
                    "prefill_s": round(pfs, 3),
                    "decode_tok_s": round(max(len(gen) - 1, 1) / max(decs, 1e-6), 2),
                },
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            })

    return app


def _load_live_engine(model_dir: str, max_ctx: int = 131072) -> tuple[Path, Any, Mistral5Tokenizer, dict[str, Any]]:
    import torch
    from zerolattice.cuda_graph import M5CUDAGraphDecoder
    from zerolattice.safetensors_loader import load_safetensors_model

    resolved = Path(model_dir)
    if not resolved.exists() and "/" in model_dir:
        from huggingface_hub import snapshot_download
        resolved = Path(snapshot_download(repo_id=model_dir))
    dev = torch.device("cuda:0")
    model, tables, _ = load_safetensors_model(resolved, device=dev)
    audit = assert_zero_offload(model)
    tok = Mistral5Tokenizer(resolved)
    engine = M5CUDAGraphDecoder(model, tables, tables, dev, max_ctx_len=max_ctx, chunk_prefill=True, prefill_chunk_size=4096)
    return resolved, engine, tok, audit


def run_single_prompt(
    model_dir: str,
    prompt: str,
    max_new_tokens: int = 512,
    reasoning_effort: str = "high",
    max_ctx: int = 131072,
) -> int:
    import torch
    _, engine, tok, audit = _load_live_engine(model_dir, max_ctx=max_ctx)
    warmup_kernels(engine)
    ids_l, _ = tok.encode_chat_template("You are a helpful AI assistant.", prompt, reasoning_effort=reasoning_effort)
    inp = torch.tensor(ids_l, dtype=torch.long, device=engine.dev)
    gen, pfs, decs, forced = engine.generate_sampled(
        inp, max_new_tokens=max_new_tokens, eos_token_ids=(tok.eos_token_id,),
        temperature=1.0, top_p=1.0, min_p=0.005,
    )
    raw = tok.decode(gen, skip_special_tokens=True)
    final, _ = strip_mistral_thinking(raw)
    tps = max(len(gen) - 1, 1) / max(decs, 1e-6)
    print(f"[zerolattice run] zero_offload_ok={audit['zero_offload_ok']} pp_s={pfs:.3f} gen={len(gen)} dec_tok_s={tps:.1f} forced={forced}")
    print(final)
    return 0


def serve_openai(
    model_dir: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_ctx: int = 131072,
    reasoning_effort: str = "high",
) -> int:
    """Launch OpenAI-compatible server with serialized GPU access and pre-bind Triton warmup."""
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("Install serving dependencies first: `pip install -e .`") from exc

    resolved, engine, tok, audit = _load_live_engine(model_dir, max_ctx=max_ctx)
    print(f"[zerolattice serve] zero_offload_ok={audit['zero_offload_ok']} — warming kernels sequentially...", flush=True)
    warm_info = warmup_kernels(engine)
    print(f"[zerolattice serve] Warmup complete: {warm_info}", flush=True)

    app = create_app(
        engine=engine,
        tok=tok,
        audit=audit,
        served_name=resolved.name,
        max_ctx=max_ctx,
        reasoning_effort=reasoning_effort,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0
