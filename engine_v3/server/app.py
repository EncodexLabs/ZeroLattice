"""A02.2 — FastAPI Server for Mistral 5 Nano ZeroLattice EngineV3.

Endpoints:
  GET  /health               (public summary for watchdog/UI)
  GET  /metrics              (Bearer auth, Prometheus text)
  GET  /v1/models            (Bearer auth)
  POST /v1/chat/completions  (Bearer auth, stream + non-stream, Tekken v15 tools + reasoning_content)
  POST /v1/responses         (Bearer auth, Codex CLI v0.160+ schema, full SSE lifecycle + function_call)
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from engine_v3.server.protocol import TekkenStreamParser, TekkenV15Codec
from engine_v3.server.runtime import DEFAULT_MODEL_ID, RequestHandle


def _load_api_keys() -> list[str]:
    raw = os.environ.get("ZEROLATTICE_API_KEYS", "") or os.environ.get("ZEROLATTICE_API_KEY", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def _verify_bearer(authorization: str | None, allowed_keys: list[str]) -> None:
    if not allowed_keys:
        raise HTTPException(status_code=503, detail="Server API keys not configured")
    if not authorization or not authorization[:7].lower() == "bearer ":
        raise HTTPException(status_code=401, detail="Missing or invalid Bearer token")
    tok_b = authorization[7:].strip().encode("utf-8")
    if not tok_b or not any(hmac.compare_digest(tok_b, k.encode("utf-8")) for k in allowed_keys):
        raise HTTPException(status_code=401, detail="Unauthorized Bearer token")


def _sse(data: dict[str, Any] | str, event: str | None = None) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    if event:
        return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")
    return f"data: {payload}\n\n".encode("utf-8")


_EFFORT_BUDGETS: dict[str, dict[str, int]] = {
    "low": {"default_max": 8192, "default_think": 2048, "answer_reserve": 2048},
    "high": {"default_max": 32768, "default_think": 16384, "answer_reserve": 8192},
    "max": {"default_max": 65536, "default_think": 32768, "answer_reserve": 16384},
}


def _resolve_zero_truncation_budget(
    effort: str,
    raw_max_tokens: Any,
    raw_think_budget: Any,
    prompt_len: int,
    max_ctx: int,
    active_requests: int,
    allow_tight: bool = False,
) -> tuple[int, int, int]:
    """Return (max_tokens, effective_think_budget, answer_reserve_tokens) enforcing Zero-Truncation."""
    prof = _EFFORT_BUDGETS.get(effort, _EFFORT_BUDGETS["high"])
    default_max = prof["default_max"]
    default_think = prof["default_think"]
    if effort == "max" and active_requests == 0:
        default_think = 45056
    answer_reserve = prof["answer_reserve"]
    rem_ctx = max_ctx - prompt_len

    explicit_max = int(raw_max_tokens) if raw_max_tokens is not None else None
    if rem_ctx < 2048:
        if allow_tight and rem_ctx >= 1 and (explicit_max is None or explicit_max <= rem_ctx):
            pass
        elif explicit_max is not None and 1 <= explicit_max < 2048 and explicit_max <= rem_ctx:
            pass
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt length {prompt_len} + 2048 reserve exceeds max_ctx_tokens={max_ctx}",
            )
    if explicit_max is not None:
        max_tokens = max(1, min(explicit_max, rem_ctx))
    else:
        max_tokens = max(1, min(default_max, rem_ctx))

    req_think = int(raw_think_budget) if raw_think_budget is not None else default_think
    if req_think >= 0:
        if max_tokens > answer_reserve:
            eff_think = min(req_think, max(256, max_tokens - answer_reserve))
        else:
            eff_think = max(1, min(req_think, max_tokens // 2 if max_tokens >= 2 else 1))
    else:
        eff_think = -1
    return max_tokens, eff_think, answer_reserve


async def _collect_turn(
    handle: RequestHandle,
    codec: TekkenV15Codec,
    request: Request,
) -> tuple[Any, dict[str, Any]]:
    parser = TekkenStreamParser(codec)
    usage: dict[str, Any] = {
        "prompt_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "ttft_ms": None,
        "thinking_truncated": False, "loop_breaker_triggered": False, "grace_tokens_used": 0,
    }
    hit_max = False
    try:
        while True:
            if await request.is_disconnected():
                handle.cancel()
                raise HTTPException(status_code=499, detail="Client disconnected")
            try:
                ev = await asyncio.wait_for(handle.queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            if ev.kind == "token" and ev.token_id is not None:
                parser.push_token(ev.token_id)
            elif ev.kind == "error":
                raise HTTPException(status_code=500, detail=ev.error or "Engine error")
            elif ev.kind == "done":
                usage = {
                    "prompt_tokens": ev.prompt_tokens,
                    "cached_tokens": ev.cached_tokens,
                    "output_tokens": ev.output_tokens,
                    "ttft_ms": ev.ttft_ms,
                    "thinking_truncated": bool(getattr(ev, "thinking_truncated", False)),
                    "loop_breaker_triggered": bool(getattr(ev, "loop_breaker", False)),
                    "grace_tokens_used": int(getattr(ev, "grace_used", 0)),
                }
                hit_max = ev.hit_max_tokens
                break
    except asyncio.CancelledError:
        handle.cancel()
        raise
    return parser.finish(hit_max_tokens=hit_max), usage


def create_app(
    runtime: Any | None = None,
    *,
    api_keys: list[str] | None = None,
    codec: TekkenV15Codec | None = None,
    auto_start: bool = True,
) -> FastAPI:
    if runtime is None:
        backend = os.environ.get("ZEROLATTICE_BACKEND", "cpp").strip().lower()
        if backend == "cpp":
            from engine_v3.server.cpp_runtime import CppEngineRuntime
            rt: Any = CppEngineRuntime()
        else:
            raise ValueError(
                f"Unsupported ZEROLATTICE_BACKEND={backend!r}. "
                "The ZeroLattice v2 gateway runs the zero-PyTorch C++20 runtime (ZEROLATTICE_BACKEND=cpp); "
                "use `zerolattice serve` for the standalone Python SafeTensors runtime."
            )
    else:
        rt = runtime
    keys_override = api_keys

    def _get_keys() -> list[str]:
        return keys_override if keys_override is not None else _load_api_keys()

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        _verify_bearer(authorization, _get_keys())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if auto_start and runtime is None:
            rt.start()
        yield
        if auto_start and runtime is None:
            rt.stop()

    app = FastAPI(title="Encodex ZeroLattice Mistral 5 Nano Engine", version="2.0.0", lifespan=lifespan)
    app.state.runtime = rt

    def _get_codec() -> TekkenV15Codec:
        c = codec or rt.codec
        if c is None:
            raise HTTPException(status_code=503, detail="Tokenizer not ready")
        return c

    def _check_ready() -> None:
        if not rt.ready:
            raise HTTPException(status_code=503, detail=rt.error or f"Engine not ready (stage={rt.stage})")

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(rt.health))

    @app.get("/metrics", dependencies=[Depends(require_auth)])
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(await asyncio.to_thread(rt.prometheus_metrics), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models", dependencies=[Depends(require_auth)])
    async def models() -> JSONResponse:
        return JSONResponse({
            "object": "list",
            "data": [{
                "id": rt.model_id,
                "object": "model",
                "created": int(rt.started_at_s),
                "owned_by": "encodex-labs",
                "context_window": rt.max_ctx_tokens,
            }],
        })

    @app.post("/v1/admin/profile", dependencies=[Depends(require_auth)])
    async def admin_profile(request: Request) -> JSONResponse:
        if not hasattr(rt, "switch_kv_mode"):
            raise HTTPException(status_code=400, detail="Runtime does not support live profile switching")
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}")
        kv_mode = str(body.get("kv_mode") or "").strip().lower()
        max_ctx = body.get("max_ctx")
        force = bool(body.get("force", False))
        try:
            health_out = await asyncio.to_thread(
                rt.switch_kv_mode, kv_mode, int(max_ctx) if max_ctx is not None else None, force
            )
            return JSONResponse({"ok": True, "health": health_out})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            msg = str(exc)
            raise HTTPException(status_code=409 if msg.startswith("BUSY:") else 500, detail=msg)

    # ------------------------------------------------------------------
    # POST /v1/chat/completions
    # ------------------------------------------------------------------
    @app.post("/v1/chat/completions", dependencies=[Depends(require_auth)])
    async def chat_completions(
        request: Request,
        x_project_id: str | None = Header(default=None, alias="X-Project-Id"),
        x_priority: str | None = Header(default=None, alias="X-Priority"),
        x_allow_tight: str | None = Header(default=None, alias="X-Allow-Tight-Context"),
        x_tier3_ckpt: str | None = Header(default=None, alias="X-Tier3-Checkpoint"),
        x_prefix_boundary: str | None = Header(default=None, alias="X-Prefix-Boundary"),
    ):
        _check_ready()
        c = _get_codec()
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}")
        messages = body.get("messages") or []
        tools = body.get("tools")
        effort = body.get("reasoning_effort")
        project_id = (x_project_id or body.get("user") or "default").strip()[:64] or "default"
        stream = bool(body.get("stream", False))
        temperature = float(body.get("temperature", 0.0) or 0.0)
        min_p = float(body.get("min_p", 0.005) if body.get("min_p") is not None else 0.005)
        raw_max_tokens = body.get("max_tokens") if body.get("max_tokens") is not None else body.get("max_completion_tokens")
        seed = body.get("seed")
        raw_think_budget = body.get("think_budget")
        raw_prio = (x_priority or "").strip().lower()
        priority = 1 if raw_prio in ("high", "interactive", "1") else (-1 if raw_prio in ("low", "idle", "-1") else 0)
        try:
            grace_tokens = int(body.get("grace_tokens", 2048) if body.get("grace_tokens") is not None else 2048)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="grace_tokens must be a non-negative integer")
        if grace_tokens < 0:
            raise HTTPException(status_code=400, detail="grace_tokens must be >= 0")
        allow_tight = (x_allow_tight or "").strip().lower() in ("1", "true", "yes")
        tier3_ckpt = (x_tier3_ckpt or "").strip().lower() in ("1", "true", "yes")
        prefix_ckpt_tok = int(x_prefix_boundary) if (x_prefix_boundary and x_prefix_boundary.strip().isdigit()) else int(body.get("prefix_checkpoint_tokens", 0) or 0)
        model_name = str(body.get("model") or rt.model_id)

        prompt_ids, pmeta = c.encode_chat(messages, tools=tools, reasoning_effort=effort, project_id=project_id)
        active_now = 0
        try:
            h_now = await asyncio.to_thread(rt.health)
            active_now = int(h_now.get("active_requests", 0))
        except Exception:
            active_now = 0
        max_tokens, think_budget, answer_reserve = _resolve_zero_truncation_budget(
            pmeta.reasoning_effort, raw_max_tokens, raw_think_budget,
            len(prompt_ids), rt.max_ctx_tokens, active_now, allow_tight=allow_tight,
        )
        submit_kwargs: dict[str, Any] = {
            "prompt_ids": prompt_ids,
            "prefix_meta": pmeta,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "min_p": min_p,
            "seed": seed,
            "think_budget": think_budget,
        }
        if hasattr(rt, "switch_kv_mode"):
            submit_kwargs["priority"] = priority
            submit_kwargs["grace_tokens"] = grace_tokens
            submit_kwargs["prefix_checkpoint_tokens"] = prefix_ckpt_tok
            submit_kwargs["tier3_checkpoint"] = tier3_ckpt
            rf = body.get("response_format")
            if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):
                from engine_v3.coprocessor.w4_grammar import extract_schema_keys
                submit_kwargs["json_mode"] = True
                if rf.get("type") == "json_schema":
                    js_obj = rf.get("json_schema") or {}
                    schema = js_obj.get("schema") if isinstance(js_obj, dict) else {}
                    submit_kwargs["json_schema_keys"] = extract_schema_keys(schema)
        try:
            handle = rt.submit(**submit_kwargs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            turn, usage = await _collect_turn(handle, c, request)
            msg: dict[str, Any] = {"role": "assistant", "content": turn.content if turn.content else (None if turn.tool_calls else "")}
            if turn.reasoning_content:
                msg["reasoning_content"] = turn.reasoning_content
            if turn.tool_calls:
                msg["tool_calls"] = [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in turn.tool_calls
                ]
            return JSONResponse({
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": turn.finish_reason}],
                "usage": {
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["output_tokens"],
                    "total_tokens": usage["prompt_tokens"] + usage["output_tokens"],
                    "prompt_tokens_details": {"cached_tokens": usage["cached_tokens"]},
                },
                "zero_truncation": {
                    "effort": pmeta.reasoning_effort,
                    "effective_max_tokens": max_tokens,
                    "effective_think_budget": think_budget,
                    "answer_reserve_tokens": answer_reserve,
                    "thinking_truncated": bool(usage.get("thinking_truncated", False) or turn.truncated_think),
                    "loop_breaker_triggered": bool(usage.get("loop_breaker_triggered", False)),
                    "grace_tokens_used": int(usage.get("grace_tokens_used", 0)),
                },
                "timings": {"ttft_ms": round(usage["ttft_ms"], 2) if usage["ttft_ms"] is not None else None},
            })

        async def _stream_gen() -> AsyncIterator[bytes]:
            parser = TekkenStreamParser(c)
            try:
                yield _sse({
                    "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                })
                usage: dict[str, Any] = {
                    "prompt_tokens": len(prompt_ids), "cached_tokens": 0, "output_tokens": 0, "ttft_ms": None,
                    "thinking_truncated": False, "loop_breaker_triggered": False, "grace_tokens_used": 0,
                }
                hit_max = False
                while True:
                    if await request.is_disconnected():
                        handle.cancel()
                        return
                    try:
                        ev = await asyncio.wait_for(handle.queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        continue
                    if ev.kind == "token" and ev.token_id is not None:
                        d = parser.push_token(ev.token_id)
                        if d.reasoning:
                            yield _sse({
                                "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                "choices": [{"index": 0, "delta": {"reasoning_content": d.reasoning}, "finish_reason": None}],
                            })
                        if d.content:
                            yield _sse({
                                "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": d.content}, "finish_reason": None}],
                            })
                    elif ev.kind == "error":
                        yield _sse({"error": {"message": ev.error or "Engine error"}})
                        yield _sse("[DONE]")
                        return
                    elif ev.kind == "done":
                        usage = {
                            "prompt_tokens": ev.prompt_tokens,
                            "cached_tokens": ev.cached_tokens,
                            "output_tokens": ev.output_tokens,
                            "ttft_ms": ev.ttft_ms,
                            "thinking_truncated": bool(getattr(ev, "thinking_truncated", False)),
                            "loop_breaker_triggered": bool(getattr(ev, "loop_breaker", False)),
                            "grace_tokens_used": int(getattr(ev, "grace_used", 0)),
                        }
                        hit_max = ev.hit_max_tokens
                        break
                turn = parser.finish(hit_max_tokens=hit_max)
                if turn.tool_calls:
                    yield _sse({
                        "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": i, "id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                                    for i, tc in enumerate(turn.tool_calls)
                                ]
                            },
                            "finish_reason": None,
                        }],
                    })
                yield _sse({
                    "id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": turn.finish_reason}],
                    "usage": {
                        "prompt_tokens": usage["prompt_tokens"],
                        "completion_tokens": usage["output_tokens"],
                        "total_tokens": usage["prompt_tokens"] + usage["output_tokens"],
                        "prompt_tokens_details": {"cached_tokens": usage["cached_tokens"]},
                    },
                    "zero_truncation": {
                        "effort": pmeta.reasoning_effort,
                        "effective_max_tokens": max_tokens,
                        "effective_think_budget": think_budget,
                        "answer_reserve_tokens": answer_reserve,
                        "thinking_truncated": bool(usage.get("thinking_truncated", False) or turn.truncated_think),
                        "loop_breaker_triggered": bool(usage.get("loop_breaker_triggered", False)),
                        "grace_tokens_used": int(usage.get("grace_tokens_used", 0)),
                    },
                    "timings": {"ttft_ms": round(usage["ttft_ms"], 2) if usage["ttft_ms"] is not None else None},
                })
                yield _sse("[DONE]")
            except asyncio.CancelledError:
                handle.cancel()
                raise

        return StreamingResponse(
            _stream_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # POST /v1/responses (Codex CLI v0.160+ wire_api = "responses")
    # ------------------------------------------------------------------
    @app.post("/v1/responses", dependencies=[Depends(require_auth)])
    async def responses_endpoint(
        request: Request,
        x_project_id: str | None = Header(default=None, alias="X-Project-Id"),
        x_priority: str | None = Header(default=None, alias="X-Priority"),
        x_allow_tight: str | None = Header(default=None, alias="X-Allow-Tight-Context"),
        x_tier3_ckpt: str | None = Header(default=None, alias="X-Tier3-Checkpoint"),
    ):
        _check_ready()
        c = _get_codec()
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}")
        instructions = body.get("instructions")
        inp = body.get("input")
        tools = body.get("tools")
        reasoning_cfg = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
        effort = reasoning_cfg.get("effort") or body.get("reasoning_effort")
        project_id = (x_project_id or body.get("user") or "default").strip()[:64] or "default"
        stream = bool(body.get("stream", False))
        temperature = float(body.get("temperature", 0.0) or 0.0)
        min_p = float(body.get("min_p", 0.005) if body.get("min_p") is not None else 0.005)
        raw_max_tokens = body.get("max_output_tokens") if body.get("max_output_tokens") is not None else body.get("max_tokens")
        raw_think_budget = body.get("think_budget")
        seed = body.get("seed")
        raw_prio_r = (x_priority or "").strip().lower()
        priority = 1 if raw_prio_r in ("high", "interactive", "1") else (-1 if raw_prio_r in ("low", "idle", "-1") else 0)
        try:
            grace_tokens = int(body.get("grace_tokens", 2048) if body.get("grace_tokens") is not None else 2048)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="grace_tokens must be a non-negative integer")
        if grace_tokens < 0:
            raise HTTPException(status_code=400, detail="grace_tokens must be >= 0")
        allow_tight = (x_allow_tight or "").strip().lower() in ("1", "true", "yes")
        tier3_ckpt_r = (x_tier3_ckpt or "").strip().lower() in ("1", "true", "yes")
        model_name = str(body.get("model") or rt.model_id)

        prompt_ids, pmeta = c.encode_responses(
            instructions=instructions, inp=inp, tools=tools, reasoning_effort=effort, project_id=project_id
        )
        active_now = 0
        try:
            h_now = await asyncio.to_thread(rt.health)
            active_now = int(h_now.get("active_requests", 0))
        except Exception:
            active_now = 0
        max_tokens, think_budget, answer_reserve = _resolve_zero_truncation_budget(
            pmeta.reasoning_effort, raw_max_tokens, raw_think_budget,
            len(prompt_ids), rt.max_ctx_tokens, active_now, allow_tight=allow_tight,
        )
        submit_kwargs: dict[str, Any] = {
            "prompt_ids": prompt_ids,
            "prefix_meta": pmeta,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "min_p": min_p,
            "seed": seed,
            "think_budget": think_budget,
        }
        if hasattr(rt, "switch_kv_mode"):
            submit_kwargs["priority"] = priority
            submit_kwargs["grace_tokens"] = grace_tokens
            submit_kwargs["tier3_checkpoint"] = tier3_ckpt_r
        try:
            handle = rt.submit(**submit_kwargs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        resp_id = f"resp_{uuid.uuid4().hex[:20]}"
        created = int(time.time())

        def _build_response_obj(status: str, output_items: list[dict[str, Any]], usage: dict[str, Any] | None = None) -> dict[str, Any]:
            u = usage or {"prompt_tokens": len(prompt_ids), "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
            return {
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": status,
                "model": model_name,
                "output": output_items,
                "usage": {
                    "input_tokens": u["prompt_tokens"],
                    "input_tokens_details": {"cached_tokens": u["cached_tokens"]},
                    "output_tokens": u["output_tokens"],
                    "output_tokens_details": {"reasoning_tokens": u.get("reasoning_tokens", 0)},
                    "total_tokens": u["prompt_tokens"] + u["output_tokens"],
                },
                "zero_truncation": {
                    "effort": pmeta.reasoning_effort,
                    "effective_max_tokens": max_tokens,
                    "effective_think_budget": think_budget,
                    "answer_reserve_tokens": answer_reserve,
                    "thinking_truncated": bool(u.get("thinking_truncated", False)),
                    "loop_breaker_triggered": bool(u.get("loop_breaker_triggered", False)),
                    "grace_tokens_used": int(u.get("grace_tokens_used", 0)),
                },
            }

        if not stream:
            turn, usage = await _collect_turn(handle, c, request)
            output_items: list[dict[str, Any]] = []
            if turn.reasoning_content:
                output_items.append({
                    "id": f"rs_{uuid.uuid4().hex[:12]}",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": turn.reasoning_content}],
                })
            if turn.content:
                output_items.append({
                    "id": f"msg_{uuid.uuid4().hex[:12]}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": turn.content, "annotations": []}],
                })
            for tc in turn.tool_calls:
                output_items.append({
                    "id": f"fc_{uuid.uuid4().hex[:12]}",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                })
            return JSONResponse(_build_response_obj("completed", output_items, usage))

        async def _resp_stream() -> AsyncIterator[bytes]:
            parser = TekkenStreamParser(c)
            seq = 0

            def _ev(etype: str, data: dict[str, Any]) -> bytes:
                nonlocal seq
                data["type"] = etype
                data["sequence_number"] = seq
                seq += 1
                return _sse(data, event=etype)

            try:
                base_resp = _build_response_obj("in_progress", [])
                yield _ev("response.created", {"response": base_resp})
                yield _ev("response.in_progress", {"response": base_resp})

                out_items: list[dict[str, Any]] = []
                rs_id = f"rs_{uuid.uuid4().hex[:12]}"
                rs_open = False
                rs_text = ""
                msg_id = f"msg_{uuid.uuid4().hex[:12]}"
                msg_open = False
                msg_text = ""
                usage = {"prompt_tokens": len(prompt_ids), "cached_tokens": 0, "output_tokens": 0}
                hit_max = False

                def _close_reasoning():
                    nonlocal rs_open
                    item = {"id": rs_id, "type": "reasoning", "summary": [{"type": "summary_text", "text": rs_text}]}
                    out_items.append(item)
                    oi = len(out_items) - 1
                    rs_open = False
                    return [
                        _ev("response.reasoning_summary_text.done", {"item_id": rs_id, "output_index": oi, "summary_index": 0, "text": rs_text}),
                        _ev("response.reasoning_summary_part.done", {"item_id": rs_id, "output_index": oi, "summary_index": 0, "part": {"type": "summary_text", "text": rs_text}}),
                        _ev("response.output_item.done", {"output_index": oi, "item": item}),
                    ]

                while True:
                    if await request.is_disconnected():
                        handle.cancel()
                        return
                    try:
                        ev = await asyncio.wait_for(handle.queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        continue
                    if ev.kind == "token" and ev.token_id is not None:
                        d = parser.push_token(ev.token_id)
                        if d.reasoning:
                            if not rs_open:
                                rs_open = True
                                oi = len(out_items)
                                yield _ev("response.output_item.added", {"output_index": oi, "item": {"id": rs_id, "type": "reasoning", "summary": []}})
                                yield _ev("response.reasoning_summary_part.added", {"item_id": rs_id, "output_index": oi, "summary_index": 0, "part": {"type": "summary_text", "text": ""}})
                            rs_text += d.reasoning
                            yield _ev("response.reasoning_summary_text.delta", {"item_id": rs_id, "output_index": len(out_items), "summary_index": 0, "delta": d.reasoning})
                        if d.content:
                            if rs_open:
                                for b in _close_reasoning():
                                    yield b
                            if not msg_open:
                                msg_open = True
                                oi = len(out_items)
                                yield _ev("response.output_item.added", {"output_index": oi, "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}})
                                yield _ev("response.content_part.added", {"item_id": msg_id, "output_index": oi, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
                            msg_text += d.content
                            yield _ev("response.output_text.delta", {"item_id": msg_id, "output_index": len(out_items), "content_index": 0, "delta": d.content})
                    elif ev.kind == "error":
                        yield _ev("response.failed", {"response": _build_response_obj("failed", out_items, usage), "error": {"message": ev.error or "Engine error"}})
                        return
                    elif ev.kind == "done":
                        usage = {
                            "prompt_tokens": ev.prompt_tokens,
                            "cached_tokens": ev.cached_tokens,
                            "output_tokens": ev.output_tokens,
                            "thinking_truncated": bool(getattr(ev, "thinking_truncated", False)),
                            "loop_breaker_triggered": bool(getattr(ev, "loop_breaker", False)),
                            "grace_tokens_used": int(getattr(ev, "grace_used", 0)),
                        }
                        hit_max = ev.hit_max_tokens
                        break

                turn = parser.finish(hit_max_tokens=hit_max)
                if rs_open:
                    for b in _close_reasoning():
                        yield b
                if msg_open:
                    final_t = turn.content if turn.content else msg_text
                    msg_item = {
                        "id": msg_id, "type": "message", "status": "completed", "role": "assistant",
                        "content": [{"type": "output_text", "text": final_t, "annotations": []}],
                    }
                    out_items.append(msg_item)
                    oi = len(out_items) - 1
                    yield _ev("response.output_text.done", {"item_id": msg_id, "output_index": oi, "content_index": 0, "text": final_t})
                    yield _ev("response.content_part.done", {"item_id": msg_id, "output_index": oi, "content_index": 0, "part": {"type": "output_text", "text": final_t, "annotations": []}})
                    yield _ev("response.output_item.done", {"output_index": oi, "item": msg_item})
                for tc in turn.tool_calls:
                    fc_id = f"fc_{uuid.uuid4().hex[:12]}"
                    oi = len(out_items)
                    fc_in = {"id": fc_id, "type": "function_call", "status": "in_progress", "call_id": tc.id, "name": tc.name, "arguments": ""}
                    fc_done = {"id": fc_id, "type": "function_call", "status": "completed", "call_id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    out_items.append(fc_done)
                    yield _ev("response.output_item.added", {"output_index": oi, "item": fc_in})
                    yield _ev("response.function_call_arguments.delta", {"item_id": fc_id, "output_index": oi, "delta": tc.arguments})
                    yield _ev("response.function_call_arguments.done", {"item_id": fc_id, "output_index": oi, "arguments": tc.arguments})
                    yield _ev("response.output_item.done", {"output_index": oi, "item": fc_done})

                yield _ev("response.completed", {"response": _build_response_obj("completed", out_items, usage)})
            except asyncio.CancelledError:
                handle.cancel()
                raise

        return StreamingResponse(
            _resp_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def main() -> int:
    import uvicorn
    host = os.environ.get("ZEROLATTICE_HOST", "0.0.0.0")
    port = int(os.environ.get("ZEROLATTICE_PORT", "8000"))
    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level="info", timeout_keep_alive=120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
