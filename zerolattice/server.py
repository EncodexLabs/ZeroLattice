"""Drop-in OpenAI-compatible `/v1/chat/completions` server backed by live SafeTensors ZeroLattice engine.

Blackwell Triton Safeguard #3:
Calls `warmup_kernels(engine)` sequentially *before* binding the HTTP socket so concurrent client
requests (Open WebUI, Cline, Roo Code) never race Triton JIT compilation or corrupt ELF caches.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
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
    import torch
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
        import uvicorn
    except ImportError as exc:
        raise SystemExit("Install serving extras first: `pip install -e '.[serve]'`") from exc

    resolved, engine, tok, audit = _load_live_engine(model_dir, max_ctx=max_ctx)
    print(f"[zerolattice serve] zero_offload_ok={audit['zero_offload_ok']} — warming kernels sequentially...", flush=True)
    warm_info = warmup_kernels(engine)
    print(f"[zerolattice serve] Warmup complete: {warm_info}", flush=True)

    app = FastAPI(title="Encodex ZeroLattice Server", version="0.1.0")
    gpu_lock = threading.Lock()
    served_name = resolved.name

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": served_name, "max_ctx": max_ctx, "zero_offload_ok": audit["zero_offload_ok"]}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": served_name, "object": "model", "owned_by": "encodex-labs"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict[str, Any]) -> JSONResponse:
        with gpu_lock:
            eff = str(body.get("reasoning_effort", reasoning_effort))
            msgs = body.get("messages", [])
            sys_p = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "system")
            usr_p = "\n".join(m.get("content", "") for m in msgs if m.get("role") != "system")
            max_new = int(body.get("max_tokens", 4096))
            temp = float(body.get("temperature", 1.0))
            top_p = float(body.get("top_p", 1.0))
            min_p = float(body.get("min_p", 0.005))
            ids_l, _ = tok.encode_chat_template(sys_p, usr_p, reasoning_effort=eff)
            inp = torch.tensor(ids_l, dtype=torch.long, device=engine.dev)
            gen, pfs, decs, _ = engine.generate_sampled(
                inp, max_new_tokens=max_new, eos_token_ids=(tok.eos_token_id,),
                temperature=temp, top_p=top_p, min_p=min_p,
            )
            raw = tok.decode(gen, skip_special_tokens=True)
            final, _ = strip_mistral_thinking(raw)
            content, tcs = parse_mistral_tool_calls(final)
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tcs:
                msg["tool_calls"] = tcs
            return JSONResponse({
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": served_name,
                "usage": {
                    "prompt_tokens": len(ids_l),
                    "completion_tokens": len(gen),
                    "total_tokens": len(ids_l) + len(gen),
                    "prefill_s": round(pfs, 3),
                    "decode_tok_s": round(max(len(gen) - 1, 1) / max(decs, 1e-6), 2),
                },
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            })

    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0
