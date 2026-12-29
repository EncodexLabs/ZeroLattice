"""A07.5 — Zero-PyTorch thin client runtime talking HTTP/SSE to standalone C++20 zerolattice_server."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from engine_v3.server.protocol import PrefixMeta, TekkenV15Codec
from engine_v3.server.runtime import DEFAULT_MODEL_ID, RequestHandle, TokenEvent
from engine_v3.telemetry import linux_host_memory_gib


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    raise ValueError(f"Invalid boolean env var {name}={raw!r} (expected 1/0/true/false/yes/no)")


class CppEngineRuntime:
    """Zero-PyTorch backend='cpp' runtime matching EngineRuntime's exact FastAPI contract."""

    def __init__(
        self,
        *,
        cpp_url: str | None = None,
        cpp_bin: str | None = None,
        zlbin_path: str | None = None,
        model_dir: str | None = None,
        model_id: str = DEFAULT_MODEL_ID,
        kv_mode: str | None = None,
        max_ctx_tokens: int | None = None,
        max_active_slots: int | None = None,
        max_pages: int | None = None,
        chunk_size: int | None = None,
        enable_spec: bool | None = None,
        spec_mode: str | None = None,
        load_shortlist: bool | None = None,
        load_mtp: bool | None = None,
        spawn_port: int = 8001,
    ):
        lab_root = Path(os.environ.get("LAB_ROOT", "."))
        self.cpp_url = (cpp_url or os.environ.get("ZEROLATTICE_CPP_URL", "")).rstrip("/")
        self.cpp_uds = os.environ.get("ZEROLATTICE_CPP_UDS", "").strip()
        self.cpp_bin = cpp_bin or os.environ.get("ZEROLATTICE_CPP_BIN", str(lab_root / "zerolattice_cpp" / "build" / "zerolattice_server"))
        self.zlbin_path = zlbin_path or os.environ.get("ZEROLATTICE_ZLBIN", str(lab_root / "results" / "zerolattice_m5.zlbin"))
        self.model_dir = model_dir or os.environ.get("ZEROLATTICE_MODEL_DIR", str(lab_root / "models" / "nemochonk-nano-95b"))
        self.model_id = model_id
        self.kv_mode = (kv_mode or os.environ.get("ZEROLATTICE_KV_MODE", "fp8")).strip().lower()
        self.max_ctx_tokens = int(max_ctx_tokens if max_ctx_tokens is not None else os.environ.get("ZEROLATTICE_MAX_CTX", "131072"))
        self.max_active_slots = int(max_active_slots if max_active_slots is not None else os.environ.get("ZEROLATTICE_MAX_SLOTS", "8"))
        self.max_pages = int(max_pages if max_pages is not None else os.environ.get("ZEROLATTICE_MAX_PAGES", "0"))
        self.chunk_size = int(chunk_size if chunk_size is not None else os.environ.get("ZEROLATTICE_CHUNK_SIZE", "2048"))
        self.enable_spec = bool(enable_spec) if enable_spec is not None else _env_bool("ZEROLATTICE_ENABLE_SPEC", True)
        self.spec_mode = spec_mode if spec_mode is not None else (os.environ.get("ZEROLATTICE_SPEC_MODE", "hybrid_k4").strip() or "hybrid_k4")
        self.profile = (os.environ.get("ZEROLATTICE_PROFILE", "solo") or "solo").strip().lower()
        if self.profile not in ("solo", "team"):
            self.profile = "solo"
        self.spec_max_batch = int(os.environ.get("ZEROLATTICE_SPEC_MAX_BATCH", "2"))
        self.reservation_decay_s = float(os.environ.get("ZEROLATTICE_RESERVATION_DECAY_S", "1800.0"))
        self.tier3_dir = os.environ.get("ZEROLATTICE_TIER3_DIR", "").strip()
        self.tier3_slab_gb = int(os.environ.get("ZEROLATTICE_TIER3_SLAB_GB", "10"))
        self.tier3_min_tokens = int(os.environ.get("ZEROLATTICE_TIER3_MIN_TOKENS", "16384"))
        default_pieces = lab_root / "results" / "tekken_v15_pieces.bin"
        self.vocab_pieces = os.environ.get("ZEROLATTICE_VOCAB_PIECES", str(default_pieces) if default_pieces.is_file() else "").strip()
        self.load_shortlist = bool(load_shortlist) if load_shortlist is not None else _env_bool("ZEROLATTICE_LOAD_SHORTLIST", True)
        self.load_mtp = bool(load_mtp) if load_mtp is not None else _env_bool("ZEROLATTICE_LOAD_MTP", True)
        self.spawn_port = int(os.environ.get("ZEROLATTICE_CPP_PORT", str(spawn_port)))
        self._switch_lock = threading.Lock()
        self.partitions: list[tuple[str, int]] = []
        raw_parts = os.environ.get("ZEROLATTICE_PARTITIONS", "").strip()
        if raw_parts:
            for item in raw_parts.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" not in item:
                    raise ValueError(f"Malformed ZEROLATTICE_PARTITIONS entry {item!r} (expected project_id:pages)")
                pid, pg = item.split(":", 1)
                pid = pid.strip()
                if not pid:
                    raise ValueError(f"Empty project_id in ZEROLATTICE_PARTITIONS entry {item!r}")
                try:
                    pages_i = int(pg.strip())
                except ValueError as exc:
                    raise ValueError(f"Invalid page count in ZEROLATTICE_PARTITIONS entry {item!r}") from exc
                if pages_i < 0:
                    raise ValueError(f"Negative page count in ZEROLATTICE_PARTITIONS entry {item!r}")
                self.partitions.append((pid, pages_i))

        self._owns_proc = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_tasks: set[asyncio.Task[None]] = set()
        self._async_client: httpx.AsyncClient | None = None
        self._async_loop: asyncio.AbstractEventLoop | None = None
        self.codec: TekkenV15Codec | None = None
        self.ready = False
        self.stage = "initializing"
        self.error: str | None = None
        self.started_at_s = time.time()

    def start(self, wait_ready_s: float = 60.0) -> None:
        self.stage = "loading_tokenizer"
        if self.codec is None:
            self.codec = TekkenV15Codec(self.model_dir)
        if not self.cpp_url:
            self.stage = "spawning_cpp_server"
            if self.cpp_uds:
                self.cpp_url = "http://localhost"
            else:
                self.cpp_url = f"http://127.0.0.1:{self.spawn_port}"
            soft_max = 4 if (self.profile == "solo" and self.kv_mode == "fp8") else self.max_active_slots
            cmd = [
                self.cpp_bin,
                "--zlbin", self.zlbin_path,
                "--kv-mode", self.kv_mode,
                "--max-ctx", str(self.max_ctx_tokens),
                "--max-slots", str(self.max_active_slots),
                "--soft-max-active", str(soft_max),
                "--profile", self.profile,
                "--reservation-decay-s", str(self.reservation_decay_s),
                "--spec", "1" if self.enable_spec else "0",
                "--spec-mode", self.spec_mode,
                "--spec-max-batch", str(self.spec_max_batch),
                "--load-shortlist", "1" if self.load_shortlist else "0",
                "--load-mtp", "1" if self.load_mtp else "0",
                "--model-id", self.model_id,
            ]
            if self.cpp_uds:
                cmd.extend(["--unix-socket", self.cpp_uds])
            else:
                cmd.extend(["--host", "127.0.0.1", "--port", str(self.spawn_port)])
            if self.max_pages > 0:
                cmd.extend(["--max-pages", str(self.max_pages)])
            if self.chunk_size > 0:
                cmd.extend(["--chunk-size", str(self.chunk_size)])
            if self.tier3_dir:
                tok_sha = ""
                for fname in ("tekken.json", "tokenizer.json"):
                    cand = Path(self.model_dir) / fname
                    if cand.is_file():
                        from engine_v3.coprocessor.w5_fast_hash import sha256_file_hex
                        tok_sha = sha256_file_hex(cand)
                        break
                cmd.extend([
                    "--tier3-dir", self.tier3_dir,
                    "--tier3-slab-gb", str(self.tier3_slab_gb),
                    "--tier3-min-tokens", str(self.tier3_min_tokens),
                ])
                if tok_sha:
                    cmd.extend(["--tokenizer-sha256", tok_sha])
            if self.vocab_pieces and Path(self.vocab_pieces).is_file():
                cmd.extend(["--vocab-pieces", self.vocab_pieces])
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=None)
            self._owns_proc = True
        self.stage = "waiting_for_cpp"
        deadline = time.time() + wait_ready_s
        last_err = ""
        with self._sync_client(5.0) as cli:
            while time.time() < deadline:
                if self._proc is not None and self._proc.poll() is not None:
                    self.error = f"zerolattice_server exited early with rc={self._proc.returncode}"
                    self.stage = "error"
                    self.ready = False
                    raise RuntimeError(self.error)
                try:
                    r = cli.get(f"{self.cpp_url}/health")
                    if r.status_code == 200:
                        j = r.json()
                        if j.get("ready"):
                            if self.profile == "team":
                                for pid, pages in self.partitions:
                                    try:
                                        cli.post(
                                            f"{self.cpp_url}/v1/project/partition",
                                            json={"project_id": pid, "reserved_pages": int(pages)},
                                        ).raise_for_status()
                                    except Exception as pexc:
                                        self.error = f"Failed to configure partition {pid}:{pages}: {pexc}"
                                        self.stage = "error"
                                        self.ready = False
                                        raise RuntimeError(self.error) from pexc
                            self.ready = True
                            self.stage = "ready"
                            self.error = None
                            return
                        if j.get("stage") == "error":
                            self.error = str(j.get("error") or "cpp server failed")
                            self.stage = "error"
                            self.ready = False
                            raise RuntimeError(self.error)
                except RuntimeError:
                    raise
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(0.25)
        self.error = f"Timed out waiting for zerolattice_server at {self.cpp_url}: {last_err}"
        self.stage = "error"
        self.ready = False
        raise RuntimeError(self.error)

    def _sync_client(self, timeout_s: float) -> httpx.Client:
        if self.cpp_uds:
            return httpx.Client(timeout=timeout_s, transport=httpx.HTTPTransport(uds=self.cpp_uds))
        return httpx.Client(timeout=timeout_s)

    def _get_async_client(self, loop: asyncio.AbstractEventLoop) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed or self._async_loop is not loop:
            old = self._async_client
            if old is not None and not old.is_closed and self._async_loop is not None and self._async_loop.is_running():
                try:
                    lp_old = self._async_loop
                    lp_old.call_soon_threadsafe(lambda c=old, l=lp_old: l.create_task(c.aclose()))
                except Exception:
                    pass
            transport = httpx.AsyncHTTPTransport(uds=self.cpp_uds) if self.cpp_uds else None
            self._async_client = httpx.AsyncClient(
                timeout=httpx.Timeout(600.0, connect=10.0),
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
                transport=transport,
            )
            self._async_loop = loop
        return self._async_client

    def stop(self, timeout_s: float = 15.0) -> None:
        self.ready = False
        for t in list(self._tasks.values()):
            t.cancel()
        self._tasks.clear()
        for t in list(self._cancel_tasks):
            t.cancel()
        self._cancel_tasks.clear()
        if self._async_client is not None and not self._async_client.is_closed:
            cli = self._async_client
            lp = self._async_loop
            self._async_client = None
            self._async_loop = None
            if lp is not None and lp.is_running():
                try:
                    lp.call_soon_threadsafe(lambda c=cli, l=lp: l.create_task(c.aclose()))
                except Exception:
                    pass
        if self._owns_proc and self._proc is not None:
            try:
                with self._sync_client(3.0) as cli:
                    cli.post(f"{self.cpp_url}/v1/shutdown")
            except Exception:
                pass
            try:
                self._proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
            self._owns_proc = False

    def submit(
        self,
        *,
        prompt_ids: list[int],
        prefix_meta: PrefixMeta,
        max_new_tokens: int,
        temperature: float = 0.0,
        min_p: float = 0.005,
        seed: int | None = None,
        think_budget: int | None = None,
        priority: int = 0,
        grace_tokens: int = 2048,
        prefix_checkpoint_tokens: int = 0,
        tier3_checkpoint: bool = False,
        json_mode: bool = False,
        json_schema_keys: list[str] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> RequestHandle:
        if not self.ready or not self.cpp_url:
            raise RuntimeError(self.error or f"CPP engine not ready (stage={self.stage})")
        if len(prompt_ids) == 0:
            raise ValueError("Prompt must contain at least 1 token")
        if len(prompt_ids) + 1 > self.max_ctx_tokens:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx_tokens={self.max_ctx_tokens}")
        ev_loop = loop or asyncio.get_running_loop()
        q: asyncio.Queue[TokenEvent] = asyncio.Queue()
        req_id = f"req_{uuid.uuid4().hex[:12]}"
        max_tok = max(1, min(int(max_new_tokens), self.max_ctx_tokens - len(prompt_ids)))
        req_seed = int(seed) if seed is not None else (int(time.time_ns()) & 0x7FFFFFFF)
        payload = {
            "request_id": req_id,
            "prompt_ids": [int(x) for x in prompt_ids],
            "max_new_tokens": max_tok,
            "project_id": prefix_meta.project_id,
            "system_prompt": prefix_meta.system_prompt,
            "available_tools_json": prefix_meta.available_tools_json,
            "reasoning_effort": prefix_meta.reasoning_effort,
            "temperature": float(temperature),
            "min_p": float(min_p),
            "seed": req_seed,
            "eos_token_ids": [2],
            "think_budget": -1 if think_budget is None else int(think_budget),
            "priority": int(priority),
            "grace_tokens": max(0, int(grace_tokens)),
            "prefix_checkpoint_tokens": max(0, int(prefix_checkpoint_tokens)),
            "tier3_checkpoint": bool(tier3_checkpoint),
            "json_mode": bool(json_mode),
            "json_schema_keys": [str(k) for k in (json_schema_keys or [])],
        }

        async def _pump() -> None:
            saw_terminal = False
            try:
                cli = self._get_async_client(ev_loop)
                async with cli.stream("POST", f"{self.cpp_url}/v1/generate", json=payload) as resp:
                    if resp.status_code != 200:
                        txt = (await resp.aread()).decode("utf-8", errors="replace")
                        await q.put(TokenEvent(kind="error", error=f"cpp http {resp.status_code}: {txt}"))
                        saw_terminal = True
                        return
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        obj = json.loads(line[6:])
                        k = obj.get("k")
                        if k == "t":
                            await q.put(TokenEvent(kind="token", token_id=int(obj["id"])))
                        elif k == "d":
                            saw_terminal = True
                            await q.put(TokenEvent(
                                kind="done",
                                prompt_tokens=int(obj.get("pt", len(prompt_ids))),
                                cached_tokens=int(obj.get("ct", 0)),
                                output_tokens=int(obj.get("ot", 0)),
                                ttft_ms=float(obj["ttft_ms"]) if obj.get("ttft_ms") is not None else None,
                                cancelled=bool(obj.get("cancel", False)),
                                hit_max_tokens=bool(obj.get("max", False)),
                                thinking_truncated=bool(obj.get("thinking_truncated", False)),
                                loop_breaker=bool(obj.get("loop_breaker", False)),
                                grace_used=int(obj.get("grace_used", 0)),
                            ))
                            return
                        elif k == "e":
                            saw_terminal = True
                            await q.put(TokenEvent(kind="error", error=str(obj.get("err", "cpp error"))))
                            return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not saw_terminal:
                    await q.put(TokenEvent(kind="error", error=f"cpp stream error: {exc}"))
            finally:
                self._tasks.pop(req_id, None)

        task = ev_loop.create_task(_pump())
        self._tasks[req_id] = task
        return RequestHandle(request_id=req_id, loop=ev_loop, queue=q, runtime=self)  # type: ignore[arg-type]

    def cancel(self, request_id: str) -> None:
        task = self._tasks.pop(request_id, None)
        if task is not None:
            task.cancel()
        if not self.cpp_url:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            try:
                with self._sync_client(2.0) as cli:
                    cli.post(f"{self.cpp_url}/v1/cancel", json={"request_id": request_id})
            except Exception:
                pass
            return

        async def _send_cancel() -> None:
            try:
                cli = self._get_async_client(loop)
                await cli.post(f"{self.cpp_url}/v1/cancel", json={"request_id": request_id}, timeout=2.0)
            except Exception:
                pass

        ct = loop.create_task(_send_cancel())
        self._cancel_tasks.add(ct)
        ct.add_done_callback(self._cancel_tasks.discard)

    def clear_project(self, project_id: str) -> None:
        if self.cpp_url:
            with self._sync_client(5.0) as cli:
                cli.post(f"{self.cpp_url}/v1/project/clear", json={"project_id": project_id})

    def register_partition(self, project_id: str, reserved_pages: int) -> None:
        if self.cpp_url:
            with self._sync_client(5.0) as cli:
                cli.post(
                    f"{self.cpp_url}/v1/project/partition",
                    json={"project_id": project_id, "reserved_pages": int(reserved_pages)},
                )

    def health(self) -> dict[str, Any]:
        if not self.cpp_url:
            return {"ready": False, "stage": self.stage, "error": self.error, "backend": "cpp", "model": self.model_id}
        try:
            with self._sync_client(5.0) as cli:
                r = cli.get(f"{self.cpp_url}/health")
                data = r.json()
                data["backend"] = "cpp"
                data["gateway_host_mem"] = linux_host_memory_gib()
                self.ready = bool(data.get("ready", False))
                self.stage = str(data.get("stage", self.stage))
                return data
        except Exception as exc:
            return {
                "ready": False,
                "stage": "unreachable",
                "error": str(exc),
                "backend": "cpp",
                "model": self.model_id,
                "gateway_host_mem": linux_host_memory_gib(),
            }

    def switch_kv_mode(self, kv_mode: str, max_ctx: int | None = None, force: bool = False) -> dict[str, Any]:
        mode = str(kv_mode).strip().lower()
        if mode not in ("fp8", "zl2"):
            raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'fp8' or 'zl2'")
        target_ctx = int(max_ctx) if max_ctx is not None else (131072 if mode == "fp8" else 1048576)
        if target_ctx < 2048:
            raise ValueError(f"max_ctx must be >= 2048, got {target_ctx}")
        with self._switch_lock:
            if not self._owns_proc:
                raise RuntimeError("BUSY: cannot switch externally managed cpp_url server")
            if self.ready:
                h = self.health()
                busy = int(h.get("active_requests", 0)) + int(h.get("pending_requests", 0)) + int(h.get("swapped_requests", 0))
                if busy > 0 and not force:
                    raise RuntimeError(f"BUSY: {busy} active/pending/swapped requests; retry with force=true")
            prev_mode, prev_ctx = self.kv_mode, self.max_ctx_tokens
            try:
                self.stop(timeout_s=20.0)
                self.cpp_url = ""
                self.kv_mode = mode
                self.max_ctx_tokens = target_ctx
                self.start(wait_ready_s=90.0)
                return self.health()
            except Exception:
                try:
                    self.stop(timeout_s=10.0)
                except Exception:
                    pass
                self.cpp_url = ""
                self.kv_mode = prev_mode
                self.max_ctx_tokens = prev_ctx
                try:
                    self.start(wait_ready_s=90.0)
                except Exception:
                    pass
                raise

    def prometheus_metrics(self) -> str:
        if not self.cpp_url:
            return "zerolattice_ready 0\n"
        with self._sync_client(5.0) as cli:
            r = cli.get(f"{self.cpp_url}/metrics")
            r.raise_for_status()
            return r.text
