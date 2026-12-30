"""Fast CPU unit tests for Encodex ZeroLattice packaging, CLI, SSE streaming, multi-turn chat, LDLQ, and SafeTensors."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

import zerolattice  # noqa: F401
from zerolattice.cli import _resolve_model_arg, build_parser
from zerolattice.codebooks import build_gaussvq8z_256_i8, quantize_and_dequant_cpu
from zerolattice.heal import apply_log_scale_vector, multiplicative_scale
from zerolattice.ldlq import block_ldlq_update, rtn_3gain_quantize
from zerolattice.server import create_app, parse_mistral_tool_calls
from zerolattice.tokenizer_m5 import format_mistral5_messages, strip_mistral_thinking
from zerolattice.zero_offload_audit import audit_safetensors_dir


class _MockTokenizer:
    eos_token_id = 2

    def __init__(self, pieces: dict[int, str]):
        self.pieces = pieces
        self.last_messages: list[dict[str, Any]] | None = None

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        reasoning_effort: str = "high",
        prefill_empty_think: bool = False,
    ) -> tuple[list[int], str]:
        self.last_messages = list(messages)
        formatted = format_mistral5_messages(
            messages, reasoning_effort=reasoning_effort, prefill_empty_think=prefill_empty_think
        )
        return [1, 3, 4], formatted

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for tid in token_ids:
            if tid == self.eos_token_id and skip_special_tokens:
                continue
            out.append(self.pieces.get(int(tid), ""))
        return "".join(out)


class _MockEngine:
    dev = None

    def __init__(self, token_ids: list[int]):
        self.token_ids = list(token_ids)

    def generate_stream(self, inp: Any, **kwargs: Any):
        max_new = int(kwargs.get("max_new_tokens", len(self.token_ids)))
        for tid in self.token_ids[:max_new]:
            yield tid

    def generate_sampled(self, inp: Any, **kwargs: Any):
        max_new = int(kwargs.get("max_new_tokens", len(self.token_ids)))
        return self.token_ids[:max_new], 0.01, 0.05, False


def _parse_sse(raw: str) -> tuple[list[dict[str, Any]], bool]:
    frames: list[dict[str, Any]] = []
    saw_done = False
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        frames.append(json.loads(payload))
    return frames, saw_done


def test_triton_cache_dir_or_default_writable() -> None:
    d = os.environ.get("TRITON_CACHE_DIR")
    if d:
        assert Path(d).exists()


def test_gaussvq8z_origin_zero_and_sqnr() -> None:
    cb_i8, sc = build_gaussvq8z_256_i8()
    assert cb_i8.shape == (256, 8)
    assert np.all(cb_i8[0] == 0)
    rng = np.random.default_rng(123)
    w = rng.standard_normal((8, 128)).astype(np.float32) * 0.02
    rec, codes, scales = quantize_and_dequant_cpu(w, cb_i8, sc)
    rel = float(np.linalg.norm(w - rec) / np.linalg.norm(w))
    sqnr = -20.0 * np.log10(rel)
    assert sqnr > 9.0
    assert codes.dtype == np.uint16


def test_safetensors_audit_rejects_pickle() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        save_file({"a": np.zeros((4, 4), dtype=np.float32)}, str(p / "model-00001-of-00001.safetensors"))
        (p / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": 64},
            "weight_map": {"a": "model-00001-of-00001.safetensors"},
        }))
        (p / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "zerolattice"}}))
        (p / "chat_template.jinja").write_text("{{ eos_token }}")
        assert audit_safetensors_dir(p)["valid_safetensors_only"] is True
        # Negative control: drop an unsafe .pt pickle file -> audit MUST reject!
        (p / "unsafe.pt").write_bytes(b"bad")
        assert audit_safetensors_dir(p)["valid_safetensors_only"] is False


def test_thinking_strip_and_tool_call_parser() -> None:
    final, n_think = strip_mistral_thinking("[THINK]step 1[/THINK]FINAL_ANSWER: 42")
    assert final == "FINAL_ANSWER: 42" and n_think == len("[THINK]step 1[/THINK]")
    unclosed, _ = strip_mistral_thinking("[THINK]truncated")
    assert unclosed == ""
    content, calls = parse_mistral_tool_calls('[{"name":"get_weather","arguments":{"city":"Paris"}}]')
    assert content == "" and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
    prefixed_c, prefixed_tcs = parse_mistral_tool_calls('[TOOL_CALLS][{"name":"ping","arguments":{}}]')
    assert prefixed_c == "" and len(prefixed_tcs) == 1 and prefixed_tcs[0]["function"]["name"] == "ping"
    bad_c, bad_tcs = parse_mistral_tool_calls("plain text")
    assert bad_c == "plain text" and bad_tcs == []


def test_cli_accepts_positional_and_flag_model() -> None:
    parser = build_parser()
    for subcmd in ("serve", "run"):
        extra = ["--prompt", "hi"] if subcmd == "run" else []
        a_pos = parser.parse_args([subcmd, "EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw", *extra])
        assert _resolve_model_arg(parser, a_pos) == "EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw"
        a_flag = parser.parse_args([subcmd, "--model", "./local-dir", *extra])
        assert _resolve_model_arg(parser, a_flag) == "./local-dir"
        # Negative controls: missing model or conflicting positional vs --model MUST fail.
        a_missing = parser.parse_args([subcmd, *extra])
        with pytest.raises(SystemExit):
            _resolve_model_arg(parser, a_missing)
        a_conflict = parser.parse_args([subcmd, "repoA", "--model", "repoB", *extra])
        with pytest.raises(SystemExit):
            _resolve_model_arg(parser, a_conflict)


def test_cli_quantize_honest_exit_and_eval_audit_flag(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    aq = parser.parse_args(["quantize", "--base-model", "m", "--recipe", "r.json", "--out-dir", "out"])
    rc = aq.fn(aq)
    assert rc == 2
    assert "v1.1" in capsys.readouterr().err

    ae = parser.parse_args(["eval", "--suite", "audit"])
    assert ae.fn(ae) == 2


def test_multiturn_messages_preserve_roles() -> None:
    msgs = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": [{"type": "text", "text": "Hi, my name is Ada."}]},
        {"role": "assistant", "content": "[THINK]greeting[/THINK]Hello Ada!"},
        {"role": "user", "content": "What is my name?"},
    ]
    txt = format_mistral5_messages(msgs, reasoning_effort="high")
    assert txt.startswith('<s>[SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]')
    assert "[INST]Hi, my name is Ada.[/INST][THINK]greeting[/THINK]Hello Ada!</s>[INST]What is my name?[/INST]" in txt

    # Negative control: multi-turn assistant + tool roles stay structurally distinct (never flattened into one [INST]).
    msgs_tool = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}],
        },
        {"role": "tool", "name": "get_weather", "tool_call_id": "call_1", "content": '{"temp_c": 18}'},
    ]
    t_txt = format_mistral5_messages(msgs_tool, reasoning_effort="low")
    assert "[TOOL_CALLS]" in t_txt and "get_weather" in t_txt and "</s>" in t_txt
    assert "[TOOL_RESULTS]" in t_txt and "temp_c" in t_txt


def test_server_sse_streaming_and_multiturn() -> None:
    tok = _MockTokenizer({10: "[TH", 11: "INK]hmm", 12: "[/TH", 13: "INK]", 14: "Hello ", 15: "Ada!", 2: ""})
    eng = _MockEngine([10, 11, 12, 13, 14, 15, 2])
    app = create_app(eng, tok, {"zero_offload_ok": True}, served_name="test-m5")
    client = TestClient(app)

    assert client.get("/health").json()["zero_offload_ok"] is True
    assert client.get("/v1/models").json()["data"][0]["id"] == "test-m5"

    req_msgs = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
    ]
    resp = client.post(
        "/v1/chat/completions",
        json={"messages": req_msgs, "stream": True, "stream_options": {"include_usage": True}},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    frames, saw_done = _parse_sse(resp.text)
    assert saw_done is True
    assert tok.last_messages == req_msgs
    assert all(f["object"] == "chat.completion.chunk" for f in frames)
    content = "".join(
        c["delta"].get("content", "") for f in frames for c in f.get("choices", [])
    )
    reasoning = "".join(
        c["delta"].get("reasoning_content", "") for f in frames for c in f.get("choices", [])
    )
    assert content == "Hello Ada!"
    assert reasoning == "hmm"
    assert any(f.get("usage", {}).get("completion_tokens") == 7 for f in frames)


def test_server_streaming_tool_calls_and_nonstream() -> None:
    tok = _MockTokenizer({10: '[{"name":"add",', 11: '"arguments":{"a":1,"b":2}}]', 2: ""})
    eng = _MockEngine([10, 11, 2])
    app = create_app(eng, tok, {"zero_offload_ok": True}, served_name="test-m5")
    client = TestClient(app)

    # Streaming tool calls
    rs = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "1+2"}], "stream": True})
    frames, saw_done = _parse_sse(rs.text)
    assert saw_done is True
    tcs = [tc for f in frames for c in f.get("choices", []) for tc in c["delta"].get("tool_calls", [])]
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "add"
    assert any(c.get("finish_reason") == "tool_calls" for f in frames for c in f.get("choices", []))

    # Non-streaming tool calls
    rn = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "1+2"}], "stream": False})
    assert rn.status_code == 200
    body = rn.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "add"

    # Negative control: invalid messages payload returns 400
    rb = client.post("/v1/chat/completions", json={"messages": "not-a-list"})
    assert rb.status_code == 400


def test_ldlq_and_heal_cpu_primitives() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((128, 32))
    # Correlated Hessian so LDLQ feedback strictly beats naive RTN
    t = rng.standard_normal((32, 32))
    x = x @ (t + np.eye(32) * 0.5)
    h = (x.T @ x) / x.shape[0]
    w = rng.standard_normal((16, 32)).astype(np.float32)

    q_fn = lambda m: np.round(m * 2.0) / 2.0
    q_rtn = q_fn(w)
    q_ldlq = block_ldlq_update(w, h, q_fn, block_cols=4, damp=1e-4)

    err_rtn = float(np.trace((w - q_rtn) @ h @ (w - q_rtn).T))
    err_ldlq = float(np.trace((w - q_ldlq) @ h @ (w - q_ldlq).T))
    assert err_ldlq < err_rtn, f"Expected LDLQ distortion {err_ldlq:.4f} < RTN {err_rtn:.4f}"

    q_best, g_best = rtn_3gain_quantize(w * 0.95, q_fn, gains=(0.8, 1.0, 1.2))
    assert g_best in (0.8, 1.0, 1.2) and q_best.shape == w.shape

    assert multiplicative_scale(0.01, 10.0, clamp_abs=0.5) == pytest.approx(0.01 * np.exp(0.5))
    vec = apply_log_scale_vector(np.array([0.01, 0.02]), np.array([-5.0, 5.0]), clamp_abs=0.5)
    assert np.allclose(vec, np.array([0.01 * np.exp(-0.5), 0.02 * np.exp(0.5)], dtype=np.float32))


def test_doctor_clear_cache_outputs_valid_json_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from zerolattice.cli import main as cli_main

    cache_dir = tmp_path / "triton_cache"
    cache_dir.mkdir()
    (cache_dir / "dummy.cubin").write_bytes(b"ok")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))

    rc = cli_main(["doctor", "--clear-triton-cache"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["triton_cache_dir"] == str(cache_dir)
    assert "Cleared Triton cache" in captured.err
    assert not cache_dir.exists()


def test_zlbin_pack_and_verify_roundtrip(tmp_path: Path) -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import pack_zlbin

    st_dir = tmp_path / "shards"
    st_dir.mkdir()
    save_file(
        {"b00.attn_norm": np.ones((16,), dtype=np.float32)},
        str(st_dir / "model-00001-of-00001.safetensors"),
    )
    mtp_path = tmp_path / "mtp_1bit.safetensors"
    save_file({"mtp.w1_bits": np.zeros((32,), dtype=np.uint8)}, str(mtp_path))
    out_zlbin = tmp_path / "test.zlbin"

    pack_res = pack_zlbin.pack_from_safetensors(st_dir, out_zlbin, mtp_path=mtp_path)
    assert pack_res["num_tensors"] == 2
    assert pack_res["section_bytes"]["base"] == 64
    assert pack_res["section_bytes"]["mtp"] == 32

    ver = pack_zlbin.verify_zlbin(out_zlbin)
    assert ver["valid"] is True and ver["num_tensors"] == 2

    # Negative control: corrupt 1 byte inside metadata JSON -> checksum MUST reject!
    raw = bytearray(out_zlbin.read_bytes())
    raw[pack_zlbin.HEADER_SIZE + 2] ^= 0xFF
    corrupt = tmp_path / "corrupt.zlbin"
    corrupt.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="FNV-1a64 mismatch"):
        pack_zlbin.verify_zlbin(corrupt)


def test_cli_pack_build_serve_and_dockerfile_hygiene(tmp_path: Path) -> None:
    from zerolattice.cli import main as cli_main

    parser = build_parser()
    a_cpp = parser.parse_args([
        "serve", "--backend", "cpp", "--zlbin", "/tmp/m5.zlbin",
        "--kv-mode", "zl2", "--max-ctx", "2097152", "--port", "8080",
    ])
    assert a_cpp.backend == "cpp" and a_cpp.zlbin == "/tmp/m5.zlbin" and a_cpp.kv_mode == "zl2"

    a_build = parser.parse_args(["build", "--cuda-arch", "120a", "-j", "8"])
    assert a_build.cuda_arch == "120a" and a_build.jobs == 8

    # End-to-end `zerolattice pack` + `zerolattice pack --verify` via CLI
    st_dir = tmp_path / "shards"
    st_dir.mkdir()
    save_file({"b00.norm": np.ones((8,), dtype=np.float32)}, str(st_dir / "model-00001-of-00001.safetensors"))
    out_zlbin = tmp_path / "cli_out.zlbin"
    assert cli_main(["pack", "--safetensors-dir", str(st_dir), "--out", str(out_zlbin)]) == 0
    assert cli_main(["pack", "--verify", str(out_zlbin)]) == 0

    # Regression guard: Dockerfile must never enable expandable_segments (Appendix A Landmine #2)
    repo_root = Path(__file__).resolve().parent.parent
    dockerfile_txt = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    assert "expandable_segments" not in dockerfile_txt
    assert "zerolattice_cpp/" in dockerfile_txt and "engine_v3/" in dockerfile_txt

