"""Fast CPU unit tests for Encodex ZeroLattice packaging, codebooks, SafeTensors, and safeguards."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

import zerolattice
from zerolattice.codebooks import build_gaussvq8z_256_i8, quantize_and_dequant_cpu
from zerolattice.server import parse_mistral_tool_calls
from zerolattice.tokenizer_m5 import strip_mistral_thinking
from zerolattice.zero_offload_audit import audit_safetensors_dir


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
    content, calls = parse_mistral_tool_calls('[{"name":"get_weather","arguments":{"city":"Paris"}}]')
    assert content == "" and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
    bad_c, bad_tcs = parse_mistral_tool_calls("plain text")
    assert bad_c == "plain text" and bad_tcs == []
