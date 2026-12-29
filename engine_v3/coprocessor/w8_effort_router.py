"""W8 — CCD1 ONNX INT8 (reduce_range=True for Zen 3!) Effort Router (0% VRAM)."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

TIERS: tuple[str, ...] = ("low", "high", "max")
_ROUTER_CORES: set[int] = {10, 11, 26, 27}

# Solo Zero-Truncation budgets (aligned to engine_v3/server/app.py)
TIER_BUDGETS: dict[str, tuple[int, int, int]] = {
    "low": (8192, 2048, 2048),    # max_tokens, think_budget, answer_reserve
    "high": (32768, 16384, 8192),
    "max": (65536, 32768, 16384),
}

_ERR_RE = re.compile(r"(traceback|exception|error:|segfault|assertion|xid|panic|fail(?:ed|ure)?|bug|crash)", re.I)
_MULTI_RE = re.compile(r"(across|multiple files|refactor|repo|codebase|migrate|all modules|end-to-end|subsystem)", re.I)
_ARCH_RE = re.compile(r"(architect|design|prove|derivation|kernel|cuda|race condition|deadlock|optimize|roofline|verify)", re.I)
_DIFF_RE = re.compile(r"(diff|patch|git |commit|pr |branch|pytest|unit test)", re.I)
_SIMPLE_RE = re.compile(r"^(hi|hello|ping|status|what is|summarize|translate|format|list|rename|typo|one-line)\b", re.I)


@dataclass
class EffortDecision:
    tier: str
    max_tokens: int
    think_budget: int
    answer_reserve: int
    spawn_4branch: bool
    confidence: float
    latency_ms: float
    probs: dict[str, float]


def extract_features(prompt: str, *, has_json_schema: bool = False, tool_count: int = 0) -> np.ndarray:
    """Extract 12 normalized prompt complexity features in <0.05 ms."""
    s = prompt.strip()
    n_chars = len(s)
    tok_est = n_chars / 4.0
    lines = s.count("\n") + 1
    fences = s.count("```") / 2.0
    errs = len(_ERR_RE.findall(s))
    multis = len(_MULTI_RE.findall(s))
    archs = len(_ARCH_RE.findall(s))
    diffs = len(_DIFF_RE.findall(s))
    qmarks = s.count("?")
    simple = 1.0 if (_SIMPLE_RE.search(s) and n_chars < 220 and errs == 0 and archs == 0) else 0.0
    return np.array(
        [
            min(tok_est / 4000.0, 4.0),
            min(n_chars / 12000.0, 4.0),
            min(lines / 120.0, 4.0),
            min(fences / 4.0, 4.0),
            min(errs / 4.0, 4.0),
            min(multis / 4.0, 4.0),
            min(archs / 4.0, 4.0),
            min(diffs / 4.0, 4.0),
            min(qmarks / 4.0, 4.0),
            min(tool_count / 8.0, 4.0),
            1.0 if has_json_schema else 0.0,
            simple,
        ],
        dtype=np.float32,
    )


def _train_compact_mlp() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train deterministic 12->32->3 MLP for coding-agent effort routing."""
    rng = np.random.default_rng(20260401)
    xs: list[np.ndarray] = []
    ys: list[int] = []

    def _add(n: int, lo: list[float], hi: list[float], label: int) -> None:
        arr = rng.uniform(lo, hi, size=(n, 12)).astype(np.float32)
        xs.append(arr)
        ys.extend([label] * n)

    # low (0): short, simple, no errors/arch/multi-file
    _add(300, [0.00, 0.00, 0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], [0.08, 0.10, 0.08, 0.0, 0.1, 0.0, 0.0, 0.1, 0.3, 0.2, 1.0, 1.0], 0)
    _add(200, [0.00, 0.00, 0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.05, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 1.0, 0.0], 0)
    # high (1): single-file bug fix, moderate context, diff/test or error
    _add(400, [0.04, 0.05, 0.04, 0.0, 0.2, 0.0, 0.0, 0.2, 0.0, 0.1, 0.0, 0.0], [0.45, 0.45, 0.50, 1.0, 1.0, 0.25, 0.3, 1.0, 0.5, 0.8, 1.0, 0.0], 1)
    _add(150, [0.05, 0.06, 0.05, 0.25, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0], [0.35, 0.35, 0.35, 1.0, 0.2, 0.25, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0], 1)
    # max (2): multi-file refactor, kernel/arch/race/deadlock, long context + errors
    _add(400, [0.15, 0.15, 0.15, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0], [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.0, 1.0, 2.0, 1.0, 0.0], 2)
    _add(200, [0.03, 0.03, 0.03, 0.0, 0.25, 0.25, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 1.5, 1.5, 2.0, 2.0, 1.5, 0.5, 1.0, 0.0, 0.0], 2)

    X = np.concatenate(xs, axis=0)
    y = np.array(ys, dtype=np.int64)
    W1 = (rng.standard_normal((12, 32)) * 0.25).astype(np.float32)
    b1 = np.zeros(32, dtype=np.float32)
    W2 = (rng.standard_normal((32, 3)) * 0.25).astype(np.float32)
    b2 = np.zeros(3, dtype=np.float32)
    lr = 0.08
    n = float(len(X))
    for _ in range(350):
        h_pre = X @ W1 + b1
        h = np.maximum(0.0, h_pre)
        logits = h @ W2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=1, keepdims=True)
        dlogits = probs.copy()
        dlogits[np.arange(len(X)), y] -= 1.0
        dlogits /= n
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ W2.T
        dh[h_pre <= 0.0] = 0.0
        dW1 = X.T @ dh
        db1 = dh.sum(axis=0)
        W2 -= lr * (dW2 + 1e-4 * W2)
        b2 -= lr * db2
        W1 -= lr * (dW1 + 1e-4 * W1)
        b1 -= lr * db1
    return W1, b1, W2, b2


def build_and_quantize_router_onnx(out_dir: str | Path) -> Path:
    """Export FP32 MLP to ONNX and dynamically quantize to INT8 with reduce_range=True (Zen 3 safe!)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    fp32_path = od / "w8_effort_fp32.onnx"
    int8_path = od / "w8_effort_int8_rr.onnx"
    W1, b1, W2, b2 = _train_compact_mlp()

    inp = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 12])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])
    inits = [
        numpy_helper.from_array(W1, "W1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(W2, "W2"),
        numpy_helper.from_array(b2, "b2"),
    ]
    nodes = [
        helper.make_node("Gemm", ["features", "W1", "b1"], ["h_pre"]),
        helper.make_node("Relu", ["h_pre"], ["h"]),
        helper.make_node("Gemm", ["h", "W2", "b2"], ["logits"]),
    ]
    graph = helper.make_graph(nodes, "w8_effort_router", [inp], [out], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(fp32_path))

    # LANDMINE #12: reduce_range=True is MANDATORY on Zen 3 AVX2 to prevent VPMADDUBSW saturation!
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        reduce_range=True,
    )
    return int8_path


class EffortRouter:
    """CPU-only ONNX INT8 (reduce_range=True) router pinned to CCD1 (0% VRAM)."""

    def __init__(self, model_path: str | Path, *, pin_ccd1: bool = True, intra_threads: int = 4) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            self.model_path = build_and_quantize_router_onnx(self.model_path.parent)
        if pin_ccd1 and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, _ROUTER_CORES)
            except OSError:
                pass
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_threads)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.active_providers = list(self.sess.get_providers())
        assert self.active_providers == ["CPUExecutionProvider"], f"Unexpected provider: {self.active_providers}"

    def route(self, prompt: str, *, has_json_schema: bool = False, tool_count: int = 0) -> EffortDecision:
        t0 = time.perf_counter_ns()
        feat = extract_features(prompt, has_json_schema=has_json_schema, tool_count=tool_count).reshape(1, 12)
        logits = self.sess.run(["logits"], {"features": feat})[0][0]
        logits = logits - float(np.max(logits))
        ex = np.exp(logits)
        probs = ex / float(np.sum(ex))
        idx = int(np.argmax(probs))
        tier = TIERS[idx]
        conf = float(probs[idx])
        max_tok, think_b, ans_r = TIER_BUDGETS[tier]
        spawn_4 = bool(tier == "max" and conf >= 0.55 and (feat[0, 4] > 0.0 or feat[0, 5] > 0.0 or feat[0, 7] > 0.0))
        ms = (time.perf_counter_ns() - t0) / 1e6
        return EffortDecision(
            tier=tier,
            max_tokens=max_tok,
            think_budget=think_b,
            answer_reserve=ans_r,
            spawn_4branch=spawn_4,
            confidence=round(conf, 4),
            latency_ms=round(ms, 4),
            probs={TIERS[i]: round(float(probs[i]), 4) for i in range(3)},
        )
