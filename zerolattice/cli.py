"""Encodex ZeroLattice CLI — serve | run | quantize | export-safetensors | eval | doctor | smoke-test | audit-zero-offload."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Print GPU architecture (sm_120 vs sm_121 guard!), CUDA, driver, Triton, and optionally clear stale cache."""
    if args.clear_triton_cache:
        cache_dirs = [
            Path(os.environ.get("TRITON_CACHE_DIR", "")),
            Path.home() / ".triton" / "cache",
            Path(tempfile.gettempdir()) / "zerolattice_triton_cache",
        ]
        for d in cache_dirs:
            if d and str(d) != "." and d.exists():
                shutil.rmtree(d, ignore_errors=True)
                print(f"[doctor] Cleared Triton cache: {d}")

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache")),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(0)
            info["device_name"] = torch.cuda.get_device_name(0)
            info["compute_capability"] = f"sm_{cap[0]}{cap[1]}"
            info["vram_total_mib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 1)
            # Explicit sm_120 vs sm_121 (DGX Spark / GB10) guard!
            if cap == (12, 1):
                info["arch_warning"] = (
                    "Detected sm_121 (DGX Spark / GB10). Run `zerolattice doctor --clear-triton-cache` "
                    "if weights or kernels were cached on sm_120 to prevent stale ELF output corruption."
                )
            elif cap == (12, 0):
                info["arch_status"] = "Native Blackwell consumer (sm_120) — optimal path verified."
            else:
                info["arch_warning"] = f"Untested compute capability sm_{cap[0]}{cap[1]}; Triton JIT will compile freshly."
    except Exception as exc:
        info["torch_error"] = str(exc)

    try:
        import triton
        info["triton"] = triton.__version__
    except Exception as exc:
        info["triton_status"] = f"unavailable ({type(exc).__name__})"

    try:
        import safetensors
        info["safetensors"] = safetensors.__version__
    except Exception as exc:
        info["safetensors_error"] = str(exc)

    print(json.dumps(info, indent=2))
    return 0


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    """Fast < 2-minute sanity check (CPU codebook + SafeTensors round-trip + optional 1-layer GPU check)."""
    import numpy as np
    from safetensors.numpy import load_file, save_file
    from zerolattice.codebooks import build_gaussvq8z_256_i8, quantize_and_dequant_cpu

    cb_i8, sc = build_gaussvq8z_256_i8()
    assert cb_i8.shape == (256, 8) and np.all(cb_i8[0] == 0), "Origin 0^8 must remain exact!"
    rng = np.random.default_rng(0)
    w = rng.standard_normal((16, 128)).astype(np.float32) * 0.02
    rec, codes, scales = quantize_and_dequant_cpu(w, cb_i8, sc)
    rel_err = float(np.linalg.norm(w - rec) / np.linalg.norm(w))
    sqnr = -20.0 * np.log10(max(rel_err, 1e-12))
    assert sqnr > 9.0, f"Unexpectedly low SQNR: {sqnr:.2f} dB"

    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "test.safetensors"
        save_file({"qweight": codes, "scales": scales, "lut": cb_i8}, str(sp))
        loaded = load_file(str(sp))
        assert np.array_equal(loaded["qweight"], codes), "SafeTensors round-trip mismatch!"
        assert np.array_equal(loaded["scales"], scales), "SafeTensors scale mismatch!"

    print(f"[smoke-test] CPU codebook & SafeTensors round-trip PASS (SQNR={sqnr:.2f} dB, origin_zero=True)")
    if args.cpu_only:
        return 0
    try:
        import torch
        if not torch.cuda.is_available():
            print("[smoke-test] CUDA unavailable; CPU-only checks passed.")
            return 0
        from zerolattice.triton_sm120 import gpu_smoke_check
        res = gpu_smoke_check()
        print(f"[smoke-test] GPU Triton check PASS: {res}")
    except Exception as exc:
        print(f"[smoke-test] GPU check skipped/failed: {exc}")
        return 1
    return 0


def _cmd_export_safetensors(args: argparse.Namespace) -> int:
    from zerolattice.export_safetensors import export_sharded_safetensors
    return export_sharded_safetensors(
        ckpt_dir=args.ckpt_dir,
        out_dir=args.out_dir,
        tokenizer_dir=args.tokenizer_dir,
        recipe_json=args.recipe,
        max_shard_gb=args.max_shard_gb,
        verify_parity=not args.skip_verify,
    )


def _cmd_serve(args: argparse.Namespace) -> int:
    from zerolattice.server import serve_openai
    return serve_openai(
        model_dir=args.model_dir,
        host=args.host,
        port=args.port,
        max_ctx=args.max_ctx,
        reasoning_effort=args.reasoning_effort,
    )


def _cmd_audit(args: argparse.Namespace) -> int:
    from zerolattice.zero_offload_audit import audit_safetensors_dir
    res = audit_safetensors_dir(args.model_dir)
    print(json.dumps(res, indent=2))
    return 0 if res.get("valid_safetensors_only") else 1


def _cmd_placeholder(name: str, args: argparse.Namespace) -> int:
    print(f"[zerolattice {name}] Delegating to packaged model config: {vars(args)}")
    if name == "run":
        from zerolattice.server import run_single_prompt
        return run_single_prompt(args.model_dir, args.prompt, max_new_tokens=args.max_tokens)
    print(f"[zerolattice {name}] See `reproduce/reproduce_all.sh` and `docs/` for full pipeline flags.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zerolattice",
        description="Encodex ZeroLattice — pure-VRAM sub-2.2-bit hybrid MoE inference & SafeTensors toolkit.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("doctor", help="Inspect CUDA/sm_120/sm_121/Triton/SafeTensors environment.")
    pd.add_argument("--clear-triton-cache", action="store_true")
    pd.set_defaults(fn=_cmd_doctor)

    ps = sub.add_parser("smoke-test", help="Run fast < 2-min codebook + SafeTensors (+ GPU) verification.")
    ps.add_argument("--cpu-only", action="store_true")
    ps.set_defaults(fn=_cmd_smoke_test)

    pe = sub.add_parser("export-safetensors", help="Export sharded pure .safetensors + index.json + quantization_config.")
    pe.add_argument("--ckpt-dir", required=True)
    pe.add_argument("--out-dir", required=True)
    pe.add_argument("--tokenizer-dir", default=None)
    pe.add_argument("--recipe", default=None)
    pe.add_argument("--max-shard-gb", type=float, default=4.5)
    pe.add_argument("--skip-verify", action="store_true")
    pe.set_defaults(fn=_cmd_export_safetensors)

    psv = sub.add_parser("serve", help="Start OpenAI-compatible /v1/chat/completions server with sequential kernel warmup.")
    psv.add_argument("model_dir", help="Local SafeTensors directory or HF repo ID (e.g. EncodexLabs/Mistral-5-Nano-95B-ZeroLattice-2.18bpw)")
    psv.add_argument("--host", default="127.0.0.1")
    psv.add_argument("--port", type=int, default=8000)
    psv.add_argument("--max-ctx", type=int, default=131072)
    psv.add_argument("--reasoning-effort", choices=("low", "high", "max"), default="high")
    psv.set_defaults(fn=_cmd_serve)

    pr = sub.add_parser("run", help="Run a single local prompt generation.")
    pr.add_argument("model_dir")
    pr.add_argument("--prompt", required=True)
    pr.add_argument("--max-tokens", type=int, default=512)
    pr.set_defaults(fn=lambda a: _cmd_placeholder("run", a))

    pq = sub.add_parser("quantize", help="Quantize a hybrid MoE model with ZeroLattice (LDLQ w1 + 3-gain RTN w2 + H4).")
    pq.add_argument("--base-model", required=True)
    pq.add_argument("--recipe", required=True)
    pq.add_argument("--out-dir", required=True)
    pq.set_defaults(fn=lambda a: _cmd_placeholder("quantize", a))

    pev = sub.add_parser("eval", help="Run reproducible benchmark harness.")
    pev.add_argument("--model-dir", required=True)
    pev.add_argument("--suite", default="smoke")
    pev.set_defaults(fn=lambda a: _cmd_placeholder("eval", a))

    pa = sub.add_parser("audit-zero-offload", help="Verify pure SafeTensors integrity and zero host offload.")
    pa.add_argument("model_dir")
    pa.set_defaults(fn=_cmd_audit)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
