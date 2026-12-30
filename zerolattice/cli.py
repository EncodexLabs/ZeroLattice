"""Encodex ZeroLattice CLI — build | pack | serve | run | export-safetensors | eval | doctor | smoke-test | audit-zero-offload | quantize."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model_dir",
        nargs="?",
        default=None,
        help="Local SafeTensors directory or HF repo ID (e.g. EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw).",
    )
    parser.add_argument(
        "--model",
        dest="model_opt",
        default=None,
        help="Same as positional model_dir (supported for copy-paste flag compatibility).",
    )


def _resolve_model_arg(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    pos = args.model_dir
    opt = args.model_opt
    if pos and opt and pos != opt:
        parser.error(f"Conflicting model arguments: positional={pos!r} vs --model={opt!r}.")
    chosen = opt or pos
    if not chosen:
        parser.error("Model path or HF repo ID is required (pass positional model_dir or --model <id>).")
    return str(chosen)


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Print GPU architecture (sm_120 vs sm_121 guard!), CUDA, driver, Triton, and optionally clear stale cache."""
    if args.clear_triton_cache:
        raw_env = os.environ.get("TRITON_CACHE_DIR", "").strip()
        candidates: list[Path] = []
        if raw_env:
            candidates.append(Path(raw_env))
        candidates.extend([
            Path.home() / ".triton" / "cache",
            Path(tempfile.gettempdir()) / "zerolattice_triton_cache",
        ])
        seen: set[Path] = set()
        for d in candidates:
            resolved = d.expanduser().resolve(strict=False)
            if resolved in seen:
                continue
            seen.add(resolved)
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
                print(f"[doctor] Cleared Triton cache: {d}", file=sys.stderr)

    repo_root = Path(__file__).resolve().parent.parent
    cpp_bin = repo_root / "zerolattice_cpp" / "build" / "zerolattice_server"
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache")),
        "cpp_server_binary": str(cpp_bin),
        "cpp_server_built": cpp_bin.is_file(),
        "nvcc": shutil.which("nvcc") or "not found",
        "cmake": shutil.which("cmake") or "not found",
        "ninja": shutil.which("ninja") or "not found",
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
    except ModuleNotFoundError:
        info["torch_status"] = "not installed (zero-PyTorch C++20 mode; install `.[triton]` for legacy Python/Triton)"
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


def _cmd_build(args: argparse.Namespace) -> int:
    """Compile the standalone zero-PyTorch C++20 sm_120a runtime via reproduce/build_zerolattice.sh."""
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "reproduce" / "build_zerolattice.sh"
    if not script.exists():
        print(f"[zerolattice build] Missing build script: {script}", file=sys.stderr)
        return 2
    bash = shutil.which("bash")
    if not bash:
        print("[zerolattice build] `bash` is required.", file=sys.stderr)
        return 2
    env = {**os.environ, "CMAKE_CUDA_ARCHITECTURES": args.cuda_arch}
    if args.jobs:
        env["JOBS"] = str(args.jobs)
    cmd = [bash, str(script)]
    if args.src:
        cmd.append(str(args.src))
    if args.build_dir:
        if not args.src:
            cmd.append(str(repo_root / "zerolattice_cpp"))
        cmd.append(str(args.build_dir))
    return int(subprocess.run(cmd, env=env, check=False).returncode)


def _cmd_pack(args: argparse.Namespace) -> int:
    """Pack sharded SafeTensors into ZLBN v1 (.zlbin) or verify an existing .zlbin."""
    script = Path(__file__).resolve().parent.parent / "scripts" / "pack_zlbin.py"
    if not script.exists():
        print(f"[zerolattice pack] Missing packer script: {script}", file=sys.stderr)
        return 2
    cmd = [sys.executable, str(script)]
    if args.verify:
        cmd.extend(["--verify", str(args.verify)])
    else:
        if not args.safetensors_dir or not args.out:
            print("[zerolattice pack] Pass --verify <file.zlbin> OR --safetensors-dir <dir> --out <file.zlbin>.", file=sys.stderr)
            return 2
        cmd.extend(["--safetensors-dir", str(args.safetensors_dir), "--out", str(args.out)])
        if args.mtp:
            cmd.extend(["--mtp", str(args.mtp)])
        if args.shortlist:
            cmd.extend(["--shortlist", str(args.shortlist)])
    return int(subprocess.run(cmd, check=False).returncode)


def _cmd_serve(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    backend = getattr(args, "backend", "auto")
    zlbin = getattr(args, "zlbin", None)
    model_arg = args.model_opt or args.model_dir
    if args.model_dir and args.model_opt and args.model_dir != args.model_opt:
        parser.error(f"Conflicting model arguments: positional={args.model_dir!r} vs --model={args.model_opt!r}.")

    use_cpp = backend == "cpp" or (
        backend == "auto" and (bool(zlbin) or (bool(model_arg) and str(model_arg).endswith(".zlbin")))
    )
    if use_cpp:
        repo_root = Path(__file__).resolve().parent.parent
        os.environ.setdefault("LAB_ROOT", str(repo_root))
        os.environ["ZEROLATTICE_HOST"] = str(args.host)
        os.environ["ZEROLATTICE_PORT"] = str(args.port)
        os.environ["ZEROLATTICE_MAX_CTX"] = str(args.max_ctx)
        os.environ["ZEROLATTICE_KV_MODE"] = str(getattr(args, "kv_mode", "fp8"))
        if zlbin:
            os.environ["ZEROLATTICE_ZLBIN"] = str(zlbin)
        elif model_arg and str(model_arg).endswith(".zlbin"):
            os.environ["ZEROLATTICE_ZLBIN"] = str(model_arg)
        if model_arg and not str(model_arg).endswith(".zlbin"):
            os.environ["ZEROLATTICE_MODEL_DIR"] = str(model_arg)
        if getattr(args, "cpp_bin", None):
            os.environ["ZEROLATTICE_CPP_BIN"] = str(args.cpp_bin)
        if getattr(args, "api_key", None):
            os.environ["ZEROLATTICE_API_KEY"] = str(args.api_key)
        from engine_v3.server.app import main as engine_v3_main
        return int(engine_v3_main())

    from zerolattice.server import serve_openai
    model_dir = _resolve_model_arg(parser, args)
    return serve_openai(
        model_dir=model_dir,
        host=args.host,
        port=args.port,
        max_ctx=args.max_ctx,
        reasoning_effort=args.reasoning_effort,
    )


def _cmd_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from zerolattice.server import run_single_prompt
    model_dir = _resolve_model_arg(parser, args)
    return run_single_prompt(model_dir, args.prompt, max_new_tokens=args.max_tokens)


def _cmd_eval(args: argparse.Namespace) -> int:
    """Run the real SHA256-verified `reproduce/` harness and optional SafeTensors checkpoint audit."""
    if args.model_dir:
        from zerolattice.zero_offload_audit import audit_safetensors_dir
        audit_res = audit_safetensors_dir(args.model_dir)
        print(json.dumps(audit_res, indent=2))
        if not audit_res.get("valid_safetensors_only"):
            return 1
        if args.suite == "audit":
            return 0

    if args.suite == "audit":
        print("[zerolattice eval] --suite audit requires --model-dir <path>.", file=sys.stderr)
        return 2

    repro_script = Path(__file__).resolve().parent.parent / "reproduce" / "reproduce_all.sh"
    if not repro_script.exists():
        print(f"[zerolattice eval] Could not locate reproduction harness at {repro_script}.", file=sys.stderr)
        return 2

    bash = shutil.which("bash")
    if not bash:
        print("[zerolattice eval] `bash` is required to execute reproduce/reproduce_all.sh.", file=sys.stderr)
        return 2

    print(f"[zerolattice eval] Running reproduction harness ({args.suite}): {repro_script}", flush=True)
    repro_env = {**os.environ, "PYTHON": sys.executable}
    proc = subprocess.run([bash, str(repro_script)], env=repro_env, check=False)
    return int(proc.returncode)


def _cmd_quantize(args: argparse.Namespace) -> int:
    print(
        "[zerolattice quantize] Not yet bundled as a standalone CLI in v1.0.0 (roadmap: v1.1).\n"
        "  v1.0.0 ships the complete C++20 sm_120a & Python inference runtime (`zerolattice_cpp/`, `serve`, `run`),\n"
        "  pure SafeTensors export/audit (`export-safetensors`, `audit-zero-offload`), CPU-tested quantization\n"
        "  primitives (`zerolattice.ldlq`, `zerolattice.heal`, `zerolattice.codebooks`), frozen recipes (`recipes/`),\n"
        "  and the SHA256-verified reproduction harness (`zerolattice eval`).\n"
        f"  Requested args were: base_model={args.base_model!r}, recipe={args.recipe!r}, out_dir={args.out_dir!r}.",
        file=sys.stderr,
    )
    return 2


def _cmd_audit(args: argparse.Namespace) -> int:
    from zerolattice.zero_offload_audit import audit_safetensors_dir
    res = audit_safetensors_dir(args.model_dir)
    print(json.dumps(res, indent=2))
    return 0 if res.get("valid_safetensors_only") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zerolattice",
        description="Encodex ZeroLattice — pure-VRAM sub-2.2-bit hybrid MoE inference & SafeTensors toolkit.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("doctor", help="Inspect C++20 binary, CUDA/sm_120/sm_121, Triton, and SafeTensors environment.")
    pd.add_argument("--clear-triton-cache", action="store_true")
    pd.set_defaults(fn=_cmd_doctor)

    pb = sub.add_parser("build", help="Compile the standalone zero-PyTorch C++20 sm_120a runtime (Ninja/CMake).")
    pb.add_argument("--cuda-arch", default="120a", help="CUDA architecture target (default: 120a for RTX 5090).")
    pb.add_argument("--src", default=None, help="Override zerolattice_cpp source path.")
    pb.add_argument("--build-dir", default=None, help="Override CMake build output directory.")
    pb.add_argument("-j", "--jobs", type=int, default=None, help="Parallel compile jobs.")
    pb.set_defaults(fn=_cmd_build)

    ppk = sub.add_parser("pack", help="Pack SafeTensors shards into ZLBN v1 (.zlbin) or verify an existing .zlbin.")
    ppk.add_argument("--verify", default=None, help="Verify header + FNV-1a64 metadata checksum of an existing .zlbin.")
    ppk.add_argument("--safetensors-dir", default=None, help="Directory of sharded .safetensors files.")
    ppk.add_argument("--mtp", default=None, help="Optional mtp_1bit.safetensors path.")
    ppk.add_argument("--shortlist", default=None, help="Optional NVFP4 shortlist .safetensors path.")
    ppk.add_argument("--out", default=None, help="Output .zlbin path.")
    ppk.set_defaults(fn=_cmd_pack)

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

    psv = sub.add_parser("serve", help="Start OpenAI / Responses / MCP server (C++20 sm_120a engine_v3 or legacy Triton).")
    _add_model_args(psv)
    psv.add_argument("--backend", choices=("auto", "cpp", "triton"), default="auto")
    psv.add_argument("--zlbin", default=None, help="Path to packed .zlbin for the zero-PyTorch C++20 runtime.")
    psv.add_argument("--cpp-bin", default=None, help="Path to zerolattice_server binary (default: zerolattice_cpp/build/zerolattice_server).")
    psv.add_argument("--kv-mode", choices=("fp8", "zl2"), default="fp8")
    psv.add_argument("--api-key", default=None, help="Bearer API key for engine_v3 gateway (or set ZEROLATTICE_API_KEY).")
    psv.add_argument("--host", default="127.0.0.1")
    psv.add_argument("--port", type=int, default=8000)
    psv.add_argument("--max-ctx", type=int, default=131072)
    psv.add_argument("--reasoning-effort", choices=("low", "high", "max"), default="high")
    psv.set_defaults(fn=lambda a: _cmd_serve(a, psv))

    pr = sub.add_parser("run", help="Run a single local prompt generation.")
    _add_model_args(pr)
    pr.add_argument("--prompt", required=True)
    pr.add_argument("--max-tokens", type=int, default=512)
    pr.set_defaults(fn=lambda a: _cmd_run(a, pr))

    pq = sub.add_parser(
        "quantize",
        help="End-to-end quantization CLI (roadmap v1.1; v1.0.0 ships inference, export, frozen recipes & ldlq/heal primitives).",
    )
    pq.add_argument("--base-model", required=True)
    pq.add_argument("--recipe", required=True)
    pq.add_argument("--out-dir", required=True)
    pq.set_defaults(fn=_cmd_quantize)

    pev = sub.add_parser("eval", help="Run SHA256-verified reproduce/ harness (and optional SafeTensors audit).")
    pev.add_argument("--model-dir", default=None, help="Optional SafeTensors checkpoint directory to audit before repro.")
    pev.add_argument("--suite", choices=("repro", "smoke", "audit"), default="repro")
    pev.set_defaults(fn=_cmd_eval)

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
