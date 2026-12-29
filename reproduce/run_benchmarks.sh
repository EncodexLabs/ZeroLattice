#!/usr/bin/env bash
set -euo pipefail

# Encodex ZeroLattice v2 — Stock 420W Benchmark Reproduction Wrapper (Apache-2.0)
# Usage: bash reproduce/run_benchmarks.sh [--zlbin /path/to/zerolattice_m5.zlbin] [--refs /path/to/m07_engine_refs.bin] [--llama-bench /path/to/llama-bench --gguf /path/to/model.gguf]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ZLBIN="${ZLBIN:-}"
REFS="${REFS:-}"
OUT_JSON="${OUT_JSON:-/tmp/zl_v2_engine_race.json}"
LLAMA_BENCH="${LLAMA_BENCH:-}"
GGUF="${GGUF:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --zlbin) ZLBIN="$2"; shift 2 ;;
    --refs) REFS="$2"; shift 2 ;;
    --out) OUT_JSON="$2"; shift 2 ;;
    --llama-bench) LLAMA_BENCH="$2"; shift 2 ;;
    --gguf) GGUF="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "=== ZeroLattice v2 Stock 420W Benchmark Suite ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,power.limit,clocks.gr,clocks.mem,temperature.gpu --format=csv,noheader
fi
echo "IMPORTANT: Disable any silicon overclock/undervolt service first so headline benchmarks run at factory-stock 420.00 W clocks."

if [[ -n "${ZLBIN}" && -x "${ROOT_DIR}/zerolattice_cpp/build/zerolattice_profile" ]]; then
  "${ROOT_DIR}/zerolattice_cpp/build/zerolattice_profile" --zlbin "${ZLBIN}"
elif [[ -n "${ZLBIN}" ]]; then
  echo "[skip] Build zerolattice_cpp/ first (bash reproduce/build_zerolattice.sh) to run zerolattice_profile."
fi

if [[ -n "${REFS}" && -x "${ROOT_DIR}/zerolattice_cpp/build/zerolattice_test_engine" ]]; then
  "${ROOT_DIR}/zerolattice_cpp/build/zerolattice_test_engine" --mode all "${REFS}" "${OUT_JSON}"
else
  echo "[skip] Pass --refs <m07_engine_refs.bin> after building zerolattice_cpp/ to run C++20 engine benchmarks."
fi

if [[ -n "${LLAMA_BENCH}" && -n "${GGUF}" ]]; then
  "${LLAMA_BENCH}" -m "${GGUF}" -ngl 999 -fa 1 -p 512,2048,8192 -n 128 -r 3 -o json
else
  echo "[skip] Pass --llama-bench <bin> --gguf <model> to run matched llama.cpp comparisons."
fi
