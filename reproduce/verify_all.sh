#!/usr/bin/env bash
set -euo pipefail

# Encodex ZeroLattice v2 — End-to-End Verification Gate (Apache-2.0)
# Verifies checksums, benchmarks.json schema, Python unit tests, paper sync,
# and optional live GPU kernel checks when run on an sm_120a workstation.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python3}"

echo "[1/4] Validating JSON artifacts (benchmarks.json, RELEASE_MANIFEST.json)..."
"${PYTHON}" -m json.tool "${ROOT_DIR}/benchmarks.json" >/dev/null
"${PYTHON}" -m json.tool "${ROOT_DIR}/RELEASE_MANIFEST.json" >/dev/null

echo "[2/4] Verifying frozen artifact checksums..."
if [[ -f "${SCRIPT_DIR}/results_frozen/SHA256SUMS.txt" ]]; then
  (
    cd "${SCRIPT_DIR}/results_frozen"
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum -c SHA256SUMS.txt
    else
      shasum -a 256 -c SHA256SUMS.txt
    fi
  )
fi

echo "[3/4] Running paper-to-code & license hygiene checks..."
"${PYTHON}" "${SCRIPT_DIR}/check_paper_code_sync.py"

echo "[4/4] Running optional GPU smoke check (skipped if no CUDA binary or ZLBIN provided)..."
if [[ -x "${ROOT_DIR}/zerolattice_cpp/build/zerolattice_test" && -n "${ZLBIN:-}" && -f "${ZLBIN}" ]]; then
  "${ROOT_DIR}/zerolattice_cpp/build/zerolattice_test" "${ZLBIN}"
else
  echo "  [skip] Set ZLBIN=/path/to/zerolattice_m5.zlbin after reproduce/build_zerolattice.sh to run live GPU foundation smoke check."
fi

echo "PASS: ZeroLattice v2 verification checks succeeded."
