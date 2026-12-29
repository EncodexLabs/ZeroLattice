#!/usr/bin/env bash
set -euo pipefail

# Encodex ZeroLattice — One-Command Paper & Artifact Reproduction Runner (Apache-2.0)
# Verifies frozen SHA256 integrity, regenerates all publication figures from benchmarks.json,
# and runs automated paper-to-code & license alignment checks.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python3}"

echo "[1/3] Regenerating ZeroLattice publication vector PDF & PNG figures from benchmarks.json..."
"${PYTHON}" "${ROOT_DIR}/paper/generate_figures.py"

echo "[2/3] Validating JSON artifacts, frozen SHA256 checksums, paper alignment & licenses..."
PYTHON="${PYTHON}" bash "${SCRIPT_DIR}/verify_all.sh"

echo "[3/3] Reproduction summary:"
echo "  Canonical metrics: ${ROOT_DIR}/benchmarks.json"
echo "  Paper PDF / HTML5: ${ROOT_DIR}/paper/ZeroLattice_Paper.pdf & ${ROOT_DIR}/paper/index.html"
echo "  Frozen initial Python/Triton archive scripts (optional, output to reproduce/generated/v1/):"
echo "    ${PYTHON} ${SCRIPT_DIR}/make_tables.py && ${PYTHON} ${SCRIPT_DIR}/make_figures.py"
echo "PASS: ZeroLattice figures and verification checks reproduced cleanly."
