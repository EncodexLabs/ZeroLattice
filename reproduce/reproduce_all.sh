#!/usr/bin/env bash
set -euo pipefail

# Encodex ZeroLattice — One-Command Paper Reproduction Runner (Apache-2.0)
# Rebuilds every LaTeX macro, table, and publication figure from results_frozen/
# and verifies SHA256 integrity + paper-to-code alignment.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python3}"

echo "[1/4] Verifying SHA256 checksums of frozen benchmark artifacts..."
(
  cd "${SCRIPT_DIR}/results_frozen"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS.txt
  else
    shasum -a 256 -c SHA256SUMS.txt
  fi
)

echo "[2/4] Generating LaTeX macros & tables from frozen JSONs..."
"${PYTHON}" "${SCRIPT_DIR}/make_tables.py"

echo "[3/4] Generating vector PDF & 300-DPI PNG figures (fig1..fig5)..."
"${PYTHON}" "${SCRIPT_DIR}/make_figures.py"

echo "[4/4] Running automated paper-to-code alignment check..."
"${PYTHON}" "${SCRIPT_DIR}/check_paper_code_sync.py"

echo "PASS: All tables, figures, and integrity checks reproduced cleanly from ${SCRIPT_DIR}/results_frozen/."
