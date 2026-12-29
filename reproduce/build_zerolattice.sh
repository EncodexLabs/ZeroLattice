#!/usr/bin/env bash
set -euo pipefail

# Encodex ZeroLattice v2 — Build Standalone C++20 sm_120a Runtime (Apache-2.0)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC="${1:-${ROOT_DIR}/zerolattice_cpp}"
BUILD="${2:-${ROOT_DIR}/zerolattice_cpp/build}"
JOBS="${JOBS:-$(nproc)}"

if [[ ! -d "${SRC}" ]]; then
  echo "ERROR: zerolattice_cpp source not found at ${SRC}" >&2
  exit 1
fi

export CUDACXX="${CUDACXX:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
export PATH="$(dirname "${CUDACXX}"):${PATH}"

cmake -S "${SRC}" -B "${BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-120a}"

cmake --build "${BUILD}" -j "${JOBS}"
echo "BUILD_OK: ${BUILD}"
ls -lh "${BUILD}"/zerolattice_* 2>/dev/null || true
