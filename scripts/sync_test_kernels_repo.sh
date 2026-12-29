#!/usr/bin/env bash
set -euo pipefail

# Sync canonical sm_120a CUDA/PTX kernels & headers from ZeroLattice/zerolattice_cpp/
# into the standalone EncodexLabs/zerolattice_test_kernels repository.
# Usage: bash scripts/sync_test_kernels_repo.sh [SRC_ZLCPP] [DST_REPO]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC="${1:-${ROOT_DIR}/zerolattice_cpp}"
DST="${2:-${ROOT_DIR}/../zerolattice_test_kernels}"

if [[ ! -d "${SRC}/kernels" || ! -d "${SRC}/include" || ! -d "${SRC}/src" ]]; then
  echo "ERROR: Invalid source zerolattice_cpp directory: ${SRC}" >&2
  exit 1
fi

mkdir -p "${DST}/include" "${DST}/kernels" "${DST}/src" "${DST}/tests"

for hdr in zl_arena.h zl_config.h zl_kernels.h zl_telemetry.h; do
  cp "${SRC}/include/${hdr}" "${DST}/include/${hdr}"
done

for kf in zl_cuda_common.cuh zl_decode_dense.cu zl_decode_moe.cu zl_gdp_dsa_zl2.cu \
          zl_lm_shortlist.cu zl_mtp_1bit.cu zl_prefill.cu zl_spec_verify.cu; do
  cp "${SRC}/kernels/${kf}" "${DST}/kernels/${kf}"
done

for sf in prefill_workspace.cpp telemetry.cpp zlbin_loader.cpp zl_runtime_helpers.cpp; do
  cp "${SRC}/src/${sf}" "${DST}/src/${sf}"
done

# Copy canonical reference test verbatim as a library entry when invoked with --refs
cp "${SRC}/tests/test_kernels.cpp" "${DST}/tests/test_kernels_refs.cpp"

# Sanity check: zero datacenter-only sm_100 instructions in executable kernel code (ignoring // comments)
if grep -rnE "tcgen05|tmem\.ld|tmem\.st" "${DST}/kernels/" | grep -vE ':[0-9]+:\s*//' >/dev/null 2>&1; then
  echo "ERROR: Forbidden sm_100 tcgen05/TMEM instruction detected in synced kernels!" >&2
  exit 2
fi

echo "SYNC_OK: ${SRC} -> ${DST}"
