#!/usr/bin/env bash
set -euo pipefail

# Encodex ZeroLattice v2 — Workstation Bootstrap Check & Package Helper (Apache-2.0)
# Safe read-only check by default; pass --install-apt to install system build dependencies.

DO_INSTALL=0
[[ "${1:-}" == "--install-apt" ]] && DO_INSTALL=1

echo "=== ZeroLattice v2 Host Preflight ==="
echo "Kernel: $(uname -r)"
echo "CPU:    $(lscpu | awk -F: '/Model name/ {sub(/^ +/,"",$2); print $2; exit}')"
echo "RAM:    $(free -h | awk '/Mem:/ {print $2 " total, " $7 " avail"}')"
echo "HugeTLB: $(awk '/HugePages_Total|Hugepagesize/ {print $1, $2, $3}' /proc/meminfo | tr '\n' ' ')"
echo ""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,power.limit,memory.total,temperature.gpu --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found"
fi
echo ""
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -n 1
else
  echo "WARNING: nvcc not found (install CUDA 13.x toolkit matching nvidia-open)"
fi

if [[ "${DO_INSTALL}" -eq 1 ]]; then
  echo ""
  echo "Installing build & Tier-3 dependencies via apt..."
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build pkg-config \
    liburing-dev liblmdb-dev libxxhash-dev libblake3-dev \
    systemd-zram-generator bubblewrap ripgrep fd-find numactl
fi

echo "Done. Review docs/END_TO_END_OPTIMIZATION.md before modifying GRUB, power limits, or apt-mark holds."
