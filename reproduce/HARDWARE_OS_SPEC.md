# Hardware & OS Reference Spec — ZeroLattice v2 (`reproduce/`)

Reproduces all headline factory-stock `420 W` numbers on a single consumer Blackwell workstation:

| Subsystem | Reference Spec (`v2.0.0`) | Portable Rule |
| :--- | :--- | :--- |
| **GPU** | `1× NVIDIA GeForce RTX 5090` (`sm_120a`, `170` SMs, `96 MiB` L2, `32,607 MiB` GDDR7) | Any `sm_120a` GPU (`32–96 GB`); re-run `nsys`/`ncu` sweep on new SM counts |
| **Power Cap** | **`420.00 W`** (`systemd`, `70%` of `600 W` max VBIOS) | `0.70–0.80 × max_vbios_w`; **never** use `-lmc` on Blackwell `nvidia-open` |
| **Clocks (Headline)** | Factory stock (`13,801 MHz` GDDR7, `P0_gpc=0`, `P0_mem=0`) | Daily `420 W` profile lives strictly in Appendix B |
| **Driver / CUDA** | `nvidia-open 620.70.10` · `CUDA 13.5.79` (`nvcc -arch=sm_120a`) | `nvidia-open` mandatory on Blackwell+; **paired** `apt-mark hold` |
| **OS / Kernel** | `Ubuntu 26.04.1 LTS` · Linux `7.0.0-48-generic` (headless) | Mask sleep/suspend/hibernate; `pcie_aspm=off` in GRUB |
| **CPU / Topology** | `AMD Ryzen 9 5950X` (`16C/32T`: `CCD0` `0-7,16-23`, `CCD1` `8-15,24-31`) | Query `lscpu -e` + PCIe-local `numa_node` |
| **RAM / Swap / Cage** | `64 GB` DDR4 (`3000 MT/s` non-XMP) · `28 GiB` `HugeTLB 2 MiB` · `8 GiB` `zstd zram` · `6 GiB` `tmpfs` · `2 GiB` `/dev/shm` | Auto-scale as % of `MemTotal` (`45%` HugeTLB, `10%` tmpfs, `3%` shm, `12.5%` zram) |
| **NVMe Tier-3** | CPU-direct `M.2_1` (`Crucial P5 Plus`, `ext4`, `O_DIRECT` fixed `10 GiB` slabs) | Check `lspci -tv`; never use chipset-shared `M.2_2` |
| **Compiler / Deps** | `g++ 15.2`, `cmake 4.2`, `ninja`, `liburing-dev`, `liblmdb-dev`, `libxxhash-dev`, `libblake3-dev` | `-O3 -std=c++20 -march=native -flto=auto`, no `--use_fast_math` |
| **License** | `reproduce/` is plain **`Apache-2.0`** | Core engine/weights: `MITNC-1.0` + `COMMERCIAL_LICENSE.md` |
