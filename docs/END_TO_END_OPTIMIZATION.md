# End-to-End Optimization — Universal Linux AI Workstation Playbook

> **30-Second Summary**
> - **What this playbook covers:** A hardware-portable 9-phase Linux optimization guide and 14 permanent OS/GPU landmines for turning any single-GPU workstation (`32 GB` RTX 5090 up to `96 GB` RTX PRO 6000) into a deterministic inference appliance.
> - **Quantization & VRAM baseline:** Fits a `95.2B` hybrid MoE at **`2.18 bpw`** (`27.44 GiB` packed VRAM, `0%` CPU offload) inside a `420.00 W` longevity cap (`<= 65 °C`), pairing default lossless **`FP8` KV (`<= 128k`)** with opt-in **`ZL2` KV (`1,424 B/tok`, `500k–2.0M` & swarms)**.
> - **Whole-machine wins beyond GPU kernels:** Headless Linux + zero-PyTorch C++20 reclaims `+1.3–2.7 GiB` VRAM, `28 GiB HugeTLB` surges DDR4 swaps `3.41×` to `19.72 GB/s`, `io_uring O_DIRECT` reloads cold `500k` NVMe slabs in `114.28 ms`, and `CCD1` co-processors (`W1–W10`) offload non-matrix work at `0.0 MiB` GPU VRAM.
> - **Strict benchmark hygiene:** Keeps stock `420.00 W` clocks (`NO -lmc`) for all public headlines while isolating the UUID-keyed daily efficiency profile (`15,401 MHz`, `1,669.55 GB/s`, `10/10` SHA-256 parity) to Appendix B.

> The hardware-portable blueprint for turning **any** Linux GPU workstation — from a single `32 GB` RTX 5090 (`64 GB` DDR4) to a **`96 GB` RTX PRO 6000 Blackwell (`256 GB` DDR5)** or multi-GPU node — into a deterministic, maxed-out inference appliance at `$0/token`.
> **Companion:** [`MODEL_ADAPTATION_GUIDE.md`](MODEL_ADAPTATION_GUIDE.md) handles swapping the **model** (~10% plug-in). This guide handles maxing out the **whole machine** from bare metal up.

---

## The 4 Whole-Machine Laws

1. **Measure → Roofline → Attack → Verify → Graveyard:** Never guess. Capture real `nsys`/`ncu` timelines, compute the speed-of-light, test **one change at a time**, revert anything that does not measurably win or adds jitter, and log every killed hypothesis in [`GRAVEYARD.md`](GRAVEYARD.md) (`G001–G055`).
2. **Kill OS, Framework & Scheduler Overhead Before Writing Assembly:** Moving off WDDM + Python/PyTorch to headless Linux + C++20 reclaimed `+1.4–2.7 GiB` VRAM, eliminated `2 s` TDR resets, and doubled throughput before micro-kernel tweaks. Fixing `PAGE_CAP_BUCKETS` (`32→544`) and `fast_tail_` admission beat hand-tuned prefetching by **`10×`**.
3. **Amdahl's Law Inversion:** Once the GPU runs `333–1,800+ tok/s`, cold prefill, repo indexing, JSON grammar, and serial tests eat **`50%–93%`** of wall time. Move non-matrix work asynchronously onto idle CPU chiplets, `HugeTLB` RAM, and direct-I/O NVMe at **`0.0 MiB` GPU VRAM**.
4. **Zero Hardware Lock-In:** Express RAM cages as **% of `MemTotal`**, read topology via `lscpu -e` + `/sys/bus/pci/devices/<gpu>/numa_node`, query `persistingL2CacheMaxSize`, bind clock offsets to **GPU UUID**, and key NVMe slabs by `BLAKE3(weights || quant || kv_codec || tokenizer || parent || tokens)`.

---

## The 9-Phase Playbook (Execute In Order)

### Phase 1 — Bare-Metal Linux, Cooling & Longevity Floor
- Minimal headless Ubuntu LTS (mask `sleep`, `suspend`, `hibernate`, `hybrid-sleep`), rescue partitions unmounted.
- `nvidia-open` (mandatory on Blackwell+) + matching CUDA toolkit + `nvidia-persistenced`.
- BIOS: enable `Resizable BAR`, add `pcie_aspm=off` to GRUB, disable unstable XMP/DOCP (`3000 MT/s` rock-solid beats random bit-flips).
- Longevity power cap (`systemd`): **`70–75%`** of VBIOS max (`420 W` on RTX 5090; `~450–500 W` on RTX PRO 6000) — sustained load `<= 65 °C` (`<= 78 °C` hard abort).
- Network & CPU: `performance` governor (`amd-pstate-epp`/`intel_pstate`), `/etc/sysctl.d/99-zerolattice-net.conf` (`fq`, `bbr`, `tcp_notsent_lowat=16384`, `16 MB` buffers, `tcp_slow_start_after_idle=0`), firewall (`ufw`) locked to LAN/VPN mesh only.

### Phase 2 — Hardware Fingerprint & Golden Baseline
Record GPU UUID, `sm_XX`, SM count, L2 bytes, active CUDA load P-state (`nvidia-smi -q -d CLOCK,PERFORMANCE` — RTX 5090 runs CUDA in `P1`, controlled via `P0` NVML offsets!), device copy GB/s, PCIe H2D/D2H GB/s, **CPU-direct NVMe lane** (`lspci -tv`: always `M.2_1`, never chipset `M.2_2`!), `CCD`/`NUMA` map, and immutable greedy SHA-256 baseline hashes.

### Phase 3 — Roofline Forensics (See [`ROOFLINE_FORENSICS.md`](ROOFLINE_FORENSICS.md))
Audit bytes/token (discovering `87.7%` non-MoE active traffic!), compute `active_bytes / measured_bw_gbps`, capture `nsys --cuda-graph-trace=node` + scoped `ncu` metrics, and compare **live HTTP vs pure CUDA graph** to catch scheduler/bucket cliffs immediately.

### Phase 4 — Compression, Context & Speculation
32-prompt fragility X-ray, Zipf Hot-VIP protection, `w2` Trap #31 probe, Dual-Profile KV (`FP8` default `<= 128k` + `2.15 bpw ZL2` for `500k–2.0M` & swarms, `G049`), compressed native `MTP-3` (`0.495 GiB` `1.125 bpw` RHT-128) + `RepoSuffixStore`/`HotSAM` + exact `0.0` GDP rollback + opt-in `dspark` (`G054`).

### Phase 5 — Zero-PyTorch C++20 Runtime & `sm_120a` Kernels
Eliminate Python/PyTorch from the hot path (`422 MiB` RSS, `3.0–3.5 s` boot, `+1.3 GiB` VRAM reclaimed), deploy 2-stream `MoE || (Mixer + Shared)` CUDA graphs, lossless Cauchy-Schwarz `lm_head` shortlist, register-resident `384`-thr norms, `PAGE_CAP_BUCKETS`, `fast_tail_` co-batching, and `chunk_size=2048`. Verify independently via standalone `EncodexLabs/zerolattice_test_kernels`.

### Phase 6 — 3-Tier Memory (`VRAM → HugeTLB RAM → Direct NVMe`)
- `HugeTLB 2 MiB` pool (`~40–50%` of `MemTotal`): `mmap(MAP_HUGETLB)` → `cudaHostRegister(<=1 GiB)` → `IORING_REGISTER_BUFFERS(<=1 GiB)` → **`19.72 GB/s` FP8 (`3.41×`) / `14.67 GB/s` ZL2 (`2.79×`)**.
- Safety cage: `/dev/shm` `~3%`, `OverlayFS tmpfs` `~10%`, `zstd zram` `~12.5%` (`page-cluster=0`, `swappiness=100`), `OOMScoreAdjust=-900`, `sandbox.slice` (`AllowedCPUs=<CCD1>`).
- Tier-3 NVMe: pre-allocated fixed `10 GiB` raw uncompressed slabs on `M.2_1` with `io_uring O_DIRECT` + `LMDB` → **`114.28 ms` (`6.49 GB/s`)** cold `500k` reload.

### Phase 7 — `CCD1` CPU Co-Processor Stack (`W1–W10`, `0.0 MiB` VRAM for `W8–W10`)
- **`W1`** 3-Zone prompt boundary (`99.41%` diff hit, `25.1×`)
- **`W2`** `io_uring O_DIRECT` fixed NVMe slabs + idle warmup (`114.28 ms` cold `500k`)
- **`W3`** `RepoSuffixStore` (`12.39 B/tok`, `0.02 µs`) + `HotSAM` (`0.28 µs`) → `2,235.13 tok/s` exact-continuation verifier replay ceiling (`test_w3_w4.cpp`, `eq=1`)
- **`W4`** GPU vocab bitmask (`0.40 µs` CPU, `1.86 µs` GPU) → `567.04 tok/s` JSON Jump-Forward (`3.29×`); Python `llguidance` Tekken V15 (`20.92 µs` median)
- **`W5`** Raw-buffer `XXH3_128`/`BLAKE3` (`0.155 ms` C++ / `0.057 ms` Py for `1M` tok)
- **`W6`** 4-slot `OverlayFS-on-tmpfs` + `bwrap --unshare-net` (`12.2–15.9 ms` launch, `0.23 ms` reset)
- **`W7`** 2-thread read-only tool-arg prefetcher (`0.12 ms` Tier-A hit, `mtime`-gated)
- **`W8`** ONNX INT8 effort router (**`reduce_range=True` on Zen 3!**, `0.0827 ms`, `0.0 MiB` VRAM)
- **`W9`** Hybrid repo brain (`BLAKE3` + `tree-sitter` + `Tantivy` + `FastEmbed` + `FlashRank`): `sync2 = 7.33 ms`, queries `48.25–52.14 ms`, `0.0 MiB` VRAM
- **`W10`** Async `nice -n 19` CPU `llama.cpp` librarian (`Qwen3-1.7B-Q4_K_M`, `33.80 tok/s`, `0.0 MiB` VRAM)

### Phase 8 — UUID-Keyed 5-Gate Silicon Tuning (Daily Profile — Appendix B Only!)
Never use tuned clocks for apples-to-apples public paper headlines — keep a 1-command `systemd` toggle (`systemctl stop/start rtx5090-silicon-tune`).
1. Calibrate active compute P-state (`P1` via `P0` offsets) & NVML mem offset unit scale (`scale=2` DDR).
2. Monotonic GDDR7 BW ladder (`bw_ratio >= 0.90` catches silent ECC retry before crashes) + `-300` to `-500 MHz` derate.
3. Fixed-watt core V/F undervolt ladder (`-lgc 180,<max_cap>`, preserving idle `P8` ~15–18 W) + `-50 MHz` derate.
4. 5-Gate soak: BW ratio, `30-min` full-VRAM hammer (`49,682` passes, `0` errs), TensorCore `gpu_burn -tc -m 90%` (**redirect stdout to a log file, NEVER un-drained `subprocess.PIPE`!**), kernel+engine suite (`det=0.0`), `10/10` live SHA-256 parity == stock.

### Phase 9 — Paired 1-Year Freeze & Preservation Lock
Apply **paired** `apt-mark hold` across kernel + headers + `nvidia-open` + CUDA toolkit together (`63` packages) + `50unattended-upgrades` blacklist — **never** partial holds! Run `RELEASE_MANIFEST.json` SHA-256 lock + clean `/tmp`.

---

## Scaling Blueprint — `RTX 5090 (32 GB / 64 GB)` → `RTX PRO 6000 (96 GB / 256 GB)`

| Subsystem | RTX 5090 (`32 GB` / `64 GB` DDR4) | **RTX PRO 6000 Blackwell (`96 GB` / `256 GB` DDR5)** | Auto-Scale Formula |
| :--- | :--- | :--- | :--- |
| **VRAM & Power Cap** | `32 GiB` · `420 W` (`70%`) | **`96 GiB` ECC · `~450–500 W`** (`75–83%`) | `0.70–0.80 × max_vbios_w` |
| **PCIe Link** | PCIe 4.0 x16 (`28.3 GB/s`) | **PCIe 5.0 x16 (`~56–60 GB/s`)** | Probe H2D/D2H |
| **`HugeTLB 2 MiB`** | `28 GiB` (`14,336` pages) | **`112–128 GiB` (`57k–65k` pages)** | `~45%` of `MemTotal` |
| **`SuffixDecoding`** | `6 GiB` (`~500M` tok) | **`24–32 GiB` (`~2B–3B` tok)** | `~10–12%` of `MemTotal` |
| **`OverlayFS tmpfs`** | `6 GiB` (`4` slots) | **`24 GiB` (`8–16` slots)** | `~10%` of `MemTotal` |
| **`/dev/shm` & `zram`** | `2 GiB` / `8 GiB` | **`8 GiB` / `32 GiB`** | `~3%` / `~12.5%` |
| **CPU / NUMA** | `CCD0` GPU · `CCD1` sidecars | PCIe-local NUMA node for GPU feeder | `pci/<gpu>/numa_node` |

---

## The 14 Permanent Landmines (Never Repeat)

1. **NEVER run `--lock-memory-clocks` (`-lmc`) on Blackwell `nvidia-open`:** `-16% to -20%` drop + ~140 W wasted.
2. **NEVER mix `PYTORCH_ALLOC_CONF=expandable_segments:True` with CUDA Graphs:** VMM remapping triggers `SIGABRT`.
3. **NEVER use `isolcpus`, `nohz_full`, `mitigations=off`, or disable Zen C-states:** Breaks peripherals and Precision Boost 2.
4. **NEVER set `CUDA_DEVICE_MAX_CONNECTIONS=1` on a single GPU:** Kills 2-stream overlap.
5. **NEVER set `NVreg_EnableGpuFirmware=0` or run partial `apt-mark hold`:** GSP is mandatory; partial holds break DKMS.
6. **NEVER use NVIDIA GDS (`cuFile`) on consumer GeForce:** Falls back silently to slow POSIX bounce buffers.
7. **NEVER use file-level `CacheBlend`/`HYPIC` on recurrent `GDP` layers:** Corrupts Layers 1–39 Householder state.
8. **NEVER run `LZ4`/`Zstd` on entropy-saturated `2.15 bpw` VQ KV snapshots:** `~1.00×` ratio; wastes 70% RAM BW.
9. **NEVER pass `cudaHostAlloc()` to `io_uring O_DIRECT`:** Fails `-EFAULT`/`-EINVAL`. Use `mmap(MAP_HUGETLB)` → `cudaHostRegister` → `IORING_REGISTER_BUFFERS`.
10. **NEVER do extending `O_DIRECT` writes on `ext4`:** Triggers JBD2 stalls; pre-allocate fixed slabs.
11. **NEVER run CPU neural drafts or offload layers over DDR4:** `10–50×` slower than on-GPU `MTP-3`.
12. **NEVER run ONNX INT8 on Zen 3 without `reduce_range=True`:** Missing AVX-VNNI causes overflow slowdowns.
13. **NEVER put Tier-3 NVMe in chipset-shared `M.2_2` or leave `/dev/shm`/`tmpfs` uncapped.**
14. **NEVER wrap long-running `gpu_burn`/stress tests in un-drained `subprocess.PIPE`:** Linux's `64 KB` pipe buffer deadlocks silently while burning the GPU! Always redirect stdout/stderr to a log file.

---

## License

Documentation in `docs/` is released under **CC-BY-4.0** (`PAPER_LICENSE`).
