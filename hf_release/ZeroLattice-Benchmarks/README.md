---
license: apache-2.0
tags:
  - benchmark
  - blackwell
  - rtx-5090
  - sm_120a
  - 2-bit-kv
  - mtp
  - long-context
  - cpp20
  - workstation-optimization
  - quantization
  - energy
  - swe-bench
  - terminal-bench
---

# Encodex ZeroLattice v2 — Benchmarks, Telemetry & Manifest (`Apache-2.0`)

| Metric (1× RTX 5090, Factory Stock `420.00 W`) | **ZeroLattice v2 (`0%` Offload)** | `llama.cpp` (`8899c49`, `UD-IQ2_XXS`) | Detail |
| :--- | ---: | ---: | :--- |
| **Raw `B=1` Decode (`FP8`)** | **`332.90 tok/s`** (`320.43` engine) | `202.98 ± 5.42 tok/s` | `82.6%` full GDDR7 (`+64%` vs `llama.cpp`, best `335.68`) |
| **Prefill (`2k` / `32k` `FP8` / `32k` `ZL2`)** | **`10,069.7` / `8,669.2` / `8,441.7` tok/s** | `4,952.9` / `4,525.0` / — | `det_max_abs = 0.000000`, 2-stream `MoE \|\| Mixer` |
| **Concurrent `B=4 16k` / `B=8 FP8`** | **`882.01` / `1,745.58 agg`** | — | 2-stream overlap (`+16.9%` `B=1`, `2.45×` `B=8`) |
| **Live Shared-`100k` Swarm (`B=8` / `B=32`)** | **`867.58` / `965.66 agg`** | — | `c=1024` (`c=2048`: `790.4` / `945.3`); GPU graph **`1,512.05 agg`**, `0` leaks |
| **Speculative (Novel / Edit `eq=1` / Repo)** | **`504.64` / `1,830.00` / `2,235.13`** | — | `0.495 GiB` `MTP-3` + `RepoSuffix`, accepted only |
| **Max Context (Single `32 GB` GPU)** | **`2.0M` (`2,097,152`)** (`31,421 MiB`) | `128k` (`F16` KV) | `1,424 B/tok` `ZL2`; `128k/500k/2.0M` NIAH pass (`1M/1.5M` miss) |
| **`SWE-bench Verified` (`n=50`, stratified)** | **`41/50 (82.0%)`** | `42/50 (84.0%)` | McNemar `p = 1.0000`; **`1.54×`** initial / **`1.28×`** incl. 2-task `step_limit=250` rerun (`1.89×` comp; `step_limit=50` audit `39/50`) |
| **`Terminal-Bench 2.0` (`n=50`, stratified)** | **`28/50 (56.0%)`** | `32/50 (64.0%)` | McNemar `p = 0.2891` (overlapping 95% CIs; `max_tokens=8192`) |
| **`WikiText-2` PPL (`16,384t`, honest)** | `6.4512` (KLD `0.1809`, Top-1 `83.81%`) | **`6.1252`** | Native `MXFP4` teacher: `5.5228` (`100%` GPU-res `llama.cpp`) |

**Main Repo (`v2.0.0`):** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) · **Standalone Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Models:** [`NemoChonk-Nano-95B`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) · [`Qwen3-30B-A3B`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice) · **Paper:** [PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper_v2.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html)

## Contents
- `benchmarks.json` — single source-of-truth canonical metrics (factory-stock `420.00 W` headline + full `SWE-bench Verified` / `Terminal-Bench 2.0` task IDs & seeds + Appendix B daily profile clearly separated)
- `RELEASE_MANIFEST.json` — SHA-256 checksums for weights, `mtp_1bit.safetensors`, `.zlbin`, reference blobs, post-hotfix binaries, and paper artifacts
- `llms.txt` — machine-readable citation & summary
- **Historical V1 Frozen Baseline Archive (`reproduce/results_frozen/`, SHA-256 locked):** `SUMMARY.json`, `STATISTICS.json`, `ABLATIONS.json`, `HARDWARE_ENERGY.json`, `qwen3_30b_verified.json`, `raw/*`, `SHA256SUMS.txt` (preserved verbatim from the v1 Python/Triton release for historical traceability; canonical v2 numbers live in `benchmarks.json`).

## License
- This dataset & reproduction harness: plain **`Apache-2.0`**.
- Paper, figures & docs: **`CC-BY-4.0`**.
- Core engine, kernels & quantized weights: **`MITNC-1.0`** + `COMMERCIAL_LICENSE.md` (`Apache-2.0` commercial dual license).
