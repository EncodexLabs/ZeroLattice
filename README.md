# Encodex ZeroLattice v2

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

[![Release: v2.0.0](https://img.shields.io/badge/Release-v2.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v2.0.0)
[![Engine & Weights: MITNC-1.0](https://img.shields.io/badge/Engine%20%26%20Weights-MITNC--1.0-blue)](LICENSE)
[![Commercial: Apache-2.0](https://img.shields.io/badge/Commercial-Apache--2.0%20dual-0369A1)](COMMERCIAL_LICENSE.md)
[![Repro & Eval: Apache-2.0](https://img.shields.io/badge/reproduce%2F-Apache--2.0-green)](reproduce/LICENSE)
[![Paper & Docs: CC-BY-4.0](https://img.shields.io/badge/Paper%20%26%20Docs-CC--BY--4.0-lightgrey)](PAPER_LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685996.svg)](https://doi.org/10.5281/zenodo.25685996)

![ZeroLattice v2 vs llama.cpp Stock 420 W Shootout](paper/figures/fig1_throughput_shootout.png)

**Full-stack single-GPU inference systems for 95.2B hybrid MoE `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano) at 2.0M context on one 32 GB consumer RTX 5090 — zero PyTorch, `0%` host weight offload, `420.00 W` longevity cap.**

**Paper:** [PDF (`ZeroLattice_Paper_v2.pdf`)](paper/ZeroLattice_Paper_v2.pdf) · [HTML5 Web Edition](paper/index.html) · [arXiv LaTeX Bundle](paper/arxiv_zerolattice_v2.tar.gz) · **Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Weights & Dataset:** [`huggingface.co/EncodexLabs`](https://huggingface.co/EncodexLabs) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

---

## 7 Genuine Systems Breakthroughs

1. **2-Stream `MoE || (GDP/DSA Mixer + Shared)` CUDA-Graph Overlap:** `+16.9%` bit-exact `B=1`, `2.45×` `B=8` (`1,745.58 agg` stock), `max_abs = 0.000000` (`PDL` kept OFF, see `docs/GRAVEYARD.md#G048`).
2. **Mathematically Lossless 2-Stage Cauchy-Schwarz `lm_head` Shortlist:** `NVFP4_g16` + conservative FP16 row error norm (`0.259 ms`, `KL = 3.25e-12` FP64, zero greedy/`min_p` divergence; `lm_stage2` `107.8 → 30.8 µs`).
3. **`C1_VQ2_All` `2.15 bpw` Rotated Sparse DSA KV (`1,424 B/tok`) + Dual-Profile `FP8 ↔ ZL2` Routing:** Fits `2.0M` (`2,097,152`, `31,421 MiB`) and `3×500k` distinct sessions on one 32 GB GPU while defaulting `<= 128k` coding/tools to lossless `FP8`.
4. **`0.495 GiB` `1.125 bpw` RHT-128 `MTP-3` + `RepoSuffixStore`/`HotSAM` + Exact `0.0` GDP Rollback:** `3.54×` drafter shrink (pure pickle-free `mtp_1bit.safetensors`), `504.64` novel / `1,830.00` code edit (`eq=1`) / `2,235.13` cross-file repo edit, opt-in 2-stage `DSpark` (`313.51 → 350.74` hard C++).
5. **Standalone Zero-PyTorch `sm_120a` C++20 Runtime (`zerolattice_cpp/`):** `422.02 MiB` RSS, `~3.5 s` boot, `+1.3 GiB` VRAM reclaimed, OpenAI Chat + Responses + Tekken v15 tools + MCP 2.x + coalesced SSE.
6. **Blackwell Roofline & Scheduler Co-Design:** Fine-grained `PAGE_CAP_BUCKETS` (`882.01 agg` `B=4 16k`), co-batched `fast_tail_` admission (`+81.2%` live `100k` swarm → `867.58 agg`), and register-resident `384`-thr norm fusion (`332.90` `B=1`, `82.6%` GDDR7).
7. **Ten-Subsystem Workstation Co-Processor Architecture:** `28 GiB HugeTLB` (`19.72 GB/s` FP8 swaps, `3.41×`), `io_uring O_DIRECT` fixed NVMe slabs (`114.29 ms` cold `500k` reload), `CCD0/CCD1` isolation (`0.0 MiB` GPU VRAM for effort router, hybrid repo brain, and CPU librarian).

---

## Quickstart (Build C++20 Runtime & Verify Kernels)

```bash
# 1. Host preflight & optional apt build deps (liburing, lmdb, xxhash, blake3)
bash reproduce/bootstrap_host.sh

# 2. Build standalone zero-PyTorch sm_120a C++20 engine (requires CUDA 13.x + RTX 5090 / sm_120a)
bash reproduce/build_zerolattice.sh

# 3. Verify frozen checksums, JSONs, licenses & paper alignment (works on CPU too)
bash reproduce/verify_all.sh
```

For standalone kernel verification **without model weights (`0.28 s`)**: use [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) (`./build/test_kernels --synthetic` & `./build/negative_controls`).

---

## Public Academic Quality & Head-to-Head Agentic Coding (Stock `420.00 W`)

| Benchmark | Result (ZeroLattice v2) | Baseline / Notes |
| :--- | ---: | :--- |
| `AIME 2025` (`avg@16`, `30×16 = 480`) | **`93.33%`** (`448/480`) | 95% CI `[90.74, 95.24]`, `maj@16 = 29/30`, `pass@16 = 30/30`, `0` cutoffs |
| `LiveCodeBench v6` Hidden (`avg@3`, all `175`) | **`89.33%`** (`469/525`) | **`19,611` private tests**, CI `[86.4, 91.69]`; Easy `100%`, Med `96.2%`, Hard `79.2%` |
| `SWE-bench Verified` (`n=50`, 12 repos, stratified) | **`41/50 (82.0%)`** | `llama.cpp`: `42/50 (84.0%)`, McNemar `p = 1.0000`, **`1.54×`** initial / **`1.28×`** incl. 2-task `step_limit=250` rerun (`step_limit=50` audit: `39/50`) |
| `Terminal-Bench 2.0` (`n=50`, 16 cats, stratified) | **`28/50 (56.0%)`** | `llama.cpp`: `32/50 (64.0%)`, McNemar `p = 0.2891` (overlapping CIs, `max_tokens=8192`) |
| `OpenAI-MRCR` (`20/30` context-bounded `<=128k`) | **`19/20 (95.0%)`** | `284.31 tok/s` (`ZL2`: `15/20`; `10` prompts `>128k` excluded from `128k` FP8) |
| `BFCL v3` (`300`: `120` simple / `90` mult / `90` par) | **`278/300 (92.7%)`** | `0` JSON parse fails, `10/10` live Tekken v15 tool round-trips |
| `MATH-500 L5` (`54/134` slice, Hendrycks/SymPy) | **`52/54 (96.3%)`** | Raw regex: `38/54`; matches `ZL2` (`52/54`) |
| `NIAH` (`ZL2` `chunk=2048`, post-hotfix `53a841b`) | **`128k`/`500k`/`2.0M` PASS** | `1M`/`1.5M` miss; `3×500k` `1/3` unpartitioned (`31,565 MiB`) vs earlier `chunk=1024` `1.0M` PASS & `3×500k` `3/3` |
| 25-Min Chaotic Production Soak | **`10/10` gates** | `3,382` reqs, `0` errs, `0` leaks, `0.0 MiB` steady drift, `65.42 °C` |

> *Transparency:* `FrontierCode 2.0`, `SWE-Atlas`, and `Terminal-Bench 4.1 (AA)` are closed Artificial Analysis leaderboards unavailable for local execution (upstream Mistral `MXFP4` model-card references logged in `benchmarks.json`). Our earlier 82-task internal suite (`16/82` dev-overlap) is demoted to an *Internal CI Smoke Test* (`76/82` non-spec / `75/82` spec).

---

## Documentation Monograph (`docs/`, `CC-BY-4.0`)

- [`docs/END_TO_END_OPTIMIZATION.md`](docs/END_TO_END_OPTIMIZATION.md) — Universal 9-Phase Linux AI Workstation Playbook (`RTX 5090 → RTX PRO 6000 96 GB / 256 GB DDR5`, 14 landmines)
- [`docs/HOW_WE_BUILT_IT.md`](docs/HOW_WE_BUILT_IT.md) — Chronological engineering progression from Python/Triton to zero-PyTorch C++20
- [`docs/ARCHITECTURE_END_TO_END.md`](docs/ARCHITECTURE_END_TO_END.md) — Packing → CUDA graphs → 3-tier memory → spec rollback → HTTP/SSE/MCP
- [`docs/ROOFLINE_FORENSICS.md`](docs/ROOFLINE_FORENSICS.md) — `nsys` / `ncu` Blackwell methodology & live-vs-GPU gap audits
- [`docs/GRAVEYARD.md`](docs/GRAVEYARD.md) — 55 killed hypotheses (`G001–G055`) with exact measured numbers
- [`docs/MODEL_ADAPTATION_GUIDE.md`](docs/MODEL_ADAPTATION_GUIDE.md) — The ~10% plug-in adapter for new MoE / hybrid-SSM / Transformer models

---

## Prior Art, Limitations & Smart License Split

- **Prior Art:** Credits **QuIP**, **QuIP#**, and **QTIP** for Randomized Hadamard Transforms, Block-LDLQ, and 8D vector codebooks. The exact-zero `0^8` slot headline is retired transparently (causal ablation: replacing `0^8 → 1^8` shifted `lastKL` by `-0.02251` and Top-1 by `+3.13 pp`).
- **Scope (`v2.0.0`):** Text/code-only — the 30-layer Pixtral vision tower is untouched on disk and its loader is deferred to **`v2.1`**. On `WikiText-2`, 100% GPU-resident `llama.cpp UD-IQ2_XXS` (`-ngl 999 -fa 1 -np 1 -c 131072`, `n_cpu_moe=0`, `F16` KV; `Q8_0` KV quantization could alter VRAM/speed) achieves lower PPL (`6.1252` vs `6.4512`; native `MXFP4`: `5.5228`). NVIDIA's hardware-locked `420.00 W` moving-average board power cap permits brief `<1 s` `432–438 W` polling spikes while `max_power_limit_w = 420.0 W` stays locked. C++20 `JsonGrammarGuide` enforces JSON syntax + ordered required keys only (full-CFG typing lives in Python `llguidance`).
- **Appendix B Daily Efficiency Profile (NOT headline):** UUID-keyed `420 W` `+250 / +1,600 MHz` (`15,401 MHz`), **`1,669.55 GB/s`** GDDR7, `B=1` `343.25`, `B=4` `1,001.64`, `B=8` `1,829.88`, `ZL2` edit `1,839.3`, `10/10` live SHA-256 == stock.
- **License Split:** Core engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), kernels & weights: **[`MITNC-1.0`](LICENSE)** + **[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)** (`Apache-2.0` commercial dual license via `chafik.moucharaf@encodex.ai`) + **Mistral 5 Ecosystem Open-Weight License** notice (`2026 - Mistral`). `reproduce/` & `tests/`: plain **[`Apache-2.0`](reproduce/LICENSE)**. `paper/` & `docs/`: **[`CC-BY-4.0`](PAPER_LICENSE)**.

## Citation

```bibtex
@article{moucharaf2026zerolatticev2,
  title   = {ZeroLattice v2: Full-Stack Single-GPU Inference Systems for 95B Hybrid MoE Models at 2M Context on One RTX 5090},
  author  = {Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush},
  year    = {2026},
  version = {2.0.0},
  doi     = {10.5281/zenodo.25685996},
  url     = {https://github.com/EncodexLabs/ZeroLattice}
}
```
