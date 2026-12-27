# Encodex ZeroLattice

**Sub-2.2-bit single-GPU inference for `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano, 95.2B hybrid MoE) — full 128k context, 0% host offload, `< 0.45` GPU-hour quantization on one RTX 5090.**

[![License: MITNC-1.0](https://img.shields.io/badge/Engine%20%26%20Weights-MITNC--1.0-blue)](LICENSE)
[![Eval Harness: Apache-2.0](https://img.shields.io/badge/reproduce%2F-Apache--2.0-green)](reproduce/LICENSE)
[![Paper: CC-BY-4.0](https://img.shields.io/badge/Paper%20%26%20Figures-CC--BY--4.0-lightgrey)](PAPER_LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685996.svg)](https://doi.org/10.5281/zenodo.25685996)
[![arXiv: Placeholder](https://img.shields.io/badge/arXiv-26XX.XXXXX-b31b1b)](#citation)

![Encodex ZeroLattice Pareto Frontier](paper/figures/fig1_pareto_frontier.png)

**Paper:** [ZeroLattice_Paper.pdf](paper/ZeroLattice_Paper.pdf) · **Zenodo DOI:** [10.5281/zenodo.25685996](https://doi.org/10.5281/zenodo.25685996) (concept: [10.5281/zenodo.25685994](https://doi.org/10.5281/zenodo.25685994)) · **arXiv:** `arxiv:26XX.XXXXX` *(placeholder until publication)* · **Weights & Dataset:** [huggingface.co/EncodexLabs](https://huggingface.co/EncodexLabs) · **Project Page:** [encodex.ai/zerolattice](https://encodex.ai/zerolattice)

---

## 3-Command Quickstart (Open WebUI / Cline / Roo Code)

```bash
git clone https://github.com/EncodexLabs/ZeroLattice && cd ZeroLattice && pip install -e .
zerolattice doctor --clear-triton-cache
zerolattice serve --model EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw --host 0.0.0.0 --port 8000
```

Plug `http://localhost:8000/v1` into **Open WebUI**, **Cline**, or **Roo Code** as any OpenAI-compatible endpoint. Both `--model <path-or-hf-id>` and positional `<path-or-hf-id>` are accepted; `zerolattice serve` auto-downloads pure `.safetensors` shards from Hugging Face when given a repo ID, runs sequential `warmup_kernels()` before binding the HTTP socket, supports **SSE streaming** (`"stream": true`), and encodes **multi-turn `messages`** preserving `system`, `user`, `assistant`, and `tool` roles (`preserve_thinking=True`).

> **Note:** Checkpoints ship strictly as **pure sharded `.safetensors`** (`7` shards, `26.79 GiB`, **`0` `.pt`/`.bin` pickle files**). On startup, `zero_offload_audit` verifies `cpu_tensors == 0` and zero disk offload.

### CLI Scope (`v0.1.0`)

| Command | Status in `v0.1.0` |
| --- | --- |
| `zerolattice doctor [--clear-triton-cache]` | Full — GPU / `sm_120` vs `sm_121` / Triton / SafeTensors check |
| `zerolattice smoke-test [--cpu-only]` | Full — codebook + SafeTensors round-trip (+ optional GPU check) |
| `zerolattice serve [--model] <id_or_dir>` | Full — OpenAI-compatible `/v1/chat/completions` with SSE streaming & multi-turn roles |
| `zerolattice run [--model] <id_or_dir> --prompt ...` | Full — single-prompt local generation |
| `zerolattice export-safetensors` / `audit-zero-offload` | Full — sharded pure SafeTensors export & zero-pickle / zero-offload audit |
| `zerolattice eval [--model-dir ...]` | Full — runs SHA256-verified `reproduce/reproduce_all.sh` (+ optional checkpoint audit) |
| `zerolattice quantize` | Roadmap **`v0.2.0`** (returns exit code `2` cleanly; `v0.1.0` includes frozen `recipes/` and CPU-tested `zerolattice.{ldlq,heal,codebooks}` primitives) |

---

## Headline Results — Mistral 5 Nano (95.2B / 6.7B active) on 1× RTX 5090

All ZeroLattice numbers are generated programmatically from SHA256-verified frozen artifacts in [`reproduce/results_frozen/`](reproduce/results_frozen/). Bracketed rival rows `[P]` cite verbatim published model cards/docs under their stated protocols.

| System | Size (GB) | Offload Mode | Quant (GPU-hr) | KLD↓ (corpus) | Top-1↑ (%) | AIME25↑ (%) | GPQA-D↑ (%) | LCB v6↑ (%) | Dec / PP (tok/s, short / 8k) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native MXFP4 | 58.10 | 2-tier RAM | -- | 0.0000 | 100.0 | 94.0 `[P]` | 89.6 `[P]` | 88.6 `[P]` | 3.3 / 232 |
| ISTA GSQ-RCO IQ2_XS `[P]` | 31.09 | 1.61 GB CPU emb | 24+† | N/T | N/T | 91.7 | 90.7 | 88.0 | N/T |
| ISTA GSQ-RCO IQ2_XXS `[P]` | 28.14 | 1.61 GB CPU emb | 24+† | N/T | N/T | 93.3 | 88.9 | 89.7 | N/T |
| Unsloth UD-IQ2_XXS `[P,L]` | 26.76 | 432 MiB CPU emb‡ | N/T | 0.2286 `[U]` | 81.8 `[U]` | N/T | N/T | N/T | **193.1 / 5,134** |
| Strata Compact `[P]` | 38.15 | 32 GB DDR5 RAM | N/T | 0.0418 `[G]` | 94.6 `[G]` | N/T | N/T | N/T | **242 / 3,840** |
| Strata Ultra `[P]` | 50.70 | 48 GB DDR5 RAM | N/T | 0.0097 `[G]` | 98.3 `[G]` | N/T | N/T | N/T | 214 / 2,935 |
| **Encodex ZeroLattice (Ours)** | **28.76** | **0% Pure VRAM** | **`< 0.45`** | **0.1809** `[W]` | **83.8** `[W]` | **96.7** `[S]` | **88.4** `[S]` | **93.1** `[PubT]` | 119.8 / 2,058 |

**Protocol & corpus footnotes (strict fairness):**
- `[W]` Full-vocab `WikiText-2` test (`16,384t`, `262,144` vocab vs. local native MXFP4: PPL `6.45` vs. `5.52`, Top-5 `97.81%`). `[U]` Unsloth Dynamic v3.1 vs. `UD-Q8_K_XL`. `[G]` Strata Golden-36 (`5,760t`).
- `[S]` Single-run pass@1 under official Mistral sampling (`temp=1.0, top_p=1.0, min_p=0.005, reasoning_effort=high`); 95% Wilson CIs: `AIME 2025` `[83.3, 99.4]%` (`29/30`, `fc=3`), `GPQA-D` `[83.2, 92.1]%` (`175/198`, `fc=28`). ISTA reports `avg@16` / `avg@3`.
- `[PubT]` `LiveCodeBench v6` **`public_test_cases`** (`test6.jsonl`, `2025-01-04..2025-04-06`, `163/175`, `fc=51/175 = 29.1%`: `47.1% ARC`, `35.3% ABC`, `17.6% CF`) vs. ISTA hidden-test `avg@3`.
- Additional ZeroLattice axes: `MATH-500` (strat200, Hendrycks/SymPy) = **`199/200 (99.5%)`** *(raw naive regex `152/200 = 76.0%` also archived)*, `HumanEval+` (official, `effort=low`) = **`151/164 (92.1%)`**, `BFCL v3` (greedy, `effort=low`) = **`282/300 (94.0%)`**, `OpenAI-MRCR` (greedy, max `58,830t`, `fc=75%` at `t_bud=256`) = **`19/20 (95.0%)`**, fresh `NIAH` (`4k–128k`, max `127,977t`, greedy) = **`15/15 (100%)`**.
- † GSQ datacenter cost (`arXiv:2604.18556`, 8× H200: ~10 h 8B / ~68 h 70B dense).
- ‡ Local `llama.cpp 3eb48dc7e` (`-ngl 999 -fa 1 -c 131072 -st --verbose`, exit `0`): `UD-IQ2_XXS` **fits 128k** at `26,928 MiB CUDA0` (`27,837 MiB` NVSMI) + `432 MiB CPU_Mapped` model buffer + `158.0 MiB CUDA_Host` compute buffer (`tg128=193.1`, `pp512=5,134 tok/s`).
- VRAM & energy (`1× RTX 5090`, `32,607 MiB` physical / `30,945 MiB` WDDM usable): steady 128k decode = **`29,599 MiB`** (`-609 MiB` under `30,208 MiB` target); **chunked-prefill plateau = `30,701–30,743 MiB`**. Decode `119.8 tok/s` (`2.27 J/tok`, `271.7 W`) short → **`110.1 tok/s`** (`2.72 J/tok`, `299.4 W`, `450.2 GB/s`, `TPOT p95 = 9.20 ms`) at 128k; prefill **`2,057.9 tok/s` (8k) / `1,804.2 tok/s` (128k)** (`23.4×` vs. `77.1 tok/s` baseline).

---

## Cross-Architecture Validation (`Qwen3-30B-A3B-Instruct-2507`)

Internal 82-task regression suite (`16/82` dev-overlap disclosed; recomputed strictly from per-task JSONs):

| System | GB | MoE bpw | /82 | Code | Math | Logic | Needle | lastKL | tok/s | NVSMI MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 Teacher (2-tier offload) | 61.07 | 16.00 | 70/82 | 22/25 | 24/25 | 13/20 | 11/12 | 0.0000 | 1.4 | 27,939 |
| `llama.cpp Q4_K_M (-fa on)` | 18.56 | -- | 69/82 | 21/25 | 24/25 | 13/20 | 11/12 | 0.0306 | 348.8 | 23,346 |
| `llama.cpp UD-IQ1_S (-fa on)` | 9.05 | -- | 60/82 | 17/25 | 22/25 | 12/20 | 9/12 | 0.7055 | 349.1 | 14,314 |
| ZeroLattice Sub9 (`e8_2b LDLQ+H4`) | 8.63 | 2.06 | 65/82 | 19/25 | 23/25 | 12/20 | 11/12 | 0.1751 | 98.8 | 21,791 |
| ZeroLattice Flagship (`TriaPrima LDLQ+H4`) | 10.70 | 2.63 | 68/82 | 21/25 | 23/25 | 13/20 | 11/12 | 0.1794 | 86.0 | 23,919 |

---

## Candid Limitations & Key Ablation Findings

- **Raw C++ speed:** Locally measured `llama.cpp 3eb48dc7e` (`UD-IQ2_XXS`, `193.1 tok/s tg128 / 5,134 tok/s pp512`) and RAM-offloaded `Strata Compact` (`242 tok/s / 3,840 tok/s 4k pp`) are faster than our Python/Triton engine. ZeroLattice trades raw C++ speed for `0%` host offload, lower `WikiText-2` KLD, and open Triton extensibility.
- **Exact-zero causal test (`A1b - A1a`):** Holding codebook rows 1–255 and scale (`0.023829`) bit-identical and replacing only slot 0 (`0^8 -> 1^8`) **modestly improved fidelity** (`ΔlastKL = -0.02251`, `ΔallKL = -0.00811`, `ΔTop-1 = +3.13 pp`, `Δrouter = -0.00002`); `gaussvq8z_256` geometry/scaling vs. `e8_2b` drove the `-0.276 lastKL` win.
- **Prefill VRAM plateau:** Steady 128k decode sits at `29,599 MiB`, while chunked-prefill plateaus hit `30,701–30,743 MiB` (inside `30,945 MiB` WDDM usable / `32,607 MiB` physical).
- **Single-GPU text-only scope:** Validated on `1× RTX 5090` (Windows 11); Pixtral vision tower and MTP-3 drafter are omitted.

---

## Reproduce Paper Tables & Figures (`Apache-2.0`)

```bash
bash reproduce/reproduce_all.sh
```

Verifies all 26 `SHA256SUMS.txt` entries, regenerates all 6 LaTeX tables/macros and 5 vector PDF/PNG figures, and runs `check_paper_code_sync.py`.

---

## Smart License Split

| Component | License |
| --- | --- |
| Core Engine (`zerolattice/`) & Quantized Weights | **[MIT No-Claude License (MITNC-1.0)](LICENSE)** — **`Apache-2.0` / commercial license on request** via [`chafik.moucharaf@encodex.ai`](mailto:chafik.moucharaf@encodex.ai) ([COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md)) |
| Evaluation & Reproduction Harness (`reproduce/`) | Plain **[Apache-2.0](reproduce/LICENSE)** |
| Paper, Figures & Benchmark Tables (`paper/`) | **[CC-BY-4.0](PAPER_LICENSE)** |

---

## Citation

```bibtex
@article{moucharaf2026zerolattice,
  title   = {Encodex ZeroLattice: Sub-2.2-Bit Single-GPU Inference for 95B Hybrid Mixture-of-Experts Models via Double-Quantization Lattice Coding and Sparse Activation Preservation},
  author  = {Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush},
  journal = {arXiv preprint arXiv:26XX.XXXXX},
  doi     = {10.5281/zenodo.25685996},
  year    = {2026},
  url     = {https://encodex.ai/zerolattice}
}
```
