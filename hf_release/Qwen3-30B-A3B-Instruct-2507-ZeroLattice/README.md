---
license: other
license_name: mitnc-1.0
license_link: https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE
base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
base_model_relation: quantized
library_name: zerolattice
tags:
  - qwen3
  - blackwell
  - rtx-5090
  - sm_120a
  - quantization
  - 2-bit-kv
  - single-gpu
  - moe
  - zero-pytorch
  - cpp20
  - recipes
  - llms-txt
  - arxiv:2612.23892
---

![ZeroLattice Qwen3-30B-A3B — Half of Q4, 97% of BF16](./cover.png)

# Qwen3-30B-A3B-Instruct-2507 — ZeroLattice Recipes & Cross-Architecture Proof

> **Half of Q4. 97% of BF16. `4.03×` Lower KL than `UD-IQ1_S`.**

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![Recipes & Proof](https://img.shields.io/badge/Contents-Recipes%20%26%20Proof-D97706)](./qwen3_30b_recipes.json)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue)](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)
[![Commercial: Apache-2.0](https://img.shields.io/badge/Commercial-Apache--2.0%20dual-0369A1)](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md)
[![arXiv:2612.23892](https://img.shields.io/badge/arXiv-2612.23892-b31b1b.svg)](https://arxiv.org/abs/2612.23892)
[![Paper: PDF](https://img.shields.io/badge/Paper-13--pp.%20PDF-b31b1b)](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf)
[![AI Agents: llms.txt](https://img.shields.io/badge/AI%20Agents-llms.txt-6D28D9)](./llms.txt)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685994.svg)](https://doi.org/10.5281/zenodo.25685994)

> [!IMPORTANT]
> **Status — Quantization Recipes & Cross-Architecture Proof Only (No Weight Shards):** This repository hosts the verified [`qwen3_30b_recipes.json`](./qwen3_30b_recipes.json) configurations and distribution-fidelity proof demonstrating that ZeroLattice transfers cleanly beyond hybrid SSM/MoE models to dense-attention MoE architectures (`Qwen3-30B-A3B-Instruct-2507`).
>
> **Looking for ready-to-serve weights?** Download our flagship **[95B Mistral 5 Nano ZeroLattice Weights (`26.79 GiB` pure `.safetensors` + `0.495 GiB MTP-3`, zero pickles)](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** — **332.90 tok/s** raw decode, **1,830.00 tok/s** prompt-local code edit, and **2.0M** context residency on one RTX 5090 with `0%` host offload.

---

## Verified Cross-Architecture Comparison (`Qwen3-30B-A3B-Instruct-2507`)

ZeroLattice compresses `Qwen3-30B-A3B` **below half the footprint of `Q4_K_M`** (`8.63 GB` vs. `18.56 GB`) while cutting **`lastKL` by `4.03×`** and boosting **Top-1 token agreement by `+28.1 pp`** versus `llama.cpp`'s `UD-IQ1_S` (`0.1751` vs. `0.7055`, `90.6%` vs. `62.5%`).

| System (`Qwen3-30B-A3B-Instruct-2507`) | Footprint (GB) | MoE `bpw` | `lastKL` ↓ | Top-1 ↑ | Regression `/82`* | Throughput (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **BF16 Teacher** (2-tier offload) | `61.07` | `16.00` | `0.0000` | `100.0%` | `70/82*` | `1.4` |
| `llama.cpp Q4_K_M` (`-fa on`) | `18.56` | — | `0.0306` | `93.8%` | `69/82*` | `348.8` |
| `llama.cpp UD-IQ1_S` (`-fa on`) | `9.05` | — | `0.7055` | `62.5%` | `60/82*` | `349.1` |
| **ZeroLattice Sub9** (`e8_2b`, `LDLQ+H4`) | **`8.63`** | **`2.06`** | **`0.1751`** | **`90.6%`** | `65/82*` | `98.8` *(Py/Triton)* |
| **ZeroLattice Flagship** (`TriaPrima`, `LDLQ+H4`) | **`10.70`** | **`2.63`** | **`0.1794`** | **`87.5%`** | `68/82*` | `86.0` *(Py/Triton)* |

*\***Methodology disclosure:** `/82*` is an internal development/regression suite with **`16/82` dev-overlap**, **NOT** a blind external leaderboard. **`lastKL`** and **`Top-1`** are untouched teacher-student distribution fidelity measurements against BF16. Throughput numbers shown for ZeroLattice Qwen3 recipes are from the **initial Python/Triton reference runner** (prior to porting the zero-PyTorch C++20 `sm_120a` runtime).*

### Key Takeaways
- **`Sub9` beats `UD-IQ1_S` on size *and* fidelity:** `0.42 GB` smaller (`8.63` vs. `9.05 GB`), **`4.03×` lower `lastKL`** (`0.1751` vs. `0.7055`), **`+28.1 pp` Top-1** (`90.6%` vs. `62.5%`), and `+5` items on `/82*`.
- **`Flagship` retains `97.1%` of BF16 on `/82*`:** `68/82*` vs. `70/82*` (and within `1` item of `18.56 GB` `Q4_K_M`) at **`10.70 GB`** (`5.71×` smaller than BF16).
- **Direct C++20 `sm_120a` transfer:** The bare-metal, zero-PyTorch ZeroLattice engine ports to dense-attention MoE models like Qwen3 via the **~10% model-adapter layer** documented in [`docs/MODEL_ADAPTATION_GUIDE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/docs/MODEL_ADAPTATION_GUIDE.md).

---

## Verified Quantization Recipes (`qwen3_30b_recipes.json`)

```json
{
  "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
  "sub9": {
    "size_gb": 8.6332,
    "moe_bpw": 2.0625,
    "moe_fmt": "e8_2b",
    "healing": "LDLQ+H4",
    "adaptive_top_p": 0.9,
    "kv_cache": "S5b_CausalSnap_50_20_K8V4"
  },
  "flagship": {
    "size_gb": 10.7035,
    "moe_bpw": 2.6338,
    "moe_fmt": "TriaPrima (e8_2b+nvfp4)",
    "healing": "LDLQ+H4",
    "adaptive_top_p": 0.9,
    "kv_cache": "S5b_CausalSnap_50_20_K8V4"
  }
}
```

### Quick Pull (CLI / `curl`)

```bash
# Download verified recipes + machine-readable summary
hf download EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice \
  qwen3_30b_recipes.json llms.txt

# Or fetch directly for scripts and AI coding agents
curl -sL https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice/resolve/main/qwen3_30b_recipes.json
```

---

## SEO & AI-Agent Ready Resources

Structured, machine-readable files make these recipes, architectural rules, and verified numbers instantly consumable by LLMs, coding agents, and reproducibility pipelines:

- **AI-Agent Summary:** [`llms.txt`](./llms.txt) — concise plain-text index of ZeroLattice `v1.0.0` numbers, scope, licenses, and URLs
- **Structured Recipes:** [`qwen3_30b_recipes.json`](./qwen3_30b_recipes.json) — exact `sub9` (`2.0625 bpw`) and `flagship` (`2.6338 bpw`) quantization specs
- **Model Adaptation Guide:** [`docs/MODEL_ADAPTATION_GUIDE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/docs/MODEL_ADAPTATION_GUIDE.md) — ~10% plug-in adapter for dense-attention MoE, hybrid-SSM, and Transformer models
- **Frozen Proof Data:** [`EncodexLabs/ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) — `benchmarks.json`, `RELEASE_MANIFEST.json`, and `qwen3_30b_verified.json` (`Apache-2.0`)

### Full ZeroLattice `v1.0.0` Ecosystem

| Artifact | Link | Purpose |
| :--- | :--- | :--- |
| **Flagship 95B Weights** | [`NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) | Ready-to-download `26.79 GiB` pure `.safetensors` + `0.495 GiB` `MTP-3` |
| **Benchmarks & Manifest** | [`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) | Canonical `benchmarks.json`, `RELEASE_MANIFEST.json`, raw JSONLs (`Apache-2.0`) |
| **Bare-Metal Engine (`v1.0.0`)** | [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) | Zero-PyTorch C++20 `sm_120a` runtime, OpenAI/Responses/MCP gateway, 6-doc monograph |
| **Standalone Kernels (`v1.0.0`)** | [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) | Weightless Blackwell `sm_120a` CUDA/PTX tests (`0.28 s --synthetic`) & roofline suite |
| **Technical Paper** | [PDF (13 pp.)](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html) | Full architecture, causal ablations, Appendix B tuned profile & Appendix C notes |

---

## Foundations, Scope & Licensing

- **Research Foundations:** Credits **QuIP**, **QuIP#**, and **QTIP** for Randomized Hadamard Transform (RHT), Block-LDLQ Hessian-compensated quantization, and 8D vector codebooks. Controlled causal ablation **retired the exact-zero `0^8` codebook slot** (`0^8 → 1^8` improved `lastKL` by `-0.02251` and Top-1 by `+3.13 pp`).
- **Release Scope:** ZeroLattice **`v1.0.0`** ships text/code inference; vision loader support is on the **`v1.1`** roadmap.
- **License:** Recipes and ZeroLattice artifacts are licensed under **[`MITNC-1.0`](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)** with an **`Apache-2.0` commercial dual license** ([`COMMERCIAL_LICENSE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md)) — contact **`chafik.moucharaf@encodex.ai`**. Datasets, `reproduce/`, and `scripts/pack_zlbin.py` are plain `Apache-2.0`; paper, figures, and `docs/` are `CC-BY-4.0`.
- **Upstream Model Notice:** `Qwen/Qwen3-30B-A3B-Instruct-2507` is licensed under **`Apache-2.0`**.

---

## Citation

```bibtex
@article{moucharaf2026zerolattice,
  title         = {ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090},
  author        = {Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush},
  journal       = {arXiv preprint arXiv:2612.23892},
  eprint        = {2612.23892},
  archivePrefix = {arXiv},
  year          = {2026},
  version       = {1.0.0},
  doi           = {10.5281/zenodo.25685994},
  url           = {https://arxiv.org/abs/2612.23892}
}
```
