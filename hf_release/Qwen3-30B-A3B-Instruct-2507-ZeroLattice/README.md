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
  - arxiv:2612.47041
---

![ZeroLattice Qwen3-30B-A3B — Half of Q4, 97% of BF16](./cover.png)

# Qwen3-30B-A3B-Instruct-2507 — ZeroLattice `2.06 bpw` / `2.63 bpw` Recipes & Cross-Architecture Proof

**Verified `2.06 bpw` (`Sub9`, `8.63 GB`) and `2.63 bpw` (`Flagship`, `10.70 GB`) QuIP#/QTIP 8D lattice vector quantization recipes ([`qwen3_30b_recipes.json`](./qwen3_30b_recipes.json)) and cross-architecture proof for `Qwen/Qwen3-30B-A3B-Instruct-2507` — proving ZeroLattice transfers cleanly from hybrid-SSM `2.18 bpw` Mistral 5 Nano (95.2B) to dense-attention MoE architectures.**

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![Recipes & Proof](https://img.shields.io/badge/Contents-Recipes%20%26%20Proof-D97706)](./qwen3_30b_recipes.json)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue)](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)
[![Commercial: Apache-2.0](https://img.shields.io/badge/Commercial-Apache--2.0%20dual-0369A1)](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md)
[![arXiv:2612.47041](https://img.shields.io/badge/arXiv-2612.47041-b31b1b.svg)](https://arxiv.org/abs/2612.47041)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685994.svg)](https://doi.org/10.5281/zenodo.25685994)

> [!IMPORTANT]
> **Recipes & Cross-Architecture Proof Only (No Weight Shards):** This repo contains [`qwen3_30b_recipes.json`](./qwen3_30b_recipes.json), [`llms.txt`](./llms.txt), and distribution-fidelity proofs — **not** `.safetensors` weights.
>
> **Looking for ready-to-serve weights?** Download the flagship **`2.18 bpw` (`2.1773 bpw`) 95.2B Mistral 5 Nano weights** ([`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)): `58.10 GB` native `MXFP4` → `26.79 GiB` (`7` pure `.safetensors`, `0` pickles) / `27.44 GiB` runtime VRAM on one 32 GB RTX 5090 (`332.90 tok/s` `B=1` graph decode, `1,830.00 tok/s` code edits, `93.33%` `AIME 2025`, `89.33%` hidden `LiveCodeBench v6`, `0%` CPU offload).

---

## Verified Cross-Architecture Shootout (`Qwen3-30B-A3B-Instruct-2507`)

ZeroLattice compresses `Qwen3-30B-A3B` **below half the footprint of `Q4_K_M`** (`8.63 GB` vs `18.56 GB`). Compared directly against `llama.cpp` `UD-IQ1_S` (`9.05 GB`), **`ZeroLattice Sub9` (`8.63 GB`, `2.06 bpw`) is `0.42 GB` smaller** while achieving **`4.03×` lower `lastKL` (`0.1751` vs `0.7055`)**, **`+28.1 pp` higher Top-1 (`90.6%` vs `62.5%`)**, and **`65/82` vs `60/82`** on our internal regression suite.

| System (`Qwen3-30B-A3B-Instruct-2507`) | Footprint (GB) | MoE `bpw` | `lastKL` ↓ | Top-1 ↑ | Internal Suite `/82`* | Throughput (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **BF16 Teacher** (2-tier offload) | `61.07` | `16.00` | `0.0000` | `100.0%` | `70/82*` | `1.4` |
| `llama.cpp Q4_K_M` (`-fa on`) | `18.56` | — | `0.0306` | `93.8%` | `69/82*` | `348.8` *(C++/CUDA)* |
| `llama.cpp UD-IQ1_S` (`-fa on`) | `9.05` | — | `0.7055` | `62.5%` | `60/82*` | **`349.1`** *(C++/CUDA)* |
| **ZeroLattice `Sub9`** (`e8_2b`, `LDLQ+H4`) | **`8.63`** | **`2.06`** (`2.0625`) | **`0.1751`** | **`90.6%`** | **`65/82*`** | **`98.8`** *(Python/Triton)* |
| **ZeroLattice `Flagship`** (`TriaPrima`, `LDLQ+H4`) | **`10.70`** | **`2.63`** (`2.6338`) | **`0.1794`** | **`87.5%`** | **`68/82*`** | `86.0` *(Python/Triton)* |

### Honest Methodology Disclosures
- **Internal Regression Suite (`16/82` Dev-Overlap Disclosed):** The `/82*` score is an internal regression suite with **`16/82` dev-overlap**, **not** a blind external leaderboard (`UD-IQ1_S` strictly recomputed from per-task JSONs to `60/82`). **`lastKL`** and **`Top-1`** are untouched teacher–student distribution fidelity checks against `BF16`.
- **Speed Context (`Python/Triton` vs `llama.cpp` C++/CUDA):** Qwen3 throughput (`98.8 tok/s` `Sub9` / `86.0 tok/s` `Flagship`) comes from our **initial Python/Triton reference runner**, whereas `llama.cpp` runs compiled C++/CUDA (`349.1 tok/s` on `UD-IQ1_S`, `348.8 tok/s` on `Q4_K_M`). Porting Qwen3 onto the zero-PyTorch C++20 `sm_120a` engine (which hits `332.90 tok/s` on 95.2B Mistral 5 Nano) uses the **~10% model-adapter layer** in [`docs/MODEL_ADAPTATION_GUIDE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/docs/MODEL_ADAPTATION_GUIDE.md).
- **Why Both Architectures Matter:** On Qwen3, layer `L02` is `40.7×` more sensitive than the median layer (`ΔKL 0.5437` vs `0.0134`), mirroring `B14` (`+0.1153 ΔallKL`) in Mistral 5 Nano. Protecting the highest-sensitivity layers (`[0, 1, 2, 3, 12, 47]` in `NVFP4`) plus `8`-column Block-LDLQ (`-40.5%` Hessian distortion, `0` extra bytes) transfers directly across dense-attention MoE and hybrid-SSM MoE families.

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
huggingface-cli download EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice \
  qwen3_30b_recipes.json llms.txt

# Or inspect directly in scripts / AI agents
curl -fsSL https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice/resolve/main/qwen3_30b_recipes.json
```

---

## ZeroLattice `v1.0.0` Ecosystem

| Artifact | Link | Contents |
| :--- | :--- | :--- |
| **Ready-to-Serve 95.2B Weights (`2.18 bpw`)** | [`NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) | `26.79 GiB` (`7` pure `.safetensors`, `0` pickles) + `0.495 GiB` `MTP-3` |
| **Benchmarks & Audit Dataset** | [`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) | `benchmarks.json`, `RELEASE_MANIFEST.json`, `qwen3_30b_verified.json` (`Apache-2.0`) |
| **Zero-PyTorch C++20 Engine (`v1.0.0`)** | [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) | `sm_120a` runtime, OpenAI/Responses/MCP gateway, `docs/MODEL_ADAPTATION_GUIDE.md` |
| **Standalone Blackwell Kernels (`0.28 s`)** | [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) | Synthetic `sm_120a` CUDA/PTX test, negative-control & roofline suite |
| **Paper & Hardware Proof Video** | [arXiv:2612.47041](https://arxiv.org/abs/2612.47041) · [14-pp. PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [RTX 5090 Demo MP4](https://encodex.ai/media/zerolattice-5090-demo.mp4) | Architecture, causal ablations, NIAH forensics & live hardware proof |

---

## Foundations & Licensing

- **Research Foundations:** Built on **QuIP**, **QuIP#**, and **QTIP** (RHT, Block-LDLQ, 8D spherical lattice vector codebooks). Controlled causal ablation retired the exact-zero `0^8` headline claim (`0^8 → 1^8` at scale `0.023829` improved `lastKL` by `-0.02251` and Top-1 by `+3.13 pp`).
- **License Split:** Recipes and ZeroLattice engine/kernels use **[`MITNC-1.0`](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)** + **`Apache-2.0` commercial dual license** ([`COMMERCIAL_LICENSE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md), contact **`chafik.moucharaf@encodex.ai`**). Datasets, `reproduce/`, `tests/`, and `scripts/pack_zlbin.py` are plain **`Apache-2.0`**; paper & `docs/` are **`CC-BY-4.0`**.
- **Upstream Model Notice:** `Qwen/Qwen3-30B-A3B-Instruct-2507` is licensed under **`Apache-2.0`**.

---

## Citation

```bibtex
@article{moucharaf2026zerolattice,
  title         = {ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090},
  author        = {Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush},
  journal       = {arXiv preprint arXiv:2612.47041},
  eprint        = {2612.47041},
  archivePrefix = {arXiv},
  year          = {2026},
  version       = {1.0.0},
  doi           = {10.5281/zenodo.25685994},
  url           = {https://arxiv.org/abs/2612.47041}
}
```
