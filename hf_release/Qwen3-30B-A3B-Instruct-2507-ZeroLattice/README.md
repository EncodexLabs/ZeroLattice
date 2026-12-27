---
license: other
license_name: mitnc-1.0
license_link: https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE
base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
base_model_relation: quantized
tags:
  - qwen3
  - qwen
  - quantization
  - 2-bit
  - moe
  - rtx-5090
  - zerolattice
  - recipes
  - single-gpu
library_name: zerolattice
---

# Qwen3-30B-A3B-Instruct-2507 — Encodex ZeroLattice (Recipes & Cross-Architecture Proof)

> **Status — Recipes & Benchmark Proof Only (SafeTensors Weights Forthcoming):** This repository currently hosts the verified cross-architecture quantization recipes (`qwen3_30b_recipes.json`) and benchmark proof for `Qwen3-30B-A3B-Instruct-2507`. Exported pure `.safetensors` weight shards are **not yet uploaded** here; for ready-to-serve pure SafeTensors weights today, see [`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw).

**Paper:** `arxiv:26XX.XXXXX` *(placeholder until arXiv publication)* · **Zenodo DOI:** [10.5281/zenodo.25685996](https://doi.org/10.5281/zenodo.25685996) (concept: [10.5281/zenodo.25685994](https://doi.org/10.5281/zenodo.25685994)) · **Code:** [EncodexLabs/ZeroLattice](https://github.com/EncodexLabs/ZeroLattice) · **Dataset:** [EncodexLabs/ZeroLattice-Benchmarks](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)

![Encodex ZeroLattice — Qwen3-30B-A3B (Half of Q4, 97% of BF16)](./cover.png)

## TL;DR

- Demonstrates that **Encodex ZeroLattice** transfers cleanly beyond hybrid `GDP+DSA` models to standard **dense-attention MoE** (`Qwen3-30B-A3B-Instruct-2507`, 48 layers, 128 experts, top-8).
- **Sub9 (`8.63 GB`, `2.06 bpw`)**: `65/82` (+5 tasks over `llama.cpp UD-IQ1_S` at `60/82` while saving `0.42 GB`).
- **Flagship (`10.70 GB`, `2.63 bpw`)**: `68/82` (within 1 task of `18.56 GB Q4_K_M` at `69/82` and 2 tasks of `61.07 GB BF16` at `70/82`).

## 3-Line Quickstart

```bash
git clone https://github.com/EncodexLabs/ZeroLattice && cd ZeroLattice && pip install -e .
zerolattice doctor --clear-triton-cache
# See recipes/qwen3_30b_recipes.json for exact per-layer precision recipe
```

## Cross-Architecture Results (Internal 82-Task Suite; `16/82` Dev-Overlap Disclosed)

Recomputed strictly from per-task JSONs (see `EncodexLabs/ZeroLattice-Benchmarks`):

| System | GB | MoE bpw | /82 | Code | Math | Logic | Needle | lastKL | tok/s | NVSMI MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 Teacher (2-tier offload) | 61.07 | 16.00 | 70/82 | 22/25 | 24/25 | 13/20 | 11/12 | 0.0000 | 1.4 | 27,939 |
| `llama.cpp Q4_K_M (-fa on)` | 18.56 | -- | 69/82 | 21/25 | 24/25 | 13/20 | 11/12 | 0.0306 | 348.8 | 23,346 |
| `llama.cpp UD-IQ1_S (-fa on)` | 9.05 | -- | 60/82 | 17/25 | 22/25 | 12/20 | 9/12 | 0.7055 | 349.1 | 14,314 |
| ZeroLattice Sub9 (`e8_2b LDLQ+H4`) | 8.63 | 2.06 | 65/82 | 19/25 | 23/25 | 12/20 | 11/12 | 0.1751 | 98.8 | 21,791 |
| ZeroLattice Flagship (`TriaPrima LDLQ+H4`) | 10.70 | 2.63 | 68/82 | 21/25 | 23/25 | 13/20 | 11/12 | 0.1794 | 86.0 | 23,919 |

## Limitations & Disclosure

- Evaluated on our internal 82-task regression suite (`16/82` dev-overlap disclosed; not a blind external leaderboard benchmark).
- `llama.cpp` C++ kernels remain faster (`348.8–349.1 tok/s` vs. `86.0–98.8 tok/s` Python/Triton).

## License

**MIT No-Claude License (`MITNC-1.0`)**. **`Apache-2.0` / commercial licensing** available on request via `chafik.moucharaf@encodex.ai`. Repro harness: `Apache-2.0`. Paper/figures: `CC-BY-4.0`.

## BibTeX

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
