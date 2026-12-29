---
license: other
license_name: mitnc-1.0
license_link: https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE
base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
base_model_relation: quantized
tags:
  - qwen3
  - blackwell
  - rtx-5090
  - sm_120a
  - quantization
  - 2-bit-kv
  - mtp
  - long-context
  - cpp20
  - workstation-optimization
  - moe
  - recipes
library_name: zerolattice
---

# Qwen3-30B-A3B-Instruct-2507 — ZeroLattice v2 Recipes & Cross-Architecture Proof

| System (`Qwen3-30B-A3B`, Internal Dev/Regression Suite `/82`*) | GB | MoE bpw | lastKL | Top-1 | /82* | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 Teacher (2-tier offload) | `61.07` | `16.00` | `0.0000` | `100.0%` | `70/82` | `1.4` |
| `llama.cpp Q4_K_M (-fa on)` | `18.56` | — | `0.0306` | `93.8%` | `69/82` | `348.8` |
| `llama.cpp UD-IQ1_S (-fa on)` | `9.05` | — | `0.7055` | `62.5%` | `60/82` | `349.1` |
| **ZeroLattice Sub9 (`e8_2b LDLQ+H4`)** | **`8.63`** | **`2.06`** | **`0.1751`** | **`90.6%`** | `65/82` | `98.8` (Py/Triton) |
| **ZeroLattice Flagship (`TriaPrima LDLQ+H4`)** | **`10.70`** | **`2.63`** | **`0.1794`** | **`87.5%`** | `68/82` | `86.0` (Py/Triton) |

*\*Internal development/regression suite (`16/82` dev-overlap disclosed; NOT an external blind leaderboard benchmark). Distribution-level `lastKL` and `Top-1` are untouched teacher-student fidelity measurements.*

> **Status — Recipes & Proof Only:** Hosts verified quantization recipes (`qwen3_30b_recipes.json`) and cross-architecture proof showing ZeroLattice transfers cleanly to dense-attention MoE models (`docs/MODEL_ADAPTATION_GUIDE.md`). For ready-to-serve pure `.safetensors` weights + `0.495 GiB MTP-3`, see [`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw).

**ZeroLattice v2 Ecosystem:** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) (`v2.0.0`) · [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · [`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · [Paper PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper_v2.pdf) · [`llms.txt`](llms.txt)

![Encodex ZeroLattice — Qwen3-30B-A3B](./cover.png)

## Notes & License
- Credits **QuIP / QuIP# / QTIP** for RHT, Block-LDLQ, and 8D vector codebooks; `0^8` headline retired.
- C++20 `sm_120a` runtime ports directly to Qwen3 via the ~10% model adapter (`docs/MODEL_ADAPTATION_GUIDE.md`); Qwen3 rows above measure the Python/Triton pack verifier.
- **License:** **`MIT No-Claude License (MITNC-1.0)`** + **`COMMERCIAL_LICENSE.md`** (`Apache-2.0` commercial dual license via `chafik.moucharaf@encodex.ai`). Upstream model: `Qwen/Qwen3-30B-A3B-Instruct-2507` (`Apache-2.0`).
