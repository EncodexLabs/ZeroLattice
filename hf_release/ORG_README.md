![ZeroLattice — 95B on One RTX 5090 at 333 tok/s and 2M Context](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/resolve/main/cover.png)

# EncodexLabs — Frontier AI on One Consumer GPU

**`333 tok/s` Raw Decode · `1,830 tok/s` Code Edit · `2.0M` Context Residency · `93.3%` AIME 2025 — 95.2B Hybrid MoE, `0%` Host Offload, Zero PyTorch.**

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![Weights: Pure SafeTensors](https://img.shields.io/badge/Weights-Pure%20SafeTensors%20(0%20pickles)-16A34A)](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)
[![Engine: MITNC-1.0](https://img.shields.io/badge/Engine%20%26%20Weights-MITNC--1.0-blue)](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)
[![Commercial: Apache-2.0](https://img.shields.io/badge/Commercial-Apache--2.0%20dual-0369A1)](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md)
[![Dataset: Apache-2.0](https://img.shields.io/badge/Benchmarks-Apache--2.0-green)](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)
[![Paper: CC-BY-4.0](https://img.shields.io/badge/Paper%20%26%20Docs-CC--BY--4.0-lightgrey)](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf)
[![arXiv:2612.23892](https://img.shields.io/badge/arXiv-2612.23892-b31b1b.svg)](https://arxiv.org/abs/2612.23892)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685994.svg)](https://doi.org/10.5281/zenodo.25685994)

Encodex Research builds bare-metal C++20 and Blackwell `sm_120a` inference stacks that bring frontier-class Mixture-of-Experts models down to a **single 32 GB RTX 5090** at factory-stock **`420.00 W`** (`mem=13,801 MHz`, `NO -lmc`) — no cluster, no host weight offload, and no PyTorch runtime overhead.

---

## Featured Release: ZeroLattice `v1.0.0` at a Glance

- **Raw `B=1` FP8 Decode:** **`320.43` tok/s** (engine, `1.58×`) / **`332.90` tok/s** (graph replay, best `335.68`, `1.64×`) vs. `llama.cpp` `UD-IQ2_XXS` `202.98 ± 5.42 tok/s` (`73.6%` SL-adj GDDR7 ceiling).
- **Prefill (`2k` / `32k` FP8 / `32k` `ZL2`):** **`10,069.7` / `8,669.2` / `8,441.7` tok/s** (`2.03×` / `1.92×` vs. `llama.cpp`, `det_max_abs = 0.0`).
- **Speculative Decoding (`0.495 GiB` `MTP-3` + Suffix):** **`504.64` tok/s** novel · **`1,830.00` tok/s** prompt-local code edit (`eq=1`) · **`2.47` accepted tok/step** across `295,117` live SWE-bench steps.
- **Long-Context Residency:** **`2.0M` (`2,097,152`)** tokens in `31,421 MiB` (`1,424 B/tok` `ZL2` KV, `3.71×` smaller than FP8; `llama.cpp` tested `-c 131072` `F16` KV).
- **Public Quality & Agentic Coding:** **`93.33%`** `AIME 2025 avg@16` (`maj@16` `29/30`) · **`89.33%`** `LiveCodeBench v6` hidden `avg@3` (`19,611` tests) · **`39/50 → 41/50`** `SWE-bench Verified` (`1.54×` / `1.28×` faster gen wall vs. `llama.cpp` `42/50`, `p = 1.0000`) · **`0` non-timeout wrong-answer losses** & **`1.53×` median clean speedup** on `Terminal-Bench 2.0` (`28/50` vs. `32/50`, `p = 0.2891`).
- **Production Stability:** `10/10` chaotic soak gates — `3,382` requests, `0` errors, `0` leaked pages, `0.0 MiB` steady VRAM drift, `65.42 °C` peak.

---

## ZeroLattice `v1.0.0` Ecosystem

| Artifact | Type | What You Get | License |
| :--- | :--- | :--- | :--- |
| **[`NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** | HF Model | **Flagship ready-to-download weights:** 7 pure `.safetensors` shards (`26.79 GiB`, `2.1773 bpw`, `0` pickles) + **`0.495 GiB` `mtp_1bit.safetensors`** (`1.125 bpw` RHT-128 `MTP-3`) + `benchmarks.json` + `RELEASE_MANIFEST.json` + `llms.txt` | `MITNC-1.0` (`Apache-2.0` dual) + Mistral notice |
| **[`Qwen3-30B-A3B-Instruct-2507-ZeroLattice`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice)** | HF Model | **Cross-architecture recipes & proof** (`qwen3_30b_recipes.json`) for dense-attention MoE: `8.63 GB` Sub9 (`lastKL 0.1751`, `4.03×` lower vs. `UD-IQ1_S`, `90.6%` Top-1) & `10.70 GB` Flagship (`68/82*` internal suite) | `MITNC-1.0` (`Apache-2.0` dual) |
| **[`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)** | HF Dataset | Canonical `benchmarks.json` (incl. `SWE-bench Verified` & `Terminal-Bench 2.0` task IDs/seeds), `RELEASE_MANIFEST.json`, raw JSONLs, KLD stats, `nvidia-smi` telemetry, `llms.txt` | `Apache-2.0` |
| **[`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** | GitHub (`v1.0.0`) | Zero-PyTorch `sm_120a` C++20 runtime, `scripts/pack_zlbin.py`, OpenAI/Responses/MCP gateway, 6-monograph `docs/`, `reproduce/` scripts, arXiv bundle | Split (`MITNC-1.0` / `Apache-2.0` / `CC-BY-4.0`) |
| **[`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels)** | GitHub (`v1.0.0`) | Standalone Blackwell `sm_120a` CUDA/PTX kernel suite (**`0.28 s --synthetic`**, no weights needed), negative controls & `nsys`/`ncu` roofline harnesses | `MITNC-1.0` kernels · `Apache-2.0` `tests/` & `bench/` |
| **[`arXiv:2612.23892`](https://arxiv.org/abs/2612.23892)** & **[`ZeroLattice_Paper.pdf` (13 pp.)](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf)** | Paper | Full systems paper: Shortcut-Latent 2-stream overlap, Cauchy-Schwarz `lm_head`, `ZL2` KV, `MTP-3` exact-`0.0` GDP rollback, causal ablations, App. B tuned profile | `CC-BY-4.0` |
| **[HTML5 Web Edition](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html)** | Web Paper | Browser-native edition of the ZeroLattice technical report with interactive navigation | `CC-BY-4.0` |
| **[`llms.txt`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/resolve/main/llms.txt)** | AI Index | Plain-text machine-readable summary of verified numbers, scope, licenses & canonical URLs | `CC-BY-4.0` |

### Quick Start (Download Weights or Inspect Evidence)

```bash
# Download flagship 95B Mistral 5 Nano SafeTensors + 0.495 GiB MTP-3 drafter
hf download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw

# Pull canonical benchmark telemetry and SHA-256 release manifest (Apache-2.0)
hf download --repo-type dataset EncodexLabs/ZeroLattice-Benchmarks \
  benchmarks.json RELEASE_MANIFEST.json llms.txt

# Clone & run standalone sm_120a kernel check (no weights required, ~0.28 s)
git clone https://github.com/EncodexLabs/zerolattice_test_kernels.git
```

---

## SEO & AI-Agent Discovery

Every EncodexLabs release ships machine-readable provenance so coding agents, researchers, and eval harnesses can verify claims directly without scraping PDFs:

[`llms.txt` (Flagship)](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/resolve/main/llms.txt) · [`llms.txt` (GitHub)](https://github.com/EncodexLabs/ZeroLattice/blob/main/llms.txt) · [`benchmarks.json`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks/resolve/main/benchmarks.json) · [`RELEASE_MANIFEST.json`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks/resolve/main/RELEASE_MANIFEST.json) · [`qwen3_30b_recipes.json`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice/resolve/main/qwen3_30b_recipes.json) · [`CITATION.cff`](https://github.com/EncodexLabs/ZeroLattice/blob/main/CITATION.cff) · [`arXiv:2612.23892`](https://arxiv.org/abs/2612.23892) · [`Zenodo 10.5281/zenodo.25685994`](https://doi.org/10.5281/zenodo.25685994)

---

## Mission, Scope & Licensing

- **Mission:** Make frontier-scale reasoning and coding models fast, transparent, reproducible, and sovereign on single-GPU consumer hardware — publishing negative results (`55` killed hypotheses in [`GRAVEYARD.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/docs/GRAVEYARD.md)), honest methodology notes, and standalone kernel tests alongside every headline number.
- **Release Scope (`v1.0.0` → `v1.1`):** **`v1.0.0`** covers **text/code** inference; the untouched 30-layer Pixtral vision tower ships in place and multimodal vision loading is scheduled for **`v1.1`**. All headline throughput/quality figures run at factory-stock **`420.00 W`** (`mem=13,801 MHz`, `NO -lmc`); the daily `420 W` tuned profile (`1,669.55 GB/s`, `10/10` live SHA-256 == stock) is isolated in Appendix B.
- **Research Foundations:** Credits **QuIP**, **QuIP#**, and **QTIP** for RHT, Block-LDLQ, and 8D vector codebooks; exact-zero `0^8` codebook slot was retired via causal ablation (`0^8 → 1^8` improved `lastKL -0.02251`, Top-1 `+3.13 pp`).
- **Smart License Split:**
  - **Core engine, kernels & quantized weights:** **`MITNC-1.0`** + **`Apache-2.0` commercial dual license** (`COMMERCIAL_LICENSE.md`) — contact **`chafik.moucharaf@encodex.ai`** for commercial or bespoke licensing.
  - **Benchmarks, `reproduce/`, `tests/`, `bench/` & `scripts/pack_zlbin.py`:** plain **`Apache-2.0`**.
  - **Paper, figures & 6-monograph `docs/`:** **`CC-BY-4.0`**.
  - **Upstream base models:** Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`) for `NemoChonk-Nano-95B-A7B-Preview`; `Apache-2.0` for `Qwen/Qwen3-30B-A3B-Instruct-2507`.
