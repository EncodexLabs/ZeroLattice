![ZeroLattice — 95B on One RTX 5090 at 333 tok/s and 2M Context](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/resolve/main/cover.png)

# EncodexLabs — Frontier AI on One Consumer GPU

**`2.18 bpw` (`2.1773 bpw`) mixed-precision QuIP# / QTIP 8D spherical lattice vector quantization + zero-PyTorch C++20 `sm_120a` engine: shrink 95.2B Mistral 5 Nano from `58.10 GB` native `MXFP4` → `26.79 GiB` (`7` pure `.safetensors` shards, `0` pickles) / `27.44 GiB` packed runtime VRAM (`0%` CPU weight offload) on ONE factory-stock `420.00 W` 32 GB RTX 5090.**
**`332.90 tok/s`** raw `B=1` graph decode (`1.64×` vs `llama.cpp`) · **`10,069.7 tok/s`** `2k` prefill (`2.03×`) · **`1,830.00 tok/s`** code edits · **`93.33%`** `AIME 2025` · **`89.33%`** hidden `LiveCodeBench v6` · **`41/50`** `SWE-bench Verified` · **`2.0M`-token** single-GPU residency.

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![Weights: 2.18 bpw Pure SafeTensors](https://img.shields.io/badge/Weights-2.18%20bpw%20SafeTensors%20(0%20pickles)-16A34A)](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)
[![Engine: MITNC-1.0](https://img.shields.io/badge/Engine%20%26%20Weights-MITNC--1.0-blue)](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)
[![Dataset: Apache-2.0](https://img.shields.io/badge/Benchmarks-Apache--2.0-green)](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)
[![arXiv:2612.47041](https://img.shields.io/badge/arXiv-2612.47041-b31b1b.svg)](https://arxiv.org/abs/2612.47041)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685994.svg)](https://doi.org/10.5281/zenodo.25685994)

---

## ZeroLattice `v1.0.0` Ecosystem

| Artifact | Surface | What You Get | License |
| :--- | :--- | :--- | :--- |
| **[`NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** | HF Model | **Flagship ready-to-serve weights:** `7` pure `.safetensors` shards (`26.79 GiB`, `2.18 bpw`, `0` pickles) + `0.495 GiB` `mtp_1bit.safetensors` (`1.125 bpw` `MTP-3`) = `27.44 GiB` runtime VRAM (`0%` offload) | `MITNC-1.0` (`Apache-2.0` dual) + Mistral 5 notice |
| **[`Qwen3-30B-A3B-Instruct-2507-ZeroLattice`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice)** | HF Model | **Cross-architecture recipes & proof** (`qwen3_30b_recipes.json`): `2.06 bpw` `Sub9` (`8.63 GB`, `4.03×` lower `lastKL` vs `UD-IQ1_S`) & `2.63 bpw` `Flagship` (`10.70 GB`) | `MITNC-1.0` (`Apache-2.0` dual) + Qwen3 `Apache-2.0` |
| **[`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)** | HF Dataset | Machine-readable `benchmarks.json`, `RELEASE_MANIFEST.json`, full NIAH forensics, `SWE-bench` / `Terminal-Bench 2.0` task IDs & seeds, `llms.txt` | **`Apache-2.0`** |
| **[`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** | GitHub (`v1.0.0`) | Zero-PyTorch C++20 `sm_120a` engine (`422.02 MiB` RSS, `~3.5 s` boot), OpenAI/Responses/MCP 2.x server, `scripts/pack_zlbin.py`, `reproduce/`, `docs/` | Split (`MITNC-1.0` / `Apache-2.0` / `CC-BY-4.0`) |
| **[`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels)** | GitHub (`v1.0.0`) | Standalone `0.28 s` Blackwell `sm_120a` CUDA/PTX kernel test, negative-control & `nsys`/`ncu` roofline suite — zero `27 GiB` weight download | `MITNC-1.0` kernels · **`Apache-2.0`** `tests/` & `bench/` |
| **[`arXiv:2612.47041`](https://arxiv.org/abs/2612.47041)** · **[Zenodo DOI](https://doi.org/10.5281/zenodo.25685994)** | Paper & Archive | 14-page technical paper ([PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html)), causal ablations, Appendix B tuned profile & Appendix C notes | **`CC-BY-4.0`** |
| **[Live RTX 5090 Demo Video (`MP4`)](https://encodex.ai/media/zerolattice-5090-demo.mp4)** · **[`encodex.ai/zerolattice`](https://encodex.ai/zerolattice)** | Proof & Web | 40-second bare-metal RTX 5090 proof video (stock `420.00 W`, 25-min chaotic soak `10/10` gates, `3,382` reqs, `0.0 MiB` steady drift) + interactive 3D visualizations | `CC-BY-4.0` |

---

## Context & Residency Honesty (`FP8 <= 128k` vs `ZL2 2.0M`)

- **Default `FP8` KV (`<= 128k`, `28.11 GiB` total VRAM):** Use lossless `FP8` (`5,280 B/tok`) as the default for coding, math, tool use, and dependable long-context retrieval (`19/20` `OpenAI-MRCR`, `93.33%` `AIME 2025`, `89.33%` hidden `LiveCodeBench v6`, `278/300` `BFCL v3`).
- **Opt-In `ZL2` KV (`> 128k` up to `2.0M`, `31,421 MiB` / `30.68 GiB` peak):** `ZL2` (`1,424 B/tok`, `3.71×` smaller than `FP8`) proves **`5/5` single-GPU VRAM residency and finite FP32 recurrent state** (`ssm_rms 0.0539–0.0625`, `0` page leaks) up to `2,097,152` tokens — **not** dependable multi-needle recall past Mistral 5 Nano's `1.0M` trained ceiling (`chunk=2048` single-trial passes `128k`/`500k`/`2.0M`, misses `1.0M` from `[THINK]` `gen_toks=1024` truncation and `1.5M` from `1.5×`-OOD top-512 coarse-filter drop; earlier `chunk=1024` passed `1.0M` verbatim and partitioned `3×500k` `3/3`).

---

## Quick Start & License Summary

```bash
# 1. Pull flagship 2.18 bpw 95.2B weights (7 pure .safetensors + MTP-3)
huggingface-cli download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw

# 2. Pull Apache-2.0 benchmark telemetry & SHA-256 manifest
huggingface-cli download --repo-type dataset EncodexLabs/ZeroLattice-Benchmarks \
  benchmarks.json RELEASE_MANIFEST.json llms.txt

# 3. Verify sm_120a kernels in 0.28 s without downloading weights
git clone https://github.com/EncodexLabs/zerolattice_test_kernels.git
```

- **Foundations & Scope:** Credits **QuIP / QuIP# / QTIP** (RHT, Block-LDLQ, 8D vector codebooks; exact-zero `0^8` headline claim retired after causal ablation). Release **`v1.0.0`** is text/code-only; the untouched 30-layer Pixtral vision tower is reserved for **`v1.1`**.
- **Smart License Split:** Core engine, kernels & quantized weights are **[`MITNC-1.0`](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)** + **`Apache-2.0` commercial dual license** (`chafik.moucharaf@encodex.ai`, [`COMMERCIAL_LICENSE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md)). Benchmarks, `reproduce/`, `tests/`, `bench/` & `scripts/pack_zlbin.py` are plain **`Apache-2.0`**. Paper & `docs/` are **`CC-BY-4.0`**. Upstream base-model notices apply (`2026 - Mistral` for Mistral 5 Nano; `Apache-2.0` for Qwen3-30B-A3B).
