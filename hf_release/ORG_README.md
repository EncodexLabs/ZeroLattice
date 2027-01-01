![ZeroLattice — 95B on One RTX 5090 at 333 tok/s and 2M Context](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/resolve/main/cover.png)

# EncodexLabs — Frontier AI on One Consumer GPU

**ZeroLattice** applies `2.18 bpw` (`2.1773 bpw`) mixed-precision QuIP#/QTIP 8D lattice vector quantization and a zero-PyTorch C++20 `sm_120a` engine to fit `95.2B` Mistral 5 Nano (`58.10 GB` native `MXFP4`) into **`26.79 GiB`** (`7` pure `.safetensors` shards, `0` pickles) and **`27.44 GiB`** runtime VRAM (`0%` CPU offload) on a single stock `420 W` 32 GB RTX 5090.
It delivers **`332.9 tok/s`** single-user decode (`1.64×` vs `llama.cpp`), **`10,070 tok/s`** `2k` prefill, **`1,830.0 tok/s`** code edits, **`93.33%`** `AIME 2025`, **`89.33%`** hidden `LiveCodeBench v6`, **`41/50`** `SWE-bench Verified`, and up to **`2.0M`-token** single-GPU context residency.

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![Weights: 2.18 bpw Pure SafeTensors](https://img.shields.io/badge/Weights-2.18%20bpw%20SafeTensors%20(0%20pickles)-16A34A)](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)
[![Dataset: Apache-2.0](https://img.shields.io/badge/Benchmarks-Apache--2.0-green)](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)
[![arXiv:2612.47041](https://img.shields.io/badge/arXiv-2612.47041-b31b1b.svg)](https://arxiv.org/abs/2612.47041)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685994.svg)](https://doi.org/10.5281/zenodo.25685994)

## ZeroLattice `v1.0.0` Ecosystem

| Artifact | Surface | Contents | License |
| :--- | :--- | :--- | :--- |
| **[`NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** | HF Model | Ready-to-serve `2.18 bpw` weights (`7` pure `.safetensors`, `26.79 GiB`) + `0.495 GiB` `MTP-3` (`27.44 GiB` runtime VRAM) | `MITNC-1.0` (`Apache-2.0` dual) + Mistral 5 |
| **[`Qwen3-30B-A3B-Instruct-2507-ZeroLattice`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice)** | HF Model | Cross-architecture recipes (`2.06 bpw` `Sub9` `8.63 GB`, `2.63 bpw` `Flagship` `10.70 GB`, `4.03×` lower `lastKL` vs `UD-IQ1_S`) | `MITNC-1.0` (`Apache-2.0` dual) + Qwen3 |
| **[`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)** | HF Dataset | Machine-readable `benchmarks.json`, `RELEASE_MANIFEST.json`, long-context logs, task IDs & seeds, `llms.txt` | **`Apache-2.0`** |
| **[`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** | GitHub | Zero-PyTorch C++20 `sm_120a` engine (`422 MiB` RSS, `~3.5 s` boot), OpenAI/Responses/MCP 2.x server, `pack_zlbin.py`, `docs/` | Split (`MITNC-1.0` / `Apache-2.0` / `CC-BY-4.0`) |
| **[`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels)** | GitHub | Standalone `0.28 s` Blackwell `sm_120a` CUDA/PTX test, negative-control & `nsys`/`ncu` roofline suite (no weights needed) | `MITNC-1.0` · **`Apache-2.0`** `tests/` & `bench/` |
| **[`arXiv:2612.47041`](https://arxiv.org/abs/2612.47041)** · **[Zenodo](https://doi.org/10.5281/zenodo.25685994)** · **[Demo MP4](https://encodex.ai/media/zerolattice-5090-demo.mp4)** | Paper & Proof | 14-page paper ([PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html)), interactive [web showcase](https://encodex.ai/zerolattice) & 40-second RTX 5090 proof video | **`CC-BY-4.0`** |

## Quick Pull

```bash
huggingface-cli download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw
huggingface-cli download --repo-type dataset EncodexLabs/ZeroLattice-Benchmarks benchmarks.json RELEASE_MANIFEST.json llms.txt
git clone https://github.com/EncodexLabs/zerolattice_test_kernels.git
```

## Context Modes & Licensing

- **Default `FP8` (`<= 128k`, `28.11 GiB` VRAM) vs. Opt-In `ZL2` (`2.0M`, `31,421 MiB` / `30.68 GiB`):** Use default `FP8` KV for reliable retrieval, coding, math, and tool use (`19/20` `OpenAI-MRCR`); use opt-in `ZL2` KV (`1,424 B/tok`, `3.71×` smaller than `FP8`) for ultra-long residency past `128k` (note Mistral 5 Nano is trained to `1.0M` tokens).
- **Scope & Licenses:** `v1.0.0` is text/code-only (Pixtral vision tower reserved for `v1.1`). Core engine, kernels & weights use [`MITNC-1.0`](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE) + `Apache-2.0` commercial dual licensing (`chafik.moucharaf@encodex.ai`); benchmarks, `reproduce/`, `tests/`, `bench/` & `pack_zlbin.py` are plain **`Apache-2.0`**; paper & `docs/` are **`CC-BY-4.0`**.
