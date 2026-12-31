---
license: other
license_name: mitnc-1.0
license_link: https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
library_name: zerolattice
pipeline_tag: text-generation
tags:
  - nemochonk
  - mistral
  - mistral-5-nano
  - blackwell
  - rtx-5090
  - sm_120a
  - 95b
  - 2m-context
  - 2-bit-kv
  - mtp
  - zero-pytorch
  - cpp20
  - single-gpu
  - openai-compatible
  - mcp
  - safetensors
  - moe
  - swe-bench
  - aime-2025
  - livecodebench
  - llms-txt
  - quantization
  - long-context
  - arxiv:2612.47041
---

![ZeroLattice — 95B Mistral 5 Nano on One RTX 5090 at 333 tok/s and 2M Context](./cover.png)

# Mistral 5 Nano (95.2B MoE) — ZeroLattice 2.18 bpw + 0.495 GiB MTP-3

**Run a 95.2B hybrid MoE model on ONE 32 GB RTX 5090 — 333 tok/s decode, 1,830 tok/s code edits, 2.0M context, 93.3% AIME, 0% host offload, 0 pickles.**

[**C++20 Engine (`v1.0.0`)**](https://github.com/EncodexLabs/ZeroLattice) · [**arXiv:2612.47041**](https://arxiv.org/abs/2612.47041) · [**13-Page Paper PDF**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [**HTML5 Paper**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html) · [**Blackwell Kernels (0.28s)**](https://github.com/EncodexLabs/zerolattice_test_kernels) · [**Benchmarks Dataset**](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · [**@EncodexLabs on X**](https://x.com/EncodexLabs) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

---

## Why Download This Model?

- **Blazing Single-GPU Speed (Stock `420.00 W`):** **`320.43 tok/s`** engine (`1.58×` vs `llama.cpp`) and **`332.90 tok/s`** CUDA-graph (`1.64×`, best `335.68`), **`10,069.7 tok/s`** `2k` prefill (`2.03×`), **`504.64 tok/s`** novel speculative decode, **`1,830.00 tok/s`** prompt-local code edits (`eq=1`, post-`[/THINK]`), and **`1,745.58 agg tok/s`** at `B=8` identical.
- **Frontier Reasoning & Coding Quality Preserved:** **`93.33%`** `AIME 2025 avg@16`, **`89.33%`** full hidden `LiveCodeBench v6 avg@3` (`19,611` tests), **`95.0%`** `OpenAI-MRCR`, **`92.7%`** `BFCL v3` (`0` JSON fails), **`96.3%`** `MATH-500 L5`, and **`41/50 (82.0%)`** `SWE-bench Verified` post-retry (`p = 1.0000` vs `llama.cpp`'s `42/50`, `1.28×`–`1.54×` faster gen wall).
- **2.0M-Token Residency in 32 GB GDDR7:** `ZL2` rotated sparse KV packs K, V, and indexer keys into **`1,424 B/tok`** (`2.125/2.225 bpw`, **`3.71×` smaller than `FP8`**) — fitting **`2,097,152` tokens** inside **`31,421 MiB` (`30.68 GiB`)** with **`0%` host weight offload** and `10/10` 25-minute soak gates (`0.0 MiB` steady VRAM drift).
- **100% Pure SafeTensors, Zero Pickles, Zero PyTorch:** `7` pure `.safetensors` base shards (**`26.79 GiB`**) + `0.495 GiB` `1.125 bpw` RHT-128 `mtp_1bit.safetensors` drafter — **`0` `.pt`/`.bin`/pickle files**, SHA-256 verified, built for a standalone `sm_120a` C++20 runtime with OpenAI, Responses, and **MCP 2.x** APIs.

---

## Side-by-Side Shootout (1× RTX 5090, Factory-Stock `420.00 W`)

All headline throughput, prefill, concurrency, speculative, and residency measurements run at **factory-stock `420.00 W`** (`mem=13,801 MHz`, no memory-clock lock).

| Metric | **ZeroLattice (`0%` Offload)** | `llama.cpp` (`8899c49`, `UD-IQ2_XXS`) | Native `MXFP4` (PCIe Offload) | Notes / Proof |
| :--- | ---: | ---: | ---: | :--- |
| **Weight Footprint** | **`26.79 GiB`** (`7` shards; `27.44 GiB` packed + MTP) | Fits w/ `-c 131072` (`4.9 GiB` free) | `58.10 GB` (offloaded) | `26.52 GiB` `.zlbin` + `0.422 GiB` shortlist + `0.495 GiB` `mtp_1bit.safetensors` = `27.44 GiB` |
| **Raw `B=1` Decode (`FP8`)** | **`320.43` / `332.90 tok/s`** | `202.98 ± 5.42 tok/s` | `3.28 tok/s` (offloaded) | Engine **`1.58×`** / graph **`1.64×`** (best `335.68`); `1,152.0 GB/s` SL-adj (`73.6%` of `1,564.9 GB/s` ceil, `76.3%` copy, `64.3%` nom; `82.6%` full-byte equiv.) |
| **Prefill (`2k` / `32k` `FP8` / `32k` `ZL2`)** | **`10,069.7` / `8,669.2` / `8,441.7 tok/s`** | `4,952.9` / `4,525.0` / — | — | **`2.03×`** (`2k`) / **`1.92×`** (`32k` `FP8`); `det_max_abs = 0.0` |
| **Concurrent `B=4 @ 16k` / `B=8` Ident.** | **`882.01` / `1,745.58 agg`** | — | — | Isolated 2-stream overlap: **`+15.2%` `B=1` / `+18.0%` `B=8`** (`max_abs=0.0`) |
| **Live `100k` Swarm (`B=8` / `B=16` / `B=32`)** | **`867.58` / `943.11` / `965.66 agg`** | — | — | `c=1024` (`c=2048`: `790.4` / `918.4` / `945.3`); GPU graph **`1,512.05 agg`** |
| **Speculative Decode (Accepted-Only)** | **`504.64`** novel / **`1,830.00`** edit | — | — | Hard C++ **`350.74`** (`DSpark` **`+11.9%`**); edit `eq=1` post-`[/THINK]`; **`2.47`** live SWE accepted tok/step (`295,117` steps); see App. C note\* |
| **Context Residency (`32 GB` GPU)** | **`2.0M` (`2,097,152`)** (`31,421 MiB`) | Tested `-c 131072 F16 KV` (`4.9 GiB` free) | PCIe-offloaded | `ZL2` **`1,424 B/tok`** (`2.125/2.225 bpw`, **`3.71×`** smaller than `FP8`); `30.68 GiB`, `ssm_rms=0.0539` |
| **`WikiText-2` PPL (uncalibrated)** | `6.4512` (`16,384t` cold-start) | `6.1252` (`8,184t` warm half) | `5.5228` (teacher) | Earlier `26.79 GiB` ckpt; `llama.cpp` adds per-chunk BOS per `perplexity.cpp:540,622` |
| **25-Min Production Soak** | **`10/10` gates (`3,382` reqs)** | — | — | `0` errs, `0` leaks, **`0.0 MiB`** steady VRAM drift, peak `65.42 °C` |

\*Separate `2,235.13 tok/s` measurement in **Appendix C** is an exact-continuation **verifier replay ceiling** (upper bound), not end-to-end editing throughput.

---

## Public Quality & Agentic Benchmarks (Stock `420.00 W`)

Every evaluation below is reproducible from [`benchmarks.json`](benchmarks.json) and [`EncodexLabs/ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks).

| Benchmark | Split / Protocol | **ZeroLattice Result** | Comparison / Key Details |
| :--- | :--- | ---: | :--- |
| **`AIME 2025`** | `avg@16` (`30×16`) | **`93.33%` (`448/480`)** | `maj@16 = 29/30` (`[83.33%, 99.41%]`), `pass@16 = 30/30` |
| **`LiveCodeBench v6`** | Hidden `avg@3` (`19,611` tests) | **`89.33%` (`469/525`)** | Clust. 95% CI `[84.95%, 93.33%]`, `pass@3 = 161/175`, `maj@3 = 158/175` |
| **`SWE-bench Verified`** | `n=50` stratified | **`39/50` → `41/50 (82.0%)`** | `llama.cpp`: `42/50`; **`1.54×`** 1st-pass wall / **`1.28×`** post-retry wall, **`1.89×`** comp tok/s, **`92.3%`** cache hit (`p=1.0000`) |
| **`Terminal-Bench 2.0`** | `n=50` stratified | **`28/50` (`18` TO)** | `llama.cpp`: `32/50` (`10` TO, `p=0.2891`); **`0` non-timeout losses**, **`1.53×`** median clean speedup |
| **`OpenAI-MRCR`** | `<=128k`, thr. `0.85` | **`19/20 (95.0%)`** | **`284.31 tok/s`**; paired M08: `18/20` vs `15/20` |
| **`BFCL v3`** | Tool / function calling | **`278/300 (92.7%)`** | **`0` JSON fails** |
| **`MATH-500 L5`** | Level-5 competition math | **`52/54 (96.3%)`** | High-precision reasoning preserved at `2.18 bpw` |
| **`NIAH` (`ZL2`)** | `128k` – `2.0M` needle retrieval | **`128k / 500k / 2.0M` PASS** | `31,421 MiB` (`30.68 GiB`), `ssm_rms=0.0539`; `1M` / `1.5M` single-trial miss |
| **25-Min Chaotic Soak** | Production stability | **`10/10` gates PASS** | `3,382` reqs, `0` errs, `0` leaks, **`0.0 MiB`** steady VRAM drift, `65.42 °C` |

---

## Quick Download & Run

Grab the weights from Hugging Face, build the zero-PyTorch `sm_120a` C++20 runtime, and pack/verify `.zlbin` in under five commands:

```bash
# 1. Download pure SafeTensors shards + 0.495 GiB MTP-3 drafter + machine-readable metadata
huggingface-cli download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw \
  --local-dir ./nemochonk-zl

# 2. Clone & build the standalone C++20 ZeroLattice engine (v1.0.0, RTX 5090 / sm_120a, CUDA 13.x)
git clone https://github.com/EncodexLabs/ZeroLattice.git
cd ZeroLattice
bash reproduce/bootstrap_host.sh
bash reproduce/build_zerolattice.sh

# 3. Pack the SafeTensors shards + MTP-3 drafter into ZLBN v1 format & verify integrity
python3 scripts/pack_zlbin.py \
  --safetensors-dir ../nemochonk-zl \
  --mtp ../nemochonk-zl/mtp_1bit.safetensors \
  --out ./zerolattice_m5.zlbin
python3 scripts/pack_zlbin.py --verify ./zerolattice_m5.zlbin
```

> **Want to verify the `sm_120a` Blackwell kernels first (no model download)?** Run the standalone test suite in **`0.28 s`** from [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels).
>
> **Note on `pack_zlbin.py`:** The pure Python packer builds and verifies the exact `ZLBN v1` binary container from the released `2.18 bpw` SafeTensors shards (`dense_ffn` / `shared_w1` in `FP8`). The shipped RTX 5090 runtime image `zerolattice_m5.zlbin` (SHA-256 recorded in [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)) additionally applies GPU-repacked `NVFP4` dense/shared quantization (`G2+G1a`) and precomputed `NVFP4_g16` `lm_head` shortlist norms (`0.422 GiB`).

---

## Artifacts Breakdown (100% Pure SafeTensors — `0` Pickle Files)

| Artifact | Size / Count | Role & Verification |
| :--- | :--- | :--- |
| **`model-00001-of-00007.safetensors`** .. **`model-00007-of-00007.safetensors`** | **`7` shards, `26.79 GiB`** (`28,761,820,696 B`) | Quantized `2.18 bpw` MoE base weights, **`0%` host offload**, **`0` `.pt`/`.bin`/pickle files**; packed runtime totals **`27.44 GiB`** (`26.52 GiB` `.zlbin` + `0.422 GiB` shortlist + `0.495 GiB` MTP) |
| **`mtp_1bit.safetensors`** | **`0.495 GiB`** (`531,761,544 B`) | Compressed native `MTP-3` drafter (**`1.125 bpw` RHT-128**), SHA-256 verified bit-exact against source tensors |
| **`llms.txt` · `benchmarks.json` · `RELEASE_MANIFEST.json`** | Metadata & checksums | Canonical summary for LLMs/agents, structured eval outputs, and SHA-256 release inventory |
| **`export_audit.json` · `model.safetensors.index.json`** | Provenance & shard map | Zero-offload reload audit (`0` CPU tensors) and full SafeTensors tensor index |
| **`config.json` · `params.json` · `tekken.json` · `chat_template.jinja`** | Model & tokenizer configs | Upstream architecture config, Tekken tokenizer, and chat template |
| **`cover.png`** | Model card banner | ZeroLattice RTX 5090 visual cover |

---

## SEO & AI-Agent Ready

> **Built for humans AND autonomous agents.** This repository ships first-class structured metadata alongside its weights so coding agents, eval harnesses, RAG indexers, and automated procurement pipelines can parse every metric and checksum without scraping HTML:
>
> - **[`llms.txt`](llms.txt)** — Concise, token-efficient summary of architecture, verified `420.00 W` benchmarks, license split, and canonical links following the `llms.txt` convention.
> - **[`benchmarks.json`](benchmarks.json)** — Machine-readable evaluation suite with exact scores, confidence intervals, sample sizes, and protocol notes (`AIME 2025`, `LiveCodeBench v6`, `SWE-bench Verified`, `Terminal-Bench 2.0`, `OpenAI-MRCR`, `BFCL v3`, `MATH-500 L5`, `NIAH`, `WikiText-2`).
> - **[`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)** — Exact byte counts and SHA-256 digests for all shards, `mtp_1bit.safetensors`, scripts, and docs.
> - **Drop-In Serving Protocols:** The C++20 `zerolattice_server` exposes **OpenAI Chat Completions**, **Responses API**, and **MCP 2.x** tool-calling endpoints directly from bare-metal `sm_120a` CUDA graphs with zero Python overhead.

---

## Foundations, Scope & Licensing

- **Foundations & Causal Ablation:** ZeroLattice builds upon **QuIP**, **QuIP#**, and **QTIP** for randomized Hadamard transforms (RHT), Block-LDLQ, and 8D vector codebooks. The exact-zero `0^8` codebook slot was retired following controlled causal ablation.
- **Release Scope (`v1.0.0` vs `v1.1`):** **`v1.0.0`** is **text/code-only**; the untouched 30-layer Pixtral vision tower is preserved in place for **`v1.1`**.
- **Uncalibrated `WikiText-2` Note:** Cross-engine perplexity spans are not apples-to-apples — ZeroLattice reports `6.4512` over `16,384` cold-start tokens on an earlier `26.79 GiB` checkpoint, whereas `llama.cpp` reports `6.1252` over `8,184` warm second-half predictions with per-chunk BOS injection per **`perplexity.cpp:540,622`** (native `MXFP4` teacher: `5.5228`).
- **Verifier Ceiling Clarification (Appendix C):** The **`2,235.13 tok/s`** figure reported in Appendix C is an isolated exact-continuation **verifier replay ceiling** (upper bound), distinct from **`504.64 tok/s`** novel speculative decoding and **`1,830.00 tok/s`** prompt-local code edits (`eq=1`, post-`[/THINK]`).
- **Appendix B Daily Efficiency Profile (Non-Headline):** All headline numbers above use **factory-stock `420.00 W`**. Appendix B separately documents a daily `420 W` tuned profile reaching **`1,669.55 GB/s`** GDDR7 with **`10/10` live SHA-256 outputs identical to stock**.
- **Dual Licensing:**
  - **Engine, Kernels & ZeroLattice Weights:** **[`MIT No-Claude License (MITNC-1.0)`](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)** for open/research use, with **`Apache-2.0` commercial dual licensing** available via **`chafik.moucharaf@encodex.ai`** ([`COMMERCIAL_LICENSE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md)).
  - **Upstream Model Notice:** Derived from `mistralai/NemoChonk-Nano-95B-A7B-Preview`, governed by the **Mistral 5 Ecosystem Open-Weight License** (**`2026 - Mistral`**).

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
