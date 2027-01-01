![ZeroLattice — 95B on One RTX 5090 at 333 tok/s and 2M Context](hf_release/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/cover.png)

# ZeroLattice

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![MITNC-1.0](https://img.shields.io/badge/Engine%20%26%20Weights-MITNC--1.0-blue)](LICENSE)
[![Apache-2.0 dual](https://img.shields.io/badge/Commercial-Apache--2.0%20dual-0369A1)](COMMERCIAL_LICENSE.md)
[![reproduce/ Apache-2.0](https://img.shields.io/badge/reproduce%2F-Apache--2.0-green)](reproduce/LICENSE)
[![Paper CC-BY-4.0](https://img.shields.io/badge/Paper%20%26%20Docs-CC--BY--4.0-lightgrey)](PAPER_LICENSE)
[![arXiv:2612.47041](https://img.shields.io/badge/arXiv-2612.47041-b31b1b.svg)](https://arxiv.org/abs/2612.47041)
[![DOI 10.5281/zenodo.25685994](https://zenodo.org/badge/DOI/10.5281/zenodo.25685994.svg)](https://doi.org/10.5281/zenodo.25685994)
[![X @EncodexLabs](https://img.shields.io/badge/X-@EncodexLabs-050608)](https://x.com/EncodexLabs)

[Demo Video (40s MP4)](https://encodex.ai/media/zerolattice-5090-demo.mp4) · [Interactive Showcase](https://encodex.ai/zerolattice) · [Hugging Face Weights](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) · [Paper (PDF)](paper/ZeroLattice_Paper.pdf) · [Paper (HTML5)](paper/index.html) · [arXiv Bundle](paper/arxiv_zerolattice.tar.gz) · [Kernel Tests (0.28s)](https://github.com/EncodexLabs/zerolattice_test_kernels) · [Benchmarks Dataset](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

ZeroLattice runs **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total / `6.7B` active parameters) on a single **32 GB RTX 5090** with `0%` CPU weight offload by compressing its `58.10 GB` native `MXFP4` weights to **`26.79 GiB`** (`2.18 bits/weight`, `7` pure `.safetensors` shards, `0` pickles) and **`27.44 GiB`** in GPU memory. Its standalone zero-PyTorch C++20 engine delivers **`332.9 tok/s`** single-stream decode (`1.64×` vs. `llama.cpp`), **`10,070 tok/s`** (`10,069.7`) `2k` prefill, **`1,830.0 tok/s`** code edits, and up to **`2.0M` tokens** (`2,097,152`) of single-GPU context at factory-stock `420 W`.

## Model Overview

| Specification | Details |
| :--- | :--- |
| **Base Model** | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano: `95.2B` total / `6.7B` active MoE; `1.0M` trained context limit; `v1.0.0` is text/code-only, Pixtral vision tower reserved for `v1.1`) |
| **Quantization** | `2.18 bits/weight` (`2.1773 bpw`) mixed-precision 8D lattice vector quantization (QuIP# / QTIP; high-sensitivity layers and hot experts kept in `MXFP4` / `NVFP4` / `FP8` / `BF16` / `FP32`) |
| **Checkpoint Size** | `26.79 GiB` (`7` pure `.safetensors` shards, `0` pickles) + `0.50 GiB` (`0.495 GiB`) speculative drafter (`mtp_1bit.safetensors`) — down from `58.10 GB` native `MXFP4` (`3.28 tok/s` PCIe offload) |
| **GPU Memory Used** | `27.44 GiB` total (`26.52 GiB` `.zlbin` base + `0.422 GiB` output-head shortlist + `0.495 GiB` drafter; `0%` CPU weight offload) |
| **Context Modes** | Default lossless `FP8` KV (`<= 128k`, `5,280 B/tok`, `28.11 GiB` VRAM @ `128k`) · Extended `ZL2` sparse KV (`> 128k` to `2.0M`, `1,424 B/tok`, `30.68 GiB` / `31,421 MiB` peak @ `2.0M`) |
| **Requirements** | `1× NVIDIA GeForce RTX 5090` (`32 GB` GDDR7, `sm_120a`), Linux x86_64 (`Ubuntu 26.04`), `CUDA 13.x` (`13.5` tested), zero PyTorch (`422 MiB` host RSS, `~3.5 s` boot) |
| **Serving APIs** | OpenAI `/v1/chat/completions`, `/v1/responses`, native Tekken v15 tool calling, and MCP `2.x` |

## Quickstart

```bash
# 1. Build the standalone zero-PyTorch C++20 runtime (RTX 5090, Linux x86_64, CUDA 13.x)
bash reproduce/bootstrap_host.sh && bash reproduce/build_zerolattice.sh

# 2. Download SafeTensors weights (26.79 GiB, 0 pickles) and pack/verify .zlbin
huggingface-cli download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw --local-dir ./weights && \
  python3 scripts/pack_zlbin.py --safetensors-dir ./weights --mtp ./weights/mtp_1bit.safetensors --out /tmp/model.zlbin && \
  python3 scripts/pack_zlbin.py --verify /tmp/model.zlbin

# 3. Start the server (MCP 2.x: python3 -m engine_v3.mcp_server) and send a test request
export ZEROLATTICE_API_KEY=local-dev
python3 -m zerolattice.cli serve \
  --backend cpp --zlbin /tmp/model.zlbin --model ./weights --kv-mode fp8 --port 8000
# In a second terminal:
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer $ZEROLATTICE_API_KEY" \
  -H "Content-Type: application/json" -d '{"model":"zerolattice","messages":[{"role":"user","content":"Hello!"}]}'
```

- Pass `--kv-mode zl2 --max-ctx 2097152` for `> 128k` long-context sessions or multi-agent `100k` swarms (the shipped RTX 5090 `zerolattice_m5.zlbin` in [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json) additionally includes GPU-repacked `NVFP4` dense/shared layers and precomputed shortlist norms).
- Verify Blackwell `sm_120a` CUDA/PTX kernels in `0.28 s` without downloading `27 GiB` weights via [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels).

## Performance

### Speed (1× RTX 5090, Stock 420 W)

![ZeroLattice vs llama.cpp Throughput](paper/figures/fig1_throughput_shootout.png)

| Workload | ZeroLattice | `llama.cpp` | Speedup |
| :--- | ---: | ---: | ---: |
| `B=1` Decode (CUDA Graph, `FP8`) | `332.9 tok/s` | `203.0 tok/s` | `1.64×` |
| `B=1` Decode (Engine Stream, `FP8`) | `320.4 tok/s` | `203.0 tok/s` | `1.58×` |
| `2k` Prefill | `10,069.7 tok/s` | `4,952.9 tok/s` | `2.03×` |
| `32k` Prefill (`FP8`) | `8,669.2 tok/s` | `4,525.0 tok/s` | `1.92×` |
| `B=4 @ 16k` Batch Decode | `882.0 tok/s` | — | — |
| `B=8` CUDA Graph Decode | `1,745.6 tok/s` | — | — |
| Shared-`100k` Live Swarm (`B=32`, `ZL2`) | `965.7 tok/s` | — | — |
| Speculative Reasoning Decode (`B=1`) | `504.6 tok/s` | — | — |
| Speculative Code-Edit Decode (`B=1`, `FP8`) | `1,830.0 tok/s` | — | — |

- All measurements ran at factory-stock `420 W` (`Ubuntu 26.04`, `CUDA 13.5`) against `llama.cpp` (`8899c49`, `UD-IQ2_XXS`, `24.90 GiB`, `0%` CPU offload; native `58.10 GB` `MXFP4` with PCIe offload runs `3.28 tok/s`). At `332.9 tok/s`, decode sustains `1,152.0 GB/s` (`73.6%` of the `1,564.9 GB/s` GDDR7 streaming ceiling); `32k` `ZL2` prefill reaches `8,441.7 tok/s` and shared-`100k` live swarm `B=8` reaches `867.6 tok/s` (`1,512.1 tok/s` GPU graph).
- Speculative decoding averaged `2.47` accepted tokens/step across `295,117` live `SWE-bench` steps (`350.7 tok/s` hard C++ with opt-in `DSpark`; the separate `2,235.13 tok/s` verifier replay upper bound is documented in Paper Appendix C, and an optional daily-driver tuned profile appears in Appendix B). A `25`-minute soak completed `3,382` requests (`10/10` gates, `0` errors, `0` page leaks, `0.0 MiB` VRAM drift, `65.4 °C` peak).

### Accuracy & Agentic Coding (Default FP8 KV)

![ZeroLattice Quality Benchmarks](paper/figures/fig5_quality_and_ablation.png)

| Benchmark | ZeroLattice | Details |
| :--- | ---: | :--- |
| `AIME 2025` (`avg@16`) | `93.3%` | `448 / 480`; `maj@16: 29 / 30`, `pass@16: 30 / 30` |
| `LiveCodeBench v6` (`avg@3`) | `89.3%` | `469 / 525` (`19,611` private tests; clustered 95% CI `84.95%–93.33%`) |
| `SWE-bench Verified` (`n=50`) | `82.0%` | `41 / 50` resolved (`39 / 50` at initial `50`-step cap) vs. `llama.cpp` `42 / 50` (`84.0%`, `p = 1.00`, `1.89×` faster completion tok/s) |
| `Terminal-Bench 2.0` (`n=50`) | `56.0%` | `28 / 50` vs. `llama.cpp` `32 / 50` (`64.0%`, `p = 0.29`); `0` wrong-answer losses (`18` vs. `10` timeouts), `1.53×` median speedup on `25` clean pairs |
| `OpenAI-MRCR` (`<= 128k`) | `95.0%` | `19 / 20` (threshold `0.85`, `284.3 tok/s`) |
| `BFCL v3` | `92.7%` | `278 / 300`, `0` JSON errors, `10 / 10` live Tekken v15 tool round-trips |
| `MATH-500` (`Level 5`) | `96.3%` | `52 / 54`, SymPy symbolic grading |

*Perplexity note:* Uncalibrated `WikiText-2` perplexity is `6.4512` over `16,384` cold-start tokens vs. `6.1252` over `8,184` warm second-half tokens in `llama.cpp` (native `MXFP4` teacher: `5.5228`).

## Long-Context Modes (128k FP8 vs. 2.0M ZL2)

ZeroLattice defaults to lossless `FP8` KV (`5,280 B/tok`) for sessions up to `128k` tokens and offers opt-in `ZL2` rotated sparse KV (`1,424 B/tok`, `3.71×` smaller than `FP8`) for ultra-long contexts up to `2.0M` tokens. Across all five single-trial (`N=1`) windows from `128k` to `2,097,152` tokens at `420 W`, `ZL2` completed with `0` OOMs, `0` page leaks, and finite FP32 recurrent state (`ssm_rms 0.0539–0.0625`).

![ZeroLattice Memory Hierarchy and 2.0M Context](paper/figures/fig3_memory_and_2m_context.png)

| Context | Peak VRAM | Prefill | Decode | Single-Needle Test | Configuration |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `128k` (`131,072`) | `29,893 MiB` | `7,633.5 tok/s` | `48.0 tok/s`\* | `PASS` | `ZL2`, Drafter + Shortlist On |
| `500k` (`500,000`) | `30,417 MiB` | `7,071.6 tok/s` | `41.9 tok/s`\* | `PASS` | `ZL2`, Drafter + Shortlist On |
| `1.0M` (`1,048,576`) | `30,001 MiB` | `6,579.1 tok/s` | `256.5 tok/s` | `MISS`\*\* | `ZL2`, Drafter + Shortlist Off |
| `1.5M` (`1,572,864`) | `30,715 MiB` | `6,132.4 tok/s` | `250.7 tok/s` | `MISS`\*\*\* | `ZL2`, Drafter + Shortlist Off |
| `2.0M` (`2,097,152`) | `31,421 MiB` | `5,756.0 tok/s` | `244.2 tok/s` | `PASS`\*\*\* | `ZL2`, Drafter + Shortlist Off |

\* `128k` and `500k` kept the speculative drafter and shortlist (`0.92 GiB`, rounded from `0.917 GiB`) enabled, folding a one-time `~1.5 s` CUDA Graph recapture into the short `67–69`-token decode timer; above `500k`, speculative drafting and shortlist are turned off to free `0.92 GiB` VRAM for KV cache.  
\*\* At `1.0M` (`chunk=2048`), the model located log entry `[log_1m=004838]` inside its `[THINK]` block and hit the `1,024`-token output cap before closing `[/THINK]`; with `chunk=1024` (and partitioned `3×500k` `3/3` at `30,509 MiB`), `1.0M` passes verbatim in `105` tokens (`OMEGA-M08-1M-6429`, `29,743 MiB`).  
\*\*\* Mistral 5 Nano is trained up to `1.0M` tokens, and `ZL2` sparse attention screens the top `512` KV pages (`32,768` tokens) per step. Beyond `1.0M`, single-trial (`N=1`) retrieval exhibits expected recall variance (`1.5M` fell outside the top-512 screen; `2.0M` stayed inside and emitted `HYPER-2M-ZL2-9042` verbatim). Use `ZL2` past `1.0M` for experimental ultra-long residency, and default `FP8` (`<= 128k`) for reliable retrieval.

## How It Works & Documentation

![ZeroLattice Architecture and 2-Stream Schedule](paper/figures/fig0_architecture_timeline.png)

- **2-Stream CUDA Graph Overlap:** Runs routed MoE experts concurrently with attention/recurrent mixers and shared experts for isolated `+15.2%` (`B=1`) and `+18.0%` (`B=8`) speedups with bit-exact parity.
- **4-Bit Cauchy-Schwarz Output-Head Shortlist:** Prunes the `262,144`-token vocabulary in `0.259 ms` (`1.83×` faster than `FP8`) with `3.25e-12` FP64 KL drift and zero host sync.
- **3-Tier Host & NVMe Memory:** Combines `28 GiB HugeTLB` host swaps (`19.72 GB/s` `FP8`, `3.41×`; `14.67 GB/s` `ZL2`) with direct `io_uring` NVMe slabs (`114.28 ms` `500k` cold reload, `6.49 GB/s`).
- **Compact Speculative Drafting & Exact Rollback:** Compresses the native `MTP-3` drafter `3.54×` to `0.50 GiB` (`0.495 GiB`, `1.125 bpw`) and pairs it with suffix matching and non-mutating recurrent rollback.
- **Quantization Foundations:** Built on **QuIP**, **QuIP#**, and **QTIP** (Randomized Hadamard Transforms, Block-LDLQ, and 8D vector codebooks); controlled ablation retired the exact-zero `0^8` claim (`0^8 → 1^8` improved `lastKL` by `-0.02251` and Top-1 by `+3.13 pp`).

Technical monographs (`docs/`, `CC-BY-4.0`): [`HOW_WE_BUILT_IT.md`](docs/HOW_WE_BUILT_IT.md) (chronological `M01 → M09` log) · [`ARCHITECTURE_END_TO_END.md`](docs/ARCHITECTURE_END_TO_END.md) (packing, 2-stream graphs, 3-tier memory, rollback & gateway) · [`END_TO_END_OPTIMIZATION.md`](docs/END_TO_END_OPTIMIZATION.md) (9-phase Linux workstation playbook) · [`ROOFLINE_FORENSICS.md`](docs/ROOFLINE_FORENSICS.md) (`nsys` / `ncu` Blackwell `sm_120a` roofline profiling) · [`MODEL_ADAPTATION_GUIDE.md`](docs/MODEL_ADAPTATION_GUIDE.md) (~10% new-model adapter) · [`GRAVEYARD.md`](docs/GRAVEYARD.md) (all `55` killed hypotheses `G001–G055`).

Reproduce figures, verify manifest/sync checks, and run CPU unit tests: `bash reproduce/reproduce_all.sh && pytest -q tests/test_zerolattice_cpu.py`

## For AI Agents

- **Machine-readable specifications:** [`llms.txt`](llms.txt) (concise spec), [`benchmarks.json`](benchmarks.json) (all metrics, confidence intervals, and long-context runs), and [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json) (SHA-256 ledger across shards, binaries, paper, and docs).
- **Safe artifact repositories:** Pure SafeTensors weights at [`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) (`7` shards + `mtp_1bit.safetensors`, `0` pickles) and full raw traces at [`EncodexLabs/ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks).
- **Serving endpoints:** OpenAI `/v1/chat/completions`, `/v1/responses`, native Tekken v15 tool calling (`10 / 10` live round-trips), and MCP `2.x` (`engine_v3/mcp_server.py`).

## License

| Component | License | Details |
| :--- | :--- | :--- |
| Core engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), kernels & quantized weights | [`MITNC-1.0`](LICENSE) + [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md) | `Apache-2.0` commercial dual available (`chafik.moucharaf@encodex.ai`); derived from Mistral 5 Nano under the Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`) |
| `reproduce/`, `tests/` & `scripts/pack_zlbin.py` | [`Apache-2.0`](reproduce/LICENSE) | Permissive license for reproduction, packing, and benchmarking |
| `paper/` & `docs/` | [`CC-BY-4.0`](PAPER_LICENSE) | Paper PDF, HTML5 edition, figures, and technical monographs |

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
