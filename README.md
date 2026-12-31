![ZeroLattice — 95B on One RTX 5090 at 333 tok/s and 2M Context](hf_release/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/cover.png)

# ZeroLattice — 95B Hybrid MoE (2.18 bpw) on One 32 GB RTX 5090

**Yes, the model is heavily quantized (`2.18 bits/weight`, `2.1773 bpw` exact):** ZeroLattice compresses `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano: `95.2B` total / `6.7B` active) with mixed-precision **QuIP# / QTIP** 8D spherical lattice vector quantization (`gaussvq8z_256` + Randomized Hadamard Transform + Block-LDLQ, keeping fragile blocks, top-16 Zipf VIP experts, and dense/router/norm layers in `MXFP4`/`NVFP4`/`FP8`/`BF16`/`FP32`), shrinking it from `58.10 GB` native `MXFP4` (`3.28 tok/s` PCIe offload) to **`26.79 GiB` across 7 pure `.safetensors` shards on disk** (`0` pickles) and **`27.44 GiB` packed in VRAM** (`0%` CPU weight offload).

**Bare-metal zero-PyTorch C++20 inference (`sm_120a`) at factory-stock `420.00 W`:** **`332.90 tok/s`** raw `B=1` decode (`1.64×` vs `llama.cpp`), **`10,069.7 tok/s`** `2k` prefill (`2.03×`), **`1,830.00 tok/s`** bit-exact code edits, and **`2.0M`-token** (`2,097,152`) single-GPU VRAM residency.

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![MITNC-1.0](https://img.shields.io/badge/Engine%20%26%20Weights-MITNC--1.0-blue)](LICENSE)
[![Apache-2.0 dual](https://img.shields.io/badge/Commercial-Apache--2.0%20dual-0369A1)](COMMERCIAL_LICENSE.md)
[![reproduce/ Apache-2.0](https://img.shields.io/badge/reproduce%2F-Apache--2.0-green)](reproduce/LICENSE)
[![Paper CC-BY-4.0](https://img.shields.io/badge/Paper%20%26%20Docs-CC--BY--4.0-lightgrey)](PAPER_LICENSE)
[![arXiv:2612.47041](https://img.shields.io/badge/arXiv-2612.47041-b31b1b.svg)](https://arxiv.org/abs/2612.47041)
[![DOI 10.5281/zenodo.25685994](https://zenodo.org/badge/DOI/10.5281/zenodo.25685994.svg)](https://doi.org/10.5281/zenodo.25685994)
[![X @EncodexLabs](https://img.shields.io/badge/X-@EncodexLabs-050608)](https://x.com/EncodexLabs)

**[Watch 40s RTX 5090 Hardware Proof Video (MP4)](https://encodex.ai/media/zerolattice-5090-demo.mp4)** · **[Interactive Showcase](https://encodex.ai/zerolattice)** · **[Download Weights on Hugging Face](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** · **[arXiv:2612.47041](https://arxiv.org/abs/2612.47041)** · **[14-Page Paper (PDF)](paper/ZeroLattice_Paper.pdf)** · **[HTML5 Web Edition](paper/index.html)** · **[arXiv Bundle](paper/arxiv_zerolattice.tar.gz)** · **[Test Blackwell Kernels in 0.28s](https://github.com/EncodexLabs/zerolattice_test_kernels)** · **[Benchmarks Dataset](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)** · **[Follow @EncodexLabs on X](https://x.com/EncodexLabs)**

**Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

---

## ZeroLattice in 30 Seconds & Exact 32 GB VRAM Budget

- **Why a 95B model fits on one 32 GB card:** Mistral 5 Nano has 40 blocks (72 sublayers: `32` Gated Delta Product recurrent + `8` Dynamic Sparse Attention NoPE layers) and `28` MoE blocks × `512` shortcut-latent experts (`top-10` routed, `6.7B` active per token). ZeroLattice quantizes routed MoE weights to **`2.18 bpw`** (`2.1773 bpw` exact) using `gaussvq8z_256` (`2 KB` L1/SMEM 8D codebook) + RHT + `w1` Block-LDLQ / `w2` 3-gain RTN, while keeping block `B14` in full native `MXFP4`, the top-16 Zipf VIP experts across `15` MoE blocks in `MXFP4`, and dense/router/norm/attention tensors in `NVFP4`/`FP8`/`BF16`/`FP32`.
- **Zero PyTorch, zero offload:** A standalone `sm_120a` C++20 runtime (`LDD_TORCH=0`, `422.02 MiB` host RSS, `~3.5 s` boot) reclaims **`+1.3 GiB` VRAM** over Python/PyTorch stacks and places all weights inside one 256-byte-aligned GDDR7 slab (**`0%` CPU weight offload**).
- **Dual-Profile KV (`FP8` default vs opt-in `ZL2`):** Coding, math, tool calling, and dependable retrieval (`<= 128k`) run **lossless `FP8` KV** (`5,280 B/tok`, `28.11 GiB` total @ `128k`). Opt-in **`ZL2` rotated sparse KV** (`1,424 B/tok`, `~2.2-bit`, `3.71×` smaller than `FP8`) unlocks `500k–2.0M` single-GPU residency and shared-`100k` swarms.

| Component / Memory Tier | Exact Size | Notes |
| :--- | ---: | :--- |
| Native `MXFP4` (`NemoChonk-Nano-95B-A7B-Preview`) | `58.10 GB` (`54.11 GiB`) | Exceeds 32 GB VRAM → PCIe offload (`3.28 tok/s` decode, `232.41 tok/s` 8k prefill) |
| HF SafeTensors on disk (`2.18 bpw` / `2.1773` exact) | `26.79 GiB` | `7` pure `.safetensors` shards, `0` pickles |
| Packed `.zlbin` base weights (VRAM) | `26.52 GiB` | Single GDDR7 slab (`NVFP4` dense FFN + `shared_w1`, `FP8` `shared_w2`) |
| `NVFP4_g16` Cauchy-Schwarz `lm_head` shortlist (VRAM) | `+0.422 GiB` | Lossless 2-stage head (`0.259 ms`, `KL_FP64 = 3.25e-12`) |
| `1.125 bpw` RHT-128 `MTP-3` drafter (`mtp_1bit.safetensors`) | `+0.495 GiB` | `531,761,544 B` (`3.54×` shrink from `1.75 GiB` native `MXFP4`) |
| **Total Runtime Weights in VRAM** | **`27.44 GiB`** | **`0%` CPU weight offload**, `~4.5 GiB` KV headroom on `32,607 MiB` RTX 5090 |
| Default `FP8` KV (`<= 128k`, lossless coding/retrieval) | `5,280 B/tok` | **`28.11 GiB`** total VRAM @ `128k` |
| Opt-in `ZL2` Sparse Rotated KV (`> 128k` to `2.0M` & swarms) | `1,424 B/tok` | `~2.2-bit` (`3.71×` smaller than `FP8`); **`31,421 MiB` (`30.68 GiB`)** peak @ `2,097,152` tokens |

---

## Headline Throughput (Factory-Stock `420.00 W`)

*Test rig: `1× NVIDIA GeForce RTX 5090` (`sm_120a`, 32 GB GDDR7), factory-stock **`420.00 W`** (`mem=13,801 MHz`, `NO -lmc`), `nvidia-open 620.70.10`, `CUDA 13.5.79`, Ubuntu `26.04.1 LTS`.*

| Regime | **ZeroLattice (`0%` Offload)** | `llama.cpp` (`UD-IQ2_XXS`) | Native `MXFP4` | Speedup / Note |
| :--- | ---: | ---: | ---: | :--- |
| **Raw `B=1` Decode (`FP8`)** | **`332.90 tok/s`** (`320.43` engine) | `202.98 ± 5.42 tok/s` | `3.28 tok/s` | **`1.64×`** graph (best `335.68`), **`1.58×`** engine |
| **Prefill (`2k`)** | **`10,069.7 tok/s`** | `4,952.9 tok/s` | — | **`2.03×`** faster; `det_max_abs = 0.0` |
| **Prefill (`32k` `FP8` / `ZL2`)** | **`8,669.2`** / **`8,441.7 tok/s`** | `4,525.0 tok/s` / — | — | **`1.92×`** (`FP8`); `det_max_abs = 0.0` |
| **Concurrent `B=4 @ 16k` / `B=8`** | **`882.01`** / **`1,745.58 agg`** | — | — | `+10.3%` `PAGE_CAP_BUCKETS`; `+18.0%` 2-stream `B=8` |
| **Live Shared-`100k` Swarm (`B=8/16/32`)** | **`867.58` / `943.11` / `965.66 agg`** | — | — | `c=1024` (`+81.2%` `B=8` `fast_tail_`); GPU graph `1,512.05` |
| **Cauchy-Schwarz `lm_head` Shortlist** | **`0.259 ms`** (`lm_stage2`: `30.8 µs`) | — | — | **`1.83×`** vs `0.475 ms` FP8; `KL_FP64 = 3.25e-12` |
| **Speculative `B=1` (Novel / Hard C++)** | **`504.64`** / **`350.74 tok/s`** | — | — | `novel0` / opt-in `DSpark` (`+11.9%`); **`2.47`** tok/step live |
| **Speculative `B=1` (Code Edit, `eq=1`)** | **`1,830.00` `FP8`** / **`1,796.91` `ZL2`** | — | — | Bit-exact post-`[/THINK]` prompt-local code edit |
| **3-Tier Memory (`HugeTLB` / NVMe)** | **`19.72 GB/s`** / **`114.28 ms`** | — | — | `28 GiB HugeTLB` (`3.41×`); `io_uring` `500k` cold (`6.49 GB/s`) |

- **Roofline bandwidth denominators (`B=1` FP8 graph @ `332.90 tok/s`):** Shortlist-adjusted active traffic (`3.4605 GB/tok`) yields **`1,152.0 GB/s`** = **`73.6%`** of `1,564.9 GB/s` streaming ceiling, **`76.3%`** of `1,510.54 GB/s` D2D copy, **`64.3%`** of `1,792.0 GB/s` nominal spec (`28 Gbps × 512 b`), and **`82.6%`** unshortlisted-byte equivalent (`3.8829 GB/tok`).
- **Apples-to-apples `llama.cpp` baseline (`8899c49`):** `UD-IQ2_XXS` (`2.0625 bpw`, `24.90 GiB` GPU-resident, `27,705 MiB` @ `128k` `F16` KV, `0%` CPU offload) on the exact same Linux RTX 5090 at stock `420.00 W`.
- **2-stream overlap & swarm details:** Isolated all-else-fixed 2-stream overlap (`MoE || Mixer+Shared`) adds **`+15.2%`** at `B=1` (`278.06 → 320.43`) and **`+18.0%`** at `B=8` (`1,479.04 → 1,745.58`, `max_abs = 0.0`); `PDL` was killed (`-1.45%`, `G048`). Live shared-`100k` swarm at default `c=2048` runs `790.42 / 918.40 / 945.25 agg` (`B=8 / 16 / 32`).
- **Speculative & Appendix C note:** Live SWE-bench averaged **`2.47` accepted tokens/step** across `295,117` steps; hard C++ opt-in `DSpark` rose `+11.9%` over `313.51 tok/s` base; `28 GiB HugeTLB` ZL2 swap hits `14.67 GB/s` (`2.79×`). The separate `test_w3_w4.cpp` **`2,235.13 tok/s`** measurement is an **exact-continuation verifier replay ceiling** (Appendix C — not held-out editing).

![ZeroLattice vs llama.cpp Regime-Separated Throughput Shootout](paper/figures/fig1_throughput_shootout.png)

*Figure 1: Regime-separated throughput comparison at factory-stock `420.00 W` — raw non-speculative `B=1` decode (A), `2k` and `32k` prefill (B), and concurrent batch / speculative `B=1` accepted throughput (C).*

---

## Public Quality & Head-to-Head Agentic Coding (Factory-Stock `420.00 W`, Default `FP8` KV)

| Benchmark | ZeroLattice Result | Baseline / Confidence Interval / Notes |
| :--- | ---: | :--- |
| **`AIME 2025`** (`avg@16`) | **`93.33%`** (`448/480`) | Rollout 95% CI `[90.74%, 95.24%]`; `maj@16 = 29/30` `[83.33%, 99.41%]`; `pass@16 = 30/30` |
| **`LiveCodeBench v6`** (hidden `avg@3`) | **`89.33%`** (`469/525`) | **`19,611` private tests**; problem-clustered 95% CI `[84.95%, 93.33%]`; `pass@3 = 161/175`, `maj@3 = 158/175` (Easy `100%`, Med `96.15%`, Hard `79.17%`) |
| **`SWE-bench Verified`** (`n=50`, 12 repos) | **`41/50` (`82.0%`)** (`39/50` 1st-pass) | vs `llama.cpp` `42/50` (`84.0%`, McNemar `p=1.0000`); `2/2` truncated `step_limit=50` tasks resolved at official `step_limit=250`; **`1.89×`** effective completion tok/s (`1.54×` 1st-pass / `1.28×` total gen wall) |
| **`Terminal-Bench 2.0`** (`n=50`, 16 cats) | **`28/50` (`56.0%`)** (`18` TO) | vs `llama.cpp` `32/50` (`64.0%`, `10` TO, McNemar `p=0.2891`); **`0` non-timeout wrong-answer losses** (`6/6` `llama`-only wins were ZL timeouts; `2/2` ZL-only clean wins); **`1.53×` median speedup** on `25` clean both-pass tasks |
| **`OpenAI-MRCR`** (`<= 128k`, thr. `0.85`) | **`19/20` (`95.0%`)** | Max prompt `58,830` tok, `284.31 tok/s` (`max_new=4096`); paired M08 (`max_new=768`): `18/20` `FP8` vs `15/20` `ZL2` |
| **`BFCL v3`** (tool calling) | **`278/300` (`92.7%`)** | `0` JSON parse fails + `10/10` live **Tekken v15** tool round-trips |
| **`MATH-500 L5`** | **`52/54` (`96.3%`)** | Deterministic 54-problem Level-5 slice, Hendrycks/SymPy symbolic grading |
| **`WikiText-2` PPL** (uncalibrated spans) | `6.4512` (`16,384` cold tokens) | Earlier `26.79 GiB` ckpt (KLD `0.1809`, Top-1 `83.81%`) vs `llama.cpp` `6.1252` (`8,184` warm 2nd-half preds w/ per-chunk BOS per `perplexity.cpp:540,622`) vs teacher `5.5228` |
| **25-Min Chaotic Soak** | **`10/10` hard gates** | `3,382` requests, `0` errors, `0` leaked pages, `0.0 MiB` steady VRAM drift, peak `65.42 °C` |

---

## Long-Context Residency & Forensic NIAH Breakdown (128k – 2.0M)

![ZeroLattice 3-Tier Memory Hierarchy and 2.0M Context Residency](paper/figures/fig3_memory_and_2m_context.png)

*Figure 2: `ZL2` rotated sparse KV scaling (`1,424 B/tok`, `3.71×` smaller than `FP8`) and 3-tier `VRAM → HugeTLB → io_uring NVMe` memory hierarchy fitting `2,097,152` tokens inside `31,421 MiB` (`30.68 GiB`) VRAM.*

All post-hotfix (`53a841b`) NIAH sweeps ran at factory-stock **`420.00 W`** with opt-in **`ZL2` KV** (`1,424 B/tok`: `160 B` codes + `10 B` scales + `8 B` box metadata × `8` DSA layers; `2.000` codes / `2.125` payload / `2.225` amortized bpw) at `chunk=2048` (`N=1` single-needle trial per window):

| Context Tokens | Draft+SL | Prefill (tok/s) | Decode (tok/s) | Peak VRAM | SSM State (`rms`) | `chunk=2048` (`N=1`) | Prior `chunk=1024` |
| :--- | :---: | ---: | ---: | ---: | :---: | :--- | :--- |
| **`128k`** (`131,072`) | On | `7,633.5` | `47.97` (`67` tok) | `29,893 MiB` | `0.0618` (finite) | **PASS** (`ZLAT-V2-128K-5504`) | — |
| **`500k`** (`500,000`) | On | `7,071.6` | `41.88` (`69` tok) | `30,417 MiB` | `0.0586` (finite) | **PASS** (`ZLAT-V2-500K-3819`) | — |
| **`1.0M`** (`1,048,576`) | Off | `6,579.1` | `256.53` (`1,024` tok) | `30,001 MiB` | `0.0625` (finite) | **MISS** (`[THINK]` hit `gen_toks=1024`) | **PASS** (`OMEGA-M08-1M-6429`, `105` tok, `29,743 MiB`) |
| **`1.5M`** (`1,572,864`) | Off | `6,132.4` | `250.71` (`191` tok) | `30,715 MiB` | `0.0557` (finite) | **MISS** (`1.5×` OOD; missed top-`512`) | — |
| **`2.0M`** (`2,097,152`) | Off | `5,756.0` (`~364 s`) | `244.22` (`155` tok) | `31,421 MiB` (`30.68 GiB`) | `0.0539` (finite) | **PASS** (`HYPER-2M-ZL2-9042`, `2.0×` OOD) | — |
| **`3×500k`** multi-session | Off | `7,101–7,196` | `275.4–279.0` | `31,565 MiB` | finite (`0` leaks) | **1/3** unpartitioned | **3/3** partitioned (`reserved_pages=7900`, `30,509 MiB`) |

### 4-Part Forensic Root-Cause Explanation

1. **5/5 single-GPU VRAM residency & numerical stability:** Every window from `128k` through `2.0M` (and `3×500k`) completed with `0` OOMs, `zero_page_leak=true`, and tightly bounded finite FP32 recurrent state (`ssm_rms` `0.0539–0.0625`), peaking at **`31,421 MiB` (`30.68 GiB`)** at `2,097,152` tokens.
2. **Why `1.0M` missed at `chunk=2048` (`[THINK]` cap, not lost needle):** The `1.0M` output preview shows the model located the exact needle record (`[log_1m=004838] repo=infra svc=auth shard=01 status=ok CRITICAL_AUDIT_KEY=...`), entered a `[THINK]` verification loop double-checking the `~2.2-bit` `ZL2` digits, and hit the `gen_toks=1024` ceiling before closing `[/THINK]`. Earlier `chunk=1024` verification passed `1.0M` verbatim in `105` tokens (`OMEGA-M08-1M-6429`, `29,743 MiB`), and partitioned `3×500k` (`reserved_pages=7900`) passed **`3/3`** (`30,509 MiB`).
3. **Why `1.5M` missed while `2.0M` passed (`N=1` OOD coarse-screen variance):** Mistral 5 Nano's trained context limit is `1.0M` tokens (`1.5M = 1.5×` OOD; `2.0M = 2.0×` OOD). DSA coarse screening over `~2.2-bit` `ZL2` KV retains only `512` pages (`32,768` tokens = `2.08%` of `1.5M` and `1.56%` of `2.0M`) per step. With `N=1` trial per window, `1.5M`'s needle page fell below the top-`512` cutoff (returning wrong UUID `7f3a9c2e-...`), whereas `2.0M`'s needle page survived screening and returned `HYPER-2M-ZL2-9042` verbatim.
4. **Why decode jumped from `47.97 / 41.88` to `256.53 / 244.22 tok/s`:** At `128k` and `500k`, `Draft+SL` (`0.917 GiB` = `0.495 GiB` MTP-3 + `0.422 GiB` shortlist) were **ON**, folding a one-time `~1.5 s` CUDA Graph recapture into short `67–69`-token decode timers. At `1.0M–2.0M`, `Draft+SL` were turned **OFF** to free `~0.92 GiB` VRAM for KV pages, measuring steady non-speculative decode (`244.22–256.53 tok/s`).

> **Honest Scope:** `2.0M` proves **single-GPU VRAM residency and numerical stability** on a 32 GB card — **not** dependable multi-needle recall past `1.0M`. Use the default lossless **`FP8` KV (`<= 128k`)** for reliable coding, tool use, and retrieval. Multi-needle **RULER** sweeps with stage-by-stage coarse-screen survival logging are planned next work.

---

## Six Core Systems Contributions

![ZeroLattice 32 GB Single-Slab Budget and 2-Stream CUDA Graph Timeline](paper/figures/fig0_architecture_timeline.png)

*Figure 3: Single-slab 32 GB RTX 5090 memory budget (`0%` CPU weight offload) and 2-stream CUDA Graph overlap schedule (`MoE || Mixer+Shared`).*

1. **Shortcut-Latent 2-Stream Overlap (`MoE || Mixer+Shared`):** Exploits pre-mixer residual independence inside CUDA Graphs on consumer `sm_120a` for isolated **`+15.2%` (`B=1`: `278.06 → 320.43`)** and **`+18.0%` (`B=8`: `1,479.04 → 1,745.58`)** speedups with bit-exact parity (`max_abs = 0.0`). Speculative `PDL` was tested and killed (`-1.45%`, [`docs/GRAVEYARD.md`](docs/GRAVEYARD.md)).
2. **CUDA-Graph Cauchy-Schwarz `lm_head` Shortlist:** `NVFP4_g16` Stage-1 + conservative FP16 row error norms cuts full-vocab head latency from `0.475` to **`0.259 ms` (`1.83×`)** with zero host sync (`lm_stage2` `107.8 → 30.8 µs`) and **`KL_FP64 = 3.25e-12`**.
3. **Dual-Profile `FP8 ↔ ZL2` Rotated Sparse KV (`1,424 B/tok`):** Packs K, V, and DSA indexer keys at `2.000` codes / `2.125` payload / `2.225` amortized bits/val (**`3.71×` smaller** than `5,280 B/tok` `FP8`) for **`2,097,152`-token single-GPU residency** (`31,421 MiB`, `ssm_rms = 0.0539`) while defaulting to lossless `FP8` at `<= 128k`.
4. **`0.495 GiB` `1.125 bpw` Native `MTP-3` + Suffix Drafting + Exact-`0.0` GDP Rollback:** **`3.54×` drafter shrink** (`mtp_1bit.safetensors`, RHT-128, zero pickles) + `HotSAM`/`RepoSuffixStore` + non-mutating 3-Householder GDP rollback (`23–112 µs` replay, `max_abs = 0.0`) sustains **`2.47` accepted tokens/step** across `295,117` live SWE-bench steps (`504.64` novel, `350.74` hard C++ w/ opt-in `DSpark`, `1,830.00` prompt-local code edit).
5. **Zero-PyTorch `sm_120a` C++20 Runtime & Scheduler Co-Design:** Eliminating PyTorch (`LDD_TORCH=0`) reclaims **`+1.3 GiB` VRAM** (`422.02 MiB` RSS, `~3.5 s` boot). Live-vs-GPU gap audits landed fine `PAGE_CAP_BUCKETS` (**`+10.3%`** `B=4 @ 16k`) and `fast_tail_` co-batching (**`+81.2%`** live `100k` swarm → **`867.58 agg`**).
6. **3-Tier Bare-Metal Linux Memory & `CCD0`/`CCD1` Co-Processing:** `28 GiB HugeTLB` host swaps (**`19.72 GB/s`** FP8, `3.41×`; **`14.67 GB/s`** ZL2, `2.79×`), `io_uring O_DIRECT` NVMe slabs (**`114.28 ms`** cold `500k` reload, `6.49 GB/s`), and `CCD1`-pinned CPU sidecars at `0.0 MiB` GPU VRAM.

---

## 4-Command Quickstart

```bash
# 1. Build the standalone zero-PyTorch sm_120a C++20 runtime (Ubuntu + CUDA 13.x + RTX 5090)
bash reproduce/bootstrap_host.sh && bash reproduce/build_zerolattice.sh

# 2. Download pure SafeTensors weights (26.79 GiB, 0 pickles) & pack/verify .zlbin
huggingface-cli download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw --local-dir ./weights && \
  python3 scripts/pack_zlbin.py --safetensors-dir ./weights --mtp ./weights/mtp_1bit.safetensors --out /tmp/model.zlbin && \
  python3 scripts/pack_zlbin.py --verify /tmp/model.zlbin

# 3. Serve OpenAI /v1/chat/completions, /v1/responses & Tekken v15 tools (or MCP 2.x via python3 -m engine_v3.mcp_server)
ZEROLATTICE_API_KEY=local-dev python3 -m zerolattice.cli serve \
  --backend cpp --zlbin /tmp/model.zlbin --model ./weights --kv-mode fp8 --port 8000
# Switch to --kv-mode zl2 --max-ctx 2097152 for >128k long-context or shared-100k swarms

# 4. Reproduce publication figures, verify SHA-256 manifest/sync/license gates & run CPU tests
bash reproduce/reproduce_all.sh && pytest -q tests/test_zerolattice_cpu.py
```

> **Verify Blackwell kernels in `0.28 s` — no model weights needed:** Run **[`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels)**.  
> *Note on Step 2:* The shipped RTX 5090 `zerolattice_m5.zlbin` (SHA-256 in [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)) additionally applies GPU-repacked `NVFP4` `dense_ffn`/`shared_w1` and the precomputed `NVFP4_g16` `lm_head` shortlist.

---

## For AI Agents

ZeroLattice exposes deterministic, machine-verifiable metadata and drop-in tool-calling endpoints so automated coding agents can audit every claim and integrate in one hop:

- **Machine-readable feeds:** [`llms.txt`](llms.txt) (complete concise spec), [`benchmarks.json`](benchmarks.json) (every raw metric, CI, NIAH window, and baseline config), and [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json) (SHA-256 ledger across binaries, shards, paper, and docs).
- **Safe Hugging Face repositories:** Weights at [`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) (`7` pure `.safetensors` shards + `mtp_1bit.safetensors`, `0` pickles — verified by `tests/test_zerolattice_cpu.py`) and full raw traces at [`EncodexLabs/ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks).
- **Drop-in serving interfaces:** OpenAI **`/v1/chat/completions`**, Codex-compatible **`/v1/responses`**, native **Tekken v15** integer-token tool calling (`10/10` live round-trips, `0` JSON parse fails on BFCL v3), and **MCP 2.x** (`engine_v3/mcp_server.py`).

---

## Documentation Monograph (`docs/`, `CC-BY-4.0`)

Every monograph below starts with a **30-Second Summary** and preserves full measured evidence:

- [`docs/HOW_WE_BUILT_IT.md`](docs/HOW_WE_BUILT_IT.md) — Chronological `M01 → M09` engineering log from Python/Triton to zero-PyTorch C++20
- [`docs/ARCHITECTURE_END_TO_END.md`](docs/ARCHITECTURE_END_TO_END.md) — Weight packing, 2-stream CUDA graphs, 3-tier memory, speculative rollback & HTTP/SSE/MCP
- [`docs/END_TO_END_OPTIMIZATION.md`](docs/END_TO_END_OPTIMIZATION.md) — 9-phase Linux AI workstation playbook (14 permanent hardware/OS landmines)
- [`docs/ROOFLINE_FORENSICS.md`](docs/ROOFLINE_FORENSICS.md) — `nsys` / `ncu` Blackwell `sm_120a` roofline forensics & live-vs-GPU gap audits
- [`docs/MODEL_ADAPTATION_GUIDE.md`](docs/MODEL_ADAPTATION_GUIDE.md) — Plug-in ~10% adapter guide for new MoE, hybrid-SSM, and Transformer models
- [`docs/GRAVEYARD.md`](docs/GRAVEYARD.md) — All `55` killed hypotheses (`G001–G055`) with measured RTX 5090 numbers

---

## Foundations, Scope & Smart License Split

- **Quantization Foundations:** Built on **QuIP**, **QuIP#**, and **QTIP** (Randomized Hadamard Transforms, Block-LDLQ, and 8D vector codebooks). Controlled causal ablation retired the exact-zero `0^8` headline claim: replacing slot 0 (`0^8 → 1^8`) at identical scale `0.023829` improved `lastKL` by `-0.02251` and Top-1 by `+3.13 pp`.
- **Scope (`v1.0.0`) & Caveats:** Text/code-only in `v1.0.0` (the 30-layer Pixtral vision tower remains untouched for **`v1.1`**). *`WikiText-2` span caveat:* `llama.cpp` (`8899c49`) scores `8,184` warm second-half predictions with per-chunk BOS per `perplexity.cpp:540,622`, whereas ZeroLattice scores `16,384` cold-start tokens on the earlier `26.79 GiB` checkpoint. `FrontierCode 2.0`, `SWE-Atlas`, and `Terminal-Bench 4.1 AA` are closed leaderboards cited as upstream Mistral references only. The separate `test_w3_w4.cpp` **`2,235.13 tok/s`** run is an exact-continuation verifier replay ceiling (Appendix C).
- **Appendix B Daily 420 W Profile (non-headline):** `+250 / +1,600 MHz` (`15,401 MHz` memory), **`1,669.55 GB/s`**, `B=1` **`343.25`**, `B=4` **`1,001.64`**, `B=8` **`1,829.88`**, `ZL2` edit **`1,839.3`**, `10/10` live SHA-256 == stock.

| Component | License | Details |
| :--- | :--- | :--- |
| Core engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), kernels & quantized weights | **[`MITNC-1.0`](LICENSE)** + **[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)** | `Apache-2.0` commercial dual available (`chafik.moucharaf@encodex.ai`); derived from Mistral 5 Nano under the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`) |
| `reproduce/`, `tests/` & `scripts/pack_zlbin.py` | **[`Apache-2.0`](reproduce/LICENSE)** | Plain permissive license for reproduction, packing, and benchmarking |
| `paper/` & `docs/` | **[`CC-BY-4.0`](PAPER_LICENSE)** | Paper PDF, HTML5 edition, figures, and technical monograph |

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
