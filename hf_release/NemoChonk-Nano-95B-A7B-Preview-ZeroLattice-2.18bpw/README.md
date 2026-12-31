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

# Mistral 5 Nano (95.2B MoE) — ZeroLattice `2.18 bpw` QuIP#/QTIP 8D Lattice VQ + `0.495 GiB` MTP-3

**`2.18 bpw` (`2.1773 bpw`) mixed-precision QuIP / QuIP# / QTIP 8D spherical lattice vector quantization shrinks `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total / 6.7B active) from `58.10 GB` native `MXFP4` down to `26.79 GiB` (`7` pure `.safetensors`, `0` pickles) and `27.44 GiB` packed runtime VRAM on ONE 32 GB RTX 5090 (`0%` CPU weight offload, factory-stock `420.00 W`).**
Run locally in a zero-PyTorch C++20 `sm_120a` engine at **`332.90 tok/s`** raw `B=1` decode (`1.64×` vs `llama.cpp`), **`10,069.7 tok/s`** `2k` prefill (`2.03×`), **`1,830.00 tok/s`** prompt-local code edits, **`93.33%`** `AIME 2025`, **`89.33%`** hidden `LiveCodeBench v6`, and **`2.0M`-token single-GPU residency**.

[**C++20 Engine (`v1.0.0`)**](https://github.com/EncodexLabs/ZeroLattice) · [**Live RTX 5090 Demo Video (MP4)**](https://encodex.ai/media/zerolattice-5090-demo.mp4) · [**arXiv:2612.47041**](https://arxiv.org/abs/2612.47041) · [**14-Page Paper PDF**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [**HTML5 Paper**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html) · [**Blackwell Kernels (`0.28 s`)**](https://github.com/EncodexLabs/zerolattice_test_kernels) · [**Benchmarks Dataset**](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · [**Zenodo DOI**](https://doi.org/10.5281/zenodo.25685994) · [**Website**](https://encodex.ai/zerolattice) · [**@EncodexLabs**](https://x.com/EncodexLabs) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

---

## How `95.2B` Fits on One 32 GB RTX 5090 (`2.18 bpw` + VRAM Budget)

ZeroLattice builds on **QuIP / QuIP# / QTIP**: Randomized Hadamard Transform (RHT) + `8`-column Block-LDLQ on dense `w1` (`-39.7%` Hessian distortion, `0` extra bytes) / `3`-gain RTN on sparse `w2` + `8D` spherical lattice codebooks (`gaussvq8z_256`) on routed MoE experts, keeping fragile block **`B14`** in full native `MXFP4`, the **top-16 Zipf VIP experts across `15` MoE blocks** in native `MXFP4`, and dense/router/norm projections in higher-precision `NVFP4`/`FP8`/`BF16`/`FP32` (`2.1773 bpw` across MoE experts).

| Stage / Memory Component | Exact Size | Notes |
| :--- | ---: | :--- |
| **Upstream Native `MXFP4`** | `58.10 GB` (`54.11 GiB`) | Exceeds 32 GB card → `3.28 tok/s` PCIe offload (`232.41 tok/s` `8k` prefill) |
| **Released Pure SafeTensors (`7` shards)** | **`26.79 GiB`** (`26.7865 GiB`, `28,761,820,696 B`) | `0` `.pt`/`.bin`/pickle files; SHA-256 verified |
| **Packed `.zlbin` Base Weights** | `26.52 GiB` (`26.5191 GiB`) | GPU-repacked `NVFP4` dense/shared (`G2+G1a`) |
| **Cauchy-Schwarz `lm_head` Shortlist** | `0.422 GiB` (`0.4224 GiB`) | Mathematically lossless `NVFP4_g16` + FP16 row norms (`KL_FP64 = 3.25e-12`) |
| **Compressed Native `MTP-3` Drafter** | `0.495 GiB` (`531,761,544 B`) | `1.125 bpw` RHT-128 `mtp_1bit.safetensors` (`3.54×` shrink) |
| **Runtime Packed Total (`0%` CPU Offload)** | **`27.44 GiB`** (`27.4371 GiB` / `29,460,394,752 B`) | Leaves ~`4.5 GiB` free on `32,607 MiB` RTX 5090 (`+1.3 GiB` saved via zero-PyTorch C++20) |
| **Default `FP8` KV (`<= 128k` tokens)** | **`28.11 GiB`** total VRAM (`5,280 B/tok`) | **Default regime** for coding, math, tool use, and dependable retrieval |
| **Opt-In `ZL2` KV (`2.0M` = `2,097,152` tokens)** | **`31,421 MiB`** (`30.68 GiB`) peak (`1,424 B/tok`) | `2.78125 GiB` archived KV (`3.71×` smaller than `FP8`, `2.000`/`2.125`/`2.225` b/val; `Draft+SL` off) |

*Architecture:* `40` blocks (`72` sublayers) — `32` Gated Delta Product (GDP) recurrent + `8` Dynamic Sparse Attention (DSA) NoPE + `28` MoE blocks × `512` shortcut-latent experts (`top-10` routed); upstream trained context ceiling is **`1.0M` (`1,048,576`) tokens**.

---

## Speed Shootout (1× RTX 5090, Factory-Stock `420.00 W`)

All headline runs execute on `1× NVIDIA GeForce RTX 5090` (`sm_120a`, `32 GB` GDDR7, `nvidia-open 620.70.10`, `CUDA 13.5.79`, Ubuntu `26.04.1 LTS`, factory-stock **`420.00 W`**, `mem=13,801 MHz`, `NO -lmc`, `LDD_TORCH=0`, `422.02 MiB` host RSS, `~3.5 s` boot).

| Workload | **ZeroLattice (`v1.0.0`, `0%` Offload)** | **`llama.cpp` (`8899c49`, `UD-IQ2_XXS`)** | Key Proof / Accounting |
| :--- | ---: | ---: | :--- |
| **Raw `B=1` Decode (`FP8` KV)** | **`320.43`** engine / **`332.90`** graph *(best `335.68`)* | `202.98 ± 5.42 tok/s` | **`1.58×`** / **`1.64×`** vs `llama.cpp`; `1,152.0 GB/s` SL-adj (`73.6%` of `1,564.9` ceiling, `76.3%` of `1,510.54` D2D copy, `64.3%` of `1,792` nominal; `82.6%` full-byte equiv.) |
| **Prefill (`2k` / `32k FP8` / `32k ZL2`)** | **`10,069.7`** / **`8,669.2`** / **`8,441.7 tok/s`** | `4,952.9` / `4,525.0` / — | **`2.03×`** (`2k`) / **`1.92×`** (`32k FP8`); `det_max_abs = 0.0` |
| **Concurrent `B=4 @ 16k` / `B=8` Graph** | **`882.01`** / **`1,745.58 agg tok/s`** | — | Isolated 2-stream overlap: `+15.2%` `B=1` (`278.06 → 320.43`) / `+18.0%` `B=8` (`1,479.04 → 1,745.58`), `max_abs = 0.0` |
| **Live `100k` Shared-Prefix Swarm (`c=1024`)** | **`867.58`** (`B=8`) / **`943.11`** (`B=16`) / **`965.66`** (`B=32`) | — | GPU graph `B=8`: **`1,512.05 agg tok/s`** |
| **Speculative (`MTP-3` + Suffix)** | **`504.64`** novel / **`350.74`** C++ / **`1,830.00`** edit | — | Hard C++ `DSpark` `+11.9%` over `313.51`; edit `eq=1` post-`[/THINK]` (`1,796.91` `ZL2`); **`2.47`** live SWE accepted tok/step (`295,117` steps)\* |
| **3-Tier Host/NVMe Offload** | **`19.72 GB/s`** `FP8` / **`14.67 GB/s`** `ZL2` HugeTLB | — | `3.41×` / `2.79×` over pageable RAM; `io_uring` cold `500k` NVMe reload: **`114.28 ms`** (`6.49 GB/s`) |
| **25-Min Chaotic Production Soak** | **`10/10` hard gates (`3,382` reqs)** | — | `0` errors, `0` leaked pages, **`0.0 MiB`** steady VRAM drift, peak `65.42 °C` |

\*`llama.cpp` baseline: `UD-IQ2_XXS` (`2.0625 bpw`, `24.90 GiB` GPU-resident, `27,705 MiB` @ `128k F16 KV`, `0%` CPU offload). A separate `2,235.13 tok/s` figure in **Appendix C** (`test_w3_w4.cpp`) is an exact-continuation **verifier replay ceiling** (upper bound only), not live editing or free-form decode throughput.

---

## Quality & Agentic Coding Benchmarks (Stock `420.00 W`)

| Benchmark | Protocol | **ZeroLattice (`2.18 bpw`)** | Comparison & Exact Details |
| :--- | :--- | ---: | :--- |
| **`AIME 2025`** | `avg@16` (`480` rollouts) | **`93.33%` (`448/480`)** | Rollout 95% CI `[90.74%, 95.24%]`; `maj@16 = 29/30` `[83.33%, 99.41%]`; `pass@16 = 30/30` |
| **`LiveCodeBench v6`** | Hidden `avg@3` (`19,611` private tests) | **`89.33%` (`469/525`)** | Clustered 95% CI `[84.95%, 93.33%]`; `pass@3 = 161/175`, `maj@3 = 158/175`; Easy `100%`, Med `96.15%`, Hard `79.17%` |
| **`SWE-bench Verified`** | `n=50` stratified head-to-head | **`41/50 (82.0%)`** | `39/50 (78.0%)` at initial `step_limit=50` override, `2/2` truncated tasks resolved at official `step_limit=250`; vs `llama.cpp` `42/50 (84.0%)` (`p=1.0000`, `1.89×` comp tok/s, `1.54×` 1st-pass / `1.28×` total wall) |
| **`Terminal-Bench 2.0`** | `n=50` stratified head-to-head | **`28/50 (56.0%)`** (`18` TO) | vs `llama.cpp` `32/50 (64.0%, 10 TO, p=0.2891)`; **`0` non-timeout wrong-answer losses** (all `6/6` `llama`-only wins were ZL timeouts; `2/2` ZL-only clean wins); `1.53×` median speedup on `25` clean both-pass tasks |
| **`OpenAI-MRCR`** | `<= 128k`, thr. `0.85` | **`19/20 (95.0%)`** | Max prompt `58,830` tok, `284.31 tok/s` @ `max_new=4096`; paired M08 (`max_new=768`): `18/20 FP8` vs `15/20 ZL2` |
| **`BFCL v3`** | Function / tool calling | **`278/300 (92.67%)`** | `0` JSON parse failures, `10/10` live Tekken v15 tool round-trips |
| **`MATH-500 L5`** | Deterministic `54`-problem Level-5 slice | **`52/54 (96.30%)`** | Hendrycks/SymPy symbolic grading |
| **`WikiText-2` PPL** | Uncalibrated spans *(protocol note)* | `6.4512` (`16,384t` cold-start) | Earlier `26.79 GiB` ckpt (`KLD 0.1809`, `Top-1 83.81%`) vs `llama.cpp` `6.1252` (`8,184t` warm 2nd-half w/ per-chunk BOS per `perplexity.cpp:540,622`) vs native `MXFP4` teacher `5.5228` |

---

## Long-Context `ZL2` NIAH Forensics (`128k` – `2.0M`, Stock `420.00 W`)

Post-hotfix (`53a841b`, `chunk=2048`, `N=1` trial per window) full-sweep telemetry from [`benchmarks.json`](benchmarks.json) (`quality_and_fidelity.niah_full_window_stock_420w`):

| Window | Tokens | `Draft+SL` | Prefill (`tok/s`) | Decode (`tok/s`) | Gen Toks | `ssm_rms` | Peak VRAM | Leaks | Outcome / Forensic Note |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`128k`** | `131,072` | `On` | `7,633.5` | `47.97` | `67` | `0.0618` | `29,893 MiB` | `0` | **PASS** verbatim (`FINAL_ANSWER: ZLAT-V2-128K-5504`) |
| **`500k`** | `500,000` | `On` | `7,071.6` | `41.88` | `69` | `0.0586` | `30,417 MiB` | `0` | **PASS** verbatim (`FINAL_ANSWER: ZLAT-V2-500K-3819`) |
| **`1.0M`** | `1,048,576` | `Off` | `6,579.1` | `256.53` | `1024` | `0.0625` | `30,001 MiB` | `0` | **MISS** @ `chunk=2048` (`[THINK]` cap truncation after finding `[log_1m=004838]`); **PASS** verbatim @ `chunk=1024` (`105` tok, `29,743 MiB`, `OMEGA-M08-1M-6429`) |
| **`1.5M`** | `1,572,864` | `Off` | `6,132.4` | `250.71` | `191` | `0.0557` | `30,715 MiB` | `0` | **MISS** (`1.5×`-OOD beyond `1.0M` trained limit; needle page missed quantized top-512 `ZL2` coarse screen at `N=1`) |
| **`2.0M`** | `2,097,152` | `Off` | `5,756.0` | `244.22` | `155` | `0.0539` | **`31,421 MiB`** (`30.68 GiB`) | `0` | **PASS** verbatim (`FINAL_ANSWER: HYPER-2M-ZL2-9042`; `2.0×`-OOD needle page survived top-512 screen; `~364 s` prefill) |
| **`3×500k`** | `1,500,000` (`3` needles) | `Off` | — | `275.4–279.0` | — | finite | `31,565.3` / `30,509 MiB` | `0` | `1/3` unpartitioned (`chunk=2048`); **`3/3` partitioned** (`chunk=1024`, `reserved_pages=7900`) |

### Four Forensic Root Causes (Why `1.0M` & `1.5M` Behaved This Way)

1. **`5/5` Residency & Numerical Stability:** All five windows (`128k` → `2.0M`) completed with `0` OOMs, `zero_page_leak=true`, and finite FP32 recurrent state (`ssm_rms 0.0539–0.0625`), peaking at **`31,421 MiB` (`30.68 GiB`)** at `2,097,152` tokens.
2. **Why `1.0M` missed at `chunk=2048` (`[THINK]` cap truncation, not amnesia):** The saved `output_preview` shows the model located the exact needle record (`[log_1m=004838] repo=infra svc=auth shard=01 status=ok CRITICAL_AUDIT_KEY=...`), entered a `[THINK]` loop double-checking the ~2.2-bit `ZL2` payload, and hit `gen_toks=1024` before closing `[/THINK]`. Earlier `chunk=1024` verification passed `1.0M` verbatim in **`105` tokens** (`OMEGA-M08-1M-6429`, `29,743 MiB`) and partitioned `3×500k` passed **`3/3`**.
3. **Why `1.5M` missed while `2.0M` passed (`OOD` + `top-512` `ZL2` coarse filter at `N=1`):** Mistral 5 Nano's trained context ceiling is `1.0M` (`1,048,576` tokens), making `1.5M` **`1.5×`-OOD** and `2.0M` **`2.0×`-OOD**. DSA coarse screening over ~2.2-bit `ZL2` KV retains only **`512` pages (`32,768` tokens = `2.08%` of `1.5M`, `1.56%` of `2.0M`)** per step. With `N=1` trial per window, `1.5M`'s needle page fell below the top-512 cutoff (returning wrong UUID `7f3a9c2e-...`), whereas `2.0M`'s needle page survived screening and returned `HYPER-2M-ZL2-9042` verbatim.
4. **Why decode speed jumped from `47.97`/`41.88` to `256.53`/`244.22 tok/s`:** At `128k` and `500k`, **`Draft+SL`** (`0.917 GiB`) were **On** and folded a one-time ~`1.5 s` CUDA Graph recapture into short `67–69`-token timers (`47.97` and `41.88 tok/s`). At `1.0M–2.0M`, `Draft+SL` were **Off** to free ~`0.92 GiB` VRAM for KV pages, measuring steady non-speculative decode (`244.22–256.53 tok/s`).

> **Honest Residency Takeaway:** `2.0M` proves single-GPU VRAM residency and numerical stability on a 32 GB card — **not** dependable multi-needle recall past `1.0M`. Use **default lossless `FP8` KV (`<= 128k`, `28.11 GiB`)** for reliable coding, math, tool use, and retrieval; multi-needle RULER sweeps with stage-by-stage survival logging are planned next work.

---

## Quick Download, Build & Serve (CLI + OpenAI / MCP Agents)

```bash
# 1. Download pure SafeTensors shards (26.79 GiB, 0 pickles) + 0.495 GiB MTP-3 drafter
huggingface-cli download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw \
  --local-dir ./nemochonk-zl

# 2. Build the zero-PyTorch C++20 ZeroLattice engine (v1.0.0, RTX 5090 sm_120a, CUDA 13.x)
git clone --branch v1.0.0 https://github.com/EncodexLabs/ZeroLattice.git && cd ZeroLattice
bash reproduce/bootstrap_host.sh && bash reproduce/build_zerolattice.sh

# 3. Pack & verify ZLBN v1 container
python3 scripts/pack_zlbin.py \
  --safetensors-dir ../nemochonk-zl \
  --mtp ../nemochonk-zl/mtp_1bit.safetensors \
  --out ./zerolattice_m5.zlbin
python3 scripts/pack_zlbin.py --verify ./zerolattice_m5.zlbin
```

> **Verify `sm_120a` kernels without downloading `27 GiB`?** Run `./build/test_kernels --synthetic` in **`0.28 s`** from [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels).
>
> **Note on `pack_zlbin.py`:** Builds and verifies the `ZLBN v1` container from the released `2.18 bpw` SafeTensors shards (`dense_ffn` / `shared_w1` in `FP8`). The shipped RTX 5090 runtime image `zerolattice_m5.zlbin` (SHA-256 in [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)) additionally applies GPU-repacked `NVFP4` dense/shared quantization (`G2+G1a`) and precomputed `NVFP4_g16` `lm_head` shortlist norms (`0.422 GiB`).

### OpenAI-Compatible & MCP 2.x Agent Snippets

`zerolattice_server` exposes OpenAI `/v1/chat/completions`, `/v1/responses`, native Tekken v15 tool calling (`10/10` live round-trips), and **MCP 2.x**:

```bash
# OpenAI Chat Completions (default FP8 KV <= 128k)
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano-zerolattice-2.18bpw",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C++20."}],
    "temperature": 0.0,
    "max_tokens": 512
  }'
```

```json
{
  "mcpServers": {
    "zerolattice": {
      "url": "http://127.0.0.1:8000/mcp",
      "transport": "streamable-http",
      "model": "mistral-5-nano-zerolattice-2.18bpw"
    }
  }
}
```

---

## Shard Inventory (`100%` Pure SafeTensors — `0` Pickle Files)

| Artifact | Size / Count | Role & Verification |
| :--- | :--- | :--- |
| `model-00001-of-00007.safetensors` .. `model-00007-of-00007.safetensors` | **`7` shards, `26.79 GiB`** (`28,761,820,696 B`) | `2.18 bpw` (`2.1773 bpw`) MoE base weights, `0%` CPU offload, `0` pickles |
| `mtp_1bit.safetensors` | **`0.495 GiB`** (`531,761,544 B`) | Compressed native `MTP-3` drafter (`1.125 bpw` RHT-128), SHA-256 bit-exact |
| `llms.txt` · `benchmarks.json` · `RELEASE_MANIFEST.json` | Machine-readable provenance | Agent summary, structured evals & NIAH logs, SHA-256 release inventory |
| `export_audit.json` · `model.safetensors.index.json` | Audit & shard map | Zero-offload reload audit (`0` CPU tensors) and SafeTensors index |
| `config.json` · `params.json` · `tekken.json` · `chat_template.jinja` | Model & tokenizer configs | Upstream architecture config, Tekken v15 tokenizer, chat template |
| `cover.png` | Banner | ZeroLattice RTX 5090 visual cover |

---

## Foundations, Scope & License Split

- **Foundations & Exact-Zero Ablation:** Built on **QuIP**, **QuIP#**, and **QTIP** (RHT, Block-LDLQ, 8D vector codebooks). We retired the exact-zero `0^8` headline claim after controlled causal ablation: replacing only slot 0 (`0^8 → 1^8`) at identical scale `0.023829` improved `lastKL` by `-0.02251` and Top-1 by `+3.13 pp`.
- **Release Scope (`v1.0.0` → `v1.1`):** **`v1.0.0`** is **text/code-only**; the untouched 30-layer Pixtral vision tower ships in place for **`v1.1`**.
- **Appendix B Tuned Profile (Non-Headline):** All headline numbers above use **factory-stock `420.00 W`**. Appendix B separately reports a daily `420 W` tuned profile (`1,669.55 GB/s` GDDR7, `10/10` live SHA-256 outputs identical to stock).
- **License Split:**
  - **Engine, Kernels & ZeroLattice Weights:** **[`MIT No-Claude License (MITNC-1.0)`](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)** + **`Apache-2.0` commercial dual license** via **`chafik.moucharaf@encodex.ai`** ([`COMMERCIAL_LICENSE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md)).
  - **Benchmarks, `reproduce/` & `scripts/pack_zlbin.py`:** plain **`Apache-2.0`**. Paper & `docs/`: **`CC-BY-4.0`**.
  - **Upstream Model Notice:** Derived from `mistralai/NemoChonk-Nano-95B-A7B-Preview` under the **Mistral 5 Ecosystem Open-Weight License** (**`2026 - Mistral`**).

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
