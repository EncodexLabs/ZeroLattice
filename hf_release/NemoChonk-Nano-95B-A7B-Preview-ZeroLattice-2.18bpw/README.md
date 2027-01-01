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

# Mistral 5 Nano (95.2B MoE) — ZeroLattice 2.18 bpw

[**C++20 Engine (`v1.0.0`)**](https://github.com/EncodexLabs/ZeroLattice) · [**Live RTX 5090 Demo Video (MP4)**](https://encodex.ai/media/zerolattice-5090-demo.mp4) · [**arXiv:2612.47041**](https://arxiv.org/abs/2612.47041) · [**14-Page Paper PDF**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [**HTML5 Paper**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html) · [**Blackwell Kernels (`0.28 s`)**](https://github.com/EncodexLabs/zerolattice_test_kernels) · [**Benchmarks Dataset**](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · [**Zenodo DOI**](https://doi.org/10.5281/zenodo.25685994) · [**Website**](https://encodex.ai/zerolattice) · [**@EncodexLabs**](https://x.com/EncodexLabs) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

**ZeroLattice** compresses `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano, `95.2B` total / `6.7B` active) from `58.10 GB` native `MXFP4` down to **`26.79 GiB`** across `7` pure `.safetensors` shards (`0` pickles) at **`2.18 bits/weight`** (`2.1773 bpw` exact), plus a **`0.50 GiB`** (`0.495 GiB`) `MTP-3` speculative drafter — totaling **`27.44 GiB`** GPU memory on `1× 32 GB RTX 5090` with `0%` CPU weight offload.
Running in a zero-PyTorch C++20 engine at stock `420 W`, it reaches **`332.9 tok/s`** single-user (`B=1`) decode, **`10,070 tok/s`** (`10,069.7 tok/s`) `2k` prefill, **`1,830.0 tok/s`** prompt-local code edits, and up to **`2.0M`-token** single-GPU context residency.

---

## Model Overview

| Specification | Value |
| :--- | :--- |
| **Base Model** | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `6.7B` active; `40` blocks: `32` GDP recurrent + `8` DSA NoPE + `28` MoE × `512` experts, `top-10` routed) |
| **Quantization Method** | `2.18 bpw` (`2.1773 bpw` exact) mixed-precision QuIP#/QTIP 8D spherical lattice vector quantization (RHT + 8-col Block-LDLQ on `w1`, 3-gain RTN on `w2`; block `B14` and top-16 Zipf VIP experts across `15` MoE blocks kept in `MXFP4`; dense/routers/norms in `NVFP4`/`FP8`/`BF16`/`FP32`) |
| **Native vs. Quantized Size** | `58.10 GB` (`54.11 GiB`) native `MXFP4` (`3.28 tok/s` PCIe offload) → **`26.79 GiB`** (`7` pure `.safetensors` shards, `0` pickles) + **`0.495 GiB`** (`0.50 GiB`) `MTP-3` drafter (`1.125 bpw`, `mtp_1bit.safetensors`) |
| **Runtime GPU Memory** | **`27.44 GiB`** (`26.52 GiB` packed `.zlbin` + `0.422 GiB` lossless Cauchy-Schwarz `lm_head` shortlist + `0.495 GiB` `MTP-3` drafter; `0%` CPU weight offload; `~4.5 GiB` free on `32,607 MiB` RTX 5090) |
| **KV Cache Regimes** | **Default `FP8` (`<= 128k`):** `5,280 B/tok` (`28.11 GiB` total VRAM @ `128k`) · **Opt-in `ZL2` (`> 128k` to `2.0M`):** `1,424 B/tok` (`~2.2-bit`, `3.71×` smaller than `FP8`, `31,421 MiB` / `30.68 GiB` peak @ `2.0M`) |
| **Context Length** | `1.0M` (`1,048,576`) tokens upstream trained ceiling; single-GPU `ZL2` residency verified to `2.0M` (`2,097,152`) tokens |
| **Hardware & Runtime** | `1× NVIDIA GeForce RTX 5090` (`sm_120a`, `32 GB` GDDR7, stock `420.00 W`, CUDA `13.5`); zero-PyTorch C++20 (`LDD_TORCH=0`, `422.02 MiB` host RSS, `~3.5 s` boot) |
| **Release Scope** | `v1.0.0` text and code only (untouched 30-layer Pixtral vision tower ships in place for `v1.1`) |

---

## Quickstart

```bash
# 1. Download pure SafeTensors shards (26.79 GiB, 0 pickles) + 0.495 GiB MTP-3 drafter
huggingface-cli download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw \
  --local-dir ./nemochonk-zl

# 2. Build the zero-PyTorch C++20 engine (v1.0.0, RTX 5090 sm_120a, CUDA 13.x)
git clone --branch v1.0.0 https://github.com/EncodexLabs/ZeroLattice.git && cd ZeroLattice
bash reproduce/bootstrap_host.sh && bash reproduce/build_zerolattice.sh

# 3. Pack and verify the ZLBN v1 container
python3 scripts/pack_zlbin.py \
  --safetensors-dir ../nemochonk-zl \
  --mtp ../nemochonk-zl/mtp_1bit.safetensors \
  --out ./zerolattice_m5.zlbin
python3 scripts/pack_zlbin.py --verify ./zerolattice_m5.zlbin
```

> **Tip:** Want to verify the Blackwell `sm_120a` kernels in **`0.28 s`** without downloading `26.79 GiB` of weights? Run `./build/test_kernels --synthetic` from [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels).
>
> **Container note:** `pack_zlbin.py` packs the released `2.18 bpw` SafeTensors shards (`dense_ffn` / `shared_w1` in `FP8`). The shipped RTX 5090 runtime image `zerolattice_m5.zlbin` (SHA-256 in [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)) additionally applies GPU-repacked `NVFP4` dense/shared packing (`G2+G1a`) and precomputed `NVFP4_g16` `lm_head` shortlist norms (`0.422 GiB`).

### OpenAI-Compatible & MCP 2.x Server

Start the server (`zerolattice.cli serve` exposes OpenAI `/v1/chat/completions`, `/v1/responses`, native Tekken v15 tool calling (`10/10` live round-trips), and MCP `2.x` via `python3 -m engine_v3.mcp_server`):

```bash
# 4. Start the local server (default FP8 KV <= 128k)
export ZEROLATTICE_API_KEY=local-dev
python3 -m zerolattice.cli serve \
  --backend cpp --zlbin ./zerolattice_m5.zlbin --model ../nemochonk-zl --kv-mode fp8 --port 8000

# In a second terminal:
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $ZEROLATTICE_API_KEY" \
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

## Performance

All headline numbers were measured on `1× NVIDIA GeForce RTX 5090` (`sm_120a`, `32 GB` GDDR7, `nvidia-open 620.70.10`, `CUDA 13.5.79`, Ubuntu `26.04.1 LTS`) at factory-stock **`420.00 W`** (`mem=13,801 MHz`, `NO -lmc`). The `llama.cpp` baseline is commit `8899c49` running `UD-IQ2_XXS` (`2.0625 bpw`, `24.90 GiB` GPU-resident, `27,705 MiB` at `128k` `F16` KV, `0%` CPU offload).

### Speed

| Workload | ZeroLattice (`2.18 bpw`) | `llama.cpp` (`UD-IQ2_XXS`) | Notes |
| :--- | ---: | ---: | :--- |
| **Raw `B=1` Decode (`FP8` Graph)** | **`332.9 tok/s`** | `203.0 tok/s` | `1.64×` speedup (`320.43` engine, best `335.68`; `1,152.0 GB/s` shortlist-adj = `73.6%` of `1,564.9` ceiling / `76.3%` D2D copy / `64.3%` nominal; `llama.cpp` `202.98 ± 5.42`) |
| **Prefill (`2k` tokens)** | **`10,069.7 tok/s`** | `4,952.9 tok/s` | `2.03×` speedup (bitwise deterministic) |
| **Prefill (`32k` `FP8` KV)** | **`8,669.2 tok/s`** | `4,525.0 tok/s` | `1.92×` speedup (`32k ZL2`: `8,441.7 tok/s`) |
| **Concurrent `B=4` (`16k` ctx)** | **`882.0 tok/s`** | — | Aggregate throughput (`882.01 tok/s`) |
| **Concurrent `B=8` (`FP8` Graph)** | **`1,745.6 tok/s`** | — | Aggregate (`1,745.58 tok/s`); isolated 2-stream overlap `+15.2%` `B=1` / `+18.0%` `B=8` |
| **Shared-`100k` Swarm (`B=32`)** | **`965.7 tok/s`** | — | Live `c=1024` (`B=8`: `867.58`, `B=16`: `943.11`; GPU graph `B=8`: `1,512.05 tok/s`) |
| **Speculative (Open-Ended)** | **`504.6 tok/s`** | — | `MTP-3` + suffix (`504.64`; hard C++ `DSpark` `350.74 tok/s`, `+11.9%` over `313.51`) |
| **Speculative (Code Edits)** | **`1,830.0 tok/s`** | — | Bit-exact post-`[/THINK]` prompt-local (`1,796.91` `ZL2`; `2.47` live SWE accepted tok/step across `295,117` steps) |
| **3-Tier Host / NVMe Reload** | **`19.72 GB/s`** | — | `28 GiB` HugeTLB `FP8` (`3.41×`; `ZL2` `14.67 GB/s`, `2.79×`); `io_uring` cold `500k` NVMe `114.28 ms` (`6.49 GB/s`) |
| **25-Min Production Soak** | **`10 / 10` gates** | — | `3,382` requests, `0` errors, `0` leaked pages, `0.0 MiB` steady VRAM drift, peak `65.4 °C` (`65.42 °C`) |

- **Appendix C Replay Ceiling:** A separate `2,235.13 tok/s` number in Appendix C (`test_w3_w4.cpp`) measures an exact-continuation verifier replay ceiling (upper bound only), not live editing or free-form decode throughput.
- **Appendix B Tuned Profile:** All headline figures use factory-stock `420.00 W`. Appendix B separately records a daily `420 W` tuned profile (`1,669.55 GB/s`, `10/10` live outputs identical to stock).

### Accuracy & Agentic Coding

| Benchmark | Protocol | ZeroLattice (`2.18 bpw`) | Notes |
| :--- | :--- | ---: | :--- |
| **`AIME 2025`** | `avg@16` (`480` rollouts) | **`93.33%`** | `448/480` (95% CI `[90.74%, 95.24%]`), `maj@16 = 29/30`, `pass@16 = 30/30` |
| **`LiveCodeBench v6`** | Hidden `avg@3` (`19,611` tests) | **`89.33%`** | `469/525` (clustered 95% CI `[84.95%, 93.33%]`), `pass@3 = 161/175`, Easy `100%` / Med `96.15%` / Hard `79.17%` |
| **`SWE-bench Verified`** | `n=50` stratified | **`41 / 50 (82.0%)`** | `39/50` 1st-pass (`step_limit=50`), `2/2` truncated tasks resolved at official `step_limit=250`; vs `llama.cpp` `42/50 (84.0%)` (`p=1.0000`, `1.89×` completion tok/s, `1.54×` 1st-pass / `1.28×` total wall) |
| **`Terminal-Bench 2.0`** | `n=50` stratified | **`28 / 50 (56.0%)`** | `18` timeouts vs `llama.cpp` `32/50 (64.0%, 10 TO, p=0.2891)`; `0` wrong-answer losses (all `6/6` `llama`-only wins were ZL timeouts; `2/2` ZL-only clean wins); `1.53×` median speedup on `25` both-pass tasks |
| **`OpenAI-MRCR`** | `<= 128k` (thr. `0.85`) | **`19 / 20 (95.0%)`** | Max prompt `58,830` tok, `284.31 tok/s` (`max_new=4096`); paired M08 (`max_new=768`): `18/20 FP8` vs `15/20 ZL2` |
| **`BFCL v3`** | `300` tool-call items | **`92.67%`** | `278/300`, `0` JSON parse failures, `10/10` live Tekken v15 tool round-trips |
| **`MATH-500 L5`** | `54`-problem Level-5 slice | **`96.30%`** | `52/54`, deterministic Hendrycks/SymPy symbolic grading |
| **`WikiText-2` PPL** | Uncalibrated spans | `6.4512` | `16,384`-token cold-start on earlier `26.79 GiB` ckpt (`KLD 0.1809`, `Top-1 83.81%`) vs `llama.cpp` `6.1252` (`8,184`-token warm 2nd-half spans with per-chunk BOS) vs native `MXFP4` `5.5228` |

---

## Long-Context Modes (128k FP8 vs. 2.0M ZL2)

Use default **`FP8` KV (`<= 128k`, `28.11 GiB` VRAM)** for dependable coding, math, tool use, and retrieval. Opt-in **`ZL2` KV (`1,424 B/tok`, `3.71×` smaller than `FP8`)** extends single-GPU residency to `2.0M` tokens (`0` OOMs, `0` leaked pages, finite `ssm_rms 0.0539–0.0625` across all windows). Full telemetry lives in [`benchmarks.json`](benchmarks.json).

| Context | Peak VRAM | Prefill | Decode | Single-Needle Test | Configuration |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `128k` (`131,072`) | `29,893 MiB` | `7,633.5 tok/s` | `47.97 tok/s`\* | `PASS` | `ZL2`, `chunk=2048`, Drafter On |
| `500k` (`500,000`) | `30,417 MiB` | `7,071.6 tok/s` | `41.88 tok/s`\* | `PASS` | `ZL2`, `chunk=2048`, Drafter On |
| `1.0M` (`1,048,576`) | `30,001 MiB` | `6,579.1 tok/s` | `256.53 tok/s` | `MISS`\*\* | `ZL2`, `chunk=2048`, Drafter Off |
| `1.5M` (`1,572,864`) | `30,715 MiB` | `6,132.4 tok/s` | `250.71 tok/s` | `MISS`\*\*\* | `ZL2`, `chunk=2048`, Drafter Off |
| `2.0M` (`2,097,152`) | `31,421 MiB` | `5,756.0 tok/s` | `244.22 tok/s` | `PASS`\*\*\* | `ZL2`, `chunk=2048`, Drafter Off |

\* `128k` and `500k` kept the speculative drafter and shortlist (0.92 GiB, rounded from 0.917 GiB) enabled, folding a one-time `~1.5 s` CUDA Graph recapture into the short `67–69`-token decode timer; above `500k`, both are turned off to free `0.92 GiB` VRAM for KV cache.

\*\* At `1.0M` (`chunk=2048`), the model located log entry `[log_1m=004838]` inside its `[THINK]` block and hit the `1,024`-token output cap before closing `[/THINK]`; with `chunk=1024`, `1.0M` passes verbatim in `105` tokens (`OMEGA-M08-1M-6429`, `29,743 MiB`). In `3×500k` multi-session testing, partitioned `chunk=1024` (`reserved_pages=7900`, `30,509 MiB`) passed `3/3`, while unpartitioned `chunk=2048` (`31,565.3 MiB`, `275.4–279.0 tok/s`) passed `1/3`.

\*\*\* Mistral 5 Nano is trained up to `1.0M` tokens, and `ZL2` sparse attention screens the top `512` KV pages (`32,768` tokens) per step. Beyond `1.0M`, single-trial (`N=1`) retrieval exhibits expected recall variance (`1.5M` fell outside the top-512 screen; `2.0M` stayed inside and emitted `HYPER-2M-ZL2-9042` verbatim at `30.68 GiB` peak VRAM, `~364 s` prefill). Use `ZL2` past `1.0M` for experimental ultra-long residency, and default `FP8` (`<= 128k`) for reliable retrieval.

---

## Files in This Repository

| Artifact | Size / Count | Role |
| :--- | :--- | :--- |
| `model-00001-of-00007.safetensors` .. `model-00007-of-00007.safetensors` | **`7` shards, `26.79 GiB`** (`28,761,820,696 B`) | `2.18 bpw` (`2.1773 bpw`) MoE base weights, `0%` CPU offload, `0` pickles |
| `mtp_1bit.safetensors` | **`0.495 GiB`** (`531,761,544 B`) | Compressed native `MTP-3` drafter (`1.125 bpw` RHT-128), SHA-256 verified |
| `llms.txt` · `benchmarks.json` · `RELEASE_MANIFEST.json` | Machine-readable metadata | Agent summary, benchmark telemetry, SHA-256 release inventory |
| `export_audit.json` · `model.safetensors.index.json` | Audit & shard index | Zero-offload reload audit (`0` CPU tensors) and SafeTensors map |
| `config.json` · `params.json` · `tekken.json` · `chat_template.jinja` | Model & tokenizer configs | Architecture config, Tekken v15 tokenizer, chat template |
| `cover.png` | Banner | ZeroLattice RTX 5090 visual cover |

---

## License

- **Engine, Kernels & ZeroLattice Weights:** **[`MIT No-Claude License (MITNC-1.0)`](https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE)** + **`Apache-2.0` commercial dual license** via **`chafik.moucharaf@encodex.ai`** ([`COMMERCIAL_LICENSE.md`](https://github.com/EncodexLabs/ZeroLattice/blob/main/COMMERCIAL_LICENSE.md)).
- **Benchmarks, `reproduce/` & `scripts/pack_zlbin.py`:** plain **`Apache-2.0`**. Paper & `docs/`: **`CC-BY-4.0`**.
- **Upstream Model Notice:** Derived from `mistralai/NemoChonk-Nano-95B-A7B-Preview` under the **Mistral 5 Ecosystem Open-Weight License** (**`2026 - Mistral`**).
- **Research Foundations:** Built on **QuIP**, **QuIP#**, and **QTIP** (RHT, Block-LDLQ, 8D vector codebooks). Controlled causal ablation retired the exact-zero `0^8` headline claim: replacing slot 0 (`0^8 → 1^8`) at identical scale `0.023829` improved `lastKL` by `-0.02251` and Top-1 by `+3.13 pp`.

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
