---
license: apache-2.0
pretty_name: ZeroLattice Benchmarks
language:
  - en
tags:
  - benchmark
  - blackwell
  - rtx-5090
  - sm_120a
  - llm-inference
  - 2-bit-kv
  - mtp
  - long-context
  - cpp20
  - quantization
  - swe-bench
  - terminal-bench
  - aime-2025
  - livecodebench
  - safetensors
  - reproducibility
  - llms-txt
  - hugetlb
  - io_uring
  - energy
  - arxiv:2612.23892
---

![ZeroLattice — 95B on One RTX 5090 at 333 tok/s and 2M Context](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/resolve/main/cover.png)

# ZeroLattice Benchmarks — Audit Every Single Number (`Apache-2.0`)

> **Don't trust benchmark marketing screenshots. Inspect every seed, task ID, CI, GDDR7 denominator, and SHA-256 checksum.**

This dataset is the machine-readable, strict-provenance telemetry and reproducibility ledger for **ZeroLattice (`v1.0.0`)** — Encodex Research's full-stack bare-metal C++20/CUDA inference engine running the **95.2B hybrid MoE `NemoChonk-Nano-95B-A7B-Preview`** with **0% host weight offload** on a single **factory-stock `420.00 W` NVIDIA GeForce RTX 5090 (`32 GB` GDDR7, `sm_120a`)**.

### Quick Links — Download, Verify & Reproduce

| Resource | Link | What You Get |
| :--- | :--- | :--- |
| **Flagship 95B Weights** | [`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) | `26.79 GiB` (7 `safetensors` shards) + `0.495 GiB` `MTP-3` draft head |
| **Qwen3 Recipes** | [`EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice) | Verified `Qwen3-30B-A3B` quantization recipes & artifacts |
| **GitHub Engine (`v1.0.0`)** | [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) | Full C++20/CUDA runtime, `reproduce/` suite, `scripts/pack_zlbin.py` |
| **arXiv Preprint** | [`arXiv:2612.23892`](https://arxiv.org/abs/2612.23892) | Official arXiv paper page (`cs.NE` / `cs.LG` / `cs.CL` / `cs.DC`) |
| **13-Page Paper PDF** | [`ZeroLattice_Paper.pdf`](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html) | Full architecture, ablations, GDDR7 roofline & Appendix C verifier analysis |
| **Blackwell Kernels (`0.28s`)** | [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) | Standalone `sm_120a` CUDA kernel verification harness |
| **Archival DOI** | [`10.5281/zenodo.25685996`](https://doi.org/10.5281/zenodo.25685996) | Permanent Zenodo citation record (`v1.0.0`) |

---

## Side-by-Side Throughput, Footprint & Systems Comparison (RTX 5090, Stock `420.00 W`)

All headline runs execute at **factory-stock `420.00 W`** (`mem=13,801 MHz`, no clock lock, `0%` CPU weight offload for ZeroLattice). **`llama.cpp`** baseline: commit `8899c49`, `UD-IQ2_XXS`, `-ngl 999 -fa 1 -np 1 -c 131072` (`F16` KV cache).

| Metric | **ZeroLattice (`v1.0.0`, `0%` Offload)** | **`llama.cpp` (`8899c49`, `UD-IQ2_XXS`)** | **Native `MXFP4`** | Notes & Exact Accounting |
| :--- | ---: | ---: | ---: | :--- |
| **Model Footprint** | **`26.79 GiB`** (7 shards) / **`27.44 GiB`** packed runtime | Fits `32 GB` (`4.9 GiB` free @ `128k`) | `58.10 GB` (offloaded) | Runtime includes shortlist + **`0.495 GiB` `MTP-3`** (`1.125 bpw`) |
| **Raw `B=1` Decode (`FP8`)** | **`320.43`** engine / **`332.90`** graph *(best `335.68`)* | `202.98 ± 5.42 tok/s` | `3.28 tok/s` (offloaded) | **`1.58×`** engine / **`1.64×`** graph vs `llama.cpp`; see 4 GDDR7 denominators below |
| **Prefill (`2k` prompt)** | **`10,069.7 tok/s`** | `4,952.9 tok/s` | — | **`2.03×`** vs `llama.cpp`; `det_max_abs = 0.0` |
| **Prefill (`32k`, `FP8` KV)** | **`8,669.2 tok/s`** | `4,525.0 tok/s` | — | **`1.92×`** vs `llama.cpp`; `det_max_abs = 0.0` |
| **Prefill (`32k`, `ZL2` KV)** | **`8,441.7 tok/s`** | — | — | `det_max_abs = 0.0` (exact replay determinism) |
| **Concurrent `B=4 @ 16k`** | **`882.01 agg tok/s`** | — | — | Multi-request long-context batching on 1 GPU |
| **Concurrent `B=8` Identical** | **`1,745.58 agg tok/s`** | — | — | Isolated 2-stream overlap: **`+15.2%`** (`B=1`) / **`+18.0%`** (`B=8`), `max_abs = 0.0` |
| **Live `100k` Swarm (`B=8` / `16` / `32`, `c=1024`)** | **`867.58` / `943.11` / `965.66 agg`** | — | — | At `c=2048`: `790.4` / `918.4` / `945.3 agg`; GPU graph: **`1,512.05 agg`** |
| **Speculative — Novel** | **`504.64 tok/s`** | — | — | Accepted-only tokens with `0.495 GiB` `MTP-3` |
| **Speculative — Hard C++ (`DSpark`)** | **`350.74 tok/s`** | — | — | **`+11.9%`** opt-in `DSpark` gain |
| **Speculative — Prompt-Local Edit (`eq=1`)** | **`1,830.00 tok/s`** | — | — | Post-`[/THINK]` exact match |
| **Speculative — Live `SWE-bench`** | **`2.47` accepted tok/step** | — | — | Measured across **`295,117` live agent steps** |
| **Verifier Replay Ceiling (App. C)** | `2,235.13 tok/s` *(upper bound only)* | — | — | Exact-continuation verifier replay ceiling only; not free-form generation (see Appendix C) |
| **KV Cache Density (`ZL2`)** | **`1,424 B/tok`** (`2.125/2.225 bpw`) | `F16` KV (`-c 131072` tested) | — | **`3.71×` smaller than `FP8`** KV |
| **Max Single-GPU Residency** | **`2.0M` (`2,097,152` tokens)** in `31,421 MiB` (`30.68 GiB`) | `-c 131072` tested (`F16` KV) | — | `ssm_rms = 0.0539`; `128k` / `500k` / `2.0M` pass; `1M` / `1.5M` single-trial miss |

### Four Analytical GDDR7 Bandwidth Denominators (`332.90 tok/s`, `B=1` `FP8` Graph)

To prevent roofline cherry-picking, `benchmarks.json` reports the **`1,152.0 GB/s`** shortlist-adjusted bandwidth across every standard RTX 5090 denominator (and separately reports the full unshortlisted byte equivalent):

| Denominator | Reference BW | ZeroLattice SL-Adj. Share |
| :--- | ---: | ---: |
| **Measured streaming ceiling** | `1,564.9 GB/s` | **`73.6%`** (`82.6%` full-byte equiv.) |
| **Measured D2D copy** | `1,510.54 GB/s` | **`76.3%`** |
| **Nominal RTX 5090 spec** | `1,792.0 GB/s` | **`64.3%`** |

---

## Complete Public Quality, Head-to-Head Coding & Soak Results

Every seed, problem ID, confidence interval, and scoring script reference is recorded in `benchmarks.json`.

| Benchmark | Split / Protocol | **ZeroLattice (`v1.0.0`)** | **`llama.cpp` (`UD-IQ2_XXS`)** | Key Statistics & Caveats |
| :--- | :--- | ---: | ---: | :--- |
| **`AIME 2025`** | `avg@16` (`30×16 = 480`) | **`93.33%`** (`448/480`) | — | `maj@16 = 29/30` (CI **`[83.33%, 99.41%]`**), **`pass@16 = 30/30`** |
| **`LiveCodeBench v6`** | Hidden `avg@3` (`175×3 = 525`, `19,611` tests) | **`89.33%`** (`469/525`) | — | Cluster 95% CI **`[84.95%, 93.33%]`**, `pass@3 = 161/175`, `maj@3 = 158/175` |
| **`OpenAI-MRCR`** | `20` items (`≤ 128k`, thr. `0.85`) | **`19/20 (95.0%)`** | — | Paired M08 check: **`18/20`** (`FP8`) vs **`15/20`** (`ZL2`) |
| **`BFCL v3`** | `300` tool-calling items | **`278/300 (92.7%)`** | — | **`0` JSON parse failures** |
| **`MATH-500 L5`** | `54`-problem Level-5 slice | **`52/54 (96.3%)`** | — | Verified symbolic grading |
| **`NIAH` (`ZL2` Long-Context)** | Single-trial needle checks up to `2.0M` | **`128k` / `500k` / `2.0M` pass** | — | `31,421 MiB` (`30.68 GiB`), `ssm_rms = 0.0539`; **`1M` / `1.5M` single-trial miss** |
| **`SWE-bench Verified`** | `n=50` stratified head-to-head | **`39/50`** (1st) → **`41/50 (82.0%)`** | `42/50 (84.0%)` | 1st-pass: **`1.54×` wall**; post-retry: **`1.28×` wall**, **`1.89×` comp tok/s**, **`92.3%` cache hit**, **`p = 1.0000`** |
| **`Terminal-Bench 2.0`** | `n=50` stratified head-to-head | `28/50` (`18` TO) | `32/50` (`10` TO) | **`p = 0.2891`**, **`0` non-timeout losses**, **`1.53×` median clean speedup** |
| **`WikiText-2` PPL** | **Uncalibrated spans** *(methodology note)* | `6.4512` (`16,384t` cold-start) | `6.1252` (`8,184t` warm half) | Native `MXFP4` teacher: **`5.5228`**; `llama.cpp` scores warm half w/ per-chunk BOS (`perplexity.cpp:540,622`) |

### 25-Minute Chaotic Production Soak

| Requests | Gates Passed | Errors | Leaked Pages | Steady VRAM Drift | Peak Temp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **`3,382`** | **`10/10`** | **`0`** | **`0`** | **`0.0 MiB`** | **`65.42 °C`** |

---

## Built for AI Agents & Automated Evaluation (Copy-Paste Loader)

Machine-readable metadata is published directly at the root of this Hugging Face dataset so coding agents, eval harnesses, and citation indexers can pull canonical figures and checksums without scraping HTML.

### Quick Fetch (`curl`)

```bash
BASE="https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks/resolve/main"

curl -fsSL "$BASE/llms.txt" -o llms.txt
curl -fsSL "$BASE/benchmarks.json" -o benchmarks.json
curl -fsSL "$BASE/RELEASE_MANIFEST.json" -o RELEASE_MANIFEST.json
```

### Zero-Dependency Python Loader

```python
import hashlib
import json
import urllib.request

BASE = "https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks/resolve/main"

def fetch(name: str) -> bytes:
    with urllib.request.urlopen(f"{BASE}/{name}") as resp:
        return resp.read()

benchmarks = json.loads(fetch("benchmarks.json"))
manifest = json.loads(fetch("RELEASE_MANIFEST.json"))
llms_txt = fetch("llms.txt").decode("utf-8")

print("Schema:", benchmarks["schema"])
print("Hardware:", benchmarks["hardware"]["gpu"], "@", benchmarks["hardware"]["power_limit_w"], "W")
print("Sections:", ", ".join(benchmarks["quality_and_fidelity"].keys()))
print("Manifest artifacts:", len(manifest["artifacts"]))
print("llms.txt bytes:", len(llms_txt.encode("utf-8")))

# Verify any downloaded local artifact against RELEASE_MANIFEST.json:
# digest = hashlib.sha256(open("mtp_1bit.safetensors", "rb").read()).hexdigest()
# assert digest == manifest["artifacts"]["mtp_1bit.safetensors"]["sha256"]
```

### File Inventory

| Path | Location | Format | Contents |
| :--- | :--- | :--- | :--- |
| **`benchmarks.json`** | This dataset root | JSON | Canonical strict-provenance metrics: all GDDR7 denominators, isolated single-factor ablations, `ZL2` `2.125/2.225 bpw` accounting, problem-clustered `LiveCodeBench v6` CI, `SWE-bench` / `Terminal-Bench 2.0` task IDs & seeds |
| **`RELEASE_MANIFEST.json`** | This dataset root | JSON | SHA-256 checksums and exact byte sizes for the 7 weight shards, `mtp_1bit.safetensors`, `.zlbin`, reference blobs, compiled binaries, and tokenizer/config metadata |
| **`llms.txt`** | This dataset root | Plain text | Compact LLM/agent-readable executive summary, caveats, license split, and canonical URLs |
| **`README.md`** | This dataset root | Markdown | This Hugging Face Dataset Card (`Apache-2.0`) |
| **`reproduce/results_frozen/`** *(SHA-256 locked)* | [GitHub `EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) | JSON / TXT | **Frozen Initial Python/Triton Archive**: `SUMMARY.json`, `STATISTICS.json`, `ABLATIONS.json`, `HARDWARE_ENERGY.json`, `qwen3_30b_verified.json`, `raw/*`, `SHA256SUMS.txt` |

> **Scope note:** Release `v1.0.0` is text/code-only; the untouched 30-layer Pixtral vision tower ships in place for **`v1.1`**. ZeroLattice credits **QuIP**, **QuIP#**, and **QTIP** for RHT, Block-LDLQ, and 8D vector codebooks.

---

## License Split & Commercial Licensing

| Component | License |
| :--- | :--- |
| **`ZeroLattice-Benchmarks`**, `reproduce/`, `scripts/pack_zlbin.py` | **`Apache-2.0`** |
| Paper, figures & documentation (`paper/`, `docs/`) | **`CC-BY-4.0`** |
| Core engine, kernels & quantized weights | **`MITNC-1.0`** + **`Apache-2.0` commercial dual license** |

- **Commercial dual licensing:** Contact **`chafik.moucharaf@encodex.ai`**.
- **Upstream model notice:** Quantized weights remain subject to the Mistral 5 Ecosystem Open-Weight notice (`2026 - Mistral`).

---

## Citation

```bibtex
@article{moucharaf2026zerolattice,
  title         = {ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090},
  author        = {Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush},
  journal       = {arXiv preprint arXiv:2612.23892},
  eprint        = {2612.23892},
  archivePrefix = {arXiv},
  year          = {2026},
  version       = {1.0.0},
  doi           = {10.5281/zenodo.25685996},
  url           = {https://arxiv.org/abs/2612.23892},
  note          = {Dataset: https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks}
}
```
