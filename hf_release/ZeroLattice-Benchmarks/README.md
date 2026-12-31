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
  - arxiv:2612.47041
---

![ZeroLattice — 95B on One RTX 5090 at 333 tok/s and 2M Context](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw/resolve/main/cover.png)

# ZeroLattice Benchmarks — Strict-Provenance Audit Ledger (`Apache-2.0`)

**Machine-readable telemetry, SHA-256 digests, and full NIAH forensics for ZeroLattice (`v1.0.0`) — running `2.18 bpw` (`2.1773 bpw`) QuIP#/QTIP 8D lattice vector-quantized `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`58.10 GB → 26.79 GiB` pure `.safetensors` / `27.44 GiB` packed runtime, `0%` CPU offload) on `1×` factory-stock `420.00 W` NVIDIA GeForce RTX 5090 (`sm_120a`, `32 GB` GDDR7).**

> **Plain `Apache-2.0` License:** Every JSON, manifest, and benchmark record in this dataset is licensed under plain **`Apache-2.0`** so independent auditors and automated eval pipelines can inspect every seed, task ID, CI, GDDR7 denominator, and failure mode without friction.

[**Flagship `2.18 bpw` Weights**](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) · [**Qwen3 Recipes**](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice) · [**GitHub Engine (`v1.0.0`)**](https://github.com/EncodexLabs/ZeroLattice) · [**Blackwell Kernels (`0.28 s`)**](https://github.com/EncodexLabs/zerolattice_test_kernels) · [**arXiv:2612.47041**](https://arxiv.org/abs/2612.47041) · [**14-Page PDF**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [**Live Demo MP4**](https://encodex.ai/media/zerolattice-5090-demo.mp4) · [**Zenodo DOI**](https://doi.org/10.5281/zenodo.25685994)

---

## `benchmarks.json` Schema & Verification Commands

`benchmarks.json` (`schema: "zerolattice.benchmarks.v2"`) is the single machine-readable source of truth feeding all paper tables, figures, and websites:

| Top-Level Key | What You Can Audit Inside |
| :--- | :--- |
| `hardware` | RTX 5090 (`sm_120a`), `nvidia-open 620.70.10`, `CUDA 13.5.79`, factory-stock `420.00 W` (`mem=13,801 MHz`, `NO -lmc`) |
| `model` | `95.2B` total / `6.7B` active, `2.1773 bpw`, `26.79 GiB` SafeTensors (`7` shards, `0` pickles), `27.44 GiB` runtime (`26.52 + 0.422 + 0.495`) |
| `headline_stock_420w` | Raw `B=1` / `B=4` / `B=8` / `100k` swarm, prefill `2k`/`32k`, speculative decode, 4 GDDR7 BW denominators, `llama.cpp` `8899c49` baseline |
| `quality_and_fidelity` | `aime25_avg16_stock_420w`, `lcb_v6_private_stock_420w`, `swebench_verified_50_head_to_head`, `terminal_bench_2_0_head_to_head`, `mrcr_full_stock_420w`, `niah_full_window_stock_420w`, `dual_profile_kv_comparison`, `wikitext2_16384t_full_vocab`, `exact_zero_causal_ablation_footnote`, `qwen3_30b_cross_arch` |
| `workstation_coprocessor` | `28 GiB` HugeTLB (`19.72` FP8 / `14.67` ZL2 GB/s), `io_uring O_DIRECT` NVMe (`114.28 ms` cold `500k`) |
| `soak_25min` | `3,382` requests, `10/10` hard gates, `0` errors, `0` leaked pages, `0.0 MiB` steady VRAM drift, peak `65.42 °C` |
| `appendix_b_daily_tuned_420w` | Non-headline daily `420 W` tuned profile (`1,669.55 GB/s`, `10/10` live SHA-256 == stock) isolated from headlines |

```bash
# 1. Fetch canonical JSONs + llms.txt directly
BASE="https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks/resolve/main"
curl -fsSL "$BASE/benchmarks.json" -o benchmarks.json
curl -fsSL "$BASE/RELEASE_MANIFEST.json" -o RELEASE_MANIFEST.json
curl -fsSL "$BASE/llms.txt" -o llms.txt

# 2. Verify schema, NIAH records, and local artifact SHA-256 in Python (zero extra deps)
python3 - <<'PY'
import hashlib, json
bm = json.load(open("benchmarks.json"))
mf = json.load(open("RELEASE_MANIFEST.json"))
assert bm["schema"] == "zerolattice.benchmarks.v2"
print("Hardware:", bm["hardware"]["gpu"], "@", bm["hardware"]["power_limit_w"], "W")
niah = bm["quality_and_fidelity"]["niah_full_window_stock_420w"]
for w in ("128k", "500k", "1m", "1_5m", "2_0m"):
    r = niah[w]
    print(f"  {w:4s}  pass={str(r['passed']):5s}  pp={r['pp_tok_s']:6.1f}  dec={r['dec_tok_s']:6.2f}  gen={r['gen_toks']:4d}  vram={r['peak_vram_mib']:.0f} MiB  leak={not r['zero_page_leak']}")
print("Manifest artifacts tracked:", len(mf.get("artifacts", {})))
PY
```

---

## Throughput & Systems Summary (Factory-Stock `420.00 W`)

Baseline: `llama.cpp` (`8899c49`, `UD-IQ2_XXS`, `2.0625 bpw`, `24.90 GiB` GPU-resident, `27,705 MiB` @ `128k F16 KV`, `0%` CPU offload).

| Metric | **ZeroLattice (`2.18 bpw`, `0%` Offload)** | **`llama.cpp` (`UD-IQ2_XXS`)** | Notes / Denominators |
| :--- | ---: | ---: | :--- |
| **Footprint / Runtime VRAM** | **`26.79 GiB`** (`7` shards) / **`27.44 GiB`** runtime | `24.90 GiB` (`27.71 GiB` @ `128k`) | Native `MXFP4`: `58.10 GB` (`3.28 tok/s` offload); `FP8 <= 128k`: `28.11 GiB` |
| **Raw `B=1` Decode (`FP8`)** | **`320.43`** engine / **`332.90`** graph *(best `335.68`)* | `202.98 ± 5.42 tok/s` | **`1.64×`** graph; `1,152.0 GB/s` SL-adj = **`73.6%`** of `1,564.9` ceiling / **`76.3%`** of `1,510.54` D2D copy / **`64.3%`** of `1,792` nominal (`82.6%` full-byte equiv.) |
| **Prefill (`2k` / `32k FP8` / `32k ZL2`)** | **`10,069.7`** / **`8,669.2`** / **`8,441.7 tok/s`** | `4,952.9` / `4,525.0` / — | **`2.03×`** (`2k`) / **`1.92×`** (`32k FP8`); `det_max_abs = 0.0` |
| **Concurrent `B=4 @ 16k` / `B=8` Graph** | **`882.01`** / **`1,745.58 agg tok/s`** | — | Isolated 2-stream overlap: `+15.2%` `B=1` / `+18.0%` `B=8` (`max_abs = 0.0`) |
| **Live `100k` Swarm (`B=8`/`16`/`32`, `c=1024`)** | **`867.58`** / **`943.11`** / **`965.66 agg`** | — | GPU graph `B=8`: **`1,512.05 agg tok/s`** |
| **Speculative (`0.495 GiB` `MTP-3`)** | **`504.64`** novel / **`350.74`** C++ / **`1,830.00`** edit | — | Hard C++ `DSpark` `+11.9%`; edit `eq=1` post-`[/THINK]` (`1,796.91` `ZL2`); **`2.47`** SWE accepted tok/step (`295,117` steps)\* |
| **25-Min Chaotic Soak** | **`10/10` gates (`3,382` reqs)** | — | `0` errors, `0` leaked pages, `0.0 MiB` steady VRAM drift, peak `65.42 °C` |

\*Appendix C separately logs `2,235.13 tok/s` (`test_w3_w4.cpp`) as an exact-continuation **verifier replay ceiling** (upper bound only), never free-form generation or live editing throughput.

---

## Quality & Agentic Benchmarks (Stock `420.00 W`)

| Benchmark | Split / Protocol | **ZeroLattice (`2.18 bpw`)** | **`llama.cpp` (`UD-IQ2_XXS`)** | Key Stats & Caveats |
| :--- | :--- | ---: | ---: | :--- |
| **`AIME 2025`** | `avg@16` (`480` rollouts) | **`93.33%`** (`448/480`) | — | Rollout 95% CI `[90.74%, 95.24%]`; `maj@16 = 29/30` `[83.33%, 99.41%]`; `pass@16 = 30/30` |
| **`LiveCodeBench v6`** | Hidden `avg@3` (`19,611` tests) | **`89.33%`** (`469/525`) | — | Clustered 95% CI `[84.95%, 93.33%]`; `pass@3 = 161/175`, `maj@3 = 158/175` |
| **`SWE-bench Verified`** | `n=50` stratified | **`41/50 (82.0%)`** | `42/50 (84.0%)` | `39/50` @ initial `step_limit=50` override → `2/2` truncated resolved @ official `step_limit=250`; `p = 1.0000`, `1.89×` comp tok/s, `1.54×` / `1.28×` gen wall |
| **`Terminal-Bench 2.0`** | `n=50` stratified | **`28/50`** (`18` TO) | `32/50` (`10` TO) | `p = 0.2891`; **`0` non-timeout wrong-answer losses** (`6/6` `llama`-only wins = ZL timeouts; `2/2` ZL-only clean wins); `1.53×` median speedup (`25` clean pairs) |
| **`OpenAI-MRCR`** | `<= 128k`, thr. `0.85` | **`19/20 (95.0%)`** | — | `284.31 tok/s` (`max_new=4096`); paired M08 (`max_new=768`): `18/20 FP8` vs `15/20 ZL2` |
| **`BFCL v3`** | `300` tool-call items | **`278/300 (92.67%)`** | — | `0` JSON parse fails, `10/10` live Tekken v15 tool round-trips |
| **`MATH-500 L5`** | `54`-problem Level-5 slice | **`52/54 (96.30%)`** | — | Hendrycks/SymPy symbolic grading |
| **`WikiText-2` PPL** | Uncalibrated spans | `6.4512` (`16,384t` cold) | `6.1252` (`8,184t` warm) | Native `MXFP4` teacher `5.5228`; `llama.cpp` scores warm 2nd-half w/ per-chunk BOS (`perplexity.cpp:540,622`) |

---

## Complete `ZL2` NIAH Forensic Table (`128k` – `2.0M` + `3×500k`)

Exact records from `benchmarks.json["quality_and_fidelity"]["niah_full_window_stock_420w"]` (`chunk=2048` post-hotfix `53a841b`, `N=1` per window, factory-stock `420.00 W`):

| Window | Tokens | `Draft+SL` | Prefill (`tok/s`) | Decode (`tok/s`) | Gen Toks | `ssm_rms` | Peak VRAM | Leaks | Outcome / Forensic Note |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`128k`** | `131,072` | `On` | `7,633.5` | `47.97` | `67` | `0.0618` | `29,893 MiB` | `0` | **PASS** verbatim (`FINAL_ANSWER: ZLAT-V2-128K-5504`) |
| **`500k`** | `500,000` | `On` | `7,071.6` | `41.88` | `69` | `0.0586` | `30,417 MiB` | `0` | **PASS** verbatim (`FINAL_ANSWER: ZLAT-V2-500K-3819`) |
| **`1.0M`** | `1,048,576` | `Off` | `6,579.1` | `256.53` | `1024` | `0.0625` | `30,001 MiB` | `0` | **MISS** @ `chunk=2048` (`[THINK]` hit `gen_toks=1024` after locating `[log_1m=004838]`); **PASS** verbatim @ `chunk=1024` (`105` tok, `29,743 MiB`, `OMEGA-M08-1M-6429`) |
| **`1.5M`** | `1,572,864` | `Off` | `6,132.4` | `250.71` | `191` | `0.0557` | `30,715 MiB` | `0` | **MISS** (`1.5×`-OOD beyond `1.0M` trained limit; needle page missed quantized top-512 `ZL2` coarse screen at `N=1`) |
| **`2.0M`** | `2,097,152` | `Off` | `5,756.0` | `244.22` | `155` | `0.0539` | **`31,421 MiB`** (`30.68 GiB`) | `0` | **PASS** verbatim (`FINAL_ANSWER: HYPER-2M-ZL2-9042`; `2.0×`-OOD needle page survived top-512 screen; `~364 s` prefill) |
| **`3×500k`** | `1,500,000` (`3` needles) | `Off` | — | `275.4–279.0` | — | finite | `31,565.3` / `30,509 MiB` | `0` | `1/3` unpartitioned (`chunk=2048`); **`3/3` partitioned** (`chunk=1024`, `reserved_pages=7900`) |

### Four Forensic Root Causes (For Dataset Auditors)

1. **`5/5` Residency & Finite Recurrent State:** Every window from `128k` to `2.0M` completed with `0` OOMs, `zero_page_leak=true`, and finite FP32 GDP recurrent state (`ssm_rms 0.0539–0.0625`), peaking at `31,421 MiB` (`30.68 GiB`) at `2,097,152` tokens (`2.78125 GiB` archived `ZL2` KV at `1,424 B/tok`, `3.71×` smaller than `FP8`).
2. **`1.0M` Miss = `[THINK]` Cap Truncation at `gen_toks=1024`:** `output_preview` records the model locating the exact needle line (`[log_1m=004838] repo=infra svc=auth shard=01 status=ok CRITICAL_AUDIT_KEY=...`), entering a `[THINK]` verification loop over the ~2.2-bit `ZL2` value, and exhausting `gen_toks=1024` before closing `[/THINK]`. Earlier `chunk=1024` verification passed `1.0M` verbatim in `105` tokens (`OMEGA-M08-1M-6429`, `29,743 MiB`) and partitioned `3×500k` passed `3/3`.
3. **`1.5M` Miss vs `2.0M` Pass = `OOD` + `top-512` `ZL2` Coarse Screen at `N=1`:** Mistral 5 Nano is trained to `1.0M` (`1,048,576`) tokens (`1.5M = 1.5×`-OOD, `2.0M = 2.0×`-OOD). DSA coarse screening over ~2.2-bit `ZL2` KV keeps only `512` pages (`32,768` tokens = `2.08%` of `1.5M`, `1.56%` of `2.0M`) per step. With `N=1` trial per window, `1.5M`'s needle page fell below the top-512 cutoff (`7f3a9c2e-...`), while `2.0M`'s needle page survived screening (`HYPER-2M-ZL2-9042`).
4. **`47.97`/`41.88` → `256.53`/`244.22 tok/s` Decode Jump = `Draft+SL` `On` vs `Off`:** `128k` and `500k` ran with `Draft+SL` (`0.917 GiB`) **On**, folding a one-time ~`1.5 s` CUDA Graph recapture into short `67–69`-token timers (`47.97` / `41.88 tok/s`). `1.0M–2.0M` turned `Draft+SL` **Off** to reclaim ~`0.92 GiB` VRAM for KV pages, measuring steady non-speculative decode (`244.22–256.53 tok/s`).

> **Honest Interpretation:** `2.0M` proves single-GPU VRAM residency and numerical stability on a 32 GB card — **not** dependable multi-needle recall past `1.0M`. Use **default lossless `FP8` KV (`<= 128k`, `28.11 GiB`)** for reliable retrieval; multi-needle RULER sweeps with stage-by-stage survival logging are planned next work.

---

## File Inventory & License Split

| File / Component | License | Role |
| :--- | :--- | :--- |
| **`ZeroLattice-Benchmarks`** (`benchmarks.json`, `RELEASE_MANIFEST.json`, `llms.txt`, `README.md`) | **`Apache-2.0`** | Canonical audit ledger, SHA-256 checksums, agent summary |
| `reproduce/`, `tests/`, `bench/`, `scripts/pack_zlbin.py` (GitHub) | **`Apache-2.0`** | Reproduction scripts, kernel tests, packer, frozen Python/Triton archive (`reproduce/results_frozen/`) |
| Paper, figures & `docs/` (`paper/`, `docs/`) | **`CC-BY-4.0`** | 14-page technical paper, figures & 6-monograph engineering docs |
| Core engine, kernels & quantized weights | **`MITNC-1.0`** + **`Apache-2.0` commercial dual** | Commercial dual licensing via **`chafik.moucharaf@encodex.ai`** (`COMMERCIAL_LICENSE.md`); upstream Mistral 5 (`2026 - Mistral`) / Qwen3 (`Apache-2.0`) notices apply |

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
  url           = {https://arxiv.org/abs/2612.47041},
  note          = {Dataset: https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks}
}
```
