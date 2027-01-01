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

# ZeroLattice Benchmarks (`Apache-2.0`)

Machine-readable benchmark telemetry, SHA-256 checksums, and evaluation logs for **ZeroLattice `v1.0.0`** — running `2.18 bpw` (`2.1773 bpw`) quantized `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`58.10 GB → 26.79 GiB` pure `.safetensors` / `27.44 GiB` runtime VRAM, `0%` CPU offload) on `1×` factory-stock `420.00 W` NVIDIA GeForce RTX 5090 (`32 GB` GDDR7).
Every JSON, manifest, and benchmark record in this dataset is licensed under plain **`Apache-2.0`** so auditors and evaluation pipelines can inspect every seed, task ID, confidence interval, and long-context trace directly.

[**Flagship `2.18 bpw` Weights**](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) · [**Qwen3 Recipes**](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice) · [**GitHub Engine (`v1.0.0`)**](https://github.com/EncodexLabs/ZeroLattice) · [**Blackwell Kernels (`0.28 s`)**](https://github.com/EncodexLabs/zerolattice_test_kernels) · [**arXiv:2612.47041**](https://arxiv.org/abs/2612.47041) · [**14-Page PDF**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [**Live Demo MP4**](https://encodex.ai/media/zerolattice-5090-demo.mp4) · [**Zenodo DOI**](https://doi.org/10.5281/zenodo.25685994)

---

## Schema & Verification

`benchmarks.json` (`schema: "zerolattice.benchmarks.v2"`) is the canonical source feeding all paper tables, figures, and websites:

| Top-Level Key | Contents |
| :--- | :--- |
| `hardware` | RTX 5090 (`sm_120a`), `nvidia-open 620.70.10`, `CUDA 13.5.79`, factory-stock `420.00 W` (`mem=13,801 MHz`, `NO -lmc`) |
| `model` | `95.2B` total / `6.7B` active, `2.1773 bpw`, `26.79 GiB` SafeTensors (`7` shards, `0` pickles), `27.44 GiB` runtime (`26.52 + 0.422 + 0.495`) |
| `headline_stock_420w` | Raw `B=1` / `B=4` / `B=8` / `100k` swarm, prefill `2k`/`32k`, speculative decode, 4 GDDR7 BW denominators, `llama.cpp` `8899c49` baseline |
| `quality_and_fidelity` | `aime25_avg16_stock_420w`, `lcb_v6_private_stock_420w`, `swebench_verified_50_head_to_head`, `terminal_bench_2_0_head_to_head`, `mrcr_full_stock_420w`, `niah_full_window_stock_420w`, `dual_profile_kv_comparison`, `wikitext2_16384t_full_vocab`, `exact_zero_causal_ablation_footnote`, `qwen3_30b_cross_arch` |
| `workstation_coprocessor` | `28 GiB` HugeTLB (`19.72` FP8 / `14.67` ZL2 GB/s), `io_uring O_DIRECT` NVMe (`114.28 ms` cold `500k`) |
| `soak_25min` | `3,382` requests, `10/10` hard gates, `0` errors, `0` leaked pages, `0.0 MiB` steady VRAM drift, peak `65.42 °C` |
| `appendix_b_daily_tuned_420w` | Non-headline daily `420 W` tuned profile (`1,669.55 GB/s`, `10/10` live SHA-256 == stock) isolated from headlines |

```bash
# 1. Download canonical JSONs and llms.txt
BASE="https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks/resolve/main"
curl -fsSL "$BASE/benchmarks.json" -o benchmarks.json
curl -fsSL "$BASE/RELEASE_MANIFEST.json" -o RELEASE_MANIFEST.json
curl -fsSL "$BASE/llms.txt" -o llms.txt

# 2. Verify schema, long-context records, and tracked manifest entries (Python stdlib only)
python3 - <<'PY'
import json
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

## Speed (Factory-Stock `420.00 W`)

Baseline: `llama.cpp` (`8899c49`, `UD-IQ2_XXS`, `2.0625 bpw`, `24.90 GiB` GPU-resident, `27,705 MiB` @ `128k` `F16` KV, `0%` CPU offload).

| Workload | ZeroLattice (`2.18 bpw`) | `llama.cpp` (`UD-IQ2_XXS`) | Notes |
| :--- | ---: | ---: | :--- |
| **Runtime GPU VRAM** | **`27.44 GiB`** | `24.90 GiB` | `26.79 GiB` (`7` shards) on disk; native `MXFP4` `58.10 GB` (`3.28 tok/s` offload); `FP8 <= 128k`: `28.11 GiB` |
| **Raw `B=1` Decode (`FP8` Graph)** | **`332.9 tok/s`** | `203.0 tok/s` | `1.64×` (`320.43` engine, best `335.68`; `1,152.0 GB/s` shortlist-adj = `73.6%` of `1,564.9` ceiling / `76.3%` D2D copy / `64.3%` nominal; `llama.cpp` `202.98 ± 5.42`) |
| **Prefill (`2k` tokens)** | **`10,069.7 tok/s`** | `4,952.9 tok/s` | `2.03×` speedup (bitwise deterministic) |
| **Prefill (`32k` `FP8` KV)** | **`8,669.2 tok/s`** | `4,525.0 tok/s` | `1.92×` speedup (`32k ZL2`: `8,441.7 tok/s`) |
| **Concurrent `B=4` (`16k` ctx)** | **`882.0 tok/s`** | — | Aggregate throughput (`882.01 tok/s`) |
| **Concurrent `B=8` (`FP8` Graph)** | **`1,745.6 tok/s`** | — | Aggregate (`1,745.58 tok/s`); isolated 2-stream overlap `+15.2%` `B=1` / `+18.0%` `B=8` |
| **Shared-`100k` Swarm (`B=32`)** | **`965.7 tok/s`** | — | Live `c=1024` (`B=8`: `867.58`, `B=16`: `943.11`; GPU graph `B=8`: `1,512.05 tok/s`) |
| **Speculative (Open-Ended)** | **`504.6 tok/s`** | — | `0.495 GiB` `MTP-3` + suffix (`504.64`; hard C++ `DSpark` `350.74 tok/s`, `+11.9%`) |
| **Speculative (Code Edits)** | **`1,830.0 tok/s`** | — | Bit-exact post-`[/THINK]` prompt-local (`1,796.91` `ZL2`; `2.47` live SWE tok/step across `295,117` steps) |
| **25-Min Production Soak** | **`10 / 10` gates** | — | `3,382` requests, `0` errors, `0` leaked pages, `0.0 MiB` steady VRAM drift, peak `65.42 °C` |

*Appendix C separately records `2,235.13 tok/s` (`test_w3_w4.cpp`) as an exact-continuation verifier replay ceiling (upper bound only), not live editing or free-form decode throughput.*

---

## Accuracy & Agentic Coding (Factory-Stock `420.00 W`)

| Benchmark | Protocol | ZeroLattice (`2.18 bpw`) | `llama.cpp` (`UD-IQ2_XXS`) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **`AIME 2025`** | `avg@16` (`480` rollouts) | **`93.33%`** | — | `448/480` (95% CI `[90.74%, 95.24%]`), `maj@16 = 29/30`, `pass@16 = 30/30` |
| **`LiveCodeBench v6`** | Hidden `avg@3` (`19,611` tests) | **`89.33%`** | — | `469/525` (clustered 95% CI `[84.95%, 93.33%]`), `pass@3 = 161/175`, `maj@3 = 158/175` |
| **`SWE-bench Verified`** | `n=50` stratified | **`41 / 50 (82.0%)`** | `42 / 50 (84.0%)` | `39/50` 1st-pass (`step_limit=50`) → `2/2` truncated resolved at `step_limit=250`; `p = 1.0000`, `1.89×` completion tok/s |
| **`Terminal-Bench 2.0`** | `n=50` stratified | **`28 / 50 (56.0%)`** | `32 / 50 (64.0%)` | `18` vs `10` timeouts (`p = 0.2891`); `0` non-timeout wrong-answer losses; `1.53×` median speedup on `25` clean pairs |
| **`OpenAI-MRCR`** | `<= 128k` (thr. `0.85`) | **`19 / 20 (95.0%)`** | — | `284.31 tok/s` (`max_new=4096`); paired M08 (`max_new=768`): `18/20 FP8` vs `15/20 ZL2` |
| **`BFCL v3`** | `300` tool-call items | **`92.67%`** | — | `278/300`, `0` JSON parse failures, `10/10` live Tekken v15 tool round-trips |
| **`MATH-500 L5`** | `54`-problem Level-5 slice | **`96.30%`** | — | `52/54`, Hendrycks/SymPy symbolic grading |
| **`WikiText-2` PPL** | Uncalibrated spans | `6.4512` | `6.1252` | `16,384`-tok cold-start vs `llama.cpp` `8,184`-tok warm 2nd-half with per-chunk BOS; native `MXFP4` teacher `5.5228` |

---

## Long-Context Modes (128k FP8 vs. 2.0M ZL2)

Records from `benchmarks.json["quality_and_fidelity"]["niah_full_window_stock_420w"]` (`N=1` per window, factory-stock `420.00 W`). All five windows (`128k` → `2.0M`) finished with `0` OOMs, `0` leaked pages, and finite FP32 recurrent state (`ssm_rms 0.0539–0.0625`).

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

## License

| Component | License | Scope |
| :--- | :--- | :--- |
| **`ZeroLattice-Benchmarks`** (`benchmarks.json`, `RELEASE_MANIFEST.json`, `llms.txt`, `README.md`) | **`Apache-2.0`** | Canonical benchmark ledger, SHA-256 checksums, agent summary |
| `reproduce/`, `tests/`, `bench/`, `scripts/pack_zlbin.py` (GitHub) | **`Apache-2.0`** | Reproduction scripts, kernel tests, packer, frozen reference archive |
| Paper, figures & `docs/` (`paper/`, `docs/`) | **`CC-BY-4.0`** | 14-page technical paper, figures & engineering monographs |
| Core engine, kernels & quantized weights | **`MITNC-1.0`** + **`Apache-2.0` commercial dual** | Commercial dual licensing via **`chafik.moucharaf@encodex.ai`** (`COMMERCIAL_LICENSE.md`); upstream Mistral 5 (`2026 - Mistral`) and Qwen3 (`Apache-2.0`) notices apply |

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
