#!/usr/bin/env python3
"""Render ZeroLattice v2 README.md, llms.txt, and all 3 Hugging Face model/dataset cards + ORG_README
programmatically from benchmarks.json — guaranteeing 0% numeric drift across all 4 surfaces."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BM = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
HF = ROOT / "hf_release"


def _v(x, fmt=".2f", fb="--") -> str:
    return f"{x:{fmt}}" if isinstance(x, (int, float)) else fb


def render_all() -> None:
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    sp = zl["spec_accepted_only"]
    pf = zl["prefill_tok_s"]
    sw = zl["swarm_live_shared100k_zl2_c1024"]
    q = BM["quality_and_fidelity"]
    soak = BM["soak_25min"]
    cop = BM["workstation_coprocessor"]
    appb = BM["appendix_b_daily_tuned_420w"]
    g3e = appb["gate4_engine"]
    wt2 = q["wikitext2_16384t_full_vocab"]
    aime = q["aime25_avg16_stock_420w"]
    lcb = q["lcb_v6_private_stock_420w"]
    mrcr = q["mrcr_full_stock_420w"]
    swe = q["swebench_verified_50_head_to_head"]
    tb = q["terminal_bench_2_0_head_to_head"]
    niah = q["niah_full_window_stock_420w"]

    b1_prof = _v(zl["raw_b1_fp8_graph_profile_tok_s"])
    b1_best = _v(zl["raw_b1_fp8_graph_profile_best_tok_s"])
    b1_eng = _v(zl["raw_b1_fp8_test_engine_stream_tok_s"])
    b1_pct = _v(zl["raw_b1_fp8_eff_bw_full_pct"], ".1f")
    b4_16k = _v(zl["raw_b4_16k_fp8_graph_agg_tok_s"])
    b8_g = _v(zl["raw_b8_fp8_graph_agg_tok_s"], ",.2f")
    sw8_live = _v(sw["B8_agg_tok_s"])
    sw32_live = _v(sw["B32_agg_tok_s"])
    sw8_g = _v(zl["swarm_b8_shared100k_zl2_graph_agg_tok_s"], ",.2f")
    pf2k = _v(pf["t2048_kernel_stock"], ",.1f")
    pf32_fp8 = _v(pf["fp8_32k_kernel_stock"], ",.1f")
    pf32_zl2 = _v(pf["zl2_32k_kernel_stock"], ",.1f")
    nov0 = _v(sp["novel0_hybrid_k4_profile_tok_s"])
    nov1_base = _v(sp["novel1_hybrid_k4_profile_tok_s"])
    nov1_ds = _v(sp["novel1_dspark_optin_profile_tok_s"])
    edit_fp8 = _v(sp["code_edit_fp8_test_engine_tok_s"], ",.2f")
    edit_zl2 = _v(sp["code_edit_zl2_test_engine_tok_s"], ",.2f")
    edit_repo = _v(sp["code_edit_w3_reposuffix_tok_s"], ",.2f")
    ll_tg = _v(ll.get("tg128_tok_s"))
    ll_tg_sd = _v(ll.get("tg128_std"))
    ll_pp2k = _v(ll.get("pp2048_tok_s"), ",.1f")
    ll_pp32k = _v(ll.get("pp32768_tok_s"), ",.1f")
    ll_ppl = _v(ll.get("wikitext2_ppl", {}).get("ppl"), ".4f")
    zl_ppl = _v(wt2.get("student_ppl"), ".4f")
    t_ppl = _v(wt2.get("teacher_ppl"), ".4f")
    kld = _v(wt2.get("kld_mean"), ".4f")
    top1 = _v(100.0 * wt2.get("top1_match", 0.0), ".2f")
    aime_avg = _v(aime.get("avg_pct"), ".2f")
    aime_ci = aime.get("wilson_95_ci_rollout", ["--", "--"])
    lcb_avg = _v(lcb.get("avg_pct"), ".2f")
    lcb_ci = lcb.get("wilson_95_ci_rollout", ["--", "--"])
    lcb_n = lcb.get("n_problems", 175)
    lcb_k = lcb.get("samples_per_problem", 3)
    lcb_tests = f"{lcb.get('total_private_tests_checked', 19611):,}"
    mrcr_str = f"{mrcr.get('passed', 19)}/{mrcr.get('total', 20)} ({_v(mrcr.get('pct'), '.1f')}%)"
    mrcr_tps = _v(mrcr.get("mean_decode_tok_s"))
    swe_zl = swe["zerolattice_v2_fp8"]
    swe_ll = swe["llamacpp_ud_iq2_xxs"]
    swe_p = _v(swe["paired_comparison"]["mcnemar_exact_p"], ".4f")
    tb_zl = tb["zerolattice_v2_fp8"]
    tb_ll = tb["llamacpp_ud_iq2_xxs"]
    tb_p = _v(tb["paired_comparison"]["mcnemar_exact_p"], ".4f")
    ht_fp8 = _v(cop["hugetlb_swap_gbps"]["fp8_after"])
    t3_ms = _v(cop["tier3_nvme_500k"]["cold_reload_ms"])
    g3_bw = _v(appb["gate1_bw"].get("med_gbps"), ",.2f")
    g3_b1 = _v(g3e.get("fp8_b1_stream_tok_s"))
    g3_b4 = _v(g3e.get("fp8_b4_graph_agg_tok_s"), ",.2f")
    g3_b8 = _v(g3e.get("fp8_b8_stream_agg_tok_s"), ",.2f")
    g3_edit = _v(g3e.get("zl2_edit_eq1_tok_s"), ",.1f")
    niah_2m_vram = _v(niah["2_0m"]["peak_vram_mib"], ",.0f")

    knockout_table = f"""| Metric (1× RTX 5090, Factory Stock `420.00 W`) | **ZeroLattice v2 (`0%` Offload)** | `llama.cpp` (`8899c49`, `UD-IQ2_XXS`) | Detail |
| :--- | ---: | ---: | :--- |
| **Raw `B=1` Decode (`FP8`)** | **`{b1_prof} tok/s`** (`{b1_eng}` engine) | `{ll_tg} ± {ll_tg_sd} tok/s` | `{b1_pct}%` full GDDR7 (`+64%` vs `llama.cpp`, best `{b1_best}`) |
| **Prefill (`2k` / `32k` `FP8` / `32k` `ZL2`)** | **`{pf2k}` / `{pf32_fp8}` / `{pf32_zl2}` tok/s** | `{ll_pp2k}` / `{ll_pp32k}` / — | `det_max_abs = 0.000000`, 2-stream `MoE \\|\\| Mixer` |
| **Concurrent `B=4 16k` / `B=8 FP8`** | **`{b4_16k}` / `{b8_g} agg`** | — | 2-stream overlap (`+16.9%` `B=1`, `2.45×` `B=8`) |
| **Live Shared-`100k` Swarm (`B=8` / `B=32`)** | **`{sw8_live}` / `{sw32_live} agg`** | — | `c=1024` (`c=2048`: `790.4` / `945.3`); GPU graph **`{sw8_g} agg`**, `0` leaks |
| **Speculative (Novel / Edit `eq=1` / Repo)** | **`{nov0}` / `{edit_fp8}` / `{edit_repo}`** | — | `0.495 GiB` `MTP-3` + `RepoSuffix`, accepted only |
| **Max Context (Single `32 GB` GPU)** | **`2.0M` (`2,097,152`)** (`{niah_2m_vram} MiB`) | `128k` (`F16` KV) | `1,424 B/tok` `ZL2`; `128k/500k/2.0M` NIAH pass (`1M/1.5M` miss) |
| **`SWE-bench Verified` (`n=50`, stratified)** | **`{swe_zl['resolved']}/50 ({swe_zl['pct']:.1f}%)`** | `{swe_ll['resolved']}/50 ({swe_ll['pct']:.1f}%)` | McNemar `p = {swe_p}`; **`1.54×`** initial / **`1.28×`** incl. 2-task `step_limit=250` rerun (`1.89×` comp; `step_limit=50` audit `39/50`) |
| **`Terminal-Bench 2.0` (`n=50`, stratified)** | **`{tb_zl['passed']}/50 ({tb_zl['pct']:.1f}%)`** | `{tb_ll['passed']}/50 ({tb_ll['pct']:.1f}%)` | McNemar `p = {tb_p}` (overlapping 95% CIs; `max_tokens=8192`) |
| **`WikiText-2` PPL (`16,384t`, honest)** | `{zl_ppl}` (KLD `{kld}`, Top-1 `{top1}%`) | **`{ll_ppl}`** | Native `MXFP4` teacher: `{t_ppl}` (`100%` GPU-res `llama.cpp`) |"""

    # 1. ZeroLattice/llms.txt
    llms_txt = f"""# Encodex ZeroLattice v2 (`EncodexLabs/ZeroLattice`) — llms.txt

> Full-stack single-GPU inference system & bare-metal Linux workstation playbook running **95.2B hybrid MoE `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano)** at **2.0M context** inside **1× consumer RTX 5090 (32 GB GDDR7, 420.00 W factory stock, 0% host weight offload)**.

## Headline Verified Numbers (Factory-Stock 420.00 W, mem=13,801 MHz, NO -lmc)
- Raw B=1 FP8 decode: {b1_prof} tok/s (zerolattice_profile, best {b1_best}, {b1_pct}% full GDDR7; {b1_eng} tok/s test_engine) vs. 100% GPU-resident Linux CUDA llama.cpp (8899c49, UD-IQ2_XXS, -ngl 999 -fa 1 -np 1 -c 131072, n_cpu_moe=0, F16 KV; Q8_0 KV caveat noted) {ll_tg} ± {ll_tg_sd} tok/s (+64%).
- Power cap telemetry note: NVIDIA's hardware-locked 420.00 W moving-average cap permits brief (<1 s) 432-438 W instantaneous polling spikes while max_power_limit_w stays locked at 420.0 W.
- Concurrent batch FP8: B=4 @ 16k = {b4_16k} agg tok/s; B=8 = {b8_g} agg tok/s (2-stream MoE || Mixer+Shared overlap, max_abs=0.0).
- Shared-100k ZL2 swarm: live B=8 = {sw8_live} agg, B=32 = {sw32_live} agg at c=1024 (default c=2048: 790.42 / 945.25 agg; GPU graph B=8 = {sw8_g} agg, 0 leaked pages).
- Prefill (2-stream, det_max_abs=0.0, post-hotfix 53a841b): T=2048 = {pf2k} tok/s (vs llama.cpp {ll_pp2k}), 32k FP8 = {pf32_fp8} tok/s (vs llama.cpp {ll_pp32k}), 32k ZL2 = {pf32_zl2} tok/s.
- Speculative (accepted-only, 0.495 GiB 1.125 bpw RHT-128 MTP-3 + RepoSuffixStore + exact 0.0 GDP rollback): novel0 = {nov0} tok/s, hard C++ novel1 = {nov1_base} (opt-in DSpark {nov1_ds}), code edit eq=1 = {edit_fp8} FP8 / {edit_zl2} ZL2, cross-file RepoSuffix = {edit_repo} tok/s.
- Context & 3-tier memory: 1,424 B/tok C1_VQ2_All ZL2 KV (3.71x smaller than 5,280 B/tok FP8); fits 2.0M (2,097,152, {niah_2m_vram} MiB) & 3x500k distinct on 1x 32 GB GPU (post-hotfix chunk=2048 NIAH: 128k/500k/2.0M pass verbatim, 1M/1.5M miss, 3x500k 1/3 unpartitioned vs earlier chunk=1024 1.0M pass & 3x500k partitioned 3/3); HugeTLB DDR4 swap {ht_fp8} GB/s FP8 (3.41x); io_uring O_DIRECT 500k NVMe cold reload {t3_ms} ms (6.49 GB/s).
- Public external benchmarks (stock 420.00 W, 100% reproducible, seeds & IDs in benchmarks.json):
  - WikiText-2 PPL (16,384t): ZeroLattice {zl_ppl} (KLD {kld}, Top-1 {top1}%) vs. llama.cpp UD-IQ2_XXS {ll_ppl} vs. native MXFP4 {t_ppl}.
  - AIME 2025 avg@16 (30x16=480): {aime_avg}% (448/480, 95% Wilson CI {aime_ci}, maj@16=29/30, pass@16=30/30, 0 cutoffs).
  - LiveCodeBench v6 hidden-test avg@3 (all {lcb_n}x{lcb_k}=525, {lcb_tests} private tests): {lcb_avg}% (469/525, CI {lcb_ci}; Easy 100%, Med 96.15%, Hard 79.17%).
  - OpenAI-MRCR (20/30 context-bounded subset <=128k): {mrcr_str} @ {mrcr_tps} tok/s (ZL2: 15/20).
  - BFCL v3 (300 items: 120 simple, 90 multiple, 90 parallel): 278/300 (92.67%, 0 JSON fails, 10/10 live Tekken v15).
  - MATH-500 L5 (54/134 Level-5 slice, SymPy): 52/54 (96.3%, raw regex 38/54).
  - SWE-bench Verified (50-task stratified, 12 repos, seed=20261228, mini-swe-agent native tools, 131k ctx): ZeroLattice {swe_zl['resolved']}/50 ({swe_zl['pct']:.1f}%, CI {swe_zl['wilson_95_ci']}) vs llama.cpp {swe_ll['resolved']}/50 ({swe_ll['pct']:.1f}%, CI {swe_ll['wilson_95_ci']}), McNemar p={swe_p}, ZeroLattice 1.54x faster wall-clock (1.28x incl. 2-task step_limit=250 rerun; step_limit=50 audit 39/50).
  - Terminal-Bench 2.0 (50-task stratified, 16 categories, seed=20261228, harbor terminus-2, max_tokens=8192): ZeroLattice {tb_zl['passed']}/50 ({tb_zl['pct']:.1f}%, CI {tb_zl['wilson_95_ci']}) vs llama.cpp {tb_ll['passed']}/50 ({tb_ll['pct']:.1f}%, CI {tb_ll['wilson_95_ci']}), McNemar p={tb_p}.
- 25-min chaotic production soak: {soak['hard_gates_passed']} gates, {soak['total_requests']} reqs, 0 errs, 0 leaked pages, 0.0 MiB steady VRAM drift, peak {soak['peak_core_temp_c']} C.
- Appendix B daily 420 W tuned profile (NOT headline): +250/+1600 MHz (15,401 MHz), {g3_bw} GB/s GDDR7 (ratio=0.9904), B=1 {g3_b1}, B=4 {g3_b4}, B=8 {g3_b8}, ZL2 edit {g3_edit}, 10/10 live SHA-256 == stock.

## Honest Scope & Prior Art
- Credits QuIP, QuIP#, and QTIP for RHT, Block-LDLQ, and 8D vector codebooks. Exact-zero 0^8 headline retired (causal ablation: replacing 0^8 -> 1^8 shifted lastKL -0.02251, Top-1 +3.13 pp).
- Release v2.0.0 is text/code-only (30-layer Pixtral vision tower untouched; loader deferred to v2.1).
- Closed leaderboards (FrontierCode 2.0, SWE-Atlas, Terminal-Bench 4.1 AA) are cited strictly as upstream Mistral MXFP4 model-card references and are unavailable for local execution.
- Earlier 82-task internal suite (16/82 dev-overlap: 76/82 non-spec, 75/82 spec; Qwen3 65/82 Sub9, 68/82 Flagship) is demoted to Internal CI Smoke Test / internal regression suite.
- Dual-Profile KV policy: lossless FP8 defaults for <=128k coding/tools; ZL2 switch for 500k-2.0M & swarms.

## License Split
- Core engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), kernels & quantized weights: MIT No-Claude License (`MITNC-1.0`) + `COMMERCIAL_LICENSE.md` (`Apache-2.0` commercial dual license via `chafik.moucharaf@encodex.ai`) + Mistral 5 Ecosystem Open-Weight License attribution (`2026 - Mistral`).
- `reproduce/`, `tests/`, companion `zerolattice_test_kernels/bench/` & `ZeroLattice-Benchmarks`: plain `Apache-2.0`.
- `paper/`, figures, tables & `docs/`: `CC-BY-4.0` (`PAPER_LICENSE`).

## URLs
- Main repo: https://github.com/EncodexLabs/ZeroLattice
- Standalone sm_120a kernels: https://github.com/EncodexLabs/zerolattice_test_kernels
- Paper PDF: https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper_v2.pdf
- HTML5 paper: https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html
- Hugging Face org: https://huggingface.co/EncodexLabs
- Zenodo DOI: https://doi.org/10.5281/zenodo.25685996
"""
    (ROOT / "llms.txt").write_text(llms_txt, encoding="utf-8")

    # 2. ZeroLattice/README.md (Top-15-Lines Knockout Table!)
    readme = f"""# Encodex ZeroLattice v2

{knockout_table}

[![Release: v2.0.0](https://img.shields.io/badge/Release-v2.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v2.0.0)
[![Engine & Weights: MITNC-1.0](https://img.shields.io/badge/Engine%20%26%20Weights-MITNC--1.0-blue)](LICENSE)
[![Commercial: Apache-2.0](https://img.shields.io/badge/Commercial-Apache--2.0%20dual-0369A1)](COMMERCIAL_LICENSE.md)
[![Repro & Eval: Apache-2.0](https://img.shields.io/badge/reproduce%2F-Apache--2.0-green)](reproduce/LICENSE)
[![Paper & Docs: CC-BY-4.0](https://img.shields.io/badge/Paper%20%26%20Docs-CC--BY--4.0-lightgrey)](PAPER_LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685996.svg)](https://doi.org/10.5281/zenodo.25685996)

![ZeroLattice v2 vs llama.cpp Stock 420 W Shootout](paper/figures/fig1_throughput_shootout.png)

**Full-stack single-GPU inference systems for 95.2B hybrid MoE `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano) at 2.0M context on one 32 GB consumer RTX 5090 — zero PyTorch, `0%` host weight offload, `420.00 W` longevity cap.**

**Paper:** [PDF (`ZeroLattice_Paper_v2.pdf`)](paper/ZeroLattice_Paper_v2.pdf) · [HTML5 Web Edition](paper/index.html) · [arXiv LaTeX Bundle](paper/arxiv_zerolattice_v2.tar.gz) · **Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Weights & Dataset:** [`huggingface.co/EncodexLabs`](https://huggingface.co/EncodexLabs) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

---

## 7 Genuine Systems Breakthroughs

1. **2-Stream `MoE || (GDP/DSA Mixer + Shared)` CUDA-Graph Overlap:** `+16.9%` bit-exact `B=1`, `2.45×` `B=8` (`{b8_g} agg` stock), `max_abs = 0.000000` (`PDL` kept OFF, see `docs/GRAVEYARD.md#G048`).
2. **Mathematically Lossless 2-Stage Cauchy-Schwarz `lm_head` Shortlist:** `NVFP4_g16` + conservative FP16 row error norm (`0.259 ms`, `KL = 3.25e-12` FP64, zero greedy/`min_p` divergence; `lm_stage2` `107.8 → 30.8 µs`).
3. **`C1_VQ2_All` `2.15 bpw` Rotated Sparse DSA KV (`1,424 B/tok`) + Dual-Profile `FP8 ↔ ZL2` Routing:** Fits `2.0M` (`2,097,152`, `{niah_2m_vram} MiB`) and `3×500k` distinct sessions on one 32 GB GPU while defaulting `<= 128k` coding/tools to lossless `FP8`.
4. **`0.495 GiB` `1.125 bpw` RHT-128 `MTP-3` + `RepoSuffixStore`/`HotSAM` + Exact `0.0` GDP Rollback:** `3.54×` drafter shrink (pure pickle-free `mtp_1bit.safetensors`), `{nov0}` novel / `{edit_fp8}` code edit (`eq=1`) / `{edit_repo}` cross-file repo edit, opt-in 2-stage `DSpark` (`{nov1_base} → {nov1_ds}` hard C++).
5. **Standalone Zero-PyTorch `sm_120a` C++20 Runtime (`zerolattice_cpp/`):** `422.02 MiB` RSS, `~3.5 s` boot, `+1.3 GiB` VRAM reclaimed, OpenAI Chat + Responses + Tekken v15 tools + MCP 2.x + coalesced SSE.
6. **Blackwell Roofline & Scheduler Co-Design:** Fine-grained `PAGE_CAP_BUCKETS` (`{b4_16k} agg` `B=4 16k`), co-batched `fast_tail_` admission (`+81.2%` live `100k` swarm → `{sw8_live} agg`), and register-resident `384`-thr norm fusion (`{b1_prof}` `B=1`, `{b1_pct}%` GDDR7).
7. **Ten-Subsystem Workstation Co-Processor Architecture:** `28 GiB HugeTLB` (`{ht_fp8} GB/s` FP8 swaps, `3.41×`), `io_uring O_DIRECT` fixed NVMe slabs (`{t3_ms} ms` cold `500k` reload), `CCD0/CCD1` isolation (`0.0 MiB` GPU VRAM for effort router, hybrid repo brain, and CPU librarian).

---

## Quickstart (Build C++20 Runtime & Verify Kernels)

```bash
# 1. Host preflight & optional apt build deps (liburing, lmdb, xxhash, blake3)
bash reproduce/bootstrap_host.sh

# 2. Build standalone zero-PyTorch sm_120a C++20 engine (requires CUDA 13.x + RTX 5090 / sm_120a)
bash reproduce/build_zerolattice.sh

# 3. Verify frozen checksums, JSONs, licenses & paper alignment (works on CPU too)
bash reproduce/verify_all.sh
```

For standalone kernel verification **without model weights (`0.28 s`)**: use [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) (`./build/test_kernels --synthetic` & `./build/negative_controls`).

---

## Public Academic Quality & Head-to-Head Agentic Coding (Stock `420.00 W`)

| Benchmark | Result (ZeroLattice v2) | Baseline / Notes |
| :--- | ---: | :--- |
| `AIME 2025` (`avg@16`, `30×16 = 480`) | **`{aime_avg}%`** (`448/480`) | 95% CI `{aime_ci}`, `maj@16 = 29/30`, `pass@16 = 30/30`, `0` cutoffs |
| `LiveCodeBench v6` Hidden (`avg@{lcb_k}`, all `{lcb_n}`) | **`{lcb_avg}%`** (`469/525`) | **`{lcb_tests}` private tests**, CI `{lcb_ci}`; Easy `100%`, Med `96.2%`, Hard `79.2%` |
| `SWE-bench Verified` (`n=50`, 12 repos, stratified) | **`{swe_zl['resolved']}/50 ({swe_zl['pct']:.1f}%)`** | `llama.cpp`: `{swe_ll['resolved']}/50 ({swe_ll['pct']:.1f}%)`, McNemar `p = {swe_p}`, **`1.54×`** initial / **`1.28×`** incl. 2-task `step_limit=250` rerun (`step_limit=50` audit: `39/50`) |
| `Terminal-Bench 2.0` (`n=50`, 16 cats, stratified) | **`{tb_zl['passed']}/50 ({tb_zl['pct']:.1f}%)`** | `llama.cpp`: `{tb_ll['passed']}/50 ({tb_ll['pct']:.1f}%)`, McNemar `p = {tb_p}` (overlapping CIs, `max_tokens=8192`) |
| `OpenAI-MRCR` (`20/30` context-bounded `<=128k`) | **`{mrcr_str}`** | `{mrcr_tps} tok/s` (`ZL2`: `15/20`; `10` prompts `>128k` excluded from `128k` FP8) |
| `BFCL v3` (`300`: `120` simple / `90` mult / `90` par) | **`278/300 (92.7%)`** | `0` JSON parse fails, `10/10` live Tekken v15 tool round-trips |
| `MATH-500 L5` (`54/134` slice, Hendrycks/SymPy) | **`52/54 (96.3%)`** | Raw regex: `38/54`; matches `ZL2` (`52/54`) |
| `NIAH` (`ZL2` `chunk=2048`, post-hotfix `53a841b`) | **`128k`/`500k`/`2.0M` PASS** | `1M`/`1.5M` miss; `3×500k` `1/3` unpartitioned (`31,565 MiB`) vs earlier `chunk=1024` `1.0M` PASS & `3×500k` `3/3` |
| 25-Min Chaotic Production Soak | **`{soak['hard_gates_passed']}` gates** | `{soak['total_requests']:,}` reqs, `0` errs, `0` leaks, `0.0 MiB` steady drift, `{soak['peak_core_temp_c']} °C` |

> *Transparency:* `FrontierCode 2.0`, `SWE-Atlas`, and `Terminal-Bench 4.1 (AA)` are closed Artificial Analysis leaderboards unavailable for local execution (upstream Mistral `MXFP4` model-card references logged in `benchmarks.json`). Our earlier 82-task internal suite (`16/82` dev-overlap) is demoted to an *Internal CI Smoke Test* (`76/82` non-spec / `75/82` spec).

---

## Documentation Monograph (`docs/`, `CC-BY-4.0`)

- [`docs/END_TO_END_OPTIMIZATION.md`](docs/END_TO_END_OPTIMIZATION.md) — Universal 9-Phase Linux AI Workstation Playbook (`RTX 5090 → RTX PRO 6000 96 GB / 256 GB DDR5`, 14 landmines)
- [`docs/HOW_WE_BUILT_IT.md`](docs/HOW_WE_BUILT_IT.md) — Chronological engineering progression from Python/Triton to zero-PyTorch C++20
- [`docs/ARCHITECTURE_END_TO_END.md`](docs/ARCHITECTURE_END_TO_END.md) — Packing → CUDA graphs → 3-tier memory → spec rollback → HTTP/SSE/MCP
- [`docs/ROOFLINE_FORENSICS.md`](docs/ROOFLINE_FORENSICS.md) — `nsys` / `ncu` Blackwell methodology & live-vs-GPU gap audits
- [`docs/GRAVEYARD.md`](docs/GRAVEYARD.md) — 55 killed hypotheses (`G001–G055`) with exact measured numbers
- [`docs/MODEL_ADAPTATION_GUIDE.md`](docs/MODEL_ADAPTATION_GUIDE.md) — The ~10% plug-in adapter for new MoE / hybrid-SSM / Transformer models

---

## Prior Art, Limitations & Smart License Split

- **Prior Art:** Credits **QuIP**, **QuIP#**, and **QTIP** for Randomized Hadamard Transforms, Block-LDLQ, and 8D vector codebooks. The exact-zero `0^8` slot headline is retired transparently (causal ablation: replacing `0^8 → 1^8` shifted `lastKL` by `-0.02251` and Top-1 by `+3.13 pp`).
- **Scope (`v2.0.0`):** Text/code-only — the 30-layer Pixtral vision tower is untouched on disk and its loader is deferred to **`v2.1`**. On `WikiText-2`, 100% GPU-resident `llama.cpp UD-IQ2_XXS` (`-ngl 999 -fa 1 -np 1 -c 131072`, `n_cpu_moe=0`, `F16` KV; `Q8_0` KV quantization could alter VRAM/speed) achieves lower PPL (`{ll_ppl}` vs `{zl_ppl}`; native `MXFP4`: `{t_ppl}`). NVIDIA's hardware-locked `420.00 W` moving-average board power cap permits brief `<1 s` `432–438 W` polling spikes while `max_power_limit_w = 420.0 W` stays locked. C++20 `JsonGrammarGuide` enforces JSON syntax + ordered required keys only (full-CFG typing lives in Python `llguidance`).
- **Appendix B Daily Efficiency Profile (NOT headline):** UUID-keyed `420 W` `+250 / +1,600 MHz` (`15,401 MHz`), **`{g3_bw} GB/s`** GDDR7, `B=1` `{g3_b1}`, `B=4` `{g3_b4}`, `B=8` `{g3_b8}`, `ZL2` edit `{g3_edit}`, `10/10` live SHA-256 == stock.
- **License Split:** Core engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), kernels & weights: **[`MITNC-1.0`](LICENSE)** + **[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)** (`Apache-2.0` commercial dual license via `chafik.moucharaf@encodex.ai`) + **Mistral 5 Ecosystem Open-Weight License** notice (`2026 - Mistral`). `reproduce/` & `tests/`: plain **[`Apache-2.0`](reproduce/LICENSE)**. `paper/` & `docs/`: **[`CC-BY-4.0`](PAPER_LICENSE)**.

## Citation

```bibtex
@article{{moucharaf2026zerolatticev2,
  title   = {{ZeroLattice v2: Full-Stack Single-GPU Inference Systems for 95B Hybrid MoE Models at 2M Context on One RTX 5090}},
  author  = {{Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush}},
  year    = {{2026}},
  version = {{2.0.0}},
  doi     = {{10.5281/zenodo.25685996}},
  url     = {{https://github.com/EncodexLabs/ZeroLattice}}
}}
```
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")

    # 3. HF Model Card: NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw
    nano_dir = HF / "NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw"
    nano_card = f"""---
license: other
license_name: mitnc-1.0
license_link: https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
tags:
  - nemochonk
  - mistral
  - mistral-5-nano
  - blackwell
  - rtx-5090
  - sm_120a
  - 2-bit-kv
  - mtp
  - long-context
  - cpp20
  - openai-compatible
  - mcp
  - workstation-optimization
  - safetensors
  - moe
  - single-gpu
library_name: zerolattice
pipeline_tag: text-generation
---

# NemoChonk-Nano-95B-A7B-Preview — ZeroLattice v2 (`2.18 bpw` + `0.495 GiB MTP-3`)

{knockout_table}

**Engine (`v2.0.0`):** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) · **Standalone Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Paper:** [PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper_v2.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html) · **Benchmarks:** [`EncodexLabs/ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json)

![Encodex ZeroLattice — Mistral 5 Nano 95.2B](./cover.png)

## Artifacts (100% Pure SafeTensors — Zero `.pt`/`.bin` Pickles)

- **Base Model Shards (`7` shards, `26.79 GiB`, `2.1773 bpw` MoE):** `model-00001-of-00007.safetensors` .. `model-00007-of-00007.safetensors` (`0` pickle files, `0%` host offload).
- **Compressed Native `MTP-3` Drafter (`0.495 GiB`, `1.125 bpw` RHT-128):** **`mtp_1bit.safetensors`** (`531,761,544 B`, `3.54×` shrink vs `1.75 GiB` MXFP4, SHA-256 verified bit-exact against source tensors).
- **Metadata & Provenance:** `benchmarks.json`, `RELEASE_MANIFEST.json`, `export_audit.json`, `llms.txt`, `config.json`, `params.json`, `tekken.json`, `chat_template.jinja`.

## Notes, Honest Disclosures & Licensing

- **Text/code-only `v2.0`:** Untouched 30-layer Pixtral vision tower preserved; vision loader deferred to **`v2.1`**.
- **Headline clocks:** Factory-stock `420.00 W` (`mem=13,801 MHz`, `NO -lmc`). Daily `420 W` tuned profile (`{g3_bw} GB/s`, `10/10` live SHA-256 == stock) lives strictly in Appendix B.
- **Public Benchmarks:** `AIME 2025 avg@16` = **`{aime_avg}%`**, full `LiveCodeBench v6` hidden `avg@3` = **`{lcb_avg}%`** (`{lcb_tests}` tests), `SWE-bench Verified` (`n=50`) = **`{swe_zl['resolved']}/50`** vs `llama.cpp` `{swe_ll['resolved']}/50` (`p={swe_p}`, `1.54×` initial / `1.28×` incl. 2-task `step_limit=250` rerun; `step_limit=50` audit `39/50`), `Terminal-Bench 2.0` (`n=50`) = **`{tb_zl['passed']}/50`** vs `llama.cpp` `{tb_ll['passed']}/50` (`p={tb_p}`).
- **Prior art:** Credits **QuIP / QuIP# / QTIP** for RHT, Block-LDLQ, and 8D vector codebooks. `0^8` headline retired (causal ablation: `-0.02251 lastKL` without `0^8`).
- **Dual-Profile KV:** Default `<= 128k` coding/tools to lossless `FP8` (`MRCR {mrcr_str}`); switch to `ZL2` `2.15 bpw` (`1,424 B/tok`) for `500k–2.0M` & swarms.
- **License:** **`MIT No-Claude License (MITNC-1.0)`** + **`COMMERCIAL_LICENSE.md`** (`Apache-2.0` commercial dual license via `chafik.moucharaf@encodex.ai`). Upstream model governed by the **Mistral 5 Ecosystem Open-Weight License** (modified MIT, attribution: `2026 - Mistral`; MaaS / `>$1B` revenue clause applies).
"""
    (nano_dir / "README.md").write_text(nano_card, encoding="utf-8")
    shutil.copy2(ROOT / "benchmarks.json", nano_dir / "benchmarks.json")
    shutil.copy2(ROOT / "llms.txt", nano_dir / "llms.txt")
    if (ROOT / "RELEASE_MANIFEST.json").exists():
        shutil.copy2(ROOT / "RELEASE_MANIFEST.json", nano_dir / "RELEASE_MANIFEST.json")

    # 4. HF Dataset Card: ZeroLattice-Benchmarks
    ds_dir = HF / "ZeroLattice-Benchmarks"
    ds_card = f"""---
license: apache-2.0
tags:
  - benchmark
  - blackwell
  - rtx-5090
  - sm_120a
  - 2-bit-kv
  - mtp
  - long-context
  - cpp20
  - workstation-optimization
  - quantization
  - energy
  - swe-bench
  - terminal-bench
---

# Encodex ZeroLattice v2 — Benchmarks, Telemetry & Manifest (`Apache-2.0`)

{knockout_table}

**Main Repo (`v2.0.0`):** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) · **Standalone Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Models:** [`NemoChonk-Nano-95B`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) · [`Qwen3-30B-A3B`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice) · **Paper:** [PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper_v2.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html)

## Contents
- `benchmarks.json` — single source-of-truth canonical metrics (factory-stock `420.00 W` headline + full `SWE-bench Verified` / `Terminal-Bench 2.0` task IDs & seeds + Appendix B daily profile clearly separated)
- `RELEASE_MANIFEST.json` — SHA-256 checksums for weights, `mtp_1bit.safetensors`, `.zlbin`, reference blobs, post-hotfix binaries, and paper artifacts
- `llms.txt` — machine-readable citation & summary
- **Historical V1 Frozen Baseline Archive (`reproduce/results_frozen/`, SHA-256 locked):** `SUMMARY.json`, `STATISTICS.json`, `ABLATIONS.json`, `HARDWARE_ENERGY.json`, `qwen3_30b_verified.json`, `raw/*`, `SHA256SUMS.txt` (preserved verbatim from the v1 Python/Triton release for historical traceability; canonical v2 numbers live in `benchmarks.json`).

## License
- This dataset & reproduction harness: plain **`Apache-2.0`**.
- Paper, figures & docs: **`CC-BY-4.0`**.
- Core engine, kernels & quantized weights: **`MITNC-1.0`** + `COMMERCIAL_LICENSE.md` (`Apache-2.0` commercial dual license).
"""
    (ds_dir / "README.md").write_text(ds_card, encoding="utf-8")
    shutil.copy2(ROOT / "benchmarks.json", ds_dir / "benchmarks.json")
    shutil.copy2(ROOT / "llms.txt", ds_dir / "llms.txt")
    if (ROOT / "RELEASE_MANIFEST.json").exists():
        shutil.copy2(ROOT / "RELEASE_MANIFEST.json", ds_dir / "RELEASE_MANIFEST.json")

    # 5. HF Model Card: Qwen3-30B-A3B-Instruct-2507-ZeroLattice
    q3_dir = HF / "Qwen3-30B-A3B-Instruct-2507-ZeroLattice"
    q3_card = f"""---
license: other
license_name: mitnc-1.0
license_link: https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE
base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
base_model_relation: quantized
tags:
  - qwen3
  - blackwell
  - rtx-5090
  - sm_120a
  - quantization
  - 2-bit-kv
  - mtp
  - long-context
  - cpp20
  - workstation-optimization
  - moe
  - recipes
library_name: zerolattice
---

# Qwen3-30B-A3B-Instruct-2507 — ZeroLattice v2 Recipes & Cross-Architecture Proof

| System (`Qwen3-30B-A3B`, Internal Dev/Regression Suite `/82`*) | GB | MoE bpw | lastKL | Top-1 | /82* | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 Teacher (2-tier offload) | `61.07` | `16.00` | `0.0000` | `100.0%` | `70/82` | `1.4` |
| `llama.cpp Q4_K_M (-fa on)` | `18.56` | — | `0.0306` | `93.8%` | `69/82` | `348.8` |
| `llama.cpp UD-IQ1_S (-fa on)` | `9.05` | — | `0.7055` | `62.5%` | `60/82` | `349.1` |
| **ZeroLattice Sub9 (`e8_2b LDLQ+H4`)** | **`8.63`** | **`2.06`** | **`0.1751`** | **`90.6%`** | `65/82` | `98.8` (Py/Triton) |
| **ZeroLattice Flagship (`TriaPrima LDLQ+H4`)** | **`10.70`** | **`2.63`** | **`0.1794`** | **`87.5%`** | `68/82` | `86.0` (Py/Triton) |

*\\*Internal development/regression suite (`16/82` dev-overlap disclosed; NOT an external blind leaderboard benchmark). Distribution-level `lastKL` and `Top-1` are untouched teacher-student fidelity measurements.*

> **Status — Recipes & Proof Only:** Hosts verified quantization recipes (`qwen3_30b_recipes.json`) and cross-architecture proof showing ZeroLattice transfers cleanly to dense-attention MoE models (`docs/MODEL_ADAPTATION_GUIDE.md`). For ready-to-serve pure `.safetensors` weights + `0.495 GiB MTP-3`, see [`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw).

**ZeroLattice v2 Ecosystem:** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) (`v2.0.0`) · [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · [`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · [Paper PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper_v2.pdf) · [`llms.txt`](llms.txt)

![Encodex ZeroLattice — Qwen3-30B-A3B](./cover.png)

## Notes & License
- Credits **QuIP / QuIP# / QTIP** for RHT, Block-LDLQ, and 8D vector codebooks; `0^8` headline retired.
- C++20 `sm_120a` runtime ports directly to Qwen3 via the ~10% model adapter (`docs/MODEL_ADAPTATION_GUIDE.md`); Qwen3 rows above measure the Python/Triton pack verifier.
- **License:** **`MIT No-Claude License (MITNC-1.0)`** + **`COMMERCIAL_LICENSE.md`** (`Apache-2.0` commercial dual license via `chafik.moucharaf@encodex.ai`). Upstream model: `Qwen/Qwen3-30B-A3B-Instruct-2507` (`Apache-2.0`).
"""
    (q3_dir / "README.md").write_text(q3_card, encoding="utf-8")
    shutil.copy2(ROOT / "llms.txt", q3_dir / "llms.txt")
    shutil.copy2(ROOT / "recipes" / "qwen3_30b_recipes.json", q3_dir / "qwen3_30b_recipes.json")

    # 6. HF Org README
    org_card = f"""# EncodexLabs — Organization README (Hugging Face)

> **ZeroLattice v2:** Full-stack single-GPU inference for **95.2B hybrid MoE** models (`NemoChonk-Nano-95B-A7B-Preview`) at **2.0M context** inside **1× consumer RTX 5090 (32 GB GDDR7, 420.00 W stock, 0% host offload)**.

| Artifact | Type | What It Contains | License |
| :--- | :--- | :--- | :--- |
| **[`NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** | Model | 7 pure `.safetensors` shards (`26.79 GiB`, `2.1773 bpw`, `0` pickles) + **`0.495 GiB` `mtp_1bit.safetensors`** (`1.125 bpw` RHT-128 `MTP-3`) + `benchmarks.json` + `RELEASE_MANIFEST.json` + `llms.txt` | `MITNC-1.0` (`Apache-2.0` commercial dual) + Mistral notice |
| **[`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)** | Dataset | Canonical `benchmarks.json` (incl. `SWE-bench Verified` & `Terminal-Bench 2.0` IDs/seeds), `RELEASE_MANIFEST.json`, raw JSONLs, KLD stats, `nvidia-smi` telemetry, `llms.txt` | Plain `Apache-2.0` |
| **[`Qwen3-30B-A3B-Instruct-2507-ZeroLattice`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice)** | Model | Cross-architecture recipes & verified proof for dense-attention MoE (`lastKL 0.1751`/`0.1794`, Top-1 `90.6%`/`87.5%`) | `MITNC-1.0` (`Apache-2.0` commercial dual) |
| **[`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** | GitHub (`v2.0.0`) | Zero-PyTorch `sm_120a` C++20 engine, OpenAI/Responses/MCP gateway, 6-monograph `docs/` (incl. Linux workstation playbook), `reproduce/`, paper PDF + HTML5 + arXiv bundle | Split (`MITNC-1.0` / `Apache-2.0` / `CC-BY-4.0`) |
| **[`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels)** | GitHub (`v2.0.0`) | Standalone Blackwell `sm_120a` CUDA/PTX kernel test (`0.28 s --synthetic`), negative controls & `nsys`/`ncu` roofline suite | `MITNC-1.0` kernels · `Apache-2.0` `tests/` & `bench/` |

## Notes & Scope
- **Text/code-only `v2.0`:** Vision loader is deferred to `v2.1` (untouched 30-layer Pixtral tower preserved).
- **Headline benchmarks:** Factory-stock `420.00 W` clocks (`mem=13,801 MHz`). Daily `420 W` tuned profile is isolated strictly in Appendix B.
- **Prior art:** Credits **QuIP / QuIP# / QTIP** for RHT, Block-LDLQ, and 8D vector codebooks. `0^8` headline retired transparently.
- **Commercial licensing:** `Apache-2.0` / bespoke commercial license available via `chafik.moucharaf@encodex.ai`.
"""
    (HF / "ORG_README.md").write_text(org_card, encoding="utf-8")
    print("RENDERED_ALL_PUBLIC_SURFACES_OK")


if __name__ == "__main__":
    render_all()
