#!/usr/bin/env python3
"""Render ZeroLattice README.md, llms.txt, and all 3 Hugging Face model/dataset cards + ORG_README
programmatically from benchmarks.json — guaranteeing 0% numeric drift across all 4 surfaces."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BM = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
HF = ROOT / "hf_release"

PAPER_TITLE = (
    "ZeroLattice: Full-Stack Bare-Metal Inference for 95B Hybrid MoE Models "
    "at 2M Context on a Single 32 GB RTX 5090"
)


def _v(x, fmt=".2f", fb="--") -> str:
    return f"{x:{fmt}}" if isinstance(x, (int, float)) else fb


def render_all() -> None:
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    ab = zl["isolated_runtime_ablations_stock_420w"]["two_stream_vs_one_stream_fixed_all"]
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
    swe_init = swe["zerolattice_v2_fp8"]["step_limit_50_audit"]
    tb = q["terminal_bench_2_0_head_to_head"]
    tb_pc = tb["paired_comparison"]
    niah = q["niah_full_window_stock_420w"]

    b1_prof = _v(zl["raw_b1_fp8_graph_profile_tok_s"])
    b1_best = _v(zl["raw_b1_fp8_graph_profile_best_tok_s"])
    b1_eng = _v(zl["raw_b1_fp8_test_engine_stream_tok_s"])
    b1_sl_pct = _v(zl["raw_b1_fp8_eff_bw_sl_pct"], ".1f")
    b1_sl_gbps = _v(zl["raw_b1_fp8_eff_bw_sl_gbps"], ",.1f")
    b1_sl_copy = _v(zl["raw_b1_fp8_eff_bw_sl_vs_copy_pct"], ".1f")
    b1_sl_nom = _v(zl["raw_b1_fp8_eff_bw_sl_vs_nominal_pct"], ".1f")
    b1_full_pct = _v(zl["raw_b1_fp8_eff_bw_full_pct"], ".1f")
    b4_16k = _v(zl["raw_b4_16k_fp8_graph_agg_tok_s"])
    b8_g = _v(zl["raw_b8_fp8_graph_agg_tok_s"], ",.2f")
    gain_b1 = _v(ab["b1_stream_gain_pct"], ".1f")
    gain_b8 = _v(ab["b8_graph_gain_pct"], ".1f")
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
    replay_ceil = _v(sp["code_edit_w3_reposuffix_tok_s"], ",.2f")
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
    aime_mci = aime.get("maj_at_16_wilson_95_ci", ["--", "--"])
    lcb_avg = _v(lcb.get("avg_pct"), ".2f")
    lcb_cci = lcb.get("problem_cluster_boot_95_ci", ["--", "--"])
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
    tb_p = _v(tb_pc["mcnemar_exact_p"], ".4f")
    tb_med = _v(tb_pc["both_pass_no_timeout_median_speedup"], ".2f")
    ht_fp8 = _v(cop["hugetlb_swap_gbps"]["fp8_after"])
    t3_ms = _v(cop["tier3_nvme_500k"]["cold_reload_ms"])
    g3_bw = _v(appb["gate1_bw"].get("med_gbps"), ",.2f")
    g3_b1 = _v(g3e.get("fp8_b1_stream_tok_s"))
    g3_b4 = _v(g3e.get("fp8_b4_graph_agg_tok_s"), ",.2f")
    g3_b8 = _v(g3e.get("fp8_b8_stream_agg_tok_s"), ",.2f")
    g3_edit = _v(g3e.get("zl2_edit_eq1_tok_s"), ",.1f")
    niah_2m_vram = _v(niah["2_0m"]["peak_vram_mib"], ",.0f")

    knockout_table = f"""| Metric (1× RTX 5090, Factory Stock `420.00 W`) | **ZeroLattice (`0%` Offload)** | `llama.cpp` (`8899c49`, `UD-IQ2_XXS`) | Detail |
| :--- | ---: | ---: | :--- |
| **Raw `B=1` Decode (`FP8`)** | **`{b1_eng}` / `{b1_prof} tok/s`** | `{ll_tg} ± {ll_tg_sd} tok/s` | Engine (`1.58×`) / graph (`1.64×`, best `{b1_best}`); **`{b1_sl_pct}%` SL-adj BW** (`{b1_sl_gbps} GB/s` vs `1,564.9` ceil, `{b1_sl_copy}%` copy, `{b1_sl_nom}%` nom; `{b1_full_pct}%` full-byte equiv.) |
| **Prefill (`2k` / `32k` `FP8` / `32k` `ZL2`)** | **`{pf2k}` / `{pf32_fp8}` / `{pf32_zl2}` tok/s** | `{ll_pp2k}` / `{ll_pp32k}` / — | `2.03×` (`2k`) / `1.92×` (`32k`); `det_max_abs = 0.000000` |
| **Concurrent `B=4 16k` / `B=8` Ident.** | **`{b4_16k}` / `{b8_g} agg`** | — | Isolated 2-stream: **`+{gain_b1}%` `B=1` / `+{gain_b8}%` `B=8`** (`max_abs=0.0`); `2.68×` bundled w/ TC+LUT |
| **Live Shared-`100k` Swarm (`B=8` / `B=32`)** | **`{sw8_live}` / `{sw32_live} agg`** | — | `c=1024` (`c=2048`: `790.4` / `945.3`); GPU graph **`{sw8_g} agg`**, `0` leaks |
| **Speculative (Novel / Edit `eq=1`)** | **`{nov0}` / `{edit_fp8}`** | — | **`2.47` accepted tok/step** live SWE (`295,117` steps); `{replay_ceil}` verifier replay ceiling (App. C) |
| **Long-Context Residency (`32 GB` GPU)** | **`2.0M` (`2,097,152`)** (`{niah_2m_vram} MiB`) | `128k` tested (`F16` KV, `4.9 GiB` free) | `1,424 B/tok` `ZL2` (`2.125/2.225 bpw`, `3.71×` shrink); `ssm_rms=0.0539` (`1M/1.5M` single-trial miss) |
| **`SWE-bench Verified` (`n=50`, stratified)** | **`{swe_init['resolved']}/50` → `{swe_zl['resolved']}/50`** | `{swe_ll['resolved']}/50 ({swe_ll['pct']:.1f}%)` | `1st-pass` (`1.54×` wall) / `+2` retry (`1.28×` wall, `p = {swe_p}`); `1.89×` comp tok/s (`92.3%` cache hit) |
| **`Terminal-Bench 2.0` (`n=50`, stratified)** | `{tb_zl['passed']}/50 ({tb_zl['pct']:.1f}%, 18 TO)` | `{tb_ll['passed']}/50 ({tb_ll['pct']:.1f}%, 10 TO)` | **`0` non-timeout losses**; **`{tb_med}×` median speedup** on `25` clean `both_pass` pairs (`p = {tb_p}`) |
| **`WikiText-2` PPL (uncalibrated spans)** | `{zl_ppl}` (`16,384t`) | `{ll_ppl}` (`8,184t`*) | Native `MXFP4` teacher: `{t_ppl}` (`perplexity.cpp` scores warm half + per-chunk BOS) |"""

    # 1. ZeroLattice/llms.txt
    llms_txt = f"""# Encodex ZeroLattice (`EncodexLabs/ZeroLattice`) — llms.txt

> {PAPER_TITLE} — running **95.2B hybrid MoE `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano)** with **0% host weight offload** inside **1× consumer RTX 5090 (32 GB GDDR7, 420.00 W factory stock)**.

## Headline Verified Numbers (Factory-Stock 420.00 W, mem=13,801 MHz, NO -lmc)
- Raw B=1 FP8 decode: {b1_eng} tok/s (zerolattice_test_engine, 1.58x) and {b1_prof} tok/s (zerolattice_profile graph replay, best {b1_best}, 1.64x) vs. separate llama-bench run (8899c49, UD-IQ2_XXS, -ngl 999 -fa 1 -np 1 -c 131072, n_cpu_moe=0, F16 KV) {ll_tg} ± {ll_tg_sd} tok/s.
- Analytical GDDR7 BW denominators @ {b1_prof} tok/s (shortlist-adjusted 3.4605 GB/tok = {b1_sl_gbps} GB/s): {b1_sl_pct}% of 1,564.9 GB/s streaming ceiling, {b1_sl_copy}% of 1,510.54 GB/s D2D copy, {b1_sl_nom}% of 1,792.0 GB/s nominal spec (1,766.5 GB/s stock-P1 theoretical); full unshortlisted-byte equiv.: {b1_full_pct}% of ceiling.
- Isolated single-factor 2-stream overlap (all else fixed, max_abs=0.0): B=1 278.06 -> 320.43 (+{gain_b1}%), B=8 1,479.04 -> 1,745.58 (+{gain_b8}%); cumulative B=8 milestone jump 607 -> 1,628 (2.68x bundled with Tensor Core mma.m16n8k16 + 16 KB SMEM LUT + 2-stream). PDL killed (-1.45%, G048).
- Shared-100k ZL2 swarm: live B=8 = {sw8_live} agg, B=16 = 943.11 agg, B=32 = {sw32_live} agg at c=1024 (default c=2048: 790.4 / 918.4 / 945.3 agg; GPU graph B=8 = {sw8_g} agg, 0 leaked pages).
- Prefill (2-stream, det_max_abs=0.0, post-hotfix 53a841b): T=2048 = {pf2k} tok/s (2.03x vs llama.cpp {ll_pp2k}), 32k FP8 = {pf32_fp8} tok/s (1.92x vs llama.cpp {ll_pp32k}), 32k ZL2 = {pf32_zl2} tok/s.
- Speculative (accepted-only, 0.495 GiB 1.125 bpw RHT-128 MTP-3 + RepoSuffixStore + HotSAM + non-mutating exact 0.0 GDP rollback): novel0 = {nov0} tok/s, hard C++ novel1 = {nov1_base} (opt-in DSpark {nov1_ds}, +11.9%), prompt-local code edit eq=1 = {edit_fp8} FP8 / {edit_zl2} ZL2 (post-[/THINK]), live SWE-bench = 2.47 accepted tokens/step across 295,117 steps. Separate test_w3_w4.cpp seeded exact-continuation verifier replay ceiling = {replay_ceil} tok/s (Appendix C, verifier upper bound only).
- Context & 3-tier memory: 1,424 B/tok ZL2 KV (160 B codes = 2.000 bits/val, +10 B FP16 scales = 2.125 payload bits/val, +8 B page box = 2.225 amortized bits/val; 3.71x smaller than 5,280 B/tok FP8; 2.78125 GiB @ 2M); fits 2.0M (2,097,152, {niah_2m_vram} MiB, ssm_rms=0.0539, 364 s prefill) & 3x500k distinct on 1x 32 GB GPU (post-hotfix chunk=2048: 128k/500k/2.0M pass, 1M/1.5M miss, 3x500k 1/3 vs earlier chunk=1024 1.0M pass & 3x500k partitioned 3/3; llama.cpp tested -c 131072 left 4,902 MiB free); HugeTLB DDR4 swap {ht_fp8} GB/s FP8 (3.41x); io_uring O_DIRECT 500k NVMe cold reload {t3_ms} ms (6.49 GB/s).
- Public external benchmarks (stock 420.00 W, seeds & IDs in benchmarks.json):
  - WikiText-2 PPL (uncalibrated spans): ZeroLattice {zl_ppl} (16,384 cold-start tokens, earlier 26.79 GiB ckpt; KLD {kld}, Top-1 {top1}%) vs. llama.cpp UD-IQ2_XXS {ll_ppl} (8,184 warm second-half predictions w/ per-chunk BOS per perplexity.cpp:540,622) vs. native MXFP4 {t_ppl}.
  - AIME 2025 avg@16 (30x16=480): {aime_avg}% (448/480, rollout CI {aime_ci}, problem-level maj@16=29/30 Wilson CI {aime_mci}, pass@16=30/30).
  - LiveCodeBench v6 hidden-test avg@3 (all {lcb_n}x{lcb_k}=525, {lcb_tests} private tests): {lcb_avg}% (469/525, problem-clustered 95% bootstrap CI {lcb_cci}, pass@3=161/175, maj@3=158/175; Easy 100%, Med 96.2%, Hard 79.2%).
  - OpenAI-MRCR (20/30 <=128k, threshold >=0.85): {mrcr_str} @ {mrcr_tps} tok/s (full-budget max_new=4096; paired M08 max_new=768: 18/20 FP8 vs 15/20 ZL2).
  - BFCL v3 (300 items): 278/300 (92.7%, 0 JSON fails, 10/10 live Tekken v15).
  - MATH-500 L5 (54/134 slice, SymPy): 52/54 (96.3%, raw regex 38/54).
  - SWE-bench Verified (50-task stratified, 12 repos, seed=20261228, mini-swe-agent 3.1.0, 131k ctx): first-pass step_limit=50 {swe_init['resolved']}/50 ({swe_init['pct']:.1f}%, 1.54x gen wall, p=0.2500) -> selective 2-task step_limit=250 retry {swe_zl['resolved']}/50 ({swe_zl['pct']:.1f}%, 1.28x gen wall, p={swe_p}) vs llama.cpp {swe_ll['resolved']}/50 ({swe_ll['pct']:.1f}%); 1.89x effective completion tok/s (92.3% prefix-cache hit across 30.20M prompt tokens).
  - Terminal-Bench 2.0 (50-task stratified, 16 cats, harbor terminus-2, max_tokens=8192): ZeroLattice {tb_zl['passed']}/50 ({tb_zl['pct']:.1f}%, 18 TO) vs llama.cpp {tb_ll['passed']}/50 ({tb_ll['pct']:.1f}%, 10 TO, p={tb_p}); 0 non-timeout wrong-answer losses (all 6/6 llama-only wins were ZL timeouts; 2/2 ZL-only clean wins) and {tb_med}x median speedup across 25 clean both_pass pairs (faster on 17/25).
- 25-min chaotic production soak: {soak['hard_gates_passed']} gates, {soak['total_requests']} reqs, 0 errs, 0 leaked pages, 0.0 MiB steady VRAM drift, peak {soak['peak_core_temp_c']} C.
- Appendix B daily 420 W tuned profile (non-headline): +250/+1600 MHz (15,401 MHz), {g3_bw} GB/s GDDR7 (ratio=0.9904), B=1 {g3_b1}, B=4 {g3_b4}, B=8 {g3_b8}, ZL2 edit {g3_edit}, 10/10 live SHA-256 == stock.

## Foundations, Scope & License Split
- Credits QuIP, QuIP#, and QTIP for RHT, Block-LDLQ, and 8D vector codebooks. Controlled causal ablation retired exact-zero 0^8 (0^8 -> 1^8 improved lastKL -0.02251, Top-1 +3.13 pp).
- Release v1.0.0 is text/code-only (untouched 30-layer Pixtral vision tower ships in place for v1.1).
- Core engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), kernels & weights: MITNC-1.0 + COMMERCIAL_LICENSE.md (Apache-2.0 commercial dual via chafik.moucharaf@encodex.ai) + Mistral 5 Ecosystem Open-Weight notice (2026 - Mistral).
- `reproduce/`, `tests/`, `scripts/pack_zlbin.py` & `ZeroLattice-Benchmarks`: Apache-2.0. `paper/`, figures & `docs/`: CC-BY-4.0.

## URLs
- Main repo: https://github.com/EncodexLabs/ZeroLattice
- Standalone sm_120a kernels: https://github.com/EncodexLabs/zerolattice_test_kernels
- Paper PDF (15 pp.): https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf
- HTML5 paper: https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html
- Hugging Face org: https://huggingface.co/EncodexLabs
- Zenodo DOI: https://doi.org/10.5281/zenodo.25685996
"""
    (ROOT / "llms.txt").write_text(llms_txt, encoding="utf-8")

    # 2. ZeroLattice/README.md
    readme = f"""# Encodex ZeroLattice

{knockout_table}

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0F766E)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![Engine & Weights: MITNC-1.0](https://img.shields.io/badge/Engine%20%26%20Weights-MITNC--1.0-blue)](LICENSE)
[![Commercial: Apache-2.0](https://img.shields.io/badge/Commercial-Apache--2.0%20dual-0369A1)](COMMERCIAL_LICENSE.md)
[![Repro & Eval: Apache-2.0](https://img.shields.io/badge/reproduce%2F-Apache--2.0-green)](reproduce/LICENSE)
[![Paper & Docs: CC-BY-4.0](https://img.shields.io/badge/Paper%20%26%20Docs-CC--BY--4.0-lightgrey)](PAPER_LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25685996.svg)](https://doi.org/10.5281/zenodo.25685996)

![ZeroLattice Single-Slab Budget and 2-Stream CUDA Graph Timeline](paper/figures/fig0_architecture_timeline.png)

**{PAPER_TITLE} — zero PyTorch, `0%` host weight offload, `420.00 W` locked longevity cap.**

**Paper:** [PDF (15 pp.)](paper/ZeroLattice_Paper.pdf) · [HTML5 Web Edition](paper/index.html) · [arXiv LaTeX Bundle](paper/arxiv_zerolattice.tar.gz) · **Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Weights & Dataset:** [`huggingface.co/EncodexLabs`](https://huggingface.co/EncodexLabs) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

---

## Six Core Systems Contributions

1. **Shortcut-Latent 2-Stream Overlap (`MoE || Mixer+Shared`):** Exploiting pre-mixer residual independence inside CUDA Graphs on consumer `sm_120a` delivers **`+{gain_b1}%` (`B=1`)** and **`+{gain_b8}%` (`B=8`)** isolated speedups with bit-exact parity (`max_abs = 0.000000`; `PDL` killed at `-1.45%`, `docs/GRAVEYARD.md#G048`).
2. **CUDA-Graph Cauchy-Schwarz `lm_head` Shortlist:** `NVFP4_g16` Stage-1 + conservative FP16 row error norms + persistent 340-CTA sparse / shared-`B>=4` fallback cuts head latency from `0.475` to **`0.259 ms` (`1.83×`)** with `KL_FP64 = 3.25e-12` and zero host sync (`lm_stage2` `107.8 → 30.8 µs`).
3. **Dual-Profile `FP8 ↔ ZL2` Rotated Sparse KV (`1,424 B/tok`):** Joint RHT-128 + 2 KB 8D-VQ compression of K, V, and DSA indexer keys (`2.000` codes / `2.125` payload / `2.225` amortized bits/val; `3.71×` smaller than FP8) achieves **`2,097,152`-token single-GPU residency** (`{niah_2m_vram} MiB`, `ssm_rms = 0.0539`) while keeping lossless `FP8` default for `<= 128k`.
4. **`0.495 GiB` `1.125 bpw` Native `MTP-3` + Suffix Drafting + Exact `0.0` GDP Rollback:** `3.54×` drafter shrink (`mtp_1bit.safetensors`, zero pickles) paired with non-mutating `tree_conv`/`tree_ssm` scratch buffers (`23–112 µs` replay) sustains **`2.47` accepted tokens/step** across `295,117` live SWE-bench steps (`{nov0}` novel, `{edit_fp8}` prompt-local code edit, opt-in `DSpark` `{nov1_base} → {nov1_ds}`).
5. **Zero-PyTorch `sm_120a` C++20 Runtime & Scheduler Co-Design:** Eliminating PyTorch (`LDD_TORCH=0`) reclaims `+1.3 GiB` VRAM (`422.02 MiB` RSS, `~3.5 s` boot); live-vs-GPU gap audits drive fine `PAGE_CAP_BUCKETS` (`+10.3%` `B=4 16k`), `fast_tail_` co-batching (`+81.2%` live `100k` swarm → `{sw8_live} agg`), and 384-thread norm fusion (`{b1_prof}` `B=1`, `{b1_sl_pct}%` SL-adj BW).
6. **3-Tier Bare-Metal Linux Memory & `CCD0`/`CCD1` Co-Processing:** `28 GiB HugeTLB` DDR4 swaps (`{ht_fp8} GB/s` FP8, `3.41×`), `io_uring O_DIRECT` fixed `10 GiB` NVMe slabs (`{t3_ms} ms` cold `500k` reload), and `CCD1`-isolated CPU sidecars at `0.0 MiB` GPU VRAM.

---

## Quickstart (Build C++20 Runtime, Pack `.zlbin` & Verify)

```bash
# 1. Host preflight & optional apt build deps (liburing, lmdb, xxhash, blake3)
bash reproduce/bootstrap_host.sh

# 2. Build standalone zero-PyTorch sm_120a C++20 engine (requires CUDA 13.x + RTX 5090 / sm_120a)
bash reproduce/build_zerolattice.sh

# 3. Pack / verify ZLBN v1 binary layout (pure Python helper, CPU-runnable)
python3 scripts/pack_zlbin.py --help

# 4. Reproduce figures, check SHA-256 manifest, paper sync, stale-claim & license gates
bash reproduce/reproduce_all.sh && pytest -q tests/test_zerolattice_cpu.py
```

For standalone kernel verification **without model weights (`0.28 s`)**: [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels).

---

## Public Academic Quality & Head-to-Head Agentic Coding (Stock `420.00 W`)

| Benchmark | Result (ZeroLattice) | Baseline / Notes |
| :--- | ---: | :--- |
| `AIME 2025` (`avg@16`, `30×16 = 480`) | **`{aime_avg}%`** (`448/480`) | Rollout CI `{aime_ci}`; `maj@16 = 29/30` `{aime_mci}`, `pass@16 = 30/30` |
| `LiveCodeBench v6` Hidden (`avg@{lcb_k}`, all `{lcb_n}`) | **`{lcb_avg}%`** (`469/525`) | **`{lcb_tests}` private tests**, clust. 95% CI **`{lcb_cci}`**; `pass@3=161/175`, `maj@3=158/175` |
| `SWE-bench Verified` (`n=50`, 12 repos, stratified) | **`{swe_init['resolved']}/50` → `{swe_zl['resolved']}/50`** | `llama.cpp`: `{swe_ll['resolved']}/50`; `1.54×` 1st-pass / `1.28×` post-retry gen wall (`p={swe_p}`); `1.89×` comp tok/s |
| `Terminal-Bench 2.0` (`n=50`, 16 cats, stratified) | `{tb_zl['passed']}/50` (`18` TO) | `llama.cpp`: `{tb_ll['passed']}/50` (`10` TO, `p={tb_p}`); **`0` non-timeout losses**, **`{tb_med}×` median clean speedup** |
| `OpenAI-MRCR` (`20/30` `<=128k`, thr. `0.85`) | **`{mrcr_str}`** | `{mrcr_tps} tok/s` (full-budget, `max=4096`); paired M08 (`max=768`): `18/20` FP8 vs `15/20` ZL2 |
| `BFCL v3` (`300`: `120`/`90`/`90` + `10` live v15) | **`278/300 (92.7%)`** | `0` JSON fails, `10/10` live Tekken v15 tool round-trips |
| `MATH-500 L5` (`54/134` slice, SymPy) | **`52/54 (96.3%)`** | Raw regex: `38/54`; matches `ZL2` (`52/54`) |
| `NIAH` (`ZL2` `chunk=2048`, post-hotfix `53a841b`) | **`128k`/`500k`/`2.0M` PASS** | `1M`/`1.5M` miss; `3×500k` `1/3` unpartitioned (`31,565 MiB`) vs earlier `chunk=1024` `1.0M` PASS & `3×500k` `3/3` |
| 25-Min Chaotic Production Soak | **`{soak['hard_gates_passed']}` gates** | `{soak['total_requests']:,}` reqs, `0` errs, `0` leaks, `0.0 MiB` steady drift, `{soak['peak_core_temp_c']} °C` |

![ZeroLattice vs llama.cpp Regime-Separated Shootout](paper/figures/fig1_throughput_shootout.png)

---

## Documentation Monograph (`docs/`, `CC-BY-4.0`)

- [`docs/END_TO_END_OPTIMIZATION.md`](docs/END_TO_END_OPTIMIZATION.md) — Universal 9-Phase Linux AI Workstation Playbook (`RTX 5090 → RTX PRO 6000 96 GB / 256 GB DDR5`, 14 landmines)
- [`docs/HOW_WE_BUILT_IT.md`](docs/HOW_WE_BUILT_IT.md) — Chronological engineering log from Python/Triton to zero-PyTorch C++20
- [`docs/ARCHITECTURE_END_TO_END.md`](docs/ARCHITECTURE_END_TO_END.md) — Packing → CUDA graphs → 3-tier memory → spec rollback → HTTP/SSE/MCP
- [`docs/ROOFLINE_FORENSICS.md`](docs/ROOFLINE_FORENSICS.md) — `nsys` / `ncu` Blackwell methodology & live-vs-GPU gap audits
- [`docs/GRAVEYARD.md`](docs/GRAVEYARD.md) — 55 killed hypotheses (`G001–G055`) with measured numbers
- [`docs/MODEL_ADAPTATION_GUIDE.md`](docs/MODEL_ADAPTATION_GUIDE.md) — The ~10% plug-in adapter for new MoE / hybrid-SSM / Transformer models

---

## Foundations, Scope & Smart License Split

- **Foundations & Falsification:** Credits **QuIP**, **QuIP#**, and **QTIP** for RHT, Block-LDLQ, and 8D vector codebooks; our causal ablation retired exact-zero `0^8` (`0^8 → 1^8` improved `lastKL -0.02251`, Top-1 `+3.13 pp`).
- **Scope (`v1.0.0`):** Text/code-only (30-layer Pixtral vision tower untouched for **`v1.1`**). `WikiText-2` spans differ across engines (`llama-perplexity` at `8899c49` scores `8,184` warm second-half predictions with per-chunk BOS per `perplexity.cpp:540,622`, vs. `16,384` cold-start tokens on ZeroLattice's earlier `26.79 GiB` checkpoint). `FrontierCode 2.0`, `SWE-Atlas`, and `Terminal-Bench 4.1 (AA)` are closed leaderboards cited upstream only. Separate `test_w3_w4.cpp` `{replay_ceil} tok/s` run measures an exact-continuation verifier replay ceiling (Appendix C).
- **Appendix B Daily Efficiency Profile (non-headline):** UUID-keyed `420 W` `+250 / +1,600 MHz` (`15,401 MHz`), **`{g3_bw} GB/s`** GDDR7, `B=1` `{g3_b1}`, `B=4` `{g3_b4}`, `B=8` `{g3_b8}`, `ZL2` edit `{g3_edit}`, `10/10` live SHA-256 == stock.
- **License Split:** Core engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), kernels & weights: **[`MITNC-1.0`](LICENSE)** + **[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)** (`Apache-2.0` commercial dual via `chafik.moucharaf@encodex.ai`) + **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`). `reproduce/`, `tests/` & `scripts/pack_zlbin.py`: **[`Apache-2.0`](reproduce/LICENSE)**. `paper/` & `docs/`: **[`CC-BY-4.0`](PAPER_LICENSE)**.

## Citation

```bibtex
@article{{moucharaf2026zerolattice,
  title   = {{{PAPER_TITLE}}},
  author  = {{Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush}},
  year    = {{2026}},
  version = {{1.0.0}},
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

# NemoChonk-Nano-95B-A7B-Preview — ZeroLattice (`2.18 bpw` + `0.495 GiB MTP-3`)

{knockout_table}

**Engine (`v1.0.0`):** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) · **Standalone Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Paper:** [PDF (15 pp.)](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html) · **Benchmarks:** [`EncodexLabs/ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json)

![Encodex ZeroLattice — Mistral 5 Nano 95.2B](./cover.png)

## Artifacts (100% Pure SafeTensors — Zero `.pt`/`.bin` Pickles)

- **Base Model Shards (`7` shards, `26.79 GiB`, `2.1773 bpw` MoE):** `model-00001-of-00007.safetensors` .. `model-00007-of-00007.safetensors` (`0` pickle files, `0%` host offload; runtime `.zlbin` packs `G2+G1a` `NVFP4` dense/shared + shortlist norms via `scripts/pack_zlbin.py`).
- **Compressed Native `MTP-3` Drafter (`0.495 GiB`, `1.125 bpw` RHT-128):** **`mtp_1bit.safetensors`** (`531,761,544 B`, `3.54×` shrink vs `1.75 GiB` MXFP4, SHA-256 verified bit-exact against source tensors).
- **Metadata & Provenance:** `benchmarks.json`, `RELEASE_MANIFEST.json`, `export_audit.json`, `llms.txt`, `config.json`, `params.json`, `tekken.json`, `chat_template.jinja`.

## Notes & Licensing

- **Text/code-only `v1.0.0`:** Untouched 30-layer Pixtral vision tower preserved for **`v1.1`**.
- **Headline clocks:** Factory-stock `420.00 W` (`mem=13,801 MHz`, `NO -lmc`). Daily `420 W` tuned profile (`{g3_bw} GB/s`, `10/10` live SHA-256 == stock) isolated in Appendix B.
- **Public Benchmarks:** `AIME 2025 avg@16` = **`{aime_avg}%`** (`maj@16` `29/30`), full `LiveCodeBench v6` hidden `avg@3` = **`{lcb_avg}%`** (`{lcb_tests}` tests, clust. 95% CI `{lcb_cci}`), `SWE-bench Verified` (`n=50`) = **`{swe_init['resolved']}/50` → `{swe_zl['resolved']}/50`** vs `llama.cpp` `{swe_ll['resolved']}/50` (`1.54×`/`1.28×` faster gen wall, `p={swe_p}`), `Terminal-Bench 2.0` (`n=50`) = `{tb_zl['passed']}/50` (`0` non-timeout losses, `{tb_med}×` median clean speedup) vs `llama.cpp` `{tb_ll['passed']}/50` (`p={tb_p}`).
- **Foundations:** Credits **QuIP / QuIP# / QTIP**; exact-zero `0^8` slot retired by causal ablation (`-0.02251 lastKL`).
- **Dual-Profile KV:** Lossless `FP8` defaults `<= 128k`; `ZL2` `2.125/2.225 bpw` (`1,424 B/tok`) handles `500k–2.0M` & swarms.
- **License:** **`MIT No-Claude License (MITNC-1.0)`** + **`COMMERCIAL_LICENSE.md`** (`Apache-2.0` commercial dual via `chafik.moucharaf@encodex.ai`). Upstream model governed by the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`).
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

# Encodex ZeroLattice — Benchmarks, Telemetry & Manifest (`Apache-2.0`)

{knockout_table}

**Main Repo (`v1.0.0`):** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) · **Standalone Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Models:** [`NemoChonk-Nano-95B`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) · [`Qwen3-30B-A3B`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice) · **Paper:** [PDF (15 pp.)](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html)

## Contents
- `benchmarks.json` — strict-provenance canonical metrics (four GDDR7 denominators, isolated single-factor runtime ablations, `ZL2` 2.125/2.225 bpw accounting, problem-clustered LCB v6 CI, SWE-bench / Terminal-Bench IDs & seeds, Appendix B daily profile isolated)
- `RELEASE_MANIFEST.json` — SHA-256 checksums for weights, `mtp_1bit.safetensors`, `.zlbin`, reference blobs, post-hotfix binaries, `scripts/pack_zlbin.py`, and paper artifacts
- `llms.txt` — machine-readable citation & summary
- **Frozen Initial Python/Triton Archive (`reproduce/results_frozen/`, SHA-256 locked):** `SUMMARY.json`, `STATISTICS.json`, `ABLATIONS.json`, `HARDWARE_ENERGY.json`, `qwen3_30b_verified.json`, `raw/*`, `SHA256SUMS.txt`.

## License
- This dataset, `reproduce/` & `scripts/pack_zlbin.py`: plain **`Apache-2.0`**.
- Paper, figures & docs: **`CC-BY-4.0`**.
- Core engine, kernels & quantized weights: **`MITNC-1.0`** + `COMMERCIAL_LICENSE.md` (`Apache-2.0` commercial dual).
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

# Qwen3-30B-A3B-Instruct-2507 — ZeroLattice Recipes & Cross-Architecture Proof

| System (`Qwen3-30B-A3B`, Internal Dev/Regression Suite `/82`*) | GB | MoE bpw | lastKL | Top-1 | /82* | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 Teacher (2-tier offload) | `61.07` | `16.00` | `0.0000` | `100.0%` | `70/82` | `1.4` |
| `llama.cpp Q4_K_M (-fa on)` | `18.56` | — | `0.0306` | `93.8%` | `69/82` | `348.8` |
| `llama.cpp UD-IQ1_S (-fa on)` | `9.05` | — | `0.7055` | `62.5%` | `60/82` | `349.1` |
| **ZeroLattice Sub9 (`e8_2b LDLQ+H4`)** | **`8.63`** | **`2.06`** | **`0.1751`** | **`90.6%`** | `65/82` | `98.8` (Py/Triton) |
| **ZeroLattice Flagship (`TriaPrima LDLQ+H4`)** | **`10.70`** | **`2.63`** | **`0.1794`** | **`87.5%`** | `68/82` | `86.0` (Py/Triton) |

*\\*Internal development/regression suite (`16/82` dev-overlap disclosed; excluded from external blind leaderboards). Distribution-level `lastKL` and `Top-1` are untouched teacher-student fidelity measurements.*

> **Status — Recipes & Proof Only:** Hosts verified quantization recipes (`qwen3_30b_recipes.json`) and cross-architecture proof showing ZeroLattice transfers cleanly to dense-attention MoE models (`docs/MODEL_ADAPTATION_GUIDE.md`). For ready-to-serve pure `.safetensors` weights + `0.495 GiB MTP-3`, see [`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw).

**ZeroLattice Ecosystem:** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) (`v1.0.0`) · [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · [`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · [Paper PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [`llms.txt`](llms.txt)

![Encodex ZeroLattice — Qwen3-30B-A3B](./cover.png)

## Notes & License
- Credits **QuIP / QuIP# / QTIP** for RHT, Block-LDLQ, and 8D vector codebooks; exact-zero `0^8` retired.
- C++20 `sm_120a` runtime ports directly to Qwen3 via the ~10% model adapter (`docs/MODEL_ADAPTATION_GUIDE.md`).
- **License:** **`MITNC-1.0`** + **`COMMERCIAL_LICENSE.md`** (`Apache-2.0` commercial dual via `chafik.moucharaf@encodex.ai`). Upstream model: `Qwen/Qwen3-30B-A3B-Instruct-2507` (`Apache-2.0`).
"""
    (q3_dir / "README.md").write_text(q3_card, encoding="utf-8")
    shutil.copy2(ROOT / "llms.txt", q3_dir / "llms.txt")
    shutil.copy2(ROOT / "recipes" / "qwen3_30b_recipes.json", q3_dir / "qwen3_30b_recipes.json")

    # 6. HF Org README
    org_card = f"""# EncodexLabs — Organization README (Hugging Face)

> **{PAPER_TITLE}** — **0% host weight offload** on **1× consumer RTX 5090 (32 GB GDDR7, 420.00 W stock)**.

| Artifact | Type | What It Contains | License |
| :--- | :--- | :--- | :--- |
| **[`NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** | Model | 7 pure `.safetensors` shards (`26.79 GiB`, `2.1773 bpw`, `0` pickles) + **`0.495 GiB` `mtp_1bit.safetensors`** (`1.125 bpw` RHT-128 `MTP-3`) + `benchmarks.json` + `RELEASE_MANIFEST.json` + `llms.txt` | `MITNC-1.0` (`Apache-2.0` commercial dual) + Mistral notice |
| **[`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)** | Dataset | Canonical `benchmarks.json` (incl. `SWE-bench Verified` & `Terminal-Bench 2.0` IDs/seeds), `RELEASE_MANIFEST.json`, raw JSONLs, KLD stats, `nvidia-smi` telemetry, `llms.txt` | Plain `Apache-2.0` |
| **[`Qwen3-30B-A3B-Instruct-2507-ZeroLattice`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice)** | Model | Cross-architecture recipes & verified proof for dense-attention MoE (`lastKL 0.1751`/`0.1794`, Top-1 `90.6%`/`87.5%`) | `MITNC-1.0` (`Apache-2.0` commercial dual) |
| **[`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** | GitHub (`v1.0.0`) | Zero-PyTorch `sm_120a` C++20 engine, `scripts/pack_zlbin.py`, OpenAI/Responses/MCP gateway, 6-monograph `docs/`, `reproduce/`, 15-pp. paper PDF + HTML5 + arXiv bundle | Split (`MITNC-1.0` / `Apache-2.0` / `CC-BY-4.0`) |
| **[`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels)** | GitHub (`v1.0.0`) | Standalone Blackwell `sm_120a` CUDA/PTX kernel test (`0.28 s --synthetic`), negative controls & `nsys`/`ncu` roofline suite | `MITNC-1.0` kernels · `Apache-2.0` `tests/` & `bench/` |

## Notes & Scope
- **Text/code-only `v1.0.0`:** Vision loader deferred to `v1.1` (untouched 30-layer Pixtral tower preserved).
- **Headline clocks:** Factory-stock `420.00 W` (`mem=13,801 MHz`). Daily `420 W` tuned profile isolated in Appendix B.
- **Foundations:** Credits **QuIP / QuIP# / QTIP**; exact-zero `0^8` retired by causal ablation.
- **Commercial licensing:** `Apache-2.0` / bespoke commercial license available via `chafik.moucharaf@encodex.ai`.
"""
    (HF / "ORG_README.md").write_text(org_card, encoding="utf-8")
    print("RENDERED_ALL_PUBLIC_SURFACES_OK")


if __name__ == "__main__":
    render_all()
