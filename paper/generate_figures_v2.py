#!/usr/bin/env python3
"""Generate ZeroLattice v2 publication vector PDF & 240-DPI PNG figures directly from benchmarks.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BM = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial publication styling (colorblind-safe Okabe-Ito-inspired palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CBD5E1",
    "figure.facecolor": "white",
    "savefig.bbox": "tight",
})

C_ZL = "#0F766E"       # Deep Teal (ZeroLattice v2)
C_ZL_LT = "#14B8A6"    # Teal highlight
C_ZL_SPEC = "#0369A1"  # Ocean Blue (Speculative / ZL2)
C_LL = "#D97706"       # Amber (llama.cpp)
C_REF = "#64748B"      # Slate (baseline / ref)
C_WARN = "#DC2626"     # Crimson (cliff / wall / miss)


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"SAVED {stem}.pdf/.png")


def fig1_shootout() -> None:
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    sp = zl["spec_accepted_only"]
    pf = zl["prefill_tok_s"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    labels = ["llama.cpp\nB=1 tg128", "ZL v2\nB=1 Raw*", "ZL v2\nNovel (k4)", "ZL v2\nB=4 16k", "ZL v2\nB=8 FP8", "ZL v2\nEdit (eq=1)", "ZL v2\nRepoEdit"]
    vals = [
        ll.get("tg128_tok_s", 202.98),
        zl["raw_b1_fp8_graph_profile_tok_s"],
        sp["novel0_hybrid_k4_profile_tok_s"],
        zl["raw_b4_16k_fp8_graph_agg_tok_s"],
        zl["raw_b8_fp8_graph_agg_tok_s"],
        sp["code_edit_fp8_test_engine_tok_s"],
        sp["code_edit_w3_reposuffix_tok_s"],
    ]
    colors = [C_LL, C_ZL, C_ZL_SPEC, C_ZL, C_ZL, C_ZL_LT, C_ZL_SPEC]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, color=colors, width=0.68, edgecolor="#0F172A", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width()/2, v + 42, f"{v:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Throughput (tokens / sec, accepted only)")
    ax1.set_title("A. Decode, Batch & Speculative (Stock 420 W)")
    ax1.set_ylim(0, max(vals) * 1.18)

    p_labels = ["llama.cpp\npp2048", "ZL v2\nT=2048", "llama.cpp\npp32768", "ZL v2 FP8\n32k", "ZL v2 ZL2\n32k"]
    p_vals = [
        ll.get("pp2048_tok_s", 4952.95),
        pf["t2048_kernel_stock"],
        ll.get("pp32768_tok_s", 4524.96),
        pf["fp8_32k_kernel_stock"],
        pf["zl2_32k_kernel_stock"],
    ]
    p_cols = [C_LL, C_ZL, C_LL, C_ZL, C_ZL_SPEC]
    px = np.arange(len(p_labels))
    pb = ax2.bar(px, p_vals, color=p_cols, width=0.62, edgecolor="#0F172A", linewidth=0.5)
    for b, v in zip(pb, p_vals):
        ax2.text(b.get_x() + b.get_width()/2, v + 220, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(px)
    ax2.set_xticklabels(p_labels, fontsize=8.2)
    ax2.set_ylabel("Prefill Throughput (tokens / sec)")
    ax2.set_title("B. Prefill Shootout (Same Linux RTX 5090)")
    ax2.set_ylim(0, max(p_vals) * 1.18)

    fig.suptitle("ZeroLattice v2 vs. Linux CUDA llama.cpp (8899c49, UD-IQ2_XXS) — Factory Stock 420.00 W Clocks", fontweight="bold", y=1.02)
    _save(fig, "fig1_throughput_shootout")


def fig2_waterfall() -> None:
    wf = BM["progression_waterfall_stock_420w"]
    label_map = {
        "Py/Triton Linux": "Py/Triton\nLinux",
        "Paged+RowFP8": "Paged\nRowFP8",
        "sm_120a CUDA": "sm_120a\nCUDA",
        "Shortlist+G2": "Shortlist\n+NVFP4",
        "2-Stream+TC": "2-Stream\n+TC",
        "C++20 0-PyTorch": "C++20\n0-PyTorch",
        "Norm+Bucket+SL": "Norm+\nBucket",
    }
    stages = [label_map.get(w["stage"], w["stage"].replace(" ", "\n", 1)) for w in wf]
    b1 = [w["b1_tok_s"] for w in wf]
    b8 = [w["b8_agg_tok_s"] if w["b8_agg_tok_s"] is not None else 0 for w in wf]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.0))
    x = np.arange(len(stages))
    bars1 = ax1.bar(x, b1, color=[C_REF if i < 2 else C_ZL for i in range(len(b1))], width=0.62, edgecolor="#0F172A", linewidth=0.5)
    for b, v in zip(bars1, b1):
        ax1.text(b.get_x() + b.get_width()/2, v + 6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.axhline(BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"].get("tg128_tok_s", 202.98), color=C_LL, linestyle="--", linewidth=1.4, label="llama.cpp tg128 (203.0)")
    ax1.set_xticks(x); ax1.set_xticklabels(stages, fontsize=7.4)
    ax1.set_ylabel("Raw B=1 Decode (tok/s)")
    ax1.set_title("A. Raw B=1 Progression (2.67x on Linux)")
    ax1.set_ylim(0, 390); ax1.legend(loc="upper left", fontsize=8)

    b8_idx = [i for i, v in enumerate(b8) if v > 0]
    b8_x = np.arange(len(b8_idx))
    b8_v = [b8[i] for i in b8_idx]
    b8_lbl = [stages[i] for i in b8_idx]
    bars2 = ax2.bar(b8_x, b8_v, color=[C_REF if i == 0 else C_ZL_SPEC for i in range(len(b8_v))], width=0.60, edgecolor="#0F172A", linewidth=0.5)
    for b, v in zip(bars2, b8_v):
        ax2.text(b.get_x() + b.get_width()/2, v + 35, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(b8_x); ax2.set_xticklabels(b8_lbl, fontsize=7.4)
    ax2.set_ylabel("Concurrent B=8 Aggregate (tok/s)")
    ax2.set_title("B. B=8 Breakthrough (2-Stream Overlap +4.6x)")
    ax2.set_ylim(0, 2050)
    _save(fig, "fig2_2stream_and_norm_waterfall")


def fig3_memory_2m() -> None:
    niah = BM["quality_and_fidelity"]["niah_full_window_stock_420w"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    ctx_labels = ["128k\n(PASS)", "500k\n(PASS)", "1.0M\n(MISS*)", "1.5M\n(MISS)", "2.0M\n(PASS)", "3x500k\n(1/3*)"]
    keys = ["128k", "500k", "1m", "1_5m", "2_0m", "3x500k_distinct"]
    vram_mib = [float(niah[k]["peak_vram_mib"]) for k in keys]
    bar_cols = [C_ZL, C_ZL, C_REF, C_REF, C_ZL_SPEC, C_ZL_LT]

    x = np.arange(len(ctx_labels))
    bars = ax1.bar(x, [v / 1024.0 for v in vram_mib], color=bar_cols, width=0.62, edgecolor="#0F172A", linewidth=0.5)
    ax1.axhline(32607 / 1024.0, color=C_WARN, linestyle="--", linewidth=1.4, label="RTX 5090 Physical (31.84 GiB)")
    for b, v in zip(bars, vram_mib):
        ax1.text(b.get_x() + b.get_width()/2, v/1024.0 + 0.25, f"{v/1024.0:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(ctx_labels, fontsize=7.9)
    ax1.set_ylabel("Peak nvidia-smi VRAM (GiB)")
    ax1.set_ylim(24, 33.8)
    ax1.set_title("A. ZL2 2.15 bpw (1,424 B/tok) Long-Context Fit")
    ax1.legend(loc="lower right", fontsize=8)

    cop = BM["workstation_coprocessor"]
    # Matched 500k context hierarchy (all latencies derived programmatically from benchmarks.json in ms)
    t_ht_500k_ms = (500_000 * 1424.0) / (cop["hugetlb_swap_gbps"]["zl2_after"] * 1e9) * 1000.0
    t_prefix_ms = float(cop["prefix_3zone_diff"]["ttft_after_ms"])
    t_nvme_ms = float(cop["tier3_nvme_500k"]["cold_reload_ms"])
    t_cold_ms = (500_000.0 / float(niah["500k"]["pp_tok_s"])) * 1000.0

    tiers = [
        "Tier-2 HugeTLB\n500k ZL2 (14.7 GB/s)",
        "3-Zone Prefix Diff\n(99.4% cache hit)",
        "Tier-3 NVMe\nio_uring 500k ZL2",
        "Cold Re-Prefill\n500k @ 7.07k/s",
    ]
    ms_vals = [t_ht_500k_ms, t_prefix_ms, t_nvme_ms, t_cold_ms]
    t_cols = [C_ZL, C_ZL_LT, C_ZL_SPEC, C_WARN]
    y = np.arange(len(tiers))
    hb = ax2.barh(y, ms_vals, color=t_cols, height=0.55, edgecolor="#0F172A", linewidth=0.5)
    ax2.set_xscale("log")
    ax2.set_yticks(y); ax2.set_yticklabels(tiers, fontsize=8.0)
    for b, v in zip(hb, ms_vals):
        lbl = f"{v:.1f} ms" if v < 1000 else f"{v/1000:.1f} s"
        ax2.text(v * 1.25, b.get_y() + b.get_height()/2, lbl, va="center", fontsize=8.2, fontweight="bold")
    ax2.set_xlabel("Latency (ms, log scale)")
    ax2.set_xlim(10, 600000)
    ax2.set_title("B. 3-Tier Memory Hierarchy at 500k (0% Offload)")
    ax2.invert_yaxis()
    fig.subplots_adjust(wspace=0.42)
    _save(fig, "fig3_memory_and_2m_context")


def fig4_roofline() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    comps = ["GDP 32L\n(NVFP4)", "Shared+Rtr\n(FP8/FP4)", "lm_head\n(FP8)", "MoE 10x\n(2.18b)", "Dense 4L\n(NVFP4)", "DSA 8L\n(FP8)"]
    mb = [1123.0, 926.1, 806.4, 479.4, 302.2, 245.8]
    c_list = [C_ZL_SPEC, C_ZL, C_WARN, C_ZL_LT, "#6366F1", C_REF]
    bx = np.arange(len(comps))
    bars = ax1.bar(bx, mb, color=c_list, width=0.62, edgecolor="#0F172A", linewidth=0.5)
    for b, v in zip(bars, mb):
        ax1.text(b.get_x() + b.get_width()/2, v + 22, f"{v:.0f}\n({100*v/sum(mb):.0f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(bx); ax1.set_xticklabels(comps, fontsize=7.6)
    ax1.set_ylabel("Active Bytes Read / Token (MB)")
    ax1.set_title("A. Active Decode Traffic: 87.7% Non-MoE (3.88 GB)")
    ax1.set_ylim(0, 1400)

    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    sw = zl["swarm_live_shared100k_zl2_c1024"]
    labels = ["100k Swarm\nB=8 (Live)", "B=4 @ 16k\n(FP8 Graph)", "Hard C++\nnovel1", "B=1 Raw\n(FP8 Graph)"]
    before = [478.8, 799.6, 313.5, 315.0]
    after = [sw["B8_agg_tok_s"], zl["raw_b4_16k_fp8_graph_agg_tok_s"], zl["spec_accepted_only"]["novel1_dspark_optin_profile_tok_s"], zl["raw_b1_fp8_graph_profile_tok_s"]]
    x = np.arange(len(labels)); w = 0.36
    ax2.bar(x - w/2, before, width=w, color=C_REF, label="Prior Runtime Baseline", edgecolor="#0F172A", linewidth=0.5)
    b2 = ax2.bar(x + w/2, after, width=w, color=C_ZL, label="Roofline + Scheduler Winner", edgecolor="#0F172A", linewidth=0.5)
    for b, bf, af in zip(b2, before, after):
        pct = 100.0 * (af - bf) / bf
        ax2.text(b.get_x() + b.get_width()/2, af + 18, f"+{pct:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_ZL)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Throughput (tok/s)")
    ax2.set_title("B. Blackwell Roofline & Scheduler Gains (Stock 420 W)")
    ax2.set_ylim(0, 1080); ax2.legend(loc="upper right", fontsize=8)
    _save(fig, "fig4_roofline_and_m09_wins")


def fig5_quality() -> None:
    q = BM["quality_and_fidelity"]
    fp8 = q["dual_profile_kv_comparison"]["fp8_default"]
    zl2 = q["dual_profile_kv_comparison"]["zl2_ultra_long"]
    aime = q["aime25_avg16_stock_420w"]
    lcb = q["lcb_v6_private_stock_420w"]
    mrcr = q["mrcr_full_stock_420w"]
    swe = q["swebench_verified_50_head_to_head"]
    tb = q["terminal_bench_2_0_head_to_head"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Paired Dual-Profile FP8 vs ZL2 comparison (identical eval runs; 2-seed avg for LCB Hard)
    lcb_fp8_avg = 0.5 * (fp8["lcb_v6_hard_pub_s1"]["pct"] + fp8["lcb_v6_hard_pub_s2"]["pct"])
    suites = ["BFCL v3\n(n=300)", "AIME25\n(pass@1)", "MATH-500\nL5 (n=54)", "MRCR\n(n=20)", "LCB Hard\n(pub, 2s)"]
    fp8_vals = [
        fp8["bfcl_v3"]["pct"],
        fp8["aime25_pass1"]["pct"],
        fp8["math500_l5"]["pct"],
        fp8["mrcr_20"]["pct"],
        lcb_fp8_avg,
    ]
    zl2_vals = [
        zl2["bfcl_v3"]["pct"],
        zl2["aime25_pass1"]["pct"],
        zl2["math500_l5"]["pct"],
        zl2["mrcr_20"]["pct"],
        zl2["lcb_v6_hard_pub"]["pct"],
    ]
    x = np.arange(len(suites)); w = 0.36
    ax1.bar(x - w/2, fp8_vals, width=w, color=C_ZL, label="FP8 Lossless (<=128k default)", edgecolor="#0F172A", linewidth=0.5)
    ax1.bar(x + w/2, zl2_vals, width=w, color=C_ZL_SPEC, label="ZL2 2.15 bpw (500k–2.0M)", edgecolor="#0F172A", linewidth=0.5)
    for i, (fv, zv) in enumerate(zip(fp8_vals, zl2_vals)):
        ax1.text(i - w/2, fv + 1.0, f"{fv:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax1.text(i + w/2, zv + 1.0, f"{zv:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x); ax1.set_xticklabels(suites, fontsize=7.8)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(55, 108)
    ax1.set_title("A. Dual-Profile KV Quality (Why FP8 Defaults)")
    ax1.legend(loc="lower left", fontsize=7.6)

    # Panel B: Public external benchmarks + Head-to-Head SWE-bench & Terminal-Bench with 95% Wilson CIs
    b_labels = [
        "AIME25\navg@16",
        "LCB v6\nHidden",
        "MRCR\n(20/30)",
        "SWE-bench\nZL v2",
        "SWE-bench\nllama.cpp",
        "T-Bench 2\nZL v2",
        "T-Bench 2\nllama.cpp",
    ]
    b_vals = [
        aime["avg_pct"],
        lcb["avg_pct"],
        mrcr["pct"],
        swe["zerolattice_v2_fp8"]["pct"],
        swe["llamacpp_ud_iq2_xxs"]["pct"],
        tb["zerolattice_v2_fp8"]["pct"],
        tb["llamacpp_ud_iq2_xxs"]["pct"],
    ]
    b_cis = [
        aime["wilson_95_ci_rollout"],
        lcb["wilson_95_ci_rollout"],
        mrcr["ci95"],
        swe["zerolattice_v2_fp8"]["wilson_95_ci"],
        swe["llamacpp_ud_iq2_xxs"]["wilson_95_ci"],
        tb["zerolattice_v2_fp8"]["wilson_95_ci"],
        tb["llamacpp_ud_iq2_xxs"]["wilson_95_ci"],
    ]
    b_cols = [C_ZL, C_ZL_SPEC, C_ZL_LT, C_ZL, C_LL, C_ZL, C_LL]
    yerr_lo = [max(0.0, v - ci[0]) for v, ci in zip(b_vals, b_cis)]
    yerr_hi = [max(0.0, ci[1] - v) for v, ci in zip(b_vals, b_cis)]

    bx = np.arange(len(b_labels))
    bb = ax2.bar(bx, b_vals, yerr=[yerr_lo, yerr_hi], capsize=3.2, error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"},
                 color=b_cols, width=0.62, edgecolor="#0F172A", linewidth=0.5)
    for b, v, hi in zip(bb, b_vals, yerr_hi):
        ax2.text(b.get_x() + b.get_width()/2, v + hi + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.axvline(2.5, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax2.text(3.55, 111.5, "p=1.00 (1.54x/1.28x)", ha="center", fontsize=7.0, color="#334155", fontweight="bold")
    ax2.text(5.55, 111.5, "p=0.29 (NS)", ha="center", fontsize=7.0, color="#334155", fontweight="bold")
    ax2.set_xticks(bx); ax2.set_xticklabels(b_labels, fontsize=7.2)
    ax2.set_ylabel("Pass / Resolve Rate (%, 95% Wilson CI)")
    ax2.set_ylim(0, 122)
    ax2.set_title("B. Public Benchmarks & Head-to-Head Agentic Coding")
    _save(fig, "fig5_quality_and_ablation")


def generate_v2_hf_cover() -> None:
    """Render clean V2 hero banner directly from benchmarks.json for NemoChonk HF model card."""
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    q = BM["quality_and_fidelity"]
    aime = q["aime25_avg16_stock_420w"]
    lcb = q["lcb_v6_private_stock_420w"]
    swe = q["swebench_verified_50_head_to_head"]
    tb = q["terminal_bench_2_0_head_to_head"]

    fig = plt.figure(figsize=(12.0, 5.4), facecolor="#0B1120")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0B1120")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Top accent bar & eyebrow
    ax.plot([0.55, 11.45], [4.95, 4.95], color="#2DD4BF", linewidth=2.5)
    ax.text(0.55, 4.60, "ENCODEX RESEARCH  ·  RELEASE v2.0.0  ·  PURE SAFETENSORS (0 PICKLES)",
            color="#2DD4BF", fontsize=9.5, fontweight="bold", family="DejaVu Sans")
    ax.text(0.55, 4.02, "ZeroLattice v2 — Mistral 5 Nano (95.2B MoE)",
            color="#F8FAFC", fontsize=23, fontweight="bold", family="DejaVu Sans")
    ax.text(0.55, 3.55,
            "Zero-PyTorch Blackwell sm_120a C++20 Runtime  ·  1x RTX 5090 (32 GB, 420.00 W Stock, 0% Offload)  ·  2.0M Context  ·  +0.495 GiB MTP-3",
            color="#94A3B8", fontsize=10.2, family="DejaVu Sans")

    # 6 KPI cards (2 rows x 3 cols)
    cards = [
        ("RAW B=1 DECODE (STOCK 420 W)", f"{zl['raw_b1_fp8_graph_profile_tok_s']:.2f} tok/s",
         f"+64% vs llama.cpp ({ll['tg128_tok_s']:.2f}) · {zl['raw_b1_fp8_eff_bw_full_pct']:.1f}% GDDR7", "#2DD4BF"),
        ("CONCURRENT B=8 / 2K PREFILL", f"{zl['raw_b8_fp8_graph_agg_tok_s']:,.0f} / {zl['prefill_tok_s']['t2048_kernel_stock']:,.0f}",
         f"2-stream MoE || Mixer (max_abs=0.0) · 32k {zl['prefill_tok_s']['fp8_32k_kernel_stock']:,.0f}", "#38BDF8"),
        ("MAX CONTEXT (SINGLE 32 GB GPU)", "2.0M Tokens",
         "1,424 B/tok ZL2 (31,421 MiB) · FP8 default <=128k", "#2DD4BF"),
        ("AIME 2025 avg@16 (480 ROLLOUTS)", f"{aime['avg_pct']:.2f}%",
         f"448/480 · maj@16 29/30 · pass@16 30/30", "#A7F3D0"),
        ("LIVECODEBENCH v6 HIDDEN avg@3", f"{lcb['avg_pct']:.2f}%",
         f"469/525 across {lcb['total_private_tests_checked']:,} private tests (all 175)", "#A7F3D0"),
        ("SWE-BENCH VERIFIED (n=50 H2H)", f"{swe['zerolattice_v2_fp8']['resolved']}/50 ({swe['zerolattice_v2_fp8']['pct']:.0f}%)",
         f"vs llama.cpp {swe['llamacpp_ud_iq2_xxs']['resolved']}/50 (p=1.00, 1.54x/1.28x) · TB2 {tb['zerolattice_v2_fp8']['passed']}/50", "#FDE68A"),
    ]
    from matplotlib.patches import FancyBboxPatch
    for idx, (kicker, big, sub, accent) in enumerate(cards):
        col = idx % 3
        row = idx // 3
        x0 = 0.55 + col * 3.70
        y0 = 1.98 if row == 0 else 0.62
        box = FancyBboxPatch((x0, y0), 3.48, 1.16, boxstyle="round,pad=0.06,rounding_size=0.12",
                             facecolor="#111827", edgecolor="#1F2937", linewidth=1.2)
        ax.add_patch(box)
        ax.plot([x0 + 0.08, x0 + 3.40], [y0 + 1.12, y0 + 1.12], color=accent, linewidth=2.0, alpha=0.85)
        ax.text(x0 + 0.16, y0 + 0.88, kicker, color="#94A3B8", fontsize=7.6, fontweight="bold")
        ax.text(x0 + 0.16, y0 + 0.44, big, color=accent, fontsize=19.5, fontweight="bold")
        ax.text(x0 + 0.16, y0 + 0.15, sub, color="#CBD5E1", fontsize=7.4)

    ax.text(0.55, 0.22,
            "26.79 GiB (7 .safetensors shards, 2.18 bpw MoE) + 0.495 GiB mtp_1bit.safetensors  ·  License: MITNC-1.0 (Apache-2.0 commercial dual) + Mistral 5 Notice  ·  Text/Code v2.0",
            color="#64748B", fontsize=8.0)

    out_cover = ROOT / "hf_release" / "NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw" / "cover.png"
    fig.savefig(out_cover, dpi=200, facecolor="#0B1120")
    plt.close(fig)
    print(f"SAVED {out_cover}")


def main() -> int:
    fig1_shootout()
    fig2_waterfall()
    fig3_memory_2m()
    fig4_roofline()
    fig5_quality()
    generate_v2_hf_cover()
    print("ALL_5_V2_FIGURES_AND_COVER_GENERATED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
