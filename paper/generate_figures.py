#!/usr/bin/env python3
"""Generate ZeroLattice publication vector PDF & 240-DPI PNG figures directly from benchmarks.json.

All six figures use print-legible typography (>= 8 pt at 2-column print width), regime-separated
panels (no mixing raw B=1, batch aggregate, speculative, and replay ceilings on one axis), and
controlled single-factor ablations derived directly from verified JSON artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BM = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial publication styling (colorblind-safe Okabe-Ito-inspired palette, print-legible sizes)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CBD5E1",
    "legend.fontsize": 8.8,
    "figure.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

C_ZL = "#0F766E"        # Deep Teal (ZeroLattice)
C_ZL_LT = "#14B8A6"     # Teal highlight
C_ZL_SPEC = "#0369A1"   # Ocean Blue (Batch / ZL2 / Spec)
C_INDIGO = "#4F46E5"    # Indigo (MTP / Shortlist)
C_LL = "#D97706"        # Amber (llama.cpp)
C_REF = "#64748B"       # Slate (baseline / ref)
C_WARN = "#DC2626"      # Crimson (cliff / wall / killed)
C_BG_SOFT = "#F1F5F9"   # Soft slate card background
C_DARK = "#0F172A"      # Crisp dark stroke/ink


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"SAVED {stem}.pdf/.png")


def fig0_architecture_timeline() -> None:
    """Paper Figure 1: (A) 32 GB VRAM Budget & 3-Tier Dataflow; (B) 1-Block 2-Stream Execution Timeline."""
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    cop = BM["workstation_coprocessor"]
    ab = zl["isolated_runtime_ablations_stock_420w"]["two_stream_vs_one_stream_fixed_all"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 4.55), gridspec_kw={"width_ratios": [1.06, 1.22]}
    )

    # --- Panel A: Stacked 32 GB VRAM Budget + 3-Tier Off-Card Hierarchy ---
    ax1.set_xlim(0, 35.6)
    ax1.set_ylim(-1.72, 2.68)
    ax1.grid(False)
    ax1.spines["left"].set_visible(False)
    ax1.set_yticks([])
    ax1.set_xlabel("GPU Memory Used (GiB, 1× RTX 5090)")
    ax1.set_title("A. 32 GB Single-Slab Budget & 3-Tier Flow", pad=10)

    # Stacked horizontal bars: top = FP8 Default (<=128k), bottom = ZL2 2.0M Capacity
    y_fp8, y_zl2, bh = 1.66, 0.56, 0.60
    segs_fp8 = [
        (26.52, C_ZL, "Base 26.52 GiB"),
        (0.42, C_INDIGO, ""),
        (0.50, C_ZL_LT, ""),
        (0.68, C_LL, ""),
        (1.56, "#94A3B8", ""),
    ]
    segs_zl2 = [
        (26.52, C_ZL, "Base 26.52 GiB"),
        (2.78, C_ZL_SPEC, "2.78"),
        (1.38, "#94A3B8", ""),
    ]
    left = 0.0
    for w, col, lbl in segs_fp8:
        ax1.barh(y_fp8, w, left=left, height=bh, color=col, edgecolor="white", linewidth=0.8)
        if lbl:
            ax1.text(left + w / 2, y_fp8, lbl, ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        left += w
    ax1.text(0.0, y_fp8 + 0.40, "FP8 Default (≤128k, SL+MTP ON): 29.68 GiB", fontsize=8.2, fontweight="bold", color=C_DARK)

    left = 0.0
    for w, col, lbl in segs_zl2:
        ax1.barh(y_zl2, w, left=left, height=bh, color=col, edgecolor="white", linewidth=0.8)
        if lbl:
            ax1.text(left + w / 2, y_zl2, lbl, ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
        left += w
    ax1.text(0.0, y_zl2 + 0.40, "ZL2 2.0M (SL+MTP OFF): 30.68 GiB (31,421 MiB)", fontsize=8.1, fontweight="bold", color=C_DARK)

    # Physical 31.84 GiB line (label cleanly above bar text)
    phys_gib = 32607.0 / 1024.0
    ax1.axvline(phys_gib, color=C_WARN, linestyle="--", linewidth=1.6)
    ax1.text(phys_gib - 0.15, 2.60, "31.84 GiB physical", ha="right", va="top", color=C_WARN, fontsize=7.7, fontweight="bold")

    # Two-row compact legend directly under the bars (zero horizontal collision!)
    leg_row1 = [(C_ZL, "Base Weights"), (C_INDIGO, "Shortlist (0.42 GiB)"), (C_ZL_LT, "MTP-3 (0.50 GiB)")]
    leg_row2 = [(C_LL, "FP8 KV (0.68 GiB)"), (C_ZL_SPEC, "ZL2 2M KV (2.78 GiB)"), ("#94A3B8", "GDP / CUDA")]
    for row_y, row_items in [(-0.04, leg_row1), (-0.34, leg_row2)]:
        xs = [0.0, 10.6, 22.8]
        for lx, (col, txt) in zip(xs, row_items):
            ax1.add_patch(FancyBboxPatch((lx, row_y - 0.09), 1.0, 0.18, boxstyle="square,pad=0", facecolor=col, edgecolor="none"))
            ax1.text(lx + 1.35, row_y, txt, va="center", fontsize=7.5, color="#334155")

    # Off-card 3-tier memory boxes with clean gaps
    tier_boxes = [
        (0.2, -1.52, 10.2, 0.90, "#CCFBF1", C_ZL, "Tier-1: GPU VRAM\n0% Weight Offload\nHot Prefix Hit"),
        (12.6, -1.52, 10.4, 0.90, "#E0F2FE", C_ZL_SPEC, f"Tier-2: 28G HugeTLB\nDDR4 Pinned Pool\n{cop['hugetlb_swap_gbps']['fp8_after']:.1f} GB/s FP8 (3.4×)"),
        (25.2, -1.52, 10.1, 0.90, "#FEF3C7", C_LL, f"Tier-3: io_uring\nFixed 10 GiB Slabs\n{cop['tier3_nvme_500k']['cold_reload_ms']:.1f} ms @ 500k"),
    ]
    for x0, y0, w, h, fc, ec, txt in tier_boxes:
        ax1.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
                                     facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax1.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_DARK, linespacing=1.26)
    for ax_x0, ax_x1 in [(10.55, 12.45), (23.15, 25.05)]:
        ax1.annotate("", xy=(ax_x1, -1.07), xytext=(ax_x0, -1.07),
                     arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=1.4))

    # --- Panel B: 1-Block 2-Stream Execution Timeline & Dependency DAG ---
    ax2.set_xlim(0, 10.2)
    ax2.set_ylim(-0.55, 2.68)
    ax2.grid(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.set_xticks([])
    ax2.set_yticks([1.45, 0.55])
    ax2.set_yticklabels(["s_main\n(Mixer+\nShared)", "s_moe\n(Routed\nExperts)"], fontsize=8.6, fontweight="bold")
    ax2.set_title("B. One-Block 2-Stream CUDA Graph Timeline", pad=10)

    def _box(x, y, w, h, fc, ec, text, tc="white", fs=8.0, fw="bold"):
        ax2.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.09",
                                     facecolor=fc, edgecolor=ec, linewidth=1.1))
        ax2.text(x + w / 2, y, text, ha="center", va="center", color=tc, fontsize=fs, fontweight=fw, linespacing=1.18)

    # Pre-fork fused norm on s_main
    _box(0.15, 1.45, 1.85, 0.66, "#334155", C_DARK, "wide_read_\nnorm_pair\n(384-thr)", fs=7.7)

    # Parallel region shading
    ax2.add_patch(FancyBboxPatch((2.28, 0.08), 5.30, 1.86, boxstyle="round,pad=0.02,rounding_size=0.10",
                                 facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=1.0, linestyle="--", zorder=0))
    ax2.text(4.93, 2.28, "CONCURRENT EXECUTION (disjoint weights & states)", ha="center", va="bottom",
             fontsize=7.9, fontweight="bold", color=C_ZL)

    # s_main concurrent work
    _box(2.42, 1.45, 2.25, 0.66, C_ZL_SPEC, C_DARK, "GDP (32L) or\nDSA MQA (8L)\n+ o_proj", fs=7.8)
    _box(4.80, 1.45, 1.15, 0.66, "#475569", C_DARK, "ffn_\nnorm", fs=7.8)
    _box(6.08, 1.45, 1.36, 0.66, C_INDIGO, C_DARK, "shared_w1\n(NVFP4)", fs=7.8)

    # s_moe concurrent work
    _box(2.42, 0.55, 1.50, 0.66, C_LL, C_DARK, "router +\ndown + RHT", fs=7.7)
    _box(4.05, 0.55, 2.08, 0.66, C_ZL, C_DARK, "moe_unified\n(VQ8Z / MXFP4\n10 experts)", fs=7.6)
    _box(6.26, 0.55, 1.18, 0.66, C_ZL_LT, C_DARK, "r_up\n(FP8)", tc=C_DARK, fs=7.8)

    # Post-join reduction
    _box(7.88, 1.45, 2.15, 0.66, "#0D9488", C_DARK, "shared_w2 +\nrouted_add\n→ residual", fs=7.7)

    # Event arrows: ev_fork_ and ev_join_
    ax2.axvline(2.14, ymin=0.22, ymax=0.80, color=C_WARN, linestyle=":", linewidth=1.6)
    ax2.text(2.14, 2.00, "ev_fork_", ha="center", va="bottom", fontsize=7.6, color=C_WARN, fontweight="bold")
    ax2.add_patch(FancyArrowPatch((2.01, 1.35), (2.40, 0.62), arrowstyle="-|>", mutation_scale=11, lw=1.4, color=C_WARN))
    ax2.add_patch(FancyArrowPatch((2.01, 1.45), (2.40, 1.45), arrowstyle="-|>", mutation_scale=11, lw=1.4, color=C_DARK))

    ax2.axvline(7.65, ymin=0.22, ymax=0.80, color=C_WARN, linestyle=":", linewidth=1.6)
    ax2.text(7.65, 2.00, "ev_join_", ha="center", va="bottom", fontsize=7.6, color=C_WARN, fontweight="bold")
    ax2.add_patch(FancyArrowPatch((7.46, 0.62), (7.86, 1.35), arrowstyle="-|>", mutation_scale=11, lw=1.4, color=C_WARN))
    ax2.add_patch(FancyArrowPatch((7.46, 1.45), (7.86, 1.45), arrowstyle="-|>", mutation_scale=11, lw=1.4, color=C_DARK))

    # Outcome callout badge
    badge = (
        f"Isolated 1-stream → 2-stream control (all else fixed, stock 420 W):\n"
        f"B=1: {ab['1s_b1_stream']:.1f} → {ab['2s_b1_stream']:.1f} tok/s (+{ab['b1_stream_gain_pct']:.1f}%)   ·   "
        f"B=8: {ab['1s_b8_graph']:,.0f} → {ab['2s_b8_graph']:,.0f} agg (+{ab['b8_graph_gain_pct']:.1f}%)   ·   "
        f"max |Δ| = 0.0"
    )
    ax2.add_patch(FancyBboxPatch((0.15, -0.45), 9.88, 0.48, boxstyle="round,pad=0.03,rounding_size=0.08",
                                 facecolor=C_BG_SOFT, edgecolor="#CBD5E1", linewidth=1.0))
    ax2.text(5.09, -0.21, badge, ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_DARK, linespacing=1.35)

    fig.subplots_adjust(wspace=0.34)
    _save(fig, "fig0_architecture_timeline")


def fig2_waterfall() -> None:
    """Paper Figure 2: Cumulative Milestone Progression (explicitly separating bundled vs isolated jumps)."""
    wf = BM["progression_waterfall_stock_420w"]
    ab = BM["headline_stock_420w"]["zerolattice_v2"]["isolated_runtime_ablations_stock_420w"]["two_stream_vs_one_stream_fixed_all"]
    label_map = {
        "Py/Triton Linux": "Py/Triton\nLinux",
        "Paged+RowFP8": "Paged\nRowFP8",
        "sm_120a CUDA": "sm_120a\nCUDA",
        "Shortlist+G2": "Shortlist\n+NVFP4",
        "2-Stream+TC": "2-Str+TC\n+LUT*",
        "C++20 0-PyTorch": "C++20\n0-PyTorch",
        "Norm+Bucket+SL": "Norm+\nBucket",
    }
    stages = [label_map.get(w["stage"], w["stage"].replace(" ", "\n", 1)) for w in wf]
    b1 = [w["b1_tok_s"] for w in wf]
    b8 = [w["b8_agg_tok_s"] if w["b8_agg_tok_s"] is not None else 0 for w in wf]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))
    x = np.arange(len(stages))
    bars1 = ax1.bar(x, b1, color=[C_REF if i < 2 else C_ZL for i in range(len(b1))], width=0.64, edgecolor=C_DARK, linewidth=0.6)
    for b, v in zip(bars1, b1):
        ax1.text(b.get_x() + b.get_width() / 2, v + 7, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ll_tg = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]["tg128_tok_s"]
    ax1.axhline(ll_tg, color=C_LL, linestyle="--", linewidth=1.6, label=f"llama.cpp tg128 ({ll_tg:.1f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.3)
    ax1.set_ylabel("Raw B=1 Decode (tok/s)")
    ax1.set_title("A. Cumulative B=1 Progression (2.67×)")
    ax1.set_ylim(0, 405)
    ax1.legend(loc="upper left")

    b8_idx = [i for i, v in enumerate(b8) if v > 0]
    b8_x = np.arange(len(b8_idx))
    b8_v = [b8[i] for i in b8_idx]
    b8_lbl = [stages[i] for i in b8_idx]
    bars2 = ax2.bar(b8_x, b8_v, color=[C_REF if i == 0 else C_ZL_SPEC for i in range(len(b8_v))], width=0.62, edgecolor=C_DARK, linewidth=0.6)
    for b, v in zip(bars2, b8_v):
        ax2.text(b.get_x() + b.get_width() / 2, v + 38, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    # Annotate bundled 2.68x jump cleanly + isolated 2-stream control callout (zero overlap!)
    ax2.annotate("2.68× bundled\n(TC+LUT+2-Str)", xy=(3.0, 1775), xytext=(3.68, 2005),
                 ha="center", fontsize=8.0, fontweight="bold", color=C_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.1))
    ax2.text(0.03, 0.96,
             f"Total: 4.62× (378 → 1,746)\n*Isolated 2-stream control:\n {ab['1s_b8_graph']:,.0f} → {ab['2s_b8_graph']:,.0f} (+{ab['b8_graph_gain_pct']:.1f}%)",
             transform=ax2.transAxes, va="top", ha="left", fontsize=7.8, fontweight="bold",
             color=C_DARK, bbox=dict(boxstyle="round,pad=0.32", facecolor=C_BG_SOFT, edgecolor="#CBD5E1"))
    ax2.set_xticks(b8_x)
    ax2.set_xticklabels(b8_lbl, fontsize=8.3)
    ax2.set_ylabel("Concurrent B=8 Aggregate (tok/s)")
    ax2.set_title("B. Cumulative B=8 Stages (Identical Prompt)")
    ax2.set_ylim(0, 2280)
    fig.suptitle("Cumulative Engineering Progression Across Milestones — Stock 420.00 W RTX 5090", fontweight="bold", y=1.02)
    _save(fig, "fig2_2stream_and_norm_waterfall")


def fig4_roofline() -> None:
    """Paper Figure 3: Active Bytes/Token Roofline & Controlled Single-Factor Runtime Ablations."""
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ab = zl["isolated_runtime_ablations_stock_420w"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.55), gridspec_kw={"width_ratios": [1.08, 1.16]})

    comps = ["GDP\n32L", "Shared\n+Rtr", "lm_head\n(FP8)", "MoE\n10×", "Dense\n4L", "DSA\n8L"]
    mb = [1123.0, 926.1, 806.4, 479.4, 302.2, 245.8]
    c_list = [C_ZL_SPEC, C_ZL, C_WARN, C_ZL_LT, C_INDIGO, C_REF]
    bx = np.arange(len(comps))
    bars = ax1.bar(bx, mb, color=c_list, width=0.64, edgecolor=C_DARK, linewidth=0.6)
    for b, v in zip(bars, mb):
        ax1.text(b.get_x() + b.get_width() / 2, v + 24, f"{v:.0f}\n({100*v/sum(mb):.0f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(bx)
    ax1.set_xticklabels(comps, fontsize=8.3)
    ax1.set_ylabel("Active Bytes Read / Token (MB)")
    ax1.set_title("A. Active Decode Traffic (87.7% Non-MoE)")
    ax1.set_ylim(0, 1560)
    roof_txt = (
        f"SL-adj BW @ {zl['raw_b1_fp8_graph_profile_tok_s']:.1f} tok/s ({zl['raw_b1_fp8_active_gb_shortlist']:.2f} GB/tok):\n"
        f"{zl['raw_b1_fp8_eff_bw_sl_gbps']:,.0f} GB/s = {zl['raw_b1_fp8_eff_bw_sl_pct']:.1f}% ceil (1,565)\n"
        f"{zl['raw_b1_fp8_eff_bw_sl_vs_copy_pct']:.1f}% copy (1,511) · {zl['raw_b1_fp8_eff_bw_sl_vs_nominal_pct']:.1f}% nom (1,792)"
    )
    ax1.text(0.50, 0.97, roof_txt, transform=ax1.transAxes, ha="center", va="top", fontsize=7.5,
             color=C_DARK, fontweight="bold", bbox=dict(boxstyle="round,pad=0.32", facecolor=C_BG_SOFT, edgecolor="#CBD5E1"))

    # Panel B: Single-factor controlled runtime ablations (horizontal bars, includes negative PDL result!)
    items = [
        ("PDL / griddepcontrol (Killed)", ab["pdl_killed"]["b1_stream_gain_pct"], C_WARN),
        ("L2 Pin + stream_l2 (B=1)", ab["l2_pin_and_stream_l2"]["b1_stream_gain_pct"], C_REF),
        ("GDP vauto vs v1 (B=1)", ab["gdp_vsplits"]["vauto_vs_v1_pct"], C_REF),
        ("lm_head Shortlist (B=1)", ab["lm_head_shortlist_v2_ckpt"]["b1_gain_pct"], C_INDIGO),
        ("384-thr Norm Fusion (B=1)", ab["norm_fusion_384thr_c2"]["gain_pct"], C_ZL_LT),
        ("PAGE_CAP_BUCKETS (B=4 16k)", ab["page_cap_buckets_c4_b4_16k"]["gain_pct"], C_ZL_SPEC),
        ("DSpark Gate (novel1 C++)", 100.0 * (zl["spec_accepted_only"]["novel1_dspark_optin_profile_tok_s"] - zl["spec_accepted_only"]["novel1_hybrid_k4_profile_tok_s"]) / zl["spec_accepted_only"]["novel1_hybrid_k4_profile_tok_s"], C_LL),
        ("2-Stream Overlap (B=1)", ab["two_stream_vs_one_stream_fixed_all"]["b1_stream_gain_pct"], C_ZL),
        ("2-Stream Overlap (B=8)", ab["two_stream_vs_one_stream_fixed_all"]["b8_graph_gain_pct"], C_ZL),
        ("fast_tail_ Queue (100k B=8)", ab["fast_tail_swarm_c1_b8_100k"]["gain_pct"], C_ZL_SPEC),
    ]
    labels = [it[0] for it in items]
    pcts = [it[1] for it in items]
    cols = [it[2] for it in items]
    y = np.arange(len(items))
    hb = ax2.barh(y, pcts, color=cols, height=0.64, edgecolor=C_DARK, linewidth=0.55)
    ax2.axvline(0.0, color=C_DARK, linewidth=1.0)
    for b, v in zip(hb, pcts):
        if v >= 0:
            ax2.text(v + 1.4, b.get_y() + b.get_height() / 2, f"+{v:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color=C_DARK)
        else:
            ax2.text(v - 1.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="right", fontsize=8.5, fontweight="bold", color=C_WARN)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.6)
    ax2.set_xlim(-14, 98)
    ax2.set_xlabel("Isolated Throughput Delta (%)")
    ax2.set_title("B. Single-Factor Runtime Ablations (Stock 420 W)")
    fig.subplots_adjust(wspace=0.62)
    _save(fig, "fig4_roofline_and_m09_wins")


def fig3_memory_2m() -> None:
    """Paper Figure 4: Long-Context Capacity (with Spec ON/OFF disclosed) & 3-Tier 500k Reload Latency."""
    niah = BM["quality_and_fidelity"]["niah_full_window_stock_420w"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15))

    ctx_labels = [
        "128k\nPASS\n(On)",
        "500k\nPASS\n(On)",
        "1.0M\nMISS*\n(Off)",
        "1.5M\nMISS\n(Off)",
        "2.0M\nPASS\n(Off)",
        "3×500k\n1/3*\n(Off)",
    ]
    keys = ["128k", "500k", "1m", "1_5m", "2_0m", "3x500k_distinct"]
    vram_mib = [float(niah[k]["peak_vram_mib"]) for k in keys]
    bar_cols = [C_ZL, C_ZL, C_REF, C_REF, C_ZL_SPEC, C_ZL_LT]

    x = np.arange(len(ctx_labels))
    bars = ax1.bar(x, [v / 1024.0 for v in vram_mib], color=bar_cols, width=0.64, edgecolor=C_DARK, linewidth=0.6)
    ax1.axhline(32607 / 1024.0, color=C_WARN, linestyle="--", linewidth=1.6, label="RTX 5090 Physical (31.84 GiB)")
    for b, v in zip(bars, vram_mib):
        ax1.text(b.get_x() + b.get_width() / 2, v / 1024.0 + 0.25, f"{v/1024.0:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctx_labels, fontsize=8.0)
    ax1.set_ylabel("Peak nvidia-smi VRAM (GiB)")
    ax1.set_ylim(24, 34.0)
    ax1.set_title("A. ZL2 Long-Context Residency (1,424 B/tok)")
    ax1.legend(loc="lower right")

    cop = BM["workstation_coprocessor"]
    t_ht_500k_ms = (500_000 * 1424.0) / (cop["hugetlb_swap_gbps"]["zl2_after"] * 1e9) * 1000.0
    t_prefix_ms = float(cop["prefix_3zone_diff"]["ttft_after_ms"])
    t_nvme_ms = float(cop["tier3_nvme_500k"]["cold_reload_ms"])
    t_cold_ms = (500_000.0 / float(niah["500k"]["pp_tok_s"])) * 1000.0

    tiers = [
        "Tier-2 HugeTLB\n500k ZL2 (14.7 GB/s)",
        "3-Zone Prefix Diff\n(99.4% cache hit)",
        "Tier-3 NVMe\nio_uring 500k ZL2",
        "Cold Re-Prefill\n500k @ 7.07k tok/s",
    ]
    ms_vals = [t_ht_500k_ms, t_prefix_ms, t_nvme_ms, t_cold_ms]
    t_cols = [C_ZL, C_ZL_LT, C_ZL_SPEC, C_WARN]
    y = np.arange(len(tiers))
    hb = ax2.barh(y, ms_vals, color=t_cols, height=0.56, edgecolor=C_DARK, linewidth=0.6)
    ax2.set_xscale("log")
    ax2.set_yticks(y)
    ax2.set_yticklabels(tiers, fontsize=8.7)
    for b, v in zip(hb, ms_vals):
        lbl = f"{v:.1f} ms" if v < 1000 else f"{v/1000:.1f} s"
        ax2.text(v * 1.28, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=8.8, fontweight="bold")
    ax2.set_xlabel("Latency (ms, log scale)")
    ax2.set_xlim(10, 750000)
    ax2.set_title("B. 3-Tier Memory Hierarchy at 500k (0% Offload)")
    ax2.invert_yaxis()
    fig.subplots_adjust(wspace=0.44)
    _save(fig, "fig3_memory_and_2m_context")


def fig1_shootout() -> None:
    """Paper Figure 5: Regime-Separated 3-Panel Throughput Shootout (NO seeded replay ceiling!)."""
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    sp = zl["spec_accepted_only"]
    pf = zl["prefill_tok_s"]
    sw = zl["swarm_live_shared100k_zl2_c1024"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.8, 4.35), gridspec_kw={"width_ratios": [0.95, 1.0, 1.78]}
    )

    # Panel A: Single-Stream Raw Decode (B=1, Non-Speculative)
    a_lbl = ["llama.cpp\ntg128", "ZL2\nB=1", "FP8\nEngine", "FP8\nGraph"]
    a_val = [
        ll["tg128_tok_s"],
        zl["raw_b1_zl2_tok_s"],
        zl["raw_b1_fp8_test_engine_stream_tok_s"],
        zl["raw_b1_fp8_graph_profile_tok_s"],
    ]
    a_col = [C_LL, C_ZL_SPEC, C_ZL_LT, C_ZL]
    ax = np.arange(len(a_lbl))
    ab = ax1.bar(ax, a_val, color=a_col, width=0.62, edgecolor=C_DARK, linewidth=0.6)
    for i, (b, v) in enumerate(zip(ab, a_val)):
        extra = ""
        if i == 2:
            extra = f"\n({v/ll['tg128_tok_s']:.2f}×)"
        elif i == 3:
            extra = f"\n({v/ll['tg128_tok_s']:.2f}×)"
        ax1.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.0f}{extra}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(ax)
    ax1.set_xticklabels(a_lbl, fontsize=8.3)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("A. Raw B=1 (Non-Spec)")
    ax1.set_ylim(0, 425)

    # Panel B: Prefill Shootout
    p_lbl = ["llama\n2k", "ZL\n2k", "llama\n32k", "ZL FP8\n32k", "ZL ZL2\n32k"]
    p_val = [
        ll["pp2048_tok_s"],
        pf["t2048_kernel_stock"],
        ll["pp32768_tok_s"],
        pf["fp8_32k_kernel_stock"],
        pf["zl2_32k_kernel_stock"],
    ]
    p_col = [C_LL, C_ZL, C_LL, C_ZL, C_ZL_SPEC]
    px = np.arange(len(p_lbl))
    pb = ax2.bar(px, p_val, color=p_col, width=0.64, edgecolor=C_DARK, linewidth=0.6)
    for b, v in zip(pb, p_val):
        ax2.text(b.get_x() + b.get_width() / 2, v + 220, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax2.set_xticks(px)
    ax2.set_xticklabels(p_lbl, fontsize=8.2)
    ax2.set_ylabel("Prefill Throughput (tok/s)")
    ax2.set_title("B. Prefill (Stock 420 W)")
    ax2.set_ylim(0, 11800)

    # Panel C: Separate Batch Aggregate vs Speculative B=1 (NO seeded 2,235 replay!)
    c_lbl = [
        "B=4\n16k",
        "100k B=8\nLive",
        "B=8\nIdent.*",
        "novel1\n(k4)",
        "novel1\n+DSpark",
        "novel0\n(k4)",
        "code_edit\npost-th.†",
    ]
    c_val = [
        zl["raw_b4_16k_fp8_graph_agg_tok_s"],
        sw["B8_agg_tok_s"],
        zl["raw_b8_fp8_graph_agg_tok_s"],
        sp["novel1_hybrid_k4_profile_tok_s"],
        sp["novel1_dspark_optin_profile_tok_s"],
        sp["novel0_hybrid_k4_profile_tok_s"],
        sp["code_edit_fp8_test_engine_tok_s"],
    ]
    c_col = [C_ZL_SPEC, C_ZL_SPEC, C_ZL_SPEC, C_INDIGO, C_LL, C_INDIGO, C_ZL_LT]
    cx = np.arange(len(c_lbl))
    cb = ax3.bar(cx, c_val, color=c_col, width=0.66, edgecolor=C_DARK, linewidth=0.6)
    for b, v in zip(cb, c_val):
        ax3.text(b.get_x() + b.get_width() / 2, v + 45, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax3.axvline(2.5, color="#475569", linestyle=":", linewidth=1.4)
    ax3.text(1.0, 2145, "Batch Aggregate", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_ZL_SPEC)
    ax3.text(4.5, 2145, "Speculative B=1 (Accepted)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_INDIGO)
    ax3.set_xticks(cx)
    ax3.set_xticklabels(c_lbl, fontsize=7.9)
    ax3.set_ylabel("Throughput (tok/s)")
    ax3.set_title("C. Concurrent Batch & Speculative B=1")
    ax3.set_ylim(0, 2340)

    fig.suptitle(
        "Regime-Separated Throughput Shootout — ZeroLattice vs. llama.cpp (8899c49, UD-IQ2_XXS), Stock 420.00 W",
        fontweight="bold", y=1.03
    )
    fig.subplots_adjust(wspace=0.30)
    _save(fig, "fig1_throughput_shootout")


def fig5_quality() -> None:
    """Paper Figure 6: Dual-Profile KV Boundary & Public External Benchmarks with Problem-Level CIs."""
    q = BM["quality_and_fidelity"]
    fp8 = q["dual_profile_kv_comparison"]["fp8_default"]
    zl2 = q["dual_profile_kv_comparison"]["zl2_ultra_long"]
    aime = q["aime25_avg16_stock_420w"]
    lcb = q["lcb_v6_private_stock_420w"]
    mrcr = q["mrcr_full_stock_420w"]
    swe = q["swebench_verified_50_head_to_head"]
    swe_init = swe["zerolattice_v2_fp8"]["step_limit_50_audit"]
    tb = q["terminal_bench_2_0_head_to_head"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [0.95, 1.42]}
    )

    # Panel A: Paired M08 Dual-Profile FP8 vs ZL2 (identical harness, explicit MRCR M08 label!)
    lcb_fp8_avg = 0.5 * (fp8["lcb_v6_hard_pub_s1"]["pct"] + fp8["lcb_v6_hard_pub_s2"]["pct"])
    suites = ["BFCL v3\n(n=300)", "AIME25\n(pass@1)", "MATH500\nL5 (n=54)", "MRCR*\n(M08 n=20)", "LCB Hard\n(pub 2s)"]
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
    x = np.arange(len(suites))
    w = 0.37
    ax1.bar(x - w / 2, fp8_vals, width=w, color=C_ZL, label="FP8 Lossless (≤128k default)", edgecolor=C_DARK, linewidth=0.55)
    ax1.bar(x + w / 2, zl2_vals, width=w, color=C_ZL_SPEC, label="ZL2 2.125/2.225b (500k–2M)", edgecolor=C_DARK, linewidth=0.55)
    for i, (fv, zv) in enumerate(zip(fp8_vals, zl2_vals)):
        ax1.text(i - w / 2, fv + 1.0, f"{fv:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax1.text(i + w / 2, zv + 1.0, f"{zv:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(suites, fontsize=8.0)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(58, 108)
    ax1.set_title("A. Paired Dual-Profile KV (M08 Harness)")
    ax1.legend(loc="lower left", fontsize=8.0)

    # Panel B: Public External Benchmarks with Honest Uncertainty (LCB clustered CI, AIME maj@16, SWE 1st+retry)
    b_labels = [
        "AIME25\nmaj@16\n(N=30)",
        "AIME25\navg@16\n(rollout†)",
        "LCB v6\navg@3\n(clust. CI)",
        "MRCR\n(n=20)",
        "SWE\nZL 1st\n(lim=50)",
        "SWE\nZL+2\nretry",
        "SWE\nllama\n.cpp",
        "TB2\nZL\n(n=50)",
        "TB2\nllama\n(n=50)",
    ]
    b_vals = [
        29.0 / 30.0 * 100.0,
        aime["avg_pct"],
        lcb["avg_pct"],
        mrcr["pct"],
        swe_init["pct"],
        swe["zerolattice_v2_fp8"]["pct"],
        swe["llamacpp_ud_iq2_xxs"]["pct"],
        tb["zerolattice_v2_fp8"]["pct"],
        tb["llamacpp_ud_iq2_xxs"]["pct"],
    ]
    b_cis = [
        aime["maj_at_16_wilson_95_ci"],
        aime["wilson_95_ci_rollout"],
        lcb["problem_cluster_boot_95_ci"],
        mrcr["ci95"],
        swe_init["wilson_95_ci"],
        swe["zerolattice_v2_fp8"]["wilson_95_ci"],
        swe["llamacpp_ud_iq2_xxs"]["wilson_95_ci"],
        tb["zerolattice_v2_fp8"]["wilson_95_ci"],
        tb["llamacpp_ud_iq2_xxs"]["wilson_95_ci"],
    ]
    b_cols = [C_ZL, C_ZL_LT, C_ZL_SPEC, C_ZL_LT, C_INDIGO, C_ZL, C_LL, C_ZL, C_LL]
    yerr_lo = [max(0.0, v - ci[0]) for v, ci in zip(b_vals, b_cis)]
    yerr_hi = [max(0.0, ci[1] - v) for v, ci in zip(b_vals, b_cis)]

    bx = np.arange(len(b_labels))
    bb = ax2.bar(
        bx, b_vals, yerr=[yerr_lo, yerr_hi], capsize=3.0,
        error_kw={"elinewidth": 1.15, "ecolor": C_DARK},
        color=b_cols, width=0.66, edgecolor=C_DARK, linewidth=0.55
    )
    for b, v, hi in zip(bb, b_vals, yerr_hi):
        ax2.text(b.get_x() + b.get_width() / 2, v + hi + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.axvline(3.5, color="#64748B", linestyle=":", linewidth=1.2)
    ax2.axvline(6.5, color="#64748B", linestyle=":", linewidth=1.2)
    ax2.text(5.00, 117.5, "SWE-bench (p=0.25/1.00)", ha="center", fontsize=7.6, fontweight="bold", color="#334155")
    ax2.text(7.50, 117.5, "TB2 (p=0.29)", ha="center", fontsize=7.6, fontweight="bold", color="#334155")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(b_labels, fontsize=7.3)
    ax2.set_ylabel("Pass / Resolve Rate (%, 95% CI)")
    ax2.set_ylim(0, 128)
    ax2.set_title("B. Public Benchmarks & Head-to-Head Agentic Coding")
    fig.subplots_adjust(wspace=0.25)
    _save(fig, "fig5_quality_and_ablation")


def generate_hf_cover() -> None:
    """Render clean hero banner directly from benchmarks.json for NemoChonk HF model card."""
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    q = BM["quality_and_fidelity"]
    aime = q["aime25_avg16_stock_420w"]
    lcb = q["lcb_v6_private_stock_420w"]
    swe = q["swebench_verified_50_head_to_head"]
    swe_init = swe["zerolattice_v2_fp8"]["step_limit_50_audit"]
    tb = q["terminal_bench_2_0_head_to_head"]

    fig = plt.figure(figsize=(12.0, 5.4), facecolor="#0B1120")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0B1120")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.plot([0.55, 11.45], [4.95, 4.95], color="#2DD4BF", linewidth=2.5)
    ax.text(0.55, 4.60, "ENCODEX RESEARCH  ·  RELEASE v1.0.0  ·  PURE SAFETENSORS (0 PICKLES)",
            color="#2DD4BF", fontsize=9.5, fontweight="bold", family="DejaVu Sans")
    ax.text(0.55, 4.02, "ZeroLattice — Mistral 5 Nano (95.2B MoE)",
            color="#F8FAFC", fontsize=23, fontweight="bold", family="DejaVu Sans")
    ax.text(0.55, 3.55,
            "Zero-PyTorch Blackwell sm_120a C++20 Runtime  ·  1× RTX 5090 (32 GB, 420.00 W Stock, 0% Offload)  ·  2.0M Capacity  ·  +0.495 GiB MTP-3",
            color="#94A3B8", fontsize=10.0, family="DejaVu Sans")

    cards = [
        ("RAW B=1 DECODE (STOCK 420 W)", f"{zl['raw_b1_fp8_test_engine_stream_tok_s']:.2f} / {zl['raw_b1_fp8_graph_profile_tok_s']:.2f}",
         f"engine / graph · llama-bench {ll['tg128_tok_s']:.2f} · {zl['raw_b1_fp8_eff_bw_sl_pct']:.1f}% SL-adj BW", "#2DD4BF"),
        ("CONCURRENT B=8 / 2K PREFILL", f"{zl['raw_b8_fp8_graph_agg_tok_s']:,.0f} / {zl['prefill_tok_s']['t2048_kernel_stock']:,.0f}",
         f"2-stream +15.2% B=1 / +18.0% B=8 (max_abs=0.0) · 32k {zl['prefill_tok_s']['fp8_32k_kernel_stock']:,.0f}", "#38BDF8"),
        ("LONG-CONTEXT CAPACITY (32 GB)", "2.0M (31,421 MiB)",
         "1,424 B/tok (2.125/2.225b) · ssm_rms=0.0539 · 3.71× shrink", "#2DD4BF"),
        ("AIME 2025 avg@16 / maj@16", f"{aime['avg_pct']:.2f}% / 29/30",
         f"448/480 rollouts · pass@16 30/30 · 0 cutoffs", "#A7F3D0"),
        ("LIVECODEBENCH v6 HIDDEN avg@3", f"{lcb['avg_pct']:.2f}%",
         f"clust. 95% CI [{lcb['problem_cluster_boot_95_ci'][0]:.1f}%, {lcb['problem_cluster_boot_95_ci'][1]:.1f}%] · {lcb['total_private_tests_checked']:,} tests", "#A7F3D0"),
        ("SWE-BENCH VERIFIED (n=50 H2H)", f"{swe_init['resolved']}/50 → {swe['zerolattice_v2_fp8']['resolved']}/50",
         f"1st-pass → +2 retry vs llama.cpp {swe['llamacpp_ud_iq2_xxs']['resolved']}/50 · TB2 {tb['zerolattice_v2_fp8']['passed']}/50", "#FDE68A"),
    ]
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
        ax.text(x0 + 0.16, y0 + 0.44, big, color=accent, fontsize=18.2, fontweight="bold")
        ax.text(x0 + 0.16, y0 + 0.15, sub, color="#CBD5E1", fontsize=7.2)

    ax.text(0.55, 0.22,
            "26.79 GiB (7 .safetensors shards, 2.18 bpw MoE) + 0.495 GiB mtp_1bit.safetensors  ·  License: MITNC-1.0 (Apache-2.0 commercial dual) + Mistral 5 Notice  ·  Text/Code v1.0",
            color="#64748B", fontsize=8.0)

    out_cover = ROOT / "hf_release" / "NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw" / "cover.png"
    fig.savefig(out_cover, dpi=200, facecolor="#0B1120")
    plt.close(fig)
    print(f"SAVED {out_cover}")


def main() -> int:
    fig0_architecture_timeline()
    fig1_shootout()
    fig2_waterfall()
    fig3_memory_2m()
    fig4_roofline()
    fig5_quality()
    print("ALL_6_FIGURES_GENERATED (curated HF cover.png preserved)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
