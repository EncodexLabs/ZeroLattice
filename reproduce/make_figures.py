"""Historical v1 Archive Figure Generator — Reads reproduce/results_frozen/*.json only.

For canonical ZeroLattice v2 figures, run `python3 paper/generate_figures_v2.py` (reads benchmarks.json).
Outputs strictly to `reproduce/generated/v1/figures/` so canonical `paper/figures/` are never overwritten.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "reproduce" / "results_frozen"
OUT = ROOT / "reproduce" / "generated" / "v1" / "figures"

# Colorblind-safe Okabe-Ito academic palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#555555"
C_BLACK = "#111111"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.color": "#E2E5E9",
    "grid.linewidth": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#DDDDDD",
    "legend.fontsize": 7.4,
})


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {name}.pdf & .png")


def fig1_pareto(S: dict, HW: dict) -> None:
    zl = S["models"]["zerolattice_2_18bpw"]
    tc = S["models"]["native_mxfp4_teacher"]
    uns = S["models"]["unsloth_ud_iq2_xxs"]
    scmp = S["models"]["strata_compact"]
    sult = S["models"]["strata_ultra"]
    wt2 = zl.get("wikitext2") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.30})

    # Panel A: Top-1 Match vs Footprint (GB), shape denotes offload mode!
    pts = [
        ("Native MXFP4\n(2-tier RAM)", tc["size_gb"], 100.0, C_GRAY, "s", 70),
        ("Strata Ultra\n(48G RAM)", sult["size_gb"], sult["top1_golden36"] * 100, C_SKY, "^", 65),
        ("Strata Compact\n(32G RAM)", scmp["size_gb"], scmp["top1_golden36"] * 100, C_SKY, "^", 65),
        ("Unsloth\nUD-IQ2_XXS", uns["size_gb"], uns["top1_match_published"] * 100, C_YELLOW, "D", 60),
        ("ZeroLattice\n(Ours, 0% offl.)", zl["size_gb"], wt2.get("top1_match", 0) * 100, C_BLUE, "*", 135),
    ]
    for lbl, x, y, col, mk, sz in pts:
        ax1.scatter([x], [y], c=col, marker=mk, s=sz, edgecolors=C_BLACK, linewidths=0.6, zorder=4)
    ax1.axvline(32.0, color=C_ORANGE, linestyle="--", linewidth=0.9, label="RTX 5090 32 GB cap")
    ax1.annotate(f"ZeroLattice ({zl['size_gb']:.2f} GB)\n0% offload · 128k KV", (zl["size_gb"], wt2.get("top1_match", 0) * 100),
                 xytext=(33.0, 86.2), fontsize=6.9, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax1.annotate("UD-IQ2_XXS\n(432 MiB emb)", (uns["size_gb"], uns["top1_match_published"] * 100),
                 xytext=(23.1, 76.7), fontsize=6.2, color="#8A6100",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
                 arrowprops=dict(arrowstyle="->", color="#8A6100", lw=0.6))
    ax1.annotate("Strata Compact\n(RAM offl.)", (scmp["size_gb"], scmp["top1_golden36"] * 100),
                 xytext=(39.2, 91.0), fontsize=6.6, color=C_BLUE)
    ax1.annotate("Strata Ultra\n(RAM offl.)", (sult["size_gb"], sult["top1_golden36"] * 100),
                 xytext=(46.2, 94.6), fontsize=6.6, color=C_BLUE)
    ax1.annotate("Native\nMXFP4", (tc["size_gb"], 100.0), xytext=(52.3, 97.6), fontsize=6.6, color=C_GRAY)
    ax1.set_xlabel("Model Checkpoint Size (GB)")
    ax1.set_ylabel("Top-1 Match vs. Teacher (%)*")
    ax1.set_title("(a) Fidelity vs. Total Footprint")
    ax1.set_xlim(22.5, 62.0)
    ax1.set_ylim(75.5, 102.5)
    ax1.legend(loc="lower right")

    # Panel B: Decode Speed (tok/s) vs Total Size / Pure-VRAM 128k Marker
    spd_labels = ["Native\nMXFP4\n(offload)", "ZL 128k\n(0% offl.)", "ZL short\n(0% offl.)", "UD-IQ2\nllama.cpp\n(local)", "Strata\nCompact\n(RAM offl.)"]
    spd_vals = [
        tc["decode_tok_s_short"],
        HW["tiers"]["ctx_128k"]["decode_tok_s_mean"],
        HW["tiers"]["short_128t"]["decode_tok_s_mean"],
        193.06,
        scmp["decode_tok_s_5090"],
    ]
    spd_cols = [C_GRAY, C_GREEN, C_BLUE, C_YELLOW, C_SKY]
    bars = ax2.bar(np.arange(len(spd_labels)), spd_vals, color=spd_cols, edgecolor=C_BLACK, linewidth=0.55, width=0.60)
    for b, v in zip(bars, spd_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(np.arange(len(spd_labels)))
    ax2.set_xticklabels(spd_labels, fontsize=6.3)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title("(b) RTX 5090 Speed (Pure-VRAM vs. Offload)")
    ax2.set_ylim(0, 285)
    fig.suptitle("Mistral 5 Nano (95.2B) on 1× RTX 5090 — *Distinct corpora marked [W]/[U]/[G] in Table 1", y=1.03, fontsize=8.0, color=C_GRAY)
    _save(fig, "fig1_pareto_frontier")


def fig2_xray(AB: dict) -> None:
    frag = sorted(AB["xray_fragility_top_to_bottom"], key=lambda d: d["block"])
    blocks = [d["block"] for d in frag]
    dall = [d["gain_all_kl"] for d in frag]
    colors = [C_ORANGE if b in (13, 14, 15) else (C_YELLOW if b in (8, 22, 25, 27, 37) else C_BLUE) for b in blocks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"wspace": 0.30})
    ax1.bar(blocks, dall, color=colors, edgecolor=C_BLACK, linewidth=0.45, width=0.82)
    ax1.set_xlabel("MoE Block Index (28 Routed Blocks)")
    ax1.set_ylabel("Δ all-token KL (Upgrade to MXFP4)")
    ax1.set_title("(a) Per-Block Quantization Fragility")
    for b, v in zip(blocks, dall):
        if b == 13:
            ax1.annotate("B13", xy=(b, v), xytext=(b - 5.2, v + 0.008),
                         ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_ORANGE,
                         arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.6))
        elif b in (14, 27):
            ax1.text(b, v + 0.004, f"B{b}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_ORANGE)
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(facecolor=C_ORANGE, edgecolor=C_BLACK, label="B13–B15 (B14 full MXFP4)"),
        Patch(facecolor=C_YELLOW, edgecolor=C_BLACK, label="Core Top-16 VIP blocks"),
        Patch(facecolor=C_BLUE, edgecolor=C_BLACK, label="Other MoE blocks"),
    ], loc="upper right", fontsize=6.5)

    # Panel B: Measured Zipf Cumulative Expert Traffic Share (512 experts, Gini=0.716!)
    z = AB["routing_zipf"]
    xs = [0, 16, 32, 64, 128, 512]
    ys = [0.0, z["top16_of_512_share"] * 100, z["top32_of_512_share"] * 100, z["top64_of_512_share"] * 100, z["top128_of_512_share"] * 100, 100.0]
    ax2.plot(xs, ys, "-o", color=C_BLUE, linewidth=2.0, markersize=4.5, label=f"Measured (Gini = {z['gini_mean']:.3f})")
    ax2.plot([0, 512], [0, 100], "--", color=C_GRAY, linewidth=1.0, label="Uniform routing")
    ax2.axvline(16, color=C_ORANGE, linestyle=":", linewidth=1.0)
    ax2.annotate(f"Top-16 VIPs:\n{z['top16_of_512_share']*100:.1f}% hits", xy=(16, z["top16_of_512_share"] * 100),
                 xytext=(72, 24), fontsize=7.0, color=C_ORANGE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8))
    ax2.annotate(f"Top-128 (25%):\n{z['top128_of_512_share']*100:.1f}% hits", xy=(128, z["top128_of_512_share"] * 100),
                 xytext=(245, 58), fontsize=6.8, color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7))
    ax2.set_xlabel("Top-K Experts per Block (out of 512)")
    ax2.set_ylabel("Cumulative Routing Share (%)")
    ax2.set_title("(b) Routing Skew (NORMALIZED_SIGMOID)")
    ax2.set_xlim(0, 520)
    ax2.set_ylim(0, 104)
    ax2.legend(loc="lower right")
    _save(fig, "fig2_architecture_xray")


def fig3_ablation(AB: dict) -> None:
    rows = [r for r in AB["ladder"] if "all_tok_kl_fullvocab" in r]
    if not rows:
        print("[fig3] Skipping — no ablation KLD rows yet")
        return
    labels = []
    for r in rows:
        s = r["step"]
        if s.startswith("A0"):
            labels.append("A0\nNaive 2b\nRTN")
        elif s.startswith("A1a"):
            labels.append("A1a\nGVQ8Z\n($0^8$)")
        elif s.startswith("A1b"):
            labels.append("A1b\nGVQ8Z\n(no $0^8$)")
        elif s.startswith("A1c"):
            labels.append("A1c\nE8_2b\n(RHT)")
        elif s.startswith("A2b"):
            labels.append("A2b\nTrap#31\nfix (pre-H4)")
        elif s.startswith("A3_A4"):
            labels.append("A3+A4\nMixed +\nLog-H4")
        elif s.startswith("A4_U4"):
            labels.append("A4+\nU4+8×VIP16\n(Final)")
        else:
            labels.append(s[:10])
    all_kl = [r["all_tok_kl_fullvocab"] for r in rows]
    last_kl = [r["last_tok_kl_topk64"] for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.8, 2.75))
    b1 = ax.bar(x - w / 2, all_kl, w, color=C_BLUE, edgecolor=C_BLACK, linewidth=0.45, label="all-token full-vocab KL↓")
    b2 = ax.bar(x + w / 2, last_kl, w, color=C_ORANGE, edgecolor=C_BLACK, linewidth=0.45, label="last-token top-64 KL↓")
    for b, v in zip(b1, all_kl):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=45)
    for b, v in zip(b2, last_kl):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=45)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylabel("KL Divergence vs. Native MXFP4↓")
    ax.set_title("Controlled Ablation Ladder (32-Prompt Internal Selection Suite)")
    ax.legend(loc="upper right")
    ymax = max(max(all_kl), max(last_kl)) * 1.24
    ax.set_ylim(0, ymax)
    _save(fig, "fig3_ablation_waterfall")


def fig4_long_context(HW: dict, S: dict) -> None:
    keys = ["short_128t", "ctx_8k", "ctx_32k", "ctx_64k", "ctx_128k"]
    ctxs = [HW["tiers"][k]["seq_len"] / 1024.0 for k in keys]
    xl = ["135t", "8k", "32k", "64k", "128k"]
    xi = np.arange(len(keys))
    dec = [HW["tiers"][k]["decode_tok_s_mean"] for k in keys]
    pp = [HW["tiers"][k]["prefill_tok_s_mean"] for k in keys]
    vram = [HW["tiers"][k]["nvsmi_peak_mib"] / 1024.0 for k in keys]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"wspace": 0.34})
    ax1.plot(xi, pp, "-o", color=C_GREEN, linewidth=1.8, markersize=4.5, label="Prefill tok/s (Stage 0.5)")
    ax1.axhline(77.1, color=C_GRAY, linestyle="--", linewidth=0.9, label="Old bs=1-like pp (77 tok/s)")
    ax1.set_xticks(xi); ax1.set_xticklabels(xl)
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_title("(a) Chunk-Prefill Scaling")
    ax1.set_ylim(0, 2450)
    ax1.legend(loc="lower right", fontsize=6.4)

    ax2.plot(xi, dec, "-s", color=C_BLUE, linewidth=1.8, markersize=4.5, label="ZeroLattice (0% offl.)")
    for i, v in enumerate(dec):
        ax2.text(i, v + 2.5, f"{v:.1f}", ha="center", fontsize=6.8)
    ax2.set_xticks(xi); ax2.set_xticklabels(xl)
    ax2.set_ylabel("Decode Speed (tok/s)")
    ax2.set_title("(b) Flat 4k→128k Decode")
    ax2.set_ylim(85, 130)
    ax2.legend(loc="lower left", fontsize=6.5)

    ax3.plot(xi, vram, "-^", color=C_PURPLE, linewidth=1.8, markersize=5.0, label="Steady NVSMI (GiB)")
    ax3.axhline(30208 / 1024.0, color=C_ORANGE, linestyle="--", linewidth=1.0, label="29.5 GiB budget")
    ax3.axhline(32607 / 1024.0, color=C_BLACK, linestyle=":", linewidth=0.9, label="32.6 GB physical")
    ax3.set_xticks(xi); ax3.set_xticklabels(xl)
    ax3.set_ylabel("GPU VRAM (GiB)")
    ax3.set_title("(c) Pure-VRAM Footprint")
    ax3.set_ylim(27.0, 32.8)
    ax3.legend(loc="lower right", fontsize=6.3)
    _save(fig, "fig4_long_context_scaling")


def fig5_roofline_energy(HW: dict) -> None:
    keys = ["short_128t", "ctx_8k", "ctx_32k", "ctx_64k", "ctx_128k"]
    xl = ["135t", "8k", "32k", "64k", "128k"]
    xi = np.arange(len(keys))
    gbs = [HW["tiers"][k]["effective_gbs"] for k in keys]
    jtok = [HW["tiers"]["short_128t" if k == "short_128t" else k]["joules_per_tok"] for k in keys]
    watts = [HW["tiers"][k]["power_mean_w"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65), gridspec_kw={"wspace": 0.34})
    b1 = ax1.bar(xi, gbs, color=C_BLUE, edgecolor=C_BLACK, linewidth=0.5, width=0.58)
    ax1.axhline(1564.9, color=C_ORANGE, linestyle="--", linewidth=1.0, label="GDDR7 Peak (1,564.9 GB/s)")
    for b, v in zip(b1, gbs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 28, f"{v:.0f}\n({v/15.649:.0f}%)", ha="center", va="bottom", fontsize=6.4)
    ax1.set_xticks(xi); ax1.set_xticklabels(xl)
    ax1.set_ylabel("Effective Bandwidth (GB/s)")
    ax1.set_title("(a) Blackwell sm_120 GDDR7 Roofline")
    ax1.set_ylim(0, 1780)
    ax1.legend(loc="center right", fontsize=6.7)

    ax2_t = ax2.twinx()
    b2 = ax2.bar(xi, jtok, color=C_GREEN, edgecolor=C_BLACK, linewidth=0.5, width=0.55, label="J/tok (left)")
    ax2_t.plot(xi, watts, "-o", color=C_ORANGE, linewidth=1.8, markersize=4.5, label="Mean Watts (right)")
    for b, v in zip(b2, jtok):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.11, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax2.set_xticks(xi); ax2.set_xticklabels(xl)
    ax2.set_ylabel("Energy per Token (J/tok)", color=C_GREEN)
    ax2_t.set_ylabel("Mean GPU Power (W)", color=C_ORANGE)
    ax2_t.spines["right"].set_visible(True)
    ax2_t.spines["top"].set_visible(False)
    ax2.set_title("(b) Power & Energy Efficiency")
    ax2.set_ylim(0, 3.5)
    ax2_t.set_ylim(0, 420)
    _save(fig, "fig5_roofline_energy")


def main() -> int:
    S = json.loads((FROZEN / "SUMMARY.json").read_text(encoding="utf-8"))
    AB = json.loads((FROZEN / "ABLATIONS.json").read_text(encoding="utf-8"))
    HW = json.loads((FROZEN / "HARDWARE_ENERGY.json").read_text(encoding="utf-8"))
    fig1_pareto(S, HW)
    fig2_xray(AB)
    fig3_ablation(AB)
    fig4_long_context(HW, S)
    fig5_roofline_energy(HW)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
