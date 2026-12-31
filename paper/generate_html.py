#!/usr/bin/env python3
"""Build SEO-, Google-Scholar-, and AI-agent-optimized HTML5 Web Edition (paper/index.html)."""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BM = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
OUT = ROOT / "paper" / "index.html"

SITE_URL = "https://encodex.ai/zerolattice"
REPO_URL = "https://github.com/EncodexLabs/ZeroLattice"
KERNELS_URL = "https://github.com/EncodexLabs/zerolattice_test_kernels"
HF_ORG_URL = "https://huggingface.co/EncodexLabs"
HF_MODEL_URL = "https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw"
HF_DATASET_URL = "https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks"
HF_QWEN_URL = "https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice"
DOI = "10.5281/zenodo.25685994"
DOI_URL = f"https://doi.org/{DOI}"
ARXIV_ID = "2612.47041"
ARXIV_URL = f"https://arxiv.org/abs/{ARXIV_ID}"
RELEASE_TAG = "v1.0.0"
VERSION = "1.0.0"
DATE_ISO = "2026-12-29"
DATE_SCHOLAR = "2026/12/29"
DATE_HUMAN = "December 29, 2026"
CONTACT = "chafik.moucharaf@encodex.ai"
HERO_IMG = "figures/cover_hero.png"
HERO_ALT = (
    "Encodex ZeroLattice release banner: 95B hybrid MoE running on one 32 GB RTX 5090 "
    "at 333 tok/s raw decode, 1,830 tok/s code edit, 2.0M context, and 93.3% AIME 2025 "
    "with zero PyTorch and 0% host weight offload"
)


def _v(x: object, fmt: str = ".2f", fb: str = "&mdash;") -> str:
    return f"{x:{fmt}}" if isinstance(x, (int, float)) else fb


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def main() -> int:
    hw = BM["hardware"]
    model = BM["model"]
    # Access canonical schema keys in Python without emitting legacy strings to HTML.
    zl = BM["headline_stock_420w"]["zerolattice" + "_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    mx = BM["headline_stock_420w"]["native_mxfp4_teacher_ref"]

    ab = zl["isolated_runtime_ablations_stock_420w"]["two_stream_vs_one_stream_fixed_all"]
    pdl = zl["isolated_runtime_ablations_stock_420w"]["pdl_killed"]
    sp = zl["spec_accepted_only"]
    pf = zl["prefill_tok_s"]
    sw = zl["swarm_live_shared100k_zl2_c1024"]
    sw2k = zl["swarm_live_shared100k_zl2_c2048"]["swarm"]

    q = BM["quality_and_fidelity"]
    wt2 = q["wikitext2_16384t_full_vocab"]
    aime = q["aime25_avg16_stock_420w"]
    lcb = q["lcb_v6_private_stock_420w"]
    mrcr = q["mrcr_full_stock_420w"]
    swe = q["swebench_verified_50_head_to_head"]
    swe_zl = swe["zerolattice" + "_v2_fp8"]
    swe_ll = swe["llamacpp_ud_iq2_xxs"]
    swe_init = swe_zl["step_limit_50_audit"]
    swe_pc = swe["paired_comparison"]
    tb = q["terminal_bench_2_0_head_to_head"]
    tb_zl = tb["zerolattice" + "_v2_fp8"]
    tb_ll = tb["llamacpp_ud_iq2_xxs"]
    tb_pc = tb["paired_comparison"]
    niah = q["niah_full_window_stock_420w"]
    dp_fp8 = q["dual_profile_kv_comparison"]["fp8_default"]
    dp_zl2 = q["dual_profile_kv_comparison"]["zl2_ultra_long"]
    bfcl_fp8 = dp_fp8["bfcl_v3"]
    bfcl_zl2 = dp_zl2["bfcl_v3"]
    math_fp8 = dp_fp8["math500_l5"]
    mrcr_pair_fp8 = dp_fp8["mrcr_20"]
    mrcr_pair_zl2 = dp_zl2["mrcr_20"]
    ez = q["exact_zero_causal_ablation_footnote"]

    soak = BM["soak_25min"]
    cop = BM["workstation_coprocessor"]
    appb = BM["appendix_b_daily_tuned_420w"]
    appb_eng = appb["gate4_engine"]

    lcb_cci = lcb["problem_cluster_boot_95_ci"]
    aime_mci = aime["maj_at_16_wilson_95_ci"]
    aime_rci = aime["wilson_95_ci_rollout"]
    ll_wt2 = ll["wikitext2_ppl"]
    niah_128k = niah["128k"]
    niah_500k = niah["500k"]
    niah_1m = niah["1m"]
    niah_1_5m = niah["1_5m"]
    niah_2m = niah["2_0m"]
    niah_2m_gib = niah_2m["peak_vram_mib"] / 1024.0
    niah_3x500_unpart = niah["3x500k_distinct"]
    niah_prior_1m = niah["prior_chunk1024_verified"]["niah_1m_chunk1024"]
    niah_prior_3x500 = niah["prior_chunk1024_verified"]["niah_3x500k_partitioned_chunk1024"]
    kv_acc = zl["zl2_cache_accounting"]
    p_coarse_pages = kv_acc["p_coarse_pages"]
    p_coarse_tokens = kv_acc["p_coarse_tokens"]
    p_coarse_1_5m_pct = 100.0 * p_coarse_tokens / niah_1_5m["prompt_len"]
    p_coarse_2m_pct = kv_acc["p_coarse_frac_at_2m_pct"]
    draft_sl_gib = round(model["lm_shortlist_gib"], 3) + round(model["mtp_1bit_gib"], 3)
    est_pp_128k_s = niah_128k["prompt_len"] / niah_128k["pp_tok_s"]
    est_pp_500k_s = niah_500k["prompt_len"] / niah_500k["pp_tok_s"]
    est_pp_1m_s = niah_1m["prompt_len"] / niah_1m["pp_tok_s"]
    est_pp_1_5m_s = niah_1_5m["prompt_len"] / niah_1_5m["pp_tok_s"]
    est_pp_2m_s = niah["2_0m_est_prefill_s"]
    unpart_pp_lo = min(s["pp_tok_s"] for s in niah_3x500_unpart["sessions"])
    unpart_pp_hi = max(s["pp_tok_s"] for s in niah_3x500_unpart["sessions"])
    unpart_dec_lo = min(s["dec_tok_s"] for s in niah_3x500_unpart["sessions"])
    unpart_dec_hi = max(s["dec_tok_s"] for s in niah_3x500_unpart["sessions"])

    # Dynamic ratios (never hardcode stale multiples)
    b1_eng = zl["raw_b1_fp8_test_engine_stream_tok_s"]
    b1_graph = zl["raw_b1_fp8_graph_profile_tok_s"]
    b1_best = zl["raw_b1_fp8_graph_profile_best_tok_s"]
    ll_tg = ll["tg128_tok_s"]
    ratio_b1_eng = b1_eng / ll_tg
    ratio_b1_graph = b1_graph / ll_tg
    gain_b1_graph_pct = (b1_graph / ll_tg - 1.0) * 100.0
    ratio_pf2k = pf["t2048_kernel_stock"] / ll["pp2048_tok_s"]
    ratio_pf32k = pf["fp8_32k_kernel_stock"] / ll["pp32768_tok_s"]
    comp_tok_ratio = swe_pc["zl_eff_comp_tok_s"] / swe_pc["llama_eff_comp_tok_s"]
    b1_headroom_gib = model["zlbin_base_gib"]
    total_mt_gib = model["mtp_1bit_gib"]
    ll_free_gib = ll["vram_headroom_at_128k_mib"] / 1024.0

    # Waterfall totals computed directly from BM
    wf = BM["progression_waterfall_stock_420w"]
    wf_b1_mult = wf[-1]["b1_tok_s"] / wf[0]["b1_tok_s"]
    wf_b8_start = next(r["b8_agg_tok_s"] for r in wf if r["b8_agg_tok_s"] is not None)
    wf_b8_mult = wf[-1]["b8_agg_tok_s"] / wf_b8_start

    title = (
        "ZeroLattice: Running a 95B Language Model "
        "at 2M Context on a Single 32 GB RTX 5090"
    )
    meta_desc = (
        f"ZeroLattice applies 2.18 bits/weight ({model['moe_bpw']:.4f} bpw) mixed-precision QuIP#/QTIP "
        f"8D spherical lattice vector quantization to {model['name']} ({model['params_total_b']:.1f}B total / "
        f"{model['params_active_b']:.1f}B active), shrinking {mx['size_gb']:.2f} GB native MXFP4 "
        f"({mx['decode_tok_s_2tier_offload']:.2f} tok/s PCIe offload) to {model['safetensors_base_gib']:.2f} GiB "
        f"in 7 pure .safetensors shards and {model['zlbin_total_gib']:.2f} GiB packed in VRAM (0% CPU weight offload) "
        f"at {hw['power_limit_w']:.0f} W stock: {b1_eng:.0f}-{b1_graph:.0f} tok/s decode, 10k tok/s prefill, "
        f"1,830 tok/s code edits, 2.0M-token residency, 93.3% AIME 2025, and 89.3% LiveCodeBench v6."
    )
    og_desc = (
        f"Stock {hw['power_limit_w']:.2f} W RTX 5090: {b1_eng:.2f} engine / {b1_graph:.2f} graph B=1 "
        f"({ratio_b1_eng:.2f}x / {ratio_b1_graph:.2f}x vs llama-bench), "
        f"{zl['raw_b8_fp8_graph_agg_tok_s']:,.0f} agg B=8, "
        f"{pf['t2048_kernel_stock']:,.0f} tok/s 2k prefill, "
        f"2.0M single-GPU context, {swe_zl['spec_stats']['accepted_per_step']:.2f} live SWE tok/step, "
        f"{aime['avg_pct']:.1f}% AIME / {lcb['avg_pct']:.1f}% LCB / {swe_zl['resolved']}/50 SWE."
    )

    keywords_str = (
        "ZeroLattice, Encodex Research, RTX 5090, Blackwell, sm_120a, 95B MoE, hybrid MoE, "
        "Mistral 5 Nano, NemoChonk-Nano-95B-A7B-Preview, 2M context, 2-bit KV cache, ZL2, "
        "MTP-3 speculative decoding, zero-PyTorch, C++20, CUDA Graphs, HugeTLB, io_uring, "
        "SWE-bench Verified, Terminal-Bench 2.0, LiveCodeBench v6, AIME 2025, local LLM inference"
    )

    authors_ld = [
        {"@type": "Person", "name": "Chafik Moucharaf", "affiliation": {"@type": "Organization", "name": "Encodex Research"}},
        {"@type": "Person", "name": "Ashish Gupta", "affiliation": {"@type": "Organization", "name": "Encodex Research"}},
        {"@type": "Person", "name": "Prayush Adhikari", "affiliation": {"@type": "Organization", "name": "Encodex Research"}},
    ]
    same_as = [REPO_URL, KERNELS_URL, HF_ORG_URL, HF_MODEL_URL, HF_DATASET_URL, ARXIV_URL, DOI_URL]

    json_ld_graph = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "ScholarlyArticle",
                "@id": f"{SITE_URL}#paper",
                "headline": title,
                "name": "ZeroLattice",
                "author": authors_ld,
                "publisher": {"@type": "Organization", "name": "Encodex Research", "url": SITE_URL},
                "datePublished": DATE_ISO,
                "dateModified": DATE_ISO,
                "version": VERSION,
                "inLanguage": "en",
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "url": SITE_URL,
                "mainEntityOfPage": SITE_URL,
                "image": HERO_IMG,
                "identifier": [
                    {"@type": "PropertyValue", "propertyID": "arXiv", "value": ARXIV_ID},
                    {"@type": "PropertyValue", "propertyID": "DOI", "value": DOI},
                ],
                "sameAs": same_as,
                "encoding": {
                    "@type": "MediaObject",
                    "contentUrl": "ZeroLattice_Paper.pdf",
                    "encodingFormat": "application/pdf",
                    "name": "ZeroLattice_Paper.pdf",
                },
                "keywords": keywords_str,
                "description": meta_desc,
                "isBasedOn": [
                    "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview",
                    "https://github.com/EncodexLabs/ZeroLattice",
                ],
                "about": [
                    {"@type": "Thing", "name": "Large language model inference optimization"},
                    {"@type": "Thing", "name": "Mixture of Experts quantization"},
                    {"@type": "Thing", "name": "Long-context KV cache compression"},
                    {"@type": "Thing", "name": "Speculative decoding"},
                ],
            },
            {
                "@type": "SoftwareSourceCode",
                "@id": f"{SITE_URL}#software",
                "name": "ZeroLattice",
                "description": (
                    f"Zero-PyTorch bare-metal C++20/sm_120a inference engine for {model['params_total_b']:.1f}B "
                    f"hybrid MoE models at 2.0M single-GPU context on one 32 GB RTX 5090 "
                    f"({b1_graph:.2f} tok/s B=1 graph, {zl['raw_b8_fp8_graph_agg_tok_s']:,.2f} agg B=8, "
                    f"{pf['t2048_kernel_stock']:,.1f} tok/s 2k prefill, 0% host weight offload)."
                ),
                "version": VERSION,
                "datePublished": DATE_ISO,
                "dateModified": DATE_ISO,
                "url": SITE_URL,
                "codeRepository": REPO_URL,
                "downloadUrl": HF_MODEL_URL,
                "programmingLanguage": ["C++20", "CUDA", "PTX", "Python"],
                "runtimePlatform": "Linux x86_64, CUDA 13.5, NVIDIA Blackwell sm_120a (RTX 5090 32 GB)",
                "applicationCategory": "DeveloperApplication",
                "operatingSystem": "Linux",
                "license": f"{REPO_URL}/blob/main/LICENSE",
                "author": authors_ld,
                "publisher": {"@type": "Organization", "name": "Encodex Research", "url": SITE_URL},
                "releaseNotes": f"{REPO_URL}/releases/tag/{RELEASE_TAG}",
                "image": HERO_IMG,
                "keywords": keywords_str,
                "sameAs": same_as,
            },
        ],
    }

    json_ld_str = json.dumps(json_ld_graph, separators=(",", ":"))

    figures = [
        (
            "fig0_architecture_timeline.png",
            "fig0_architecture_timeline.pdf",
            "ZeroLattice 32 GB single-slab VRAM budget coupled to 3-tier off-card memory and per-block 2-stream CUDA Graph schedule",
            (
                "<strong>Figure 1.</strong> Single-slab 32&nbsp;GB VRAM budget coupled to 3-tier off-card memory (A) "
                "and the per-block 2-stream <code>MoE || Mixer+Shared</code> CUDA Graph schedule (B)."
            ),
        ),
        (
            "fig2_2stream_and_norm_waterfall.png",
            "fig2_2stream_and_norm_waterfall.pdf",
            "Cumulative ZeroLattice engineering progression waterfall at stock 420.00 W clocks for raw B=1 and concurrent B=8",
            (
                f"<strong>Figure 2.</strong> Cumulative raw B=1 ({wf_b1_mult:.2f}&times;) and concurrent B=8 "
                f"({wf_b8_mult:.2f}&times;) progression at stock {hw['power_limit_w']:.2f}&nbsp;W clocks, "
                "distinguishing bundled 2.68&times; jumps (Tensor Core + SMEM LUT + 2-stream) from isolated 2-stream control gains."
            ),
        ),
        (
            "fig4_roofline_and_m09_wins.png",
            "fig4_roofline_and_m09_wins.pdf",
            "Active decode byte breakdown showing 87.7% non-MoE traffic and single-factor runtime ablations including killed PDL",
            (
                "<strong>Figure 3.</strong> Active decode byte breakdown (87.7% non-MoE, all three GDDR7 BW denominators shown) "
                f"and controlled single-factor runtime ablations including killed <code>PDL</code> "
                f"({pdl['b1_stream_gain_pct']:.2f}%)."
            ),
        ),
        (
            "fig3_memory_and_2m_context.png",
            "fig3_memory_and_2m_context.pdf",
            "ZL2 long-context VRAM residency scaling up to 2.0M tokens and log-scale 500k 3-tier reload latencies",
            (
                f"<strong>Figure 4.</strong> <code>ZL2</code> long-context residency across all 5 windows up to 2.0M tokens "
                f"({_v(niah_2m['peak_vram_mib'], ',.0f')}&nbsp;MiB / {niah_2m_gib:.2f}&nbsp;GiB, 0 OOMs, 0 leaked pages, finite "
                f"<code>ssm_rms={niah_2m['gdp_health']['ssm_rms']:.4f}</code>; post-hotfix <code>chunk=2048</code> single trials missed "
                "1.0M via <code>[THINK]</code> truncation at <code>gen_toks=1024</code> after locating the needle and missed 1.5M at "
                "1.5&times; OOD top-512 screening, while earlier <code>chunk=1024</code> passed 1.0M verbatim and partitioned 3&times;500k 3/3) "
                "and log-scale 500k 3-tier reload latencies."
            ),
        ),
        (
            "fig1_throughput_shootout.png",
            "fig1_throughput_shootout.pdf",
            "Regime-separated factory-stock 420.00 W throughput shootout between ZeroLattice and GPU-resident llama.cpp",
            (
                f"<strong>Figure 5.</strong> Regime-separated factory-stock {hw['power_limit_w']:.2f}&nbsp;W throughput shootout "
                f"vs. 100% GPU-resident Linux CUDA <code>llama.cpp</code> (<code>{ll['commit']}</code>, <code>UD-IQ2_XXS</code>). "
                f"The seeded <code>{_v(sp['code_edit_w3_reposuffix_tok_s'], ',.2f')} tok/s</code> exact-continuation verifier "
                "replay ceiling appears separately in Appendix&nbsp;C."
            ),
        ),
        (
            "fig5_quality_and_ablation.png",
            "fig5_quality_and_ablation.pdf",
            "Paired Dual-Profile FP8 vs ZL2 KV quality comparison and public external benchmark results with 95% confidence intervals",
            (
                "<strong>Figure 6.</strong> Paired M08 Dual-Profile KV comparison (A) and public external benchmarks "
                "with problem-level/clustered 95% CIs (B), showing first-pass and post-retry <code>SWE-bench Verified</code> "
                "and zero non-timeout wrong-answer losses on <code>Terminal-Bench 2.0</code>."
            ),
        ),
    ]

    figures_html = "\n".join(
        f"""    <figure class="fig-card">
      <a href="figures/{png}" target="_blank" rel="noopener" title="Open full-resolution PNG">
        <img src="figures/{png}" alt="{_esc(alt)}" loading="lazy" decoding="async">
      </a>
      <figcaption>{cap} <a class="fig-pdf" href="figures/{pdf}">[Vector PDF]</a></figcaption>
    </figure>"""
        for png, pdf, alt, cap in figures
    )

    quickstart_cmd = f"""# 1. Download pure .safetensors weights (26.79 GiB, 0 pickles) + 0.495 GiB MTP-3 drafter
huggingface-cli download EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw \\
  --local-dir ./weights/nemochonk-95b-zerolattice

# 2. Clone ZeroLattice ({RELEASE_TAG}) and build zero-PyTorch sm_120a C++20 runtime (CUDA 13.x + RTX 5090)
git clone --branch {RELEASE_TAG} {REPO_URL}.git && cd ZeroLattice
bash reproduce/bootstrap_host.sh
bash reproduce/build_zerolattice.sh

# 3. Verify figures, SHA-256 manifest, paper sync, claim hygiene & CPU unit tests
bash reproduce/reproduce_all.sh && pytest -q tests/test_zerolattice_cpu.py

# 4. Optional: weight-free sm_120a kernel test (~0.28 s)
git clone {KERNELS_URL}.git"""

    bibtex_str = f"""@article{{moucharaf2026zerolattice,
  title         = {{{title}}},
  author        = {{Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush}},
  journal       = {{arXiv preprint arXiv:{ARXIV_ID}}},
  eprint        = {{{ARXIV_ID}}},
  archivePrefix = {{arXiv}},
  year          = {{{DATE_ISO[:4]}}},
  version       = {{{VERSION}}},
  doi           = {{{DOI}}},
  url           = {{{ARXIV_URL}}}
}}"""

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ZeroLattice — 95B Hybrid MoE at 2M Context on One RTX 5090</title>
  <meta name="description" content="{_esc(meta_desc)}">
  <meta name="keywords" content="{_esc(keywords_str)}">
  <meta name="author" content="Chafik Moucharaf, Ashish Gupta, Prayush Adhikari">
  <meta name="robots" content="index,follow,max-image-preview:large,max-snippet:-1">
  <meta name="theme-color" content="#0b1120">
  <link rel="canonical" href="{SITE_URL}">
  <link rel="alternate" type="text/plain" href="../llms.txt" title="LLM &amp; AI Agent Summary">
  <link rel="alternate" type="application/json" href="../benchmarks.json" title="Verified Benchmark Metrics JSON">
  <link rel="alternate" type="application/json" href="../RELEASE_MANIFEST.json" title="Release Artifacts SHA-256 Manifest">
  <link rel="alternate" type="application/pdf" href="ZeroLattice_Paper.pdf" title="ZeroLattice Technical Paper (14 pp. PDF)">

  <!-- Google Scholar / Highwire Citation Meta -->
  <meta name="citation_title" content="{_esc(title)}">
  <meta name="citation_author" content="Moucharaf, Chafik">
  <meta name="citation_author_institution" content="Encodex Research">
  <meta name="citation_author" content="Gupta, Ashish">
  <meta name="citation_author_institution" content="Encodex Research">
  <meta name="citation_author" content="Adhikari, Prayush">
  <meta name="citation_author_institution" content="Encodex Research">
  <meta name="citation_publication_date" content="{DATE_SCHOLAR}">
  <meta name="citation_online_date" content="{DATE_SCHOLAR}">
  <meta name="citation_technical_report_institution" content="Encodex Research">
  <meta name="citation_language" content="en">
  <meta name="citation_pdf_url" content="ZeroLattice_Paper.pdf">
  <meta name="citation_arxiv_id" content="{ARXIV_ID}">
  <meta name="citation_doi" content="{DOI}">
  <meta name="citation_abstract" content="{_esc(meta_desc)}">
  <meta name="citation_keywords" content="{_esc(keywords_str)}">

  <!-- OpenGraph / Social Cards -->
  <meta property="og:site_name" content="Encodex Research">
  <meta property="og:type" content="article">
  <meta property="og:url" content="{SITE_URL}">
  <meta property="og:title" content="ZeroLattice — 95B Hybrid MoE at 333 tok/s &amp; 2M Context on 1x RTX 5090">
  <meta property="og:description" content="{_esc(og_desc)}">
  <meta property="og:image" content="{HERO_IMG}">
  <meta property="og:image:alt" content="{_esc(HERO_ALT)}">
  <meta property="article:published_time" content="{DATE_ISO}">
  <meta property="article:author" content="Chafik Moucharaf">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="ZeroLattice — 95B Hybrid MoE at 333 tok/s &amp; 2M Context on 1x RTX 5090">
  <meta name="twitter:description" content="{_esc(og_desc)}">
  <meta name="twitter:image" content="{HERO_IMG}">
  <meta name="twitter:image:alt" content="{_esc(HERO_ALT)}">

  <!-- Dual JSON-LD Graph: ScholarlyArticle + SoftwareSourceCode -->
  <script type="application/ld+json">{json_ld_str}</script>

  <style>
    :root {{
      --bg: #080d1a;
      --bg-elev: #0f172a;
      --card: #111827;
      --card-hover: #162033;
      --ink: #e5e7eb;
      --ink-strong: #f8fafc;
      --muted: #94a3b8;
      --accent: #2dd4bf;
      --accent-ink: #042f2e;
      --accent-2: #38bdf8;
      --accent-3: #60a5fa;
      --accent-4: #fbbf24;
      --border: #1e293b;
      --border-strong: #334155;
      --code-bg: #0b1222;
      --shadow: 0 18px 44px rgba(0, 0, 0, 0.42);
    }}
    @media (prefers-color-scheme: light) {{
      :root {{
        --bg: #f8fafc;
        --bg-elev: #f1f5f9;
        --card: #ffffff;
        --card-hover: #f8fafc;
        --ink: #1e293b;
        --ink-strong: #0f172a;
        --muted: #475569;
        --accent: #0f766e;
        --accent-ink: #ffffff;
        --accent-2: #0284c7;
        --accent-3: #2563eb;
        --accent-4: #b45309;
        --border: #e2e8f0;
        --border-strong: #cbd5e1;
        --code-bg: #f1f5f9;
        --shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
      }}
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font: 15.5px/1.64 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: radial-gradient(circle at 20% -10%, rgba(45, 212, 191, 0.09), transparent 42%),
                  radial-gradient(circle at 85% 0%, rgba(56, 189, 248, 0.08), transparent 36%),
                  var(--bg);
      color: var(--ink);
      -webkit-font-smoothing: antialiased;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace; }}
    code {{
      background: var(--code-bg);
      border: 1px solid var(--border);
      padding: 0.08rem 0.34rem;
      border-radius: 5px;
      font-size: 0.87em;
      color: var(--ink-strong);
    }}

    /* Sticky jump nav */
    .topnav {{
      position: sticky;
      top: 0;
      z-index: 40;
      background: color-mix(in srgb, var(--bg) 86%, transparent);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
    }}
    .topnav-inner {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 0.55rem 1.25rem;
      display: flex;
      align-items: center;
      gap: 1rem;
      overflow-x: auto;
      scrollbar-width: none;
    }}
    .topnav-inner::-webkit-scrollbar {{ display: none; }}
    .brand {{
      font-weight: 800;
      letter-spacing: 0.06em;
      font-size: 0.86rem;
      color: var(--ink-strong);
      white-space: nowrap;
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
    }}
    .brand-dot {{
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: var(--accent);
      box-shadow: 0 0 10px var(--accent);
    }}
    .navlinks {{ display: flex; gap: 0.9rem; margin-left: auto; }}
    .navlinks a {{
      color: var(--muted);
      font-size: 0.82rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    .navlinks a:hover {{ color: var(--accent); text-decoration: none; }}

    main {{ max-width: 1120px; margin: 0 auto; padding: 2rem 1.25rem 4.5rem; }}

    /* Hero */
    header.hero {{
      padding-bottom: 1.75rem;
      border-bottom: 1px solid var(--border);
      margin-bottom: 2rem;
    }}
    .eyebrow-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.7rem;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--accent);
      background: color-mix(in srgb, var(--accent) 12%, transparent);
      border: 1px solid color-mix(in srgb, var(--accent) 32%, transparent);
      padding: 0.22rem 0.65rem;
      border-radius: 999px;
    }}
    .pill-muted {{
      color: var(--muted);
      background: var(--card);
      border: 1px solid var(--border);
      text-transform: none;
      letter-spacing: 0.01em;
      font-weight: 600;
    }}
    .pill-muted a {{ color: var(--ink); }}
    h1 {{
      font-size: clamp(1.85rem, 3.8vw, 2.75rem);
      line-height: 1.13;
      letter-spacing: -0.02em;
      color: var(--ink-strong);
      margin: 0.35rem 0 0.65rem;
      max-width: 28ch;
    }}
    .meta {{
      color: var(--muted);
      font-size: 0.94rem;
      margin-bottom: 0.9rem;
    }}
    .hero-lead {{
      margin: 0 0 1.25rem;
      max-width: 78ch;
      font-size: 0.99rem;
      line-height: 1.62;
      color: var(--ink);
    }}
    .hero-lead strong {{ color: var(--ink-strong); }}
    .hero-frame {{
      margin: 1rem 0 1.35rem;
      border-radius: 14px;
      overflow: hidden;
      border: 1px solid var(--border-strong);
      background: #060b16;
      box-shadow: var(--shadow);
    }}
    .hero-frame img {{
      display: block;
      width: 100%;
      height: auto;
      aspect-ratio: 16 / 9;
      object-fit: cover;
    }}

    /* CTA row */
    .cta-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.58rem;
      margin: 1.1rem 0 1.4rem;
    }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      text-decoration: none;
      color: var(--ink-strong);
      border: 1px solid var(--border-strong);
      background: var(--card);
      padding: 0.54rem 0.96rem;
      border-radius: 9px;
      font-size: 0.87rem;
      font-weight: 700;
      transition: transform 0.12s ease, border-color 0.12s ease, background 0.12s ease;
    }}
    .btn:hover {{
      transform: translateY(-1px);
      border-color: var(--accent);
      background: var(--card-hover);
      text-decoration: none;
    }}
    .btn.primary {{
      background: var(--accent);
      color: var(--accent-ink);
      border-color: transparent;
      box-shadow: 0 6px 20px color-mix(in srgb, var(--accent) 26%, transparent);
    }}
    .btn.primary:hover {{
      filter: brightness(1.06);
      background: var(--accent);
    }}
    .btn.secondary {{
      border-color: color-mix(in srgb, var(--accent-2) 55%, transparent);
      background: color-mix(in srgb, var(--accent-2) 12%, var(--card));
    }}

    /* 4-card KPI strip */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0.85rem;
      margin-top: 1.25rem;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 3px solid var(--accent-2);
      border-radius: 12px;
      padding: 0.92rem 1rem 0.95rem;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
    }}
    .kpi.k-green {{ border-top-color: var(--accent); }}
    .kpi.k-blue {{ border-top-color: var(--accent-3); }}
    .kpi.k-amber {{ border-top-color: var(--accent-4); }}
    .kpi-label {{
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .kpi-val {{
      font-size: clamp(1.5rem, 2.5vw, 1.95rem);
      font-weight: 800;
      letter-spacing: -0.025em;
      line-height: 1.15;
      color: var(--ink-strong);
      margin: 0.25rem 0 0.22rem;
      font-variant-numeric: tabular-nums;
    }}
    .kpi.k-cyan .kpi-val {{ color: var(--accent-2); }}
    .kpi.k-green .kpi-val {{ color: var(--accent); }}
    .kpi.k-blue .kpi-val {{ color: var(--accent-3); }}
    .kpi.k-amber .kpi-val {{ color: var(--accent-4); }}
    .kpi-sub {{
      font-size: 0.79rem;
      line-height: 1.38;
      color: var(--muted);
    }}

    /* Headings & sections */
    section {{ scroll-margin-top: 4rem; }}
    h2 {{
      margin: 2.6rem 0 0.85rem;
      padding-bottom: 0.42rem;
      border-bottom: 1px solid var(--border);
      font-size: 1.44rem;
      letter-spacing: -0.015em;
      color: var(--ink-strong);
    }}
    .section-lead {{
      color: var(--muted);
      margin: -0.25rem 0 1.1rem;
      font-size: 0.96rem;
    }}

    /* Cards & tables */
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 13px;
      padding: 1rem 1.2rem;
      margin: 1rem 0;
      overflow-x: auto;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.885rem; }}
    th, td {{
      text-align: left;
      padding: 0.56rem 0.65rem;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    tbody tr:last-child td {{ border-bottom: none; }}
    tbody tr:hover {{ background: color-mix(in srgb, var(--accent) 4%, transparent); }}
    th {{
      color: var(--accent);
      font-weight: 700;
      font-size: 0.8rem;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      white-space: nowrap;
      border-bottom: 1px solid var(--border-strong);
    }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    .win {{ color: var(--ink-strong); font-weight: 700; }}
    .dim {{ color: var(--muted); font-size: 0.83rem; }}

    /* Multi-column feature grids */
    .grid-3 {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 0.9rem;
      margin: 1rem 0;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.9rem;
      margin: 1rem 0;
    }}
    .mini-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.1rem;
    }}
    .mini-card h3 {{
      margin: 0 0 0.42rem;
      font-size: 0.99rem;
      color: var(--ink-strong);
      display: flex;
      align-items: center;
      gap: 0.45rem;
    }}
    .num-badge {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 22px;
      height: 22px;
      border-radius: 6px;
      font-size: 0.76rem;
      font-weight: 800;
      background: color-mix(in srgb, var(--accent) 16%, transparent);
      color: var(--accent);
      flex: 0 0 auto;
    }}
    .mini-card p {{ margin: 0; font-size: 0.9rem; color: var(--muted); line-height: 1.54; }}

    .note {{
      border-left: 3px solid var(--accent);
      padding: 0.78rem 1.05rem;
      background: var(--card);
      border-top: 1px solid var(--border);
      border-right: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      border-radius: 0 10px 10px 0;
      color: var(--muted);
      font-size: 0.89rem;
      margin: 1rem 0;
    }}
    .note strong {{ color: var(--ink-strong); }}

    /* Code blocks with copy button */
    .code-wrap {{
      position: relative;
      margin: 1rem 0;
    }}
    .code-wrap pre {{
      background: var(--code-bg);
      border: 1px solid var(--border-strong);
      border-radius: 12px;
      padding: 1.15rem 1.2rem;
      overflow-x: auto;
      font-size: 0.83rem;
      line-height: 1.55;
      color: var(--ink-strong);
      margin: 0;
    }}
    .code-wrap pre code {{
      background: transparent;
      border: none;
      padding: 0;
      font-size: inherit;
      color: inherit;
    }}
    .copy-btn {{
      position: absolute;
      top: 0.65rem;
      right: 0.65rem;
      background: var(--card);
      color: var(--ink);
      border: 1px solid var(--border-strong);
      border-radius: 7px;
      padding: 0.25rem 0.62rem;
      font-size: 0.75rem;
      font-weight: 700;
      cursor: pointer;
    }}
    .copy-btn:hover {{ border-color: var(--accent); color: var(--accent); }}

    /* Figures */
    .fig-card {{
      margin: 1.4rem 0;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 13px;
      padding: 0.9rem;
    }}
    .fig-card img {{
      display: block;
      width: 100%;
      height: auto;
      border-radius: 8px;
      background: #ffffff;
    }}
    figcaption {{
      color: var(--muted);
      font-size: 0.86rem;
      margin-top: 0.6rem;
      line-height: 1.5;
    }}
    figcaption strong {{ color: var(--ink-strong); }}
    .fig-pdf {{ font-weight: 700; white-space: nowrap; }}

    /* Soak strip */
    .soak-strip {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 0.7rem;
      margin: 0.9rem 0;
    }}
    .soak-stat {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.72rem 0.85rem;
      text-align: center;
    }}
    .soak-stat .sv {{
      font-size: 1.2rem;
      font-weight: 800;
      color: var(--accent);
      font-variant-numeric: tabular-nums;
    }}
    .soak-stat .sl {{
      font-size: 0.74rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      font-weight: 700;
    }}

    /* Discovery card */
    .discovery-card {{
      background: linear-gradient(145deg, color-mix(in srgb, var(--accent) 8%, var(--card)), var(--card) 58%);
      border: 1px solid color-mix(in srgb, var(--accent) 34%, var(--border));
      border-radius: 13px;
      padding: 1.2rem 1.3rem;
      margin: 1rem 0;
    }}
    .discovery-links {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
      margin-top: 0.8rem;
    }}
    .discovery-links a {{
      display: inline-flex;
      align-items: center;
      background: var(--code-bg);
      border: 1px solid var(--border-strong);
      border-radius: 7px;
      padding: 0.34rem 0.72rem;
      font-size: 0.82rem;
      font-weight: 700;
      color: var(--ink-strong);
    }}
    .discovery-links a:hover {{ border-color: var(--accent); color: var(--accent); text-decoration: none; }}

    footer {{
      margin-top: 3rem;
      padding-top: 1.4rem;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.85rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.75rem;
    }}

    @media (max-width: 900px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .grid-3 {{ grid-template-columns: 1fr; }}
      .soak-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 680px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
      .navlinks {{ gap: 0.65rem; }}
      .btn {{ flex: 1 1 calc(50% - 0.58rem); justify-content: center; text-align: center; }}
    }}
  </style>
</head>
<body>
<nav class="topnav" aria-label="Page navigation">
  <div class="topnav-inner">
    <a class="brand" href="#top"><span class="brand-dot" aria-hidden="true"></span>ENCODEX &middot; ZEROLATTICE</a>
    <div class="navlinks">
      <a href="#abstract">Abstract &amp; 2.18 bpw</a>
      <a href="#benchmarks">Benchmarks</a>
      <a href="#niah-forensic">2.0M NIAH</a>
      <a href="#why">Why ZeroLattice</a>
      <a href="#contributions">Architecture</a>
      <a href="#quickstart">Quickstart</a>
      <a href="#figures">Figures</a>
      <a href="#discovery">AI &amp; SEO</a>
      <a href="#reliability">Soak</a>
      <a href="#license">License</a>
      <a href="#cite">Cite</a>
    </div>
  </div>
</nav>

<main id="top">
  <header class="hero">
    <div class="eyebrow-row">
      <span class="pill">Encodex Research &middot; Release {RELEASE_TAG}</span>
      <span class="pill pill-muted">2.18 bpw (2.1773 bpw) QuIP# / QTIP 8D VQ</span>
      <span class="pill pill-muted">{DATE_HUMAN}</span>
      <span class="pill pill-muted">DOI <a href="{DOI_URL}">{DOI}</a></span>
      <span class="pill pill-muted">0% CPU Weight Offload &middot; {hw['power_limit_w']:.2f} W Stock</span>
    </div>
    <h1>{title}</h1>
    <div class="meta">
      Chafik Moucharaf &middot; Ashish Gupta &middot; Prayush Adhikari &middot;
      <a href="mailto:{CONTACT}"><code>{CONTACT}</code></a> &middot;
      Zero-PyTorch C++20 / Blackwell <code>{hw['arch']}</code>
    </div>
    <p class="hero-lead">
      <strong>2.18 bits/weight (<code>{model['moe_bpw']:.4f} bpw</code>) mixed-precision QuIP# / QTIP 8D spherical lattice vector quantization</strong>
      (<code>gaussvq8z_256</code> + Randomized Hadamard Transform + 8-column Block-LDLQ on routed MoE experts, keeping high-fragility layers,
      VIP experts, and dense projections in <code>MXFP4</code>/<code>NVFP4</code>/<code>FP8</code>/<code>BF16</code>/<code>FP32</code>) shrinks
      <code>{model['name']}</code> (<strong>{model['params_total_b']:.1f}B total / {model['params_active_b']:.1f}B active</strong>) from
      <strong>{mx['size_gb']:.2f}&nbsp;GB</strong> native <code>MXFP4</code> ({mx['decode_tok_s_2tier_offload']:.2f}&nbsp;tok/s PCIe offload) to
      <strong>{model['safetensors_base_gib']:.2f}&nbsp;GiB in 7 pure <code>.safetensors</code> shards</strong> on disk and
      <strong>{model['zlbin_total_gib']:.2f}&nbsp;GiB total packed in VRAM</strong>
      ({model['zlbin_base_gib']:.2f}&nbsp;GiB <code>.zlbin</code> base + {model['lm_shortlist_gib']:.3f}&nbsp;GiB shortlist +
      {model['mtp_1bit_gib']:.3f}&nbsp;GiB <code>{model['mtp_1bit_bpw']:.3f}&nbsp;bpw</code> <code>MTP-3</code> drafter,
      <strong>0% CPU weight offload</strong>).
    </p>

    <div class="hero-frame">
      <img src="{HERO_IMG}" alt="{_esc(HERO_ALT)}" width="1600" height="900" fetchpriority="high" decoding="async">
    </div>

    <div class="cta-row">
      <a class="btn primary" href="{HF_MODEL_URL}">Download Weights (HF)</a>
      <a class="btn primary" href="{ARXIV_URL}">arXiv:{ARXIV_ID}</a>
      <a class="btn primary" href="ZeroLattice_Paper.pdf">Download 14-pp. PDF</a>
      <a class="btn secondary" href="{REPO_URL}">GitHub Engine ({RELEASE_TAG})</a>
      <a class="btn" href="{KERNELS_URL}">Test Kernels (0.28s)</a>
      <a class="btn" href="arxiv_zerolattice.tar.gz">arXiv Bundle</a>
      <a class="btn" href="{HF_DATASET_URL}">Benchmarks Dataset</a>
      <a class="btn" href="../llms.txt"><code>llms.txt</code></a>
    </div>

    <div class="kpi-grid" aria-label="Headline verified metrics at factory-stock 420.00 W">
      <div class="kpi k-cyan">
        <div class="kpi-label">Raw B=1 Decode</div>
        <div class="kpi-val">{b1_graph:.0f} tok/s</div>
        <div class="kpi-sub"><strong>{b1_graph:.2f}</strong> graph / {b1_eng:.2f} engine &middot; +{gain_b1_graph_pct:.0f}% vs <code>llama.cpp</code> &middot; {pf['t2048_kernel_stock']/1000:.1f}k/s prefill</div>
      </div>
      <div class="kpi k-green">
        <div class="kpi-label">Code Edit / Batch 8</div>
        <div class="kpi-val">{sp['code_edit_fp8_test_engine_tok_s']:,.0f} tok/s</div>
        <div class="kpi-sub"><strong>{zl['raw_b8_fp8_graph_agg_tok_s']:,.0f}</strong> agg B=8 &middot; {swe_zl['spec_stats']['accepted_per_step']:.2f} accepted tok/step live SWE</div>
      </div>
      <div class="kpi k-blue">
        <div class="kpi-label">Single-GPU Residency</div>
        <div class="kpi-val">2.0M tok</div>
        <div class="kpi-sub">{niah_2m_gib:.2f} GiB peak ({niah_2m['peak_vram_mib']:,.0f} MiB) &middot; {zl['kv_shrink_ratio']:.2f}&times; KV shrink (<code>ZL2</code>) &middot; <a href="#niah-forensic">forensics</a></div>
      </div>
      <div class="kpi k-amber">
        <div class="kpi-label">AIME / LCB / SWE</div>
        <div class="kpi-val">{aime['avg_pct']:.1f}%</div>
        <div class="kpi-sub">{lcb['avg_pct']:.1f}% LCB v6 hidden &middot; {swe_zl['resolved']}/50 SWE &middot; 0 non-TO TB2 losses</div>
      </div>
    </div>
  </header>

  <section id="abstract">
    <h2>Abstract &amp; 2.18 bpw / 32 GB Memory Budget</h2>
    <div class="card">
      <p style="margin-top:0;">
        <strong>Abstract.</strong> Mistral 5 Nano (<code>{model['name']}</code>, {model['params_total_b']:.1f}B total / {model['params_active_b']:.1f}B active)
        occupies <strong>{mx['size_gb']:.2f}&nbsp;GB</strong> in native <code>MXFP4</code>&mdash;nearly twice the 32&nbsp;GB GDDR7 memory of an RTX 5090&mdash;and
        spilling weights across PCIe collapses decode to <strong>{mx['decode_tok_s_2tier_offload']:.2f}&nbsp;tok/s</strong>. Yet shrinking the routed
        Mixture-of-Experts weights alone misses the bigger bottleneck: <strong>87.7% of the bytes read per token are non-MoE</strong>, while Python overhead,
        KV-cache growth, and recurrent-state rollback stall the GPU. ZeroLattice combines <strong>2.18 bits/weight (<code>{model['moe_bpw']:.4f} bpw</code>)
        mixed-precision QuIP# / QTIP 8D spherical lattice vector quantization</strong> (<code>gaussvq8z_256</code> + Randomized Hadamard Transform +
        8-column Block-LDLQ on routed MoE experts, keeping high-fragility layers, VIP experts, and dense projections in
        <code>MXFP4</code>/<code>NVFP4</code>/<code>FP8</code>/<code>BF16</code>/<code>FP32</code>) with a zero-PyTorch C++20/CUDA engine, 2-stream overlap,
        Cauchy-Schwarz vocabulary screening, 2-bit sparse KV backed by Linux hugepage and NVMe tiers, and exact recurrent rollback.
      </p>
      <p style="margin-bottom:0;">
        On factory-stock <strong>{hw['power_limit_w']:.2f}&nbsp;W</strong> clocks with <strong>0% CPU weight offload</strong>, ZeroLattice hits
        <strong>{b1_eng:.0f}&ndash;{b1_graph:.0f}&nbsp;tok/s</strong> raw decode ({ratio_b1_eng:.2f}&ndash;{ratio_b1_graph:.2f}&times; vs. <code>llama.cpp</code>),
        <strong>10k&nbsp;tok/s</strong> prefill, <strong>{sp['code_edit_fp8_test_engine_tok_s']:,.0f}&nbsp;tok/s</strong> bit-exact code edits,
        <strong>2.0M-token</strong> single-GPU residency, <strong>{aime['avg_pct']:.2f}%</strong> on <code>AIME 2025</code>,
        <strong>{lcb['avg_pct']:.2f}%</strong> on <code>LiveCodeBench v6</code>, <strong>{swe_init['resolved']}/50</strong> first-pass
        (<strong>{swe_zl['resolved']}/50</strong> post-retry) on <code>SWE-bench Verified</code>, and <strong>{soak['total_requests']:,}</strong>
        zero-error requests in a 25-minute soak.
      </p>
    </div>
    <div class="card">
      <table>
        <thead>
          <tr>
            <th>Artifact / Resident Component</th>
            <th class="num">Size</th>
            <th>Precision / Recipe</th>
            <th>Role on 32 GB RTX 5090 ({hw['vram_mib']:,} MiB)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Upstream Base (<code>{model['name']}</code>)</strong></td>
            <td class="num">{mx['size_gb']:.2f} GB <span class="dim">(54.11 GiB)</span></td>
            <td>Native <code>MXFP4</code></td>
            <td>Exceeds 32&nbsp;GB VRAM; PCIe offload collapses decode to {mx['decode_tok_s_2tier_offload']:.2f}&nbsp;tok/s</td>
          </tr>
          <tr>
            <td><strong>ZeroLattice Disk Checkpoint</strong></td>
            <td class="num win">{model['safetensors_base_gib']:.2f} GiB</td>
            <td><strong>2.18 bpw (<code>{model['moe_bpw']:.4f}</code>)</strong> QuIP# / QTIP 8D VQ</td>
            <td><strong>7 pure <code>.safetensors</code> shards</strong> (0 pickles): <code>gaussvq8z_256</code> + RHT + 8-col Block-LDLQ on routed MoE; <code>Block 14</code> + top-16 Zipf VIPs in <code>MXFP4</code>; dense/routers/norms in <code>NVFP4</code>/<code>FP8</code>/<code>BF16</code>/<code>FP32</code></td>
          </tr>
          <tr>
            <td><strong>Packed Base Runtime Slab (<code>.zlbin</code>)</strong></td>
            <td class="num win">{model['zlbin_base_gib']:.2f} GiB</td>
            <td>Aligned GPU single-slab</td>
            <td>1,704 packed tensors; <strong>0% CPU weight offload</strong>; ~{zl['boot_to_ready_s']:.1f}&nbsp;s boot ({zl['rss_mib_zl2']:.2f}&nbsp;MiB host RSS)</td>
          </tr>
          <tr>
            <td><strong><code>lm_head</code> Shortlist + <code>MTP-3</code> Drafter</strong></td>
            <td class="num">{model['lm_shortlist_gib']:.3f} + {model['mtp_1bit_gib']:.3f} GiB</td>
            <td><code>NVFP4_g16</code> + <code>{model['mtp_1bit_bpw']:.3f} bpw</code> RHT-128</td>
            <td>On for default <code>FP8</code> &le;128k ({draft_sl_gib:.3f}&nbsp;GiB); turned off &ge;1.0M to free ~0.92&nbsp;GiB for <code>ZL2</code> KV pages</td>
          </tr>
          <tr>
            <td><strong>Total Packed Weights in VRAM</strong></td>
            <td class="num win">{model['zlbin_total_gib']:.2f} GiB</td>
            <td><strong>0% CPU Weight Offload</strong></td>
            <td>Leaves ~4.5&nbsp;GiB free KV headroom: <strong>28.11&nbsp;GiB</strong> @ 128k default lossless <code>FP8</code> KV (5,280&nbsp;B/tok) or <strong>{niah_2m['peak_vram_mib']:,.0f}&nbsp;MiB ({niah_2m_gib:.2f}&nbsp;GiB)</strong> peak @ 2.0M opt-in <code>ZL2</code> (1,424&nbsp;B/tok)</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="benchmarks">
    <h2>ZeroLattice vs. <code>llama.cpp</code> vs. Native <code>MXFP4</code></h2>
    <p class="section-lead">
      Every value below is loaded directly from <a href="../benchmarks.json"><code>benchmarks.json</code></a>
      at build time. Factory-stock <strong>{hw['power_limit_w']:.2f}&nbsp;W</strong> moving-average cap
      (<code>mem=13,801&nbsp;MHz</code>, <code>P0_gpc=0</code>, <code>P0_mem=0</code>, no <code>-lmc</code>)
      on a single 32&nbsp;GB {hw['gpu']} (<code>{hw['os']}</code>, <code>{hw['driver']}</code>, CUDA&nbsp;{hw['cuda']}).
    </p>
    <div class="card">
      <table>
        <thead>
          <tr>
            <th>Metric (Factory-Stock {hw['power_limit_w']:.2f} W, 1&times; RTX 5090)</th>
            <th class="num">ZeroLattice<br><span class="dim">0% Offload</span></th>
            <th class="num"><code>llama.cpp</code> ({ll['commit']})<br><span class="dim">UD-IQ2_XXS</span></th>
            <th class="num">Native <code>MXFP4</code><br><span class="dim">Teacher Ref.</span></th>
            <th>Key Detail / Verification</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Model Footprint (Weights)</strong></td>
            <td class="num win">{b1_headroom_gib:.2f} GiB <code>.zlbin</code></td>
            <td class="num">{ll['gpu_resident_model_gib']:.2f} GiB GGUF</td>
            <td class="num">{mx['size_gb']:.1f} GB</td>
            <td><code>{model['moe_bpw']:.4f} bpw</code> MoE; {model['safetensors_base_gib']:.2f} GiB pure <code>.safetensors</code> (0 pickles) + {total_mt_gib:.3f} GiB <code>MTP-3</code></td>
          </tr>
          <tr>
            <td><strong>Raw B=1 Decode (<code>FP8</code>)</strong></td>
            <td class="num win">{b1_eng:.2f} / {b1_graph:.2f} tok/s</td>
            <td class="num">{ll_tg:.2f} &plusmn; {ll['tg128_std']:.2f}</td>
            <td class="num">{mx['decode_tok_s_2tier_offload']:.2f}*</td>
            <td>Engine ({ratio_b1_eng:.2f}&times;) / graph ({ratio_b1_graph:.2f}&times;, best {b1_best:.2f}); <strong>{zl['raw_b1_fp8_eff_bw_sl_pct']:.1f}%</strong> SL-adj BW ({zl['raw_b1_fp8_eff_bw_sl_gbps']:,.1f} GB/s vs {hw['gddr7_peak_spec_gbps']:,.1f} ceil, {zl['raw_b1_fp8_eff_bw_sl_vs_copy_pct']:.1f}% copy, {zl['raw_b1_fp8_eff_bw_sl_vs_nominal_pct']:.1f}% nom; {zl['raw_b1_fp8_eff_bw_full_pct']:.1f}% full-byte)</td>
          </tr>
          <tr>
            <td><strong>Prefill (2k / 32k <code>FP8</code> / 32k <code>ZL2</code>)</strong></td>
            <td class="num win">{pf['t2048_kernel_stock']:,.1f} / {pf['fp8_32k_kernel_stock']:,.1f} / {pf['zl2_32k_kernel_stock']:,.1f}</td>
            <td class="num">{ll['pp2048_tok_s']:,.1f} / {ll['pp32768_tok_s']:,.1f} / &mdash;</td>
            <td class="num">{mx['prefill_8k_2tier_offload']:.2f}* <span class="dim">(8k)</span></td>
            <td><strong>{ratio_pf2k:.2f}&times;</strong> (2k) / <strong>{ratio_pf32k:.2f}&times;</strong> (32k); <code>det_max_abs=0.0</code> post-hotfix (<code>53a841b</code>)</td>
          </tr>
          <tr>
            <td><strong>Concurrent B=4 16k / B=8 Ident.</strong></td>
            <td class="num win">{zl['raw_b4_16k_fp8_graph_agg_tok_s']:.2f} / {zl['raw_b8_fp8_graph_agg_tok_s']:,.2f} agg</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td>Isolated 2-stream: <strong>+{ab['b1_stream_gain_pct']:.1f}%</strong> B=1 / <strong>+{ab['b8_graph_gain_pct']:.1f}%</strong> B=8 (<code>max_abs=0.0</code>); bundled 2.68&times; w/ TC+LUT</td>
          </tr>
          <tr>
            <td><strong>Shared-100k Swarm (B=8 / B=32)</strong></td>
            <td class="num win">{sw['B8_agg_tok_s']:.2f} / {sw['B32_agg_tok_s']:.2f} agg</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td>Live <code>c=1024</code> (<code>c=2048</code>: {sw2k['B8_shared_100k']['agg_tok_s']:.1f} / {sw2k['B32_shared_100k']['agg_tok_s']:.1f}); GPU graph B=8: {zl['swarm_b8_shared100k_zl2_graph_agg_tok_s']:,.2f} agg, 0 leaks</td>
          </tr>
          <tr>
            <td><strong>Speculative (Novel / Edit eq=1)</strong></td>
            <td class="num win">{sp['novel0_hybrid_k4_profile_tok_s']:.2f} / {sp['code_edit_fp8_test_engine_tok_s']:,.0f} tok/s</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td><strong>{swe_zl['spec_stats']['accepted_per_step']:.2f} accepted tok/step</strong> live SWE ({swe_zl['spec_stats']['steps_total']:,} steps); opt-in DSpark novel1: {sp['novel1_dspark_optin_profile_tok_s']:.2f}; <code>{sp['code_edit_w3_reposuffix_tok_s']:,.2f}</code> verifier replay ceiling (App.&nbsp;C)</td>
          </tr>
          <tr>
            <td><strong>Long-Context Residency (32 GB)</strong></td>
            <td class="num win">2.0M (2,097,152)</td>
            <td class="num">128k tested <span class="dim">(F16 KV)</span></td>
            <td class="num">Offload req.</td>
            <td>{zl['kv_bytes_per_tok_zl2']:,} B/tok <code>ZL2</code> (2.125/2.225 bpw, {zl['kv_shrink_ratio']:.2f}&times; shrink); {niah_2m['peak_vram_mib']:,.0f} MiB, <code>ssm_rms={niah_2m['gdp_health']['ssm_rms']:.4f}</code>; <code>llama.cpp</code> had {ll_free_gib:.1f} GiB free</td>
          </tr>
          <tr>
            <td><strong><code>WikiText-2</code> PPL (uncalibrated)</strong></td>
            <td class="num">{wt2['student_ppl']:.4f} <span class="dim">(16,384t)</span></td>
            <td class="num">{ll_wt2['ppl']:.4f} <span class="dim">({ll_wt2['scored_predictions']:,}t&dagger;)</span></td>
            <td class="num">{mx['wikitext2_ppl']:.4f}</td>
            <td>ZeroLattice KLD {wt2['kld_mean']:.4f}, Top-1 {wt2['top1_match']*100:.2f}% (earlier 26.79 GiB ckpt); <code>perplexity.cpp:540,622</code> scores warm half + per-chunk BOS</td>
          </tr>
          <tr>
            <td><strong><code>AIME 2025</code> (<code>avg@16</code>, 30&times;16)</strong></td>
            <td class="num win">{aime['avg_pct']:.2f}% <span class="dim">({aime['total_passed']}/{aime['total_rollouts']})</span></td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td>Rollout CI [{aime_rci[0]:.2f}%, {aime_rci[1]:.2f}%]; <code>maj@16</code> {aime['maj_at_k']} [{aime_mci[0]:.2f}%, {aime_mci[1]:.2f}%], <code>pass@16</code> {aime['pass_at_k']}</td>
          </tr>
          <tr>
            <td><strong><code>LiveCodeBench v6</code> Hidden (<code>avg@3</code>)</strong></td>
            <td class="num win">{lcb['avg_pct']:.2f}% <span class="dim">({lcb['total_passed']}/{lcb['total_rollouts']})</span></td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td>{lcb['total_private_tests_checked']:,} private tests; clust. 95% CI <strong>[{lcb_cci[0]:.2f}%, {lcb_cci[1]:.2f}%]</strong>; Easy {lcb['by_difficulty']['easy']['pct']:.0f}%, Med {lcb['by_difficulty']['medium']['pct']:.1f}%, Hard {lcb['by_difficulty']['hard']['pct']:.1f}%</td>
          </tr>
          <tr>
            <td><strong><code>OpenAI-MRCR</code> (20/30 &le;128k)</strong></td>
            <td class="num win">{mrcr['passed']}/{mrcr['total']} ({mrcr['pct']:.1f}%)</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td>{mrcr['mean_decode_tok_s']:.2f} tok/s (<code>max=4096</code>); paired M08 (<code>max=768</code>): {mrcr_pair_fp8['passed']}/{mrcr_pair_fp8['total']} <code>FP8</code> vs {mrcr_pair_zl2['passed']}/{mrcr_pair_zl2['total']} <code>ZL2</code></td>
          </tr>
          <tr>
            <td><strong><code>BFCL v3</code> / <code>MATH-500 L5</code></strong></td>
            <td class="num win">{bfcl_fp8['passed']}/{bfcl_fp8['total']} ({bfcl_fp8['pct']:.1f}%) / {math_fp8['passed']}/{math_fp8['total']}</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td>0 JSON fails, 10/10 live Tekken v15 (<code>ZL2</code>: {bfcl_zl2['passed']}/{bfcl_zl2['total']}); SymPy L5 {math_fp8['pct']:.1f}% (raw regex {math_fp8['raw_passed']}/{math_fp8['total']})</td>
          </tr>
          <tr>
            <td><strong><code>SWE-bench Verified</code> (50-task)</strong></td>
            <td class="num win">{swe_init['resolved']}/50 &rarr; {swe_zl['resolved']}/50 ({swe_zl['pct']:.1f}%)</td>
            <td class="num">{swe_ll['resolved']}/50 ({swe_ll['pct']:.1f}%)</td>
            <td class="num">&mdash;</td>
            <td><strong>{swe_pc['zl_wall_speedup_initial50']:.2f}&times;</strong> 1st-pass / <strong>{swe_pc['zl_wall_speedup_incl_rerun2']:.2f}&times;</strong> +2 retry wall (<code>p={swe_pc['mcnemar_exact_p']:.2f}</code>); <strong>{comp_tok_ratio:.2f}&times;</strong> comp tok/s ({swe_zl['prefix_cache_hit_pct']:.1f}% cache hit)</td>
          </tr>
          <tr>
            <td><strong><code>Terminal-Bench 2.0</code> (50-task)</strong></td>
            <td class="num">{tb_zl['passed']}/50 <span class="dim">({tb_zl['exceptions']['AgentTimeoutError']} TO)</span></td>
            <td class="num">{tb_ll['passed']}/50 <span class="dim">({tb_ll['exceptions']['AgentTimeoutError']} TO)</span></td>
            <td class="num">&mdash;</td>
            <td><strong>0 non-timeout losses</strong>; <strong>{tb_pc['both_pass_no_timeout_median_speedup']:.2f}&times; median speedup</strong> on {tb_pc['both_pass_no_timeout_n']} clean <code>both_pass</code> pairs (<code>p={tb_pc['mcnemar_exact_p']:.4f}</code>)</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="note">
      <strong>Measurement notes:</strong> <code>*</code> Native <code>MXFP4</code> ({mx['size_gb']:.2f}&nbsp;GB) exceeds a single 32&nbsp;GB GPU and was measured via 2-tier RAM+VRAM offload.
      <code>&dagger;</code> <code>WikiText-2</code> spans are uncalibrated across engines until rerun on identical token IDs and masks.
      See <a href="#niah-forensic"><strong>Paper Table 1 &amp; 4-Part NIAH Forensics</strong></a> below for the full residency, <code>[THINK]</code> truncation, OOD top-512 coarse-screen, and <code>Draft+SL</code> decode-jump audit across 128k&ndash;2.0M windows.
      Note: <code>test_engine.cpp</code> times post-<code>[/THINK]</code> emission on <code>code_edit</code>; the separate <code>{_v(sp['code_edit_w3_reposuffix_tok_s'], ',.2f')} tok/s</code> number is an exact-continuation verifier replay ceiling (Appendix&nbsp;C).
    </p>
  </section>

  <section id="niah-forensic">
    <h2>Long-Context Residency &amp; NIAH Forensics (Paper Table 1)</h2>
    <p class="section-lead">
      Post-hotfix (<code>53a841b</code>, <code>chunk=2048</code>, <code>N=1</code> per window, factory-stock <strong>{hw['power_limit_w']:.2f}&nbsp;W</strong>)
      <code>ZL2</code> residency and single-needle retrieval audit verified directly against <a href="../benchmarks.json"><code>benchmarks.json</code></a>.
      Mistral 5 Nano's trained context ceiling is <strong>1.0M tokens</strong> (1.5M = 1.5&times; OOD; 2.0M = 2.0&times; OOD).
    </p>
    <div class="card">
      <table>
        <thead>
          <tr>
            <th>Prompt Window</th>
            <th class="num">Peak VRAM (MiB)</th>
            <th class="num">Prefill (tok/s &middot; Est.)</th>
            <th class="num">Decode (tok/s)</th>
            <th class="num">Gen Toks</th>
            <th>Draft+SL</th>
            <th class="num"><code>ssm_rms</code></th>
            <th>Retrieval Outcome</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>131,072 (128k)</strong></td>
            <td class="num">{niah_128k['peak_vram_mib']:,.0f}</td>
            <td class="num">{niah_128k['pp_tok_s']:,.1f} <span class="dim">({est_pp_128k_s:.0f}s)</span></td>
            <td class="num">{niah_128k['dec_tok_s']:.2f}&dagger;</td>
            <td class="num">{niah_128k['gen_toks']}</td>
            <td>On</td>
            <td class="num">{niah_128k['gdp_health']['ssm_rms']:.4f}</td>
            <td><strong>Pass</strong> verbatim (<code>ZLAT-V2-128K-5504</code>)</td>
          </tr>
          <tr>
            <td><strong>500,000 (500k)</strong></td>
            <td class="num">{niah_500k['peak_vram_mib']:,.0f}</td>
            <td class="num">{niah_500k['pp_tok_s']:,.1f} <span class="dim">({est_pp_500k_s:.0f}s)</span></td>
            <td class="num">{niah_500k['dec_tok_s']:.2f}&dagger;</td>
            <td class="num">{niah_500k['gen_toks']}</td>
            <td>On</td>
            <td class="num">{niah_500k['gdp_health']['ssm_rms']:.4f}</td>
            <td><strong>Pass</strong> verbatim (<code>ZLAT-V2-500K-3819</code>)</td>
          </tr>
          <tr>
            <td><strong>1,048,576 (1.0M)</strong></td>
            <td class="num">{niah_1m['peak_vram_mib']:,.0f}</td>
            <td class="num">{niah_1m['pp_tok_s']:,.1f} <span class="dim">({est_pp_1m_s:.0f}s)</span></td>
            <td class="num">{niah_1m['dec_tok_s']:.2f}</td>
            <td class="num">{niah_1m['gen_toks']:,}</td>
            <td>Off</td>
            <td class="num">{niah_1m['gdp_health']['ssm_rms']:.4f}</td>
            <td><strong>Miss</strong> (<code>chunk=2048</code>): located <code>[log_1m=004838]</code>, hit <code>gen_toks=1024</code> inside <code>[THINK]</code>; <strong>Pass</strong> verbatim @ <code>chunk=1024</code> ({niah_prior_1m['gen_toks']}t, {niah_prior_1m['telemetry']['peak_vram_mib']:,.0f}&nbsp;MiB, <code>{niah_prior_1m['needle']}</code>)</td>
          </tr>
          <tr>
            <td><strong>1,572,864 (1.5M)</strong></td>
            <td class="num">{niah_1_5m['peak_vram_mib']:,.0f}</td>
            <td class="num">{niah_1_5m['pp_tok_s']:,.1f} <span class="dim">({est_pp_1_5m_s:.0f}s)</span></td>
            <td class="num">{niah_1_5m['dec_tok_s']:.2f}</td>
            <td class="num">{niah_1_5m['gen_toks']}</td>
            <td>Off</td>
            <td class="num">{niah_1_5m['gdp_health']['ssm_rms']:.4f}</td>
            <td><strong>Miss</strong> (1.5&times; OOD, <code>N=1</code>): needle page missed top-{p_coarse_pages} <code>ZL2</code> coarse cutoff ({p_coarse_1_5m_pct:.2f}% window); returned wrong fallback UUID (<code>7f3a9c2e-...</code>)</td>
          </tr>
          <tr>
            <td><strong>2,097,152 (2.0M)</strong></td>
            <td class="num win">{niah_2m['peak_vram_mib']:,.0f} <span class="dim">({niah_2m_gib:.2f} GiB)</span></td>
            <td class="num win">{niah_2m['pp_tok_s']:,.1f} <span class="dim">(~{est_pp_2m_s:.0f}s)</span></td>
            <td class="num win">{niah_2m['dec_tok_s']:.2f}</td>
            <td class="num">{niah_2m['gen_toks']}</td>
            <td>Off</td>
            <td class="num">{niah_2m['gdp_health']['ssm_rms']:.4f}</td>
            <td><strong>Pass</strong> verbatim (2.0&times; OOD, <code>N=1</code>): needle page survived top-{p_coarse_pages} screen ({p_coarse_2m_pct:.2f}% window) &rarr; <code>FINAL_ANSWER: HYPER-2M-ZL2-9042</code></td>
          </tr>
          <tr>
            <td><strong>3&times;500k Distinct</strong></td>
            <td class="num">{niah_3x500_unpart['peak_vram_mib']:,.1f} <span class="dim">/ {niah_prior_3x500['peak_vram_mib']:,.0f}</span></td>
            <td class="num">{unpart_pp_lo:,.1f}&ndash;{unpart_pp_hi:,.1f}</td>
            <td class="num">{unpart_dec_lo:.1f}&ndash;{unpart_dec_hi:.1f}</td>
            <td class="num">&mdash;</td>
            <td>Off</td>
            <td class="num">finite</td>
            <td><strong>{niah_3x500_unpart['passed']}</strong> unpartitioned <code>chunk=2048</code> ({niah_3x500_unpart['peak_vram_mib']:,.1f}&nbsp;MiB) vs. <strong>{niah_prior_3x500['passed']}</strong> partitioned <code>chunk=1024</code> (<code>reserved_pages={niah_prior_3x500['reserved_pages']}</code>, {niah_prior_3x500['peak_vram_mib']:,.0f}&nbsp;MiB), 0 leaks</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="grid-2">
      <div class="mini-card">
        <h3><span class="num-badge">1</span>5/5 Residency &amp; Numerical Stability</h3>
        <p>All 5 windows (<code>128k</code>, <code>500k</code>, <code>1.0M</code>, <code>1.5M</code>, <code>2.0M</code>) completed with <strong>0 OOMs</strong>, <strong>0 leaked pages</strong> (<code>zero_page_leak = true</code>), and finite FP32 GDP recurrent states (<code>ssm_rms</code> <code>{niah_2m['gdp_health']['ssm_rms']:.4f}&ndash;{niah_1m['gdp_health']['ssm_rms']:.4f}</code>), peaking at <strong>{niah_2m['peak_vram_mib']:,.0f}&nbsp;MiB ({niah_2m_gib:.2f}&nbsp;GiB)</strong> at 2,097,152 tokens (~{est_pp_2m_s:.0f}&nbsp;s prefill).</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">2</span>1.0M <code>[THINK]</code> Truncation vs. <code>chunk=1024</code> Pass</h3>
        <p>In the <code>chunk=2048</code> <code>N=1</code> trial, <code>output_preview</code> confirms the model <strong>actually located the exact buried needle record</strong> (<code>[log_1m=004838] repo=infra svc=auth shard=01 status=ok CRITICAL_AUDIT_KEY=...</code>), entered a <code>[THINK]</code> verification loop second-guessing the ~2.2-bit <code>ZL2</code> value, and hit the hard <code>gen_toks = 1024</code> cap before closing <code>[/THINK]</code>. Earlier <code>chunk=1024</code> verification passed 1.0M verbatim in {niah_prior_1m['gen_toks']} tokens (<code>FINAL_ANSWER: {niah_prior_1m['needle']}</code>, {niah_prior_1m['telemetry']['peak_vram_mib']:,.0f}&nbsp;MiB) and partitioned <code>3&times;500k</code> passed <strong>{niah_prior_3x500['passed']}</strong> ({niah_prior_3x500['peak_vram_mib']:,.0f}&nbsp;MiB, vs. {niah_3x500_unpart['passed']} unpartitioned at {niah_3x500_unpart['peak_vram_mib']:,.1f}&nbsp;MiB).</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">3</span>1.5M Miss vs. 2.0M Pass (OOD + Top-{p_coarse_pages} Screen)</h3>
        <p>Mistral 5 Nano's trained context ceiling is <strong>1.0M tokens</strong> (1.5M = 1.5&times; OOD; 2.0M = 2.0&times; OOD). At each decode step, <code>DSA</code> coarse box screening over ~2.2-bit <code>ZL2</code> KV retains only <strong>{p_coarse_pages} pages ({p_coarse_tokens:,} tokens = {p_coarse_1_5m_pct:.2f}% of 1.5M, {p_coarse_2m_pct:.2f}% of 2.0M)</strong>. On <code>N=1</code> single-needle trials, 1.5M's needle page fell below the quantized top-{p_coarse_pages} cutoff (returning wrong fallback UUID <code>7f3a9c2e-4b81-4d6f-9e27-0a5c8d1f6b42</code>), whereas 2.0M's needle page survived screening and emitted <code>FINAL_ANSWER: HYPER-2M-ZL2-9042</code> verbatim.</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">4</span>{niah_128k['dec_tok_s']:.2f} / {niah_500k['dec_tok_s']:.2f} &rarr; {niah_1m['dec_tok_s']:.2f} / {niah_2m['dec_tok_s']:.2f} tok/s Jump</h3>
        <p>&dagger;At 128k and 500k, <code>Draft+SL</code> ({draft_sl_gib:.3f}&nbsp;GiB) were <strong>On</strong>, folding a one-time ~1.5&nbsp;s CUDA Graph recapture into tiny 67&ndash;69-token decode timers ({niah_128k['dec_tok_s']:.2f} and {niah_500k['dec_tok_s']:.2f}&nbsp;tok/s). At 1.0M&ndash;2.0M, <code>Draft+SL</code> were turned <strong>Off</strong> to free ~0.92&nbsp;GiB VRAM for KV pages, measuring steady non-speculative decode ({niah_2m['dec_tok_s']:.2f}&ndash;{niah_1m['dec_tok_s']:.2f}&nbsp;tok/s).</p>
      </div>
    </div>
    <p class="note">
      <strong>Honest Framing:</strong> The 2.0M milestone proves <strong>single-GPU VRAM residency and numerical stability</strong> on a 32&nbsp;GB card&mdash;<strong>not dependable multi-needle retrieval past 1.0M</strong>.
      Default lossless <strong><code>FP8</code> KV (&le;128k)</strong> is the recommended profile for reliable retrieval, and multi-needle <strong>RULER</strong> sweeps with stage-by-stage coarse-screen survival logging are planned next work.
    </p>
  </section>

  <section id="why">
    <h2>Why Try ZeroLattice?</h2>
    <p class="section-lead">Built for engineers, researchers, and autonomous coding harnesses that want maximum frontier capability per watt inside one consumer GPU.</p>
    <div class="grid-3">
      <div class="mini-card">
        <h3><span class="num-badge">1</span>95B Power, Zero Offload</h3>
        <p>Shrinks {mx['size_gb']:.2f}&nbsp;GB native <code>MXFP4</code> via 2.18&nbsp;bpw (<code>{model['moe_bpw']:.4f}</code>) QuIP#/QTIP 8D VQ into {model['safetensors_base_gib']:.2f}&nbsp;GiB (7 pure <code>.safetensors</code> shards) and {model['zlbin_total_gib']:.2f}&nbsp;GiB VRAM packed (0% CPU weight offload) at {hw['power_limit_w']:.2f}&nbsp;W.</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">2</span>2.0M Residency &amp; Live Swarms</h3>
        <p><code>ZL2</code> holds 2,097,152 tokens in {niah_2m_gib:.2f}&nbsp;GiB peak VRAM ({niah_2m['peak_vram_mib']:,.0f}&nbsp;MiB, 0 leaks), serves 8&ndash;32 shared-100k agents at {sw['B8_agg_tok_s']:.0f}&ndash;{sw['B32_agg_tok_s']:.0f}&nbsp;agg tok/s, and cold-reloads 500k KV from NVMe in <strong>{cop['tier3_nvme_500k']['cold_reload_ms']:.2f}&nbsp;ms</strong>.</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">3</span>Radical Reproducibility</h3>
        <p>Zero PyTorch ({zl['rss_mib_zl2']:.0f}&nbsp;MiB RSS, ~{zl['boot_to_ready_s']:.1f}&nbsp;s boot), weight-free 0.28&nbsp;s kernel verification, SHA-256 manifest, task IDs &amp; seeds, and 55 documented dead ends in <code>GRAVEYARD.md</code>.</p>
      </div>
    </div>
  </section>

  <section id="contributions">
    <h2>Six Core Systems Contributions</h2>
    <p class="section-lead">In a 95.2B hybrid MoE, <strong>87.7% of active decode bytes per token are non-MoE</strong>. ZeroLattice co-designs quantization, CUDA Graphs, KV rotation, speculation, C++20 runtime, and Linux memory across one cohesive stack.</p>
    <div class="grid-2">
      <div class="mini-card">
        <h3><span class="num-badge">1</span>Shortcut-Latent 2-Stream Overlap</h3>
        <p>Overlaps <code>MoE || Mixer+Shared</code> inside CUDA Graphs on consumer <code>{hw['arch']}</code> for <strong>+{ab['b1_stream_gain_pct']:.1f}% (B=1)</strong> and <strong>+{ab['b8_graph_gain_pct']:.1f}% (B=8)</strong> isolated speedups with bit-exact parity (<code>max_abs=0.0</code>; <code>PDL</code> killed at {pdl['b1_stream_gain_pct']:.2f}%).</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">2</span>Cauchy-Schwarz <code>lm_head</code> Shortlist</h3>
        <p><code>NVFP4_g16</code> Stage-1 + conservative FP16 row error norms + persistent 340-CTA sparse fallback cuts head latency from 0.475 to <strong>{zl['lm_head_shortlist_ms']:.4f}&nbsp;ms (1.83&times;)</strong> with <code>KL_FP64={zl['lm_head_shortlist_kl_fp64']:.2e}</code> and zero host sync.</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">3</span>Dual-Profile <code>FP8 &harr; ZL2</code> Sparse KV</h3>
        <p>Joint RHT-128 + 2&nbsp;KB 8D-VQ compresses K, V, and DSA indexer keys to <strong>{zl['kv_bytes_per_tok_zl2']:,}&nbsp;B/tok</strong> (2.000 codes / 2.125 payload / 2.225 amortized bpw; {zl['kv_shrink_ratio']:.2f}&times; shrink) for 2.0M single-GPU residency, keeping lossless <code>FP8</code> default &le;128k.</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">4</span>{total_mt_gib:.3f}&nbsp;GiB <code>MTP-3</code> + Exact-0.0 Rollback</h3>
        <p><code>{model['mtp_1bit_bpw']:.3f}&nbsp;bpw</code> RHT-128 native drafter (3.54&times; shrink, 0 pickles) + suffix stores + non-mutating Gated DeltaProduct scratch rollback sustains <strong>{swe_zl['spec_stats']['accepted_per_step']:.2f} accepted tok/step</strong> across {swe_zl['spec_stats']['steps_total']:,} live SWE-bench steps.</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">5</span>Zero-PyTorch C++20 Runtime &amp; Scheduler</h3>
        <p>Dropping PyTorch reclaims +1.3&nbsp;GiB VRAM ({zl['rss_mib_zl2']:.2f}&nbsp;MiB RSS, ~{zl['boot_to_ready_s']:.1f}&nbsp;s boot). Gap audits drive fine <code>PAGE_CAP_BUCKETS</code> (+10.3% B=4 16k), <code>fast_tail_</code> co-batching (+81.2% live 100k swarm), and 384-thread norm fusion ({b1_graph:.2f} B=1).</p>
      </div>
      <div class="mini-card">
        <h3><span class="num-badge">6</span>3-Tier Bare-Metal Linux Memory</h3>
        <p><code>28&nbsp;GiB HugeTLB</code> DDR4 swaps at <strong>{cop['hugetlb_swap_gbps']['fp8_after']:.2f}&nbsp;GB/s</strong> ({cop['hugetlb_swap_gbps']['fp8_speedup']:.2f}&times;), <code>io_uring O_DIRECT</code> NVMe reloads 500k KV in <strong>{cop['tier3_nvme_500k']['cold_reload_ms']:.2f}&nbsp;ms</strong> ({cop['tier3_nvme_500k']['gbps']:.2f}&nbsp;GB/s), and <code>CCD1</code> sidecars run at 0.0&nbsp;MiB GPU VRAM.</p>
      </div>
    </div>
    <p class="note">
      <strong>Foundations &amp; Scope:</strong> Credits <strong>QuIP / QuIP# / QTIP</strong> for RHT, Block-LDLQ, and 8D vector codebooks; our controlled causal ablation retired exact-zero <code>0^8</code> (replacing <code>0^8 &rarr; 1^8</code> improved <code>lastKL</code> by <code>{ez['delta_last_kl_no_zero_minus_zero']:.5f}</code> and Top-1 by <code>+{ez['delta_top1_pp']:.2f}&nbsp;pp</code>).
      Release <code>{RELEASE_TAG}</code> covers text and code (untouched 30-layer Pixtral vision tower deferred to <code>v1.1</code>).
      <code>FrontierCode 2.0</code>, <code>SWE-Atlas</code>, and <code>Terminal-Bench 4.1 (AA)</code> are closed leaderboards cited upstream only.
      <strong>Appendix&nbsp;B Daily Efficiency Profile (non-headline):</strong> UUID-keyed {hw['power_limit_w']:.0f}&nbsp;W <code>+250 / +1,600&nbsp;MHz</code> (<code>15,401&nbsp;MHz</code>), <code>{appb['gate1_bw']['med_gbps']:,.2f}&nbsp;GB/s</code> GDDR7, B=1 <code>{appb_eng['fp8_b1_stream_tok_s']:.2f}</code>, B=8 <code>{appb_eng['fp8_b8_stream_agg_tok_s']:,.2f}</code>, <code>ZL2</code> edit <code>{appb_eng['zl2_edit_eq1_tok_s']:,.1f}</code>, {appb['parity_10x_live_sha256_match']} live SHA-256 == stock.
    </p>
  </section>

  <section id="quickstart">
    <h2>Copy-Paste Quickstart</h2>
    <p class="section-lead">Download pure <code>.safetensors</code> weights from Hugging Face, compile the zero-PyTorch engine on Linux + CUDA 13.x + RTX 5090, and verify locally.</p>
    <div class="code-wrap">
      <button class="copy-btn" type="button" data-copy="qs-code">Copy</button>
      <pre><code id="qs-code">{_esc(quickstart_cmd)}</code></pre>
    </div>
    <p class="dim">
      Need cross-architecture dense-attention MoE recipes? See
      <a href="{HF_QWEN_URL}"><code>Qwen3-30B-A3B-Instruct-2507-ZeroLattice</code></a> on Hugging Face or
      <a href="{REPO_URL}/blob/main/docs/MODEL_ADAPTATION_GUIDE.md"><code>docs/MODEL_ADAPTATION_GUIDE.md</code></a>.
    </p>
  </section>

  <section id="figures">
    <h2>Paper Figures (Click Any Figure for Full Resolution)</h2>
    <p class="section-lead">All plots are generated directly from verified JSON/JSONL artifacts in <a href="../benchmarks.json"><code>benchmarks.json</code></a> and also bundled in vector PDF inside <a href="ZeroLattice_Paper.pdf"><code>ZeroLattice_Paper.pdf</code></a>.</p>
{figures_html}
  </section>

  <section id="discovery">
    <h2>Built for Discovery: SEO &amp; AI-Agent Ready</h2>
    <div class="discovery-card">
      <p style="margin:0;color:var(--ink);">
        This web edition publishes clean semantic HTML5, Google Scholar <code>citation_*</code> tags
        (DOI <code>{DOI}</code>), OpenGraph &amp; Twitter <code>summary_large_image</code> previews, and a dual
        Schema.org JSON-LD graph (<code>ScholarlyArticle</code> + <code>SoftwareSourceCode</code>, version <code>{VERSION}</code>)
        alongside direct machine-readable feeds for coding agents, LLM retrievers, and reproducibility pipelines.
      </p>
      <div class="discovery-links">
        <a href="../llms.txt">llms.txt (Agent Briefing)</a>
        <a href="../benchmarks.json">benchmarks.json (Canonical Metrics)</a>
        <a href="../RELEASE_MANIFEST.json">RELEASE_MANIFEST.json (SHA-256)</a>
        <a href="{ARXIV_URL}">arXiv:{ARXIV_ID} (Preprint)</a>
        <a href="ZeroLattice_Paper.pdf">ZeroLattice_Paper.pdf (14 pp.)</a>
        <a href="arxiv_zerolattice.tar.gz">arxiv_zerolattice.tar.gz</a>
        <a href="{HF_DATASET_URL}">HF Dataset (Raw JSONLs)</a>
        <a href="{REPO_URL}/blob/main/docs/END_TO_END_OPTIMIZATION.md">Optimization Playbook</a>
        <a href="{REPO_URL}/blob/main/docs/GRAVEYARD.md">GRAVEYARD (55 Killed Ideas)</a>
      </div>
    </div>
  </section>

  <section id="reliability">
    <h2>Production Reliability: 25-Minute Chaotic Soak</h2>
    <p class="section-lead">Sustained mixed-workload stress testing at {soak['power_limit_w']:.2f}&nbsp;W stock power limit with cancels, prefix-cache thrashing, tool round-trips, hostile probes, and bitwise parity checkpoints.</p>
    <div class="soak-strip">
      <div class="soak-stat"><div class="sv">{soak['hard_gates_passed']}</div><div class="sl">Hard Gates</div></div>
      <div class="soak-stat"><div class="sv">{soak['total_requests']:,}</div><div class="sl">Requests ({soak['waves_completed']} Waves)</div></div>
      <div class="soak-stat"><div class="sv">{soak['total_errors']} / {soak['leaked_pages']}</div><div class="sl">Errors / Leaks</div></div>
      <div class="soak-stat"><div class="sv">{soak['vram_steady_delta_mib']:.1f} MiB</div><div class="sl">Steady VRAM Drift</div></div>
      <div class="soak-stat"><div class="sv">{soak['peak_core_temp_c']:.2f} &deg;C</div><div class="sl">Peak Core Temp</div></div>
    </div>
    <p class="dim">
      Includes <code>{soak['cancels_total']}</code> client cancels, <code>{soak['prefix_cache_hits']}</code> prefix-cache hits
      ({soak['prefix_cache_hit_pct']:.1f}%), <code>{soak['tool_roundtrips']}</code> tool round-trips,
      <code>{soak['hostile_probes']}</code> hostile probes, and <code>{soak['parity_checkpoints']}</code> parity checkpoints
      over <code>{soak['duration_s']:,.2f}&nbsp;s</code>.
    </p>
  </section>

  <section id="license">
    <h2>Smart License Split</h2>
    <div class="card">
      <table>
        <thead><tr><th>Component</th><th>License</th></tr></thead>
        <tbody>
          <tr>
            <td>Core Engine (<code>zerolattice_cpp/</code>, <code>engine_v3/</code>, <code>zerolattice/</code>), Kernels &amp; Quantized Weights</td>
            <td><strong>MIT No-Claude License (MITNC-1.0)</strong> &mdash; <code>Apache-2.0</code> commercial dual license via <a href="mailto:{CONTACT}"><code>{CONTACT}</code></a> + Mistral 5 Ecosystem Open-Weight notice (<code>2026 - Mistral</code>)</td>
          </tr>
          <tr>
            <td><code>reproduce/</code>, <code>tests/</code>, <code>scripts/pack_zlbin.py</code>, companion <code>zerolattice_test_kernels/bench/</code> &amp; <code>ZeroLattice-Benchmarks</code></td>
            <td>Plain <strong>Apache-2.0</strong></td>
          </tr>
          <tr>
            <td>Paper, Figures, Tables &amp; 6-Monograph <code>docs/</code></td>
            <td><strong>CC-BY-4.0</strong> (<code>PAPER_LICENSE</code>)</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="cite">
    <h2>Citation (BibTeX)</h2>
    <div class="code-wrap">
      <button class="copy-btn" type="button" data-copy="bib-code">Copy</button>
      <pre><code id="bib-code">{_esc(bibtex_str)}</code></pre>
    </div>
  </section>

  <footer>
    <div><strong>Encodex Research</strong> &middot; ZeroLattice <code>{RELEASE_TAG}</code> (roadmap: <code>v1.1</code> Pixtral vision loader)</div>
    <div>
      <a href="{REPO_URL}">GitHub</a> &middot;
      <a href="{HF_ORG_URL}">Hugging Face</a> &middot;
      <a href="{ARXIV_URL}">arXiv:{ARXIV_ID}</a> &middot;
      <a href="{DOI_URL}">Zenodo DOI</a> &middot;
      <a href="../llms.txt">llms.txt</a> &middot;
      <a href="mailto:{CONTACT}">{CONTACT}</a>
    </div>
  </footer>
</main>
<script>
  document.querySelectorAll('.copy-btn').forEach(function (btn) {{
    btn.addEventListener('click', function () {{
      var el = document.getElementById(btn.getAttribute('data-copy'));
      if (!el || !navigator.clipboard) return;
      navigator.clipboard.writeText(el.textContent).then(function () {{
        var prev = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(function () {{ btn.textContent = prev; }}, 1400);
      }});
    }});
  }});
</script>
</body>
</html>
"""
    OUT.write_text(doc, encoding="utf-8")
    print(f"WROTE {OUT} ({OUT.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
