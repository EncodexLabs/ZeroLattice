#!/usr/bin/env python3
"""Build semantic HTML5 Web Edition (paper/index.html) with OpenGraph & ScholarlyArticle JSON-LD."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BM = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
OUT = ROOT / "paper" / "index.html"


def main() -> int:
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    sp = zl["spec_accepted_only"]
    pf = zl["prefill_tok_s"]
    sw = zl["swarm_live_shared100k_zl2_c1024"]
    q = BM["quality_and_fidelity"]
    soak = BM["soak_25min"]
    cop = BM["workstation_coprocessor"]
    appb = BM["appendix_b_daily_tuned_420w"]
    wt2 = q["wikitext2_16384t_full_vocab"]
    aime = q["aime25_avg16_stock_420w"]
    lcb = q["lcb_v6_private_stock_420w"]
    mrcr = q["mrcr_full_stock_420w"]
    swe = q["swebench_verified_50_head_to_head"]
    tb = q["terminal_bench_2_0_head_to_head"]
    niah = q["niah_full_window_stock_420w"]

    def _v(x, fmt=".2f", fb="--"):
        return f"{x:{fmt}}" if isinstance(x, (int, float)) else fb

    json_ld = {
        "@context": "https://schema.org",
        "@type": "ScholarlyArticle",
        "headline": "ZeroLattice v2: Full-Stack Single-GPU Inference Systems for 95B Hybrid MoE Models at 2M Context on One RTX 5090",
        "name": "ZeroLattice v2",
        "author": [
            {"@type": "Person", "name": "Chafik Moucharaf", "affiliation": {"@type": "Organization", "name": "Encodex Research"}},
            {"@type": "Person", "name": "Ashish Gupta", "affiliation": {"@type": "Organization", "name": "Encodex Research"}},
            {"@type": "Person", "name": "Prayush Adhikari", "affiliation": {"@type": "Organization", "name": "Encodex Research"}},
        ],
        "publisher": {"@type": "Organization", "name": "Encodex Research", "url": "https://encodex.ai/zerolattice"},
        "datePublished": "2026-12-29",
        "version": "2.0.0",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://encodex.ai/zerolattice",
        "codeRepository": "https://github.com/EncodexLabs/ZeroLattice",
        "sameAs": [
            "https://github.com/EncodexLabs/ZeroLattice",
            "https://github.com/EncodexLabs/zerolattice_test_kernels",
            "https://huggingface.co/EncodexLabs",
            "https://doi.org/10.5281/zenodo.25685996",
        ],
        "keywords": "blackwell, rtx-5090, sm_120a, 2-bit-kv, mtp, long-context, cpp20, hugetlb, io_uring, mixture-of-experts, quantization, workstation-optimization, swe-bench, terminal-bench",
        "description": (
            f"Full-stack zero-PyTorch C++20 inference engine fitting 95.2B hybrid MoE Mistral 5 Nano at 2.0M context on one 32 GB RTX 5090 (420 W stock, 0% weight offload): "
            f"{_v(zl['raw_b1_fp8_graph_profile_tok_s'])} tok/s B=1 ({_v(zl['raw_b1_fp8_eff_bw_full_pct'],'.1f')}% GDDR7), "
            f"{_v(zl['raw_b8_fp8_graph_agg_tok_s'],',.2f')} agg B=8, {_v(pf['t2048_kernel_stock'],',.1f')} tok/s 2k prefill, "
            f"SWE-bench Verified {swe['zerolattice_v2_fp8']['resolved']}/50 vs llama.cpp {swe['llamacpp_ud_iq2_xxs']['resolved']}/50 (p=1.0000, 1.54x initial / 1.28x incl. 2-task step_limit=250 rerun; step_limit=50 audit 39/50)."
        ),
    }

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ZeroLattice v2 — 95B Hybrid MoE at 2M Context on One RTX 5090</title>
  <meta name="description" content="Full-stack single-GPU inference systems paper: zero-PyTorch sm_120a C++20 runtime, 2.0M 2-bit rotated KV, 0.495 GiB MTP-3, HugeTLB/io_uring Linux workstation optimization on 1x RTX 5090 (420 W stock).">
  <meta name="citation_title" content="ZeroLattice v2: Full-Stack Single-GPU Inference Systems for 95B Hybrid MoE Models at 2M Context on One RTX 5090">
  <meta name="citation_author" content="Moucharaf, Chafik">
  <meta name="citation_author" content="Gupta, Ashish">
  <meta name="citation_author" content="Adhikari, Prayush">
  <meta name="citation_publication_date" content="2026/12/29">
  <meta name="citation_pdf_url" content="ZeroLattice_Paper_v2.pdf">
  <meta property="og:title" content="ZeroLattice v2 — 95B Hybrid MoE at 2M Context on 1x RTX 5090">
  <meta property="og:description" content="Factory-stock 420 W: {_v(zl['raw_b1_fp8_graph_profile_tok_s'])} tok/s B=1 (+64% vs llama.cpp), {_v(zl['raw_b8_fp8_graph_agg_tok_s'],',.0f')} agg B=8, {_v(pf['t2048_kernel_stock'],',.0f')} tok/s prefill, SWE-bench 41/50 vs 42/50 (p=1.0, 1.54x initial / 1.28x incl. rerun), 2.0M context, 0% offload.">
  <meta property="og:type" content="article">
  <meta property="og:image" content="figures/fig1_throughput_shootout.png">
  <meta name="twitter:card" content="summary_large_image">
  <script type="application/ld+json">{json.dumps(json_ld)}</script>
  <style>
    :root {{ --bg:#0b1120; --card:#111827; --ink:#e5e7eb; --muted:#94a3b8; --accent:#2dd4bf; --border:#1f2937; }}
    @media (prefers-color-scheme: light) {{ :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#475569; --accent:#0f766e; --border:#e2e8f0; }} }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font: 16px/1.62 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }}
    main {{ max-width: 1040px; margin: 0 auto; padding: 2.5rem 1.25rem 4rem; }}
    header {{ border-bottom: 1px solid var(--border); padding-bottom: 1.5rem; margin-bottom: 2rem; }}
    .eyebrow {{ color:var(--accent); font-weight:700; letter-spacing:.08em; text-transform:uppercase; font-size:.8rem; }}
    h1 {{ font-size: clamp(1.8rem, 3.6vw, 2.6rem); line-height:1.15; margin:.4rem 0 .75rem; }}
    h2 {{ margin-top: 2.4rem; border-bottom:1px solid var(--border); padding-bottom:.35rem; font-size:1.38rem; }}
    .meta {{ color:var(--muted); font-size:.95rem; }}
    .links {{ display:flex; flex-wrap:wrap; gap:.6rem; margin-top:1rem; }}
    .links a {{ text-decoration:none; color:var(--ink); border:1px solid var(--border); background:var(--card); padding:.4rem .8rem; border-radius:8px; font-size:.88rem; font-weight:600; }}
    .links a.primary {{ background:var(--accent); color:#042f2e; border-color:transparent; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:1rem 1.2rem; margin:1.25rem 0; overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:.9rem; }}
    th, td {{ text-align:left; padding:.5rem .6rem; border-bottom:1px solid var(--border); }}
    th {{ color:var(--accent); font-weight:700; }}
    .num {{ text-align:right; font-variant-numeric: tabular-nums; }}
    figure {{ margin:1.5rem 0; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:.9rem; }}
    figure img {{ width:100%; height:auto; border-radius:6px; background:#fff; }}
    figcaption {{ color:var(--muted); font-size:.86rem; margin-top:.5rem; }}
    pre {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:1rem; overflow-x:auto; font-size:.84rem; }}
    .note {{ border-left:3px solid var(--accent); padding:.65rem 1rem; background:var(--card); border-radius:0 8px 8px 0; color:var(--muted); }}
  </style>
</head>
<body>
<main>
  <header>
    <div class="eyebrow">Encodex Research &middot; Release v2.0.0 &middot; December 29, 2026</div>
    <h1>ZeroLattice v2: Full-Stack Single-GPU Inference Systems for 95B Hybrid MoE Models at 2M Context on One RTX 5090</h1>
    <div class="meta">Chafik Moucharaf &middot; Ashish Gupta &middot; Prayush Adhikari &middot; <code>chafik.moucharaf@encodex.ai</code></div>
    <div class="links">
      <a class="primary" href="ZeroLattice_Paper_v2.pdf">Download PDF</a>
      <a href="arxiv_zerolattice_v2.tar.gz">arXiv LaTeX Bundle</a>
      <a href="https://github.com/EncodexLabs/ZeroLattice">GitHub: ZeroLattice</a>
      <a href="https://github.com/EncodexLabs/zerolattice_test_kernels">GitHub: zerolattice_test_kernels</a>
      <a href="https://huggingface.co/EncodexLabs">Hugging Face Org</a>
      <a href="../benchmarks.json">benchmarks.json</a>
      <a href="../llms.txt">llms.txt</a>
    </div>
  </header>

  <section class="card">
    <table>
      <thead><tr><th>Metric (Factory-Stock 420.00 W, 1&times; RTX 5090)</th><th class="num">ZeroLattice v2</th><th class="num">llama.cpp (8899c49)</th><th>Key Detail</th></tr></thead>
      <tbody>
        <tr><td>Raw B=1 Decode (<code>FP8</code>)</td><td class="num"><strong>{_v(zl['raw_b1_fp8_graph_profile_tok_s'])} tok/s</strong></td><td class="num">{_v(ll.get('tg128_tok_s'))} &plusmn; {_v(ll.get('tg128_std'))}</td><td>{_v(zl['raw_b1_fp8_eff_bw_full_pct'],'.1f')}% GDDR7 ({_v(zl['raw_b1_fp8_test_engine_stream_tok_s'])} engine; 100% GPU-res baseline)</td></tr>
        <tr><td>Prefill (2k / 32k FP8 / 32k ZL2)</td><td class="num"><strong>{_v(pf['t2048_kernel_stock'],',.1f')} / {_v(pf['fp8_32k_kernel_stock'],',.1f')}</strong></td><td class="num">{_v(ll.get('pp2048_tok_s'),',.1f')} / {_v(ll.get('pp32768_tok_s'),',.1f')}</td><td>ZL2 32k: {_v(pf['zl2_32k_kernel_stock'],',.1f')} tok/s, det=0.0</td></tr>
        <tr><td>Concurrent B=4 16k / B=8 FP8</td><td class="num"><strong>{_v(zl['raw_b4_16k_fp8_graph_agg_tok_s'])} / {_v(zl['raw_b8_fp8_graph_agg_tok_s'],',.2f')}</strong></td><td class="num">&mdash;</td><td>2-stream overlap (+16.9% B=1, 2.45&times; B=8)</td></tr>
        <tr><td>Shared-100k Swarm (B=8 / B=32)</td><td class="num"><strong>{_v(sw['B8_agg_tok_s'])} / {_v(sw['B32_agg_tok_s'])}</strong></td><td class="num">&mdash;</td><td><code>c=1024</code> (<code>c=2048</code>: 790.4 / 945.3); GPU graph: {_v(zl['swarm_b8_shared100k_zl2_graph_agg_tok_s'],',.2f')} agg</td></tr>
        <tr><td>Speculative (Novel / Edit eq=1 / Repo)</td><td class="num"><strong>{_v(sp['novel0_hybrid_k4_profile_tok_s'])} / {_v(sp['code_edit_fp8_test_engine_tok_s'],',.0f')}</strong></td><td class="num">&mdash;</td><td>Cross-file RepoSuffix: {_v(sp['code_edit_w3_reposuffix_tok_s'],',.1f')} tok/s</td></tr>
        <tr><td>Max Context (Single 32 GB GPU)</td><td class="num"><strong>2.0M (2,097,152)</strong></td><td class="num">128k (<code>F16</code> KV)</td><td>1,424 B/tok ZL2; 128k/500k/2.0M NIAH pass (1M/1.5M miss)</td></tr>
        <tr><td>WikiText-2 PPL (16,384t, honest)</td><td class="num">{_v(wt2.get('student_ppl'),'.4f')}</td><td class="num"><strong>{_v(ll.get('wikitext2_ppl', {}).get('ppl'),'.4f')}</strong></td><td>Native MXFP4 teacher: {_v(wt2.get('teacher_ppl'),'.4f')}</td></tr>
        <tr><td><code>AIME 2025 avg@16</code> / <code>LCB v6</code> Hidden <code>avg@3</code></td><td class="num"><strong>{_v(aime.get('avg_pct'),'.2f')}% / {_v(lcb.get('avg_pct'),'.2f')}%</strong></td><td class="num">&mdash;</td><td>448/480 AIME; 469/525 LCB (19,611 hidden tests)</td></tr>
        <tr><td><code>SWE-bench Verified</code> (50-task stratified)</td><td class="num"><strong>{swe['zerolattice_v2_fp8']['resolved']}/50 ({_v(swe['zerolattice_v2_fp8']['pct'],'.1f')}%)</strong></td><td class="num">{swe['llamacpp_ud_iq2_xxs']['resolved']}/50 ({_v(swe['llamacpp_ud_iq2_xxs']['pct'],'.1f')}%)</td><td>McNemar p={_v(swe['paired_comparison']['mcnemar_exact_p'],'.4f')}; <strong>1.54&times;</strong> initial / <strong>1.28&times;</strong> incl. 2-task <code>step_limit=250</code> rerun (<code>step_limit=50</code> audit: 39/50)</td></tr>
        <tr><td><code>Terminal-Bench 2.0</code> (50-task stratified)</td><td class="num"><strong>{tb['zerolattice_v2_fp8']['passed']}/50 ({_v(tb['zerolattice_v2_fp8']['pct'],'.1f')}%)</strong></td><td class="num">{tb['llamacpp_ud_iq2_xxs']['passed']}/50 ({_v(tb['llamacpp_ud_iq2_xxs']['pct'],'.1f')}%)</td><td>McNemar p={_v(tb['paired_comparison']['mcnemar_exact_p'],'.4f')} (overlapping 95% CIs)</td></tr>
      </tbody>
    </table>
  </section>

  <h2>Abstract &amp; Honest Novelty Framing</h2>
  <p>ZeroLattice v2 is a full-stack single-GPU inference system and bare-metal Linux workstation architecture running <strong>95.2B hybrid MoE Mistral 5 Nano</strong> inside a single 32&nbsp;GB RTX&nbsp;5090 at <strong>0% host weight offload</strong> and <strong>420.00&nbsp;W factory-stock clocks</strong> (NVIDIA's hardware-locked 420.00&nbsp;W moving-average cap permits brief &lt;1&nbsp;s 432&ndash;438&nbsp;W spikes in raw telemetry). We credit <strong>QuIP / QuIP# / QTIP</strong> for Randomized Hadamard Transforms, Block-LDLQ error diffusion, and 8D vector codebooks, and explicitly retire our earlier <code>0^8</code> slot headline after isolated causal ablation showed replacing <code>0^8 &rarr; 1^8</code> shifted <code>lastKL</code> by <code>-0.02251</code> and Top-1 by <code>+3.13 pp</code>.</p>
  <p class="note"><strong>Scope &amp; Integrity:</strong> Release <code>v2.0.0</code> is text/code-only (30-layer Pixtral vision tower untouched; loader deferred to <code>v2.1</code>). Closed Artificial Analysis leaderboards (<code>FrontierCode 2.0</code>, <code>SWE-Atlas</code>, <code>Terminal-Bench 4.1</code>) are cited strictly as upstream native-MXFP4 references; all our evaluations are 100% public and reproducible. Our earlier 82-task internal regression suite is demoted to an <em>Internal CI Smoke Test</em>. The daily 420&nbsp;W tuned profile (<code>{_v(appb['gate1_bw'].get('med_gbps'),',.2f')} GB/s</code>, 10/10 live SHA-256 == stock) is reported strictly in Appendix&nbsp;B.</p>

  <figure><img src="figures/fig1_throughput_shootout.png" alt="ZeroLattice v2 vs llama.cpp throughput shootout"><figcaption><strong>Figure 1.</strong> Factory-stock 420.00&nbsp;W Linux RTX&nbsp;5090 shootout: ZeroLattice v2 vs. 100% GPU-resident Linux CUDA <code>llama.cpp</code> (<code>8899c49</code>, <code>UD-IQ2_XXS</code>, <code>-ngl 999 -fa 1</code>). All speculative bars report accepted-only emitted tokens.</figcaption></figure>
  <figure><img src="figures/fig2_2stream_and_norm_waterfall.png" alt="Engineering progression waterfall"><figcaption><strong>Figure 2.</strong> Raw B=1 and concurrent B=8 progression from Python/Triton Linux baseline through zero-PyTorch C++20 runtime.</figcaption></figure>
  <figure><img src="figures/fig3_memory_and_2m_context.png" alt="2M context VRAM scaling and 3-tier memory"><figcaption><strong>Figure 3.</strong> <code>ZL2</code> 2.15&nbsp;bpw (1,424&nbsp;B/tok) VRAM fit up to 2.0M tokens ({_v(niah['2_0m']['peak_vram_mib'],',.0f')}&nbsp;MiB) and 3&times;500k distinct sessions ({_v(niah['3x500k_distinct']['peak_vram_mib'],',.0f')}&nbsp;MiB) (*earlier <code>chunk=1024</code> verification passed 1.0M verbatim and partitioned 3&times;500k 3/3), alongside the 3-tier 500k hierarchy (<code>HugeTLB 48.5&nbsp;ms &rarr; 3-Zone diff 94.4&nbsp;ms &rarr; io_uring NVMe {_v(cop['tier3_nvme_500k']['cold_reload_ms'])}&nbsp;ms &rarr; cold re-prefill 70.7&nbsp;s</code>).</figcaption></figure>
  <figure><img src="figures/fig4_roofline_and_m09_wins.png" alt="Active bytes breakdown and roofline wins"><figcaption><strong>Figure 4.</strong> Active decode traffic breakdown (87.7% non-MoE) and verified Blackwell roofline &amp; scheduler stock 420&nbsp;W wins.</figcaption></figure>
  <figure><img src="figures/fig5_quality_and_ablation.png" alt="Dual-profile KV quality and public external benchmarks"><figcaption><strong>Figure 5.</strong> Dual-Profile KV boundary (why lossless <code>FP8</code> defaults &le;128k) and public external benchmarks with 95% Wilson CIs, including head-to-head <code>SWE-bench Verified</code> and <code>Terminal-Bench 2.0</code> vs. <code>llama.cpp</code>.</figcaption></figure>

  <h2>Production Reliability &amp; Smart License Split</h2>
  <p>A 25-minute chaotic production soak (<code>{soak['total_requests']:,}</code> requests, <code>{soak['cancels_total']}</code> cancels, <code>{soak['prefix_cache_hits']}</code> cache hits, <code>{soak['parity_checkpoints']}</code>) passed <strong>{soak['hard_gates_passed']} hard gates</strong> with <code>0</code> errors, <code>0</code> leaked pages, <code>0.0 MiB</code> steady VRAM drift, and peak <code>{soak['peak_core_temp_c']:.2f} &deg;C</code>.</p>
  <div class="card">
    <table>
      <thead><tr><th>Component</th><th>License</th></tr></thead>
      <tbody>
        <tr><td>Core Engine (<code>zerolattice_cpp/</code>, <code>engine_v3/</code>, <code>zerolattice/</code>), Kernels &amp; Quantized Weights</td><td><strong>MIT No-Claude License (MITNC-1.0)</strong> &mdash; <code>Apache-2.0</code> commercial dual license via <code>chafik.moucharaf@encodex.ai</code> + Mistral 5 Ecosystem Open-Weight notice (<code>2026 - Mistral</code>)</td></tr>
        <tr><td><code>reproduce/</code>, <code>tests/</code>, companion <code>zerolattice_test_kernels/bench/</code> &amp; <code>ZeroLattice-Benchmarks</code></td><td>Plain <strong>Apache-2.0</strong></td></tr>
        <tr><td>Paper, Figures, Tables &amp; <code>docs/</code></td><td><strong>CC-BY-4.0</strong> (<code>PAPER_LICENSE</code>)</td></tr>
      </tbody>
    </table>
  </div>

  <h2>Citation (BibTeX)</h2>
  <pre><code>@article{{moucharaf2026zerolatticev2,
  title   = {{ZeroLattice v2: Full-Stack Single-GPU Inference Systems for 95B Hybrid MoE Models at 2M Context on One RTX 5090}},
  author  = {{Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush}},
  year    = {{2026}},
  version = {{2.0.0}},
  doi     = {{10.5281/zenodo.25685996}},
  url     = {{https://github.com/EncodexLabs/ZeroLattice}}
}}</code></pre>
</main>
</body>
</html>
"""
    OUT.write_text(doc, encoding="utf-8")
    print(f"WROTE {OUT} ({OUT.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
