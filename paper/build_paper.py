#!/usr/bin/env python3
"""Generate metrics.tex strictly from benchmarks.json (no silent defaults), compile
ZeroLattice_Paper.pdf via tectonic, and build clean paper/arxiv_zerolattice.tar.gz bundle."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
GEN = PAPER / "generated"
GEN.mkdir(parents=True, exist_ok=True)

BM = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))


def _req(d: dict[str, Any], *keys: str) -> Any:
    cur: Any = d
    path = []
    for k in keys:
        path.append(k)
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(f"Missing required key {'.'.join(path)!r} in benchmarks.json")
        cur = cur[k]
    return cur


def _f(val: Any, fmt: str = ".2f") -> str:
    if not isinstance(val, (int, float)):
        raise TypeError(f"Expected numeric value, got {val!r}")
    return f"{val:{fmt}}"


def _ci(pair: Any, fmt: str = ".2f") -> str:
    if not (isinstance(pair, list) and len(pair) == 2):
        raise ValueError(f"Expected [lo, hi] CI pair, got {pair!r}")
    return f"[{pair[0]:{fmt}}\\%, {pair[1]:{fmt}}\\%]"


def _ci_pp(pair: Any, fmt: str = ".1f") -> str:
    if not (isinstance(pair, list) and len(pair) == 2):
        raise ValueError(f"Expected [lo, hi] pp pair, got {pair!r}")
    return f"[{pair[0]:+{fmt}}, {pair[1]:+{fmt}}]"


def write_macros() -> None:
    hw = _req(BM, "hardware")
    zl = _req(BM, "headline_stock_420w", "zerolattice_v2")
    ll = _req(BM, "headline_stock_420w", "llamacpp_ud_iq2_xxs_linux_cuda")
    sp = _req(zl, "spec_accepted_only")
    pf = _req(zl, "prefill_tok_s")
    sw = _req(zl, "swarm_live_shared100k_zl2_c1024")
    ab = _req(zl, "isolated_runtime_ablations_stock_420w")
    kv = _req(zl, "zl2_cache_accounting")
    q = _req(BM, "quality_and_fidelity")
    appb = _req(BM, "appendix_b_daily_tuned_420w")
    g3e = _req(appb, "gate4_engine")
    soak = _req(BM, "soak_25min")
    cop = _req(BM, "workstation_coprocessor")

    aime = _req(q, "aime25_avg16_stock_420w")
    lcb = _req(q, "lcb_v6_private_stock_420w")
    mrcr = _req(q, "mrcr_full_stock_420w")
    swe = _req(q, "swebench_verified_50_head_to_head")
    swe_init = _req(swe, "zerolattice_v2_fp8", "step_limit_50_audit")
    swe_pair = _req(swe, "paired_comparison")
    tb = _req(q, "terminal_bench_2_0_head_to_head")
    tb_pair = _req(tb, "paired_comparison")
    wt2 = _req(q, "wikitext2_16384t_full_vocab")
    niah = _req(q, "niah_full_window_stock_420w")
    two_s = _req(ab, "two_stream_vs_one_stream_fixed_all")

    lines = [
        "% Auto-generated from benchmarks.json (strict mode) — DO NOT EDIT BY HAND",
        f"\\newcommand{{\\ZLBOneProfile}}{{{_f(zl['raw_b1_fp8_graph_profile_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBOneProfileBest}}{{{_f(zl['raw_b1_fp8_graph_profile_best_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBOneEffPct}}{{{_f(zl['raw_b1_fp8_eff_bw_full_pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLBOneEffSLPct}}{{{_f(zl['raw_b1_fp8_eff_bw_sl_pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLBOneEffSLGBps}}{{{_f(zl['raw_b1_fp8_eff_bw_sl_gbps'], ',.1f')}}}",
        f"\\newcommand{{\\ZLBOneEffSLCopyPct}}{{{_f(zl['raw_b1_fp8_eff_bw_sl_vs_copy_pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLBOneEffSLNomPct}}{{{_f(zl['raw_b1_fp8_eff_bw_sl_vs_nominal_pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLBOneEngine}}{{{_f(zl['raw_b1_fp8_test_engine_stream_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBOneEngineGraph}}{{{_f(zl['raw_b1_fp8_test_engine_graph_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBFourGraphStock}}{{{_f(zl['raw_b4_fp8_graph_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBFourSixteenK}}{{{_f(zl['raw_b4_16k_fp8_graph_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBEightGraph}}{{{_f(zl['raw_b8_fp8_graph_agg_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLTwoSOneSBOne}}{{{_f(two_s['1s_b1_stream'], '.2f')}}}",
        f"\\newcommand{{\\ZLTwoSTwoSBOne}}{{{_f(two_s['2s_b1_stream'], '.2f')}}}",
        f"\\newcommand{{\\ZLTwoSOneSGainBOne}}{{{_f(two_s['b1_stream_gain_pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLTwoSOneSBEight}}{{{_f(two_s['1s_b8_graph'], ',.2f')}}}",
        f"\\newcommand{{\\ZLTwoSTwoSBEight}}{{{_f(two_s['2s_b8_graph'], ',.2f')}}}",
        f"\\newcommand{{\\ZLTwoSOneSGainBEight}}{{{_f(two_s['b8_graph_gain_pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLSwarmBEightGraph}}{{{_f(zl['swarm_b8_shared100k_zl2_graph_agg_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLSwarmBEightLive}}{{{_f(sw['B8_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLSwarmBSixteenLive}}{{{_f(sw['B16_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLSwarmBThirtyTwoLive}}{{{_f(sw['B32_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLNovelZero}}{{{_f(sp['novel0_hybrid_k4_profile_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLNovelZeroEng}}{{{_f(sp['novel0_fp8_test_engine_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLNovelOneBase}}{{{_f(sp['novel1_hybrid_k4_profile_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLNovelOneEng}}{{{_f(sp['novel1_fp8_test_engine_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLNovelOneDSpark}}{{{_f(sp['novel1_dspark_optin_profile_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLEditFPEight}}{{{_f(sp['code_edit_fp8_test_engine_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLEditZLTwo}}{{{_f(sp['code_edit_zl2_test_engine_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLReplayCeiling}}{{{_f(sp['exact_continuation_replay_ceiling_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLPrefillTwoK}}{{{_f(pf['t2048_kernel_stock'], ',.1f')}}}",
        f"\\newcommand{{\\ZLPrefillThirtyTwoKFPEight}}{{{_f(pf['fp8_32k_kernel_stock'], ',.1f')}}}",
        f"\\newcommand{{\\ZLPrefillThirtyTwoKZLTwo}}{{{_f(pf['zl2_32k_kernel_stock'], ',.1f')}}}",
        f"\\newcommand{{\\ZLBitPayload}}{{{_f(kv['bits_per_val_with_scales'], '.3f')}}}",
        f"\\newcommand{{\\ZLBitMeta}}{{{_f(kv['bits_per_val_with_box_metadata'], '.3f')}}}",
        f"\\newcommand{{\\ZLTwoMGib}}{{{_f(kv['archived_gib_at_2m'], '.5f')}}}",
        f"\\newcommand{{\\LLTG}}{{{_f(ll['tg128_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\LLTGStd}}{{{_f(ll['tg128_std'], '.2f')}}}",
        f"\\newcommand{{\\LLPPTwoK}}{{{_f(ll['pp2048_tok_s'], ',.1f')}}}",
        f"\\newcommand{{\\LLPPEightK}}{{{_f(ll['pp8192_tok_s'], ',.1f')}}}",
        f"\\newcommand{{\\LLPPThirtyTwoK}}{{{_f(ll['pp32768_tok_s'], ',.1f')}}}",
        f"\\newcommand{{\\LLPPL}}{{{_f(ll['wikitext2_ppl']['ppl'], '.4f')}}}",
        f"\\newcommand{{\\LLPPLStd}}{{{_f(ll['wikitext2_ppl']['ppl_std'], '.4f')}}}",
        f"\\newcommand{{\\ZLPPL}}{{{_f(wt2['student_ppl'], '.4f')}}}",
        f"\\newcommand{{\\TeacherPPL}}{{{_f(wt2['teacher_ppl'], '.4f')}}}",
        f"\\newcommand{{\\ZLKLD}}{{{_f(wt2['kld_mean'], '.4f')}}}",
        f"\\newcommand{{\\ZLWTTopOne}}{{{_f(100.0 * wt2['top1_match'], '.2f')}}}",
        f"\\newcommand{{\\ZLStockBW}}{{{_f(hw['gddr7_stock_copy_gbps'], ',.2f')}}}",
        f"\\newcommand{{\\ZLNomBW}}{{{_f(hw['gddr7_nominal_spec_gbps'], ',.0f')}}}",
        f"\\newcommand{{\\ZLGThreeBW}}{{{_f(appb['gate1_bw']['med_gbps'], ',.2f')}}}",
        f"\\newcommand{{\\ZLGThreeBOne}}{{{_f(g3e['fp8_b1_stream_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLGThreeBFour}}{{{_f(g3e['fp8_b4_graph_agg_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLGThreeBEight}}{{{_f(g3e['fp8_b8_stream_agg_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLGThreeEditZLTwo}}{{{_f(g3e['zl2_edit_eq1_tok_s'], ',.1f')}}}",
        f"\\newcommand{{\\ZLGThreeTwoK}}{{{_f(appb['gate4_kernels']['t2048_tok_s'], ',.1f')}}}",
        f"\\newcommand{{\\ZLAIMEAvg}}{{{_f(aime['avg_pct'], '.2f')}}}",
        f"\\newcommand{{\\ZLAIMECI}}{{{_ci(aime['wilson_95_ci_rollout'])}}}",
        f"\\newcommand{{\\ZLAIMEMajCI}}{{{_ci(aime['maj_at_16_wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLLCBPrivAvg}}{{{_f(lcb['avg_pct'], '.2f')}}}",
        f"\\newcommand{{\\ZLLCBPrivCI}}{{{_ci(lcb['wilson_95_ci_rollout'])}}}",
        f"\\newcommand{{\\ZLLCBClusterCI}}{{{_ci(lcb['problem_cluster_boot_95_ci'])}}}",
        f"\\newcommand{{\\ZLLCBPrivTests}}{{{int(lcb['total_private_tests_checked']):,}}}",
        f"\\newcommand{{\\ZLMRCR}}{{{mrcr['passed']}/{mrcr['total']}}}",
        f"\\newcommand{{\\ZLMRCRPct}}{{{_f(mrcr['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLMRCRTps}}{{{_f(mrcr['mean_decode_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLSWEInit}}{{{swe_init['resolved']}/{swe['zerolattice_v2_fp8']['total']}}}",
        f"\\newcommand{{\\ZLSWEInitPct}}{{{_f(swe_init['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLSWEInitDiff}}{{{_f(swe_pair['first_pass_diff_pp'], '+.1f')}}}",
        f"\\newcommand{{\\ZLSWEInitDiffCI}}{{{_ci_pp(swe_pair['first_pass_boot_95_ci_pp'])}}}",
        f"\\newcommand{{\\ZLSWEZL}}{{{swe['zerolattice_v2_fp8']['resolved']}/{swe['zerolattice_v2_fp8']['total']}}}",
        f"\\newcommand{{\\ZLSWEZLPct}}{{{_f(swe['zerolattice_v2_fp8']['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLSWEZLCI}}{{{_ci(swe['zerolattice_v2_fp8']['wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLSWERetryDiff}}{{{_f(swe_pair['with_retries_diff_pp'], '+.1f')}}}",
        f"\\newcommand{{\\ZLSWERetryDiffCI}}{{{_ci_pp(swe_pair['with_retries_boot_95_ci_pp'])}}}",
        f"\\newcommand{{\\ZLSWELL}}{{{swe['llamacpp_ud_iq2_xxs']['resolved']}/{swe['llamacpp_ud_iq2_xxs']['total']}}}",
        f"\\newcommand{{\\ZLSWELLPct}}{{{_f(swe['llamacpp_ud_iq2_xxs']['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLSWELLCI}}{{{_ci(swe['llamacpp_ud_iq2_xxs']['wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLSWEP}}{{{_f(swe_pair['mcnemar_exact_p'], '.4f')}}}",
        f"\\newcommand{{\\ZLSWEInitP}}{{{_f(swe_pair['step_limit_50_mcnemar_p'], '.4f')}}}",
        f"\\newcommand{{\\ZLTBZL}}{{{tb['zerolattice_v2_fp8']['passed']}/{tb['zerolattice_v2_fp8']['total']}}}",
        f"\\newcommand{{\\ZLTBZLPct}}{{{_f(tb['zerolattice_v2_fp8']['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLTBZLCI}}{{{_ci(tb['zerolattice_v2_fp8']['wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLTBLL}}{{{tb['llamacpp_ud_iq2_xxs']['passed']}/{tb['llamacpp_ud_iq2_xxs']['total']}}}",
        f"\\newcommand{{\\ZLTBLLPct}}{{{_f(tb['llamacpp_ud_iq2_xxs']['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLTBLLCI}}{{{_ci(tb['llamacpp_ud_iq2_xxs']['wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLTBDiff}}{{{_f(tb_pair['diff_pp'], '+.1f')}}}",
        f"\\newcommand{{\\ZLTBDiffCI}}{{{_ci_pp(tb_pair['boot_95_ci_pp'])}}}",
        f"\\newcommand{{\\ZLTBMedianSpeedup}}{{{_f(tb_pair['both_pass_no_timeout_median_speedup'], '.2f')}}}",
        f"\\newcommand{{\\ZLTBP}}{{{_f(tb_pair['mcnemar_exact_p'], '.4f')}}}",
        f"\\newcommand{{\\ZLNIAHTwoMVram}}{{{_f(niah['2_0m']['peak_vram_mib'], ',.0f')}}}",
        f"\\newcommand{{\\ZLNIAHTwoMPrefillS}}{{{_f(niah['2_0m_est_prefill_s'], '.0f')}}}",
        f"\\newcommand{{\\ZLSoakReqs}}{{{int(soak['total_requests']):,}}}",
        f"\\newcommand{{\\ZLSoakTemp}}{{{_f(soak['peak_core_temp_c'], '.2f')}}}",
        f"\\newcommand{{\\ZLTierThreeMS}}{{{_f(cop['tier3_nvme_500k']['cold_reload_ms'], '.2f')}}}",
        f"\\newcommand{{\\ZLHugeTLBFPEight}}{{{_f(cop['hugetlb_swap_gbps']['fp8_after'], '.2f')}}}",
    ]
    (GEN / "metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {GEN / 'metrics.tex'} ({len(lines) - 1} macros)")


def compile_pdf() -> None:
    cmd = ["tectonic", "--keep-logs", "--keep-intermediates", "main.tex"]
    res = subprocess.run(cmd, cwd=str(PAPER), capture_output=True, text=True)
    log_path = PAPER / "main.log"
    if res.returncode != 0:
        print(res.stdout[-2500:])
        print(res.stderr[-2500:])
        raise SystemExit(f"tectonic failed rc={res.returncode}")
    # Check for undefined references or citations
    if log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        bad_lines = [
            ln for ln in log_txt.splitlines()
            if any(k in ln for k in ("undefined", "Overfull \\hbox", "LaTeX Warning: Float"))
        ]
        if bad_lines:
            print("TECTONIC_WARNINGS:")
            for ln in bad_lines[:30]:
                print("  ", ln)
    pdf_src = PAPER / "main.pdf"
    pdf_dst = PAPER / "ZeroLattice_Paper.pdf"
    shutil.copy2(pdf_src, pdf_dst)
    pdf_src.unlink(missing_ok=True)
    for ext in (".aux", ".log", ".out", ".toc", ".lof", ".lot", ".blg"):
        p = PAPER / f"main{ext}"
        if p.exists():
            p.unlink()
    print(f"COMPILED {pdf_dst} ({pdf_dst.stat().st_size:,} B)")


def _anon_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    return ti


def pack_arxiv_bundle() -> None:
    tar_path = PAPER / "arxiv_zerolattice.tar.gz"
    fig_pdfs = sorted((PAPER / "figures").glob("fig*.pdf"))
    assert any(p.name == "fig0_architecture_timeline.pdf" for p in fig_pdfs), "Missing fig0_architecture_timeline.pdf"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in ("main.tex", "refs.bib", "main.bbl"):
            p = PAPER / fn
            if p.exists():
                tf.add(p, arcname=fn, filter=_anon_tarinfo)
        for p in sorted(GEN.glob("*.tex")):
            tf.add(p, arcname=f"generated/{p.name}", filter=_anon_tarinfo)
        for p in fig_pdfs:
            tf.add(p, arcname=f"figures/{p.name}", filter=_anon_tarinfo)
    print(f"PACKED {tar_path} ({tar_path.stat().st_size:,} B, {len(fig_pdfs)} figs)")


def main() -> int:
    write_macros()
    if (PAPER / "main.tex").exists():
        compile_pdf()
        pack_arxiv_bundle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
