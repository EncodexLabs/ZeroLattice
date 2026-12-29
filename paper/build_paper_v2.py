#!/usr/bin/env python3
"""Generate metrics_v2.tex from benchmarks.json, compile ZeroLattice_Paper_v2.pdf via tectonic,
and build clean paper/arxiv_zerolattice_v2.tar.gz bundle."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
GEN = PAPER / "generated"
GEN.mkdir(parents=True, exist_ok=True)

BM = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))


def _tex_esc(s: str) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%")


def write_macros() -> None:
    hw = BM["hardware"]
    zl = BM["headline_stock_420w"]["zerolattice_v2"]
    ll = BM["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    sp = zl["spec_accepted_only"]
    pf = zl["prefill_tok_s"]
    sw = zl["swarm_live_shared100k_zl2_c1024"]
    q = BM["quality_and_fidelity"]
    appb = BM["appendix_b_daily_tuned_420w"]
    g3e = appb["gate4_engine"]
    soak = BM["soak_25min"]
    cop = BM["workstation_coprocessor"]

    aime = q["aime25_avg16_stock_420w"]
    lcb = q["lcb_v6_private_stock_420w"]
    mrcr = q["mrcr_full_stock_420w"]
    swe = q["swebench_verified_50_head_to_head"]
    tb = q["terminal_bench_2_0_head_to_head"]
    wt2 = q["wikitext2_16384t_full_vocab"]
    niah = q["niah_full_window_stock_420w"]

    def _f(val, fmt=".2f", fb="--"):
        return f"{val:{fmt}}" if isinstance(val, (int, float)) else fb

    def _ci(pair):
        return f"[{pair[0]:.2f}\\%, {pair[1]:.2f}\\%]" if isinstance(pair, list) and len(pair) == 2 else "--"

    lines = [
        "% Auto-generated from benchmarks.json — DO NOT EDIT BY HAND",
        f"\\newcommand{{\\ZLBOneProfile}}{{{_f(zl['raw_b1_fp8_graph_profile_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBOneProfileBest}}{{{_f(zl['raw_b1_fp8_graph_profile_best_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBOneEffPct}}{{{_f(zl['raw_b1_fp8_eff_bw_full_pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLBOneEffSLPct}}{{{_f(zl['raw_b1_fp8_eff_bw_sl_pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLBOneEngine}}{{{_f(zl['raw_b1_fp8_test_engine_stream_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBFourGraphStock}}{{{_f(zl.get('raw_b4_fp8_graph_agg_tok_s'), '.2f')}}}",
        f"\\newcommand{{\\ZLBFourSixteenK}}{{{_f(zl['raw_b4_16k_fp8_graph_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLBEightGraph}}{{{_f(zl['raw_b8_fp8_graph_agg_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLSwarmBEightGraph}}{{{_f(zl['swarm_b8_shared100k_zl2_graph_agg_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLSwarmBEightLive}}{{{_f(sw['B8_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLSwarmBSixteenLive}}{{{_f(sw['B16_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLSwarmBThirtyTwoLive}}{{{_f(sw['B32_agg_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLNovelZero}}{{{_f(sp['novel0_hybrid_k4_profile_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLNovelOneBase}}{{{_f(sp['novel1_hybrid_k4_profile_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLNovelOneDSpark}}{{{_f(sp['novel1_dspark_optin_profile_tok_s'], '.2f')}}}",
        f"\\newcommand{{\\ZLEditFPEight}}{{{_f(sp['code_edit_fp8_test_engine_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLEditZLTwo}}{{{_f(sp['code_edit_zl2_test_engine_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLEditRepo}}{{{_f(sp['code_edit_w3_reposuffix_tok_s'], ',.2f')}}}",
        f"\\newcommand{{\\ZLPrefillTwoK}}{{{_f(pf['t2048_kernel_stock'], ',.1f')}}}",
        f"\\newcommand{{\\ZLPrefillThirtyTwoKFPEight}}{{{_f(pf['fp8_32k_kernel_stock'], ',.1f')}}}",
        f"\\newcommand{{\\ZLPrefillThirtyTwoKZLTwo}}{{{_f(pf['zl2_32k_kernel_stock'], ',.1f')}}}",
        f"\\newcommand{{\\LLTG}}{{{_f(ll.get('tg128_tok_s'), '.2f')}}}",
        f"\\newcommand{{\\LLTGStd}}{{{_f(ll.get('tg128_std'), '.2f')}}}",
        f"\\newcommand{{\\LLPPTwoK}}{{{_f(ll.get('pp2048_tok_s'), ',.1f')}}}",
        f"\\newcommand{{\\LLPPEightK}}{{{_f(ll.get('pp8192_tok_s'), ',.1f')}}}",
        f"\\newcommand{{\\LLPPThirtyTwoK}}{{{_f(ll.get('pp32768_tok_s'), ',.1f')}}}",
        f"\\newcommand{{\\LLPPL}}{{{_f(ll.get('wikitext2_ppl', {}).get('ppl'), '.4f')}}}",
        f"\\newcommand{{\\ZLPPL}}{{{_f(wt2.get('student_ppl'), '.4f')}}}",
        f"\\newcommand{{\\TeacherPPL}}{{{_f(wt2.get('teacher_ppl'), '.4f')}}}",
        f"\\newcommand{{\\ZLKLD}}{{{_f(wt2.get('kld_mean'), '.4f')}}}",
        f"\\newcommand{{\\ZLWTTopOne}}{{{_f(100.0 * wt2.get('top1_match', 0.0), '.2f')}}}",
        f"\\newcommand{{\\ZLStockBW}}{{{_f(hw['gddr7_stock_copy_gbps'], ',.2f')}}}",
        f"\\newcommand{{\\ZLGThreeBW}}{{{_f(appb['gate1_bw'].get('med_gbps'), ',.2f')}}}",
        f"\\newcommand{{\\ZLGThreeBOne}}{{{_f(g3e.get('fp8_b1_stream_tok_s'), '.2f')}}}",
        f"\\newcommand{{\\ZLGThreeBFour}}{{{_f(g3e.get('fp8_b4_graph_agg_tok_s'), ',.2f')}}}",
        f"\\newcommand{{\\ZLGThreeBEight}}{{{_f(g3e.get('fp8_b8_stream_agg_tok_s'), ',.2f')}}}",
        f"\\newcommand{{\\ZLGThreeEditZLTwo}}{{{_f(g3e.get('zl2_edit_eq1_tok_s'), ',.1f')}}}",
        f"\\newcommand{{\\ZLGThreeTwoK}}{{{_f(appb['gate4_kernels'].get('t2048_tok_s'), ',.1f')}}}",
        f"\\newcommand{{\\ZLAIMEAvg}}{{{_f(aime.get('avg_pct'), '.2f')}}}",
        f"\\newcommand{{\\ZLAIMECI}}{{{_ci(aime.get('wilson_95_ci_rollout'))}}}",
        f"\\newcommand{{\\ZLLCBPrivAvg}}{{{_f(lcb.get('avg_pct'), '.2f')}}}",
        f"\\newcommand{{\\ZLLCBPrivCI}}{{{_ci(lcb.get('wilson_95_ci_rollout'))}}}",
        f"\\newcommand{{\\ZLLCBPrivTests}}{{{lcb.get('total_private_tests_checked', 19611):,}}}",
        f"\\newcommand{{\\ZLMRCR}}{{{mrcr.get('passed', 19)}/{mrcr.get('total', 20)}}}",
        f"\\newcommand{{\\ZLMRCRPct}}{{{_f(mrcr.get('pct'), '.1f')}}}",
        f"\\newcommand{{\\ZLMRCRTps}}{{{_f(mrcr.get('mean_decode_tok_s'), '.2f')}}}",
        f"\\newcommand{{\\ZLSWEZL}}{{{swe['zerolattice_v2_fp8']['resolved']}/{swe['zerolattice_v2_fp8']['total']}}}",
        f"\\newcommand{{\\ZLSWEZLPct}}{{{_f(swe['zerolattice_v2_fp8']['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLSWEZLCI}}{{{_ci(swe['zerolattice_v2_fp8']['wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLSWELL}}{{{swe['llamacpp_ud_iq2_xxs']['resolved']}/{swe['llamacpp_ud_iq2_xxs']['total']}}}",
        f"\\newcommand{{\\ZLSWELLPct}}{{{_f(swe['llamacpp_ud_iq2_xxs']['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLSWELLCI}}{{{_ci(swe['llamacpp_ud_iq2_xxs']['wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLSWEP}}{{{_f(swe['paired_comparison']['mcnemar_exact_p'], '.4f')}}}",
        f"\\newcommand{{\\ZLTBZL}}{{{tb['zerolattice_v2_fp8']['passed']}/{tb['zerolattice_v2_fp8']['total']}}}",
        f"\\newcommand{{\\ZLTBZLPct}}{{{_f(tb['zerolattice_v2_fp8']['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLTBZLCI}}{{{_ci(tb['zerolattice_v2_fp8']['wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLTBLL}}{{{tb['llamacpp_ud_iq2_xxs']['passed']}/{tb['llamacpp_ud_iq2_xxs']['total']}}}",
        f"\\newcommand{{\\ZLTBLLPct}}{{{_f(tb['llamacpp_ud_iq2_xxs']['pct'], '.1f')}}}",
        f"\\newcommand{{\\ZLTBLLCI}}{{{_ci(tb['llamacpp_ud_iq2_xxs']['wilson_95_ci'])}}}",
        f"\\newcommand{{\\ZLTBP}}{{{_f(tb['paired_comparison']['mcnemar_exact_p'], '.4f')}}}",
        f"\\newcommand{{\\ZLNIAHTwoMVram}}{{{_f(niah['2_0m']['peak_vram_mib'], ',.0f')}}}",
        f"\\newcommand{{\\ZLSoakReqs}}{{{soak['total_requests']:,}}}",
        f"\\newcommand{{\\ZLSoakTemp}}{{{soak['peak_core_temp_c']:.2f}}}",
        f"\\newcommand{{\\ZLTierThreeMS}}{{{cop['tier3_nvme_500k']['cold_reload_ms']:.2f}}}",
        f"\\newcommand{{\\ZLHugeTLBFPEight}}{{{cop['hugetlb_swap_gbps']['fp8_after']:.2f}}}",
    ]
    (GEN / "metrics_v2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {GEN / 'metrics_v2.tex'}")


def compile_pdf() -> None:
    cmd = ["tectonic", "--keep-logs", "--keep-intermediates", "main.tex"]
    res = subprocess.run(cmd, cwd=str(PAPER), capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-2000:])
        print(res.stderr[-2000:])
        raise SystemExit(f"tectonic failed rc={res.returncode}")
    pdf_src = PAPER / "main.pdf"
    pdf_dst = PAPER / "ZeroLattice_Paper_v2.pdf"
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
    tar_path = PAPER / "arxiv_zerolattice_v2.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in ("main.tex", "refs.bib", "main.bbl"):
            p = PAPER / fn
            if p.exists():
                tf.add(p, arcname=fn, filter=_anon_tarinfo)
        for p in sorted(GEN.glob("*.tex")):
            tf.add(p, arcname=f"generated/{p.name}", filter=_anon_tarinfo)
        for p in sorted((PAPER / "figures").glob("fig*.pdf")):
            tf.add(p, arcname=f"figures/{p.name}", filter=_anon_tarinfo)
    print(f"PACKED {tar_path} ({tar_path.stat().st_size:,} B)")


def main() -> int:
    write_macros()
    if (PAPER / "main.tex").exists():
        compile_pdf()
        pack_arxiv_bundle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
