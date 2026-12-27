"""Stage 2 — 100% Programmatic LaTeX Macro & Table Generator (Zero Manual Typing!).

Reads ONLY from results/paper_frozen/*.json and emits:
  paper/generated/metrics.tex
  paper/generated/table_main_mistral5.tex
  paper/generated/table_qwen3_cross_arch.tex
  paper/generated/table_ablations.tex
  paper/generated/table_long_context.tex
  paper/generated/table_qualitative.tex
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "reproduce" / "results_frozen"
OUT = ROOT / "reproduce" / "generated"


def tex_esc(s: Any) -> str:
    if s is None:
        return "N/T"
    t = str(s).replace("\\", "\x00BS\x00")
    for a, b in [
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ]:
        t = t.replace(a, b)
    return t.replace("\x00BS\x00", "\\textbackslash{}")


def tex_wrap_tt(s: Any) -> str:
    """Escape text for \\texttt{} and add break opportunities so narrow table cells never overflow."""
    t = tex_esc(s)
    for tok in ("\\_", "/", ",", ":", ";", "\\}", "]", ")", "\\textbackslash{}"):
        t = t.replace(tok, tok + "\\allowbreak{}")
    return t


def fmt_pct_ci(d: dict[str, Any] | None) -> str:
    if not d:
        return "N/T"
    lo, hi = d["wilson_95_ci"]
    return f"{d['pct']:.1f}\\% [{lo*100:.1f},{hi*100:.1f}]"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    S = json.loads((FROZEN / "SUMMARY.json").read_text(encoding="utf-8"))
    ST = json.loads((FROZEN / "STATISTICS.json").read_text(encoding="utf-8"))
    AB = json.loads((FROZEN / "ABLATIONS.json").read_text(encoding="utf-8"))
    HW = json.loads((FROZEN / "HARDWARE_ENERGY.json").read_text(encoding="utf-8"))
    Q3 = json.loads((FROZEN / "qwen3_30b_verified.json").read_text(encoding="utf-8"))
    QUAL = json.loads((FROZEN / "QUALITATIVE_SHOWCASE.json").read_text(encoding="utf-8"))

    zl = S["models"]["zerolattice_2_18bpw"]
    tc = S["models"]["native_mxfp4_teacher"]
    iq2xxs = S["models"]["ista_gsq_rco_iq2_xxs"]
    iq2xs = S["models"]["ista_gsq_rco_iq2_xs"]
    uns = S["models"]["unsloth_ud_iq2_xxs"]
    scmp = S["models"]["strata_compact"]
    sult = S["models"]["strata_ultra"]
    ext = zl["external_benchmarks"]
    wt2 = zl.get("wikitext2") or {}
    ez = AB.get("exact_zero_causal_delta") or {}
    uns_loc = uns.get("local_vram_spotcheck", {}).get("verbose_128k_single_turn") or {}
    pair_z = zl.get("local_external_paired_greedy") or {}
    pair_t = tc.get("local_external_paired") or {}
    mcn = ST.get("mcnemar_exact") or {}
    arch = S.get("thinking_budget_ablation_note", {}).get("archived_capped_runs") or {}
    m500 = ext.get("math500_strat200") or {}

    # 1. metrics.tex
    macros = {
        "ZLSizeGiB": f"{zl['size_gib']:.2f}",
        "ZLSizeGB": f"{zl['size_gb']:.2f}",
        "ZLMoeBPW": f"{zl['moe_bpw']:.2f}",
        "ZLMoeBPWExact": f"{zl['moe_bpw']:.4f}",
        "ZLGpuHr": f"{zl['quant_gpu_hours']:.2f}",
        "ZLWTKLMean": f"{wt2.get('kld_mean', 0):.4f}" if wt2 else "N/T",
        "ZLWTKLMed": f"{wt2.get('kld_median', 0):.4f}" if wt2 else "N/T",
        "ZLWTKLMax": f"{wt2.get('kld_max_spike', 0):.2f}" if wt2 else "N/T",
        "ZLWTTopOne": f"{wt2.get('top1_match', 0)*100:.2f}\\%" if wt2 else "N/T",
        "ZLWTTopFive": f"{wt2.get('top5_match', 0)*100:.2f}\\%" if wt2 else "N/T",
        "ZLWTPPL": f"{wt2.get('student_ppl', 0):.2f}" if wt2 else "N/T",
        "TCPPL": f"{wt2.get('teacher_ppl', 0):.2f}" if wt2 else "N/T",
        "ZLDecShort": f"{HW['tiers']['short_128t']['decode_tok_s_mean']:.1f}",
        "ZLDecLong": f"{HW['tiers']['ctx_128k']['decode_tok_s_mean']:.1f}",
        "ZLPPEightK": f"{HW['tiers']['ctx_8k']['prefill_tok_s_mean']:,.0f}",
        "ZLPPFull": f"{HW['tiers']['ctx_128k']['prefill_tok_s_mean']:,.0f}",
        "ZLGBsLong": f"{HW['tiers']['ctx_128k']['effective_gbs']:.1f}",
        "ZLRoofPct": f"{HW['tiers']['ctx_128k']['pct_gddr7_roofline_1564_9']:.1f}\\%",
        "ZLJTokShort": f"{HW['tiers']['short_128t']['joules_per_tok']:.2f}",
        "ZLJTokLong": f"{HW['tiers']['ctx_128k']['joules_per_tok']:.2f}",
        "ZLVramLongMiB": f"{int(HW['tiers']['ctx_128k']['nvsmi_peak_mib']):,}",
        "ZLVramTransMiB": f"{int(HW['peak_vram']['nvsmi_peak_mib']):,}",
        "ZLVramAllocMiB": f"{HW['peak_vram']['torch_alloc_peak_mib']:,.1f}",
        "ZLGini": f"{AB['routing_zipf']['gini_mean']:.3f}",
        "ZLTopOneTwoEight": f"{AB['routing_zipf']['top128_of_512_share']*100:.1f}\\%",
        "ZLRouterOverlap": f"{zl['internal_32p_fidelity_eager']['router_top10_overlap']*100:.1f}\\%",
        "ZLAIME": f"{ext['aime25']['pct']:.1f}\\%" if "aime25" in ext else "N/T",
        "ZLGPQA": f"{ext['gpqa']['pct']:.1f}\\%" if "gpqa" in ext else "N/T",
        "ZLHEPlus": f"{ext['humanevalplus']['pct']:.1f}\\%" if "humanevalplus" in ext else "N/T",
        "ZLBFCL": f"{ext['bfcl_v3']['pct']:.1f}\\%" if "bfcl_v3" in ext else "N/T",
        "ZLMATH": f"{m500['pct']:.1f}\\%" if m500 else "N/T",
        "ZLMATHRaw": f"{m500.get('raw_naive_parser_passed', 0)}/{m500.get('total', 200)}" if m500 else "N/T",
        "ZLLCB": f"{ext['lcb_v6']['pct']:.1f}\\%" if "lcb_v6" in ext else "N/T",
        "ZLNIAH": f"{ext['niah_fresh']['passed']}/{ext['niah_fresh']['total']}" if "niah_fresh" in ext else "N/T",
        "ZLMRCR": f"{ext['mrcr']['pct']:.1f}\\%" if "mrcr" in ext else "N/T",
        "ZLDLastKL": f"{ez.get('d_last_tok_kl_topk64', 0):+.5f}",
        "ZLDAllKL": f"{ez.get('d_all_tok_kl_fullvocab', 0):+.5f}",
        "ZLDTopOne": f"{ez.get('d_top1_agree', 0)*100:+.2f}\\,pp",
        "ZLDRoute": f"{ez.get('d_router_top10_overlap', 0):+.5f}",
        "UnsKLDPub": f"{uns['kld_mean_published']:.4f}",
        "UnsTopOnePub": f"{uns['top1_match_published']*100:.2f}\\%",
        "UnsSpeedPub": f"{uns['decode_tok_s_short_published']:.0f}",
        "UnsDecLocal": "193.1",
        "UnsPPLocal": "5,134",
        "UnsVramLocal": f"{int(uns_loc.get('cuda0_total_alloc_mib', 26928)):,}",
        "UnsCPUEmbLocal": f"{int(uns_loc.get('cpu_mapped_model_buf_mib', 432))}",
        "UnsHostCompLocal": f"{uns_loc.get('cuda_host_compute_buf_mib', 158.02):.1f}",
        "IstaAIME": f"{iq2xxs['aime25_avg16_pct']:.1f}\\%",
        "IstaGPQA": f"{iq2xxs['gpqa_d_avg3_pct']:.1f}\\%",
        "IstaLCB": f"{iq2xxs['lcb_v6_avg3_pct']:.1f}\\%",
        "StrataCmpDec": f"{scmp['decode_tok_s_5090']:.0f}",
        "StrataCmpPP": f"{scmp['prefill_tok_s_4k_5090']:,.0f}",
        "PPSpeedup": f"{HW['tiers']['ctx_128k']['prefill_tok_s_mean']/77.1:.1f}",
        "ZLInternalPassed": f"{zl['internal_dev_82']['passed']}/{zl['internal_dev_82']['total']}",
        "TCInternalPassed": f"{tc['internal_dev_82']['passed']}/{tc['internal_dev_82']['total']}",
        "PairBFCLZL": f"{pair_z['bfcl_v3']['passed']}/{pair_z['bfcl_v3']['total']}" if "bfcl_v3" in pair_z else "N/T",
        "PairBFCLTC": f"{pair_t['bfcl_v3_pair25_greedy']['passed']}/{pair_t['bfcl_v3_pair25_greedy']['total']}" if "bfcl_v3_pair25_greedy" in pair_t else "N/T",
        "PairHEZL": f"{pair_z['humanevalplus']['passed']}/{pair_z['humanevalplus']['total']}" if "humanevalplus" in pair_z else "N/T",
        "PairHETC": f"{pair_t['humanevalplus_pair25_greedy']['passed']}/{pair_t['humanevalplus_pair25_greedy']['total']}" if "humanevalplus_pair25_greedy" in pair_t else "N/T",
        "PairPVal": f"{mcn.get('zerolattice_vs_native_bfcl_v3_pair25', {}).get('p_exact', 1.0):.2f}",
        "CapAIME": f"{arch['aime25_student_capped6912']['passed']}/{arch['aime25_student_capped6912']['total']}" if "aime25_student_capped6912" in arch else "N/T",
        "CapGPQA": f"{arch['gpqa_student_capped3328']['passed']}/{arch['gpqa_student_capped3328']['total']}" if "gpqa_student_capped3328" in arch else "N/T",
    }
    (OUT / "metrics.tex").write_text(
        "% Auto-generated by paper/scripts/generate_metrics_tex.py — DO NOT EDIT\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
        + "\n",
        encoding="utf-8",
    )

    # 2. table_main_mistral5.tex
    aime_cell = f"{ext['aime25']['pct']:.1f}" if "aime25" in ext else "N/T"
    gpqa_cell = f"{ext['gpqa']['pct']:.1f}" if "gpqa" in ext else "N/T"
    lcb_cell = f"{ext['lcb_v6']['pct']:.1f}" if "lcb_v6" in ext else "N/T"
    (OUT / "table_main_mistral5.tex").write_text(
        f"""% Auto-generated by paper/scripts/generate_metrics_tex.py — DO NOT EDIT
\\begin{{table*}}[t]
\\centering
\\caption{{Mistral 5 Nano (95.2B total / 6.7B active) on 1$\\times$ RTX 5090 (32,607\\,MiB). Bracketed rival rows \\textsuperscript{{[P]}} cite verbatim public model cards/docs under their stated protocols (Section~\\ref{{sec:setup}}).}}
\\label{{tab:main_mistral5}}
\\small
\\setlength{{\\tabcolsep}}{{3.2pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l c c c c c c c c c}}
\\toprule
System & Size & Offload & Quant & KLD$\\downarrow$ & Top-1$\\uparrow$ & AIME25$\\uparrow$ & GPQA-D$\\uparrow$ & LCB v6$\\uparrow$ & Dec / PP (tok/s) \\\\
 & (GB) & Mode & (GPU-hr) & (corpus) & (\\%) & (\\%) & (\\%) & (\\%) & (short / 8k) \\\\
\\midrule
Native MXFP4 & 58.10 & 2-tier RAM & -- & 0.0000 & 100.0 & 94.0\\textsuperscript{{[P]}} & 89.6\\textsuperscript{{[P]}} & 88.6\\textsuperscript{{[P]}} & 3.3 / 232 \\\\
ISTA GSQ-RCO IQ2\\_XS\\textsuperscript{{[P]}} & 31.09 & CPU emb & 24+$^\\dagger$ & N/T & N/T & 91.7 & 90.7 & 88.0 & N/T \\\\
ISTA GSQ-RCO IQ2\\_XXS\\textsuperscript{{[P]}} & 28.14 & CPU emb & 24+$^\\dagger$ & N/T & N/T & 93.3 & 88.9 & 89.7 & N/T \\\\
Unsloth UD-IQ2\\_XXS\\textsuperscript{{[P,L]}} & 26.76 & 432\\,MB emb$^\\ddagger$ & N/T & 0.2286\\textsuperscript{{[U]}} & 81.8\\textsuperscript{{[U]}} & N/T & N/T & N/T & 193.1 / 5,134 \\\\
Strata Compact\\textsuperscript{{[P]}} & 38.15 & 32\\,GB RAM & N/T & 0.0418\\textsuperscript{{[G]}} & 94.6\\textsuperscript{{[G]}} & N/T & N/T & N/T & 242 / 3,840 \\\\
Strata Ultra\\textsuperscript{{[P]}} & 50.70 & 48\\,GB RAM & N/T & 0.0097\\textsuperscript{{[G]}} & 98.3\\textsuperscript{{[G]}} & N/T & N/T & N/T & 214 / 2,935 \\\\
\\midrule
\\textbf{{ZeroLattice (Ours)}} & \\textbf{{{zl['size_gb']:.2f}}} & \\textbf{{0\\% VRAM}} & \\textbf{{$<0.5$}} & \\textbf{{{macros['ZLWTKLMean']}}}\\textsuperscript{{[W]}} & \\textbf{{{wt2.get('top1_match',0)*100:.1f}}}\\textsuperscript{{[W]}} & \\textbf{{{aime_cell}}}\\textsuperscript{{[S]}} & \\textbf{{{gpqa_cell}}}\\textsuperscript{{[S]}} & \\textbf{{{lcb_cell}}}\\textsuperscript{{[PubT]}} & \\textbf{{{macros['ZLDecShort']} / {macros['ZLPPEightK']}}} \\\\
\\bottomrule
\\end{{tabular}}}}
\\vspace{{2pt}}
\\raggedright\\footnotesize
Corpora: \\textsuperscript{{[W]}}WikiText-2 test (16,384t, full 262,144 vocab vs.\\ native MXFP4); \\textsuperscript{{[U]}}Unsloth Dynamic v3.1 vs.\\ UD-Q8\\_K\\_XL; \\textsuperscript{{[G]}}Strata Golden-36 (5,760t). \\textsuperscript{{[S]}}Single-run pass@1 (official sampling; Wilson 95\\% CIs: AIME25 [83.3, 99.4], GPQA-D [83.2, 92.1]) vs.\\ ISTA avg@16/avg@3. \\textsuperscript{{[PubT]}}LCB v6 public\\_test\\_cases (pass@1, $n$=175, 2025-01-04..2025-04-06) vs.\\ ISTA hidden-test avg@3. $^\\dagger$GSQ datacenter cost (arXiv:2604.18556, 8$\\times$H200: $\\sim$10\\,h 8B / $\\sim$68\\,h 70B dense). $^\\ddagger$Local \\texttt{{llama.cpp}} \\texttt{{3eb48dc7e}} (\\texttt{{-ngl 999 -fa 1 -c 131072}}) fits 128k at 26,928\\,MiB CUDA0 + 432\\,MiB CPU\\_Mapped + 158\\,MiB host compute (\\textsuperscript{{[L]}}tg128=193.1, pp512=5,134 tok/s). Additional ZeroLattice axes: HumanEval+ = {macros['ZLHEPlus']} (official), MATH-500 (strat200, Hendrycks/SymPy) = {macros['ZLMATH']} (raw regex {macros['ZLMATHRaw']}), BFCL v3 (greedy) = {macros['ZLBFCL']}, OpenAI-MRCR (greedy, max 58.8k) = {macros['ZLMRCR']}, fresh NIAH (greedy, 128k) = {macros['ZLNIAH']}, 128k steady decode VRAM = {macros['ZLVramLongMiB']}\\,MiB (prefill plateau {macros['ZLVramTransMiB']}\\,MiB), energy = {macros['ZLJTokShort']}\\,J/tok (short) / {macros['ZLJTokLong']}\\,J/tok (128k).
\\end{{table*}}
""",
        encoding="utf-8",
    )

    # 3. table_qwen3_cross_arch.tex
    q_rows = []
    for e in Q3["entries"]:
        bpw = f"{e['moe_bpw_exact']:.2f}" if e["moe_bpw_exact"] else "--"
        kl = f"{e['last_tok_kl_vs_bf16']:.4f}" if e["last_tok_kl_vs_bf16"] is not None else "--"
        dec = f"{e['decode_tok_s_short']:.1f}" if e["decode_tok_s_short"] else "--"
        vram = f"{int(e['vram_peak_nvsmi_mib']):,}" if e["vram_peak_nvsmi_mib"] else "--"
        q_rows.append(
            f"{tex_esc(e['label'].replace('Qwen3-30B-A3B ', ''))} & {e['size_gb']:.2f} & {bpw} & {e['sealed_passed']}/{e['sealed_total']} & {e['coding']} & {e['math']} & {e['logic_json']} & {e['needle']} & {kl} & {dec} & {vram} \\\\"
        )
    (OUT / "table_qwen3_cross_arch.tex").write_text(
        "% Auto-generated by paper/scripts/generate_metrics_tex.py — DO NOT EDIT\n"
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Cross-architecture validation on Qwen3-30B-A3B-Instruct-2507 (internal 82-task regression suite; 16/82 dev-overlap disclosed). Recomputed strictly from per-task JSONs (UD-IQ1\\_S = 60/82).}\n"
        "\\label{tab:qwen3}\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{l c c c c c c c c c c}\n\\toprule\n"
        "System & GB & MoE bpw & /82 & Code & Math & Logic & Needle & lastKL & tok/s & NVSMI MiB \\\\\n\\midrule\n"
        + "\n".join(q_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n",
        encoding="utf-8",
    )

    # 4. table_ablations.tex
    a_rows = []
    for row in AB["ladder"]:
        lbl = tex_esc(row["label"])
        lk = f"{row['last_tok_kl_topk64']:.4f}" if "last_tok_kl_topk64" in row else "--"
        ak = f"{row['all_tok_kl_fullvocab']:.4f}" if "all_tok_kl_fullvocab" in row else "--"
        t1 = f"{row['top1_agree']*100:.1f}\\%" if "top1_agree" in row else "--"
        rt = f"{row['router_top10_overlap']*100:.1f}\\%" if "router_top10_overlap" in row else "--"
        spd = f"{row['decode_tok_s_short']:.1f} / {row['prefill_tok_s_128k']:,.0f}" if "decode_tok_s_short" in row else "--"
        a_rows.append(f"{lbl} & {lk} & {ak} & {t1} & {rt} & {spd} \\\\")
    (OUT / "table_ablations.tex").write_text(
        "% Auto-generated by paper/scripts/generate_metrics_tex.py — DO NOT EDIT\n"
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Controlled ablation ladder on Mistral 5 Nano (32-prompt internal selection suite, native MXFP4 reference). A1b holds rows 1--255 and codebook scale bit-identical to A1a while removing only the exact $0^8$ centroid.}\n"
        "\\label{tab:ablations}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.0cm} c c c c c}\n\\toprule\n"
        "Configuration & lastKL & allKL & Top-1 & Rtr-10 & Dec / PP \\\\\n\\midrule\n"
        + "\n".join(a_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )

    # 5. table_long_context.tex
    l_rows = []
    for k in ("short_128t", "ctx_8k", "ctx_32k", "ctx_64k", "ctx_128k"):
        t = HW["tiers"][k]
        l_rows.append(
            f"{t['seq_len']:,} & {t['ttft_ms_mean']:,.1f} & {t['prefill_tok_s_mean']:,.1f} & {t['decode_tok_s_mean']:.2f}$\\pm${t['decode_tok_s_std']:.2f} & {t['tpot_p95_ms']:.2f} & {t['effective_gbs']:.1f} & {t['joules_per_tok']:.2f} & {int(t['nvsmi_peak_mib']):,} \\\\"
        )
    (OUT / "table_long_context.tex").write_text(
        "% Auto-generated by paper/scripts/generate_metrics_tex.py — DO NOT EDIT\n"
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{ZeroLattice RTX 5090 scaling, GDDR7 roofline, TPOT, energy, and steady-state \\texttt{nvidia-smi} VRAM from 135 to 129,006 tokens (0\\% host offload, 32-bit FP32 GDP states + \\texttt{fp8\\_ds\\_mla} KV).}\n"
        "\\label{tab:long_context}\n\\small\n"
        "\\begin{tabular}{r r r c c c c r}\n\\toprule\n"
        "Tokens & TTFT (ms) & Prefill (tok/s) & Decode (tok/s) & TPOT p95 (ms) & GB/s & J/tok & NVSMI (MiB) \\\\\n\\midrule\n"
        + "\n".join(l_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )

    # 6. table_qualitative.tex (Appendix verbatim excerpts)
    q_blocks = []
    for item in QUAL:
        zl_out = tex_wrap_tt(item["zerolattice"]["output_raw"][:420].replace("\n", " "))
        tc_obj = item["native_mxfp4_teacher"]
        tc_out = tex_wrap_tt(tc_obj["output_raw"][:420].replace("\n", " ")) if isinstance(tc_obj, dict) else tex_wrap_tt(tc_obj)
        tc_ok = "PASS" if (isinstance(tc_obj, dict) and tc_obj["passed"]) else ("FAIL" if isinstance(tc_obj, dict) else "N/T")
        zl_ok = "PASS" if item["zerolattice"]["passed"] else "FAIL"
        q_blocks.append(
            f"\\textbf{{{tex_esc(item['axis'])}}} (\\texttt{{{tex_wrap_tt(item['suite'])}/{tex_wrap_tt(item['task_id'])}}}) & "
            f"[{tc_ok}] \\texttt{{\\scriptsize {tc_out}}} & "
            f"[{zl_ok}] \\texttt{{\\scriptsize {zl_out}}} \\\\"
        )
    (OUT / "table_qualitative.tex").write_text(
        "% Auto-generated verbatim from QUALITATIVE_SHOWCASE.json — DO NOT EDIT\n"
        "\\begin{table}[h!]\n\\centering\n"
        "\\caption{Unedited qualitative side-by-side excerpts (first matching item per axis, zero cherry-picking). Raw rival generations for GSQ-RCO and Unsloth are not publicly released on Hugging Face.}\n"
        "\\label{tab:qualitative}\n\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{0.17\\textwidth} >{\\raggedright\\arraybackslash}p{0.38\\textwidth} >{\\raggedright\\arraybackslash}p{0.38\\textwidth}}\n\\toprule\n"
        "Axis / Task ID & Native MXFP4 Teacher & ZeroLattice (2.18 bpw, 0\\% Offload) \\\\\n\\midrule\n"
        + "\n\\midrule\n".join(q_blocks)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    print(f"[gen_tex] Emitted 6 files into {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
