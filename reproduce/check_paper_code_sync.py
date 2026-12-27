"""Automated paper-to-artifact alignment check for Encodex ZeroLattice (Apache-2.0)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "reproduce" / "results_frozen"
GEN = ROOT / "reproduce" / "generated"
PAPER = ROOT / "paper"


def main() -> int:
    # 1. Verify SHA256SUMS.txt
    sums_path = FROZEN / "SHA256SUMS.txt"
    assert sums_path.exists(), f"Missing {sums_path}"
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(None, 1)
        fp = FROZEN / rel.strip()
        assert fp.exists(), f"Missing frozen file: {rel}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected, f"SHA256 mismatch for {rel}: {actual} != {expected}"

    # 2. Verify generated tables & macros align with frozen JSONs
    S = json.loads((FROZEN / "SUMMARY.json").read_text(encoding="utf-8"))
    HW = json.loads((FROZEN / "HARDWARE_ENERGY.json").read_text(encoding="utf-8"))
    Q3 = json.loads((FROZEN / "qwen3_30b_verified.json").read_text(encoding="utf-8"))
    zl = S["models"]["zerolattice_2_18bpw"]

    metrics_tex = (GEN / "metrics.tex").read_text(encoding="utf-8")
    main_tbl = (GEN / "table_main_mistral5.tex").read_text(encoding="utf-8")
    q3_tbl = (GEN / "table_qwen3_cross_arch.tex").read_text(encoding="utf-8")
    abl_tbl = (GEN / "table_ablations.tex").read_text(encoding="utf-8")
    lc_tbl = (GEN / "table_long_context.tex").read_text(encoding="utf-8")

    checks = [
        ("ZLSizeGB", f"{zl['size_gb']:.2f}", metrics_tex),
        ("ZLMoeBPWExact", f"{zl['moe_bpw']:.4f}", metrics_tex),
        ("ZLWTKLMean", f"{zl['wikitext2']['kld_mean']:.4f}", metrics_tex),
        ("ZLAIME", f"{zl['external_benchmarks']['aime25']['pct']:.1f}", main_tbl),
        ("ZLGPQA", f"{zl['external_benchmarks']['gpqa']['pct']:.1f}", main_tbl),
        ("ZLLCB", f"{zl['external_benchmarks']['lcb_v6']['pct']:.1f}", main_tbl),
        ("NVSMI128k", f"{int(HW['tiers']['ctx_128k']['nvsmi_peak_mib']):,}", lc_tbl),
        ("Qwen3_UD_IQ1_S", "60/82", q3_tbl),
        ("A1b_exact_zero", "0.7131", abl_tbl),
    ]
    for name, needle, hay in checks:
        assert needle in hay, f"Sync check failed for {name}: expected {needle!r}"

    # Verify Qwen3 row count matches JSON
    assert len(Q3["entries"]) == 5, f"Unexpected Qwen3 entry count: {len(Q3['entries'])}"

    # 3. Verify bundled paper PDF & arXiv tarball exist
    for art in (PAPER / "ZeroLattice_Paper.pdf", PAPER / "arxiv_zerolattice_v1.tar.gz"):
        assert art.exists() and art.stat().st_size > 10_000, f"Missing/tiny paper artifact: {art}"

    # 4. Verify zero forbidden license typo across repo text files
    typo_rx = re.compile(r"no-cloud", re.I)
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in {".git", ".pytest_cache", "__pycache__"} for part in p.parts) or p.name.endswith(".egg-info"):
            continue
        if p.suffix.lower() in {".md", ".txt", ".py", ".sh", ".tex", ".json", ".toml", ".cff", ".yaml", ".yml"} or p.name in {"LICENSE", "PAPER_LICENSE", "Dockerfile"}:
            if p.name == "check_paper_code_sync.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert not typo_rx.search(txt), f"Forbidden license typo found in {p.relative_to(ROOT)}"

    print(f"[check_paper_code_sync] PASS (SHA256SUMS OK, bytes={zl['size_bytes']:,}, all tables/artifacts/licenses clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
