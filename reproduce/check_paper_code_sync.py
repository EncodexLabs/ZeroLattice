"""Automated paper-to-artifact alignment check for Encodex ZeroLattice v2 (Apache-2.0)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "reproduce" / "results_frozen"
PAPER = ROOT / "paper"


def main() -> int:
    # 1. Verify frozen V1 historical SHA256SUMS.txt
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

    # 2. Verify canonical V2 benchmarks.json & RELEASE_MANIFEST.json
    bm = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    assert bm["schema"] == "zerolattice.benchmarks.v2"
    assert manifest["schema"] == "zerolattice.release_manifest.v2"

    # 3. Verify generated V2 LaTeX macros align with benchmarks.json
    metrics_path = PAPER / "generated" / "metrics_v2.tex"
    assert metrics_path.exists(), f"Missing {metrics_path}"
    metrics_tex = metrics_path.read_text(encoding="utf-8")

    zl = bm["headline_stock_420w"]["zerolattice_v2"]
    ll = bm["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    q = bm["quality_and_fidelity"]
    checks = [
        ("ZLBOneProfile", f"{zl['raw_b1_fp8_graph_profile_tok_s']:.2f}"),
        ("LLTG", f"{ll['tg128_tok_s']:.2f}"),
        ("LLPPL", f"{ll['wikitext2_ppl']['ppl']:.4f}"),
        ("ZLPPL", f"{q['wikitext2_16384t_full_vocab']['student_ppl']:.4f}"),
        ("ZLAIMEAvg", f"{q['aime25_avg16_stock_420w']['avg_pct']:.2f}"),
        ("ZLLCBPrivAvg", f"{q['lcb_v6_private_stock_420w']['avg_pct']:.2f}"),
        ("ZLSWEZL", f"{q['swebench_verified_50_head_to_head']['zerolattice_v2_fp8']['resolved']}/50"),
        ("ZLTBZL", f"{q['terminal_bench_2_0_head_to_head']['zerolattice_v2_fp8']['passed']}/50"),
    ]
    for name, needle in checks:
        assert needle in metrics_tex, f"Sync check failed for {name}: expected {needle!r}"

    # 4. Verify bundled V2 paper PDF, arXiv tarball, HTML5 web edition & llms.txt exist
    for art in (
        PAPER / "ZeroLattice_Paper_v2.pdf",
        PAPER / "arxiv_zerolattice_v2.tar.gz",
        PAPER / "index.html",
        ROOT / "llms.txt",
    ):
        assert art.exists() and art.stat().st_size > 1_000, f"Missing/tiny V2 artifact: {art}"

    # 5. Verify zero forbidden license typos or copyright placeholders across repo text files
    bad_patterns = [
        (re.compile(r"no-cloud", re.I), "forbidden 'no-cloud' license typo"),
        (re.compile(r"Copyright \(c\) \d{4} The Shop"), "stale 'The Shop' copyright placeholder"),
    ]
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in {".git", ".pytest_cache", "__pycache__"} for part in p.parts) or p.name.endswith(".egg-info"):
            continue
        if p.suffix.lower() in {".md", ".txt", ".py", ".sh", ".tex", ".json", ".toml", ".cff", ".yaml", ".yml", ".html"} or p.name in {"LICENSE", "PAPER_LICENSE", "COMMERCIAL_LICENSE.md", "Dockerfile"}:
            if p.name == "check_paper_code_sync.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for rx, desc in bad_patterns:
                assert not rx.search(txt), f"{desc} found in {p.relative_to(ROOT)}"

    print(
        f"[check_paper_code_sync] PASS (SHA256SUMS OK, V2 metrics/PDF/tarball/HTML/llms.txt synced, licenses clean)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
