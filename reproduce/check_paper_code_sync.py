"""Automated paper-to-artifact alignment check for Encodex ZeroLattice (Apache-2.0)."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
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

    # 3. Verify generated LaTeX macros align with benchmarks.json
    metrics_path = PAPER / "generated" / "metrics.tex"
    assert metrics_path.exists(), f"Missing {metrics_path}"
    metrics_tex = metrics_path.read_text(encoding="utf-8")

    zl = bm["headline_stock_420w"]["zerolattice_v2"]
    ll = bm["headline_stock_420w"]["llamacpp_ud_iq2_xxs_linux_cuda"]
    q = bm["quality_and_fidelity"]
    lcb_cci = q["lcb_v6_private_stock_420w"]["problem_cluster_boot_95_ci"]
    checks = [
        ("ZLBOneProfile", f"{zl['raw_b1_fp8_graph_profile_tok_s']:.2f}"),
        ("ZLBOneEffSLPct", f"{zl['raw_b1_fp8_eff_bw_sl_pct']:.1f}"),
        ("LLTG", f"{ll['tg128_tok_s']:.2f}"),
        ("LLPPL", f"{ll['wikitext2_ppl']['ppl']:.4f}"),
        ("ZLPPL", f"{q['wikitext2_16384t_full_vocab']['student_ppl']:.4f}"),
        ("ZLAIMEAvg", f"{q['aime25_avg16_stock_420w']['avg_pct']:.2f}"),
        ("ZLLCBPrivAvg", f"{q['lcb_v6_private_stock_420w']['avg_pct']:.2f}"),
        ("ZLLCBClusterCI", f"{lcb_cci[0]:.2f}\\%, {lcb_cci[1]:.2f}\\%"),
        ("ZLSWEZL", f"{q['swebench_verified_50_head_to_head']['zerolattice_v2_fp8']['resolved']}/50"),
        ("ZLTBZL", f"{q['terminal_bench_2_0_head_to_head']['zerolattice_v2_fp8']['passed']}/50"),
    ]
    for name, needle in checks:
        assert needle in metrics_tex, f"Sync check failed for {name}: expected {needle!r}"

    # 4. Verify bundled paper PDF, arXiv tarball (+ fig0), HTML5 web edition & llms.txt exist
    tar_path = PAPER / "arxiv_zerolattice.tar.gz"
    for art in (
        PAPER / "ZeroLattice_Paper.pdf",
        tar_path,
        PAPER / "index.html",
        ROOT / "llms.txt",
    ):
        assert art.exists() and art.stat().st_size > 1_000, f"Missing/tiny artifact: {art}"
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
    assert "figures/fig0_architecture_timeline.pdf" in names, (
        f"Missing figures/fig0_architecture_timeline.pdf in {tar_path}"
    )

    # 5. Verify zero stale overclaims or obsolete 'ZeroLattice v2' / 'v2.0.0' branding across primary surfaces
    stale_overclaims = [
        (re.compile(r"16\s*[×x]\s*longer context", re.I), "stale '16× longer context' claim"),
        (re.compile(r"2,235(?:\.13)?\s*tok/s[^\n]{0,40}cross-file", re.I), "stale '2,235 cross-file' claim"),
        (re.compile(r"cross-file[^\n]{0,40}2,235(?:\.13)?", re.I), "stale 'cross-file 2,235' claim"),
        (re.compile(r"ZeroLattice\s+[vV]2|ZeroLattice_Paper_v2|arxiv_zerolattice_v2|v2\.0\.0"), "stale 'v2' public branding"),
    ]
    for surf in (PAPER / "main.tex", ROOT / "README.md", PAPER / "index.html", ROOT / "llms.txt", ROOT / "CITATION.cff"):
        txt = surf.read_text(encoding="utf-8")
        for rx, desc in stale_overclaims:
            assert not rx.search(txt), f"{desc} found in {surf.relative_to(ROOT)}"

    # 6. Verify every published_surface_artifacts entry in RELEASE_MANIFEST.json matches on-disk SHA-256
    pub = manifest.get("published_surface_artifacts", {})
    assert pub, "Missing published_surface_artifacts in RELEASE_MANIFEST.json"
    for rel, meta in pub.items():
        fp = ROOT / rel
        assert fp.exists(), f"Manifest artifact missing on disk: {rel}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == meta["sha256"], (
            f"Manifest SHA256 mismatch for {rel}: {actual} != {meta['sha256']}"
        )

    # 7. Verify zero forbidden license typos or copyright placeholders across repo text files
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
        "[check_paper_code_sync] PASS (SHA256SUMS OK, metrics/PDF/tarball+fig0/HTML/llms.txt synced, branding & overclaims clean, manifest hashes OK, licenses clean)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
