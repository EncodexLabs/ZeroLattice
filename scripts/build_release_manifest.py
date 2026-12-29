#!/usr/bin/env python3
"""Build canonical ZeroLattice/RELEASE_MANIFEST.json with SHA-256 checksums for all published
and archived V2 artifacts, and mirror into hf_release/ directories."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENG_RES = Path(
    os.environ.get(
        "ZEROLATTICE_RESULTS_DIR",
        str(ROOT / "results"),
    )
)
STEP0 = ENG_RES / "release_manifest_step0.json"


def _sha256(p: Path) -> dict[str, int | str]:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"bytes": p.stat().st_size, "sha256": h.hexdigest()}


def main() -> int:
    if STEP0.exists():
        base = json.loads(STEP0.read_text(encoding="utf-8"))
    else:
        existing = ROOT / "RELEASE_MANIFEST.json"
        if not existing.exists():
            raise FileNotFoundError(
                f"Neither {STEP0} nor {existing} exists; cannot preserve GPU binary hashes."
            )
        base = json.loads(existing.read_text(encoding="utf-8"))
    manifest = dict(base)
    manifest["date"] = "2026-12-29"
    manifest["release_tag"] = "v1.0.0"

    pub_files = [
        "benchmarks.json",
        "llms.txt",
        "CITATION.cff",
        "LICENSE",
        "COMMERCIAL_LICENSE.md",
        "PAPER_LICENSE",
        "reproduce/LICENSE",
        "README.md",
        "paper/ZeroLattice_Paper.pdf",
        "paper/arxiv_zerolattice.tar.gz",
        "paper/index.html",
        "paper/generated/metrics.tex",
        "paper/ZENODO_METADATA.json",
        "scripts/pack_zlbin.py",
        "docs/END_TO_END_OPTIMIZATION.md",
        "docs/HOW_WE_BUILT_IT.md",
        "docs/ARCHITECTURE_END_TO_END.md",
        "docs/ROOFLINE_FORENSICS.md",
        "docs/GRAVEYARD.md",
        "docs/MODEL_ADAPTATION_GUIDE.md",
    ]
    manifest["published_surface_artifacts"] = {}
    for rel in pub_files:
        fp = ROOT / rel
        if fp.exists():
            manifest["published_surface_artifacts"][rel] = _sha256(fp)

    manifest["milestone_ledger_summary"] = {
        "M01_to_M03": "Linux port, PagedDSAPool, RowFP8, 2.125/2.225 bpw (1,424 B/tok) ZL2 rotated sparse KV, 2.0M context residency",
        "M04_to_M06": "sm_120a CUDA/PTX kernels, Cauchy-Schwarz lm_head shortlist, 2-stream MoE || Mixer+Shared overlap (isolated +15.2% B=1, +18.0% B=8; 2.68x bundled with TC+LUT)",
        "M07": "Standalone zero-PyTorch C++20 runtime (422 MiB RSS, ~3.5s boot) + 0.495 GiB 1.125 bpw RHT-128 MTP-3 + exact 0.0 GDP rollback",
        "M08": "25-min chaotic production soak (3,382 reqs, 10/10 gates, 0 errs, 0 leaks) + Dual-Profile FP8/ZL2 routing",
        "M09": "Blackwell roofline & scheduler pass (332.90 B=1, 1,745.58 B=8, 867.58 live 100k swarm) + 10 workstation co-processor subsystems (HugeTLB, io_uring O_DIRECT, CCD0/CCD1) + Appendix B 420 W daily profile",
        "v2_release": "zl_prefill.cu ZL2 indexer scale hotfix (53a841b) + full public external benchmarks (AIME25 avg@16, LCB v6 hidden avg@3, MRCR, head-to-head SWE-bench Verified & Terminal-Bench 2.0)",
    }

    txt = json.dumps(manifest, indent=2) + "\n"
    for rx in (r"/home/[A-Za-z0-9_.-]+/", r"/Users/[A-Za-z0-9_.-]+/", r"\b10\.0\.0\.", r"\b100\.81\."):
        assert not re.search(rx, txt), f"Privacy firewall hit in RELEASE_MANIFEST.json: {rx}"

    out = ROOT / "RELEASE_MANIFEST.json"
    out.write_text(txt, encoding="utf-8")
    for dst_dir in (
        ROOT / "hf_release" / "NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw",
        ROOT / "hf_release" / "ZeroLattice-Benchmarks",
    ):
        shutil.copy2(out, dst_dir / "RELEASE_MANIFEST.json")
    print(f"WROTE {out} ({out.stat().st_size:,} B) + mirrored to HF dirs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
