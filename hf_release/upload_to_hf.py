"""Dry-run-by-default Hugging Face Hub uploader for EncodexLabs ZeroLattice v2.

NEVER uploads unless `--execute` is passed. Refuses any `.pt`/`.pth`/`.bin` pickle files!
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ORG = "EncodexLabs"
REPOS = [
    ("model", f"{ORG}/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw", "NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw"),
    ("model", f"{ORG}/Qwen3-30B-A3B-Instruct-2507-ZeroLattice", "Qwen3-30B-A3B-Instruct-2507-ZeroLattice"),
    ("dataset", f"{ORG}/ZeroLattice-Benchmarks", "ZeroLattice-Benchmarks"),
]


def _verify_no_pickles(folder: Path) -> None:
    bad = [
        p
        for ext in ("*.pt", "*.pth", "*.bin", "*.pkl", "*.pickle", "*.ckpt")
        for p in folder.rglob(ext)
    ]
    if bad:
        raise RuntimeError(f"Refusing to upload unsafe pickle files: {[b.name for b in bad]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--mtp-safetensors", default=None, help="Optional path to mtp_1bit.safetensors")
    ap.add_argument("--dataset-dir", default=None, help="Optional reproduce/results_frozen directory for historical raw JSONLs")
    ap.add_argument("--execute", action="store_true", help="Actually upload to Hugging Face")
    args = ap.parse_args()

    base = Path(args.base_dir)
    for rtype, repo_id, sub in REPOS:
        card_dir = base / sub
        _verify_no_pickles(card_dir)
        assert (card_dir / "README.md").exists(), f"Missing README.md in {card_dir}"
        print(f"[plan] {rtype:7s} -> https://huggingface.co/{'datasets/' if rtype=='dataset' else ''}{repo_id}")

    if not args.execute:
        print("[dry-run] Zero uploads executed. Pass --execute when approved.")
        return 0

    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token) if token else HfApi()
    for rtype, repo_id, sub in REPOS:
        api.create_repo(repo_id=repo_id, repo_type=rtype, exist_ok=True, private=False)
        api.upload_folder(folder_path=str(base / sub), repo_id=repo_id, repo_type=rtype,
                          commit_message="Release ZeroLattice v2.0.0")
    if args.mtp_safetensors:
        mp = Path(args.mtp_safetensors)
        assert mp.suffix == ".safetensors", "MTP file must be pure .safetensors"
        api.upload_file(path_or_fileobj=str(mp), path_in_repo="mtp_1bit.safetensors",
                        repo_id=f"{ORG}/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw",
                        repo_type="model",
                        commit_message="Add 0.495 GiB 1.125 bpw RHT-128 mtp_1bit.safetensors (v2.0.0)")
    if args.dataset_dir:
        dd = Path(args.dataset_dir)
        _verify_no_pickles(dd)
        api.upload_folder(folder_path=str(dd), repo_id=f"{ORG}/ZeroLattice-Benchmarks",
                          repo_type="dataset", commit_message="Sync frozen historical baseline archive")
    print("[uploaded] All 3 EncodexLabs HF repos updated to v2.0.0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
