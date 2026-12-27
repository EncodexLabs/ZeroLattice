"""Dry-run-by-default Hugging Face Hub uploader & Collection creator for EncodexLabs.

NEVER uploads unless BOTH `--execute` is explicitly passed AND `HF_TOKEN` is set in env.
Verifies ZERO `.pt`/`.pth`/`.bin` pickle files before uploading any model repo!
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
    bad = list(folder.rglob("*.pt")) + list(folder.rglob("*.pth")) + list(folder.rglob("*.bin"))
    if bad:
        raise RuntimeError(f"Refusing to upload unsafe pickle files: {[b.name for b in bad]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--weights-dir", default=None, help="Optional exported SafeTensors directory for Mistral 5 Nano")
    ap.add_argument("--dataset-dir", default=None, help="Optional results/paper_frozen directory for raw JSONLs")
    ap.add_argument("--execute", action="store_true", help="Actually upload to Hugging Face (default: dry-run only!)")
    args = ap.parse_args()

    base = Path(args.base_dir)
    for rtype, repo_id, sub in REPOS:
        card_dir = base / sub
        _verify_no_pickles(card_dir)
        assert (card_dir / "README.md").exists(), f"Missing README.md in {card_dir}"
        print(f"[plan] {rtype:7s} -> https://huggingface.co/{'datasets/' if rtype=='dataset' else ''}{repo_id} (card={card_dir.name})")

    if args.weights_dir:
        wd = Path(args.weights_dir)
        _verify_no_pickles(wd)
        shards = sorted(wd.glob("*.safetensors"))
        print(f"[plan] SafeTensors shards: {len(shards)} files in {wd}")

    if not args.execute:
        print("[dry-run] Zero uploads executed. Inspect staged cards and pass `--execute` with HF_TOKEN when approved.")
        return 0

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required for --execute.")

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    for rtype, repo_id, sub in REPOS:
        api.create_repo(repo_id=repo_id, repo_type=rtype, exist_ok=True, private=False)
        api.upload_folder(folder_path=str(base / sub), repo_id=repo_id, repo_type=rtype)
    if args.weights_dir:
        api.upload_folder(folder_path=str(args.weights_dir), repo_id=f"{ORG}/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw", repo_type="model")
    if args.dataset_dir:
        api.upload_folder(folder_path=str(args.dataset_dir), repo_id=f"{ORG}/ZeroLattice-Benchmarks", repo_type="dataset")
    col = api.create_collection(
        title="ZeroLattice: NemoChonk-Nano-95B (Mistral 5) & Qwen3",
        namespace=ORG,
        description="2.18 bpw SafeTensors for NemoChonk-Nano-95B-A7B (Mistral 5 Nano, 128k on 1x RTX 5090), Qwen3-30B-A3B-2507 recipes & benchmarks.",
        exists_ok=True,
    )
    for rtype, repo_id, _ in REPOS:
        api.add_collection_item(collection_slug=col.slug, item_id=repo_id, item_type=rtype, exists_ok=True)
    print(f"[uploaded] Collection live: {col.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
