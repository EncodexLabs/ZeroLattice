---
license: apache-2.0
tags:
  - benchmark
  - quantization
  - evaluation
  - zerolattice
  - nemochonk
  - mistral
  - mistral-5-nano
  - qwen3
  - rtx-5090
  - energy
  - kld
---

# Encodex ZeroLattice — Frozen Benchmark & Telemetry Dataset

**Paper:** `arxiv:26XX.XXXXX` *(placeholder until arXiv publication)* · **Zenodo DOI:** [10.5281/zenodo.25685996](https://doi.org/10.5281/zenodo.25685996) (concept: [10.5281/zenodo.25685994](https://doi.org/10.5281/zenodo.25685994)) · **Code:** [EncodexLabs/ZeroLattice](https://github.com/EncodexLabs/ZeroLattice) · **Models:** [NemoChonk-Nano-95B (Mistral 5 Nano)](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) · [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice)

## TL;DR

- Complete **SHA256-checksummed** raw evaluation artifacts behind **Encodex ZeroLattice**: 26 files covering external 2026 benchmark JSONLs, full-vocabulary `WikiText-2` KLD paired vs. native `MXFP4`, causal `A0–A4+` ablations (incl. `A1b - A1a` exact-zero delta), `1 Hz nvidia-smi` power/VRAM sweep CSV, `Unsloth UD-IQ2_XXS` local `llama.cpp` 128k buffer audit, and `Qwen3-30B-A3B` verified counts.
- Archived capped-budget runs (`raw/archived_capped_runs/`) are preserved transparently and excluded from all headline tables.
- Plain **`Apache-2.0`** license for friction-free independent auditing and reproduction.

## Contents

- `SUMMARY.json`, `STATISTICS.json` (10,000-resample bootstrap seed `20261226`, Wilson 95% CIs, exact paired McNemar tests)
- `ABLATIONS.json`, `HARDWARE_ENERGY.json`, `QUALITATIVE_SHOWCASE.json`, `qwen3_30b_verified.json`
- `raw/*.jsonl` (`aime25`, `gpqa`, `math500_strat200` + `math500_strat200_rescored.json`, `lcb_v6`, `humanevalplus`, `bfcl_v3`, `mrcr`, `niah_fresh`, paired greedy teacher/student `pair25`)
- `raw/nvsmi_power_sweep.csv`, `raw/wikitext2_kld_paired.json`, `raw/ablations_a0_a1.json`, `raw/unsloth_iq2xxs_vram_spotcheck.json`
- `SHA256SUMS.txt` (verify with `shasum -a 256 -c SHA256SUMS.txt`)

## Quick Reproduction

```bash
git clone https://github.com/EncodexLabs/ZeroLattice && cd ZeroLattice
bash reproduce/reproduce_all.sh
```

## License

- This dataset & reproduction harness: **`Apache-2.0`**
- Paper, figures & tables: **`CC-BY-4.0`**
- Core ZeroLattice engine & quantized weights: **`MIT No-Claude License (MITNC-1.0)`** (`Apache-2.0` on request via `chafik.moucharaf@encodex.ai`)

## BibTeX

```bibtex
@article{moucharaf2026zerolattice,
  title   = {Encodex ZeroLattice: Sub-2.2-Bit Single-GPU Inference for 95B Hybrid Mixture-of-Experts Models via Double-Quantization Lattice Coding and Sparse Activation Preservation},
  author  = {Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush},
  journal = {arXiv preprint arXiv:26XX.XXXXX},
  doi     = {10.5281/zenodo.25685996},
  year    = {2026},
  url     = {https://encodex.ai/zerolattice}
}
```
