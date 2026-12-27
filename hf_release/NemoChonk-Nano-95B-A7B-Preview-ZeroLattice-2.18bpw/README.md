---
license: other
license_name: mitnc-1.0
license_link: https://github.com/EncodexLabs/ZeroLattice/blob/main/LICENSE
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
tags:
  - nemochonk
  - mistral
  - mistral-5-nano
  - quantization
  - 2-bit
  - moe
  - rtx-5090
  - zerolattice
  - mxfp4
  - nvfp4
  - safetensors
  - blackwell
  - triton
  - 128k-context
  - single-gpu
library_name: zerolattice
pipeline_tag: text-generation
---

# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) — Encodex ZeroLattice 2.18 bpw (Pure SafeTensors)

**Paper:** `arxiv:26XX.XXXXX` *(placeholder until arXiv publication)* · **Zenodo DOI:** [10.5281/zenodo.25685996](https://doi.org/10.5281/zenodo.25685996) (concept: [10.5281/zenodo.25685994](https://doi.org/10.5281/zenodo.25685994)) · **Code:** [EncodexLabs/ZeroLattice](https://github.com/EncodexLabs/ZeroLattice) · **Dataset:** [EncodexLabs/ZeroLattice-Benchmarks](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · **Project:** [encodex.ai/zerolattice](https://encodex.ai/zerolattice)

![Encodex ZeroLattice — Mistral 5 Nano 95.2B (Half the Size, Zero Compromise)](./cover.png)

## TL;DR

- **Fits `95.2B` total / `6.7B` active parameters + full 128k context purely inside `1× RTX 5090` (`26.79 GiB`, `29,599 MiB` steady 128k decode, `0%` host offload).**
- **100% pure sharded `.safetensors` (`7` shards, `28,761,820,696 B`, `0` `.pt`/`.bin` pickle files).** Reload verified in `12.7s` with `zero_offload_ok: true` and `120.51 tok/s` decode (`119.68 tok/s` live text sanity).
- **Quantized in `< 0.45 GPU-hour` on one consumer RTX 5090** using `gaussvq8z_256` 2 KB LUT + `w1`-only Block-LDLQ + `w2` 3-gain RTN (Trap #31 fix) + surgical `FP8`/`MXFP4` (`B14` full + Top-16 VIPs) + log-space `H4`.

## 3-Command Quickstart

```bash
git clone https://github.com/EncodexLabs/ZeroLattice && cd ZeroLattice && pip install -e .
zerolattice doctor --clear-triton-cache
zerolattice serve --model EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw --host 0.0.0.0 --port 8000
```

Supports both `--model <id-or-dir>` and positional `<id-or-dir>`, OpenAI **SSE streaming** (`"stream": true`), and **multi-turn `messages`** (Open WebUI, Cline, Roo Code).

## SafeTensors Export Audit

| Field | Value |
| --- | --- |
| Shards | `7` (`model-00001-of-00007.safetensors` .. `model-00007-of-00007.safetensors`) |
| Total Size (on disk) | `28,761,820,696 B` (`28.7618 GB` / `26.7865 GiB`) |
| MoE Bitrate | `2.1773 bpw` (`U4_plus8vip16`) |
| Pickle Files | `0` (`[]`) |
| GPU Load Time | `12.7 s` (`cpu_tensors: 0`, `zero_offload_ok: true`) |
| Post-Reload Decode | `120.51 tok/s` (`28,741 / 32,607 MiB` NVSMI) |
| Export Parity | `EXACT (0 diffs)` |

## Benchmark Results (95% Wilson CIs)

| Benchmark | Protocol | ZeroLattice (Ours) | 95% Wilson CI | Notes / Rival `[Published]` |
| --- | --- | ---: | ---: | --- |
| `WikiText-2` KLD / Top-1 | Full 262,144 vocab vs. native MXFP4 (`16,384t`) | `0.1809` / `83.81%` | -- | Top-5 `97.81%`, PPL `6.45` vs. `5.52`; Unsloth Dynamic v3.1 `0.2286 / 81.84%` `[U]` |
| `AIME 2025` (`n=30`) | Official pass@1 (`24576/20480`) | **`96.7%`** (`29/30`) | `[83.3, 99.4]%` | `fc=3`; ISTA IQ2_XXS `93.3%` (`avg@16`) `[P]` |
| `GPQA Diamond` (`n=198`) | Official pass@1 (`16384/12288`) | **`88.4%`** (`175/198`) | `[83.2, 92.1]%` | `fc=28`; ISTA IQ2_XXS `88.9%` (`avg@3`) `[P]` |
| `MATH-500` (`n=200`) | Official Hendrycks/SymPy (`16384/12288`) | **`99.5%`** (`199/200`) | `[97.2, 99.9]%` | `fc=3`; raw naive regex `152/200 (76.0%)` |
| `LiveCodeBench v6` (`n=175`) | Official pass@1 **`public_test_cases`** (`20480/16384`) | **`93.1%`** (`163/175`) | `[88.4, 96.0]%` | `fc=51 (29.1%)`; ISTA IQ2_XXS `89.7%` hidden-test `avg@3` `[P]` |
| `HumanEval+` (`n=164`) | Official pass@1 (`effort=low`) | **`92.1%`** (`151/164`) | `[86.9, 95.3]%` | `fc=9 (5.5%)` |
| `BFCL v3` (`n=300`) | Greedy pass@1 (`effort=low`) | **`94.0%`** (`282/300`) | `[90.7, 96.2]%` | `fc=0`, `json_parse_fail=1 (0.33%)` |
| `OpenAI-MRCR` (`n=20`) | Greedy pass@1 (`effort=low`) | **`95.0%`** (`19/20`) | `[76.4, 99.1]%` | Max `58,830t`, `fc=75%` at `t_bud=256` |
| Fresh `NIAH` (`4k–128k`) | Greedy pass@1 (max `127,977t`) | **`15/15`** (`100%`) | `[79.6, 100.0]%` | `fc=0` |

## Limitations

- **Speed vs. C++ `llama.cpp` / `Strata`:** Local `llama.cpp 3eb48dc7e` (`UD-IQ2_XXS`) reaches `193.1 tok/s tg128 / 5,134 tok/s pp512` and fits `128k` with `432 MiB CPU_Mapped` + `158 MiB` host compute buffer; RAM-offloaded `Strata Compact` reports `242 / 3,840 tok/s`. ZeroLattice trades C++ speed for `0%` host offload and pure Python/Triton extensibility.
- **Prefill VRAM plateau:** `29,599 MiB` steady 128k decode vs. `30,701–30,743 MiB` chunked-prefill plateau (inside `30,945 MiB` WDDM usable / `32,607 MiB` physical).
- **Exact-zero ablation:** Replacing only slot 0 (`0^8 -> 1^8`) under identical geometry gave `ΔlastKL = -0.02251`; geometry/scaling vs. `e8_2b` drove the primary gain.
- **Text-only, 1× RTX 5090:** Pixtral vision tower and MTP-3 drafter are omitted.

## License

**MIT No-Claude License (`MITNC-1.0`)**. **`Apache-2.0` / commercial licensing** available on request via `chafik.moucharaf@encodex.ai`. Repro harness: `Apache-2.0`. Paper/figures: `CC-BY-4.0`.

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
