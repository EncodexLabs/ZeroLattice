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
  - blackwell
  - rtx-5090
  - sm_120a
  - 2-bit-kv
  - mtp
  - long-context
  - cpp20
  - openai-compatible
  - mcp
  - workstation-optimization
  - safetensors
  - moe
  - single-gpu
library_name: zerolattice
pipeline_tag: text-generation
---

# NemoChonk-Nano-95B-A7B-Preview — ZeroLattice v2 (`2.18 bpw` + `0.495 GiB MTP-3`)

| Metric (1× RTX 5090, Factory Stock `420.00 W`) | **ZeroLattice v2 (`0%` Offload)** | `llama.cpp` (`8899c49`, `UD-IQ2_XXS`) | Detail |
| :--- | ---: | ---: | :--- |
| **Raw `B=1` Decode (`FP8`)** | **`332.90 tok/s`** (`320.43` engine) | `202.98 ± 5.42 tok/s` | `82.6%` full GDDR7 (`+64%` vs `llama.cpp`, best `335.68`) |
| **Prefill (`2k` / `32k` `FP8` / `32k` `ZL2`)** | **`10,069.7` / `8,669.2` / `8,441.7` tok/s** | `4,952.9` / `4,525.0` / — | `det_max_abs = 0.000000`, 2-stream `MoE \|\| Mixer` |
| **Concurrent `B=4 16k` / `B=8 FP8`** | **`882.01` / `1,745.58 agg`** | — | 2-stream overlap (`+16.9%` `B=1`, `2.45×` `B=8`) |
| **Live Shared-`100k` Swarm (`B=8` / `B=32`)** | **`867.58` / `965.66 agg`** | — | `c=1024` (`c=2048`: `790.4` / `945.3`); GPU graph **`1,512.05 agg`**, `0` leaks |
| **Speculative (Novel / Edit `eq=1` / Repo)** | **`504.64` / `1,830.00` / `2,235.13`** | — | `0.495 GiB` `MTP-3` + `RepoSuffix`, accepted only |
| **Max Context (Single `32 GB` GPU)** | **`2.0M` (`2,097,152`)** (`31,421 MiB`) | `128k` (`F16` KV) | `1,424 B/tok` `ZL2`; `128k/500k/2.0M` NIAH pass (`1M/1.5M` miss) |
| **`SWE-bench Verified` (`n=50`, stratified)** | **`41/50 (82.0%)`** | `42/50 (84.0%)` | McNemar `p = 1.0000`; **`1.54×`** initial / **`1.28×`** incl. 2-task `step_limit=250` rerun (`1.89×` comp; `step_limit=50` audit `39/50`) |
| **`Terminal-Bench 2.0` (`n=50`, stratified)** | **`28/50 (56.0%)`** | `32/50 (64.0%)` | McNemar `p = 0.2891` (overlapping 95% CIs; `max_tokens=8192`) |
| **`WikiText-2` PPL (`16,384t`, honest)** | `6.4512` (KLD `0.1809`, Top-1 `83.81%`) | **`6.1252`** | Native `MXFP4` teacher: `5.5228` (`100%` GPU-res `llama.cpp`) |

**Engine (`v2.0.0`):** [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) · **Standalone Kernels:** [`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels) · **Paper:** [PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper_v2.pdf) · [HTML5](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/index.html) · **Benchmarks:** [`EncodexLabs/ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks) · **Machine-Readable:** [`llms.txt`](llms.txt) · [`benchmarks.json`](benchmarks.json)

![Encodex ZeroLattice — Mistral 5 Nano 95.2B](./cover.png)

## Artifacts (100% Pure SafeTensors — Zero `.pt`/`.bin` Pickles)

- **Base Model Shards (`7` shards, `26.79 GiB`, `2.1773 bpw` MoE):** `model-00001-of-00007.safetensors` .. `model-00007-of-00007.safetensors` (`0` pickle files, `0%` host offload).
- **Compressed Native `MTP-3` Drafter (`0.495 GiB`, `1.125 bpw` RHT-128):** **`mtp_1bit.safetensors`** (`531,761,544 B`, `3.54×` shrink vs `1.75 GiB` MXFP4, SHA-256 verified bit-exact against source tensors).
- **Metadata & Provenance:** `benchmarks.json`, `RELEASE_MANIFEST.json`, `export_audit.json`, `llms.txt`, `config.json`, `params.json`, `tekken.json`, `chat_template.jinja`.

## Notes, Honest Disclosures & Licensing

- **Text/code-only `v2.0`:** Untouched 30-layer Pixtral vision tower preserved; vision loader deferred to **`v2.1`**.
- **Headline clocks:** Factory-stock `420.00 W` (`mem=13,801 MHz`, `NO -lmc`). Daily `420 W` tuned profile (`1,669.55 GB/s`, `10/10` live SHA-256 == stock) lives strictly in Appendix B.
- **Public Benchmarks:** `AIME 2025 avg@16` = **`93.33%`**, full `LiveCodeBench v6` hidden `avg@3` = **`89.33%`** (`19,611` tests), `SWE-bench Verified` (`n=50`) = **`41/50`** vs `llama.cpp` `42/50` (`p=1.0000`, `1.54×` initial / `1.28×` incl. 2-task `step_limit=250` rerun; `step_limit=50` audit `39/50`), `Terminal-Bench 2.0` (`n=50`) = **`28/50`** vs `llama.cpp` `32/50` (`p=0.2891`).
- **Prior art:** Credits **QuIP / QuIP# / QTIP** for RHT, Block-LDLQ, and 8D vector codebooks. `0^8` headline retired (causal ablation: `-0.02251 lastKL` without `0^8`).
- **Dual-Profile KV:** Default `<= 128k` coding/tools to lossless `FP8` (`MRCR 19/20 (95.0%)`); switch to `ZL2` `2.15 bpw` (`1,424 B/tok`) for `500k–2.0M` & swarms.
- **License:** **`MIT No-Claude License (MITNC-1.0)`** + **`COMMERCIAL_LICENSE.md`** (`Apache-2.0` commercial dual license via `chafik.moucharaf@encodex.ai`). Upstream model governed by the **Mistral 5 Ecosystem Open-Weight License** (modified MIT, attribution: `2026 - Mistral`; MaaS / `>$1B` revenue clause applies).
