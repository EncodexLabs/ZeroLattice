# Commercial & Enterprise Licensing — Encodex ZeroLattice v2

The **Encodex ZeroLattice v2** core engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), Blackwell `sm_120a` CUDA/PTX kernels, and quantized weights are published under the **MIT No-Claude License (`MITNC-1.0`)** (see [`LICENSE`](LICENSE)).

Commercial and enterprise teams — including **NVIDIA**, **Mistral AI**, cloud providers, hardware vendors, and inference engine maintainers — may obtain an **`Apache-2.0`** or bespoke commercial license directly from Encodex:

- **Contact:** `chafik.moucharaf@encodex.ai`
- **Website:** `https://encodex.ai/zerolattice`
- **Authors:** Chafik Moucharaf, Ashish Gupta, Prayush Adhikari — Encodex Research

## Smart License Split

| Component | License | File |
| --- | --- | --- |
| Core Engine (`zerolattice_cpp/`, `engine_v3/`, `zerolattice/`), Kernels & Quantized Weights | `MIT No-Claude License (MITNC-1.0)` (`Apache-2.0` on request) | [`LICENSE`](LICENSE) |
| Evaluation, Bench & Reproduction Harness (`reproduce/`, `tests/`) | Plain `Apache-2.0` | [`reproduce/LICENSE`](reproduce/LICENSE) |
| Research Paper, Figures, Tables & Docs (`paper/`, `docs/`) | `CC-BY-4.0` | [`PAPER_LICENSE`](PAPER_LICENSE) |

## Upstream Open-Weight Model Attribution (Mistral 5 Nano)

Quantized checkpoints for **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** are derived from Mistral AI's upstream release under the **Mistral 5 Ecosystem Open-Weight License** (modified MIT license, attribution notice: `2026 - Mistral`). Downstream users operating a *Model as a Service* business or exceeding `$1B` USD aggregate annual revenue must comply with Section 2 of Mistral's upstream license (`https://mistral.ai/contact/`). Encodex's `MITNC-1.0` applies to Encodex's quantization format, recipes, engine code, and derivative packaging without altering upstream Mistral rights.
