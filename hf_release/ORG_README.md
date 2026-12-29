# EncodexLabs — Organization README (Hugging Face)

> **ZeroLattice v2:** Full-stack single-GPU inference for **95.2B hybrid MoE** models (`NemoChonk-Nano-95B-A7B-Preview`) at **2.0M context** inside **1× consumer RTX 5090 (32 GB GDDR7, 420.00 W stock, 0% host offload)**.

| Artifact | Type | What It Contains | License |
| :--- | :--- | :--- | :--- |
| **[`NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** | Model | 7 pure `.safetensors` shards (`26.79 GiB`, `2.1773 bpw`, `0` pickles) + **`0.495 GiB` `mtp_1bit.safetensors`** (`1.125 bpw` RHT-128 `MTP-3`) + `benchmarks.json` + `RELEASE_MANIFEST.json` + `llms.txt` | `MITNC-1.0` (`Apache-2.0` commercial dual) + Mistral notice |
| **[`ZeroLattice-Benchmarks`](https://huggingface.co/datasets/EncodexLabs/ZeroLattice-Benchmarks)** | Dataset | Canonical `benchmarks.json` (incl. `SWE-bench Verified` & `Terminal-Bench 2.0` IDs/seeds), `RELEASE_MANIFEST.json`, raw JSONLs, KLD stats, `nvidia-smi` telemetry, `llms.txt` | Plain `Apache-2.0` |
| **[`Qwen3-30B-A3B-Instruct-2507-ZeroLattice`](https://huggingface.co/EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice)** | Model | Cross-architecture recipes & verified proof for dense-attention MoE (`lastKL 0.1751`/`0.1794`, Top-1 `90.6%`/`87.5%`) | `MITNC-1.0` (`Apache-2.0` commercial dual) |
| **[`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** | GitHub (`v2.0.0`) | Zero-PyTorch `sm_120a` C++20 engine, OpenAI/Responses/MCP gateway, 6-monograph `docs/` (incl. Linux workstation playbook), `reproduce/`, paper PDF + HTML5 + arXiv bundle | Split (`MITNC-1.0` / `Apache-2.0` / `CC-BY-4.0`) |
| **[`EncodexLabs/zerolattice_test_kernels`](https://github.com/EncodexLabs/zerolattice_test_kernels)** | GitHub (`v2.0.0`) | Standalone Blackwell `sm_120a` CUDA/PTX kernel test (`0.28 s --synthetic`), negative controls & `nsys`/`ncu` roofline suite | `MITNC-1.0` kernels · `Apache-2.0` `tests/` & `bench/` |

## Notes & Scope
- **Text/code-only `v2.0`:** Vision loader is deferred to `v2.1` (untouched 30-layer Pixtral tower preserved).
- **Headline benchmarks:** Factory-stock `420.00 W` clocks (`mem=13,801 MHz`). Daily `420 W` tuned profile is isolated strictly in Appendix B.
- **Prior art:** Credits **QuIP / QuIP# / QTIP** for RHT, Block-LDLQ, and 8D vector codebooks. `0^8` headline retired transparently.
- **Commercial licensing:** `Apache-2.0` / bespoke commercial license available via `chafik.moucharaf@encodex.ai`.
