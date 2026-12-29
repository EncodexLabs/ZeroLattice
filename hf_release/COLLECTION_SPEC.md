# Encodex ZeroLattice v2 — Hugging Face Organization Collection Spec

Collection pinned on **`https://huggingface.co/EncodexLabs`** for Release **`v2.0.0`**:

- **Collection Title:** `Encodex ZeroLattice v2 — 95B Hybrid MoE at 2M Context on One RTX 5090`
- **Namespace:** `EncodexLabs`
- **Items (3-piece Ecosystem Trifecta):**
  1. **Model:** `EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw` *(7 pure `.safetensors` shards + `0.495 GiB` `mtp_1bit.safetensors`, `0` pickle files)*
  2. **Model:** `EncodexLabs/Qwen3-30B-A3B-Instruct-2507-ZeroLattice` *(Cross-architecture dense-attention MoE recipes & proof)*
  3. **Dataset:** `EncodexLabs/ZeroLattice-Benchmarks` *(Canonical `benchmarks.json`, `RELEASE_MANIFEST.json`, `SWE-bench Verified` & `Terminal-Bench 2.0` task IDs/seeds, raw JSONLs, KLD stats, `nvidia-smi` telemetry)*
- **Paper Link:** Update the arXiv paper ID across README and all 3 cards once arXiv publishes so Hugging Face links all artifacts to `huggingface.co/papers/[ID]`.
- **Smart License Split:** Core engine/kernels/weights `MITNC-1.0` (`Apache-2.0` commercial dual license via `chafik.moucharaf@encodex.ai`) + Mistral 5 Ecosystem Open-Weight notice (`2026 - Mistral`) · Dataset/Eval `Apache-2.0` · Paper/Figures/Docs `CC-BY-4.0`.
