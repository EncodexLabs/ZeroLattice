# Model Adaptation Guide — The Exact ~10% That Changes Per New Model

> **30-Second Summary**
> - **What this guide covers:** How to onboard a new sparse MoE, hybrid-SSM, or dense Transformer onto ZeroLattice by writing only a **~200–300 line (~10%) adapter** while reusing 85%–90% of the quantization, `sm_120a` C++20 runtime, 3-tier memory, and OpenAI/MCP chassis unchanged.
> - **Proven compression recipe (`2.18 bpw` / `27.44 GiB` VRAM):** Combine `RHT-128` + `gaussvq8z_256` + Zipf Hot-VIP pinning with a 15-second Trap #31 probe (`w2` Block-LDLQ vs 3-gain RTN), keeping routers, norms, recurrent gates, and sparse indexers in `BF16`/`FP32` and sensitive dense/attention pathways in `FP8`/`NVFP4`.
> - **Dual-Profile KV & speculative portability:** Reuse default lossless **`FP8` KV (`<= 128k`)** for verbatim accuracy and opt-in **`ZL2` rotated KV (`1,424 B/tok`)** for long-context residency/swarms, plus compressed native `MTP` (`~0.5–0.7 GiB`) or `RepoSuffixStore`/`HotSAM` with non-mutating recurrent rollback (`slot0_mutation = 0.0`).
> - **Half-day onboarding gate:** Scan headers, implement the 6 touchpoints, compute fresh Hessians (never reuse stale ones), and pass the parity wall (`WikiText-2` KLD, `AIME25`, `LCB v6`, `BFCL v3`, `NIAH`, `0%` weight offload).

Roughly **85%–90%** of ZeroLattice is a permanent, model-agnostic chassis. Onboarding a new sparse MoE, hybrid-SSM, or Transformer family requires editing only a **~10% model adapter** (~200–300 lines), leaving core `sm_120a` kernels, 3-tier memory, speculative verification, and the OpenAI/MCP gateway untouched.

---

## The 90% Permanent Chassis

- **Compression:** `RHT-128` rotation, `2 KB` L1/SMEM `gaussvq8z_256` codebook, `w1` Block-LDLQ / `w2` 3-gain RTN, 32-prompt fragility X-ray, Zipf Hot-VIP knapsack, log-space `H4` micro-healing.
- **Runtime (`zerolattice_cpp/`):** `sm_120a` CUDA/PTX kernels (zero `tcgen05`/`TMEM`, IEEE-exact FP32, no `PDL` `G048`), 2-stream overlap, lossless Cauchy-Schwarz `lm_head` shortlist, `RepoSuffixStore`/`HotSAM` + opt-in `dspark`, `PAGE_CAP_BUCKETS`, `fast_tail_` co-batching, Dual-Profile `FP8 ↔ ZL2` (`G049`), `HugeTLB` DDR4 swap, `io_uring O_DIRECT` NVMe slabs, Zero-Truncation Loop-Breaker, standalone `zerolattice_test_kernels`, and OpenAI `/v1/chat/completions` + `/v1/responses` + MCP gateway.

---

## The 6 Touchpoints (~10% Adapter)

1. **Layer Graph & Primitives (`zerolattice_cpp/include/zl_config.h` / `zerolattice/config_m5.py`):** Hybrid pattern (`GDP`/`Gated DeltaNet`/`Mamba` + `GQA`/`MLA`/`DSA`), MoE layout (standard vs shortcut latent), expert counts & `top-k`, gating (`softmax` vs `NORMALIZED_SIGMOID` + biases), off-GPU lookup tables (e.g., N-gram tables in Host RAM), vision tower (skip for text/code-only deployments).
2. **Activation & Trap #31 Probe (`15 s`):** Check `SwiGLU`, `GeGLU`, `ReLU²`, or `ClampedReLU²(cap)`. Test 1 MoE layer with `w2` Block-LDLQ vs `w2` 3-gain RTN — ultra-sparse squared activations poison pooled `w2` Hessians (`G002`). Auto-pick lower `lastKL`.
3. **Precision-Sensitive Control Tensors (Never Quantize to 2-Bit):**
   - Keep `BF16`/`FP32`: routers + biases, RMSNorms/LayerNorms, recurrent decay/beta/`conv1d`/`A_log`/`dt_bias`, sparse indexers, wide-residual gates.
   - Keep `FP8`/`NVFP4`: embeddings, `lm_head`, global attention/DSA projections, shared experts, dense FFNs (note `shared_w2` residual sensitivity, `G031`).
4. **Context State, Positional Encoding & Speculative Rollback:** Plug exact per-token bytes (`page_size=64`) into the paged pool. Keep recurrent snapshots in pinned DDR4 (`max_concurrent_host_swaps=1`) and enable **non-mutating tree scratch + commit replay** (`slot0_mutation = 0.0`). Check `RoPE`/`YaRN` vs `NoPE` (`NoPE` enabled `2.0M` `ZL2` NIAH!). Compress native `MTP` drafters to `1.06–1.56 bpw` (`~0.5–0.7 GiB`, 100% lossless under target verify); otherwise run `RepoSuffixStore`/`HotSAM` immediately.
5. **Tokenizer, Reasoning & Tool Wire Adapter:** Inspect the model's *actual* tokenizer library (never trust blog posts!) for `BOS`/`EOS`, thinking delimiters, reasoning-effort tags, and tool syntax (e.g., Tekken v15 `[TOOL_CALLS]<name>[ARGS]<json></s>[TOOL_RESULTS]...[/TOOL_RESULTS]`). Always include effort/mode tags in prefix hash keys!
6. **Compression Profile Decision:**

| Model Class | Recommended Strategy | Typical Footprint |
| :--- | :--- | :--- |
| `~70B–120B` Sparse MoE (e.g., Mistral 5 Nano) | Direct ZeroLattice `~2.18 bpw` + Hot-VIP knapsack | `~22–28 GiB` (1× 5090, `0%` offload) |
| `200B–600B` Giant MoE | Domain expert pruning (50–70%) + heal → ZeroLattice `1.5–1.8 bpw` | `~28–30 GiB` (1× 5090) |
| `~70B–120B` Dense (low Zipf skew) | Higher bit budget `~2.5–3.0 bpw` + `H4`/QAT healing | `~28–36 GiB` |
| `3B–9B` Edge / Phone | Distill + sub-2-bit VQ + ARM/LUT runtime | `~0.8–2.2 GB` |

---

## Half-Day Onboarding Checklist

1. Scan `.safetensors` headers + `config.json`/`params.json` (`VOCAB_SIZE`, `MAX_POS`, native format, `MTP` keys).
2. Add ~200–300 lines for the new architecture constants (`zerolattice_cpp/include/zl_config.h`, `zerolattice/config_*.py`, `engine_v3/server/protocol.py`) — touch **zero** core kernels.
3. Run 15 s Trap #31 probe + 32p fragility X-ray + Zipf `Gini` → pack (< 30 min on 1× RTX 5090).
4. Recompute **fresh** Hessians after any fine-tuning (never reuse stale Hessians!).
5. Pass parity wall: `WikiText-2` KLD, `AIME25`, `LCB v6`, `BFCL v3`, `NIAH 128k–2M`, `0%` weight offload, `0.0` recurrent rollback check.
6. Update service config — instant drop-in upgrade.

---

## License

Documentation in `docs/` is released under **CC-BY-4.0** (`PAPER_LICENSE`).
