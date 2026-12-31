# ZeroLattice — End-to-End Architecture Walkthrough

> **30-Second Summary**
> - **What this doc covers:** Every stage of the inference stack from `2.18 bpw` (`2.1773 bpw` exact) `.safetensors` → `.zlbin` packing to 2-stream `sm_120a` CUDA graphs, 3-tier memory, speculative verification, and the OpenAI/Responses/MCP gateway.
> - **Exact VRAM slab (`27.44 GiB` total, `0%` CPU offload):** `26.52 GiB` packed base weights + `0.422 GiB` `NVFP4_g16` Cauchy-Schwarz `lm_head` shortlist (`0.259 ms`, `KL_FP64 = 3.25e-12`) + `0.495 GiB` `1.125 bpw` RHT-128 `MTP-3` drafter fit in one 256B-aligned GDDR7 slab (`422.02 MiB` host RSS, `~3.5 s` boot).
> - **2-stream execution & exact rollback:** Overlapping `MoE || (Mixer + Shared)` inside CUDA graphs yields isolated `+15.2%` (`B=1`) and `+18.0%` (`B=8`) speedups (`max_abs = 0.0`), paired with non-mutating 3-Householder GDP speculative rollback (`23–112 µs` replay, `slot0_mutation = 0.0`).
> - **Dual-Profile KV & 3-tier storage:** Default lossless **`FP8` KV (`5,280 B/tok`, `<= 128k`)** preserves verbatim coding/tool accuracy; opt-in **`ZL2` KV (`1,424 B/tok`, `3.71×` smaller)** scales to `2.0M` residency (`31,421 MiB`), backed by `28 GiB HugeTLB` (`19.72 GB/s`) and `io_uring O_DIRECT` NVMe (`114.28 ms` cold `500k` reload).

From raw open-weight `.safetensors` packing down to `sm_120a` CUDA graphs, 3-tier `VRAM → HugeTLB → io_uring NVMe` memory, `MTP-3` speculative verification, `W1–W10` CPU co-processors, and OpenAI / Responses / MCP streaming.

```text
                       ┌──────────────────────────────────────────────────────────┐
   Clients (OpenAI /   │  engine_v3/server/app.py  (zero-PyTorch FastAPI gateway) │
   Codex / Cline / MCP)│  /v1/chat/completions  ·  /v1/responses  ·  /health      │
                       └───────────────────────┬──────────────────────────────────┘
                                               │ Tekken v15 int token IDs / SSE
                       ┌───────────────────────▼──────────────────────────────────┐
                       │   zerolattice_server (C++20, ~422 MiB RSS, ~3.5 s boot)  │
                       │   Scheduler (fast_tail_ co-batch, Dual-Profile FP8/ZL2)  │
                       │   PrefixCache (XXH3_128 + BLAKE3 + generation_ epochs)   │
                       └──────┬────────────────────────┬──────────────────┬───────┘
                              │                        │                  │
        ┌─────────────────────▼───────┐  ┌─────────────▼──────┐  ┌────────▼────────┐
        │   GPU: RTX 5090 (sm_120a)   │  │ Speculative Stack  │  │ Tier-2 / Tier-3 │
        │  2-Stream CUDA Graph Engine │  │  • 0.495 GiB MTP-3 │  │ • 28 GiB HugeTLB│
        │  • Stream 0: GDP/DSA+Shared │  │  • RepoSuffix/SAM  │  │   (19.7 GB/s)   │
        │  • Stream 1: MoE VQ8Z/MXFP4 │  │  • Opt-in DSpark   │  │ • io_uring      │
        │  • Lossless lm_head SL      │  │  • 0.0 GDP Rollback│  │   O_DIRECT 10GB │
        │  • FP8 (128k) / ZL2 (2.0M)  │  │  • W4 Bitmask JF   │  │   NVMe slabs    │
        └─────────────────────────────┘  └────────────────────┘  └─────────────────┘
                       ┌──────────────────────────────────────────────────────────┐
                       │   CCD1 Sidecars (sandbox.slice, 0.0 MiB GPU VRAM)        │
                       │   W6 bwrap OverlayFS · W7 Prefetch · W8 ONNX Effort      │
                       │   W9 Hybrid Repo Brain · W10 CPU llama.cpp Librarian     │
                       └──────────────────────────────────────────────────────────┘
```

---

## Stage 1 — Weight Packing & `.zlbin` Layout

1. **Quantization Recipe (`U4_plus8vip16` + `G2+G1a`):**
   - `12` MoE layers: `gaussvq8z_256` (`2 KB` L1/SMEM-resident 8D codebook, `w1` Block-LDLQ, `w2` 3-gain RTN avoiding Trap #31 `G002`).
   - `15` MoE layers: `gaussvq8z_256` + Hot-VIP `MXFP4` experts.
   - `1` MoE layer (`B14`): full `MXFP4`.
   - `dense_ffn` (`w1+w2`) & `shared_w1`: `NVFP4`; `shared_w2`: kept `FP8` (`G031`); routers, norms, GDP decays/conv/gates, DSA indexers: `BF16`/`FP32`.
   - **Total on-disk weights:** `26.52 GiB` base (`G2+G1a`; `26.79 GiB` original `v2` safetensors export) + `0.422 GiB` `lm_head` `NVFP4_g16` shortlist + `0.495 GiB` `1.125 bpw` RHT-128 `MTP-3` (`27.437 GiB` combined inside `zerolattice_m5.zlbin`, **`0%` host weight offload**).
2. **Single-Slab GPU Allocation (`CudaSlab`):** `zlbin_loader.cpp` streams all `1,704` tensors directly into one 256-byte-aligned device allocation (`assert_zero_offload()` checks every device pointer).

## Stage 2 — 2-Stream `sm_120a` Execution & CUDA Graphs

- **Stream 0 (`s_main`):** `32` IEEE-exact FP32 Gated DeltaProduct layers + `8` NoPE DeepSeek Sparse Attention layers + shared experts.
- **Stream 1 (`s_moe`):** `28` routed MoE layers (`B=1`: scalar 40-reg W1 + bank-free `s_h[64][33]` W2; `K>=2`: `mma.m16n8k16` + `16 KB` pre-signed `bf16x2` SMEM LUT + 4-warp `Split-K=4` W2).
- **Speedup:** Isolated all-else-fixed 2-stream vs. 1-stream (`v2_zl_stock_improve.json`): **`+15.2%` `B=1` (`278.06 → 320.43`)**, **`+18.0%` `B=8` (`1,479.04 → 1,745.58`)**, `max_abs = 0.000000` (bundled `2.68×` cumulative `B=8` jump combines Tensor Core `mma.m16n8k16` + 16 KB pre-signed `bf16x2` SMEM LUT + 2-stream). `PDL` (`griddepcontrol`) is kept OFF (`-1.45%`, `G048`).
- **Norm Fusion:** `384`-thr register-resident `wide_read_norm` / `wide_read_norm_pair` (`-28` launches/step) + `192`-thr `float4` `moe_reduce_norm_b1`.
- **Lossless `lm_head` Shortlist:** `NVFP4_g16` Stage-1 + conservative FP16 row error norm guarantees zero greedy / `min_p` divergence (`KL = 3.25e-12` FP64). Dispatched for `B <= 8`, FP8 fallback otherwise.

## Stage 3 — Dual-Profile Paged Memory (`FP8 ↔ ZL2`) & 3-Tier Hierarchy

- **`FP8` Default (`<= 128k`, `5,280 B/tok`):** Lossless daily coding, tool calling, and verbatim recall (`G049`).
- **`ZL2` Ultra-Long (`500k–2.0M` & Swarms, `1,424 B/tok`, `2.125` payload / `2.225` amortized bpw, `3.71×` smaller):** `RHT-128` + `gaussvq8z_256` + FP16 signed `[k_min, k_max]` coarse box (`P_coarse=512`, `1.56%` at 2M) + 4-page HotFP8Window. Fits **`2.0M` (`2,097,152`)** or **`3×500k` distinct** inside `32 GB` VRAM.
- **Tier-2 (`HugeTLB` `2 MiB` Pinned DDR4):** `mmap(MAP_HUGETLB)` → `cudaHostRegister(<=1 GiB)` → `IORING_REGISTER_BUFFERS(<=1 GiB)` (`19.72 GB/s` FP8 / `14.67 GB/s` ZL2 swaps, `max_abs=0.0`).
- **Tier-3 (`io_uring` `O_DIRECT` + `LMDB`):** Pre-allocated fixed `10 GiB` slabs on CPU-direct `M.2_1`, raw uncompressed (never `LZ4`/`Zstd` on entropy-saturated 2-bit KV!), keyed by `BLAKE3(weights || quant || kv_codec || tok || parent || tokens)`. Cold `500k` reload: **`114.28 ms` (`6.49 GB/s`)**.

## Stage 4 — Speculative Decoding & Exact Recurrent Rollback

- **Drafters:** `0.495 GiB` `1.125 bpw` RHT-128 native `MTP-3` (`3.54×` shrink) + `RepoSuffixStore` (`12.39 B/tok`, `0.02 µs` lookup) + `HotSAM` (`0.28 µs` lookup).
- **Modes:** `hybrid_k4` default; opt-in 2-stage `dspark` (`SKIP=0.35, K4=0.60, K8=0.90`, `G054`); opt-in `hybrid_graft` (`G055`).
- **Non-Mutating GDP Rollback:** Candidate branches run into `tree_conv`/`tree_ssm` scratch buffers (`slot0_mutation = 0.0`). Accepted prefix replays deterministically in `23–112 µs`.
- **Grammar Jump-Forward (`W4`):** Zero-tax vocabulary bitmask (`0.40 µs` CPU, `1.86 µs` GPU) + Python `llguidance` Tekken V15 (`20.92 µs` median) for strict full-CFG typing. *(Caveat: C++20 `JsonGrammarGuide` enforces syntax + ordered required keys only.)*

## Stage 5 — Scheduler, Serving & `CCD1` Co-Processors

- **Scheduler:** `fast_tail_` co-batched queue admits ready cached-prefix hits without stalling on `decode_steps_per_chunk`; fine-grained `PAGE_CAP_BUCKETS` prevents wasted attention scans; `solo` profile enforces Zero-Truncation Loop-Breaker & grace budgets.
- **Gateway (`engine_v3/server/app.py`):** Zero-PyTorch FastAPI proxy implementing `/v1/chat/completions`, `/v1/responses`, native Tekken v15 `[TOOL_CALLS]/[ARGS]` integer-token state machine, Bearer auth, coalesced SSE, and MCP 2.x server.
- **`CCD1` Isolation (`sandbox.slice`):** `W6` `bwrap` OverlayFS (`6G tmpfs`), `W7` read-only tool prefetcher, `W8` ONNX INT8 `reduce_range=True` effort router, `W9` hybrid repo brain (`BLAKE3` + `tree-sitter` + `Tantivy` + `FastEmbed` + `FlashRank`), `W10` `nice -n 19` CPU librarian (`0.0 MiB` GPU VRAM).

---

## License

- Architecture documentation (`docs/`): **CC-BY-4.0** (`PAPER_LICENSE`).
- Core engine (`zerolattice_cpp/`): **`MITNC-1.0`** + `COMMERCIAL_LICENSE.md` (`Apache-2.0` commercial dual license).
