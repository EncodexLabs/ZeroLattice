# How We Built ZeroLattice — The `M01 → M09` Engineering Story

> **30-Second Summary**
> - **What this log covers:** The chronological `M01 → M09` engineering build that turned `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `6.7B` active) from a Windows Python/Triton prototype into a standalone zero-PyTorch C++20 `sm_120a` inference engine on one `32 GB` RTX 5090.
> - **Quantization & VRAM budget:** Mixed-precision **QuIP#/QTIP** 8D lattice quantization (`2.18 bpw` / `2.1773 bpw` exact, `gaussvq8z_256`) shrinks the `58.10 GB` native `MXFP4` model to `26.79 GiB` pure `.safetensors` (`0` pickles) and **`27.44 GiB` packed VRAM** (`0%` CPU weight offload, `~4.5 GiB` KV headroom).
> - **Headline speed & quality (stock `420.00 W`):** Reached **`332.90 tok/s`** raw `B=1` decode (`1.64×` vs `llama.cpp`), **`10,069.7 tok/s`** `2k` prefill, **`1,830.00 tok/s`** bit-exact code edits, and a **`10/10` 25-minute chaotic soak** (`3,382` requests, `0` errors, `0` leaks).
> - **Dual-Profile KV (`FP8` vs `ZL2`):** Defaults to lossless **`FP8` KV (`5,280 B/tok`, `<= 128k`)** for daily coding/retrieval and switches to opt-in **`ZL2` rotated sparse KV (`1,424 B/tok`, `3.71×` smaller)** for `500k–2.0M` residency (`31,421 MiB` peak) and shared-`100k` swarms.

This is the chronological, numbers-first engineering log of turning a single consumer **NVIDIA GeForce RTX 5090 (`32 GB` GDDR7, `420 W` longevity cap) + Ryzen 9 5950X (`16C/32T`) + `64 GB` DDR4 (`3000 MT/s`) + CPU-direct NVMe (`M.2_1`)** into a zero-PyTorch `95.2B` hybrid-MoE inference appliance serving **`2.0M` context** at `$0/token`.

---

## Starting Point — Quantized Pure-VRAM Baseline (`2.1773 bpw`, `26.79 GiB`)

Starting from native `MXFP4` `NemoChonk-Nano-95B-A7B-Preview` (`58.10 GB`, 32 Gated DeltaProduct + 8 DeepSeek Sparse Attention NoPE layers, 512 shortcut-latent MoE experts, `ClampedReLU²(16.0)`):
- Building directly on **QuIP / QuIP# / QTIP** (Randomized Hadamard Transforms, Block-LDLQ, and 8D vector codebooks), we built `gaussvq8z_256` (`2 KB` L1/SMEM-resident 8D vector codebook), `w1`-only Block-LDLQ with `w2` 3-gain RTN (fixing Trap #31 pooled-Hessian poisoning, `G002`), Hot-VIP `MXFP4` pinning + `B14` full precision, shrinking MoE to `2.1773 bpw` (`26.79 GiB` pure `.safetensors`, `< 0.45 GPU-hour` quantization cost). Our earlier `0^8` exact-zero headline is retired after isolated causal ablation showed replacing `0^8 → 1^8` improved `lastKL` (`-0.02251`) and Top-1 (`+3.13 pp`).
- Early Windows WDDM Python/Triton execution hit a `2 s` TDR cap, only `520 MiB` free headroom, `29–37%` GDDR7 utilization, single-session `128k` context, and stripped `MTP-3` drafting.

---

## The 9 Engineering Milestones (`M01 → M09`)

### `M01` — Native Linux Paged Multi-Session Engine (`4,094–4,132 tok/s` pp, `133.1–133.8 tok/s` `B=1`)
- Migrated from Windows WDDM to headless **Ubuntu `26.04.1 LTS`** (`nvidia-open 620.70.10`, `CUDA 13.5`, `420.00 W` cap). Immediately reclaimed `+1.43 GiB` VRAM and unlocked RowWise FP8 `_scaled_mm`.
- Built `64`-token paged DSA pool with serialized DDR4 GDP snapshots (`max_concurrent_host_swaps=1`) and `B ∈ {1, 2, 4, 8}` CUDA Graphs (`377.79 agg` at `B=8`).
- *Key lesson:* Cold-start P2 GPU clocks swung `B=1` `-10%` until warmed `>= 64` steps; naive Triton 48-iter WY GDP spilled `7.9×` slower than `gdp_recurrent_triton` (`G019`).

### `M02` — Production Gateway (`systemd`, `/v1/responses`, Tekken v15 Tools, MCP 2.x)
- Built OpenAI `/v1/chat/completions` + `/v1/responses` (Codex CLI) + exact Tekken v15 `[TOOL_CALLS]/[ARGS]` streaming directly off integer token IDs (`< 1000` intercepted, zero tag leaks).
- Verified `22 s` boot (later **`3.03–5.3 s`** in C++20), `77.26 ms` cached HTTP TTFT, `14/14` live HTTP/SSE/tool/cancel gates, zero page leaks.

### `M03` — ZeroLattice `2.125 / 2.225 bpw` Rotated Sparse KV (`1,424 B/tok`, `1.5M` NIAH, `3×500k`)
- Built `C1_VQ2_All` (`RHT-128` + `gaussvq8z_256` + FP16 RMS/128) + FP16 signed `[k_min, k_max]` coarse box (`P_coarse=512`) + 4-page HotFP8Window: **`5,280 → 1,424 B/tok` (`3.71×` shrink, `1.391 GiB @ 1M`)**.
- Verified `3 × 500k` distinct live sessions (`150.36 agg`, `0` evictions), `32 × 950k` shared swarm (`32/32` needles, `1.69 GiB`), `1.0M` (`3,084.4 tok/s` pp) and `1.5M` (`3,009.1 tok/s` pp) NIAH PASS.
- *Key lesson:* Always assert `rel_err` alongside cosine similarity (caught a `42×` `lut_sc` scale bug); `2.0M` awaited C++20 VRAM reclaim.

### `M04` — Bare-Metal `sm_120a` CUDA C++/PTX (`231.9–234.2 tok/s` `B=1`, `556.5 agg` `B=8`)
- Replaced Triton overhead with 28 `sm_120a` CUDA C++/PTX ops (strictly zero `tcgen05`/`TMEM`, zero `--use_fast_math`): Sylvester FWHT-128, deterministic gather-reduce `W2` (`cold_32k_det = 0.0`), `0.206 ms` 1M 8L indexer.
- *Key lesson:* Measured `3,882.9 MB/tok` active traffic (`87.7%` non-MoE); scalar CUDA VQ8Z lost to tuned Triton until M06's `mma.m16n8k16` + `16 KB` pre-signed `bf16x2` SMEM LUT (`G026`/`G036`).

### `M05` — Lossless 2-Stage Cauchy-Schwarz `lm_head` Shortlist (`261.1 tok/s` `B=1`, `606.9 agg` `B=8`)
- Attacked the `806.4 MB` `lm_head` bottleneck with **`NVFP4_g16` Stage-1 (`453.5 MB`) + conservative FP16 row error norm**: `0.259 ms` (`1.83×` faster than FP8 `0.475 ms`), **`KL = 3.25e-12` FP64** (`16/16` `B=1`, `32/32` `B=2`).
- Repacked `dense_ffn` (`w1+w2`) + `shared_w1` into NVFP4 (`G2+G1a`, `26.52 GiB` base); kept `shared_w2` in FP8 (`G031`). Pinned 1 active `24 MiB` SSM slot in 96 MiB L2 with `use_stream_l2=true` (`G027`).

### `M06` — `0.495 GiB` `1.125 bpw` `MTP-3` + Suffix Tree + Exact `0.0` GDP Rollback
- Compressed Mistral 5 Nano's native `1.75 GiB` `MXFP4` `MTP depth=3` drafter **`3.54×`** down to **`0.4952 GiB` (`531,755,520 B` raw tensors / `531,761,544 B` pure `mtp_1bit.safetensors`, `1.125 bpw` RHT-128)** with matching acceptance.
- Added 2-stream `MoE || (Mixer + Shared)` overlap (isolated all-else-fixed control: **`+15.2%` `B=1` / `+18.0%` `B=8`**, `max_abs=0.0`) + `mma.m16n8k16` + `16 KB` pre-signed `bf16x2` SMEM LUT + 4-warp `Split-K=4` W2 (cumulative `2.68×` bundled `B=8` jump `607 → 1,628`) → **`306.31 tok/s` `B=1`, `867.94 agg` `B=4`, `1,628.18 agg` `B=8`**, `1,637.8–1,690.8` code edits (`eq=True`), and non-mutating tree buffers with exact `0.0` GDP rollback.

### `M07` — Standalone Zero-PyTorch C++20 Runtime (`zerolattice_cpp/`, `2.0M` NIAH!)
- Eliminated Python & PyTorch completely (`LDD_TORCH=0`, **`421–422 MiB` RAM RSS**, **`3.03–3.5 s` boot**, `+1.3 GiB` VRAM reclaimed).
- Rewrote prefill from scratch (`2D work-queue cp.async` double-buffered MoE `13.0×`, zero-SMEM dual-row GDP `2.45×`, `mma.m16n8k16` DSA MQA, deterministic warp prefix-sum `fast_topk` `det=0.0`, `cublasLt` `SCALAR_32F` workaround `G045`) → **`9,910.0 tok/s` `T=2048`**, **`8,568.7` FP8 / `8,342.6` ZL2 `32k` prefill**.
- Unlocked **`2.0M` (`2,097,152`) ZL2 NIAH PASS** (`31,163 MiB` pre-hotfix / **`31,421 MiB`** post-hotfix `53a841b`, `ssm_rms=0.0539`, `HYPER-2M-ZL2-9042`) and partitioned `chunk=1024` **`3×500k` distinct @ `30,509 MiB`** (`3/3`). Hostile review caught 9 async C++ bugs (unnormalized stochastic rejection, pageable H2D UAF, `inflight_ids` races) — all fixed (`PASS 0 BLOCK 0 WARN`, `28/28` gates).

### `M08` — Production Cutover, Dual-Profile (`G049`) & 25-Minute Chaotic Soak
- Discovered via apples-to-apples quality audit that `2.15 bpw` `ZL2` passed `chunk=1024` `1.0M` NIAH (`OMEGA-M08-1M-6429`, `29,743 MiB`) & `MATH-500 L5` (`52/54`) but dropped verbatim `MRCR` (`15/20` vs `FP8` `18/20`) and `LCB` (`63/80` vs `FP8` `66/80` s1, `62/80` s2; 2-seed avg `80.0%`). Locked **`Dual-Profile` (`G049`)**: lossless `FP8` default for `<= 128k` coding/tools, 1-line switch to `ZL2` for `500k–2.0M` & swarms.
- Completed a **25-minute (`1,504.59 s`) chaotic soak**: **`10/10` hard gates**, `3,382` requests, `0` errors, `394` cancels, `197/197` tool round-trips, `585/588` (`99.5%`) `8k` cache hits, `0` leaked pages, **`0.0 MiB` steady VRAM drift**, peak `65.42 °C`.

### `M09` — Roofline Polish, Whole-Machine Co-Processor (`W1–W10`), `420 W` Daily Profile & Freeze
- **Group 0 (Stock `420 W` Roofline & Scheduler):** `fast_tail_` co-batched queue lifted live `B=8` shared-`100k` **`478.8 → 867.58 agg` (`+81.2%`)** at `c=1024` (`B=16`: `943.11`, `B=32`: `965.66`; default `c=2048`: `790.42 / 918.40 / 945.25`; GPU graph: **`1,512.05–1,519.33 agg`**); fine-grained `PAGE_CAP_BUCKETS` lifted `B=4 16k` **`799.56 → 882.01 agg`**; `384`-thr norms lifted `B=1` **`314.97 → 332.90 tok/s`** (best `335.68`; **`73.6%` SL-adj** of `1,564.9 GB/s` ceiling, `76.3%` copy, `64.3%` nominal `1,792.0 GB/s`, `82.6%` full-byte equiv.); `chunk=2048` lifted `32k` prefill to **`8,425.6 FP8 / 8,223.4 ZL2`** (post-hotfix `53a841b` pure kernel **`8,669.2 / 8,441.7`** & **`10,069.7`** `T=2048`); opt-in 2-stage `dspark` lifted hard C++ `novel1` **`313.51 → 350.74`** (`+11.9%`, `G054`).
- **Pre-Release Forensic Hotfix (`53a841b`) & `v1.0.0` NIAH Reconciliation:** Caught and fixed a `zl_prefill.cu` ZL2 indexer scale mismatch past position `2,048` (passing unscaled `ws.dsa_wi_raw` to match unscaled rotated `ws.dsa_qi_rot`, verified via new `dsa_zl2_prefill_2560_idx` parity test). Post-hotfix `chunk=2048` stock `420 W` NIAH passes verbatim at `128k` (`29,893 MiB`), `500k` (`30,417 MiB`), and **`2.0M`** (`HYPER-2M-ZL2-9042`, `31,421 MiB`, `ssm_rms=0.0539`) while missing single-needle recall at `1.0M` and `1.5M` (unpartitioned `3×500k` passes `1/3` at `31,565 MiB`, all finite `ssm_rms`, `0` leaked pages) — illustrating `2.15 bpw` single-needle sensitivity at `1M+` compared with earlier `chunk=1024` verification (`1.0M` `OMEGA-M08-1M-6429` PASS, partitioned `3×500k` `3/3`).
- **Group 1 (`HugeTLB` + `CCD0`/`CCD1` Cage):** `28 GiB` `HugeTLB` `2 MiB` pool surged DDR4 swap **`5.79 → 19.72 GB/s` (`3.41×`) FP8** & **`5.25 → 14.67 GB/s` (`2.79×`) ZL2** (`max_abs=0.0`); `6G tmpfs` + `2G /dev/shm` + `8G zstd zram` + `OOMScoreAdjust=-900` + `solo` Zero-Truncation Loop-Breaker.
- **Group 2 (`W1–W10` Co-Processor Stack, `0.0 MiB` VRAM for `W8–W10`):** `W1` `99.41%` 3-Zone diff hit (`25.1×`); `W2` `114.28 ms` cold `500k` `io_uring O_DIRECT` NVMe reload (`6.49 GB/s`); `W3` `RepoSuffixStore` `2,235.13 tok/s` seeded exact-continuation verifier replay ceiling (`test_w3_w4.cpp`, `eq=1`); `W4` `567.04 tok/s` JSON Jump-Forward (`3.29×`, `llguidance 20.92 µs` median); `W5` `0.155 ms` `1M` `XXH3_128`; `W6` `12.2–15.9 ms` `bwrap` OverlayFS sandboxes; `W7` `0.12 ms` read-only tool prefetch; `W8` `0.0827 ms` ONNX INT8 `reduce_range=True` router; `W9` `7.33 ms` incremental repo brain + 4-branch search; `W10` `33.80 tok/s` `nice -n 19` CPU librarian.
- **Group 3 (Daily Efficiency Profile, Appendix B only) & 1-Year Freeze:** UUID-keyed `420 W` `+250/+1600 MHz` (`15,401 MHz`, `1,669.55 GB/s`, `ratio=0.9904`, `10/10` live SHA-256 == stock, `0` Xids) + paired `63`-package `apt-mark hold` freeze (`77/77` pytest).

---

## License

Documentation in `docs/` is released under **CC-BY-4.0** (`PAPER_LICENSE`).
