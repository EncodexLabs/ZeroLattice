# Roofline Forensics — Blackwell `sm_120a` `nsys` & `ncu` Methodology

> **30-Second Summary**
> - **What this forensics guide covers:** Exact bytes-per-token accounting, `nsys --cuda-graph-trace=node` + `ncu` profiling commands, and the live-vs-GPU gap audits that drove ZeroLattice's Blackwell `sm_120a` speedups.
> - **Why `2.18 bpw` MoE is not the `B=1` bottleneck:** Inside our `27.44 GiB` VRAM model (`0%` CPU offload), routed MoE weights account for only `12.3%` (`479.4 MB/tok`) of the `3,882.9 MB/tok` active decode traffic — `87.7%` is non-MoE (`GDP`, `shared`, `lm_head`, `dense`, `DSA`), which is why the lossless `NVFP4_g16` `lm_head` shortlist (`806.4 → 453.5 MB`) delivered such a large jump.
> - **Measured roofline utilization (stock `420.00 W`):** At **`332.90 tok/s`** (`B=1` default `FP8` KV), ZeroLattice sustains **`1,152.0 GB/s`** shortlist-adjusted analytical bandwidth (`73.6%` of `1,564.9 GB/s` streaming ceiling, `76.3%` of `1,510.54 GB/s` D2D copy, `64.3%` of `1,792.0 GB/s` nominal spec; `82.6%` unshortlisted equiv.).
> - **Biggest scheduler & kernel wins:** `fast_tail_` co-batching lifted live shared-`100k` `ZL2` swarms `+81.2%` (`478.8 → 867.58 agg`), fine `PAGE_CAP_BUCKETS` lifted `B=4 @ 16k` `+10.3%` (`882.01 agg`), and `384`-thr norms + `MQA_SPLIT_K=32` cut kernel latency up to `4.5×`.

How we located and eliminated the biggest hidden bottlenecks on a single **RTX 5090 (`170` SMs, `96 MiB` L2)** across all four GDDR7 bandwidth denominators: **`1,792.0 GB/s` nominal spec (`28 Gbps × 512 b`)**, **`1,766.5 GB/s` stock-P1 theoretical (`13,801 MHz`)**, **`1,564.9 GB/s` measured streaming ceiling**, and **`1,510.54 GB/s` measured D2D copy**.

---

## 1. Active Bytes-Per-Token Audit (`87.7%` Non-MoE Elephant)

Measuring **exact bytes read per decode step** revealed why compressing MoE experts below `2.18 bpw` barely moves raw `B=1` speed:

| Component | Exact MB / Token (Base FP8/NVFP4) | Share of Active Traffic |
| :--- | ---: | ---: |
| `gdp_32l` (32 Gated DeltaProduct mixers, NVFP4) | `1,123.0 MB` | `28.9%` |
| `shared_down_up_router` (FP8/NVFP4) | `926.1 MB` | `23.8%` |
| `lm_head_fp8` (`[262144, 3072]`) | `806.4 MB` | `20.8%` *(→ `~453 MB` Stage-1 shortlist!)* |
| `moe_routed_10` (10 active experts/layer, 2.18 bpw) | `479.4 MB` | `12.3%` |
| `dense_ffn_4l` (NVFP4) | `302.2 MB` | `7.8%` |
| `dsa_8l` (8 Sparse MQA mixers, FP8) | `245.8 MB` | `6.3%` |
| **Total Active Weight Traffic** | **`3,882.9 MB`** | **`87.7%` non-MoE** |

- **Physical Copy Roof (`3,882.9 MB @ 1,564.9 GB/s`):** `2.481 ms/tok` (**`403.0 tok/s`** theoretical ceiling without `lm_head` shortlist).
- With Stage-1 `NVFP4_g16` lossless `lm_head` shortlist (`453.5 MB` + sparse FP8 survivors, active traffic `3.4605 GB/tok`), **`332.90 tok/s` (`3.00 ms`)** achieves **`1,152.0 GB/s` shortlist-adjusted analytical bandwidth (`73.6%` of `1,564.9 GB/s` streaming ceiling, `76.3%` of `1,510.54 GB/s` D2D copy, `64.3%` of `1,792.0 GB/s` nominal spec; `82.6%` full unshortlisted-byte equivalent)** at factory stock `420.00 W`! *(Complementary to kernel-level `ncu` profiles; full-graph hardware DRAM counter capture remains future instrumentation.)*

---

## 2. Two Huge Scheduler/Bucket Bugs Uncovered Only by Live-vs-GPU Gap Audits

Before writing assembly, comparing **pure CUDA-graph micro-runs** against **end-to-end live HTTP `:8000`/`:8001` traces** exposed two massive bugs that beat hand-tuned prefetching by `10×`:

1. **Shared-`100k` `ZL2` `B=8` Swarm (`478.8 → 867.58 agg` live, `1,376 → 1,512 agg` GPU):**
   - The pure GPU graph ran `B=8` shared-`100k` at `5.81 ms/step = 1,376.3 agg tok/s` (`+14.1%` above short-128).
   - Live HTTP dropped to `478.8 agg` solely because `scheduler.cpp` admitted **only 1 cached request every `decode_steps_per_chunk + 1 = 5` steps**, making the tail agent wait **`414.4 ms` server TTFT / `487.0 ms` client TTFT** for a `21 ms` cached tail prefill!
   - **Fix:** `fast_tail_` co-batched queue + `PrefixCache` `generation_` + lazy `SuffixNGramMatcher` + coalesced SSE `send_all` → **`+81.2%` live (`867.58 agg` `B=8`, `943.11` `B=16`, `965.66` `B=32` at `c=1024`; `790.42 / 918.40 / 945.25` at default `c=2048`)**, zero page leak.
2. **`B=4 @ 16k` Context Cliff (`PAGE_CAP_BUCKETS: 32 → 544`):**
   - All 4 context bins (`<4k`, `4k–8k`, `8k–16k`, `>=16k`) ran flat at `154.6–155.2 tok/s/stream` (`6.46 ms/step`) because `PAGE_CAP_BUCKETS` jumped straight from `32` (`2,048` tok) to **`544` (`34,816` tok)** — scanning `~30k` empty padded tokens per lane × `B=4` × `8` layers!
   - **Fix:** Fine-grained `{8, 32, 64, 128, 256, 384, 544, 1024, 2048, 8192, 16384, 32768}` buckets + coalesced 4-warp FP8 indexer + `MQA_SPLIT_K=32` → **`882.01 agg`** (`4.5351 ms`, `+10.3%` pure GPU graph!).

---

## 3. `nsys --cuda-graph-trace=node` & `ncu` Workflow

```bash
# Always trace graph nodes explicitly — otherwise CUDA graphs appear as opaque single events
nsys profile --cuda-graph-trace=node --stats=true -o /tmp/zl_step ./build/zerolattice_profile ...

# Always scope ncu launch count on live GPU replay to keep capture fast and deterministic
sudo /usr/local/cuda/bin/ncu --target-processes all \
  -k "regex:wide_read_norm|moe_w1_unified|zl2_fine_score|zl2_decode_rotated" \
  --launch-skip 16 --launch-count 2 \
  --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
lts__t_sector_hit_rate.pct ./build/zerolattice_profile ...
```

### Top Measured `ncu` Findings & Resulting Fixes

| Kernel | `nsys`/`ncu` Before | Root Cause | Fix & Verified After |
| :--- | :--- | :--- | :--- |
| `wide_read_norm_kernel` | `101×` calls, `grid=(1,1,1)`, `0.49%` DRAM, `0.240 ms/st` | Single-CTA launch starving 170 SMs | Register-resident `384`-thr + `pair` fusion (`-28` launches/step) |
| `layernorm_bf16_3072` | `8×9.34 µs`, `grid=(1,1,1)` | Under-occupied norm | `384`-thr register reduction → **`2.06 µs` (`4.5×`)** |
| `moe_reduce_norm_b1` | `28×2.79 µs`, `grid=(1,1,1)` | Scalar loop | `192`-thr `float4` → **`2.06 µs`** |
| `zl2_decode_rotated_splitk` | `51.60 µs` (`MQA_SPLIT_K=16`), `16.9%` warps | Low split parallelism | `MQA_SPLIT_K=32` → **`36.96 µs` (`-28.4%`)** (`64` killed, `G050`) |
| `zl2_fine_score_batched` | `23.92 µs`, `81.2%` `long_scoreboard` | Uncoalesced thread stride | Coalesced half-warp → **`22.77 µs`** |
| `lm_stage2_sparse_or_fallback` | `107.8 µs` | Unnecessary fallback overhead | Fixed dispatch path → **`30.8 µs`** |
| `prefill_32k` (`chunk=1024 → 2048`) | `7,534 tok/s` live (`c=1024`) | Small chunk boundary overhead + sync H2D | Default `chunk=2048` + pinned async H2D → **`8,425.6 FP8 / 8,223.4 ZL2`** (post-hotfix `53a841b` pure kernel **`8,669.2 / 8,441.7`**) |

---

## 4. License

Documentation in `docs/` is released under **CC-BY-4.0** (`PAPER_LICENSE`).
