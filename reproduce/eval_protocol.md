# Encodex ZeroLattice — Reproducible Evaluation Protocol (`Apache-2.0`)

## 1. Chat Template & Thinking-Budget Parity (`mistral_common` / Tekken v15)
- **Model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `6.7B` active, `262,144` vocab).
- **Special tokens:** `[THINK]=34`, `[/THINK]=35`, `EOS=2`.
- **Official sampling (reasoning suites):** `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="high"`.
- **Official reasoning budgets (so forced `</THINK>` truncations drop near zero):**
  - `AIME 2025` (full 30): `max_new_tokens=24576`, `think_budget=20480`
  - `GPQA Diamond` (full 198): `max_new_tokens=16384`, `think_budget=12288`
  - `MATH-500` (stratified 200): `max_new_tokens=16384`, `think_budget=12288`
  - `LiveCodeBench v6` (175 public tests, `2025-01-04` to `2025-04-06`): `max_new_tokens=20480`, `think_budget=16384`
- **Non-reasoning / low-effort suites:**
  - `HumanEval+` (164 full, EvalPlus unit tests): `reasoning_effort="low"`, `max_new_tokens=1536`, `think_budget=1024`
  - `BFCL v3` (300 deterministic: 120 simple + 90 multiple + 90 parallel): `reasoning_effort="low"`, `max_new_tokens=1024`, `think_budget=512`
  - `OpenAI-MRCR` (20 two-needle items, `8k–32k` & `32k–128k`): `reasoning_effort="low"`, `max_new_tokens=768`, `think_budget=256`
  - Fresh `NIAH` (`4k/16k/32k/64k/128k` × `10%/50%/90%`, programmatically asserting needle token sequence present in decoded input): `reasoning_effort="low"`, `max_new_tokens=128`, `prefill_empty_think=True`.
- **Earlier capped runs:** Preliminary runs with shorter thinking caps (`6,912t` AIME 2025, `3,328t` GPQA Diamond) are excluded from all headline tables and archived separately under `raw/archived_capped_runs/` for transparency.

## 2. Full-Vocab Paired `WikiText-2` KLD & Perplexity
- Corpus: `WikiText-2` test split (`wiki.test.raw`, `8 × 2,048 = 16,384` tokens, full `262,144` vocab).
- Teacher (`54.11 GiB` native `MXFP4`, 2-tier offload) and student (`26.79 GiB` ZeroLattice, `0%` host offload) run **strictly sequentially** to remain safely inside `64 GiB` host RAM; exact teacher logits are compared per token to compute mean/median/p95/max KLD, Top-1 match, Top-5 match, and PPL delta.

## 3. Published Rival References (`[Published]`)
Rival entries marked `[Published]` cite verbatim numbers from each author's public card/documentation with explicit protocol notes:
- `ISTA-DASLab GSQ-RCO` (`arXiv:2604.18556`, `arXiv:2605.00649`): `vLLM` fork, `reasoning_effort=high`, `temp=1.0, top_p=1.0, min_p=0.005`, `avg@16` AIME25 / `avg@3` GPQA-D & LCB v6; `llama.cpp` keeps `1.61 GB` BF16 `token_embd` on CPU RAM.
- `Unsloth UD-IQ2_XXS` (`26.76 GB`, SHA-256 `72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839`): Unsloth Dynamic v3.1 vs `UD-Q8_K_XL` reference; local `llama.cpp` (`-ngl 999 -fa on`) VRAM spot-check tests unpublished `8k–128k` behavior.
- `Strata 0.2.35` (`Compact 38.15 GB` / `Ultra 50.70 GB`): hybrid VRAM + DDR5 RAM offloaded engine (NOT pure VRAM); Golden-36 (`5,760t`) KLD/Top-1.

## 4. Hardware, Power & Roofline Logging
- Single `RTX 5090` (`sm_120a`, `32,607 MiB` physical VRAM, `1,564.9 GB/s` GDDR7 peak, factory-stock **`420.00 W`** longevity power limit for all `v2.0.0` headline benchmarks; historical `v1` Python/Triton archive files in `reproduce/results_frozen/` ran at stock `517.5 W`).
- Telemetry polled continuously via:
  `nvidia-smi --query-gpu=timestamp,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu --format=csv,nounits -l 1`
- Expected thermal/driver latency tolerance across independent replications: **`±2–5%`** on TTFT, TPOT, and steady-state `tok/s`.

## 5. Disclosure of Internal Dev Suites
- The 82-task internal suite contains `16/82` tasks overlapping earlier dev screens and reaches a `25/25` ceiling on Coding & Math; the 32-prompt fidelity suite informed checkpoint acceptance. Neither is used as a blind headline benchmark.
