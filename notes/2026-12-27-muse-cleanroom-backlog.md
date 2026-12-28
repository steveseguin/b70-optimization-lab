# Muse Glimmer 1.5 Clean-Room Optimization Backlog (Dec 27, 2026)

Profile-gated, clean-room optimization leads added for `steve-b70s` (`1× Intel Arc Pro B70`, BMG-G31, 32 GiB GDDR6, 32 Xe2 cores) after Wave-2AO.

## Mandatory Contracts & Gating
- **ROI gate:** `>= 5%` expected end-to-end gain (or strong `0-ULP` / real-chat / serving win) validated by live profiling before implementation.
- **Isolation:** Keep Muse edits strictly inside `muse_tu.o` (`arcane/src/models/muse_glimmer_*.hpp` + `arcane/tests/test_muse_*.{cpp,py}`) unless an explicit shared-runtime scope is approved (e.g., `universal_server.py`, `arcane_kernel_gate.py`). **Never** touch `arcane/src/models/deepseek41_*.hpp` or `mla_moe_tu.o`.
- **Precision & defaults:** `--mode lossless` MUST remain `100% 0-ULP`; `--kv f16` stays the default everywhere; every new optimization ships with an exact `=0` env rollback switch; `0` new spills (`grf_size<128>` unless a decoupled `256-GRF` probe proves `0 B` spill); `TOTAL_NEW_GPU_FAULTS=0`.

---

## 1. Shared-Seed Gumbel-Max Sampled DFlash-2 (Real Chat `--temp > 0` Win)
- **Mechanism:** In sampled decode (`--temp > 0`, `--top-p`, `--top-k`), add the exact same deterministic per-`(slot, token_id)` Gumbel-Max noise in both the DFlash-2 candidate-selector lattice walk and the target Stage-2 sampler:
  - Hash `(base_seed ^ (slot * 0x517CC1B727220A95ULL), token_id)` via SplitMix64 → uniform `u` clamped to `[1e-7, 1 - 1e-7]` → `g = -log(-log(u))`.
  - Score `val = logit * inv_temp + g` (applying `out_mult` and `softcap` identically in both places).
- **Why it wins:** Turns stochastic `softmax(logits / T)` sampling into deterministic shared-noise `argmax`, restoring near-greedy speculative acceptance under `temp=1.0, top_p=0.95, top_k=64` while keeping serial `--no-spec` and DFlash-2 `B=16` **bit-exact** for a given seed.
- **Checks:** Verify statistical exactness under `top_k` / `top_p` / `min_p` truncation and penalty application (`presence_penalty` / `frequency_penalty`); keep greedy / `--mode lossless` completely untouched.

## 2. `256-GRF` `M=64` XMX DPAS Prefill + L2 Swizzling + Sub-Block Prefetch
- **256-GRF Probe:** Run a decoupled `< 60s` microbenchmark testing `-cl-intel-256-GRF-per-thread -ze-opt-large-register-file` (via OpenCL/SPIR-V or per-kernel link flags) on compute-bound `M=64` XMX DPAS prefill (`0 B` spill verified in `.ze_info` + `ocloc` stderr) to test whether `256-GRF` can be unlocked outside `icpx 2026.3 / ocloc 26.44`'s recorded ESIMD `128-GRF` cap.
- **M-Inner Grid & Dual-Axis L2 Swizzle:**
  - On `M=64` prefill, map `groups_x = ceil(M/64)` (inner) and `groups_y = ceil(N/128)` (outer) so all `M`-tiles sharing the same `N`-weight stripe stay resident in the `24 MiB` L2 simultaneously (cutting prefill DRAM weight reads up to `~2×`).
  - On large square/tall prefill GEMMs (`M >= 256`), use a **dual-axis L2 panel swizzle** (`panel = 4`): **Panel-N** when `N >= M` (pins `B` in L2) and **Panel-M** when `M > N` (pins `A` in L2), computing `gx_tot`/`gy_tot` from packed `dims` rather than `get_num_groups()` to avoid implicit payload args.
  - Add **2-stage cooperative 2D block prefetch** (`sg_n == 0` prefetches `A`, `sg_m == 0` prefetches `B`, 2 K-tiles ahead) and issue sub-block `x` 2D prefetch at the top of each 32-element sub-block *before* weight nibble/LUT unpacking (with upfront burst reads of all weight headers/bitplanes on `IQ3_S`).

## 3. Concurrent Mixed-Quant `Q/K/V/Gate` + Fused Split-K + Zero Standalone FP16 Casts
- **Concurrent Disjoint-Column Projections:** When `W_q`, `W_k`, `W_v`, `W_gate` have different quant formats (`UD-Q5_K_XL`, `GSQ-RCO`), add `(out_col_off, out_row_stride)` output placement and submit all 4 into disjoint column slices of `QKVG` on an out-of-order queue / single post-`Gate` barrier so narrow `K`/`V` (`N=256`) projections don't starve 30 of 32 Xe2 cores.
- **Exact-Divisor `split_k`:** Always choose `split_k` as an exact divisor of `K / 256` superblocks (e.g. `K=19,968 = 78 sb` → `sk=13` for `B<=2`, `sk=6` for `M=16`, `sk=3` for prefill; `K=6,656 = 26 sb` → `sk=2`) to avoid tail-split load imbalance.
- **Fuse Split-K Reduce + Direct FP16 Output (`out_is_f16`) Into Consumers:**
  - `qk_norm_rope_kv`: keep `groups_x = 34` (`32` Q + `2` KV) and piggyback each Gate head's split-K reduction onto the matching Q-head WG `0..31` (eliminating `32*B` separate gate-reduce WGs).
  - `gqa_reduce_gate`: pack `8` Q-heads/WG (`local=128`, `4*B` WGs = 1 wave on B70 at `B=16`) and fuse `sigmoid(gate)` + direct FP16 block-write output.
  - `swiglu`: fuse `gate`+`up` split-K reduction + `silu(g)*u` + direct FP16 output.
  - `post_add_pre_norm`: use `local=512` (`32` SGs/WG → `buf[4]` registers per thread at `H=6,656`, doubling occupancy) to fuse `split_k` reduce + post-norm + residual add (kept in regs) + next-layer pre-norm + direct FP16 (or dual FP32+FP16) output.

## 4. Branchless ALU Dequant & Zero-SLM Pre-Expanded I-Quant Tables
- **2-Op `half2` Sign-XOR:** Replace 5-op bit-shift sign extraction with `uint sx = (sg * 0x40008000u) & 0x80008000u;` (maps 2 sign bits directly into `half2` sign bits `15` and `31`), then XOR straight onto pre-expanded FP16 magnitudes.
- **Zero-Conversion `int8/u4 → half2`:** Pack unsigned bytes/nibbles into FP16 mantissas using `0x64006400u` (`1024.0h`) and subtract `(1024.0h, 1024.0h)` (or XOR `int8` by `0x80808080u` and subtract `1152.0h`) to eliminate `int→fp16` conversion instructions in `Q8_0`/`Q4_K`/`Q3_K`/`Q2_K` balanced/speed paths.
- **Zero-SLM `66 KiB` L1-Resident FP16 I-Quant Grids:** Pre-expand `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_M`/`IQ1_S` byte/nibble grids into `66 KiB` of packed `uint4` (`8 × half`) at model load so those formats run with `0 B` SLM (`100%` occupancy), keeping tiny SLM LUTs only for `IQ3_XXS` (`2 KiB`), `IQ3_S` (`4 KiB`), and `IQ4_XS` (`32 B`).

## 5. GPU-Built 2.5-Bit Q2 Screener + 1-WG SLM-Staged Exact Top-128 Rescore (`lm_head` & `df2_head`)
- **At Model Load (`~5–15 ms` on GPU, zero disk change):** Quantize `output.weight` into a `~385 MiB` symmetric 2.5-bit Q2 proxy (`{-1.5, -0.5, +0.5, +1.5} * s`, 1 MSE-optimal FP16 scale per 32 weights, `1,280 B` per `16×256` tile — opt-in / enabled when VRAM headroom permits, e.g. `GSQ-RCO` / `UD-Q4_K_XL`).
- **Stage 1 (Screener):** Dual-tile `2×`-MLP Q2 scan emitting top-4 `(val, id)` per WG (`~1,580` candidates across `202K` vocab) using `0x64006400u - 1025.5h` unpacking.
- **Stage 2 (All-in-One 1-WG Rescore + Sort + Sample, `~25–45 µs`):** One `256`-thread WG per batch row selects global top-128 via lock-free SLM rank-select, stages the full `x_f16[0..K)` row **once** into `~13.3 KiB` SLM, rescores all 128 exact weight rows at SLM speed (`8` cands/SG), runs in-WG 128-thread rank-sort, and emits argmax (`mode 0`), DFlash top-16 (register-only SIMD16 `shuffle_up` merge, `mode 1`), or full Stage-2 top-64 sampler (`mode 2`).
- *Note:* Compare directly against existing Wave-2AF `B70_MUSE_DF2_SHADOW_HEAD=1|2` (`Q2_SYM128` `1.933×`, `Q1_SYM256` `2.846×` standalone) before adding another screener path.

## 6. Multi-Slot Phase B + Long-Context & Attention Polish
- **Heterogeneous Batched DFlash-2 + Scratch Aliasing:** Mix `len=1` (plain) and `len>1` (DFlash-2) slots in one shared `M <= 16` target step; submit multi-user `QK_NORM_ROPE_KV` + GQA Pass-1 barrier-free; alias disjoint multi-user split-K attention partial buffers inside the dead `GATE_UP` buffer (`0 B` extra VRAM).
- **Split-K DFlash-2 Window Attention:** Dynamically enable split-K inside the 5-layer drafter's window attention for `pos >= 512` (`4` splits `512..1535`, `8` splits `>= 1536` on 32-core B70).
- **`M`-Invariant Split-K GQA Partitioning:** Compute `n_splits` strictly from `(seq_len, hq, xe_cores)` — never `M` — targeting `~3 × xe_cores` resident 8-SG WGs with `>= 64` keys/split (cap `32`) so `M=1` decode and `M=2..16` verify execute the identical split-K reduction tree (`0-ULP` parity).
- **Range-Reduced Long-Context RoPE (Balanced/Speed):** Reduce `turns = pos * inv_freq * (1 / 2π); ang = (turns - rint(turns)) * 2π;` before single-cycle hardware `native_sin`/`native_cos` so `128K–1M` RoPE stays accurate.
- **Alias-Free `2× SWA_WINDOW` Ring + Stride-33 FA-2 SLM:** Size SWA rings at `2×` window (`4096` slots for `SWA=2048`, `pos & 4095`) so prefix-cache hits and speculative/multi-turn truncations never overwrite needed history; use stride-33 coprime SLM packing (`smem_k[64 * 33]`, `16.25 KiB`) in `HD=128` XMX FA-2 to avoid 32-bank conflicts.

## 7. Production Serving Safety & Blueprint Gate Upgrades
- **Two-Stage `OutputLoopGuard` (`universal_server.py`):** Track `reasoning` and `content` token streams separately with: (a) exact cycle detection (period `1..3` ×12, `4..64` ×4), (b) quasi-periodic 5-gram loop detection checked every 16 tokens (`256`-tok tail vs prior `512`-tok history on both repeat-ratio and unique-5-gram-ratio to catch incrementing/shuffled-sentence loops), and (c) configurable hard thinking-token backstop (`16,384` default), disabled inside active tool calls/code fences.
- **Control-Token Escaping:** Sanitize `<|`, `<image>`, `<video>`, and XML entities in caller-supplied tool schemas/outputs before prompt assembly.
- **Blueprint Gate (`arcane/tests/arcane_kernel_gate.py`) & Arch Traits:** Add `has_dpas` verification (ensure expected XMX DPAS instructions actually emitted in `.ze_info`/ISA) and a `gcc -E` macro self-shadowing check (`type x = (x);`); parameterize split-K, L2 panel size (`18 MiB` vs `24 MiB`), and macro-tile heuristics by `xe_cores` for clean B70 / B60 / future Xe3 scaling.
