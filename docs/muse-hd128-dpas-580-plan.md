# Muse Glimmer 1.5 (`HD=128`, `G=16`) Direct FP16-KV DPAS Decode Promotion Blueprint (`#580`)

- **Status:** Post-`arcane-v2.11-universal` promotion blueprint (ready for drop-in implementation on `steve-b70s` after Wave 8 closes).
- **Issue:** `#580` — Direct 16-bit (`--kv f16`) KV DPAS decode for deep global context (following `737aae0f43` Stage 2 `HD=256` promotion on `Qwen3.5-9B`).
- **Pre-#580 Baseline Anchor:** TurinD8 `f9a3c1f760` ([results/muse-longctx-128k-lossless-dp-turind8.json](../results/muse-longctx-128k-lossless-dp-turind8.json)).
- **Standalone Silicon Proof:** `steve-b70s` `737aae0f43` ([results/attn-580-direct-f16-dpas-decode-screen.md](../results/attn-580-direct-f16-dpas-decode-screen.md)).
- **CPU Golden Oracle:** [arcane/tests/test_muse_dpas_hd128_580_cpu.cpp](../arcane/tests/test_muse_dpas_hd128_580_cpu.cpp).

---

## 1. Motivation & Measured Hardware Anchors

### Standalone Card-0 B70 Shootout (`737aae0f43`)
`Muse_1.5_global_TP1` (`32Q / 2KV`, `G = 16`, `HD = 128`, `2` Xe2 XMX `dpas.8x8` tiles per KV head at `M = 1`, **100% XMX utilization, 0% padding waste**, `.ze_info` `3/9/0/0/0` spills / private / thread_buffer):

| Context `P` | `M` | `V0` SIMT (ms) | `ESLM` (ms) | `DP32` (ms) | `DP64` (ms) | `DP64` vs `V0` | Eff. KV GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4,096` | `1` | `0.1252` | `0.0755` | `0.0762` | `0.0853` | `1.47x` (`DP32`: `1.64x`) | `55.6` |
| `4,096` | `8` | `0.2631` | `0.1858` | `0.0577` | `0.0678` | `3.88x` (`DP32`: `4.56x`) | `72.7` |
| `16,384` | `1` | `0.3126` | `0.1494` | `0.1068` | `0.0868` | `3.60x` | `193.4` |
| `32,768` | `1` | `0.6101` | `0.2768` | `0.1821` | `0.1262` | `4.83x` | `265.9` |
| `65,536` | `1` | `1.2073` | `0.5322` | `0.3215` | `0.2022` | `5.97x` | `331.8` |
| `131,072` | `1` | `2.3753` | `1.0457` | `0.6046` | `0.3415` | **`6.96x`** | `393.1` |
| `131,072` | `4` | `4.9212` | `2.3961` | `0.6710` | `0.4741` | **`10.38x`** | `283.1` |
| `131,072` | `8` | `9.8009` | `4.7041` | `0.7157` | `0.5341` | **`18.35x`** | `251.3` |

In the same `737aae0f43` shootout, `HD=256` saturated `575.3 GB/s` GDDR6 and delivered `1.79x vs V0` / `1.16x vs E7` end-to-end on live `Qwen3.5-9B` at `131K`.

### Pre-#580 TurinD8 Occupied 64K / 128K Anchor (`f9a3c1f760`)
Card 4 (`1x Arc Pro B70`, `Muse-Glimmer-1.5-30B-INT4-Q4_K`, `--kv f16`, `ctx = 131072`, ready VRAM `15.931 GiB`, binary SHA-256 `19b0c3d9...`):

| Prompt Anchor | Prompt Tokens | Active Needle | Balanced PF / Decode (tok/s) | Lossless PF / Decode (tok/s) | Parity (`Bal` vs `Loss`) |
|---|---:|---|---:|---:|---|
| `n64k` | `63,424` | `ARC-64K-7914-KESTREL` | `1465.60` / `33.92` | `653.94` / `25.75` | `365/365` **bit-exact** (`sha12=33936908d224`) |
| `n124k` | `121,737` | `ARC-128K-5832-FALCON` | `1213.22` / `31.73` | `583.01` / `20.67` | **4/4 needle PASS**, content exact (first reasoning diff idx `271`) |

---

## 2. Exact Muse 1.5 Geometry & Dispatch Conditions

From `arcane/src/models/muse_glimmer_graph.hpp` (lines `333–344`, `555–559`, `5335–5435`) and `arcane/include/runtime/f16_kv_dpas_decode_policy.hpp`:

| Parameter | Value | Dispatch Consequence |
|---|---|---|
| Total layers | `52` | `39` SWA layers (`swa_window = 2048`) + **`13` global layers (`swa_window = 0`)** |
| Query / KV heads | `TP1: 32 / 2`, `TP2: 16 / 1` | **`G = n_heads / n_kv_heads = 16`** on both TP1 & TP2 (`100%` XMX tile fill at every `M`) |
| Head dimension | `HD = 128` | Fits single-thread `DT = 128 / 16 = 8` on `grf_size<128>` with **zero 2-thread SLM D-slice barrier** |
| Aggregate Q heads | `Q_eff = 16 * M` | `M=1 -> 16 (2 tiles)`, `M=2 -> 32 (4 tiles)`, `M=4 -> 64 (8 tiles)`, `M=8 -> 128 (16 tiles)` |
| SWA layers (`swa_window > 0`) | `39` layers (`window = 2048`) | **UNCONDITIONALLY REJECTED (`WindowedAttentionForbidden`)**; stay on SWA ring / GQA16 paths |
| Global layers (`swa_window == 0`) | `13` layers | **ELIGIBLE** when `first = pos0 + 1 >= kDpasHd128MinLen (4096)` |
| KV layout | Contiguous FP16 `[pos, n_kv_heads, 128]` | **Strictly `--kv f16` (`!Q8 && !global_fp4_`)**; `Q8_0` and `FP4` KV rejected fail-closed (`NonFp16KvForbidden`) |
| Pointer & surface alignment | `k_f16`, `v_f16` 64B-aligned; `Q`, `part_o` 16B-aligned | Plus `n_kv_heads * 128 * sizeof(half) <= (1u << 24)` and `pos0 + M <= (1 << 24)` |

### Quality Mode Routing & Precedence
1. **`QualityMode::Lossless`:** **UNCONDITIONALLY FORBIDDEN (`LosslessExactGuard`)**. Direct FP16-Q DPAS never executes in Lossless; Lossless remains 0-ULP bit-identical to pre-#580 (`sha12=33936908d224` at `63,424`).
2. **`QualityMode::Balanced` & `QualityMode::Speed`:**
   - Admitted on global FP16 layers (`!lossless && quality_.xmx && !Q8 && !global_fp4_ && w.plan.window == 0 && !meta && !wide`) when `muse_dpas_hd128_` is enabled, `detail::gqa_splitk_enabled()`, `ops_dispatch_plan<false>().splitk_dpas`, and `first = pos0 + 1 >= kDpasHd128MinLen (4096)`.
   - **Precedence in `muse_glimmer_graph.hpp::attend` (lines `5335–5425`):**
     - On linear non-tree, non-wide global FP16 steps (`1 <= M <= 8`, `kv_pos + 1 >= 4096`), `#580` `launch_gqa_splitk_if_applicable<false>(..., dpas_hd128=true)` runs BEFORE `try_launch_muse_gqa16_xmx` (which targets short/medium context or merged gate+attn) unless `B70_MUSE_DPAS_HD128=0` or `B70_GQA_SPLITK_DPAS=0` or `B70_MUSE_XMX=0`.
     - If `M` straddles the `4096` crossover (`first < 4096 && last >= 4096`), split the batch at `split_m = 4096 - first` BEFORE `M > chunk_m` (mirroring `xe2_gqa_splitk.hpp:823–837`) so `M=1` serial and `M=2..8` verify remain **0-ULP identical** across the boundary.
     - Similarly, if a future ultra-long context straddles `2^24` (`pos0 + 1 <= 16777216 && pos0 + M > 16777216`, Astra P2-02), split at `16777216 - pos0` before dispatch.
     - Tree verification (`meta != nullptr`) and wide multi-slot (`wide != nullptr`) stay on their existing `try_launch_muse_gqa16_xmx*` / `launch_muse_gqa_tree` paths in Phase 1 of Muse HD=128 promotion.

---

## 3. Kernel Design (`GqaSplitKPartDpas128Kernel` in `xe2_gqa_splitk.hpp`)

- **Geometry:** `BQ = 8`, `BK = 16` (with optional `UNROLL_K = 4` -> 64 keys/iter matching `DP64` once `.ze_info` confirms `0/0/0`), `HD = 128`, `DT = HD / 16 = 8`.
- **Single-thread-per-Q-tile (`local_size = 1` per `(m, kvh, qt, sp)`):** Unlike `GqaSplitKPartDpas256Slice2Kernel` (`HD = 256`, 2 threads + `2048 B` SLM reduction), `HD = 128` fits all 8 `Q` tiles (`8 * 128 * 2 B = 2 KiB`) and 8 FP32 accumulators (`8 * 128 * 4 B = 4 KiB` -> `128 GRF` budget, 0 spills!) inside **one ESIMD thread** with **zero SLM barriers**!
- **0-ULP `M`-Invariance:** Each WG owns one `(m, kvh, qt_in_m, sp)` where `qt_in_m ∈ {0, 1}` (since `G = 16, BQ = 8 -> q_tiles_m = 2`). Split count `row_splits = gqa_splitk_row_splits(row_end, n_heads, 128)` and tile bounds `[tb, te)` depend **strictly on `row_end = pos0 + m + 1`**, independent of `M` or chunking.
- **Permanent VRAM Delta:** **`+0 B` permanent VRAM**. Reuses the existing pre-reserved `a.gqa_splitk_ws` (`muse_glimmer_graph.hpp:2889`, bounded by `kGqaSplitkRowCapFloats = 2M floats = 8 MiB`), with full `gqa_splitk_scratch_conflicts` and pointer-wrap validation before launching any chunk.
- **Register & `.ze_info` Budget:** `grf_size<128>`, `sub_group_size<16>`, **`0` spills / `0` private_bytes / `0` thread_buffer** (exact tuple equality vs baseline binary on `spills`, `private_kernels`, `thread_buffer_kernels`).

---

## 4. Numerical Safety & `#792` / Astra P1-01 Guards

Every production guard validated in `737aae0f43` carries over verbatim to `HD = 128`:

1. **`Q`/`K` `NaN` & `Inf - Inf` fail-closed poisoning (`poison_mask`):** Track per-row poison in a scalar `uint32_t poison_mask` (never writing `acc` inside a divergent branch -> `0 thread_buffer`). Poisoned rows emit `qNaN` in `part_o` and `part_ms`; sibling rows in the same 8-row tile remain exact and finite.
2. **Valid `+Inf` score softmax limit (`#792`):** A single `+Inf` key yields exact `1.0` weight (`V[t_inf]`); `k` equal `+Inf` keys across 1 or multiple splits yield exact `1/k` uniform average through `GqaSplitKMergeKernel` (testing `0.75f` single-split and `0.625f` two-split anchors).
3. **Valid `-Inf` masked scores (`#792`):** Keys with score `-Inf` get exact `0.0` weight (`beta = 0`) and never produce `0 * Inf` or `0 * NaN`.
4. **FP16 `V` `NaN`/`±Inf` exact bitmask + FP32 `pos_mask` (Astra P1-01):**
   - Capture `uint16_t pos_mask[BQ]` from FP32 `s > 0.0f` **before** converting probabilities `s` to FP16 `p`.
   - Test every loaded FP16 `V` tile with the carry-free IEEE-754 bit test `((((u32 & 0x7FFF7FFFu) + 0x04000400u) & 0x80008000u) != 0u)`.
   - Fast path (`!bad_v`, `[[likely]]`): native `xmx::dpas<8, BQ, float>(acc[dt], b, p)`.
   - Rare scalar fallback (`bad_v`): propagates non-finite `V` lanes (`NaN`, `+Inf`, `-Inf`) whenever `((pos_mask[r] >> k) & 1u) != 0` — **even when FP32 weight `> 0` underflows to `0` in FP16** (e.g., score delta `-20.0`) — while keeping zero-weight keys (`pos_mask == 0`) strictly finite.
5. **Finite `|Q| > 65504` guard (Astra P2-01):** Clamp or route finite `Q` values exceeding FP16 max (`65504.0f`) before `es::convert<hf>(q)` (or detect overflow before DPAS conversion so finite large `Q` never turns into synthetic `+Inf` in FP16).
6. **Expired-SWA guard:** SWA layers (`swa_window > 0`) are unconditionally excluded from `#580` DPAS, and all SWA paths enforce `start = max(0, end - swa_window)` so poisoned expired keys (`t < start`) never contaminate outputs.

---

## 5. Rollback Env Var & `hc_key()` Cross-Mode Isolation

### Latched Rollback Chain (Zero Per-Step `getenv()`)
- **`B70_MUSE_DPAS_HD128`** (default `1` after promotion, `0` disables Muse HD=128 DPAS and falls back cleanly to existing `try_launch_muse_gqa16_xmx` / `GqaSplitKPartKernel<false, 128>`):
  - Read **once** at `MuseGlimmerGraph` construction into `const bool muse_dpas_hd128_ = env_flag("B70_MUSE_DPAS_HD128", true);` (matching `gqa16_decode_`, `gqa16_xmx_`, `one_plane_dpas_` at `muse_glimmer_graph.hpp:949–982`).
  - Also respects process-latched `ops_dispatch_plan<false>().splitk_dpas` (`B70_GQA_SPLITK_DPAS=0`), `detail::gqa_splitk_enabled()` (`B70_GQA_SPLITK=0`), and `quality_.xmx` (`B70_MUSE_XMX=0`).
  - **Zero `getenv()` calls per decode step.**

### `hc_key()` Cross-Mode Isolation (`muse_glimmer_graph.hpp:1788–1803`)
- `hc_key()` already encodes `k.quality_mode = int(quality_.mode)`, `k.q8_kv`, `k.moe_top_k = tp_`, `k.has_df2`, `k.xebit4_int8`, `k.esimd_hc_up`, `k.bf16_wire`, `k.decode_wire_req` (including `hybrid_kv_` and `vision_epoch`), and `fp4_hc_key_fields(k, global_fp4_.has_value())`.
- Because `muse_dpas_hd128_` is strictly fixed for the lifetime of `MuseGlimmerGraph` (and its in-memory `hc_cache_`) and NEVER runs in `QualityMode::Lossless`, `k.quality_mode` isolates `Balanced` / `Speed` snapshots from `Lossless` snapshots with zero cross-mode cache hits (same invariant documented at `muse_glimmer_graph.hpp:1785–1787` for `B70_MUSE_GQA16_XMX`).
- If a future runtime API allows toggling `muse_dpas_hd128_` within a single graph instance, allocate one dedicated bit in `k.decode_wire_req` (`muse::hc_plan::key_bits`) so toggled states can never share cache entries.

---

## 6. Promotion Verification & Acceptance Gates (on `steve-b70s`)

Before flipping `B70_MUSE_DPAS_HD128` on by default on `main`, ALL 7 gates must pass on a single final binary SHA-256:

1. **CPU Golden Oracle (`test_muse_dpas_hd128_580_cpu.cpp`):** 0 failures under Win11 MSVC `/W4 /WX` and WSL GCC/Clang `-Wall -Wextra -Werror -fsanitize=address,undefined`.
2. **Standalone GPU Parity & `#792` / P1-01 / P2-01 Suite:** `min_cos >= 0.999999` vs FP64 across `M=1,2,4,8` and `P=4096..131072`; 0-ULP `M=1` vs `M=2..8` invariance; 0-ULP `4096`-straddle chunked == unchunked; Astra P1-01 score-delta-20 `bad_v` NaN/±Inf; `#792` `+Inf` (`0.75f`/`0.625f`) & `-Inf` & expired-SWA clean; `.ze_info` `0/0/0`.
3. **Unified Binary `.ze_info` Diff:** `0` added spill kernels, `0` added private-memory kernels, `0` added `thread_buffer` kernels, `+0 B` permanent VRAM (`fdinfo_ready_gib` unchanged vs `15.931 GiB`).
4. **Live Unprofiled Balanced ABBA on `Muse-Glimmer-1.5-30B-INT4-Q4_K` (`--kv f16`):**
   - `P = 4,096`, `16,384`, `32,768`, `63,424` (`n64k` TurinD8 anchor), `121,737` (`n124k` TurinD8 anchor).
   - Compare `B70_MUSE_DPAS_HD128=0` vs `B70_MUSE_DPAS_HD128=1` in ABBA order; verify measurable decode speedup at `64K` and `128K` (beating pre-#580 `33.92` / `31.73 tok/s`), bit-identical repeat runs, and `4/4` needle pass (`ARC-64K-7914-KESTREL`, `ARC-128K-5832-FALCON`).
5. **Live Profiled 64K / 128K `attn` Stage Attribution:** Confirm `attn` ms/step reduction directly explains wall ms/tok improvement.
6. **Live Lossless-Untouched & 4-Step `hc_key()` Isolation:**
   - Lossless `n64k` (`63,424` tokens) stays bit-identical (`sha12=33936908d224`, `0` delta).
   - `BAL -> fresh_ll -> LL_AFTER_BAL (restored=0) -> LL_SAME_MODE_HIT (restored=full)` proves zero cross-mode contamination.
7. **System & Kernel Hygiene:** `0` new GPU faults (`journalctl` delta `0`), `0` orphan processes, `0` local path leaks in receipt JSON (`tools/v211_receipt_audit.py --strict`).
