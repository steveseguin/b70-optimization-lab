# Wave 5 (`W75M5K`) — Read-Only MiniCPM-o 5.5 Thinker Visual Prefill Audit & Grouping-Plan Reuse Blueprint

> **SCOPE DISCLOSURE (READ-ONLY SOURCE / ANALYTIC + CPU-ORACLE BLUEPRINT — NOT A MEASURED GPU KERNEL IMPROVEMENT):**
> This report is a read-only static code audit of `arcane/src/models/qwen35_graph.hpp`, `arcane/include/kernels/dpas/xe2_gemv.hpp`, `arcane/include/kernels/ssm/xe2_gdn_xmx.hpp`, and `arcane/src/models/qwen35_dense_prefill_fast.hpp`, combined with deterministic CPU-oracle measurements (`arcane/tests/test_minicpmo_w75m5k_moe_plan_cpu.cpp`) and historical published Stage 1–3C GPU receipts. No GPU kernel was edited, built, or benchmarked in this wave.

---

## 1. MiniCPM-o 5.5 Thinker Architecture & Baseline Hotspots (Read-Only Inventory)

Verified from `results/minicpmo55-stage1-census-oracle.md`, `results/minicpmo55-stage2-thinker-baseline.md`, `results/minicpmo55-stage3c-abba.md`, and `arcane/src/models/qwen35_graph.hpp`:

| Parameter | Exact Value | Source Citation |
|---|---|---|
| Architecture / Checkpoint | `general.architecture="qwen35moe"`, `MiniCPM-o-5_5-Q4_K_M.gguf` (`733` tensors: `F32=301`, `Q4_K=371`, `Q6_K=61`) | `results/minicpmo55-stage1-census-oracle.md:27` |
| Layer Stack (`L = 40`) | **`30` GDN (`linear_attention`) + `10` gated `full_attention`** (`3:1` ratio, full attention every 4th layer) | `results/minicpmo55-stage1-census-oracle.md:28` |
| Hidden / Attention Geometry | `hidden = 2048`, `head_dim = 256`, `16` Q / `2` KV heads, `rope_dim = 64`, `rope_theta = 1e7`, `mrope_section = [11, 11, 10]`, vocab `248,168` | `results/minicpmo55-stage1-census-oracle.md:28-29` |
| GDN (`linear_attention`) Geometry | `H_k = 16`, `H_v = 32`, `S = 128` → `qk_dim = 2048`, `v_dim = 4096`, `conv_dim = 8192`; state per layer = `conv_state [3, 8192]` (`96 KiB`) + `ssm_state [32, 128, 128]` (`2.00 MiB`) = **`2.09375 MiB/layer`** (`62.81 MiB` across 30L) | `arcane/src/models/qwen35_graph.hpp:502-508, 1151-1154, 1478-1479` |
| MoE Geometry (all 40 layers) | **`E = 256` routed experts**, **`top-K = 8`** active/token, **`moe_ff = 512`**, **`shexp_ff = 512`** (`1` sigmoid-gated shared expert) | `results/minicpmo55-stage1-census-oracle.md:28`, `qwen35_graph.hpp:1492-1545` |
| Prefill Chunking Policy | **Lossless:** `MAX_PREFILL_CHUNK = 256`; **Balanced:** `prefill_chunk_ = 512` (chosen by `choose_prefill_chunk`, whole 32-row XMX tiles) | `arcane/src/models/qwen35_graph.hpp:330, 540, 1844-1848, 2093` |
| Post-W75M3C `P2048` `B70_PROF=1` Hotspots (Historical GPU Receipt) | Balanced (`4×512`, `143.826 ms/step`): **`moe_gu_down 68.048 ms (47.3%)`**, **`gdn_core 23.080 ms (16.1%)`**, `gdn_qkv_z 16.304 ms`, `attn 15.345 ms`. Lossless (`8×256`, `93.752 ms/step`): **`moe_gu_down 44.934 ms (47.9%)`**, **`gdn_core 9.612 ms (10.3%)`**, `gdn_qkv_z 12.042 ms`. | `results/minicpmo55-stage3c-abba.md:78-84` |

**Why visual prefill (`M ∈ {64, 66, 85, 91, 256, 320, 444, 512, 597}`) differs sharply from `P2048`:**
- In `results/minicpmo55-w75m5g-baseline-turind8.md`, real image prompts produce `64` vision rows (`448×448`, `~85–106` total prompt tokens) up to `578` vision rows (`1920×1080`, `~597` total prompt tokens).
- Under chunking, `M = 597` splits into **`512 + 85`** in Balanced and **`256 + 256 + 85`** in Lossless; `M = 320` splits into **`256 + 64`** in Lossless; single-overview prompts land directly in **`M ∈ {64, 66, 85, 91}`**.
- Thus visual prefill spends heavy wall time in BOTH **sparse small-chunk/tail regimes (`M ∈ {64, 66, 85, 91}`, `avg = 2.00–2.84` tok/expert)** AND **skewed mid-batch regimes (`M ∈ {256, 320, 444, 512, 597}`, `avg = 8.00–18.66` tok/expert)**.

---

## 2. MoE Sparse Occupancy & Per-Expert Tile-Bucket Breakdown (CPU-Oracle Measurements — NOT GPU Timings)

Measured deterministically by `arcane/tests/test_minicpmo_w75m5k_moe_plan_cpu.cpp` for MiniCPM-o 5.5 (`E = 256`, `top-K = 8`) using BMG-G31 `xe2_gemv.hpp` tile thresholds:
- `EMPTY`: `c == 0`
- `SPARSE_VEC`: `1 <= c <= 4` (small-M vector/GEMV regime where `MT=1` `m_tile=8` wastes `50%–87.5%` of DPAS slots)
- `MEDIUM_TILE`: `5 <= c <= 15` (fits in `1× MT=2` `m_tile=16` `grf_size<128>` tile)
- `FULL_TILE`: `c >= 16` (`>= 1` full `MT=2` tile)
- `MT`: value selected by `moe_choose_mt` (`xe2_gemv.hpp:11335-11354`); `tMT1`/`tMT2`/`tMT4`: exact tile counts under `m_tile ∈ {8, 16, 32}`.

### 2.1 Uniform Distinct Top-8 Routing (CPU Oracle — Analytic / Simulation)

| `M` | `M*K` | `avg` (`M*K/E`) | `EMPTY` (`0`) | `SPARSE_VEC` (`1..4`) | `MEDIUM` (`5..15`) | `FULL` (`>=16`) | `maxC` | `xe2_choose_mt` | `tMT1` (`m=8`) | `tMT2` (`m=16`) | `tMT4` (`m=32`) | Plan-Reuse FFN Parity |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `64` | `512` | `2.00` | `31` | **`217`** (`96.4%` active) | `8` | `0` | `7` | `MT=1` | `225` | `225` | `225` | `0-diff` |
| `66` | `528` | `2.06` | `30` | **`211`** (`93.4%` active) | `15` | `0` | `7` | `MT=1` | `226` | `226` | `226` | `0-diff` |
| `85` | `680` | `2.66` | `15` | **`211`** (`87.6%` active) | `30` | `0` | `8` | `MT=1` | `241` | `241` | `241` | `0-diff` |
| `91` | `728` | `2.84` | `9` | **`206`** (`83.4%` active) | `41` | `0` | `8` | `MT=1` | `247` | `247` | `247` | `0-diff` |
| `256` | `2,048` | `8.00` | `0` | `20` | `234` | `2` | `19` | `MT=2` | `362` | **`258`** | `256` | `0-diff` |
| `320` | `2,560` | `10.00` | `0` | `8` | `236` | `12` | `18` | `MT=2` | `432` | `264` | `256` | `0-diff` |
| `444` | `3,552` | `13.88` | `0` | `0` | `175` | `81` | `24` | `MT=2` | `546` | `314` | `256` | `0-diff` |
| `512` | `4,096` | `16.00` | `0` | `0` | `122` | `134` | `28` | `MT=2` | `621` | `367` | `256` | `0-diff` |
| `597` | `4,776` | `18.66` | `0` | `0` | `66` | `190` | `33` | `MT=2` | `710` | `429` | `257` | `0-diff` |

### 2.2 Skewed Zipf / Power-Law Visual Routing (`p(e) ~ 1/(e+4)^1.15`, CPU Oracle — Analytic / Simulation)

| `M` | `M*K` | `avg` (`M*K/E`) | `EMPTY` (`0`) | `SPARSE_VEC` (`1..4`) | `MEDIUM` (`5..15`) | `FULL` (`>=16`) | `maxC` | `xe2_choose_mt` | `tMT1` (`m=8`) | `tMT2` (`m=16`) | `tMT4` (`m=32`) | Plan-Reuse FFN Parity |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `64` | `512` | `2.00` | `100` | `131` | `20` | **`5`** | `35` | `MT=1` | `176` | `162` | `157` | `0-diff` |
| `66` | `528` | `2.06` | `103` | `129` | `18` | **`6`** | `37` | `MT=1` | `176` | `159` | `154` | `0-diff` |
| `85` | `680` | `2.66` | `83` | `139` | `26` | **`8`** | `40` | `MT=1` | `200` | `181` | `175` | `0-diff` |
| `91` | `728` | `2.84` | `91` | `124` | `32` | **`9`** | `40` | `MT=1` | `200` | `176` | `168` | `0-diff` |
| `256` | `2,048` | `8.00` | `22` | **`137`** | `67` | **`30`** | `131` | `MT=2` | `399` | `294` | `255` | `0-diff` |
| `320` | `2,560` | `10.00` | `12` | **`129`** | `78` | **`37`** | `157` | `MT=2` | `452` | `327` | `276` | `0-diff` |
| `444` | `3,552` | `13.88` | `5` | **`92`** | `110` | **`49`** | `199` | `MT=2` | `567` | `378` | `298` | `0-diff` |
| `512` | `4,096` | `16.00` | `2` | **`84`** | `115` | **`55`** | `262` | `MT=2` | `635` | `409` | `313` | `0-diff` |
| `597` | `4,776` | `18.66` | `2` | **`58`** | `124` | **`72`** | `279` | `MT=2` | `710` | `446` | `326` | `0-diff` |

**Key Occupancy Findings:**
1. **Small visual overview / tail chunks (`M ∈ {64, 66, 85, 91}`):** Under uniform routing, **`83.4%–96.4%`** of active experts have only `1..4` tokens (`SPARSE_VEC`). Currently, `launch_moe_ffn` (`xe2_gemv.hpp:15512-15517`) caps `launch_moe_ffn_grouped_small_m` at `M <= moe_small_m_max` (`32` default in `kernel_plan_config.hpp:258`, or `64` when `exact_fp32`) AND `M * K <= 512`. Therefore `M ∈ {64, 66, 85, 91}` (Balanced, plus `M > 64` in Lossless) all take `launch_moe_ffn_xmx` at `MT=1` (`m_tile=8`), padding `206–217` sparse `1..4`-token experts into 8-row DPAS tiles (`25%–35%` DPAS utilization!).
2. **Coexistence of hot & sparse experts under visual skew (`Zipf`):** At `M = 256..512`, visual routing skew simultaneously leaves **`84–137` experts** in `SPARSE_VEC` (`1..4` tokens) AND pushes **`30–55` hot visual experts** up to `131–262` tokens (`maxC`). Any single global `MT` choice either starves `SPARSE_VEC` experts (high `MT`) or re-reads weights repeatedly on `FULL_TILE` hot experts (low `MT`).

---

## 3. Grouping-Plan Reuse Audit (`qwen35_graph.hpp` & `xe2_gemv.hpp`)

### 3.1 Current Code Paths (Exact File & Line Citations)
- **Fused XMX path (`launch_moe_ffn_xmx`, `xe2_gemv.hpp:13685-13825`):**
  - Builds `MoeGroupPlan` **once** via 1-WG 256-thread SLM kernel `launch_moe_group_plan` (`xe2_gemv.hpp:11371-11492`, called at L13750, zero host-device sync) producing `d_num_tiles`, `d_tile_exp`, `d_tile_start`, `d_tile_len`, `d_sorted_tok`, `d_sorted_slot`, and inverse `d_slot_to_pos`.
  - Reuses that single plan across `Gate+Up+Act` (L13775/13795), `Down` (L13819), and exact-order `launch_moe_weighted_reduce` (L13822).
- **Small-M grouped path (`launch_moe_ffn_grouped_small_m`, `xe2_gemv.hpp:15258-15412`):**
  - Builds 1 GPU dedup plan (`launch_moe_dedup_small_m` / `launch_moe_dedup_wide_m`, L15286-15290) and reuses it across `GateUp`, `Down`, and `launch_moe_slot_weighted_reduce`, **but only for `M <= 32` (`64` if `exact_fp32`) and `M * K <= 512`**.
- **Standalone 2-stage XMX paths (`launch_moe_gate_up_act_xmx` L13217-13273 & `launch_moe_down_reduce_xmx` L13276-13320):**
  - **REDUNDANT WORK:** Each stage independently invokes `launch_moe_group_plan` on the identical `exp_ids` (L13251 + L13308), AND `launch_moe_gate_up_act_xmx` scatters grouped activations back into slot order via `launch_moe_act_scatter` (L13272) only for `launch_moe_down_reduce_xmx` to immediately re-gather them via `launch_xmx_split_x_gathered` (L13310).
  - Across 40 MoE layers, avoiding that slot-order scatter + re-gather roundtrip saves `40 × 2 × M × 8 × 512 × 4 B = 1.25 MiB × M` (**`80.00 MiB`** at `M=64`, **`106.25 MiB`** at `M=85`, **`320.00 MiB`** at `M=256`, **`640.00 MiB`** at `M=512`, **`746.25 MiB`** at `M=597` — verified in Section 3 of CPU oracle).
- **Unified Wave 5 (`W75M5K`) Opportunity — Bucketized Single-Plan Dispatch:**
  - Extend `launch_moe_group_plan` (1-WG SLM histogram, `< 1.5 µs`, 0 host sync) to emit **bucketized tile descriptors** in the same pass:
    - `SPARSE_VEC` (`1 <= c <= 4`) → weight-once `grf_size<128>` vector/GEMV kernel (`MoeGroupedSmallMGateUpKernel` / `DownKernel` style, lifting the `M * K <= 512` cap by indexing via `expert_offsets` instead of fixed `max_u` slots!),
    - `MEDIUM_TILE` (`5 <= c <= 15`) & `FULL_TILE` (`c >= 16`) → `grf_size<128>` `MT=2` (`m_tile=16`) fused `MoeGroupedXmxGateUpActKernel` + `Down` kernel,
    - **Both buckets share the exact same grouped activation buffer and `d_slot_to_pos` inverse map** so `launch_moe_weighted_reduce` executes once in strict `k = 0..7` ascending order!

---

## 4. GDN (`linear_attention`) Intermediate Memory Traffic Analysis (Analytic — NOT GPU Timings)

Audited from `arcane/src/models/qwen35_graph.hpp:2650-2678, 4255-4375` and `arcane/include/kernels/ssm/xe2_gdn_xmx.hpp:150-156, 1110-1160` (`30` GDN layers, `H_k = 16`, `H_v = 32`, `S = 128`, `qk_dim = 2048`, `v_dim = 4096`, `conv_dim = 8192`):

### 4.1 Per-Layer Intermediate Byte Breakdown
- **Fixed state R+W per chunk:** `2 × (3 × 8192 + 32 × 128 × 128) × 4 B = 4,390,912 B` (`4.1875 MiB/layer`, `125.625 MiB` per chunk across 30 layers).
- **Per-token unfused intermediates (Lossless `GdnPrefillSlm128Kernel`, `qwen35_graph.hpp:4264, 4310-4325`):**
  1. `wqkv + z + alpha + beta` projection write: `(8192 + 4096 + 64) × 4 = 49,408 B/tok`
  2. `launch_gdn_beta_g` (L4264): `(64 + 64) × 4 = 512 B/tok`
  3. `launch_conv1d_silu_split` (L4310): `qkv` R (`32,768 B`) + `q, k, v` W (`32,768 B`) = `65,536 B/tok`
  4. `launch_head_l2_norm(Q)` + `launch_head_l2_norm(K)` (L4311–4312, **2 standalone kernels**): `2 × (8,192 + 8,192) = 32,768 B/tok`
  5. `gdn_core` (`GdnPrefillSlm128Kernel`, L4318): `q, k, v, g, beta` R (`33,024 B`) + `d_gdn_out` W (`16,384 B`) = `49,408 B/tok`
  6. `launch_gated_rmsnorm_silu` (L4324): `d_gdn_out` R + `d_z` R + `d_gdn_norm` W = `49,152 B/tok`
  7. `ssm_out` read (L2675): `d_gdn_norm` R = `16,384 B/tok`
  - **Total Lossless unfused per-token traffic:** **`263,168 B/tok/layer`** (`257.0 KiB/tok/layer`).
- **Additional Balanced `GDN_XMX` traffic (`launch_gdn_xmx_prefill`, L4342–4375):**
  - `GdnXmxChunkPrepKernel` reads `Q, K, g, beta` (`16,640 B/tok`) and writes `ceil(M/16) × 32 × 2304 B` into borrowed `d_gdn_norm` (`+0 B` extra VRAM); `GdnXmxSeqKernel` re-reads `Q, K` and reads those `2,304 B` records (`+2 × scratch + 16,640 B/tok`).

### 4.2 Analytic 30-Layer GDN & 40-Layer MoE Scatter Traffic Across Visual Lengths (CPU-Oracle Verified — NOT GPU Timings)

| `M` | Chunks (`LL/BL`) | 30L GDN Lossless (`MiB`) | 30L GDN Balanced (`MiB`) | Fusing `conv1d + L2(Q,K)` Savings (`MiB` / `-60` launches) | 30L `GDN_XMX` Prep Scratch (`MiB`, borrowed) | 40L MoE 2-Stage Scatter/Regather Avoided (`MiB`) |
|---:|:---:|---:|---:|---:|---:|---:|
| `64` | `1 / 1` | `607.50` | `654.84` | **`60.00`** (`9.9%` LL) | `8.44` | `80.00` |
| `66` | `1 / 1` | `622.56` | `675.07` | **`61.88`** (`9.9%` LL) | `10.55` | `82.50` |
| `85` | `1 / 1` | `765.62` | `831.39` | **`79.69`** (`10.4%` LL) | `12.66` | `106.25` |
| `91` | `1 / 1` | `810.79` | `879.43` | **`85.31`** (`10.5%` LL) | `12.66` | `113.75` |
| `256` | `1 / 1` | `2,053.12` | `2,242.50` | **`240.00`** (`11.7%` LL) | `33.75` | `320.00` |
| `320` | `2 / 1` | `2,660.62` | `2,771.72` | **`300.00`** (`11.3%` LL) | `42.19` | `400.00` |
| `444` | `2 / 1` | `3,594.26` | `3,798.13` | **`416.25`** (`11.6%` LL) | `59.06` | `555.00` |
| `512` | `2 / 1` | `4,106.25` | `4,359.38` | **`480.00`** (`11.7%` LL) | `67.50` | `640.00` |
| `597` | `3 / 2` | `4,871.87` | `5,190.77` | **`559.69`** (`11.5%` LL) | `80.16` | `746.25` |

- **Highest-leverage Lossless-safe GDN fusion:** Fusing `launch_head_l2_norm(Q)` and `launch_head_l2_norm(K)` directly into the writeback epilogue of `launch_conv1d_silu_split` (`qwen35_graph.hpp:4310-4312`) eliminates **`60` kernel launches per chunk** and **`60–560 MiB`** (`~10%–12%` of total GDN intermediate DRAM traffic) with **0-ULP** exact FP32 head-L2 arithmetic (each 128-dim head is independent!).
- **GDN Fusion Warning (`xe2_gdn_xmx.hpp:1185-1188`):** Do **NOT** blindly enable `B70_GDN_XMX_FUSED=1` (`GdnXmxFusedKernel`): the header documents both slower `P2048` performance (`15.0` vs `13.0 ms` on 30L `H_v=32`) and a deterministic GPU hang hazard during ablation.

---

## 5. Exact Lossless (`--mode lossless`) Reduction-Order Boundaries

| Component | Must Stay Bit-Exact Under `--mode lossless` | Safe to Optimize Without Altering Rounding Order |
|---|---|---|
| Prefill chunk size (`qwen35_graph.hpp:2093`) | `MAX_PREFILL_CHUNK = 256` (preserves ragged `P257` & multi-chunk state parity) | Balanced-only `prefill_chunk_ = 512` |
| Dense prefill team (`qwen35_graph.hpp:760-761`) | 2-plane BF16 hi+lo (`dense_pf_1plane_active() == false`, `0-ULP`) | Balanced-only 1-plane hi-only (`qwen35_dense_prefill_fast.hpp`) |
| GDN recurrence (`qwen35_graph.hpp:4314-4337`) | Exact sequential FP32 `GdnPrefillSlm128Kernel` (`esimd_gdn = false`) or `launch_gdn_step` (`gdn_xmx_active() == false`) | Fusing `conv1d_silu_split` + per-head FP32 `head_l2_norm(Q,K)` in identical FP32 sum/rsqrt order; Balanced-only `GDN_XMX` |
| Full attention (`qwen35_graph.hpp:2618`) | `splitk_esimd = false` | Balanced-only `splitk_esimd` |
| MoE FFN (`xe2_gemv.hpp:13145-13215, 13685-13825, 15100-15165`) | Per-expert `K`-reduction order + strict ascending `k = 0..7` weighted combine (`mac(sum, exp_wts[base + k_i], ...)`, zero atomics) | **100% Lossless-safe:** Building `MoeGroupingPlan` once and reusing it across `gate`, `up`, `down`, and `combine`, AND bucketizing experts (`EMPTY` skipped, `SPARSE_VEC` vs `MEDIUM_TILE` vs `FULL_TILE`) so long as each `(token, k)` slot executes identical per-expert `K`-reduction and `combine` walks `gather_slot_idx` (`d_slot_to_pos`) in strict `k = 0..7` order (proven **`0-diff` / `memcmp == 0`** across all 9 lengths × 2 regimes + adversarial cases in our CPU oracle!). |

---

## 6. Anti-Pattern Guard — Why Stage 3C Rejected Global `B70_MOE_MT=4`

Per `results/minicpmo55-stage3c-abba.md:20`, the live Card-4 discovery probe **DROPPED global `B70_MOE_MT=4` (`m_tile = 32`)**:
- **Measured regressions:** **`-2.2% / -3.9% / -5.4%`** Balanced (`P512 / P2048 / P8192`) and **`-4.1% / -6.1% / -6.4%`** Lossless.
- **Exact root causes in `xe2_gemv.hpp:11587-11598, 13345`:**
  1. **`grf_size<256>` occupancy halving:** `MoeGroupedXmxGemmKernel<WType, MT=4>::get()` falls into the `else` branch (L11593) and requests `grf_size<256>` (`32` HW threads/Xe-core vs `64` at `grf_size<128>` for `MT=1` and `MT=2` on `Q4_K`/`Q5_K`/`Q6_K`).
  2. **`16 KiB` SLM gate staging + extra barrier:** `MoeGroupedXmxGateUpActKernel<MT=4>` widens `G_SLM_STRIDE` from `128` (`4 KiB`) to `512` (`16 KiB`, L13345).
  3. **Minimal tile-count payoff at `M <= 256` & severe waste on sparse visual experts:** As shown in Section 2, at `M = 256` uniform (`avg = 8`), `tMT2 = 258` vs `tMT4 = 256` (only `0.78%` fewer tiles!), while at `M ∈ {64, 66, 85, 91}` `tMT2 == tMT4` (`0%` fewer tiles!), and even at `M = 512` under Zipf visual skew, **`84` experts have only `1..4` tokens** where `MT=4` wastes `87.5%–96.9%` of tile rows.
- **Wave 5 (`W75M5K`) Guard Rule:** **Never force global `B70_MOE_MT=4`.** Keep all XMX MoE tiles at `grf_size<128>` (`MT <= 2`) and route `SPARSE_VEC` (`1..4` tokens) experts to a weight-once `grf_size<128>` small-M vector kernel driven by the same reused `MoeGroupingPlan`.

---

## 7. Verification Receipts (CPU Golden Oracle)

- **Oracle source:** `arcane/tests/test_minicpmo_w75m5k_moe_plan_cpu.cpp` (registered in `.github/workflows/repository-hygiene.yml`).
- **Coverage:** All 9 visual prompt lengths `M ∈ {64, 66, 85, 91, 256, 320, 444, 512, 597}` × 2 routing regimes (uniform + skewed Zipf) + adversarial cases (`M=1`, all-64-on-same-8, zero-weight, duplicate-expert rejection, OOB-expert rejection, NaN-weight rejection), proving zero aliasing, exact bijection, `xe2_max_tiles_bound`, and **`0-diff` (`memcmp == 0`)** end-to-end MoE FFN parity across `gate` + `up` + `SwiGLU` + `down` + ascending-`k` combine.
- **WSL `g++ 13.3.0`** (`-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all`): `0` warnings, **`PASS checks=366068 failures=0`** (`0.25s`).
- **WSL `clang++ 18.1.3`** (`-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all`): `0` warnings, **`PASS checks=366068 failures=0`** (`0.24s`).
- **Windows MSVC 2022 `cl`** (`/nologo /std:c++20 /O2 /W4 /WX /EHsc`): `0` warnings, **`PASS checks=366068 failures=0`**.
- **Env hygiene gate:** `python3 -B arcane/tests/arcane_kernel_gate.py env-check --strict-allowlist` → `ok: true`, `0/69` violations.
