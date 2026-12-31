# Shape-Selective Direct 16-Bit KV DPAS Decode (`#580`): Stage 1 Policy & Stage 2 B70 Silicon Results

- **Date:** 2026-12-30 (Stage 2 single-SHA receipt `timestamp_utc`: `2026-12-30T18:02:35Z`)
- **Host / GPU:** `steve-b70s` — Intel(R) Arc(TM) Pro B70 Graphics (`0000:43:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`, Card 0)
- **Issue:** `#580` — Direct 16-bit (`--kv f16`) KV DPAS decode for deep global context against upstream MIT `llama.cpp #32486` and `#36121`.
models: opus=none(single-header-dpas) kimi=k3.2-flash(high,stage2-receipts) astra=gpt-6.3-astra(high,ro-audit+reaudit) carbon=gemini-4-pro(scout+ro-audit+reaudit)
- **Stage 2 raw receipt:** [attn-580-stage2-steve-b70s.json](attn-580-stage2-steve-b70s.json) (full 48-token arrays and raw ABBA runs).

---

## Part I — Stage 1 Audit & Policy Contract (Updated to Real Geometry)

### 1. Upstream Evidence & DPAS Physics (Concise Context)

- **`llama.cpp #32486` (MIT, Arc Pro B70):** `+9.1%` decode speedup at `131K` context via direct FP16 KV DPAS on `BMG-G31` without Q8/INT4 KV quantization.
- **`llama.cpp #36121` (`7898305d...`, MIT):** Direct FP16 KV DPAS for `D128` (`head_dim = 128`) with indexed/padded K/V rows and the aggregate-active-query-head crossover: Xe2 `dpas.8x8` executes `M_tile = 8` query rows at once, so padding waste is `1 - Q_eff / (8 · ceil(Q_eff / 8))` where **`Q_eff = G · M`** (`G = n_heads / n_kv_heads`).
- **Arcane SIMT baseline (`GqaSplitKPartKernel` in `xe2_gqa_splitk.hpp`):** `SG=16`, `NSG=8`, `kGqaSplitkMaxSplits=32`, `HD ∈ {128, 256, 512}`, split boundaries a pure function of `row_len` (0-ULP `M`-invariance). Below ~`4K` global context, **E7 SLM** beats DPAS (while DPAS still beats V0 SIMT at every measured point; SWA windows stay off DPAS).

### 2. Updated Policy Contract (`../arcane/include/runtime/f16_kv_dpas_decode_policy.hpp`)

Selector: `select_direct_f16_kv_dpas(...)`; policy header [f16_kv_dpas_decode_policy.hpp](../arcane/include/runtime/f16_kv_dpas_decode_policy.hpp), CPU test [test_f16_kv_dpas_decode_policy_580_cpu.cpp](../arcane/tests/test_f16_kv_dpas_decode_policy_580_cpu.cpp).

- **Active-M range & overflow safety:** `max_active_m = 16` — **`M = 1..16` is overflow-safe** (`Q_eff` computed without overflow).
- **SWA policy (explicit, unconditional on window size):** **all `swa_window > 0`** are explicitly rejected with **`WindowedAttentionForbidden`** — not merely admitted/rejected by `effective_kv_len` crossover.
- **Lossless policy:** **`QualityLane::Lossless` is unconditionally rejected** (`LosslessExactGuard`). The unimplemented **`allow_lossless_2plane` shortcut has been removed** — there is no 2-plane opt-in bypass.
- **KV dtype & head_dim guards:** `KvDtype::Q8_0` and `KvDtype::Fp4` rejected fail-closed (`NonFp16KvForbidden`); `HD = 512` rejected (`UnsupportedHeadDim`, GRF-128 spill risk).
- **Default-OFF:** `B70_F16_KV_DPAS_DECODE` defaults to `0` (`DisabledByPolicy`); production Stage 2 promotion uses separate env gates (Part II).

### 3. Arcane Model Shape Utilization Matrix (Real Muse 1.5 Geometry)

| Model / Layer | Per-Rank `(Q / KV)` | `G` | `HD` | `M` | `Q_eff = G·M` | DPAS Tiles (`ceil(Q_eff/8)`) | XMX Util | Padding Waste | Policy Decision (Balanced/Speed, FP16 KV, `swa_window == 0`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Muse 1.5 global TP1** | `32 / 2` | `16` | `128` | `1` | `16` | `2` | **`100%`** | `0%` | **ADMIT** (`kv_len ≥ 4K`, native `HD=128`, 2 DPAS tiles @ `M=1`) |
| **Muse 1.5 global TP2** | `16 / 1` | `16` | `128` | `1` | `16` | `2` | **`100%`** | `0%` | **ADMIT** (`kv_len ≥ 4K`, native `HD=128`, 2 DPAS tiles @ `M=1`) |
| **Muse 1.5 SWA** (`swa_window > 0`) | `32 / 2` (TP1) / `16 / 1` (TP2) | `16` | `128` | `1..16` | `16..256` | `2..32` | — | — | **REJECT (`WindowedAttentionForbidden`)** for all `swa_window > 0` |
| **Qwen3.5-9B (`16/4`)** | `16 / 4` | `4` | `256` | `1` | `4` | `1` | `50.0%` | `50.0%` | Policy: deep-ctx HD=256 tiled path; **promoted in Stage 2** (`kDpasHd256MinLen = 4096`, `G % 4 == 0`) |
| **Qwen3.8-27B (`TP1 24/4`)** | `24 / 4` | `6` | `256` | `1` | `6` | `1` | `75.0%` | `25.0%` | Policy geometry admits `G=6` at `M=1` (`M=4` → `Q_eff=24`, `100%`), **but production stays on V0** (`gqa_ratio % 4 == 0` fence, see Part II) |
| **Qwen3.8-27B (`TP2 12/2`)** | `12 / 2` | `6` | `256` | `1` | `6` | `1` | `75.0%` | `25.0%` | Same `G=6` production fence — stays on V0 until `hc_key()` fence lifts |
| **Gemma-4 local (`8/4`)** | `8 / 4` | `2` | `256` | `1` | `2` | `1` | `25.0%` | `75.0%` | **REJECT** at `M=1` (`Q_eff=2 < 4` & `75%` waste); policy admits `M ≥ 4` (`Q_eff ≥ 8`) only if `G` gates pass |
| **Gemma-4 global (`HD=512`)** | `16 / 2` | `8` | `512` | `1..16` | `8..128` | `1..16` | — | — | **REJECT (`UnsupportedHeadDim`)** — GRF-128 register spill risk |

---

## Part II — Stage 2 Card-0 B70 Silicon Results

All Stage 2 numbers below come verbatim from [attn-580-stage2-steve-b70s.json](attn-580-stage2-steve-b70s.json). The **single final shipped binary SHA-256 `13b2131b2aa532ef2106d37b96cda8bdebbf9a6767370ee3395fe841214003af`** applies to Section 5 (unified binary `.ze_info`) and Sections 8–11 (live Card-0 measurements); Sections 6–7 are standalone microbenchmarks with distinct kernel inventories.

### 4. Phase 2 Production Promotion & Rollback Contract

- **Kernel & location:** `GqaSplitKPartDpas256Slice2Kernel` promoted inside [xe2_gqa_splitk.hpp](../arcane/include/kernels/attention/xe2_gqa_splitk.hpp) (`arcane/include/kernels/attention/xe2_gqa_splitk.hpp`).
- **Rollback chain:**
  - `B70_GQA_SPLITK_DPAS=0` → falls back to **E7 SLM**.
  - `B70_GQA_SPLITK_ESIMD=0` → falls back to **V0** SIMT.
- **Production eligibility & crossover (`kDpasHd256MinLen = 4096`):**
  FP16 KV, HD=256, non-Lossless, swa_window==0, first>=4096, n_heads%4==0, gqa_ratio%4==0, 64B-aligned K/V, 16B-aligned Q/part_o, <=2^24 pitch/rows (exact subset of fenced qwen35_graph.hpp hc_key(); G=6 Qwen3.5/3.8-27B stays on V0 until fence lifts).
- **Crossover batch split (Carbon P2-1 / Astra P2-01 fix):** Batches straddling 4096 (first < 4096 && last >= 4096) split at 4096 - first (xe2_gqa_splitk.hpp lines 823-837) before M > chunk_m (lines 839-850) for 0-ULP M-invariance and chunk-invariance.
- **Non-finite `V` guard (Astra P1-01 fix):** Captures compact 16B uint16_t pos_mask[BQ] from FP32 s > 0.0f before FP16 conversion so rare bad_v fallback propagates NaN/+Inf/-Inf even when FP32 weight > 0 underflows to 0 in FP16 (Astra P1-01 fix; xe2_gqa_splitk.hpp lines 670-725).
- **`G=6` fence:** `gqa_ratio % 4 == 0` excludes `G=6`, so **Qwen3.5/3.8-27B (`G=6`) stays on V0** until the fenced `qwen35_graph.hpp` `hc_key()` lifts. Qwen3.5-9B (`G=4`) is the promoted production shape.
- **Deferred P2 safety fold:** xe2_gqa_splitk.hpp lines 782-818 explicit null + s0<=SIZE_MAX-n_pos + uintptr_t wrap checks before pointer arithmetic.
- **Shootout vs production kernel:** Standalone shootout packs across M using max_end without pos_mask or bad_v; production kernel uses per-m tiles, exact row_end, scalar poison_mask, FP32 pos_mask, uint32 bad_v guard, and gates gqa_ratio%4==0.
- **Deferred non-blocking follow-up P2s (Astra v2):** `P2-01` unconditional FP32→FP16 conversion on finite `Q > 65504` (`xe2_gqa_splitk.hpp` lines 592, 648-660); `P2-02` `2^24` upper-boundary M-invariance split at `pos0 = 16777215` (lines 823-838, 860-868).
- **Next in queue:** **Muse 1.5 `HD=128`, `G=16`** (2 DPAS tiles, 100% util at `M=1`) is queued after MiniCPM-o 5.5 Vision Waves 1B..6.

### 5. Unified Binary & `.ze_info` Diff

- **Unified binary SHA-256 (dual-installed):** `13b2131b2aa532ef2106d37b96cda8bdebbf9a6767370ee3395fe841214003af`
- **Baseline binary SHA-256:** `1ebecde662e70c16649cfdeece4c1413ac43689cbba1a002eda8db666359d5b1` (`1ebecde6…`)
- **Engine build time:** `1417` s

| Metric | Baseline (`1ebecde6…`) | New (`13b2131b…`) | Delta |
| --- | ---: | ---: | ---: |
| `.ze_info` images | 73 | 74 | +1 |
| `.ze_info` kernels | 6527 | 6539 | +12 |
| `spills` | 19 | 19 | 0 |
| `private_kernels` | 17 | 17 | 0 |
| `thread_buffer_kernels` | 42 | 42 | 0 |
| `spill_kernels` added / removed | — | — | **0 / 0** |
| `resource_kernels` added / removed | — | — | **0 / 0** |

Note: Exact tuple set equality on (name, spill_bytes, spill_fill_bytes, private_bytes, scratch_bytes, thread_buffer); image_index shifted +1 due to 1 added kernel image.

### 6. Phase 1 Standalone Cold-DRAM Shootout

All **9 shootout kernels** report **0/0/0 spills / private-memory / thread_buffer** (`.ze_info` `3/9/0/0/0`). Phase 1 shootout parity: **72 FP64 checks**, `min_cos = 0.9999999884`; post-v2 `--parity-only` rerun: `min_cos = 0.9999999895`.

**Metric note:** eff_kv_GBs is effective KV bytes / ms (not necessarily achieved DRAM throughput on M=4/8 or P=4K ring < 128 MiB where L2 hits / query reuse occur). At `Muse_1.5_global_TP1` `P = 4096`, the actual ring during the shootout run was `64.1 MiB` (old 16-slot cap; committed `test_attn_580_shootout_gpu.cpp` cap raised to 32 after the run).

**Muse_1.5_global_TP1** (`H=32`, `KVH=2` → `32/2`, `G=16`, `HD=128`):

| P | M | slots | ring MiB | V0 ms | ESLM ms | DP32 ms | DP64 ms | ESLM vs V0 | DP32 vs V0 | DP64 vs V0 | Eff KV GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 1 | 16 | 64.1 | 0.1252 | 0.0755 | 0.0762 | 0.0853 | 1.658 | 1.642 | 1.468 | 55.6 |
| 4096 | 4 | 16 | 64.1 | 0.1677 | 0.1242 | 0.0551 | 0.0625 | 1.351 | 3.043 | 2.683 | 76.1 |
| 4096 | 8 | 16 | 64.1 | 0.2631 | 0.1858 | 0.0577 | 0.0678 | 1.416 | 4.56 | 3.883 | 72.7 |
| 16384 | 1 | 8 | 128.1 | 0.3126 | 0.1494 | 0.1068 | 0.0868 | 2.093 | 2.928 | 3.603 | 193.4 |
| 16384 | 4 | 8 | 128.1 | 0.5487 | 0.323 | 0.1117 | 0.0959 | 1.699 | 4.914 | 5.722 | 175.0 |
| 16384 | 8 | 8 | 128.1 | 0.9969 | 0.6194 | 0.1196 | 0.1141 | 1.61 | 8.337 | 8.74 | 147.1 |
| 32768 | 1 | 4 | 128.0 | 0.6101 | 0.2768 | 0.1821 | 0.1262 | 2.204 | 3.351 | 4.834 | 265.9 |
| 32768 | 4 | 4 | 128.0 | 1.2421 | 0.6276 | 0.1986 | 0.1514 | 1.979 | 6.253 | 8.207 | 221.7 |
| 32768 | 8 | 4 | 128.0 | 2.4141 | 1.2089 | 0.207 | 0.173 | 1.997 | 11.66 | 13.957 | 194.0 |
| 65536 | 1 | 2 | 128.0 | 1.2073 | 0.5322 | 0.3215 | 0.2022 | 2.268 | 3.755 | 5.97 | 331.8 |
| 65536 | 4 | 2 | 128.0 | 2.481 | 1.219 | 0.3511 | 0.2694 | 2.035 | 7.066 | 9.21 | 249.1 |
| 65536 | 8 | 2 | 128.0 | 4.8808 | 2.3801 | 0.376 | 0.3057 | 2.051 | 12.981 | 15.964 | 219.5 |
| 131072 | 1 | 1 | 128.0 | 2.3753 | 1.0457 | 0.6046 | 0.3415 | 2.272 | 3.928 | 6.956 | 393.1 |
| 131072 | 4 | 1 | 128.0 | 4.9212 | 2.3961 | 0.671 | 0.4741 | 2.054 | 7.334 | 10.38 | 283.1 |
| 131072 | 8 | 1 | 128.0 | 9.8009 | 4.7041 | 0.7157 | 0.5341 | 2.083 | 13.694 | 18.35 | 251.3 |

**Qwen35_27B_TP1** (`H=24`, `KVH=4` → `24/4`, `G=6`, `HD=256`):

| P | M | slots | ring MiB | V0 ms | ESLM ms | DP32 ms | DP64 ms | ESLM vs V0 | DP32 vs V0 | DP64 vs V0 | Eff KV GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 1 | 8 | 128.2 | 0.1311 | 0.0967 | 0.0908 | 0.1183 | 1.355 | 1.443 | 1.108 | 184.7 |
| 4096 | 4 | 8 | 128.2 | 0.214 | 0.2133 | 0.081 | 0.1025 | 1.003 | 2.641 | 2.088 | 207.1 |
| 4096 | 8 | 8 | 128.2 | 0.2768 | 0.2535 | 0.0733 | 0.1281 | 1.092 | 3.774 | 2.161 | 228.8 |
| 16384 | 1 | 2 | 128.1 | 0.3966 | 0.2329 | 0.1655 | 0.2005 | 1.703 | 2.396 | 1.978 | 405.5 |
| 16384 | 4 | 2 | 128.1 | 0.8091 | 0.6827 | 0.1744 | 0.2037 | 1.185 | 4.639 | 3.971 | 384.8 |
| 16384 | 8 | 2 | 128.1 | 1.1857 | 0.9985 | 0.1859 | 0.2818 | 1.187 | 6.379 | 4.208 | 361.0 |
| 32768 | 1 | 1 | 128.0 | 0.7565 | 0.4323 | 0.2704 | 0.3099 | 1.75 | 2.798 | 2.441 | 496.4 |
| 32768 | 4 | 1 | 128.0 | 1.6197 | 1.4543 | 0.2887 | 0.3181 | 1.114 | 5.61 | 5.092 | 464.9 |
| 32768 | 8 | 1 | 128.0 | 2.5143 | 2.1181 | 0.3187 | 0.472 | 1.187 | 7.889 | 5.327 | 421.2 |
| 65536 | 1 | 1 | 256.0 | 1.5092 | 0.759 | 0.4907 | 0.5381 | 1.988 | 3.075 | 2.805 | 547.0 |
| 65536 | 4 | 1 | 256.0 | 3.1824 | 2.8533 | 0.5239 | 0.5375 | 1.115 | 6.074 | 5.921 | 512.4 |
| 65536 | 8 | 1 | 256.0 | 4.7134 | 4.192 | 0.592 | 0.8793 | 1.124 | 7.961 | 5.36 | 453.4 |
| 131072 | 1 | 1 | 512.0 | 2.6982 | 1.4884 | 0.9378 | 1.006 | 1.813 | 2.877 | 2.682 | 572.5 |
| 131072 | 4 | 1 | 512.0 | 6.3441 | 5.8848 | 1.0153 | 0.9915 | 1.078 | 6.248 | 6.398 | 541.5 |
| 131072 | 8 | 1 | 512.0 | 9.4954 | 8.8718 | 1.1449 | 1.6614 | 1.07 | 8.293 | 5.715 | 468.9 |

**Qwen35_9B_TP1** (`H=16`, `KVH=4` → `16/4`, `G=4`, `HD=256`):

| P | M | slots | ring MiB | V0 ms | ESLM ms | DP32 ms | DP64 ms | ESLM vs V0 | DP32 vs V0 | DP64 vs V0 | Eff KV GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 1 | 8 | 128.2 | 0.1117 | 0.0907 | 0.077 | 0.102 | 1.231 | 1.451 | 1.095 | 218.0 |
| 4096 | 4 | 8 | 128.2 | 0.1279 | 0.107 | 0.0705 | 0.091 | 1.196 | 1.814 | 1.406 | 238.0 |
| 4096 | 8 | 8 | 128.2 | 0.1972 | 0.1519 | 0.07 | 0.091 | 1.298 | 2.817 | 2.166 | 239.7 |
| 16384 | 1 | 2 | 128.1 | 0.4084 | 0.2189 | 0.1578 | 0.1923 | 1.866 | 2.589 | 2.124 | 425.4 |
| 16384 | 4 | 2 | 128.1 | 0.4094 | 0.2931 | 0.1652 | 0.1955 | 1.397 | 2.479 | 2.094 | 406.4 |
| 16384 | 8 | 2 | 128.1 | 0.8161 | 0.5285 | 0.1833 | 0.2156 | 1.544 | 4.451 | 3.786 | 366.1 |
| 32768 | 1 | 1 | 128.0 | 0.7499 | 0.4042 | 0.2671 | 0.308 | 1.856 | 2.807 | 2.435 | 502.4 |
| 32768 | 4 | 1 | 128.0 | 0.86 | 0.5783 | 0.2804 | 0.3145 | 1.487 | 3.067 | 2.735 | 478.7 |
| 32768 | 8 | 1 | 128.0 | 1.7074 | 1.1314 | 0.3028 | 0.3369 | 1.509 | 5.639 | 5.068 | 443.3 |
| 65536 | 1 | 1 | 256.0 | 1.4892 | 0.7111 | 0.4861 | 0.5268 | 2.094 | 3.064 | 2.827 | 552.2 |
| 65536 | 4 | 1 | 256.0 | 1.5878 | 1.1184 | 0.5052 | 0.5348 | 1.42 | 3.143 | 2.969 | 531.4 |
| 65536 | 8 | 1 | 256.0 | 3.1796 | 2.0986 | 0.559 | 0.5585 | 1.515 | 5.688 | 5.693 | 480.6 |
| 131072 | 1 | 1 | 512.0 | 2.6629 | 1.3976 | 0.9332 | 0.9991 | 1.905 | 2.853 | 2.665 | 575.3 |
| 131072 | 4 | 1 | 512.0 | 3.2154 | 2.2472 | 0.9597 | 0.9884 | 1.431 | 3.35 | 3.253 | 559.4 |
| 131072 | 8 | 1 | 512.0 | 7.0365 | 4.7539 | 1.1499 | 1.0367 | 1.48 | 6.119 | 6.788 | 517.9 |

### 7. Short-Context Crossover Probe & Zero-`thread_buffer` Poison-Mask Optimization

**Qwen3.5-9B crossover probe** (`kDpasHd256MinLen = 4096`; probe `.ze_info` `2/4/0/0/0`):

| P | V0 ms | E7 ms | DPAS (guarded first probe) ms | DP vs E7 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.0367 | 0.0278 | 0.0334 | 0.83 |
| 256 | 0.0469 | 0.0289 | 0.0332 | 0.868 |
| 512 | 0.0481 | 0.0307 | 0.035 | 0.878 |
| 1024 | 0.0516 | 0.0347 | 0.0387 | 0.895 |
| 2048 | 0.0585 | 0.0428 | 0.0468 | 0.915 |
| 4096 | 0.1094 | 0.0743 | 0.0723 | 1.027 |
| 16384 | 0.4518 | 0.2477 | 0.2082 | 1.19 |
| 65536 | 1.3308 | 0.7065 | 0.5561 | 1.27 |

`DPAS` beats `V0` at every measured point below 4K, while **`E7` beats `DPAS`** below 4K (`0.83x–0.915x`); `DPAS` first beats `E7` at **`P = 4096` (`1.027x`)**, directly justifying **`kDpasHd256MinLen = 4096`** against `E7`.

**Zero-`thread_buffer` poison-mask 64K optimization** (`zeinfo` `2/4/0/0/0`):

| Variant | 64K latency (ms) |
| --- | ---: |
| `M0_ung` | `0.3817` |
| `M2_sm` | `0.3946` |
| `M1_full` | `0.4461` |

### 8. Live Card-0 `Qwen3.5-9B-Q8_0.gguf` Unprofiled Balanced 3-Way ABBA (Final SHA `13b2131b…`)

Model: `Qwen3.5-9B-Q8_0.gguf`, mode **Balanced**, unprofiled, ABBA order (`V0 → E7 → DPAS → DPAS → E7 → V0`), `48` generated tokens per run, **exact same final binary SHA-256 `13b2131b2aa532ef2106d37b96cda8bdebbf9a6767370ee3395fe841214003af`**.

| P (ctx) | V0 ms/tok | V0 tok/s | E7 ms/tok | E7 tok/s | DPAS ms/tok | DPAS tok/s | DPAS vs V0 | DPAS vs E7 | exact_v0 / e7 / rep | tokens SHA-16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 4861 (6912) | 17.484 | 57.195 | 16.9539 | 58.983 | 16.9127 | 59.127 | 1.0338 (-3.27%) | 1.0024 (-0.24%) | true / true / true | `fbc1da63b81734df` |
| 16201 (18432) | 19.7377 | 50.665 | 17.9347 | 55.758 | 17.5272 | 57.054 | 1.1261 (-11.2%) | 1.0232 (-2.27%) | true / true / true | `1599d212cdcd66c6` |
| 32768 (34816) | 23.1406 | 43.214 | 19.4762 | 51.344 | 18.5085 | 54.029 | 1.2503 (-20.02%) | 1.0523 (-4.97%) | true / true / true | `20e6ef3756639d71` |
| 65536 (67584) | 29.4632 | 33.941 | 22.2043 | 45.036 | 20.2426 | 49.401 | 1.4555 (-31.3%) | 1.0969 (-8.83%) | true / true / true | `2c80935e2ee152f4` |
| 131072 (133120) | 42.3141 | 23.633 | 27.5613 | 36.283 | 23.6993 | 42.195 | 1.7855 (-43.99%) | 1.163 (-14.01%) | true / true / true | `39039d2b2cb43430` |

All 6 ABBA runs per context length emit **bit-identical 48-token sequences** (full raw 48-token arrays saved in [attn-580-stage2-steve-b70s.json](attn-580-stage2-steve-b70s.json)).

### 9. Live Profiled 64K Attention Stage Attribution (Final SHA `13b2131b…`)

Profiled at 64K (`steps=23 tokens=23` profiled decode steps; `24` total generated tokens including the prompt/prefill first token, `114.0` launches/step, all three arms share `tokens_sha16` `4128447afc6b5669`):

| Arm | `attn` ms/step | `attn` share | Wall ms/step | `ms_per_tok` | `attn` speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 | 14.701 | 47.4% | 31.014 | 30.3158 | 1.0x |
| E7 | 7.092 | 30.13% | 23.543 | 23.16 | `2.0729x` vs V0 |
| **DPAS** | **5.127** | **23.78%** | 21.555 | 21.2525 | **`2.8674x` vs V0 / `1.3833x` vs E7** |

### 10. Live Lossless-Untouched Check (Final SHA `13b2131b…`)

At `P = 4861` in **Lossless** mode (DPAS forced off vs default-on): `attn` **2.443 ms/step (11.54%)** vs **2.433 ms/step (11.48%)**, `wall` `21.175` vs `21.19 ms/step`, `exact_tok = True`, `sha16 = afbd1f1f6c8dfd09`.

### 11. Live Cross-Mode `hc_key()` Isolation Proof (Final SHA `13b2131b…`)

Same final binary SHA-256 `13b2131b…` (`no_cross_mode_hit = True`, `same_mode_hit = True`, `exact_vs_fresh = True`):

| Step / Mode | Verbatim `@@FED` line | `toks` |
| --- | --- | --- |
| `BAL` (Balanced) | `@@FED 257 82 358.30 restored=0 eval=257 restore_ms=0.00` | `[82, 220, 197, 320]` |
| Fresh `Lossless` (`fresh_ll`) | `@@FED 257 82 334.15 restored=0 eval=257 restore_ms=0.00` | `[82, 220, 197, 320]` |
| `LL_AFTER_BAL` (no cross-mode hit) | `@@FED 257 82 195.22 restored=0 eval=257 restore_ms=0.00` | `[82, 220, 197, 320]` |
| `LL_SAME_MODE_HIT` (same-mode hit) | `@@FED 257 82 4.72 restored=257 eval=0 restore_ms=4.71` | `[82, 220, 197, 320]` |

### 12. Standalone CPU / Sanitizer / GPU Test Summary (7/7 PASS, post-P1-01+P2-01)

| Test | Checks / Cases | Failures / Status | Sanitizers / `.ze_info` (`img/kern/spill/priv/tb`) | Notes |
| --- | --- | --- | --- | --- |
| `test_f16_kv_dpas_decode_policy_580_cpu` | 38 checks | 0 failures | `ASan+UBSan -Werror + TSan (setarch -R)` |  |
| `test_ikc_phase0b_gqa_splitk_cpu` | 41275 checks | 0 failures | `ASan+UBSan -Werror` |  |
| `test_minicpmo55_stage2_cpu` | 9 tests | ok = True | `CPU` |  |
| `test_gqa_splitk_esimd256_gpu` | 637 checks | 0 failures | `3/8/0/0/0` | includes Astra P1-01 score-delta-20 FP16-underflow V=NaN/+Inf/-Inf in both D-slices (d=3,128,255), P2-01 4096 straddle pos0={4093,4094,4095} x M=8 chunked==unchunked & serial==batch 0-ULP, strict all_finite |
| `test_gqa_splitk_nan_merge_gpu` | 307321 checks | 0 failures | `3/11/0/0/0` | includes valid single & two-split +Inf exact softmax limit (0.75f / 0.625f), per-head -Inf finite, clean_swa==0.25f before expired SWA boundary t=384 bit-exact memcmp==0 |
| `test_ikc_phase0b_gqa_splitk_overlap_gpu` | 70 cases / 5174 checks | 0 failures | `3/11/0/0/0` |  |
| `test_attn_580_shootout_gpu_parity_only` | 72 shootout / parity | passed = True | `3/9/0/0/0` | min_cos v2=0.9999999895, phase1=0.9999999884 |

### 13. Transparent Fault Accounting

- **Full case-insensitive regex filter:** `xe.*fault|pagefault|catastrophic|ban|reset failed|engine reset|gpu hang|page fault`

| Window / Phase | PRE | POST | DIFF | Disclosure |
| --- | ---: | ---: | ---: | --- |
| Standalone GPU tests (post-P1-01+P2-01) | 4542 | 4542 | **0** | Clean across all standalone GPU tests |
| Live v2 single-SHA (`13b2131b…`) | 4542 | 4542 | **0** | Clean single-binary live ABBA + prof64k + Lossless + `hc_key()` |
| Earlier v1 Part 1 (`87f54b54…`, `task-4694`) | 4509 | 4542 | +33 | Earlier v1 (87f54b54…) task-4694 completed P=4861..65536 cleanly with 0 faults, then hit timeout 900 at 12:10:17 mid-131K V0 prefill; SIGTERM teardown triggered an xe Engine reset (4509 -> 4542, +33). Clean rerun and final v2 single-SHA 13b2131b… run both had 0 faults (4542 -> 4542, DIFF=0). |

