# Wave-25E Code-Swarm Results — DeepSeek-V4.1-Flash-1214 Wide `s8`/`s16` Kernel Rocket (6x Intel Arc Pro B70)

- **Generated (UTC):** `2026-12-21T10:35:20Z`
- **Engine SHA-256:** `8f4d82b5961a95c147379420b825a794e4fab12d6bd651ea9df970e4dab871e5`
- **`.ze_info` Spill Audit:** `images=61 kernels=4788 spills=6 private_kernels=21 thread_buffer_kernels=33 new_or_changed=[]` (`+49` new zero-spill kernels, `0` new/changed spills or thread buffers)
- **Live 6x B70 Parity Gate:** `DSV41_W25D_WIDE_0ULP_PASS=1` (`s1/s8/s16`, `WR` LCP `1500/1500` in `5.64 ms`, `min_free_gib`: `s1=5.033`, `s8=4.894`, `s16=4.781 GiB`)
- **Configs Verified:** `9` | **Cells Verified:** `25` | **Errors:** `0` | **Total New GPU Faults:** `0`

## Changes Shipped in Wave-25E
1. **Batched Multi-Slot Wide MLA Attention + Lightning Top-K (`xe2_dsv41_wide_attn.hpp`, commit `4874c9dc36`, Card 5):** Replaced per-row `M=1` loops with `StageWindowWideEsimdKernel`, `GroupedMlaDpasWideKernel` (incl. Split-K + fused FP16 pack), `UpdateRingWideEsimdKernel`, `TiledMlaWideKernel` (`0-ULP` Lossless), and `Topk{Dedup,Scalar,Fast,Dpas,Merge}WideKernel` (`2,328` `0-ULP` checks, `28/28` wide kernels `0` spill/private/thread_buffer; DPAS MLA `3.95x-6.51x`, Lossless MLA `1.93x-1.97x`, Top-K `9.41x-12.66x`).
2. **Single-Weight-Read `M = 9..16` Zero-Spill Balanced Dense Kernels (`deepseek41_unsloth_bal_m16.hpp`, Card 4):** All 9 families (5 `Q8_0_P` + 4 `Q6_K`, `21/21` instantiations, `0` ocloc spill warnings on `26.22` & `26.44`, `0` thread buffers): lazy Q6_K activation loads + NT1 GEMM (`138/138` parity cases, `20,658,176` values `max_ulp=0`, SwiGLU `0/230,400` FP16 ULP, `1.56x-2.38x` cold ABBA + `1.60x-2.11x` FP16 handoffs).
3. **`matmul_f32_f32acc` Crossover Fix (`xe2_dsv41_attn.hpp`):** Card-4 ABBA proved `dpas_balanced` at `M=16` was `2.80x` slower on `router` (`126.4 vs 45.1 us`), `2.53x` slower on `comp_kv_gate`, `5.49x` slower on `idx_proj`, and `3.08x` slower on `idx_k`, while `2.04x` faster on `idx_q_b`. Updated gate to `(N >= 1024 || M >= 64 || (M >= 33 && N >= 384))` (`dpas_balanced=false` Lossless unchanged).
4. **Graph Wiring & Sizing Fixes (`deepseek41_graph.hpp`):** Enabled `wide_attn_batch=1` and `unsloth_bal_m16=1`, resized `rk.win_scratch` to `max(kSwa+M, wide_slots_*kSwa)*kHeadDim`, and kept preflight `min_chunk >= wide_slots_` for `rk.sel_cap`.
5. **Arch-Aware `B70_WIDE_PREFILL_CHUNK=512` Default for `deepseek41` (`universal_server.py`):** Verified `+17.5%` output / `+27.4%` prefill / `-24.2%` TTFT at 8K and `+6.4% to +7.4%` indep output at 2K with `0` errors / `0` faults.

## Executive Wave-25D -> Wave-25E Comparison (Peak Cell per Base Config, `chunk=256`)

| Config | Peak Cell (wl / prompt / C) | W25D Out | W25E Out | Delta | W25D Steady | W25E Steady | W25D PF | W25E PF | W25D ITL ms | W25E ITL ms | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s16_balanced_2k` | `shared_prefix / 2048 / C=32` | 142.0 | **208.5** | **+46.8%** | 145.4 | 216.2 | 1,522.1 | **2,062.9** | 93.6 | **56.3** | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_8k` | `shared_prefix / 8192 / C=16` | 62.9 | **86.3** | **+37.3%** | 114.3 | 205.6 | 3,327.2 | **3,335.4** | 124.3 | **58.1** | 0 | 0 |
| `dsv41_iq2_1x6_s16_lossless_2k` | `shared_prefix / 2048 / C=32` | 53.2 | **69.0** | **+29.8%** | 55.1 | 72.5 | 556.2 | **675.7** | 238.0 | **167.7** | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `shared_prefix / 2048 / C=32` | 135.6 | **164.9** | **+21.6%** | 138.6 | 169.6 | 1,096.2 | **1,291.1** | 49.2 | **38.4** | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_8k` | `shared_prefix / 8192 / C=16` | 63.5 | **77.2** | **+21.6%** | 96.5 | 129.5 | 2,321.9 | **2,554.3** | 60.5 | **39.9** | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `shared_prefix / 2048 / C=16` | 47.4 | **61.5** | **+29.8%** | 50.3 | 67.1 | 436.3 | **591.0** | 135.7 | **93.4** | 0 | 0 |
| `dsv41_iq2_1x6_s8_speed_2k` | `shared_prefix / 2048 / C=32` | 140.7 | **173.0** | **+22.9%** | 143.8 | 177.8 | 1,132.2 | **1,340.7** | 47.7 | **36.9** | 0 | 0 |

## Live `B70_DSV41_BLOCK_PROFILE=1` Before-vs-After (`P=128`)

| Profile | W25D ms/step | W25E ms/step | Speedup | W25D tok/s | W25E tok/s | `mla_attn_s` | `select_topk_s` | `router_top6_s` | `wo_ab_s` | `qkv_proj_s` | `shexp_s` | `commit_src_s` | `ep_moe_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s8 balanced P=128 steps=64` | 57.54 | **44.90** | **1.28x** | 139.0 | **178.2** | 0.970 -> **0.267** (3.63x) | 0.192 -> **0.112** (1.71x) | 0.149 -> **0.148** (1.00x) | 0.718 -> **0.747** (0.96x) | 0.600 -> **0.618** (0.97x) | 0.295 -> **0.291** (1.01x) | 0.039 -> **0.039** (1.00x) | 2.152 -> **2.188** (0.98x) |
| `s16 balanced P=128 steps=64` | 86.16 | **45.80** | **1.88x** | 185.7 | **349.3** | 1.804 -> **0.377** (4.78x) | 0.360 -> **0.131** (2.75x) | 0.433 -> **0.233** (1.86x) | 1.354 -> **0.964** (1.41x) | 1.066 -> **0.789** (1.35x) | 0.577 -> **0.507** (1.14x) | 0.102 -> **0.068** (1.50x) | 2.292 -> **2.322** (0.99x) |
| `s8 lossless P=128 steps=32` | 84.94 | **82.40** | **1.03x** | 94.2 | **97.1** | 0.814 -> **0.779** (1.05x) | 0.129 -> **0.080** (1.61x) | 0.113 -> **0.113** (1.00x) | 1.292 -> **1.295** (1.00x) | 0.903 -> **0.904** (1.00x) | 0.633 -> **0.637** (0.99x) | 0.037 -> **0.038** (0.98x) | 2.425 -> **2.426** (1.00x) |

## `B70_WIDE_PREFILL_CHUNK` A/B (`s16 balanced`, `chunk=256` vs `chunk=512`)

| Prompt / Workload / C | `chunk=256` Out | `chunk=512` Out | Delta | `chunk=256` PF | `chunk=512` PF | PF Delta | Hit% (256->512) | TTFT p50 ms (256->512) | Err | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 / `independent` / C=16 | 95.9 | **102.0** | **+6.4%** | 1,033.5 | **1,138.6** | **+10.2%** | 0.0% -> 0.0% | 25,954 -> **23,750** | 0 | 0 |
| 2048 / `independent` / C=32 | 95.7 | **102.8** | **+7.4%** | 812.0 | **885.5** | **+9.1%** | 0.0% -> 0.0% | 37,428 -> **31,607** | 0 | 0 |
| 2048 / `shared_prefix` / C=16 | 199.4 | **201.6** | **+1.1%** | 4,187.1 | **4,230.6** | **+1.0%** | 82.0% -> 82.0% | 3,730 -> **3,636** | 0 | 0 |
| 2048 / `shared_prefix` / C=32 | 208.5 | **205.8** | **-1.3%** | 2,062.9 | **2,075.6** | **+0.6%** | 84.9% -> 84.9% | 9,683 -> **8,265** | 0 | 0 |
| 8192 / `shared_prefix` / C=16 | 86.3 | **101.4** | **+17.5%** | 3,335.4 | **4,248.9** | **+27.4%** | 69.2% -> 74.5% | 30,478 -> **23,110** | 0 | 0 |

## Full Per-Cell Comparison (Wave-25D -> Wave-25E)

| Config | Workload | Prompt | C | OK/Tot | W25D Out | W25E Out | Delta | Steady E | Prefill E | Hit % | TTFT p50 ms (D->E) | ITL p50 ms (D->E) | Tasks/min | VRAM GiB | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s16_balanced_2k` | `independent` | 2048 | 16 | 16/16 | 79.5 | **95.9** | +20.6% | 166.4 | 1,033.5 | 0.0% | 25,438->25,954 | 94.3->57.0 | 22.5 | 27.147 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k` | `independent` | 2048 | 32 | 32/32 | 78.2 | **95.7** | +22.3% | 121.5 | 812.0 | 0.0% | 40,983->37,428 | 94.1->56.7 | 22.4 | 27.147 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k` | `shared_prefix` | 2048 | 16 | 16/16 | 141.3 | **199.4** | +41.2% | 215.0 | 4,187.1 | 82.0% | 3,570->3,730 | 89.4->55.8 | 48.2 | 27.147 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k` | `shared_prefix` | 2048 | 32 | 32/32 | 142.0 | **208.5** | +46.8% | 216.2 | 2,062.9 | 84.9% | 13,873->9,683 | 93.6->56.3 | 49.9 | 27.147 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k_c512` | `independent` | 2048 | 16 | 16/16 | n/a | **102.0** | n/a | 151.0 | 1,138.6 | 0.0% | 23,750 | 56.9 | 23.9 | 27.146 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k_c512` | `independent` | 2048 | 32 | 32/32 | n/a | **102.8** | n/a | 123.3 | 885.5 | 0.0% | 31,607 | 56.6 | 24.1 | 27.146 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k_c512` | `shared_prefix` | 2048 | 16 | 16/16 | n/a | **201.6** | n/a | 216.9 | 4,230.6 | 82.0% | 3,636 | 55.7 | 48.2 | 27.146 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k_c512` | `shared_prefix` | 2048 | 32 | 32/32 | n/a | **205.8** | n/a | 213.0 | 2,075.6 | 84.9% | 8,265 | 56.0 | 50.5 | 27.146 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_8k` | `shared_prefix` | 8192 | 16 | 16/16 | 62.9 | **86.3** | +37.3% | 205.6 | 3,335.4 | 69.2% | 32,209->30,478 | 124.3->58.1 | 20.2 | 27.147 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_8k_c512` | `shared_prefix` | 8192 | 16 | 16/16 | n/a | **101.4** | n/a | 180.3 | 4,248.9 | 74.5% | 23,110 | 57.9 | 23.8 | 27.147 | 0 | 0 |
| `dsv41_iq2_1x6_s16_lossless_2k` | `shared_prefix` | 2048 | 16 | 16/16 | 52.4 | **66.0** | +25.8% | 72.9 | 1,306.8 | 82.0% | 12,174->12,521 | 237.3->167.5 | 15.8 | 27.163 | 0 | 0 |
| `dsv41_iq2_1x6_s16_lossless_2k` | `shared_prefix` | 2048 | 32 | 32/32 | 53.2 | **69.0** | +29.8% | 72.5 | 675.7 | 84.9% | 39,356->27,677 | 238.0->167.7 | 16.6 | 27.163 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `independent` | 2048 | 8 | 8/8 | 79.1 | **89.4** | +13.1% | 176.6 | 1,085.0 | 0.0% | 12,200->12,264 | 49.4->38.4 | 21.0 | 26.977 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `independent` | 2048 | 16 | 16/16 | 76.5 | **86.0** | +12.4% | 106.2 | 778.3 | 0.0% | 19,243->22,463 | 49.3->38.5 | 20.1 | 26.977 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `independent` | 2048 | 32 | 32/32 | 76.1 | **85.4** | +12.2% | 94.8 | 672.6 | 0.0% | 47,698->41,858 | 49.4->38.5 | 20.0 | 26.977 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `shared_prefix` | 2048 | 8 | 8/8 | 104.4 | **151.4** | +45.0% | 173.8 | 4,101.2 | 79.0% | 5,121->2,731 | 49.0->38.4 | 35.5 | 26.977 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `shared_prefix` | 2048 | 16 | 16/16 | 133.6 | **161.0** | +20.5% | 170.3 | 1,629.7 | 82.0% | 7,141->7,475 | 48.0->38.3 | 38.6 | 26.977 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `shared_prefix` | 2048 | 32 | 32/32 | 135.6 | **164.9** | +21.6% | 169.6 | 1,291.1 | 84.9% | 22,418->17,970 | 49.2->38.4 | 39.4 | 26.980 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_8k` | `shared_prefix` | 8192 | 16 | 16/16 | 63.5 | **77.2** | +21.6% | 129.5 | 2,554.3 | 69.2% | 35,731->31,362 | 60.5->39.9 | 18.1 | 26.977 | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `independent` | 2048 | 8 | 8/8 | 23.3 | **26.3** | +12.9% | 72.0 | 263.9 | 0.0% | 49,770->51,666 | 137.1->94.4 | 6.2 | 26.994 | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `independent` | 2048 | 16 | 16/16 | 22.8 | **25.5** | +11.9% | 33.6 | 215.3 | 0.0% | 85,865->83,683 | 136.8->94.1 | 6.0 | 26.994 | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `shared_prefix` | 2048 | 8 | 8/8 | 35.4 | **55.8** | +57.7% | 69.1 | 1,190.5 | 79.0% | 18,903->9,934 | 136.9->94.2 | 13.1 | 26.994 | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `shared_prefix` | 2048 | 16 | 16/16 | 47.4 | **61.5** | +29.8% | 67.1 | 591.0 | 82.0% | 28,202->19,922 | 135.7->93.4 | 14.7 | 26.994 | 0 | 0 |
| `dsv41_iq2_1x6_s8_speed_2k` | `shared_prefix` | 2048 | 16 | 16/16 | 137.9 | **162.7** | +18.0% | 172.2 | 1,692.0 | 82.0% | 6,718->5,742 | 46.6->36.7 | 40.4 | 26.977 | 0 | 0 |
| `dsv41_iq2_1x6_s8_speed_2k` | `shared_prefix` | 2048 | 32 | 32/32 | 140.7 | **173.0** | +22.9% | 177.8 | 1,340.7 | 84.9% | 23,517->18,382 | 47.7->36.9 | 40.8 | 26.980 | 0 | 0 |
