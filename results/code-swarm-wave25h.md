# Code-Swarm Benchmark Report — Wave-25H (DeepSeek-V4.1 `s32` + Qwen4 `s8` DF2 PLE Anchor Prefetch + Staggered 6-Replica Load)

- **Generated (UTC):** `2026-12-21T14:39:58Z`
- **Track A Commit (already pushed):** `d2d4fedd35` (`qwen4_graph.hpp` wide DF2/MTP PLE anchor prefetch)
- **Installed Binary SHA-256:** `29fd085fbf2e0a8b377b22e1263eae7ecefbf344e4251b873c9ffca930c6e710` (`arcane/build/b70_engine` == `~/.local/bin/b70_engine`)
- **ELF `.ze_info` Audit:** `images=61 kernels=4840 (+0) spills=6 private_kernels=21 thread_buffer_kernels=33 new_or_changed=[]`
- **Carbon Pro Audit (`37d6bf8a`):** `CLEAN` (`0 P0, 0 P1, 6 minor P2`)
- **Live Parity Gates:**
  - **`QWEN4_S8_DF2_PLE_PREFETCH_0ULP_PASS`:** `872/872` emitted tokens 100% bit-exact (`slots=8`, incl. `max_new=1` anchor-only)
  - **`DSV41_W25H_S32_LOSS_PARITY`:** `slots 0/15/16/31 == s1 seq0..3` (`16/16, 16/16, 16/16, 3/3`), `VRAM=161.44 GiB`, `min_free=4.503 GiB/card`, `30/30` P2P
  - **`DSV41_W25H_S32_WR_SLOT31_0ULP_PASS`:** `WR29: 0 0 -> WR30: 0 1500 -> WR31: 1500 0 5.69 ms`, `nt_cold=15 == nt_hit=15`
- **Showcase Summary:** `9` configs | `19` cells | `0` errors | `0` `earlyoom` kills | **`0` new GPU faults** (`dmesg` `1664 <= 1676` baseline)
- **Machine-Readable Data:** [`results/code-swarm-wave25h.json`](code-swarm-wave25h.json)

## 1. Changes Shipped in Wave-25H
1. **Track A — Qwen4 Wide DF2/MTP PLE Anchor Prefetch (`d2d4fedd35`, Codex Astra 6.3 `high`):** Prefetches active anchor PLE rows during DFlash-2 & MTP drafting, drains safely on exceptions, scatters in reverse order, overlaps suffix-only reads with early target layers (`B70_QWEN4_WIDE_DF2_PLE_PREFETCH=0|1`, `10,202` ASan/UBSan cases PASS).
2. **Track B — DeepSeek-V4.1 `kMaxWideSlots=32` + `B70_DSV41_BAL_M16_CHUNK=1` (Claude Opus 5.5 `high`):** Descriptor slicing (`kKernelMaxSlots=16`, `WideAttnSlots=512 B`, `WideTopkSlots=832 B`, `WidePositions=144 B`), cross-slice overlap validation, and dual-chunk `M=17..32` Balanced dispatch (`qkv`, `wq_b`+RoPE, `shexp` `Q8_0_P`). Host tests `W25D`/`W25H`/`W25E` ALL PASS (`slicing=2128`, `dispatch=2496`).
3. **Track C — Server/CLI/RAM Safety (`universal_server.py`, `b70_engine.cpp`, `bench_code_swarm.py`):** `DEEPSEEK41_MAX_SLOTS=32`, `_replica_load_workers()` auto-capping concurrent replica loads to `2` when `MemAvailable < 12 GiB` (`1` when `< 6 GiB`), `kv_str` lambda for single-prompt `DECODE [kv=...]`, and `175/175` Python + `24/24` CLI tests PASS.

## 2. DeepSeek-V4.1-Flash-1214 `1×6` Showcase (`s16` W25E → `s32` W25H)

| Config | Workload | Prompt | C | OK/Tot | W25E `s16` Out | W25H `s32` Out | Delta | Steady | W25E PF | W25H PF | Hit % | TTFT p50 (E→H) ms | ITL p50/p95 ms | VRAM GiB | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1809 | 16 | 16/16 | 102.0 | **103.1** | **+1.1%** | 153.0 | 1,138.6 | **1,139.2** | 0.0% | 23,750→22,518 | 57.0/58.7 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1846 | 32 | 32/32 | 102.8 | **105.5** | **+2.6%** | 156.9 | 885.5 | **1,122.2** | 0.0% | 31,607→47,825 | 102.8/251.8 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1867 | 64 | 64/64 | n/a | **104.2** | new | 124.6 | n/a | **899.3** | 0.0% | 60,791 | 102.5/482.1 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1517 | 16 | 16/16 | 201.6 | **203.9** | **+1.2%** | 218.2 | 4,230.6 | **4,173.2** | 81.6% | 3,636→3,446 | 56.4/58.0 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1563 | 32 | 32/32 | 205.8 | **221.4** | **+7.6%** | 229.9 | 2,075.6 | **4,399.7** | 84.5% | 8,265→6,073 | 101.5/318.7 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1958 | 64 | 64/64 | n/a | **228.4** | new | 233.3 | n/a | **2,706.4** | 88.5% | 16,714 | 102.0/357.2 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | `shared_prefix` | 7076 | 16 | 16/16 | 101.4 | **113.3** | **+11.8%** | 171.9 | 4,248.9 | **5,270.2** | 80.0% | 23,110→19,481 | 58.2/60.0 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | `shared_prefix` | 7500 | 32 | 32/32 | n/a | **127.1** | new | 189.9 | n/a | **6,238.9** | 83.9% | 33,398 | 105.6/247.1 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_lossless_2k` | `shared_prefix` | 1563 | 32 | 32/32 | 69.0 | **73.5** | **+6.5%** | 77.2 | 675.7 | **1,396.3** | 84.5% | 27,677→19,476 | 309.6/951.6 | 27.501 | 0 | 0 |
| `dsv41_iq2_1x6_s32_lossless_8k` | `shared_prefix` | 7076 | 16 | 16/16 | n/a | **31.7** | new | 54.7 | n/a | **1,306.5** | 80.0% | 80,659 | 170.3/173.1 | 27.501 | 0 | 0 |

## 3. `6× B70 EP=6` DeepSeek-V4.1 `B70_DSV41_BLOCK_PROFILE=1` Breakdown

| Profile | Decode med ms | Agg tok/s | Forward s | `ep_moe_s` | `wo_ab_s` | `qkv_proj_s` | `handoff_engram_s` | `shexp_s` | `mla_attn_s` | `hc_norm_s` | `router_top6_s` | `select_topk_s` | `head_s` | `commit_src_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s16 balanced (CHUNK=1)` | 54.66 | **292.7** | 4.365 | 1.894 (43.4%) | 0.627 (14.4%) | 0.546 (12.5%) | 0.352 (8.1%) | 0.261 (6.0%) | 0.230 (5.3%) | 0.188 (4.3%) | 0.115 (2.6%) | 0.069 (1.6%) | 0.057 (1.3%) | 0.025 (0.6%) |
| `s32 balanced (CHUNK=0)` | 96.63 | **331.2** | 7.655 | 3.029 (39.6%) | 1.265 (16.5%) | 1.051 (13.7%) | 0.635 (8.3%) | 0.501 (6.5%) | 0.378 (4.9%) | 0.318 (4.2%) | 0.213 (2.8%) | 0.114 (1.5%) | 0.102 (1.3%) | 0.049 (0.6%) |
| `s32 balanced (CHUNK=1)` | 94.23 | **339.6** | 7.543 | 3.024 (40.1%) | 1.281 (17.0%) | 0.969 (12.8%) | 0.623 (8.3%) | 0.488 (6.5%) | 0.353 (4.7%) | 0.324 (4.3%) | 0.213 (2.8%) | 0.114 (1.5%) | 0.106 (1.4%) | 0.049 (0.6%) |
| `s32 lossless (CHUNK=1)` | 229.52 | **139.4** | 19.193 | 6.815 (35.5%) | 3.834 (20.0%) | 2.815 (14.7%) | 1.060 (5.5%) | 2.105 (11.0%) | 1.486 (7.7%) | 0.319 (1.7%) | 0.285 (1.5%) | 0.173 (0.9%) | 0.227 (1.2%) | 0.073 (0.4%) |

- **`BAL_M16_CHUNK=1` effect (`s32 balanced`):** `decode_med_ms` `96.63 → 94.23 ms` (`331.2 → 339.6 tok/s`, **`+2.5%`**), `qkv_proj_s` `1.051 → 0.969 s` (`-7.8%`), `mla_attn_s` `0.378 → 0.353 s` (`-6.6%`), `shexp_s` `0.501 → 0.488 s` (`-2.5%`).
- **Wave-25I Priority Corrections (Measured vs Pre-Profile Guess):** `head_s` (`lm_head`) is only **`1.4%`** (`0.106 s` of `7.543 s`) — NOT the #1 bottleneck. Real top `s32 balanced` buckets are **`ep_moe_s` (`40.1%`, `3.024 s`)**, **`wo_ab_s` (`17.0%`, `1.281 s`)**, **`qkv_proj_s` (`12.8%`, `0.969 s`)**, **`handoff_engram_s` (`8.3%`, `0.623 s`)**, and **`shexp_s` (`6.5%`, `0.488 s`)**.

## 4. Qwen4-35B-A3B XeBit4 `6×1` Showcase (W25C → W25H, `B70_WIDE_SLOT_CTX=16384`)

Staggered `_replica_load_workers()` (2 concurrent loads when `MemAvailable < 12 GiB`) kept host RAM around `5.1 GiB` available with **0 `earlyoom` kills** and default `B70_HOST_CACHE_MB` (`448 MiB/replica`).

| Config | Workload | Prompt (C→H) | C | OK/Tot | W25C Out | W25H Out | Delta | Steady (C→H) | W25C PF | W25H PF | Hit % (C→H) | TTFT p50 (C→H) ms | VRAM GiB | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen4_xb4_6x1_s8_balanced_2k` | `independent` | 1895→1897 | 16 | 16/16 | 749.0 | **824.6** | **+10.1%** | 938.6→1067.2 | 12,080.6 | **13,759.0** | 0.0%→0.0% | 1,628→1,871 | 24.201 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_2k` | `independent` | 1912→1941 | 48 | 48/48 | 967.4 | **951.9** | **-1.6%** | 1402.0→1376.7 | 14,812.5 | **14,264.5** | 0.0%→0.0% | 5,069→5,302 | 24.201 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_2k` | `shared_prefix` | 1454→1586 | 16 | 16/16 | 978.6 | **1014.7** | **+3.7%** | 1090.0→1213.6 | 18,037.3 | **20,604.5** | 28.4%→21.7% | 728→954 | 24.201 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_2k` | `shared_prefix` | 1952→1943 | 48 | 48/48 | 1188.7 | **1242.8** | **+4.5%** | 1257.0→1316.9 | 26,053.3 | **31,247.3** | 57.4%→63.0% | 1,952→1,487 | 24.201 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix` | 7232→7269 | 16 | 16/16 | 383.8 | **459.1** | **+19.6%** | 514.5→676.1 | 15,182.7 | **19,706.1** | 0.6%→26.6% | 5,101→3,442 | 24.516 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix` | 6960→6085 | 48 | 48/48 | 537.8 | **725.9** | **+35.0%** | 823.0→962.0 | 19,470.8 | **28,714.8** | 35.5%→58.8% | 9,688→6,177 | 24.516 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless_2k` | `shared_prefix` | 1952→1943 | 48 | 48/48 | 1165.2 | **1203.9** | **+3.3%** | 1238.2→1277.9 | 24,390.0 | **27,440.5** | 59.2%→63.0% | 2,054→1,657 | 24.422 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced_2k` | `shared_prefix` | 1765→2281 | 96 | 96/96 | 1611.9 | **1537.9** | **-4.6%** | 1682.5→1640.3 | 38,965.7 | **51,775.3** | 71.3%→75.5% | 1,938→2,388 | 20.987 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced_8k` | `shared_prefix` | 6960→6085 | 48 | 48/48 | 492.4 | **785.5** | **+59.5%** | 722.4→1042.1 | 18,494.9 | **32,833.6** | 26.7%→57.0% | 11,322→6,388 | 21.104 | 0 | 0 |

### Honest Attribution & Card-0 `B70_PROF=1` (Track A)
- **Track A `B70_PROF=1` (`s8` Balanced `q8_0`, `DBlaze-FT`, `ctx=16384`, `PREFETCH=0 → 1`):** `ple_host_gather` **`7.532 → 4.693 ms/step` (`-2.839 ms`, `1.60×`)**, `hc_combine → ple_host_gather` gap **`6.319 → 3.446 ms/step` (`1.83×`)**, `df2_verify` **`75.166 → 71.991 ms/step` (`-3.175 ms`)**, `df2_draft` `11.016 → 11.012 ms` (`0` overhead, `ple_anchor_wait=0.022 ms`).
- **Pure decode/low-delta cells:** `s8 indep 2K C=16` **`+10.1%`**, `s8 shared 2K C=48` **`+4.5%`** (PF `+19.9%`), `s8 LL 2K C=48` **`+3.3%`** (PF `+12.5%`).
- **8K prefix-hit attribution:** Large 8K gains (`s8 bal 8K C=48 +35.0%`, `s16 bal 8K C=48 +59.5%`) combine Track A PLE prefetch with **Wave-25G's `_MAX_LEADER_STREAK=24`** (`hit%` jumped `35.5% → 58.8%` on `s8` and `26.7% → 57.0%` on `s16`, with slightly shorter avg prompt `6,960 → 6,085`). `s16 bal 2K C=96` had a longer avg prompt (`1,765 → 2,281`) while boosting prefill **`+32.9%` (`38,966 → 51,775 tok/s`)**.
- **UX finding for Wave-25I (`B70_WIDE_SLOT_CTX`):** Without `B70_WIDE_SLOT_CTX=16384`, `Qwen4Graph::configure_slot_context()` silently clamps `slot_ctx` to `top_k=2048` on wide runs even when `--ctx 16384` is explicitly passed (causing HTTP 400 on `>2048`-token prompts). Wave-25H's initial `CELL 5` caught this before relaunching with `B70_WIDE_SLOT_CTX=16384` matching Wave-25C; `universal_server.py` / `bench_code_swarm.py` should document or propagate `B70_WIDE_SLOT_CTX` cleanly.
