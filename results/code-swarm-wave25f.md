# Wave-25F Code-Swarm Results: Inkling-2-Mini Wide Rocket (6× Intel Arc Pro B70)

- **Generated (UTC):** `2026-12-21T11:52:59Z`
- **Engine SHA-256:** `83637995245c663638e14b5f1c0491472c5f456ee010fd43be50e31aa2452b55`
- **`.ze_info` Spill Audit:** `images=61 kernels=4802 spills=6 private_kernels=21 thread_buffer_kernels=33 new_or_changed=[]`
- **Configs / Cells Verified:** `6` configs, `25` cells | **Errors:** `0` | **Total New GPU Faults:** `0`

## Changes Shipped in Wave-25F (`inkling2_tu.o` 1-GPU-TU Isolated)
1. **Track A — Inkling-2-Mini Wide `HostPrefixCache` (`WR`/`WC` + Online LCP, `100% 0-ULP` Lossless Exact):**
   - New host-only bridge `arcane/src/models/inkling2_wide_cache_api.hpp` (`<cstdint>` only, `Boundary violations (0)`).
   - `InkWideKvPackKernel` / `InkWideKvUnpackKernel` (`grf=128, simd=16, spill=0`) reusing existing `stage_key`/`stage_value` (0 B extra VRAM), exact Ring9 `% swa_relpe::RING9` (1152) modulo, `swa_snapshot_tail = 1040`, conv state parity block 0/1 handling, and `quality_mode`-isolated `HostCacheKey`.
   - Snapshot sizes (exact): `1,600 tok` = `216.16 MiB`, `4,096 tok` = `294.16 MiB`, `6,000 tok` = `353.66 MiB` (all fit inside `448 MiB`/replica on 15 GiB host with zero earlyoom!).
2. **Track B — Wide 1-Plane FP16 XMX DPAS NVFP4 MoE (`M = 2..512`, `--mode balanced` / `--mode speed`):**
   - New `arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_wide.hpp` (12 linked kernels, all `grf=128 spill=0 priv=0 scr=0 tb=0`).
   - Zero extra weight VRAM, zero `raw_scales` needed (skips `load_nv_raw_scales()` -> **`-1.17 GiB/card` VRAM saved** at `s16 ctx=16384`: `29.76 -> 28.59 GiB`, load `30.17s -> 25.53s`!), only `11.33 MiB` workspace @ `max_tokens=512` (`0.742 MiB` @ `32`).
   - Card-5 standalone: `230/230` parity PASS (`worst_rel=5.8e-4`, `0` NaN/Inf, `230/230` deterministic), `1.30–1.43×` @ `M=9..32`, `2.00–2.03×` @ `M=256`, **`2.19×`** vs Lossless (**`2.61–3.06×`** vs Lossless+raw) @ `M=512`.
   - Wired into `Inkling2WideGraph`, `NativeInklingEngine`, `b70_engine.cpp`, `cli/b70_cli/planner.py` (marker `FP16 DPAS enabled for wide NVFP4 experts` with legacy fallback & `INK_NVFP4_DPAS_NONLOSSLESS=0` override support).

## Executive Before-vs-After Headline Table (W25A → W25C → W25F)

Earlier results are shown only for the same workload, prompt bucket, concurrency and topology. Wave 25C’s 16-slot baseline ran in Lossless; comparisons against Wave 25F Balanced or Speed also change quality mode and are not isolated kernel gains. See the [Wave 25C per-cell table](code-swarm-wave25c.md) for earlier independent-prompt runs without a matching shared-prefix cell.

| Config | Cell (wl / prompt / C) | Out tok/s (W25A → W25C → W25F) | vs W25A | vs W25C | Steady W25F | Prefill (W25C → W25F) | Hit % (W25C → W25F) | TTFT p50 ms (W25C → W25F) | VRAM GiB | Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling2_6x1_s16_speed_2k` | `shared_prefix / 2K / C=96` | n/a → 587.7 → **946.0** | n/a | **+61.0%** | 1562.2 | 6,420.8 → **13,307.5** | 0.0% → **38.4%** | 27,556 → **13,107** | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_2k` | `shared_prefix / 2K / C=96` | n/a → 587.7 → **873.2** | n/a | **+48.6%** | 1431.7 | 6,420.8 → **11,783.8** | 0.0% → **33.7%** | 27,556 → **14,288** | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_2k` | `independent / 2K / C=96` | 148.5 → 544.8 → **774.7** | **5.22×** | **+42.2%** | 1407.1 | 6,331.2 → **9,916.1** | 0.0% → **0.0%** | 30,283 → **19,495** | 28.90 | 0 |
| `inkling2_6x1_s16_lossless_2k` | `shared_prefix / 2K / C=96` | n/a → 587.7 → **680.9** | n/a | **+15.9%** | 1161.8 | 6,420.8 → **8,769.5** | 0.0% → **33.7%** | 27,556 → **19,083** | 30.07 | 0 |
| `inkling2_6x1_s16_balanced_8k` | `shared_prefix / 8K / C=48` | n/a → n/a → **285.4** | n/a | n/a | 645.5 | n/a → **12,398.3** | n/a → **29.1%** | n/a → **28,920** | 28.90 | 0 |
| `inkling2_6x1_s16_lossless_8k` | `shared_prefix / 8K / C=48` | n/a → n/a → **220.0** | n/a | n/a | 513.3 | n/a → **9,360.8** | n/a → **30.9%** | n/a → **35,799** | 30.07 | 0 |
| `inkling2_6x1_s8_balanced_2k` | `shared_prefix / 2K / C=48` | n/a → n/a → **784.5** | n/a | n/a | 1252.3 | n/a → **11,913.5** | n/a → **31.8%** | n/a → **7,234** | 23.41 | 0 |

## Card-0 `B70_PROF=1` Profile (`s16 ctx=16384`, 2,048-tok Prompt + 16×16 Decode)

| Metric | Lossless (`mode=lossless`) | Balanced (`mode=balanced`) | Delta |
|---|---:|---:|---:|
| Loaded VRAM / card | 29.76 GiB | **28.59 GiB** | **-1.17 GiB** (`raw_scales` skipped) |
| Load time | 30.17 s | **25.53 s** | **-15.4%** |
| `inkling-wide` wall (16 tok/step) | 28.242 ms/step | **24.990 ms/step** | **1.13×** (`640.3 tok/s/card`) |
| `nvfp4 experts` (+ split/group) | 8.923 ms/step | **6.001 ms/step** | **1.49×** |
| `attention` (now #1 bucket!) | 9.100 ms/step | **9.069 ms/step** | `36.29%` of wall (Wave-25G target) |
| `inkling-wide-prompt` wall | 78.672 ms/step | **62.398 ms/step** | **1.26×** |
| `inkling-wide-prompt` NVFP4 total | 34.142 ms/step | **18.057 ms/step** | **1.89×** |

## Full Per-Cell Wave-25F Results (`25/25` Cells, `0` Errors, `0` New GPU Faults)

| Config | Workload | Prompt | C | OK/Tot | Out tok/s | Steady tok/s | Prefill tok/s | Hit % | Hit tok/s | TTFT p50/p95 ms | ITL p50 ms | VRAM GiB | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling2_6x1_s16_balanced_2k` | `independent` | 2220 | 16 | 16/16 | **494.8** | 723.6 | 8,817.1 | 0.0% | 0.0 | 3745/4019 | 16.8 | 28.89 | 0 |
| `inkling2_6x1_s16_balanced_2k` | `independent` | 2248 | 48 | 48/48 | **690.9** | 868.4 | 9,997.7 | 0.0% | 0.0 | 10107/10768 | 27.9 | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_2k` | `independent` | 2213 | 96 | 96/96 | **774.7** | 1407.1 | 9,916.1 | 0.0% | 0.0 | 19495/21252 | 41.5 | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_2k` | `shared_prefix` | 2147 | 16 | 16/16 | **562.1** | 813.9 | 11,315.0 | 22.5% | 2,543.1 | 2806/3030 | 16.6 | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_2k` | `shared_prefix` | 2185 | 48 | 48/48 | **776.5** | 1271.3 | 11,711.4 | 29.9% | 3,505.7 | 7478/8876 | 26.9 | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_2k` | `shared_prefix` | 2211 | 96 | 96/96 | **873.2** | 1431.7 | 11,783.8 | 33.7% | 3,976.2 | 14288/17115 | 40.0 | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_8k` | `independent` | 9150 | 16 | 16/16 | **192.2** | 369.0 | 8,799.1 | 0.0% | 0.0 | 15304/16622 | 18.2 | 28.89 | 0 |
| `inkling2_6x1_s16_balanced_8k` | `independent` | 9431 | 48 | 48/48 | **231.5** | 587.5 | 10,032.0 | 0.0% | 0.0 | 42906/44996 | 31.2 | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_8k` | `shared_prefix` | 8484 | 16 | 16/16 | **201.0** | 293.2 | 8,587.1 | 5.4% | 460.8 | 11625/15582 | 18.2 | 28.90 | 0 |
| `inkling2_6x1_s16_balanced_8k` | `shared_prefix` | 9192 | 48 | 48/48 | **285.4** | 645.5 | 12,398.3 | 29.1% | 3,602.0 | 28920/31476 | 30.8 | 28.90 | 0 |
| `inkling2_6x1_s16_lossless_2k` | `independent` | 2220 | 16 | 16/16 | **393.1** | 589.8 | 6,303.3 | 0.0% | 0.0 | 5089/5607 | 18.4 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_2k` | `independent` | 2248 | 48 | 48/48 | **537.3** | 990.7 | 7,325.0 | 0.0% | 0.0 | 13692/14583 | 32.1 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_2k` | `independent` | 2213 | 96 | 96/96 | **584.4** | 869.4 | 7,147.7 | 0.0% | 0.0 | 26746/28937 | 48.7 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_2k` | `shared_prefix` | 2147 | 16 | 16/16 | **460.6** | 706.3 | 8,295.7 | 22.5% | 1,864.5 | 4042/4122 | 18.4 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_2k` | `shared_prefix` | 2185 | 48 | 48/48 | **650.8** | 1062.9 | 9,742.3 | 35.5% | 3,463.2 | 9444/10692 | 31.3 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_2k` | `shared_prefix` | 2211 | 96 | 96/96 | **680.9** | 1161.8 | 8,769.5 | 33.7% | 2,958.9 | 19083/22843 | 46.6 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_8k` | `independent` | 9150 | 16 | 16/16 | **149.5** | 300.9 | 6,570.6 | 0.0% | 0.0 | 20351/22264 | 19.6 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_8k` | `independent` | 9431 | 48 | 48/48 | **175.0** | 587.7 | 7,390.7 | 0.0% | 0.0 | 57210/61109 | 35.5 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_8k` | `shared_prefix` | 8484 | 16 | 16/16 | **154.8** | 229.8 | 6,317.4 | 5.4% | 339.0 | 15806/21170 | 19.8 | 30.07 | 0 |
| `inkling2_6x1_s16_lossless_8k` | `shared_prefix` | 9192 | 48 | 48/48 | **220.0** | 513.3 | 9,360.8 | 30.9% | 2,889.5 | 35799/41790 | 35.0 | 30.07 | 0 |
| `inkling2_6x1_s16_speed_2k` | `shared_prefix` | 2211 | 96 | 96/96 | **946.0** | 1562.2 | 13,307.5 | 38.4% | 5,113.8 | 13107/14996 | 40.3 | 28.90 | 0 |
| `inkling2_6x1_s8_balanced_2k` | `independent` | 2220 | 16 | 16/16 | **491.6** | 723.1 | 8,790.2 | 0.0% | 0.0 | 3654/4029 | 16.9 | 23.41 | 0 |
| `inkling2_6x1_s8_balanced_2k` | `independent` | 2248 | 48 | 48/48 | **685.2** | 1202.2 | 9,901.7 | 0.0% | 0.0 | 10040/10772 | 28.0 | 23.41 | 0 |
| `inkling2_6x1_s8_balanced_2k` | `shared_prefix` | 2147 | 16 | 16/16 | **557.6** | 803.5 | 11,284.0 | 22.5% | 2,536.1 | 2881/3043 | 16.6 | 23.41 | 0 |
| `inkling2_6x1_s8_balanced_2k` | `shared_prefix` | 2185 | 48 | 48/48 | **784.5** | 1252.3 | 11,913.5 | 31.8% | 3,789.1 | 7234/8681 | 27.1 | 23.41 | 0 |

## Verification Receipts
- **Card-0 `0-ULP` Lossless `WR`/`WC`/`W` Parity:**
  - `INKLING_WR_RING9_0ULP_PASS=1 restored=1600 next=279 gen32_match=32/32` (`WR` restore `13.64 ms` vs `1,099.80 ms` cold).
  - `INKLING_WR_2048_FULL_HIT_0ULP_PASS=1` (`WR` restore `15.88 ms`, `WC` 1-tok `71.94 ms` vs `1,361.19 ms` cold, exact token `1156`).
  - Strict `448 MiB` LRU byte-budget enforcement verified (`1600` kept when `1600 + 2048 > 448 MiB`).
- **Closed Lever (do not repeat):** `nvfp4_dpas_wide` `RC=32` groups were slower everywhere (`2.60` vs `2.06 ms` @ `M=512`) and spilled registers; removed before landing.
- **Next Wave (Wave-25G) Target:** Inkling `attention` is now **`36.29%` (`9.069 ms/step`)** of `s16` Balanced decode (`Q8_0` full-attention KV to unlock `s32 @ ctx=16384` + faster `xe2_swa_relpe.hpp` wide attention), plus Qwen4 `df2_draft`-time PLE prefetch.
