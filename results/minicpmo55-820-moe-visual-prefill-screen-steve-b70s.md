# Wave `#820` — `MiniCPM-o 5.5` MoE Visual Prefill Trace-First Screen (`steve-b70s`)

- **Verdict:** **`STOP`** (ROI Stop Gate triggered — neither Candidate A nor Candidate B clears `>= 5%` complete-turn E2E; zero production code modified)
- **models:** `opus=none(trace-only-stop) kimi=none(trace-only-stop) astra=none(trace-only-stop) carbon=paused(credit-directive) self=trace-screen+standalone-microbench`
- **Host / GPU:** `steve-b70s`, `1x Intel Arc Pro B70 (BMG-G31, card 0)`, `icpx 2026.3.0`, `ocloc 26.44.40734.11`
- **Model Bundle:** `MiniCPM-o-5_5-Q4_K_M.gguf` + `MiniCPM-o-5_5-vision-F16.gguf` (`qwen35moe`, `40L` = `20 Q4_K down` + `20 Q6_K down`, `E=2048`, `FF_exp=512`, `256` experts, `top-8`)
- **Binary SHA-256 (unchanged):** `0cd792b3ff08956ea7cd00cadeb1764adbd17661849f8c8b013d068994856816`
- **dmesg Fault Delta:** `403 -> 403` (`DIFF=0`, `TOTAL_NEW_GPU_FAULTS=0`)
- **Machine-Readable Receipt:** [`minicpmo55-820-moe-visual-prefill-screen-steve-b70s.json`](minicpmo55-820-moe-visual-prefill-screen-steve-b70s.json)

## 1. Executive Summary

A disciplined trace-first screen was run across 7 real visual frames (`448x448`, `720p`, `896x896`, `1080p ocr_ui cap=1/4/9`, `1080p photo_synthetic cap=9`) and 10 cache-free text lengths (`M=64..768`, `B70_HOST_CACHE=0`, `restored=0` / `eval=M` asserted). A temporary read-only probe binary captured exact 5-kernel `moe_em` timings and all `680/680` per-layer `counts[256]` routing histograms (`17 shapes x 40 layers`; both probe headers immediately reverted).

1. **Candidate A (`W=8` vs `W=4` aligned ordered vector reduce in `launch_moe_em_weighted_reduce`) — `STOP`:**
   - `moe_em_reduce` totals only `3.79 ms` (`3.05%` of Thinker prefill / `1.79%` of RawE2E) at `1080p` (`0.36 ms` at `448x448`, `2.84 ms` at `720p`, `4.97 ms` at `M=768`).
   - Even an impossible 100% elimination saves only `1.79%` RawE2E; a realistic 20–30% speedup on an already `W=4` kernel saves `< 0.5%` E2E.
2. **Candidate B (Grouped `B=64/128/256` weight reuse in `MoeEmGateUpSwigluQ4Kernel` + `MoeEmDownKernel`) — `STOP`:**
   - Real MiniCPM-o 5.5 routing is heavily skewed (`vis_1080p_ocr_cap9`: `ne` mean/med/p95/max = `28.6 / 7.0 / 129.8 / 596`, `79.8%` of routed pairs in `n_e > 32`), cutting theoretical weight passes by `-23.5%` (`B=64`), `-33.5%` (`B=128`), `-37.0%` (`B=256`), and `-38.0%` (ideal 1-pass).
   - **However, standalone Card-0 microbenchmarks on the exact 40-layer traced histograms prove all 7 tested zero-spill/0-ULP variants regress or break even**, because **sorted `B=32` already hits the 24 MiB L2 cache on repeated 32-row items of the same expert** while keeping WGs active to hide cold-expert DRAM latency:
     - SLM-staged weight-sharing teams (`Team64_2x8`, `Team128_4x4`, `Team128_4x8`, `Team256_8x4`, `0` spills, `0/0/0` parity): **`0.68x–0.84x`** (`+4.2` to `+24.4 ms` slower).
     - Zero-SLM two-pass `B64_split_g128` (`0` spills, `0/0/0/0` parity): **`0.81x–0.88x`** (`+4.9` to `+7.9 ms` slower).
     - Zero-SLM fused `B64_fused_g256` (`grf_size<256>` spilled `6,848 B`, `thread_buffer=true`, `0/0/0/0` parity): **`0.59x–0.64x`** (`+11.9` to `+36.0 ms` slower) — confirms `icpx 2026.3 / ocloc 26.44` ceiling.
     - Zero-SLM `Down_B64_grf128` alone (`0` spills, `0/0/0/0` parity): **`-0.01 ms`** (`0.0%`) at `1080p`, **`-0.12 ms`** (`0.09%` PF) at `M=768`.
     - **Hard Oracle Kill-Shot (`Diag_1pass_c32`, capping every expert to `min(c, 32)` and dropping 60–80% of tokens to eliminate ALL repeat weight passes):** saves only **`3.993 ms` (`1.88%` RawE2E / `3.2%` PF)** at `1080p` (`2.813 ms / 1.66%` RawE2E at `720p`, `0.214 ms / 0.43%` at `448`, `6.496 ms / 4.6%` PF at `M=768`) — and makes `moe_em_gu` **`+0.963 ms` slower** at `1080p`!
3. **Roofline Discovery (`Diag_e0_L2hot`):**
   - Forcing all `item_exp = 0` (100% L2 hits, ~0 ms DRAM wait) reduces `1080p` `gu+down` from `46.158 ms` to `36.750 ms` (`-9.408 ms`).
   - Thus **`79.6%` of `gu+down` (`85.4%` of `gu`: `24.339 / 28.488 ms`) is L2 + `pack_fp16` unpack + FP16 DPAS + `load_x` + SwiGLU compute**, not DRAM weight reuse.

## 2. Unprofiled Baseline (`B70_HOST_CACHE=0`, Card 0)

| Case | Mode | `vis_rows` | `M` | `ViT (ms)` | `PF_cold (ms)` | `PF_warm (ms)` | `RawE2E (ms)` | `RawE2E FPS` | `Done16 (ms)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vis_448_ocr` | balanced | 64 | 72 | 11.00 | 38.54 | 38.13 | 49.54 | 20.19 | 152.71 |
| `vis_1080p_ocr_cap1` | balanced | 66 | 74 | 16.00 | 38.30 | 38.31 | 54.30 | 18.42 | 160.62 |
| `vis_1080p_ocr_cap4` | balanced | 246 | 260 | 49.00 | 71.00 | 70.48 | 120.02 | 8.33 | 233.56 |
| `vis_896_ocr` | balanced | 320 | 336 | 53.00 | 78.13 | 77.61 | 130.38 | 7.67 | 235.47 |
| `vis_720p_ocr` | balanced | 444 | 464 | 78.00 | 91.57 | 90.79 | 169.57 | 5.90 | 282.99 |
| `vis_1080p_ocr_cap9` | balanced | 578 | 602 | 95.00 | 116.86 | 116.92 | 211.86 | 4.72 | 327.17 |
| `vis_1080p_photo_cap9` | balanced | 578 | 602 | 94.00 | 117.53 | 117.33 | 211.53 | 4.73 | 327.19 |
| `vis_448_ocr` | lossless | 64 | 72 | 23.00 | 44.17 | 44.16 | 67.17 | 14.89 | 169.73 |
| `vis_1080p_ocr_cap9` | lossless | 578 | 602 | 177.50 | 198.62 | 198.89 | 376.12 | 2.66 | 483.57 |

Text prefill (Balanced, cache-free): `M=64: 37.00`, `66: 37.49`, `85: 40.33`, `91: 41.22`, `256: 60.69`, `320: 76.78`, `444: 88.39`, `512: 95.32`, `597: 114.56`, `768: 133.90 ms` (`1730..5736 tok/s`).

## 3. Five-Kernel `moe_em` Timing Split (`B70_PROF=1`, Balanced)

| Case | `M` | `PF` | `plan` | `gather` | `gu` | `dnQ4` | `dnQ6` | `reduce` | `sum` | `base moe_gu_down` | `A: red%PF` | `A: red%E2E` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vis_448_ocr` | 72 | 46.16 | 0.71 | 0.52 | 14.67 | 2.73 | 4.12 | 0.36 | 23.10 | 24.55 | 0.78% | 0.72% |
| `vis_1080p_ocr_cap1` | 74 | 45.64 | 0.71 | 0.53 | 14.73 | 2.75 | 4.13 | 0.36 | 23.21 | — | 0.78% | 0.66% |
| `vis_1080p_ocr_cap4` | 260 | 77.22 | 0.88 | 1.82 | 20.57 | 4.82 | 6.45 | 1.38 | 35.92 | — | 1.79% | 1.15% |
| `vis_896_ocr` | 336 | 85.44 | 0.94 | 2.36 | 23.08 | 5.61 | 7.34 | 1.90 | 41.24 | — | 2.23% | 1.46% |
| `vis_720p_ocr` | 464 | 98.08 | 1.00 | 3.24 | 26.37 | 6.76 | 8.52 | 2.84 | 48.73 | 49.32 | 2.90% | 1.68% |
| `vis_1080p_ocr_cap9` | 602 | 124.25 | 1.08 | 4.25 | 31.02 | 8.05 | 9.92 | 3.79 | 58.12 | 58.83 | 3.05% | 1.79% |
| `vis_1080p_photo_cap9` | 602 | 125.18 | 1.09 | 4.23 | 31.44 | 8.16 | 10.02 | 3.79 | 58.73 | — | 3.03% | 1.79% |
| `text_M64` | 64 | 46.06 | 0.71 | 0.47 | 14.03 | 2.59 | 3.89 | 0.31 | 22.00 | 24.11 | 0.68% | — |
| `text_M256` | 256 | 66.58 | 0.88 | 1.81 | 21.70 | 5.04 | 6.29 | 1.35 | 37.07 | — | 2.02% | — |
| `text_M597` | 597 | 122.06 | 1.07 | 4.20 | 30.09 | 7.73 | 9.13 | 3.74 | 55.96 | 56.81 | 3.06% | — |
| `text_M768` | 768 | 140.36 | 1.16 | 5.67 | 34.40 | 9.03 | 10.51 | 4.97 | 65.74 | 66.68 | 3.54% | — |

Probe sums match unmodified baseline `moe_gu_down` within `1.2–1.5%` on all heavy shapes (`58.12 vs 58.83 ms` at `1080p`, `65.74 vs 66.68 ms` at `M=768`).

## 4. Per-Expert Routing Occupancy (`680/680` Layers Dumped, `20 Q4_K + 20 Q6_K`)

| Case | `M` | `actE/256` | `n_e mean/med/p95/max` | `>32 (%p)` | `util 8/32/64` | `emptyWG` | `B32` | `B64` | `B128` | `B256` | `1-pass` |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| `vis_448_ocr` | 72 | 94.5 | 6.1 / 2.0 / 25.0 / 70 | 27.8% | 54.0 / 18.4 / 9.5% | 63.2% | 3,917 | 3,784 (-3.4%) | 3,780 (-3.5%) | 3,780 (-3.5%) | 3,780 (-3.5%) |
| `vis_1080p_ocr_cap1` | 74 | 95.1 | 6.2 / 2.0 / 26.0 / 71 | 27.3% | 54.7 / 18.7 / 9.7% | 62.9% | 3,949 | 3,809 (-3.5%) | 3,804 (-3.7%) | 3,804 (-3.7%) | 3,804 (-3.7%) |
| `vis_1080p_ocr_cap4` | 260 | 129.9 | 16.0 / 4.0 / 75.0 / 255 | 64.8% | 77.3 / 39.5 / 22.9% | 47.4% | 6,584 | 5,670 (-13.9%) | 5,315 (-19.3%) | 5,196 (-21.1%) | 5,196 (-21.1%) |
| `vis_896_ocr` | 336 | 142.2 | 18.9 / 5.0 / 86.0 / 332 | 69.6% | 80.5 / 44.0 / 26.4% | 42.4% | 7,645 | 6,375 (-16.6%) | 5,875 (-23.2%) | 5,716 (-25.2%) | 5,686 (-25.6%) |
| `vis_720p_ocr` | 464 | 153.0 | 24.3 / 6.0 / 111.0 / 459 | 76.8% | 84.3 / 50.8 / 32.1% | 37.2% | 9,143 | 7,217 (-21.1%) | 6,442 (-29.5%) | 6,194 (-32.3%) | 6,121 (-33.1%) |
| `vis_1080p_ocr_cap9` | 602 | 168.1 | 28.6 / 7.0 / 129.8 / 596 | 79.8% | 86.6 / 55.5 / 36.3% | 31.9% | 10,846 | 8,298 (-23.5%) | 7,216 (-33.5%) | 6,837 (-37.0%) | 6,725 (-38.0%) |
| `vis_1080p_photo_cap9` | 602 | 174.0 | 27.7 / 8.0 / 130.0 / 595 | 76.3% | 86.6 / 55.1 / 35.5% | 31.4% | 10,921 | 8,471 (-22.4%) | 7,442 (-31.9%) | 7,058 (-35.4%) | 6,961 (-36.3%) |
| `text_M597` | 597 | 155.8 | 30.6 / 14.0 / 119.0 / 597 | 76.3% | 88.2 / 59.6 / 39.6% | 36.9% | 10,014 | 7,533 (-24.8%) | 6,572 (-34.4%) | 6,291 (-37.2%) | 6,232 (-37.8%) |
| `text_M768` | 768 | 159.2 | 38.6 / 16.5 / 149.0 / 768 | 81.7% | 90.5 / 65.7 / 46.1% | 33.5% | 11,695 | 8,335 (-28.7%) | 6,939 (-40.7%) | 6,487 (-44.5%) | 6,366 (-45.6%) |

## 5. Standalone Card-0 GPU Microbenchmarks (40-Layer Traced Replay, Expert-Shifted L2 Realism)

### 5A. SLM-Shared-Weight Teams (`0` spills, `0/0/0` bit-parity vs `B32_base`)

| Workload | `B32_base` | `Team64_2x8` | `Team128_4x4` | `Team128_4x8` | `Team256_8x4` |
|---|---:|---:|---:|---:|---:|
| `vis_1080p_ocr_cap9` | 46.190 ms | 59.142 ms (`0.781x`) | 56.615 ms (`0.816x`) | 57.424 ms (`0.804x`) | 66.288 ms (`0.697x`) |
| `vis_720p_ocr` | 39.724 ms | 50.651 ms (`0.784x`) | 49.461 ms (`0.803x`) | 50.124 ms (`0.793x`) | 57.075 ms (`0.696x`) |
| `vis_448_ocr` | 20.543 ms | 24.710 ms (`0.831x`) | 24.480 ms (`0.839x`) | 24.732 ms (`0.831x`) | 24.935 ms (`0.824x`) |
| `text_M768` | 51.356 ms | 64.310 ms (`0.799x`) | 61.630 ms (`0.833x`) | 63.033 ms (`0.815x`) | 75.739 ms (`0.678x`) |

*(Root cause: 18x SLM byte expansion + 64 barriers per `E=2048` block loop + idle `r_id` unpack threads + two-launch overhead vs L2-cached consecutive `B=32` items.)*

### 5B. Roofline Decomposition + Zero-SLM/Zero-Barrier `B=64` (`0/0/0/0` bit-parity)

`.ze_info`: `B32_base`, `Down_B64_grf128` (`Q4_K`/`Q6_K`), `GateOnlyQ4Kernel64`, `UpSwigluQ4Kernel64` all **`0` spills / `0` private / `0` thread_buffer**. `MoeEmGateUpSwigluQ4Kernel64_GRF256` spilled **`6,848 B` (`thread_buffer=true`)**.

| Workload | Variant | `gu_ms` | `dnQ4_ms` | `dnQ6_ms` | `tot_ms` | `delta_ms` | `speedup` | `parity` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `vis_1080p_ocr_cap9` | `B32_base` | 28.488 | 7.845 | 9.755 | 46.158 | +0.000 | 1.000x | 0/0/0/0 |
| `vis_1080p_ocr_cap9` | `Diag_e0_L2hot` | 24.339 | 5.508 | 6.837 | 36.750 | -9.408 | 1.256x | — |
| `vis_1080p_ocr_cap9` | **`Diag_1pass_c32` (oracle)** | **29.451** | 5.338 | 7.377 | **42.166** | **-3.993** | **1.095x** | — |
| `vis_1080p_ocr_cap9` | `B64_split_g128` | 36.443 | 8.015 | 9.576 | 54.071 | +7.913 | 0.854x | 0/0/0/0 |
| `vis_1080p_ocr_cap9` | `B64_fused_g256` | 59.938 | 8.400 | 9.869 | 78.187 | +32.029 | 0.590x | 0/0/0/0 |
| `vis_720p_ocr` | `B32_base` | 24.587 | 6.554 | 8.411 | 39.554 | +0.000 | 1.000x | 0/0/0/0 |
| `vis_720p_ocr` | `Diag_e0_L2hot` | 19.803 | 4.376 | 5.593 | 29.772 | -9.782 | 1.329x | — |
| `vis_720p_ocr` | **`Diag_1pass_c32` (oracle)** | **25.141** | 4.755 | 6.848 | **36.741** | **-2.813** | **1.077x** | — |
| `vis_720p_ocr` | `B64_split_g128` | 32.091 | 6.680 | 8.342 | 47.077 | +7.523 | 0.840x | 0/0/0/0 |
| `vis_720p_ocr` | `B64_fused_g256` | 47.909 | 7.029 | 8.557 | 63.520 | +23.966 | 0.623x | 0/0/0/0 |
| `vis_448_ocr` | `B32_base` | 13.812 | 2.773 | 4.194 | 20.774 | +0.000 | 1.000x | 0/0/0/0 |
| `vis_448_ocr` | `Diag_e0_L2hot` | 7.886 | 1.403 | 2.051 | 11.340 | -9.434 | 1.832x | — |
| `vis_448_ocr` | `Diag_1pass_c32` (oracle) | 13.743 | 2.671 | 4.146 | 20.560 | -0.214 | 1.010x | — |
| `vis_448_ocr` | `B64_split_g128` | 18.443 | 2.985 | 4.241 | 25.677 | +4.902 | 0.809x | 0/0/0/0 |
| `vis_448_ocr` | `B64_fused_g256` | 25.321 | 3.024 | 4.282 | 32.627 | +11.853 | 0.637x | 0/0/0/0 |
| `text_M768` | `B32_base` | 32.359 | 8.843 | 10.200 | 51.402 | +0.000 | 1.000x | 0/0/0/0 |
| `text_M768` | `Diag_e0_L2hot` | 28.840 | 6.511 | 7.576 | 42.946 | -8.457 | 1.197x | — |
| `text_M768` | **`Diag_1pass_c32` (oracle)** | **31.997** | 5.825 | 7.135 | **44.906** | **-6.496** | **1.145x** | — |
| `text_M768` | `B64_split_g128` | 39.135 | 9.029 | 9.888 | 58.124 | +6.721 | 0.884x | 0/0/0/0 |
| `text_M768` | `B64_fused_g256` | 67.966 | 9.327 | 10.118 | 87.411 | +36.009 | 0.588x | 0/0/0/0 |

## 6. Recommended Real `>= 5%` MiniCPM-o 5.5 E2E Targets

At `1080p` Balanced (`RawE2E = 211.86 ms`, `PF = 124.25 ms`):
- **`ViT` (`encode_cold`):** `95.0 ms` (`44.8%` of RawE2E)
- **`gdn_core`:** `25.57 ms` (`20.6%` of PF / `12.1%` RawE2E)
- **`attn`:** `19.06 ms` (`15.3%` of PF / `9.0%` RawE2E)
- **`gdn_qkv_z`:** `19.03 ms` (`15.3%` of PF / `9.0%` RawE2E)
- **`moe_em_gu`:** `31.02 ms` (`25.0%` of PF / `14.6%` RawE2E — **`85.4%` L2/unpack/DPAS/`load_x`/SwiGLU compute**, so future work must target `pack_fp16` ALU / occupancy / activation format rather than `W=8` reduce or `B=64/128/256` grouping)
