# Code-Swarm Wave-25K Results

- **Generated (UTC):** `2026-12-21T18:21:53Z`
- **Engine SHA-256:** `8f6434706ac9756e911d51353ff412c4053e70a16d6990f1a8f1717509829c0a` (`2/8` TUs compiled: `qwen4_tu.o`, `mla_moe_tu.o`; `6/8` reused)
- **Commits:** Wave-25J `fb0b9cc566`, Track B `9d30d3059a` (+ remaining Wave-25K commit)
- **ELF `.ze_info`:** `images=61 kernels=4857 spills=6 private_kernels=21 thread_buffer_kernels=33` (`0` new spills; `paired128::Paired<16>` `grf_count=128`, `0/0/0/0`)
- **Health:** `6` configs, `16` cells, `errors=0`, `earlyoom_kills=0`, `total_new_gpu_faults=0`, `journalctl_new_gpu_faults=0`
- **Showcase Env:** Zero manual B70_WIDE_SLOT_CTX, zero manual B70_QWEN4_WIDE_FAST_B32, zero manual B70_QWEN4_WIDE_HC_B32, zero manual B70_GDN_WIDE_OPT, zero manual B70_DSV41_MOE_S32_FAST.

## 1. `6× B70` Code-Swarm Showcase (Wave-25K vs Wave-25J)

| Config | Workload | P | C | W25J Out | W25K Out | Delta | W25K Steady | W25K PF | Hit % | ITL p50 ms | TTFT p50 ms | Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 16 | 103.1 | **103.0** | -0.1% | 152.8 | 1138.0 | 0.0% | 57.1 | 22539 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 32 | 108.6 | **108.2** | -0.4% | 164.8 | 1119.1 | 0.0% | 93.8 | 48549 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 64 | 108.0 | **107.2** | -0.7% | 128.9 | 915.5 | 0.0% | 93.5 | 59237 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 16 | 204.4 | **203.7** | -0.3% | 218.2 | 4164.1 | 81.6% | 56.4 | 3616 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 32 | 235.3 | **238.2** | +1.2% | 248.1 | 4441.0 | 84.5% | 92.7 | 6092 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 64 | 246.4 | **246.0** | -0.2% | 251.6 | 2855.4 | 88.5% | 93.2 | 22025 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 16 | 113.4 | **113.9** | +0.5% | 202.1 | 5325.7 | 80.0% | 58.4 | 19438 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 32 | 105.5 | **132.4** | +25.6% | 202.6 | 6244.6 | 83.9% | 96.2 | 32916 | 0 |
| `dsv41_iq2_1x6_s32_lossless_2k` | shared_prefix | 2048 | 32 | 73.5 | **73.4** | -0.1% | 77.3 | 1395.7 | 84.5% | 309.7 | 19531 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 96 | 1037.6 | **1049.4** | +1.1% | 1552.6 | 15307.9 | 0.0% | 45.9 | 10246 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 192 | 1297.8 | **1304.5** | +0.5% | 1812.7 | 15854.5 | 0.0% | 58.4 | 19955 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 96 | 1583.0 | **1564.3** | -1.2% | 1629.9 | 49232.3 | 73.6% | 44.5 | 2438 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 192 | 2135.5 | **2637.2** | +23.5% | 2698.4 | 48422.9 | 78.8% | 51.0 | 2845 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 48 | 792.8 | **797.2** | +0.6% | 1088.6 | 33503.3 | 62.2% | 27.7 | 5112 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 96 | 626.3 | **684.2** | +9.2% | 821.5 | 41444.5 | 72.5% | 82.8 | 9079 | 0 |
| `qwen4_xb4_6x1_s16_balanced_2k` | shared_prefix | 2048 | 96 | 1525.7 | **1592.4** | +4.4% | 1705.7 | 47509.6 | 72.6% | 44.7 | 2582 | 0 |

## 2. Card-0 Qwen4 XeBit4 Live Gates (Default Flags, NEO 26.44)

| Check | Mode | KV | Ctx | All Off | Old GDN (`wide_hc=1`) | Default (`wide_hc=1 + Pair16`) | Parity |
|---|---|---|---:|---:|---:|---:|---|
| `s16` Lossless | lossless | `f16` | 16384 | — | — | **514.08 tok/s** (`31.12 ms`, `+3.2%` vs W25J `498.00`) | **16/16 (144/144, 100.00%) `[EXACT PASS]`** |
| `s32` Lossless | lossless | `f16` | 8192 | — | — | **561.74 tok/s** (`56.97 ms`, `+5.5%` vs W25J `532.29`) | **32/32 (288/288, 100.00%) `[EXACT PASS]`** |
| `s16` Balanced `PROF=0` | balanced | `q8_0` | 16384 | 494.22 (`32.37 ms`) | 532.59 (`30.04 ms`, `+7.8%`) | **592.74 tok/s** (`26.99 ms`, **`+11.3%`** vs old, **`+19.9%`** vs off) | `93/144` identical |
| `s32` Balanced `PROF=0` | balanced | `q8_0` | 16384 | 630.94 (`50.72 ms`) | 752.19 (`42.54 ms`, `+19.2%`) | **794.43 tok/s** (`40.28 ms`, **`+5.6%`** vs old, **`+25.9%`** vs off) | `227/288` identical |

**Live `[B70_PROF:wide_decode]` `s32` Balanced `q8_0` (`oldgdn` -> `Pair16` default):**
- `gdn_fused`: **`9.819 ms` (`435.7 GB/s`) -> `7.477 ms` (`572.2 GB/s`, `94.1%` of 608 GB/s peak, `1.313×`, `-2.342 ms/step`)**
- `wall`: `47.446 -> 45.404 ms/step`, `gpu_busy`: `37.326 -> 34.985 ms/step`, `launches`: `1398.0/step`
- Next Qwen4 Wave-25L targets from profile: `moe_gate_up` (`11.886 ms`), `gdn_fused` FP16 state (`7.477 -> ~4.0 ms`), `moe_down` (`5.020 ms`), `ple_host_gather` host bucket (`4.789 ms/step`, `3.920 ms` idle gap), `embed_init -> wide_rows` (`2.282 ms` idle gap).

## 3. Track B Diagnostic & Standalone Studies (`9d30d3059a`, Codex Astra 6.3 `high`, Card 5)

- **`task-97487` Driver Check:** Confirmed prior `9.8 ms` `gdn_fused` was **NOT** a NEO 26.44 driver regression: system L0 `9.774 ms`, NEO 26.44 `V2=0` `9.798 ms`, NEO 26.44 `V2=1` `VMM=0` `9.796 ms`.
- **FP32 `0-ULP` Paired-Head Sweep (30-layer cold DRAM, 18 passes, NEO 26.44):**
  - `Baseline` `10.72945 ms` (`375.28 GB/s`) | `Pair16` (wired, `B70_GDN_WIDE_OPT=0` kill switch) **`8.40742 ms` (`478.93 GB/s`, `1.276×`, `s16` `4.28863 ms` / `1.118×`, `0-ULP`, `GRF=128`, `0` spills)** | `ESIMD_streaming` `8.18472 ms` (`1.311×`, non-exact, rejected).
- **Synthetic Reduced-Precision State Study (`Pair16` geometry, FP32 accumulation, `s32`, `T=2048` drift — NOT wired):**

| State | ms | GB/s | Speedup vs FP32 | Max Abs Err | Rel L2 | Cosine | Final State Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 8.40742 | 478.93 | 1.000× | 0.000000 | 0.000000 | 1.00000000 | 0.000000 |
| FP16 | 4.69856 | 428.49 | 1.789× | 0.006760 | 0.000848 | 0.99999964 | 0.000972 |
| BF16 | 4.71381 | 427.10 | 1.784× | 0.063054 | 0.006792 | 0.99997693 | 0.007773 |

Zero NaNs/Infs/saturation. FP16 beats BF16 by ~8× lower error at identical speed — prime Wave-25L Balanced/Speed candidate.

## 4. Track A (`deepseek41_graph.hpp`, Opus 5.5 `high`, Card 4) & Live `6× B70 EP=6` Gates

- **Live `6× B70 EP=6` Lossless:** `DSV41_W25K_S32_LOSSLESS_0ULP_PASS` (`16/16`, `16/16`, `1/1`, `1/1`) on **NEO 26.44** (`0` CSR aborts).
- **Live `6× B70 EP=6` Balanced `B70_DSV41_MOE_S32_FAST` A/B:** `=0` `67.30 ms` / `475.4 tok/s` (`6.305 s` forward, `ep_moe_s=2.471s`) vs `=1` `67.35 ms` / `475.1 tok/s` (`6.177 s` forward, `ep_moe_s=2.385s`, `dispatch_enq=1.110s`, `experts_wait=1.489s`, `combine=0.008s`).
- **Card-4 Cold-DRAM 4-Format Findings (`IQ2_XXS`, `IQ1_M`, `IQ1_S`, `IQ2_XS` × `M=16/32/64`, `0-ULP`, `0` spills across 373 kernels):**
  - Metadata pack + async H2D upload is only `1.1–1.3 µs/rank/layer` (~`0.3 ms/step`). `metafree` upper bound is `0.998–1.012×`, so compact inline metadata was properly skipped.
  - Real `ep_moe_s` bottleneck (`38.6%` of step wall) is **weight bandwidth**: `IQ2_XXS M=32` runs at ~`330 GB/s` (~54% of 608 GB/s hardware peak). Wave-25L should target 1–2-hit tile weight bandwidth, not metadata or SLM-A.
  - Only `IQ2_XS` gate+down at `M==16` (`no-SLM-A RC4`) exceeded `1.03×`: **`1.144×`** (run 1: `1.145×`, `529 -> 462 µs`), wired behind `B70_DSV41_MOE_S32_FAST` (default `1` Bal/Speed, off Lossless, honors `B70_DSV41_MOE_DPAS_RC4=0`).
  - **Driver note:** Standalone Card-4 MoE test aborted inside NEO 26.44 `command_stream_receiver.cpp:1230` (no kernel fault), so Card-4 microbenchmarks used the system driver. Full `b70_engine` `6× EP6` ran cleanly on NEO 26.44 with zero aborts.

## 5. Wave-25L Next Targets
1. **Qwen4 `s16`/`s32` Balanced/Speed:** Wire opt-in/default FP16 GDN state (`Pair16` geometry, `~7.48 -> ~4.0 ms`, `~-3.5 ms/step`, `cos=0.99999964`) + investigate `ple_host_gather` (`4.789 ms/step`, `3.920 ms` idle gap) and `embed_init -> wide_rows` (`2.282 ms` idle gap).
2. **DeepSeek `6× EP6` `s32`:** Optimize `IQ2_XXS` 1–2-hit tile weight bandwidth (`~330 -> 500+ GB/s` target on `ep_moe_s`, currently `2.385 s / 38.6%`).
3. **Inkling-2-Mini:** Check high-concurrency `6×1` code-swarm parity & bottlenecks.
