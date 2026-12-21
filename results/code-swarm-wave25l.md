# Code-Swarm Wave-25L Results

- **Generated (UTC):** `2026-12-21T19:23:49Z`
- **Engine SHA-256:** `2fbcce3011f2a8f6c83ae577d916d400c06762e30b775257d1a060915113ec02` (`2/8` TUs compiled: `qwen4_tu.o`, `mla_moe_tu.o`; `6/8` reused)
- **Base:** Wave-25K `f5d0199d4e`
- **ELF `.ze_info`:** `images=61 kernels=4866 spills=6 private_kernels=21 thread_buffer_kernels=33` (`0` new spills)
- **Health:** `6` configs, `16` cells, `errors=0`, `earlyoom_kills=0`, `total_new_gpu_faults=0`, `journalctl_new_gpu_faults=0`
- **Showcase Env:** Zero manual env flags (B70_WIDE_SLOT_CTX, B70_QWEN4_WIDE_FAST_B32, B70_QWEN4_WIDE_HC_B32, B70_GDN_WIDE_OPT, B70_QWEN4_GDN_STATE_F16, B70_QWEN4_WIDE_PLE_URING, B70_DSV41_MOE_S32_FAST, B70_DSV41_MOE_S32_BW all unset).

## 1. `6× B70` Code-Swarm Showcase (Wave-25L vs Wave-25K)

| Config | Workload | P | C | W25K Out | W25L Out | Delta | W25L Steady | W25L PF | Hit % | ITL p50 ms | TTFT p50 ms | Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 16 | 103.0 | **102.9** | -0.1% | 152.7 | 1136.9 | 0.0% | 57.1 | 22574 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 32 | 108.2 | **108.3** | +0.0% | 163.5 | 1120.0 | 0.0% | 93.8 | 48492 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 64 | 107.2 | **107.1** | -0.1% | 129.1 | 915.1 | 0.0% | 93.8 | 60375 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 16 | 203.7 | **204.2** | +0.2% | 218.8 | 4178.8 | 81.6% | 56.3 | 3603 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 32 | 238.2 | **238.1** | -0.0% | 248.0 | 4436.5 | 84.5% | 92.8 | 6012 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 64 | 246.0 | **246.2** | +0.1% | 251.9 | 2855.2 | 88.5% | 93.1 | 22129 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 16 | 113.9 | **113.3** | -0.5% | 174.9 | 5272.4 | 80.0% | 58.3 | 19431 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 32 | 132.4 | **132.5** | +0.1% | 202.7 | 6250.5 | 83.9% | 96.2 | 32975 | 0 |
| `dsv41_iq2_1x6_s32_lossless_2k` | shared_prefix | 2048 | 32 | 73.4 | **73.5** | +0.1% | 77.3 | 1396.5 | 84.5% | 309.4 | 19469 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 96 | 1049.4 | **1063.1** | +1.3% | 1556.0 | 14714.4 | 0.0% | 42.8 | 10176 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 192 | 1304.5 | **1350.8** | +3.5% | 1464.5 | 15942.3 | 0.0% | 52.1 | 19826 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 96 | 1564.3 | **1618.5** | +3.5% | 1698.1 | 44162.2 | 72.6% | 42.2 | 2363 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 192 | 2637.2 | **2738.4** | +3.8% | 2802.3 | 45868.9 | 77.0% | 45.3 | 2857 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 48 | 797.2 | **746.7** | -6.3% | 989.5 | 28860.5 | 55.3% | 26.1 | 5963 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 96 | 684.2 | **701.6** | +2.5% | 867.9 | 42090.3 | 71.6% | 80.1 | 10413 | 0 |
| `qwen4_xb4_6x1_s16_balanced_2k` | shared_prefix | 2048 | 96 | 1592.4 | **1618.5** | +1.6% | 1688.7 | 46928.8 | 73.6% | 42.0 | 2524 | 0 |

## 2. Card-0 Qwen4 XeBit4 Live Gates (Default Flags, NEO 26.44)

| Check | Mode | KV | Ctx | W25K Base | PLE `io_uring` Only | Default (`PLE io_uring + FP16 GDN`) | Parity |
|---|---|---|---:|---:|---:|---:|---|
| `s16` Lossless | lossless | `f16` | 16384 | — | — | **544.44 tok/s** (`29.39 ms`, `+5.9%` vs W25K `514.08`) | **16/16 (144/144, 100.00%) `[EXACT PASS]`** |
| `s32` Lossless | lossless | `f16` | 8192 | — | — | **580.32 tok/s** (`55.14 ms`, `+3.3%` vs W25K `561.74`) | **32/32 (288/288, 100.00%) `[EXACT PASS]`** |
| `s16` Balanced `PROF=0` | balanced | `q8_0` | 16384 | 554.65 (`28.85 ms`) | 589.82 (`27.13 ms`, `+6.3%`) | **621.45 tok/s** (`25.75 ms`, **`+12.0%`** vs base) | `93/144 ->` **`95/144`** (`5 -> 7/16` exact slots) |
| `s32` Balanced `PROF=0` | balanced | `q8_0` | 16384 | 817.45 (`39.15 ms`) | 868.01 (`36.87 ms`, `+6.2%`) | **951.21 tok/s** (`33.64 ms`, **`+16.4%`** vs base, **`+19.7%`** vs W25K `794.43`) | `227/288` (`78.8%`) -> `211/288` (`73.3%`) |

**Live `[B70_PROF:wide_decode]` `s32` Balanced `q8_0` (`w25k_base` -> `W25L default`):**
- `gdn_fused`: **`7.434 ms` (`575.5 GB/s`) -> `3.918 ms` (`578.1 GB/s`, `95.1%` of 608 GB/s peak, `1.897×`, `-3.516 ms/step`)**
- `ple_host_gather` host: **`4.789 ms` (W25K) / `2.046 ms` (W25L base) -> `1.003 ms` (`ple_uring_submit=0.461 ms`)**
- `hc_combine -> ple_host_gather` GPU idle gap: **`3.920 ms` (W25K) -> `0.237 ms` (`16.5×` smaller!)**
- `wide_vmm_grow`: **`82.999 ms` ONE-TIME on step 0** (`2.306 ms/step` amortized over 36 steps); `wide_vmm_hit`: **`0.06 µs/call`**!
- `wall`: `42.640 -> 38.341 ms/step`, `gpu_busy`: `34.893 -> 31.630 ms/step` (`83.8%`), `launches`: `1398.0/step`
- **`WC->WR->W` FP16 `HostPrefixCache` round-trip (`run_q4_wc_wr_w.py`):** `WR slot1 restore @@WROK 240 0 6.64`, **`WC_VS_WR_MATCH=16/16` (`QWEN4_W25L_FP16_WC_WR_W_PASS`)**.

## 3. Track B Card-5 Standalone FP16 GDN Summary (Codex Astra 6.3 `high`, `0` spills / 114 kernels)

| Batch | FP32 Pair16 ms | FP16 Pair16 ms | FP16 GB/s | Speedup |
|---|---:|---:|---:|---:|
| s32 | 8.396 | **4.698** | 482.13 | **1.787×** |
| s16 | 4.303 | **2.461** | 460.16 | **1.749×** |

FP32 exact against unfused operators in all 10 cases; FP16 min 20-step cosine `0.99999906`, `0` NaN/Inf/sat, all 16 affected kernels `GRF=128`.

## 4. Track A (`xe2_dsv41_iquant_moe_dpas.hpp`, Opus 5.5 `high`, Card 4) & Live `6× B70 EP=6` Gates

- **Live `6× B70 EP=6` (NEO 26.44, `0` CSR aborts):** `DSV41_W25L_S32_LOSSLESS_0ULP_PASS` (`16/16`, `16/16`, `1/1`, `1/1`); Bal `s32` sanity `67.31 ms/step` / `475.4 tok/s` (`ep_moe_s=2.483s`, matches W25K).
- **Card-4 Cold-DRAM `M=32` `GateUp` vs `DownScale` Breakdown (`0` spills / 373 kernels, `3,737` parity checks, `2,002,635` ASan/UBSan checks):**

| Format | GateUp µs (GB/s) | DownScale µs (GB/s) | E2E µs | `dec` (`WK=4`) | `hyb` (`RC2+SLM`) | `dn_nt1` |
|---|---:|---:|---:|---:|---:|---:|
| IQ2_XXS | 446 (327) | 217 (337) | 663 | 0.880× | 0.865× | 0.969× |
| IQ1_M | 424 (292) | 209 (296) | 634 | 0.849× | 0.788× | 0.978× |
| IQ1_S | 434 (255) | 206 (268) | 640 | 0.833× | 0.807× | 0.958× |
| IQ2_XS | 489 (335) | 237 (346) | 727 | 0.924× | 0.892× | 0.976× |

All `M=32` levers lost (`< 1.05×`), so `deepseek41_graph.hpp` stays unchanged. Crucially, `IQ1_S` (smallest bytes/expert) ran **slowest** in GB/s (`255` vs `IQ2_XS` `335`) at nearly the same latency (~430–489 µs), proving **`ep_moe_s` is per-byte ALU/SLM-LUT dequant-bound**, not DRAM/occupancy-bound.

## 5. Wave-25M Next Targets
1. **Qwen4 `6×1` vs `1×` Gap (`ITL p50 45.3 ms` @ `C=192` vs `1× 33.6 ms`) + `moe_gate_up` (`12.1 ms`):** Profile 6-replica host/CPU/PLE contention under `C=192` (now that 1× hit **`951.21 tok/s`**, `6×1` ceiling is **`~5,700 tok/s`**!) + optimize `moe_gate_up` / `moe_down` (`17.2 ms` combined = `44.9%` of step!).
2. **DeepSeek `6× EP6` `s32` `ep_moe_s` (`2.48s / 39%`):** Target **ALU/SLM-LUT dequant cost per byte** (e.g., packed/byte-LUT or register-resident decode / sharing one expert weight read across tiles) rather than K-split occupancy.
