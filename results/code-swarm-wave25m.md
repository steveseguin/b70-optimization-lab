# Code-Swarm Wave-25M Results

- **Generated (UTC):** `2026-12-21T20:57:25Z`
- **Engine SHA-256:** `0ed5ef68e515d165a27d0f02ca87a780b7b11ca026b2011758af7b6a43b5dfd4` (`2/8` TUs compiled: `qwen4_tu.o`, `mla_moe_tu.o`; `6/8` reused; `206 MiB`, `-0.7 MiB`)
- **Base:** Wave-25L `5cdaf229d3`
- **ELF `.ze_info`:** `images=61 kernels=4871 (+5) spills=6 private_kernels=21 thread_buffer_kernels=33` (`0` new spills)
- **Health:** `6` configs, `16` cells, `errors=0`, `earlyoom_kills=0`, `total_new_gpu_faults=0`, `journalctl_new_gpu_faults=0`
- **Showcase Env:** Zero manual env flags (B70_WIDE_SLOT_CTX, B70_QWEN4_WIDE_FAST_B32, B70_QWEN4_WIDE_HC_B32, B70_GDN_WIDE_OPT, B70_QWEN4_GDN_STATE_F16, B70_QWEN4_WIDE_PLE_URING, B70_QWEN4_WIDE_QSA_SPLITK, B70_WIDE_PREFILL_CHUNK, B70_WIDE_MAX_LEADER_STREAK, B70_DSV41_MOE_S32_FAST, B70_DSV41_MOE_S32_BW all unset).

## 1. `6× B70` Code-Swarm Showcase (Wave-25M vs Wave-25L)

| Config | Workload | P | C | W25L Out | W25M Out | Delta | W25M Steady | W25M PF | Hit % | W25L ITL p50 | W25M ITL p50 | TTFT p50 ms | Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 16 | 102.9 | **106.2** | +3.1% | 158.0 | 1165.1 | 0.0% | 57.1 | 54.6 | 22031 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 32 | 108.3 | **111.6** | +3.1% | 170.0 | 1150.4 | 0.0% | 93.8 | 90.3 | 46749 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 64 | 107.1 | **110.1** | +2.8% | 132.5 | 940.8 | 0.0% | 93.8 | 90.3 | 58838 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 16 | 204.2 | **211.0** | +3.3% | 226.2 | 4255.9 | 81.6% | 56.3 | 54.1 | 3537 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 32 | 238.1 | **245.4** | +3.1% | 255.4 | 4542.6 | 84.5% | 92.8 | 89.1 | 5986 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 64 | 246.2 | **254.8** | +3.5% | 260.9 | 2952.3 | 88.5% | 93.1 | 89.4 | 21325 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 16 | 113.3 | **116.7** | +3.0% | 177.3 | 5392.4 | 80.0% | 58.3 | 56.0 | 18991 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 32 | 132.5 | **135.9** | +2.6% | 208.0 | 6381.0 | 83.9% | 96.2 | 92.8 | 32526 | 0 |
| `dsv41_iq2_1x6_s32_lossless_2k` | shared_prefix | 2048 | 32 | 73.5 | **73.5** | -0.1% | 77.3 | 1399.5 | 84.5% | 309.4 | 309.9 | 19497 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 96 | 1063.1 | **1279.7** | +20.4% | 1354.4 | 14885.1 | 0.0% | 42.8 | 27.1 | 10140 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 192 | 1350.8 | **1586.8** | +17.5% | 1942.3 | 16940.2 | 0.0% | 52.1 | 36.5 | 19226 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 96 | 1618.5 | **2328.9** | +43.9% | 2483.9 | 60278.7 | 75.5% | 42.2 | 26.6 | 2185 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 192 | 2738.4 | **3111.3** | +13.6% | 3200.7 | 42491.4 | 71.6% | 45.3 | 34.7 | 3874 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 48 | 746.7 | **708.4** | -5.1% | 879.8 | 24918.0 | 55.3% | 26.1 | 22.2 | 5542 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 96 | 701.6 | **927.9** | +32.3% | 1166.8 | 36777.5 | 69.8% | 80.1 | 30.4 | 9899 | 0 |
| `qwen4_xb4_6x1_s16_balanced_2k` | shared_prefix | 2048 | 96 | 1618.5 | **2221.7** | +37.3% | 2359.3 | 49899.8 | 73.6% | 42.0 | 26.5 | 2559 | 0 |

## 2. Track B: Qwen4 Split-T GQA-8 Wide QSA (`qwen4_wide_qsa.hpp`) + `universal_server.py` (`chunk=512`, late-peer LCP probe)

- **Codex Astra 6.3 `high` (Card 5, NEO 26.44), Carbon Pro audit `CLEAN` (`954a0128`, `0 P0 / 0 P1`).**
- All 40/40 standalone cases `max_abs_err <= 7.153e-7`, `5/5` new `.ze_info` kernels `GRF=128` / `0 B` spill/private/scratch, Lossless untouched, `172/172` `test_universal_server.py` PASS, `WC512` host test PASS.
- Cooperative SLM won over direct L1 (`B16×8192`: `0.764 → 0.487 ms` Q8, `1.047 → 0.509 ms` FP16).

| KV | B | Seq Len | Splits | Old ms | Split-T ms | Eff GB/s | Gain | max_abs_err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8 | 8 | 2048 | 16 | 0.22490 | **0.06485** | 274.9 | **3.47×** | 3.427e-07 |
| Q8 | 8 | 8192 | 16 | 1.09804 | **0.25216** | 282.8 | **4.35×** | 4.172e-07 |
| Q8 | 16 | 2048 | 8 | 1.47858 | **0.12894** | 276.5 | **11.47×** | 5.066e-07 |
| Q8 | 16 | 8192 | 8 | 5.93942 | **0.48694** | 292.9 | **12.20×** | 4.023e-07 |
| Q8 | 32 | 2048 | 4 | 1.54885 | **0.24414** | 292.1 | **6.34×** | 5.066e-07 |
| Q8 | 32 | 8192 | 4 | 6.19937 | **0.95106** | 299.9 | **6.52×** | 4.619e-07 |
| F16 | 16 | 8192 | 8 | 4.38168 | **0.50923** | 527.1 | **8.60×** | 4.396e-07 |
| F16 | 32 | 2048 | 4 | 1.09426 | **0.26486** | 506.7 | **4.13×** | 3.874e-07 |

**Live Card-0 Qwen4 Gates (default flags, NEO 26.44):**
- `s16` Lossless `f16` `ctx=16384`: **`16/16 (144/144) [EXACT PASS]`**, `543.43 tok/s` (`29.44 ms/step`)
- `s32` Lossless `f16` `ctx=8192`: **`32/32 (288/288) [EXACT PASS]`**, `577.78 tok/s` (`55.38 ms/step`)
- `s16` Balanced `q8_0`: **`623.71 tok/s`** (`25.65 ms/step`, `95/144`, `7/16` exact)
- `s32` Balanced `q8_0`: **`939.50 tok/s`** (`34.06 ms/step`, `211/288`, `17/32` exact)
- `WC512 -> WR -> W` FP16 `HostPrefixCache`: **`WR slot1 restore @@WROK 512 0 6.94`, `WC512_VS_WR_MATCH=16/16` (`QWEN4_W25M_WC512_WR_W_PASS`)**

## 3. Track A: DeepSeek `M=32` `0-ULP` I-Quant Dequant (`xe2_dsv41_iquant_moe_dpas.hpp`)

- **Claude Opus 5.5 `high` (Card 4, system driver), Carbon Pro audit `CLEAN` (`55fa873e`, `0 P0 / 0 P1`).**
- `sign8_from7` + `es::cbit` parity + in-place SLM byte offset (IQ2 ALU `150 → 92 ops/512 weights`), `slm_gather<uint16_t>` + in-place mask/mul on `kIq1mPacked2b` (same 4 KiB LUT), and `IQ1_S` `qs` pair hoist (skipped only on paired unpacked-LUT `M<=8` GateUp). `601` kernels `0` spills / `0` private, `454/454` DPAS kernels `GRF=128`, `0-ULP` byte-exact (`gu_diff=0 dn_diff=0`).
- **Live `6× B70 EP=6`:** `DSV41_W25M_S32_LOSSLESS_0ULP_PASS` (`16/16`, `16/16`, `1/1`, `1/1`); Bal `s32` **`66.48 ms/step` / `481.3 tok/s`** (vs W25L `67.31 ms / 475.4 tok/s`, `ep_moe_s: 2.483 → 2.313 s`, **`-6.7%`**).

| Format | M | E2E µs (base → new) | Speedup (run1 / run2) | Notes |
|---|---:|---:|---:|---|
| IQ2_XXS | 32 | 691.8 → **525.8** | **1.316× / 1.308×** | GU 315→413, DN 321→427 GB/s |
| IQ2_XXS | 16 | 451.6 → **364.6** | **1.239× / 1.230×** | 0-ULP |
| IQ2_XXS | 8 | 280.0 → **252.3** | **1.110× / 1.113×** | 0-ULP |
| IQ2_XXS | rc8 | 266.6 → **233.3** | **1.143× / 1.140×** | 0-ULP |
| IQ1_M | 32 | 658.0 → **566.6** | **1.161× / 1.167×** | GU 281→324, DN 287→339 GB/s |
| IQ1_M | 16 | 424.6 → **367.5** | **1.155× / 1.145×** | 0-ULP |
| IQ1_S | 32 | 638.5 → **548.2** | **1.165× / 1.161×** | GU 255→297, DN 270→314 GB/s |
| IQ1_S | 16 | 407.0 → **357.7** | **1.138× / 1.121×** | 0-ULP |
| IQ1_S | 8 | 262.7 → **249.9** | **1.051× / 1.051×** | 0-ULP |
| IQ2_XS | 32 | 770.6 → **609.3** | **1.265× / 1.264×** | GU 333→394, DN 292→424 GB/s |
| IQ2_XS | 16 | 513.5 → **408.0** | **1.259× / 1.215×** | 0-ULP |
| IQ2_XS | 8 | 291.7 → **262.6** | **1.111× / 1.117×** | 0-ULP |

**Closed levers (recorded in `notes/deepseek41-1214/DO-NOT-REPEAT.md`):**
- Stride-20 B SLM LUT (bank-conflict hypothesis): 20.5 vs 31 G msgs/s (0.66x, 16 B layout already fastest)
- Next-K-block L1 weight prefetch: IQ2_XXS M=32 1.127x vs 1.317x, IQ1_M 0.868x, IQ1_S M=16 DN 0.735x
- Manual t0/t1 interleave: compiler already interleaves gathers and DPAS across paired tiles

## 4. Wave-25N Next Targets
1. **Qwen4 `moe_gate_up` + `moe_down` (`17.2 ms` = `45%` of card step) & `6×1` `8K C=48` prefix hit (`55.3%`):** Profile `qwen4_xb4_6x1_s32_balanced_8k` replica `WC` distribution (why `8K C=48` stayed `55.3%` vs `2K C=96` `75.5%` / `60,279` prefill tok/s) and attack `MoeGroupedXmxXeBit4Kernel` (`xe2_xebit4.hpp` — check TU isolation first!).
2. **DeepSeek `6× EP6` `ep_moe_s` (`2.31s`) / `wo_ab_s` (`1.10s`) / `qkv_proj_s` (`0.77s`):** Track A noted ~12 extra `mov`s/512 weights from compiler narrowing `& 127` in IQ2 sign handling; plus evaluate `wo_ab`/`qkv_proj` fusion or `M=32` `router_d2h` (`0.264s`) overlap.
