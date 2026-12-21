# Code-Swarm Wave-25O Results

- **Generated (UTC):** `2026-12-21T23:33:09Z`
- **Engine SHA-256:** `29e74475230062e792dec05655a3c4d479d0d40ef205668f97b03ff7f43eae02` (`2/8` TUs compiled: `qwen4_tu.o`, `mla_moe_tu.o`; `6/8` reused; `215,837,184 B`, `206 MiB`)
- **Base:** Wave-25N `8a67464d37`
- **ELF `.ze_info`:** `images=61 kernels=4889 (+1) spills=6 private_kernels=21 thread_buffer_kernels=33` (`0` new spills)
- **Health:** `7` configs, `18` cells, `errors=0`, `earlyoom_kills=0`, `total_new_gpu_faults=0`, `journalctl_new_gpu_faults=0`
- **Showcase Env:** Zero manual env flags (all B70_* tuning flags unset; native qwen4exp WC=512 + PLE dedup io_uring + Speed mode 6/8 unlocked).

## 1. `6× B70` Code-Swarm Showcase (Wave-25O vs Wave-25N)

| Config | Workload | P | C | W25N Out | W25O Out | Delta | W25O Steady | W25O PF | W25N Hit% | W25O Hit% | W25N ITL p50 | W25O ITL p50 | TTFT p50 ms | Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 96 | 1324.9 | **1722.1** | +30.0% | 2383.3 | 23847.6 | 0.0% | 0.0% | 26.3 | 26.4 | 6535 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 192 | 1593.5 | **1991.0** | +24.9% | 2324.6 | 23659.2 | 0.0% | 0.0% | 35.4 | 35.6 | 12898 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 96 | 2231.6 | **2492.1** | +11.7% | 2622.3 | 62426.9 | 72.6% | 74.5% | 25.9 | 25.9 | 1991 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 192 | 3330.8 | **3774.9** | +13.3% | 3882.7 | 64088.7 | 74.3% | 78.8% | 33.9 | 33.8 | 2366 | 0 |
| `qwen4_xb4_6x1_s32_speed_2k` | independent | 2048 | 192 | new | **2065.5** | new | 2102.7 | 24096.2 | — | 0.0% | — | 32.7 | 12808 | 0 |
| `qwen4_xb4_6x1_s32_speed_2k` | shared_prefix | 2048 | 192 | new | **3851.6** | new | 3957.2 | 58920.4 | — | 76.5% | — | 31.1 | 2555 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 48 | 885.9 | **1049.0** | +18.4% | 1307.8 | 47515.3 | 62.2% | 55.3% | 22.3 | 22.3 | 4544 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 96 | 1092.9 | **1248.6** | +14.2% | 1520.3 | 56681.3 | 72.5% | 70.7% | 29.8 | 29.7 | 6338 | 0 |
| `qwen4_xb4_6x1_s16_balanced_2k` | shared_prefix | 2048 | 96 | 2305.6 | **2229.5** | -3.3% | 2378.1 | 50354.1 | 75.5% | 70.7% | 25.6 | 25.6 | 2418 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 16 | 105.7 | **106.4** | +0.7% | 161.2 | 1168.2 | 0.0% | 0.0% | 54.9 | 54.5 | 21958 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 32 | 112.7 | **113.1** | +0.4% | 172.1 | 1151.8 | 0.0% | 0.0% | 86.6 | 86.2 | 47221 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 64 | 112.8 | **111.9** | -0.7% | 134.9 | 950.0 | 0.0% | 0.0% | 86.8 | 86.2 | 57967 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 16 | 211.5 | **211.9** | +0.2% | 227.4 | 4281.4 | 81.6% | 81.6% | 54.1 | 53.9 | 3492 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 32 | 252.5 | **257.1** | +1.8% | 267.8 | 4590.2 | 84.5% | 84.5% | 85.4 | 85.3 | 5866 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 64 | 262.4 | **263.1** | +0.3% | 269.4 | 3031.4 | 88.5% | 88.5% | 85.8 | 85.7 | 20765 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 16 | 116.7 | **116.8** | +0.1% | 177.7 | 5397.4 | 80.0% | 80.0% | 56.0 | 55.9 | 18976 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 32 | 138.3 | **138.7** | +0.3% | 216.9 | 6415.9 | 83.9% | 83.9% | 89.0 | 88.8 | 31701 | 0 |
| `dsv41_iq2_1x6_s32_lossless_2k` | shared_prefix | 2048 | 32 | 73.5 | **73.4** | -0.1% | 77.3 | 1395.6 | 84.5% | 84.5% | 309.8 | 309.6 | 19576 | 0 |

## 2. Track B: Qwen4 Native `WC=512` + `PLE` Dedup `io_uring` + `--mode speed` (`6/8`) Unlock

- **Codex Astra 6.3 `high` (Card 5), Carbon Pro audit `CLEAN` (`d1fad41e`, `0 P0 / 0 P1`).**
- Native `prefill_chunk_cap=512` (`B70_WIDE_PREFILL_CHUNK_CAP=512`) + `universal_server.py` `default_chunk=512` (`Lossless` stays `<=256`).
- `B70_QWEN4_PREFILL_PLE_OPT=1`: whole-chunk dedup `io_uring` (`0-ULP`, `131 KiB` extra pageable RAM, zero worker threads).
- Unlocked `QualityMode::Speed` (`top_k=6/8`) in `MoeBatch::fast_hc`/`grouped` + `WideTop6` (`0-ULP` across 2.21M outputs, `6+4` kernels `GRF=128` / `0 B` spill on G31 + bmg).

**Card-0 `s32` `WC` 2,048-tok A/B (NEO 26.44):**
- `cap=256 chunk=256 ple_opt=0`: cold `865.1 ms` (`2,367.4 tok/s`), warm `465.3 ms` (`4,401.7 tok/s`)
- `cap=512 chunk=512 ple_opt=0`: cold `716.7 ms` (`2,857.6`), warm `350.9 ms` (`5,836.4`, `+32.6%`)
- **`cap=512 chunk=512 ple_opt=1`:** cold **`571.7 ms` (`3,582.5`, `+51.3%`)**, warm **`347.5 ms` (`5,893.4`, `+33.9%`)**
- **`WC512 -> WR -> W`:** Balanced `16/16` (`restored=512`), Lossless `16/16` (`restored=512`).

**Live Card-0 Qwen4 Wide Decode (default flags, NEO 26.44):**
- `s16` Lossless `f16` `ctx=16384`: **`16/16 (144/144) [EXACT PASS]`**, `543.94 tok/s` (`29.41 ms/step`)
- `s32` Lossless `f16` `ctx=8192`: **`32/32 (288/288) [EXACT PASS]`**, `580.01 tok/s` (`55.17 ms/step`)
- `s16` Balanced `q8_0`: **`643.58 tok/s`** (`24.86 ms/step`, `95/144`)
- `s32` Balanced `q8_0`: **`967.99 tok/s`** (`33.06 ms/step`, `211/288`, `1318.0` launches/step)
- `s32` Speed `q8_0` (`topk=6`): **`1,060.71 tok/s`** (`30.17 ms/step`, **`+9.6%` vs Balanced**, `194/288`)

| Resolver | Procs | M | Pool-7 ms (cold / warm) | Dedup `io_uring` ms (cold / warm) |
|---|---:|---:|---:|---:|
| XeBit4 | 1 | 256 | 23.469 / 0.273 | **5.655 / 0.279** |
| XeBit4 | 1 | 512 | 38.317 / 0.393 | **9.311 / 0.533** |
| XeBit4 | 6 | 256 | 27.888 / 1.683 | **12.404 / 0.433** |
| XeBit4 | 6 | 512 | 50.935 / 3.555 | **24.862 / 1.111** |
| Single | 6 | 256 | 35.576 / 1.660 | **13.052 / 0.468** |
| Single | 6 | 512 | 71.517 / 2.657 | **24.924 / 1.147** |

## 3. Track A: DeepSeek `0-ULP` `__esimd_bfi` I-Quant Dequant (`xe2_dsv41_iquant_moe_dpas.hpp`)

- **Claude Opus 5.5 `high` (Card 4, system driver), Carbon Pro audit `CLEAN` (`fa62fba8`, `0 P0 / 0 P1`).**
- `0-ULP` across 28/28 cells × 2 runs (`gu_diff=0 dn_diff=0 nonfinite=0`), `0` spills / `GRF=128` on both system & NEO 26.44, `SOURCE_CONTRACT_OK` (`157,251` checks), `W25L_MOE_BW_CPU_PASS` (`2,002,635` checks).
- **Live `6× B70 EP=6`:** `DSV41_W25O_S32_LOSSLESS_0ULP_PASS`; Bal `W 32` **`61.68 ms / 518.8 tok/s`** (`forward_s: 5.991 → 5.894 s`, `ep_moe_s: 2.310 → 2.239 s` [`-3.1%`]); Bal `WC 512` `4×2048` `1,156.2 tok/s` (`ep_moe_s: 3.050 → 3.036 s`).

| Format | M / Plan | E2E µs (base → new) | Speedup (r1 / r2) |
|---|---|---|---|
| IQ2_XXS | 512 zipf_hyb | 1776.4 → 1722.2 | **1.031× / 1.034×** |
| IQ2_XXS | 512 uniform8 | 1391.8 → 1362.8 | **1.021× / 1.024×** |
| IQ2_XXS | 64 rc4_8_slm | 999.1 → 981.7 | **1.018× / 1.021×** |
| IQ2_XXS | 1 rc4_noslm | 124.0 → 109.5 | **1.132× / 1.135×** |
| IQ1_M | 512 zipf_hyb | 1999.1 → 1855.7 | **1.077× / 1.078×** |
| IQ1_M | 512 uniform8 | 1509.0 → 1423.2 | **1.060× / 1.065×** |
| IQ1_M | 64 rc4_8_slm | 1097.6 → 1019.6 | **1.076× / 1.057×** |
| IQ1_M | 32 rc4_slm | 554.1 → 533.5 | **1.038× / 1.037×** |
| IQ1_S | 512 zipf_hyb | 1877.0 → 1771.7 | **1.059× / 1.054×** |
| IQ1_S | 512 uniform8 | 1483.9 → 1392.0 | **1.066× / 1.065×** |
| IQ1_S | 64 rc4_8_slm | 1053.2 → 980.6 | **1.074× / 1.075×** |
| IQ1_S | 32 rc4_slm | 553.3 → 508.3 | **1.088× / 1.090×** |
| IQ2_XS | 512 zipf_hyb | 2112.3 → 1999.0 | **1.057× / 1.047×** |
| IQ2_XS | 512 uniform8 | 1677.0 → 1603.4 | **1.046× / 1.039×** |
| IQ2_XS | 1 rc4_noslm | 126.4 → 112.2 | **1.126× / 1.126×** |

**Closed levers (recorded in `notes/deepseek41-1214/DO-NOT-REPEAT.md`):**
- Remove IQ2 &127 narrowing / shl-or sign ops with bfi expecting a big IQ2 win: 0-ULP, but IQ2_XXS gains only 1.00-1.03x at M>=16 (IQ2_XS 1.02-1.06x); those movs were not IQ2's limit
- Treat IQ1 lower GB/s vs IQ2_XXS as a kernel defect: weights/s are within ~6-8% across formats (1.69 vs 1.63 vs 1.60 T weights/s after W25O)
- Wire a >=1.15x MLA Q-tile arm at M=512: best arm (QM8_GATHER / QM16_GATHER) vs live QM8_BLOCK is 1.07-1.14x at pos 0..8192 (under 1.15x bar; keep QM8_GATHER as small 1-2% prefill lead)

## 4. Wave-25P Next Queue (`steveseguin/b70-soft-mxfp4` `63b3d0be` + Track A Leads)
1. **`.st.uc` (`L1=streaming, L2=uncached`) weight loads** on hot `>24 MB` sweeps (Qwen4 `moe_gate_up`/`moe_down`/`lm_head`, DeepSeek `ep_moe_s`/`wo_ab_s`/`qkv_proj_s`/`shexp_s`).
2. **IGC vISA K-loop `mul acc0/macl` + `sycl::group_broadcast` base hoisting.**
3. **16-ch striped `MXFP4` + 4-op FP16 subnormal `E2M1` unpack** (`xe2_dsv41_mxfp4_moe.hpp`).
4. **Low-RAM `io_uring` `O_DIRECT` Engram/Tier-2 + 3-class SLRU + `128 GB`-ready mmap/64 MiB BCS DMA** (cap-tested at `--moe-host-gb 1`).
5. **Track A leads:** `dsv41_ep.hpp` `dispatch_enq` (`1.55 ms/layer` = ~45% of `M=512` `ep_moe_s`) + one-token `QM8_BLOCK → QM8_GATHER` (`1.07–1.14×` on `mla_attn_s`).
