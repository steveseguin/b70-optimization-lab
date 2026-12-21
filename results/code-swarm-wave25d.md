# Wave-25D Code-Swarm Results — DeepSeek-V4.1-Flash-1214 Wide Continuous Batching (6x Intel Arc Pro B70)

- **Generated (UTC):** `2026-12-21T09:10:04Z`
- **Engine SHA-256:** `c13f4d93aa6dab1688782e6a6f8d46c9da1da6c98fa834b96a81aefc833cf4d4`
- **`.ze_info` Spill Audit:** `images=61 kernels=4739 spills=6 private_kernels=21 thread_buffer_kernels=33 new_or_changed=[]`
- **Parity Gate:** `DSV41_W25D_WIDE_0ULP_PASS=1` (`s1`/`s8`/`s16`, `WR` LCP `1500/1500` in `5.49 ms`, `30/30` P2P edges, `min_free_gib`: `s1=5.033`, `s8=4.895`, `s16=4.783 GiB`)
- **Configs Verified:** `7` | **Cells Verified:** `20` | **Errors:** `0` | **Total New GPU Faults:** `0`

## Changes Shipped in Wave-25D
1. **DeepSeek-V4.1-Flash-1214 `--slots 2..16` Continuous Batching (`mla_moe_tu.o` 1-GPU-TU isolated):** Added per-slot MLA/window/source/mirror/engram history/position/LCP caches, `kMaxWideSlots=16`, async `set_wide_positions` kernel, batched `W`/`WN` projections + EP6 MoE + head with per-slot attention/indexer, and `WC` single-slot chunked prefill.
2. **Wide `HostPrefixCache` Bridge (`dsv41_wide_cache_api.hpp`, `mla_moe_tu.cpp`, `b70_engine.cpp`):** Host-only `<cstdint>` API bridging `WR` wide prefix restore + online LCP checkpoints across slots (`B70_DSV41_WIDE_HOST_CACHE=1`).
3. **Server / Benchmark / Coupling Enablement:** Updated `universal_server.py` (`DEEPSEEK41_MAX_SLOTS = 16`, `--draft`/`--lookup` validation), `bench_code_swarm.py` (`slots 1..16`, `drafter='auto'`), and `tools/analyze_arcane_tu_coupling.py` (`Boundary violations (0)`).
4. **Audit Hardening:** Fixed Carbon Pro Track A P2s (`slot_engram_hist_[slot]->commit_pos()`, `reserve()`, avoid double D2H save, `clear_slot_lcp` on mode switch) and Track B P2s (`lookup` check order, slot 0 sync, test hardening).

## Executive Peak Output Table (Per Config)

| Config | Mode | Slots | Peak Cell (wl / prompt / C) | Out tok/s | Steady tok/s | Prefill tok/s | Hit % | Hit tok/s | TTFT p50 ms | ITL p50 ms | Tasks/min | Err | Faults | VRAM GiB/card |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s16_balanced_2k` | `balanced` | 16 | `shared_prefix / 2048 / C=32` | **142.0** | 145.4 | **1,522.1** | 84.9% | 1,291.8 | 13,873 | 93.6 | 33.6 | 0 | 0 | 27.145 |
| `dsv41_iq2_1x6_s16_balanced_8k` | `balanced` | 16 | `shared_prefix / 8192 / C=16` | **62.9** | 114.3 | **3,327.2** | 69.3% | 2,305.3 | 32,209 | 124.3 | 14.7 | 0 | 0 | 27.145 |
| `dsv41_iq2_1x6_s16_lossless_2k` | `lossless` | 16 | `shared_prefix / 2048 / C=32` | **53.2** | 55.1 | **556.2** | 84.9% | 472.1 | 39,356 | 238.0 | 12.6 | 0 | 0 | 27.150 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `balanced` | 8 | `shared_prefix / 2048 / C=32` | **135.6** | 138.6 | **1,096.2** | 84.9% | 930.4 | 22,418 | 49.2 | 32.1 | 0 | 0 | 26.979 |
| `dsv41_iq2_1x6_s8_balanced_8k` | `balanced` | 8 | `shared_prefix / 8192 / C=16` | **63.5** | 96.5 | **2,321.9** | 69.3% | 1,608.7 | 35,731 | 60.5 | 14.9 | 0 | 0 | 26.976 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `lossless` | 8 | `shared_prefix / 2048 / C=16` | **47.4** | 50.3 | **436.3** | 80.8% | 352.7 | 28,202 | 135.7 | 11.1 | 0 | 0 | 26.982 |
| `dsv41_iq2_1x6_s8_speed_2k` | `speed` | 8 | `shared_prefix / 2048 / C=32` | **140.7** | 143.8 | **1,132.2** | 84.9% | 960.9 | 23,517 | 47.7 | 33.0 | 0 | 0 | 26.976 |

## Full Per-Cell Results (Wave-25D)

| Config | Workload | Prompt | C | OK/Tot | Out tok/s | Steady | Prefill | Uncached PF | Hit % | Hit tok/s | TTFT p50 | TTFT p95 | ITL p50 | ITL p95 | Tasks/min | Wide Steps | Chunk Steps | VRAM GiB | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s16_balanced_2k` | `independent` | 2048 | 16 | 16/16 | **79.5** | 122.0 | 1,018.6 | 1,018.6 | 0.0% | 0.0 | 25,438 | 28,190 | 94.3 | 170.4 | 18.6 | 418 | 122 | 27.145 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k` | `independent` | 2048 | 32 | 32/32 | **78.2** | 94.5 | 712.4 | 712.4 | 0.0% | 0.0 | 40,983 | 81,717 | 94.1 | 283.8 | 18.3 | 886 | 244 | 27.145 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k` | `shared_prefix` | 2048 | 16 | 16/16 | **141.3** | 147.9 | 3,801.5 | 728.1 | 80.8% | 3,073.5 | 3,570 | 5,722 | 89.4 | 94.4 | 33.9 | 291 | 21 | 27.145 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_2k` | `shared_prefix` | 2048 | 32 | 32/32 | **142.0** | 145.4 | 1,522.1 | 230.3 | 84.9% | 1,291.8 | 13,873 | 33,731 | 93.6 | 95.7 | 33.6 | 564 | 38 | 27.145 | 0 | 0 |
| `dsv41_iq2_1x6_s16_balanced_8k` | `shared_prefix` | 8192 | 16 | 16/16 | **62.9** | 114.3 | 3,327.2 | 1,021.9 | 69.3% | 2,305.3 | 32,209 | 34,066 | 124.3 | 126.4 | 14.7 | 418 | 145 | 27.145 | 0 | 0 |
| `dsv41_iq2_1x6_s16_lossless_2k` | `shared_prefix` | 2048 | 16 | 16/16 | **52.4** | 56.2 | 1,198.9 | 229.6 | 80.8% | 969.3 | 12,174 | 18,311 | 237.3 | 241.1 | 12.3 | 291 | 21 | 27.150 | 0 | 0 |
| `dsv41_iq2_1x6_s16_lossless_2k` | `shared_prefix` | 2048 | 32 | 32/32 | **53.2** | 55.1 | 556.2 | 84.2 | 84.9% | 472.1 | 39,356 | 91,899 | 238.0 | 241.9 | 12.6 | 564 | 38 | 27.150 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `independent` | 2048 | 8 | 8/8 | **79.1** | 131.6 | 1,045.6 | 1,045.6 | 0.0% | 0.0 | 12,200 | 13,271 | 49.4 | 50.0 | 18.5 | 327 | 59 | 26.979 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `independent` | 2048 | 16 | 16/16 | **76.5** | 91.9 | 703.5 | 703.5 | 0.0% | 0.0 | 19,243 | 40,923 | 49.3 | 54.2 | 17.9 | 700 | 122 | 26.979 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `independent` | 2048 | 32 | 32/32 | **76.1** | 83.2 | 614.7 | 614.7 | 0.0% | 0.0 | 47,698 | 94,886 | 49.4 | 261.9 | 17.8 | 1369 | 244 | 26.979 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `shared_prefix` | 2048 | 8 | 8/8 | **104.4** | 116.9 | 2,916.5 | 908.2 | 68.9% | 2,008.3 | 5,121 | 6,048 | 49.0 | 51.0 | 26.1 | 297 | 26 | 26.979 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `shared_prefix` | 2048 | 16 | 16/16 | **133.6** | 139.6 | 1,280.8 | 245.3 | 80.8% | 1,035.5 | 7,141 | 17,555 | 48.0 | 49.8 | 32.1 | 538 | 21 | 26.979 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_2k` | `shared_prefix` | 2048 | 32 | 32/32 | **135.6** | 138.6 | 1,096.2 | 165.8 | 84.9% | 930.4 | 22,418 | 47,100 | 49.2 | 50.1 | 32.1 | 1068 | 38 | 26.979 | 0 | 0 |
| `dsv41_iq2_1x6_s8_balanced_8k` | `shared_prefix` | 8192 | 16 | 16/16 | **63.5** | 96.5 | 2,321.9 | 713.2 | 69.3% | 1,608.7 | 35,731 | 48,988 | 60.5 | 61.3 | 14.9 | 673 | 145 | 26.976 | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `independent` | 2048 | 8 | 8/8 | **23.3** | 45.1 | 262.2 | 262.2 | 0.0% | 0.0 | 49,770 | 53,031 | 137.1 | 139.3 | 5.5 | 328 | 59 | 26.982 | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `independent` | 2048 | 16 | 16/16 | **22.8** | 30.2 | 198.9 | 198.9 | 0.0% | 0.0 | 85,865 | 144,864 | 136.8 | 139.5 | 5.3 | 666 | 122 | 26.982 | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `shared_prefix` | 2048 | 8 | 8/8 | **35.4** | 49.8 | 819.5 | 255.2 | 68.9% | 564.3 | 18,903 | 21,608 | 136.9 | 139.1 | 8.6 | 288 | 26 | 26.982 | 0 | 0 |
| `dsv41_iq2_1x6_s8_lossless_2k` | `shared_prefix` | 2048 | 16 | 16/16 | **47.4** | 50.3 | 436.3 | 83.5 | 80.8% | 352.7 | 28,202 | 51,485 | 135.7 | 138.1 | 11.1 | 539 | 21 | 26.982 | 0 | 0 |
| `dsv41_iq2_1x6_s8_speed_2k` | `shared_prefix` | 2048 | 16 | 16/16 | **137.9** | 143.9 | 1,322.1 | 253.2 | 80.8% | 1,068.9 | 6,718 | 17,004 | 46.6 | 48.0 | 33.2 | 539 | 21 | 26.976 | 0 | 0 |
| `dsv41_iq2_1x6_s8_speed_2k` | `shared_prefix` | 2048 | 32 | 32/32 | **140.7** | 143.8 | 1,132.2 | 171.3 | 84.9% | 960.9 | 23,517 | 45,608 | 47.7 | 48.3 | 33.0 | 1068 | 38 | 26.976 | 0 | 0 |

## Direct Comparison vs Wave-25A/25B `s1` Baseline (Matched Prompt / Mode)

| Mode / Prompt | Workload / C | W25A `s1` Out | W25B `s1` Out | W25D `s8` Out | W25D `s16` Out | W25B `s1` PF | W25D `s8` PF | W25D `s16` PF | W25D vs W25A |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced` / 2048 | `shared_prefix` / C=16 | 56.0 | 76.8 | **133.6** | **141.3** | 466.6 | **1,280.8** | **3,801.5** | **2.52x** (`8.15x` PF) |
| `balanced` / 2048 | `shared_prefix` / C=8 | 58.9 (C=6) | 71.0 (C=6) | **104.4** | n/a | 614.5 (C=6) | **2,916.5** | n/a | **1.77x** vs C=6 |
| `balanced` / 8192 | `shared_prefix` / C=16 | 31.0 (C=6) | 46.1 (C=6) | **63.5** | **62.9** | n/a | **2,321.9** | **3,327.2** | **2.05x** vs C=6 |
| `lossless` / 2048 | `shared_prefix` / C=16 | 23.5 (C=6) | 35.9 (C=6) | **47.4** | **52.4** | 293.4 (C=6) | **436.3** | **1,198.9** | **2.23x** vs C=6 |

## Live `B70_DSV41_BLOCK_PROFILE=1` Decode Breakdown (`P=128`)

| Profile | ms/step | Agg tok/s (prof) | chunks | tokens | ep_moe | mla_attn | wo_ab | qkv_proj | shexp | router_top6 | select_topk | hc_norm | handoff_engram | head | commit_src |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s8 balanced P=128 steps=64` | 57.54 | 139.0 | 72 | 1536 | 2.152s (37.7%) | 0.970s (17.0%) | 0.718s (12.6%) | 0.600s (10.5%) | 0.295s (5.2%) | 0.149s (2.6%) | 0.192s (3.4%) | 0.281s (4.9%) | 0.224s (3.9%) | 0.089s (1.6%) | 0.039s (0.7%) |
| `s16 balanced P=128 steps=64` | 86.16 | 185.7 | 80 | 3072 | 2.292s (26.1%) | 1.804s (20.5%) | 1.354s (15.4%) | 1.066s (12.1%) | 0.577s (6.6%) | 0.433s (4.9%) | 0.360s (4.1%) | 0.358s (4.1%) | 0.281s (3.2%) | 0.160s (1.8%) | 0.102s (1.2%) |
| `s8 lossless P=128 steps=32` | 84.94 | 94.2 | 40 | 1280 | 2.425s (34.7%) | 0.814s (11.6%) | 1.292s (18.5%) | 0.903s (12.9%) | 0.633s (9.0%) | 0.113s (1.6%) | 0.129s (1.8%) | 0.180s (2.6%) | 0.337s (4.8%) | 0.132s (1.9%) | 0.037s (0.5%) |

## Key Findings & Wave-25E Optimization Leads
- **Massive `B=8 -> B=16` Dense Scaling Cliff Exposed:** `ep_moe_s` grew only `+6.5%` (`2.152 -> 2.292 s`) for 2x users, whereas `M<=8`-capped Balanced dense paths jumped sharply: `wo_ab_s +88.6%`, `qkv_proj_s +77.6%`, `shexp_s +95.9%`, `router_top6_s +190.8%`.
- **Per-Row Attention / Indexer Loop:** `mla_attn_s + select_topk_s + commit_src_s` is already `25.8%` (`2.266 s` of `8.787 s`) of `s16` Balanced at `P=128` and grows with context (`ITL p50`: `93.6 ms` at 2K -> `124.3 ms` at 8K). True batched multi-slot attention + lightning top-k kernels are a high-ROI Wave-25E target.
- **`WC` Prefill Chunk Size:** Test `B70_WIDE_PREFILL_CHUNK=512` (vs `256`) for DeepSeek-V4.1.
