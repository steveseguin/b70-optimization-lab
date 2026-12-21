# Wave-25C Code-Swarm Results (6x Intel Arc Pro B70)

- **Generated (UTC):** `2026-12-21T07:41:26Z`
- **Engine SHA-256:** `c0eb2d461754efd7231263c8ad6c5342ad97fbfbdd1185db7001fce2be2b1ea7`
- **`.ze_info` Spill Audit:** `images=61 kernels=4738 spills=6 private_kernels=21 thread_buffer_kernels=33 new_or_changed=[]`
- **Configs Verified:** `14` | **Errors:** `0` | **Total New GPU Faults:** `0`

## Changes Shipped in Wave-25C
1. **Inkling-2-Mini Wide `slot_chunk=1` XMX Chunked Prefill (`inkling2_wide.hpp`, `B70_INK_WIDE_XMX_PREFILL=1`):** Replaced 1-tok/step `W` prefill on wide Inkling with slot-addressed chunked prefill (`WC`, up to `512` rows/chunk across Ring9 `1024/1152`), `0-ULP` bit-exact.
2. **Qwen4 Wide `HostPrefixCache` (`WR`/`WC` LCP, `qwen4_wide_cache_api.hpp`, `qwen4_graph.hpp`, `b70_engine.cpp`, `B70_QWEN4_WIDE_HOST_CACHE=1`):** Restores FP16/Q8_0 KV, VMM, GDN/PLE recurrent slabs, MTP hidden state, and DFlash-2 rings per slot; online LCP checkpointing with clamped DF2 `keep_from` window.
3. **Qwen4 `first_ple_layer_ - 1` PLE Overlap (`qwen4_graph.hpp`):** Moved async PLE wait from layer 0 to layer 1 (`first_ple_layer_ = 2` on Qwen4-35B-A3B), doubling the GPU overlap window.
4. **Server Scheduler & Low-RAM Cache Sizing (`universal_server.py`):** Lazy `WR` + bounded leader-first burst LCP (`_MAX_LEADER_STREAK=8`) + chunk-only multi-token prefill (`B70_WIDE_PREFILL_CHUNK_ONLY=1`), post-single vision reset (`prompt_had_picture_` P1 fix), and `_multi_replica_default_env()` (`448 MiB/replica` on 16 GiB / 6 replicas for both `s1` and wide).

## Executive Before-vs-After Headline Table (Peak Output Cell per Config: W25A -> W25B -> W25C)

| Config | Cell (wl / prompt / C) | Out tok/s (A -> B -> C) | vs A | vs B | Prefill tok/s (B -> C) | Hit % (B -> C) | TTFT p50 ms (B -> C) | Err C | VRAM GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling2_6x1_s16_lossless` | `shared_prefix / 2048 / C=96` | n/a -> n/a -> **587.7** | **n/a** | n/a | n/a -> **6,420.8** | n/a% -> **0.0%** | n/a -> 27,556 | 0 | 30.07 |
| `inkling2_6x1_s16_lossless_8k` | `independent / 8192 / C=48` | n/a -> n/a -> **149.3** | **n/a** | n/a | n/a -> **6,088.6** | n/a% -> **0.0%** | n/a -> 67,441 | 0 | 30.07 |
| `inkling2_6x1_s8_balanced` | `independent / 2048 / C=48` | 128.2 -> n/a -> **486.9** | **3.80x** | n/a | n/a -> **6,262.4** | n/a% -> **0.0%** | n/a -> 15,492 | 0 | 24.59 |
| `qwen4_q4k_6x1_s8_balanced` | `shared_prefix / 2048 / C=48` | 271.9 -> 888.9 -> **1,182.1** | **4.35x** | 1.33x | 14,354.6 -> **21,377.0** | 0.0% -> **59.2%** | 5,862 -> 1,666 | 0 | 28.00 |
| `qwen4_xb4_6x1_s16_balanced` | `shared_prefix / 2048 / C=96` | n/a -> n/a -> **1,611.9** | **n/a** | n/a | n/a -> **38,965.7** | n/a% -> **71.3%** | n/a -> 1,938 | 0 | 20.99 |
| `qwen4_xb4_6x1_s16_balanced_8k` | `shared_prefix / 8192 / C=48` | n/a -> n/a -> **492.4** | **n/a** | n/a | n/a -> **18,494.9** | n/a% -> **26.7%** | n/a -> 11,322 | 0 | 21.42 |
| `qwen4_xb4_6x1_s1_balanced_8k` | `shared_prefix / 8192 / C=16` | 391.2 -> 396.1 -> **427.0** | **1.09x** | 1.08x | 12,325.7 -> **14,024.2** | 16.2% -> **21.5%** | 6,174 -> 6,346 | 0 | 21.14 |
| `qwen4_xb4_6x1_s1_lossless_8k` | `shared_prefix / 8192 / C=16` | 427.9 -> 406.2 -> **407.6** | **0.95x** | 1.00x | 12,893.7 -> **12,893.6** | 0.6% -> **16.2%** | 5,336 -> 5,560 | 0 | 21.16 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix / 2048 / C=48` | 312.6 -> 937.0 -> **1,188.7** | **3.80x** | 1.27x | 16,074.8 -> **26,053.3** | 0.0% -> **57.4%** | 5,199 -> 1,952 | 0 | 24.20 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix / 8192 / C=48` | 93.0 -> 421.8 -> **537.8** | **5.78x** | 1.28x | 15,963.6 -> **19,470.8** | 0.0% -> **35.5%** | 19,764 -> 9,688 | 0 | 24.55 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix / 2048 / C=48` | 294.0 -> 917.8 -> **1,165.2** | **3.96x** | 1.27x | 14,879.1 -> **24,390.0** | 0.0% -> **59.2%** | 5,574 -> 2,054 | 0 | 24.43 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `shared_prefix / 8192 / C=48` | 91.7 -> 406.0 -> **477.4** | **5.21x** | 1.18x | 14,968.8 -> **17,047.2** | 0.0% -> **35.5%** | 20,673 -> 10,339 | 0 | 25.05 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix / 2048 / C=48` | 292.9 -> 962.0 -> **1,185.1** | **4.05x** | 1.23x | 16,126.6 -> **26,866.6** | 0.0% -> **62.9%** | 5,241 -> 1,414 | 0 | 24.19 |
| `qwen4_xb4_6x1_s8_speed_8k` | `shared_prefix / 8192 / C=48` | 97.9 -> 420.4 -> **529.0** | **5.40x** | 1.26x | 15,851.0 -> **20,667.2** | 0.0% -> **35.5%** | 19,686 -> 10,410 | 0 | 24.55 |

## Wide-Chunk & Cache Diagnostic Deltas (`health_delta.totals` Sums Across Matched Cells)

| Config | `wide_chunk_steps` (B -> C) | `wide_steps` (B -> C) | `wide_cache_restored_tokens` (C) |
|---|---:|---:|---:|
| `inkling2_6x1_s16_lossless` | 0 -> **2,863** | 38,902 -> 15,761 | **0** |
| `inkling2_6x1_s16_lossless_8k` | 0 -> **2,365** | 0 -> 5,712 | **0** |
| `inkling2_6x1_s8_balanced` | 0 -> **637** | 0 -> 5,325 | **0** |
| `qwen4_q4k_6x1_s8_balanced` | 756 -> **550** | 2,940 -> 2,039 | **0** |
| `qwen4_xb4_6x1_s16_balanced` | 1,218 -> **1,734** | 6,993 -> 11,503 | **0** |
| `qwen4_xb4_6x1_s16_balanced_8k` | 0 -> **1,465** | 0 -> 4,826 | **0** |
| `qwen4_xb4_6x1_s1_balanced_8k` | 0 -> **0** | 0 -> 0 | **0** |
| `qwen4_xb4_6x1_s1_lossless_8k` | 0 -> **0** | 0 -> 0 | **0** |
| `qwen4_xb4_6x1_s8_balanced` | 1,071 -> **852** | 5,928 -> 4,801 | **0** |
| `qwen4_xb4_6x1_s8_balanced_8k` | 1,963 -> **1,560** | 5,769 -> 3,643 | **0** |
| `qwen4_xb4_6x1_s8_lossless` | 1,071 -> **845** | 5,934 -> 4,803 | **0** |
| `qwen4_xb4_6x1_s8_lossless_8k` | 1,963 -> **1,560** | 5,722 -> 3,698 | **0** |
| `qwen4_xb4_6x1_s8_speed` | 522 -> **269** | 2,943 -> 2,199 | **0** |
| `qwen4_xb4_6x1_s8_speed_8k` | 1,963 -> **1,561** | 5,733 -> 3,665 | **0** |

## Full Per-Cell Comparison (W25A -> W25B -> W25C)

| Config | Workload | Prompt | C | Out A | Out B | Out C | vs A | vs B | Steady C | Prefill B | Prefill C | Hit% B->C | TTFT p50 B->C | Err C | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling2_6x1_s16_lossless` | `independent` | 2048 | 6 | n/a | n/a | **301.7** | n/a | n/a | 444.9 | n/a | **5,623.6** | n/a%->0.0% | n/a->2,174 | 0 | 0 |
| `inkling2_6x1_s16_lossless` | `independent` | 2048 | 16 | 84.6 | n/a | **377.8** | 4.47x | n/a | 579.3 | n/a | **5,807.5** | n/a%->0.0% | n/a->5,621 | 0 | 0 |
| `inkling2_6x1_s16_lossless` | `independent` | 2048 | 48 | 129.9 | 140.7 | **488.9** | 3.76x | 3.47x | 1,000.8 | 1,252.9 | **6,225.1** | 0.0%->0.0% | 70,624->15,168 | 0 | 0 |
| `inkling2_6x1_s16_lossless` | `independent` | 2048 | 96 | 148.5 | 189.8 | **544.8** | 3.67x | 2.87x | 1,035.4 | 1,675.6 | **6,331.2** | 0.0%->0.0% | 102,149->30,283 | 0 | 0 |
| `inkling2_6x1_s16_lossless` | `shared_prefix` | 2048 | 6 | n/a | n/a | **325.9** | n/a | n/a | 545.5 | n/a | **6,389.3** | n/a%->0.0% | n/a->2,020 | 0 | 0 |
| `inkling2_6x1_s16_lossless` | `shared_prefix` | 2048 | 16 | n/a | n/a | **402.4** | n/a | n/a | 592.0 | n/a | **5,750.1** | n/a%->0.0% | n/a->5,110 | 0 | 0 |
| `inkling2_6x1_s16_lossless` | `shared_prefix` | 2048 | 48 | n/a | n/a | **526.0** | n/a | n/a | 572.3 | n/a | **6,348.6** | n/a%->0.0% | n/a->14,525 | 0 | 0 |
| `inkling2_6x1_s16_lossless` | `shared_prefix` | 2048 | 96 | n/a | n/a | **587.7** | n/a | n/a | 1,202.9 | n/a | **6,420.8** | n/a%->0.0% | n/a->27,556 | 0 | 0 |
| `inkling2_6x1_s16_lossless_8k` | `independent` | 8192 | 16 | n/a | n/a | **126.2** | n/a | n/a | 255.0 | n/a | **5,430.9** | n/a%->0.0% | n/a->23,463 | 0 | 0 |
| `inkling2_6x1_s16_lossless_8k` | `independent` | 8192 | 48 | n/a | n/a | **149.3** | n/a | n/a | 477.3 | n/a | **6,088.6** | n/a%->0.0% | n/a->67,441 | 0 | 0 |
| `inkling2_6x1_s8_balanced` | `independent` | 2048 | 6 | n/a | n/a | **301.6** | n/a | n/a | 478.3 | n/a | **5,615.9** | n/a%->0.0% | n/a->2,133 | 0 | 0 |
| `inkling2_6x1_s8_balanced` | `independent` | 2048 | 16 | 85.8 | n/a | **355.0** | 4.14x | n/a | 518.6 | n/a | **5,243.7** | n/a%->0.0% | n/a->5,592 | 0 | 0 |
| `inkling2_6x1_s8_balanced` | `independent` | 2048 | 48 | 128.2 | n/a | **486.9** | 3.80x | n/a | 966.6 | n/a | **6,262.4** | n/a%->0.0% | n/a->15,492 | 0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `independent` | 2048 | 48 | 300.2 | 897.3 | **947.7** | 3.16x | 1.06x | 1,342.4 | 13,127.3 | **14,500.5** | 0.0%->0.0% | 5,918->5,279 | 0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `shared_prefix` | 2048 | 48 | 271.9 | 888.9 | **1,182.1** | 4.35x | 1.33x | 1,259.0 | 14,354.6 | **21,377.0** | 0.0%->59.2% | 5,862->1,666 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `independent` | 2048 | 16 | 152.9 | 737.3 | **790.3** | 5.17x | 1.07x | 1,040.1 | 11,906.9 | **13,656.0** | 0.0%->0.0% | 1,882->1,814 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `independent` | 2048 | 48 | 213.1 | 1,003.3 | **1,051.0** | 4.93x | 1.05x | 1,586.5 | 14,510.0 | **16,230.0** | 0.0%->0.0% | 5,333->4,855 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `independent` | 2048 | 96 | 224.7 | 949.7 | **1,081.0** | 4.81x | 1.14x | 1,504.1 | 12,945.6 | **17,043.7** | 0.0%->0.0% | 12,024->8,781 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `shared_prefix` | 2048 | 16 | n/a | n/a | **1,065.0** | n/a | n/a | 1,231.6 | n/a | **23,424.7** | n/a%->21.3% | n/a->771 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `shared_prefix` | 2048 | 48 | n/a | n/a | **1,393.3** | n/a | n/a | 1,486.0 | n/a | **32,163.1** | n/a%->59.2% | n/a->1,399 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `shared_prefix` | 2048 | 96 | n/a | n/a | **1,611.9** | n/a | n/a | 1,682.5 | n/a | **38,965.7** | n/a%->71.3% | n/a->1,938 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced_8k` | `shared_prefix` | 8192 | 16 | n/a | n/a | **368.7** | n/a | n/a | 499.9 | n/a | **15,906.1** | n/a%->0.0% | n/a->5,038 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced_8k` | `shared_prefix` | 8192 | 48 | n/a | n/a | **492.4** | n/a | n/a | 722.4 | n/a | **18,494.9** | n/a%->26.7% | n/a->11,322 | 0 | 0 |
| `qwen4_xb4_6x1_s1_balanced_8k` | `shared_prefix` | 8192 | 6 | 368.9 | 349.0 | **365.8** | 0.99x | 1.05x | 1,187.5 | 17,059.6 | **16,790.8** | 0.0%->0.0% | 3,073->3,065 | 0 | 0 |
| `qwen4_xb4_6x1_s1_balanced_8k` | `shared_prefix` | 8192 | 16 | 391.2 | 396.1 | **427.0** | 1.09x | 1.08x | 577.8 | 12,325.7 | **14,024.2** | 16.2%->21.5% | 6,174->6,346 | 0 | 0 |
| `qwen4_xb4_6x1_s1_lossless_8k` | `shared_prefix` | 8192 | 6 | 392.2 | 397.0 | **381.9** | 0.97x | 0.96x | 986.9 | 19,790.5 | **19,174.3** | 0.0%->0.0% | 2,553->2,659 | 0 | 0 |
| `qwen4_xb4_6x1_s1_lossless_8k` | `shared_prefix` | 8192 | 16 | 427.9 | 406.2 | **407.6** | 0.95x | 1.00x | 515.7 | 12,893.7 | **12,893.6** | 0.6%->16.2% | 5,336->5,560 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `independent` | 2048 | 6 | 277.4 | 662.1 | **674.2** | 2.43x | 1.02x | 878.8 | 12,536.0 | **12,372.7** | 0.0%->0.0% | 827->810 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `independent` | 2048 | 16 | 286.8 | 747.4 | **749.0** | 2.61x | 1.00x | 938.6 | 12,971.3 | **12,080.6** | 0.0%->0.0% | 1,725->1,628 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `independent` | 2048 | 48 | 313.9 | 920.4 | **967.4** | 3.08x | 1.05x | 1,402.0 | 14,055.9 | **14,812.5** | 0.0%->0.0% | 5,532->5,069 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix` | 2048 | 6 | 362.2 | 786.8 | **784.8** | 2.17x | 1.00x | 1,045.5 | 18,225.6 | **18,398.8** | 0.0%->0.0% | 500->513 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix` | 2048 | 16 | 271.8 | 921.8 | **978.6** | 3.60x | 1.06x | 1,090.0 | 15,327.8 | **18,037.3** | 0.0%->28.4% | 1,251->728 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix` | 2048 | 48 | 312.6 | 937.0 | **1,188.7** | 3.80x | 1.27x | 1,257.0 | 16,074.8 | **26,053.3** | 0.0%->57.4% | 5,199->1,952 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix` | 8192 | 6 | 78.5 | 327.6 | **328.2** | 4.18x | 1.00x | 786.7 | 17,955.7 | **17,972.5** | 0.0%->0.0% | 2,818->2,859 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix` | 8192 | 16 | 87.9 | 365.8 | **383.8** | 4.37x | 1.05x | 514.5 | 15,721.9 | **15,182.7** | 0.0%->0.6% | 7,037->5,101 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix` | 8192 | 48 | 93.0 | 421.8 | **537.8** | 5.78x | 1.28x | 823.0 | 15,963.6 | **19,470.8** | 0.0%->35.5% | 19,764->9,688 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `independent` | 2048 | 6 | 271.7 | 618.5 | **615.8** | 2.27x | 1.00x | 824.4 | 11,029.1 | **10,990.0** | 0.0%->0.0% | 923->889 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `independent` | 2048 | 16 | 273.5 | 738.4 | **805.8** | 2.95x | 1.09x | 1,050.1 | 11,818.3 | **12,848.9** | 0.0%->0.0% | 2,158->1,946 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `independent` | 2048 | 48 | 334.5 | 862.4 | **932.6** | 2.79x | 1.08x | 1,379.9 | 12,559.0 | **14,125.6** | 0.0%->0.0% | 6,191->5,573 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix` | 2048 | 6 | 363.8 | 749.8 | **732.9** | 2.01x | 0.98x | 981.1 | 17,093.6 | **17,181.2** | 0.0%->0.0% | 562->559 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix` | 2048 | 16 | 273.2 | 878.6 | **988.5** | 3.62x | 1.12x | 1,123.1 | 14,390.5 | **17,363.5** | 0.0%->28.4% | 1,356->860 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix` | 2048 | 48 | 294.0 | 917.8 | **1,165.2** | 3.96x | 1.27x | 1,238.2 | 14,879.1 | **24,390.0** | 0.0%->59.2% | 5,574->2,054 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `shared_prefix` | 8192 | 6 | 82.8 | 309.7 | **319.6** | 3.86x | 1.03x | 785.7 | 16,231.7 | **16,941.8** | 0.0%->0.0% | 3,107->3,045 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `shared_prefix` | 8192 | 16 | 92.1 | 359.6 | **375.5** | 4.08x | 1.04x | 527.0 | 14,830.9 | **14,421.6** | 0.0%->0.6% | 7,359->5,431 | 0 | 0 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `shared_prefix` | 8192 | 48 | 91.7 | 406.0 | **477.4** | 5.21x | 1.18x | 691.2 | 14,968.8 | **17,047.2** | 0.0%->35.5% | 20,673->10,339 | 0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix` | 2048 | 6 | 361.1 | 802.2 | **756.3** | 2.09x | 0.94x | 1,003.5 | 19,345.2 | **16,523.1** | 0.0%->0.0% | 501->591 | 0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix` | 2048 | 16 | 271.7 | 909.7 | **1,002.1** | 3.69x | 1.10x | 1,127.8 | 15,694.2 | **19,601.3** | 0.0%->28.4% | 1,220->758 | 0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix` | 2048 | 48 | 292.9 | 962.0 | **1,185.1** | 4.05x | 1.23x | 1,254.5 | 16,126.6 | **26,866.6** | 0.0%->62.9% | 5,241->1,414 | 0 | 0 |
| `qwen4_xb4_6x1_s8_speed_8k` | `shared_prefix` | 8192 | 6 | 78.4 | 326.7 | **329.8** | 4.21x | 1.01x | 781.0 | 17,916.4 | **18,079.4** | 0.0%->0.0% | 2,786->2,832 | 0 | 0 |
| `qwen4_xb4_6x1_s8_speed_8k` | `shared_prefix` | 8192 | 16 | 88.1 | 374.2 | **377.3** | 4.28x | 1.01x | 500.6 | 15,681.9 | **15,162.0** | 0.0%->0.6% | 6,869->5,155 | 0 | 0 |
| `qwen4_xb4_6x1_s8_speed_8k` | `shared_prefix` | 8192 | 48 | 97.9 | 420.4 | **529.0** | 5.40x | 1.26x | 794.9 | 15,851.0 | **20,667.2** | 0.0%->35.5% | 19,686->10,410 | 0 | 0 |

## Card-0 `B70_PROF=1` PLE Overlap Finding (`qwen4_s8` balanced)
- **Wave-25A (`7.38 tok/step`, `29.497 ms/step`):** `ple_host_gather` host `2.313 ms`, idle gap `1.828 ms` (`0.485 ms` overlapped by 1 layer).
- **Wave-25C (`11.92 tok/step`, `44.235 ms/step`):** `ple_host_gather` host `3.331 ms`, idle gap `2.632 ms` (**`0.699 ms` overlapped by 2 layers**, `1.44x` more hidden gather time).
- **Takeaway:** Layers 0+1 only take `~0.70 ms`, while NVMe random `ple_host_gather` at `B=8` takes `3.33 ms`. Eliminating the remaining `~2.6 ms/step` stall requires starting PLE prefetch earlier (e.g., during `df2_draft`), increasing `ple_cache` hit rate, or using `--ple-vram` where VRAM permits.

## Verification Receipts
- **Installed Binary SHA-256:** `c0eb2d461754efd7231263c8ad6c5342ad97fbfbdd1185db7001fce2be2b1ea7` (`arcane/build/b70_engine` == `~/.local/bin/b70_engine`).
- **`.ze_info` Spill Audit:** `images=61 kernels=4738 spills=6 private_kernels=21 thread_buffer_kernels=33 new_or_changed=[]`.
- **Live Card-0 `0-ULP` Parity (`TOTAL_NEW_GPU_FAULTS=0`):**
  - `INKLING_WC_RING9_0ULP_PASS=1` (slot 0, slot 5, and slot 0 reuse across Ring9 `1024/1152 -> 2048`)
  - `INKLING_WC_ERR_ISOLATION_PASS=1` (invalid nonzero `pos0` returns `@@ERR bad_wide_args` without `needs_reset`)
  - `QWEN4_S8_WR_2K_0ULP_PASS=1` (`@@WROK 1600 0 14.19`)
  - `QWEN4_S16_WR_2K_0ULP_PASS=1` (`@@WROK 1600 0 13.60`)
  - `QWEN4_S8_WR_8K_0ULP_PASS=1` (`@@WROK 6400 0 33.14`)
  - `QWEN4_S1_PLE_OVERLAP_0ULP_PASS=1`
- **Offline Gates:** `test_universal_server.py` (`165/165 OK`), `test_bench_code_swarm.py` (`3/3 OK`), `test_vision_mode_collision_and_wide_ctx.py` (`PASS`), `test_w25c_inkling_wide_chunk_cpu` (`25,391/25,391 PASS` `-O2` + ASan/UBSan), `test_w25c_qwen4_wide_cache_cpu` (`PASS` `-O2` + ASan/UBSan), `test_w25b_prefix_lcp_cpu` (`PASS` `-O2` + ASan/UBSan), `test_dsv41_w25b_lcp_split_cpu` (`96,333/96,333 PASS` `-O2` + ASan/UBSan), `analyze_arcane_tu_coupling.py` (`Boundary violations (0)`).
