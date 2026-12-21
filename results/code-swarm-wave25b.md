# Wave-25B Code-Swarm Results (6x Intel Arc Pro B70)

- **Generated (UTC):** `2026-12-21T06:31:51Z`
- **Engine SHA-256:** `f16d05328c1716bc92ea47cee4cb3a96d31848345726cba24e7903d482e97f71`
- **`.ze_info` Spill Audit:** `images=61 kernels=7995 EXACT_MATCH spills=6 private=21 (0 new, 0 changed)`
- **Configs Verified:** `17` | **Matched Errors:** `151 -> 0` | **Total New GPU Faults:** `0`

## Changes Shipped in Wave-25B
1. **Qwen4 True XMX Wide Prefill (`qwen4_graph.hpp`, `B70_QWEN4_WIDE_XMX_PREFILL=1`):** Replaced 8-row `MV_MAX` wide chunk cap with `M=1..256` XMX `slot_chunk_pass_xmx` and enabled `WC` across both `slots=2..8` spec and `slots=9..16+` plain wide.
2. **Online LCP Shared-Prefix Checkpointing (`prefix_lcp_tracker.hpp`, `qwen4_graph.hpp`, `deepseek41_graph.hpp`, `B70_HOST_CACHE_LCP=1`):** Zero-SYCL ring tracker splits prefills at the longest common prefix boundary (`kMinPrefixTokens=64`, `kMinGainTokens=64`, `kMinTailTokens=16`) to snapshot and reuse shared repo prefixes automatically, with protected-prefix retention.
3. **Server Throughput & Low-RAM Safety (`universal_server.py`):** `ThreadingHTTPServer.request_queue_size = 256`, default `B70_WIDE_PREFILL_CHUNK = 256` (up from `64`), load-aware multi-replica prefix affinity on wide replicas, and `_multi_replica_default_env()` auto-scaling `B70_PLE_CACHE_ROWS` / `B70_HOST_CACHE_MB` on `< 32 GiB` hosts (`0` `earlyoom` kills across all 17 showcase runs with zero manual env overrides).

## Executive Before-vs-After Headline Table (Peak Output Cell per Config)

| Config | Cell (wl / prompt / C) | Out tok/s (A -> B) | Speedup | Steady (A -> B) | Prefill tok/s (A -> B) | PF Gain | Hit % (A -> B) | TTFT p50 ms (A -> B) | Err (A -> B) | VRAM GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s1_balanced` | `shared_prefix / 2048 / C=16` | 56.0 -> **76.8** | **1.37x** | 57.1 -> 78.4 | 450.3 -> **466.6** | 1.04x | 0.0% -> 80.8% | 36,414 -> 24,603 | 0 -> 0 | 28.70 |
| `dsv41_iq2_1x6_s1_balanced_8k` | `shared_prefix / 8192 / C=6` | 31.0 -> **46.1** | **1.49x** | 34.7 -> 55.2 | 1,093.2 -> **1,643.9** | 1.50x | 0.0% -> 57.9% | 26,055 -> 15,317 | 0 -> 0 | 28.70 |
| `dsv41_iq2_1x6_s1_lossless` | `shared_prefix / 2048 / C=6` | 23.5 -> **35.9** | **1.53x** | 25.6 -> 41.7 | 169.6 -> **293.4** | 1.73x | 0.0% -> 72.7% | 33,183 -> 22,087 | 0 -> 0 | 28.70 |
| `dsv41_iq2_1x6_s1_lossless_8k` | `shared_prefix / 8192 / C=6` | 10.5 -> **17.6** | **1.67x** | 12.1 -> 22.8 | 359.4 -> **599.9** | 1.67x | 0.0% -> 57.9% | 79,673 -> 51,062 | 0 -> 0 | 28.70 |
| `inkling2_6x1_s16_lossless` | `independent / 2048 / C=96` | 148.5 -> **189.8** | **1.28x** | 430.7 -> 530.4 | 1,327.1 -> **1,675.6** | 1.26x | 0.0% -> 0.0% | 81,232 -> 102,149 | 38 -> 0 | 30.06 |
| `qwen4_q4k_6x1_s8_balanced` | `independent / 2048 / C=48` | 300.2 -> **897.3** | **2.99x** | 713.7 -> 1,345.0 | 2,584.6 -> **13,127.3** | 5.08x | 0.0% -> 0.0% | 30,864 -> 5,918 | 0 -> 0 | 28.00 |
| `qwen4_xb4_6x1_s16_balanced` | `independent / 2048 / C=48` | 213.1 -> **1,003.3** | **4.71x** | 417.1 -> 1,496.2 | 1,657.4 -> **14,510.0** | 8.75x | 0.0% -> 0.0% | 36,364 -> 5,333 | 5 -> 0 | 20.99 |
| `qwen4_xb4_6x1_s1_balanced` | `shared_prefix / 2048 / C=16` | 782.2 -> **994.0** | **1.27x** | 857.9 -> 1,079.9 | 8,552.7 -> **7,319.7** | 0.86x | 0.0% -> 28.4% | 2,086 -> 1,710 | 0 -> 0 | 21.09 |
| `qwen4_xb4_6x1_s1_balanced_8k` | `shared_prefix / 8192 / C=16` | 391.2 -> **396.1** | **1.01x** | 496.1 -> 515.1 | 12,216.5 -> **12,325.7** | 1.01x | 0.0% -> 16.2% | 5,504 -> 6,174 | 0 -> 0 | 21.14 |
| `qwen4_xb4_6x1_s1_lossless` | `shared_prefix / 2048 / C=16` | 807.5 -> **968.9** | **1.20x** | 901.2 -> 1,053.4 | 9,176.2 -> **7,563.5** | 0.82x | 0.0% -> 28.4% | 2,140 -> 1,718 | 0 -> 0 | 20.96 |
| `qwen4_xb4_6x1_s1_lossless_8k` | `shared_prefix / 8192 / C=16` | 427.9 -> **406.2** | **0.95x** | 533.9 -> 508.4 | 13,789.7 -> **12,893.7** | 0.94x | 0.0% -> 0.6% | 5,152 -> 5,336 | 0 -> 0 | 21.16 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix / 2048 / C=48` | 312.6 -> **937.0** | **3.00x** | 1,173.3 -> 1,367.5 | 3,263.7 -> **16,074.8** | 4.93x | 0.0% -> 0.0% | 27,323 -> 5,199 | 6 -> 0 | 24.20 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix / 8192 / C=48` | 93.0 -> **421.8** | **4.54x** | 409.8 -> 940.0 | 2,845.0 -> **15,963.6** | 5.61x | 0.0% -> 0.0% | 109,326 -> 19,764 | 3 -> 0 | 24.55 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix / 2048 / C=48` | 294.0 -> **917.8** | **3.12x** | 826.9 -> 1,327.5 | 3,059.9 -> **14,879.1** | 4.86x | 0.0% -> 0.0% | 27,509 -> 5,574 | 4 -> 0 | 24.42 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `shared_prefix / 8192 / C=48` | 91.7 -> **406.0** | **4.43x** | 378.0 -> 1,036.7 | 2,809.7 -> **14,968.8** | 5.33x | 0.0% -> 0.0% | 83,530 -> 20,673 | 11 -> 0 | 25.05 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix / 2048 / C=48` | 292.9 -> **962.0** | **3.28x** | 767.3 -> 1,325.2 | 3,036.6 -> **16,126.6** | 5.31x | 0.0% -> 0.0% | 25,532 -> 5,241 | 9 -> 0 | 24.20 |
| `qwen4_xb4_6x1_s8_speed_8k` | `shared_prefix / 8192 / C=48` | 97.9 -> **420.4** | **4.29x** | 753.2 -> 1,140.0 | 2,982.1 -> **15,851.0** | 5.32x | 0.0% -> 0.0% | 99,492 -> 19,686 | 6 -> 0 | 24.55 |

## Error-Drop Elimination Summary (`request_queue_size` 5 -> 256 & Low-RAM Auto-Sizing)

| Config | W25A Matched Err/Req | W25B Err/Req | W25A Sample |
|---|---:|---:|---|
| `inkling2_6x1_s16_lossless` | 41/144 | **0/144** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_q4k_6x1_s8_balanced` | 8/204 | **0/204** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s16_balanced` | 31/192 | **0/192** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s1_balanced` | 1/54 | **0/54** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s1_lossless` | 2/54 | **0/54** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s8_balanced` | 14/208 | **0/208** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s8_balanced_8k` | 3/70 | **0/70** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s8_lossless` | 11/208 | **0/208** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s8_lossless_8k` | 11/70 | **0/70** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s8_speed` | 23/208 | **0/208** | `ConnectionResetError: [Errno 104] Connection reset by peer` |
| `qwen4_xb4_6x1_s8_speed_8k` | 6/70 | **0/70** | `ConnectionResetError: [Errno 104] Connection reset by peer` |

**Total matched errors:** `151` (Wave-25A) -> **`0`** (Wave-25B).

## Wide-Chunk & Cache Diagnostic Deltas (`health_delta` Sums Across Matched Cells)

| Config | `wide_chunk_steps` (A -> B) | `wide_steps` (A -> B) |
|---|---:|---:|
| `dsv41_iq2_1x6_s1_balanced` | 0 -> 0 | 0 -> 0 |
| `dsv41_iq2_1x6_s1_balanced_8k` | 0 -> 0 | 0 -> 0 |
| `dsv41_iq2_1x6_s1_lossless` | 0 -> 0 | 0 -> 0 |
| `dsv41_iq2_1x6_s1_lossless_8k` | 0 -> 0 | 0 -> 0 |
| `inkling2_6x1_s16_lossless` | 0 -> 0 | 38776 -> 38902 |
| `qwen4_q4k_6x1_s8_balanced` | 5798 -> 1550 | 16750 -> 8273 |
| `qwen4_xb4_6x1_s16_balanced` | 0 -> 1475 | 71429 -> 9031 |
| `qwen4_xb4_6x1_s1_balanced` | 0 -> 0 | 0 -> 0 |
| `qwen4_xb4_6x1_s1_balanced_8k` | 0 -> 0 | 0 -> 0 |
| `qwen4_xb4_6x1_s1_lossless` | 0 -> 0 | 0 -> 0 |
| `qwen4_xb4_6x1_s1_lossless_8k` | 0 -> 0 | 0 -> 0 |
| `qwen4_xb4_6x1_s8_balanced` | 5763 -> 1578 | 16859 -> 8661 |
| `qwen4_xb4_6x1_s8_balanced_8k` | 7299 -> 1963 | 15798 -> 5769 |
| `qwen4_xb4_6x1_s8_lossless` | 5852 -> 1579 | 16976 -> 8711 |
| `qwen4_xb4_6x1_s8_lossless_8k` | 6544 -> 1963 | 14285 -> 5722 |
| `qwen4_xb4_6x1_s8_speed` | 5515 -> 1578 | 16367 -> 8633 |
| `qwen4_xb4_6x1_s8_speed_8k` | 7017 -> 1963 | 15248 -> 5733 |

## Full Per-Cell Before-vs-After Comparison

| Config | Workload | Prompt | C | Out A | Out B | Gain | Steady A | Steady B | Prefill A | Prefill B | PF Gain | Hit% A | Hit% B | TTFT p50 A | TTFT p50 B | Err A->B | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s1_balanced` | `shared_prefix` | 2048 | 1 | 54.0 | **66.5** | 1.23x | 62.2 | 81.6 | 1,260.3 | 1,858.7 | 1.47x | 0.0% | 43.8% | 1,290 | 852 | 0->0 | 0 |
| `dsv41_iq2_1x6_s1_balanced` | `shared_prefix` | 2048 | 6 | 58.9 | **71.0** | 1.21x | 61.9 | 76.6 | 462.7 | 614.5 | 1.33x | 0.0% | 72.7% | 11,515 | 10,558 | 0->0 | 0 |
| `dsv41_iq2_1x6_s1_balanced` | `shared_prefix` | 2048 | 16 | 56.0 | **76.8** | 1.37x | 57.1 | 78.4 | 450.3 | 466.6 | 1.04x | 0.0% | 80.8% | 36,414 | 24,603 | 0->0 | 0 |
| `dsv41_iq2_1x6_s1_balanced_8k` | `shared_prefix` | 8192 | 1 | 34.2 | **42.9** | 1.25x | 47.6 | 69.3 | 1,519.2 | 2,316.3 | 1.52x | 0.0% | 41.6% | 4,275 | 2,791 | 0->0 | 0 |
| `dsv41_iq2_1x6_s1_balanced_8k` | `shared_prefix` | 8192 | 6 | 31.0 | **46.1** | 1.49x | 34.7 | 55.2 | 1,093.2 | 1,643.9 | 1.50x | 0.0% | 57.9% | 26,055 | 15,317 | 0->0 | 0 |
| `dsv41_iq2_1x6_s1_lossless` | `shared_prefix` | 2048 | 1 | 23.0 | **29.3** | 1.27x | 30.3 | 42.4 | 302.5 | 507.6 | 1.68x | 0.0% | 43.8% | 5,375 | 3,118 | 0->0 | 0 |
| `dsv41_iq2_1x6_s1_lossless` | `shared_prefix` | 2048 | 6 | 23.5 | **35.9** | 1.53x | 25.6 | 41.7 | 169.6 | 293.4 | 1.73x | 0.0% | 72.7% | 33,183 | 22,087 | 0->0 | 0 |
| `dsv41_iq2_1x6_s1_lossless_8k` | `shared_prefix` | 8192 | 1 | 12.2 | **16.1** | 1.31x | 19.3 | 34.5 | 420.4 | 614.0 | 1.46x | 0.0% | 41.6% | 15,449 | 10,531 | 0->0 | 0 |
| `dsv41_iq2_1x6_s1_lossless_8k` | `shared_prefix` | 8192 | 6 | 10.5 | **17.6** | 1.67x | 12.1 | 22.8 | 359.4 | 599.9 | 1.67x | 0.0% | 57.9% | 79,673 | 51,062 | 0->0 | 0 |
| `inkling2_6x1_s16_lossless` | `independent` | 2048 | 48 | 129.9 | **140.7** | 1.08x | 325.4 | 383.3 | 1,158.7 | 1,252.9 | 1.08x | 0.0% | 0.0% | 68,565 | 70,624 | 3->0 | 0 |
| `inkling2_6x1_s16_lossless` | `independent` | 2048 | 96 | 148.5 | **189.8** | 1.28x | 430.7 | 530.4 | 1,327.1 | 1,675.6 | 1.26x | 0.0% | 0.0% | 81,232 | 102,149 | 38->0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `independent` | 2048 | 6 | 242.1 | **617.2** | 2.55x | 527.4 | 778.3 | 2,478.0 | 12,655.7 | 5.11x | 0.0% | 0.0% | 4,159 | 782 | 0->0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `independent` | 2048 | 16 | 239.8 | **743.0** | 3.10x | 416.5 | 903.5 | 2,216.9 | 12,167.7 | 5.49x | 0.0% | 0.0% | 10,512 | 1,883 | 0->0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `independent` | 2048 | 32 | 285.4 | **846.2** | 2.97x | 632.1 | 1,076.1 | 2,512.9 | 13,356.5 | 5.32x | 0.0% | 0.0% | 19,006 | 3,924 | 2->0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `independent` | 2048 | 48 | 300.2 | **897.3** | 2.99x | 713.7 | 1,345.0 | 2,584.6 | 13,127.3 | 5.08x | 0.0% | 0.0% | 30,864 | 5,918 | 0->0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `shared_prefix` | 2048 | 6 | 295.2 | **683.7** | 2.32x | 800.9 | 900.6 | 2,897.8 | 16,588.5 | 5.72x | 0.0% | 0.0% | 3,389 | 562 | 0->0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `shared_prefix` | 2048 | 16 | 230.2 | **829.9** | 3.61x | 472.1 | 1,007.4 | 2,497.3 | 13,499.0 | 5.41x | 0.0% | 0.0% | 13,788 | 1,450 | 0->0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `shared_prefix` | 2048 | 32 | 281.8 | **879.0** | 3.12x | 673.1 | 1,072.5 | 2,462.1 | 12,994.9 | 5.28x | 0.0% | 0.0% | 18,966 | 3,180 | 0->0 | 0 |
| `qwen4_q4k_6x1_s8_balanced` | `shared_prefix` | 2048 | 48 | 271.9 | **888.9** | 3.27x | 1,100.7 | 1,264.0 | 2,761.6 | 14,354.6 | 5.20x | 0.0% | 0.0% | 31,959 | 5,862 | 6->0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `independent` | 2048 | 16 | 152.9 | **737.3** | 4.82x | 332.4 | 1,011.6 | 1,286.4 | 11,906.9 | 9.26x | 0.0% | 0.0% | 20,054 | 1,882 | 0->0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `independent` | 2048 | 32 | 200.2 | **893.4** | 4.46x | 412.9 | 1,221.5 | 1,601.7 | 14,009.6 | 8.75x | 0.0% | 0.0% | 27,485 | 3,491 | 2->0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `independent` | 2048 | 48 | 213.1 | **1,003.3** | 4.71x | 417.1 | 1,496.2 | 1,657.4 | 14,510.0 | 8.75x | 0.0% | 0.0% | 36,364 | 5,333 | 5->0 | 0 |
| `qwen4_xb4_6x1_s16_balanced` | `independent` | 2048 | 96 | 224.7 | **949.7** | 4.23x | 491.1 | 1,477.3 | 1,722.2 | 12,945.6 | 7.52x | 0.0% | 0.0% | 63,436 | 12,024 | 24->0 | 0 |
| `qwen4_xb4_6x1_s1_balanced` | `shared_prefix` | 2048 | 6 | 859.2 | **940.7** | 1.09x | 1,121.7 | 1,184.2 | 22,669.4 | 27,074.1 | 1.19x | 0.0% | 0.0% | 464 | 357 | 0->0 | 0 |
| `qwen4_xb4_6x1_s1_balanced` | `shared_prefix` | 2048 | 16 | 782.2 | **994.0** | 1.27x | 857.9 | 1,079.9 | 8,552.7 | 7,319.7 | 0.86x | 0.0% | 28.4% | 2,086 | 1,710 | 0->0 | 0 |
| `qwen4_xb4_6x1_s1_balanced` | `shared_prefix` | 2048 | 32 | 859.1 | **989.5** | 1.15x | 899.6 | 1,030.0 | 7,655.5 | 7,184.8 | 0.94x | 0.0% | 25.4% | 3,574 | 3,092 | 1->0 | 0 |
| `qwen4_xb4_6x1_s1_balanced_8k` | `shared_prefix` | 8192 | 6 | 368.9 | **349.0** | 0.95x | 1,117.2 | 1,041.3 | 17,097.4 | 17,059.6 | 1.00x | 0.0% | 0.0% | 2,906 | 3,073 | 0->0 | 0 |
| `qwen4_xb4_6x1_s1_balanced_8k` | `shared_prefix` | 8192 | 16 | 391.2 | **396.1** | 1.01x | 496.1 | 515.1 | 12,216.5 | 12,325.7 | 1.01x | 0.0% | 16.2% | 5,504 | 6,174 | 0->0 | 0 |
| `qwen4_xb4_6x1_s1_lossless` | `shared_prefix` | 2048 | 6 | 900.8 | **915.4** | 1.02x | 1,214.5 | 1,156.7 | 21,618.3 | 25,278.0 | 1.17x | 0.0% | 0.0% | 525 | 384 | 0->0 | 0 |
| `qwen4_xb4_6x1_s1_lossless` | `shared_prefix` | 2048 | 16 | 807.5 | **968.9** | 1.20x | 901.2 | 1,053.4 | 9,176.2 | 7,563.5 | 0.82x | 0.0% | 28.4% | 2,140 | 1,718 | 0->0 | 0 |
| `qwen4_xb4_6x1_s1_lossless` | `shared_prefix` | 2048 | 32 | 944.9 | **953.5** | 1.01x | 992.5 | 991.1 | 8,661.7 | 7,171.2 | 0.83x | 0.0% | 28.1% | 3,596 | 3,115 | 2->0 | 0 |
| `qwen4_xb4_6x1_s1_lossless_8k` | `shared_prefix` | 8192 | 6 | 392.2 | **397.0** | 1.01x | 993.2 | 1,035.6 | 19,933.4 | 19,790.5 | 0.99x | 0.0% | 0.0% | 2,605 | 2,553 | 0->0 | 0 |
| `qwen4_xb4_6x1_s1_lossless_8k` | `shared_prefix` | 8192 | 16 | 427.9 | **406.2** | 0.95x | 533.9 | 508.4 | 13,789.7 | 12,893.7 | 0.94x | 0.0% | 0.6% | 5,152 | 5,336 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `independent` | 2048 | 1 | 56.7 | **142.1** | 2.51x | 85.7 | 168.3 | 549.1 | 2,964.8 | 5.40x | 0.0% | 0.0% | 3,378 | 618 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `independent` | 2048 | 6 | 277.4 | **662.1** | 2.39x | 574.9 | 844.1 | 2,819.6 | 12,536.0 | 4.45x | 0.0% | 0.0% | 3,709 | 827 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `independent` | 2048 | 16 | 286.8 | **747.4** | 2.61x | 517.3 | 1,008.5 | 2,680.2 | 12,971.3 | 4.84x | 0.0% | 0.0% | 9,306 | 1,725 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `independent` | 2048 | 32 | 305.1 | **817.6** | 2.68x | 590.7 | 1,084.9 | 2,799.8 | 12,390.7 | 4.43x | 0.0% | 0.0% | 17,485 | 3,581 | 1->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `independent` | 2048 | 48 | 313.9 | **920.4** | 2.93x | 720.3 | 1,312.1 | 2,818.1 | 14,055.9 | 4.99x | 0.0% | 0.0% | 24,790 | 5,532 | 4->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix` | 2048 | 1 | 63.7 | **147.3** | 2.31x | 97.7 | 169.5 | 583.9 | 3,438.9 | 5.89x | 0.0% | 0.0% | 2,802 | 475 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix` | 2048 | 6 | 362.2 | **786.8** | 2.17x | 1,056.8 | 1,044.9 | 3,451.1 | 18,225.6 | 5.28x | 0.0% | 0.0% | 2,829 | 500 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix` | 2048 | 16 | 271.8 | **921.8** | 3.39x | 556.2 | 1,107.3 | 2,952.9 | 15,327.8 | 5.19x | 0.0% | 0.0% | 11,389 | 1,251 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix` | 2048 | 32 | 355.2 | **903.1** | 2.54x | 834.6 | 1,183.1 | 3,127.1 | 14,458.4 | 4.62x | 0.0% | 0.0% | 15,306 | 2,876 | 3->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced` | `shared_prefix` | 2048 | 48 | 312.6 | **937.0** | 3.00x | 1,173.3 | 1,367.5 | 3,263.7 | 16,074.8 | 4.93x | 0.0% | 0.0% | 27,323 | 5,199 | 6->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix` | 8192 | 6 | 78.5 | **327.6** | 4.17x | 573.8 | 748.0 | 2,944.0 | 17,955.7 | 6.10x | 0.0% | 0.0% | 17,222 | 2,818 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix` | 8192 | 16 | 87.9 | **365.8** | 4.16x | 220.9 | 635.5 | 2,682.5 | 15,721.9 | 5.86x | 0.0% | 0.0% | 41,990 | 7,037 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `shared_prefix` | 8192 | 48 | 93.0 | **421.8** | 4.54x | 409.8 | 940.0 | 2,845.0 | 15,963.6 | 5.61x | 0.0% | 0.0% | 109,326 | 19,764 | 3->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `independent` | 2048 | 1 | 57.1 | **136.7** | 2.39x | 86.4 | 165.8 | 555.0 | 2,485.6 | 4.48x | 0.0% | 0.0% | 3,341 | 738 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `independent` | 2048 | 6 | 271.7 | **618.5** | 2.28x | 555.5 | 863.1 | 2,846.8 | 11,029.1 | 3.87x | 0.0% | 0.0% | 3,671 | 923 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `independent` | 2048 | 16 | 273.5 | **738.4** | 2.70x | 479.2 | 926.9 | 2,580.0 | 11,818.3 | 4.58x | 0.0% | 0.0% | 9,493 | 2,158 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `independent` | 2048 | 32 | 298.1 | **784.5** | 2.63x | 597.5 | 1,059.0 | 2,702.3 | 11,223.2 | 4.15x | 0.0% | 0.0% | 16,576 | 4,078 | 4->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `independent` | 2048 | 48 | 334.5 | **862.4** | 2.58x | 786.5 | 1,262.0 | 2,902.4 | 12,559.0 | 4.33x | 0.0% | 0.0% | 27,162 | 6,191 | 1->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix` | 2048 | 1 | 62.2 | **140.8** | 2.26x | 94.2 | 164.5 | 574.0 | 3,030.8 | 5.28x | 0.0% | 0.0% | 2,850 | 539 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix` | 2048 | 6 | 363.8 | **749.8** | 2.06x | 1,065.5 | 1,004.9 | 3,447.5 | 17,093.6 | 4.96x | 0.0% | 0.0% | 2,845 | 562 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix` | 2048 | 16 | 273.2 | **878.6** | 3.22x | 549.6 | 1,086.0 | 2,985.3 | 14,390.5 | 4.82x | 0.0% | 0.0% | 11,271 | 1,356 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix` | 2048 | 32 | 375.4 | **890.6** | 2.37x | 1,191.3 | 1,081.0 | 3,294.9 | 13,440.4 | 4.08x | 0.0% | 0.0% | 15,199 | 3,102 | 2->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless` | `shared_prefix` | 2048 | 48 | 294.0 | **917.8** | 3.12x | 826.9 | 1,327.5 | 3,059.9 | 14,879.1 | 4.86x | 0.0% | 0.0% | 27,509 | 5,574 | 4->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `shared_prefix` | 8192 | 6 | 82.8 | **309.7** | 3.74x | 582.4 | 754.8 | 3,098.0 | 16,231.7 | 5.24x | 0.0% | 0.0% | 16,269 | 3,107 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `shared_prefix` | 8192 | 16 | 92.1 | **359.6** | 3.90x | 239.0 | 654.5 | 2,812.1 | 14,830.9 | 5.27x | 0.0% | 0.0% | 39,963 | 7,359 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `shared_prefix` | 8192 | 48 | 91.7 | **406.0** | 4.43x | 378.0 | 1,036.7 | 2,809.7 | 14,968.8 | 5.33x | 0.0% | 0.0% | 83,530 | 20,673 | 11->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `independent` | 2048 | 1 | 56.7 | **141.7** | 2.50x | 85.8 | 167.4 | 549.5 | 2,945.3 | 5.36x | 0.0% | 0.0% | 3,375 | 623 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `independent` | 2048 | 6 | 277.2 | **693.6** | 2.50x | 574.8 | 896.3 | 2,827.9 | 12,684.8 | 4.49x | 0.0% | 0.0% | 3,685 | 790 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `independent` | 2048 | 16 | 293.1 | **788.8** | 2.69x | 596.7 | 944.2 | 2,767.6 | 12,118.8 | 4.38x | 0.0% | 0.0% | 9,467 | 1,816 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `independent` | 2048 | 32 | 314.9 | **814.1** | 2.59x | 681.3 | 1,087.1 | 2,835.0 | 12,686.0 | 4.47x | 0.0% | 0.0% | 15,631 | 3,619 | 4->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `independent` | 2048 | 48 | 313.8 | **916.2** | 2.92x | 631.1 | 1,342.6 | 2,817.6 | 14,012.3 | 4.97x | 0.0% | 0.0% | 22,084 | 5,496 | 9->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix` | 2048 | 1 | 63.9 | **146.4** | 2.29x | 98.3 | 169.1 | 585.4 | 3,411.6 | 5.83x | 0.0% | 0.0% | 2,795 | 479 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix` | 2048 | 6 | 361.1 | **802.2** | 2.22x | 1,050.6 | 1,068.0 | 3,442.8 | 19,345.2 | 5.62x | 0.0% | 0.0% | 2,844 | 501 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix` | 2048 | 16 | 271.7 | **909.7** | 3.35x | 550.0 | 1,099.7 | 2,982.8 | 15,694.2 | 5.26x | 0.0% | 0.0% | 11,711 | 1,220 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix` | 2048 | 32 | 323.4 | **931.1** | 2.88x | 730.3 | 1,215.2 | 2,835.2 | 14,870.1 | 5.24x | 0.0% | 0.0% | 15,964 | 2,807 | 1->0 | 0 |
| `qwen4_xb4_6x1_s8_speed` | `shared_prefix` | 2048 | 48 | 292.9 | **962.0** | 3.28x | 767.3 | 1,325.2 | 3,036.6 | 16,126.6 | 5.31x | 0.0% | 0.0% | 25,532 | 5,241 | 9->0 | 0 |
| `qwen4_xb4_6x1_s8_speed_8k` | `shared_prefix` | 8192 | 6 | 78.4 | **326.7** | 4.17x | 555.5 | 741.0 | 2,940.0 | 17,916.4 | 6.09x | 0.0% | 0.0% | 17,290 | 2,786 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_speed_8k` | `shared_prefix` | 8192 | 16 | 88.1 | **374.2** | 4.25x | 219.5 | 643.0 | 2,672.4 | 15,681.9 | 5.87x | 0.0% | 0.0% | 42,056 | 6,869 | 0->0 | 0 |
| `qwen4_xb4_6x1_s8_speed_8k` | `shared_prefix` | 8192 | 48 | 97.9 | **420.4** | 4.29x | 753.2 | 1,140.0 | 2,982.1 | 15,851.0 | 5.32x | 0.0% | 0.0% | 99,492 | 19,686 | 6->0 | 0 |

## Verification Receipts
- **Build:** Incremental 2-TU rebuild (`qwen4_tu.o`, `mla_moe_tu.o` only; 6 other TUs cached), zero new compiler warnings.
- **`.ze_info` Spill Audit:** `images=61 kernels=7995 EXACT_MATCH spills=6 private=21 (0 new, 0 changed)`.
- **Installed Binary SHA-256:** `f16d05328c1716bc92ea47cee4cb3a96d31848345726cba24e7903d482e97f71` (`arcane/build/b70_engine` == `~/.local/bin/b70_engine`).
- **Live Solo-GPU `0-ULP` Parity (`TOTAL_NEW_GPU_FAULTS=0`):**
  - Qwen4 `1x` Card 0 (`/tmp/w25b_parity_qwen4.log`): `QWEN4_LCP_0ULP_PASS=1`, `QWEN4_S8_WC_XMX_0ULP_PASS=1`, `QWEN4_S8_LEGACY_FALLBACK_PASS=1`, `QWEN4_S16_WC_XMX_0ULP_PASS=1`.
  - DeepSeek-V4.1 `6x EP6` (`/tmp/w25b_parity_dsv41.log`): `DSV41_LOSSLESS_2000_0ULP_PASS=1`, `DSV41_LOSSLESS_8000_0ULP_PASS=1`, `DSV41_BALANCED_2000_MATCH_COLD=1`, `DSV41_BALANCED_8000_MATCH_COLD=1`.
- **Offline Gates:** `test_universal_server.py` (`163/163 OK`), `test_bench_code_swarm.py` (`3/3 OK`), `test_vision_mode_collision_and_wide_ctx.py` (`PASS`), `test_w25b_prefix_lcp_cpu` (`-O2` + ASan/UBSan `PASS`), `test_dsv41_w25b_lcp_split_cpu` (`96333/96333 PASS`, `-O2` + ASan/UBSan), `analyze_arcane_tu_coupling.py` (`Boundary violations (0)`).

## Key Insights & Wave-25C Leads
- **Qwen4 `s1` 8K low-RAM auto-cache sizing:** `_multi_replica_default_env()` sets `B70_HOST_CACHE_MB=170` per replica (`6x170 = 1,020 MiB`) on 15 GiB hosts, which kept `7.0-9.0 GiB` available RAM (zero `earlyoom` kills) and achieved strong 2K LCP hits, while 8K FP16 snapshots exceed `170 MiB` (low 8K hit rate). Wave-25C can size host cache dynamically from `MemAvailable` or store `Q8_0` KV snapshots in Balanced/Speed mode.
- **Inkling-2-Mini Wide prefill:** `inkling2_6x1_s16_lossless` still lacks XMX chunked prefill (`slot_chunk=0`, ~1,250 tok/s prefill at `C=48`) — primary Wave-25C target alongside Qwen4 `s8` `hc_combine -> ple_host_gather` `1.83 ms/step` idle gap & `dcgdn` wide tree.
- **DeepSeek-V4.1-Flash-1214:** Online LCP delivered major 6-card `shared_prefix` gains (`+52.8%` 2K / `+67.6%` 8K Lossless), but `DSV41` remains locked to `--slots 1` — Wave-25D target.
