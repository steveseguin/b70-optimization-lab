# Issue `#651` — Native Single-Card NEO 26.44 Tiny ESIMD `QuantKernel` Readback Reproducer (`turind8` Card 5)

- **Verdict:** **`NOT_REPRODUCED_ON_QUANTKERNEL_TURIND8`**
- **Total Checks:** **`8,640`** (`4` driver/copy-offload cells × `3` geometries × `2` alloc modes × `3` arms × `120` interleaved randomized repeats)
- **Total Failures / Stale `0x55` / Stale `0xAA`:** **`0` / `0` / `0`**
- **Reproducer Source:** [`arcane/tests/test_w28r_esimd_readback_651_gpu.cpp`](../arcane/tests/test_w28r_esimd_readback_651_gpu.cpp)
- **Fault Gate:** **`TOTAL_NEW_GPU_FAULTS=0`** (`dmesg_fault_delta=None` — kernel buffer restricted)
- **Production Changes:** **None** (no blanket `q.wait()`, no copy-engine default change)
- **Machine-Readable Receipt:** [`neo2644-651-esimd-readback-turind8.json`](neo2644-651-esimd-readback-turind8.json)

## TurinD8 Exact Software / Firmware Stack

| Component | Version |
|---|---|
| OS / Kernel | Ubuntu 24.04.4 LTS / `7.0.0-38-generic #38~24.04.4-Ubuntu SMP PREEMPT_DYNAMIC` |
| GPU (Card 5) | Intel Arc Pro B70 (`BMG-G31`, `0000:e3:00.0`) |
| GuC / HuC / DMC | `70.83.0` (GT0 & GT1) / `8.2.10` (GT1) / `v2.6` |
| oneAPI Compiler | `2026.1.1 (2026.1.1.20260724)` |
| Alt NEO `26.44` | `libze_intel_gpu.so.1.18.40734` (`1.18.40734+8`), L0 loader `1.36.0`, IGC `2.43.9+1794319455`, gmmlib `12.10.2` |
| System NEO `26.22` | `26.22.38646.7-1~24.04~ppa1`, L0 loader `1.28.6`, IGC `2.36.5`, gmmlib `22.10.0` |
| L0 Queue Groups | Ordinal `0`: `compute+copy` (`num_queues=1`), Ordinal `1`: `copy`-only (`num_queues=1`) |
| `.ze_info` (`QuantKernel`) | All 4 variants: `grf=128`, `simd=1`, `spill=0`, `private=0`, `scratch=0` |

## Key Findings

1. **Stale-read reproduction result:** **`0/8,640` failures** across all 4 cells (`neo2644_default`, `neo2644_nocopyoffload`, `neo2622_default`, `neo2622_nocopyoffload`), both `cold_new_alloc` and `warm_same_buf`, and all 3 arms (`arm_a_diag_immediate`, `arm_b_event_dep`, `arm_c_pre_wait`). Every byte matched the synchronized `arm_c_pre_wait` golden (`0`-byte `memcmp`) **and** passed the independent CPU reference (`0-ULP` FP32 `t.scale`, `±1` `int8` `t.x` for hardware reciprocal rounding, exact `0xAA` `t.sum` + `256 B` tail canary).
2. **Event-dependency latency spike (`arm_b_event_dep`):** Passing an explicit `{ev}` dependency list to `q.memcpy` on an `in_order` Level Zero V2 queue (`arm_b_event_dep`) spiked latency to **`217–233 µs`** on `tiny_1wg_split0` vs **`9.2–13.1 µs`** (`arm_a`) and **`13.6–18.4 µs`** (`arm_c`) — a **`~15×–22×` overhead penalty** — identically on both NEO `26.44` and NEO `26.22` (and `64–229 µs` vs `14–15 µs` on `small_1tile_ff`).

## Full 4-Cell × 3-Geometry × 2-Mode × 3-Arm Results

| Cell | Geometry | Alloc Mode | Arm A (diag imm.) | Arm B (`{ev}` dep) | Arm C (pre-copy `wait`) |
|---|---|---|---|---|---|
| `neo2644_default` | `tiny_1wg_split0` | `cold_new_alloc` | 0/120 (`13.1` µs) | 0/120 (**`222.7`** µs) | 0/120 (`18.4` µs) |
| `neo2644_default` | `tiny_1wg_split0` | `warm_same_buf` | 0/120 (`10.2` µs) | 0/120 (**`217.8`** µs) | 0/120 (`14.7` µs) |
| `neo2644_default` | `small_1tile_ff` | `cold_new_alloc` | 0/120 (`10.1` µs) | 0/120 (**`65.0`** µs) | 0/120 (`15.1` µs) |
| `neo2644_default` | `small_1tile_ff` | `warm_same_buf` | 0/120 (`9.9` µs) | 0/120 (**`64.3`** µs) | 0/120 (`14.9` µs) |
| `neo2644_default` | `multi_wg_ctrl` | `cold_new_alloc` | 0/120 (`56.5` µs) | 0/120 (**`266.6`** µs) | 0/120 (`61.8` µs) |
| `neo2644_default` | `multi_wg_ctrl` | `warm_same_buf` | 0/120 (`56.5` µs) | 0/120 (**`301.4`** µs) | 0/120 (`61.7` µs) |
| `neo2644_nocopyoffload` | `tiny_1wg_split0` | `cold_new_alloc` | 0/120 (`10.0` µs) | 0/120 (**`232.9`** µs) | 0/120 (`16.1` µs) |
| `neo2644_nocopyoffload` | `tiny_1wg_split0` | `warm_same_buf` | 0/120 (`9.4` µs) | 0/120 (**`221.0`** µs) | 0/120 (`14.5` µs) |
| `neo2644_nocopyoffload` | `small_1tile_ff` | `cold_new_alloc` | 0/120 (`10.0` µs) | 0/120 (**`70.0`** µs) | 0/120 (`15.3` µs) |
| `neo2644_nocopyoffload` | `small_1tile_ff` | `warm_same_buf` | 0/120 (`9.7` µs) | 0/120 (**`67.6`** µs) | 0/120 (`14.7` µs) |
| `neo2644_nocopyoffload` | `multi_wg_ctrl` | `cold_new_alloc` | 0/120 (`58.7` µs) | 0/120 (**`265.9`** µs) | 0/120 (`64.5` µs) |
| `neo2644_nocopyoffload` | `multi_wg_ctrl` | `warm_same_buf` | 0/120 (`57.9` µs) | 0/120 (**`261.3`** µs) | 0/120 (`62.6` µs) |
| `neo2622_default` | `tiny_1wg_split0` | `cold_new_alloc` | 0/120 (`10.5` µs) | 0/120 (**`219.8`** µs) | 0/120 (`15.0` µs) |
| `neo2622_default` | `tiny_1wg_split0` | `warm_same_buf` | 0/120 (`9.8` µs) | 0/120 (**`217.1`** µs) | 0/120 (`13.6` µs) |
| `neo2622_default` | `small_1tile_ff` | `cold_new_alloc` | 0/120 (`9.8` µs) | 0/120 (**`214.6`** µs) | 0/120 (`14.7` µs) |
| `neo2622_default` | `small_1tile_ff` | `warm_same_buf` | 0/120 (`9.8` µs) | 0/120 (**`64.4`** µs) | 0/120 (`14.4` µs) |
| `neo2622_default` | `multi_wg_ctrl` | `cold_new_alloc` | 0/120 (`56.7` µs) | 0/120 (**`292.4`** µs) | 0/120 (`61.3` µs) |
| `neo2622_default` | `multi_wg_ctrl` | `warm_same_buf` | 0/120 (`56.7` µs) | 0/120 (**`269.5`** µs) | 0/120 (`61.3` µs) |
| `neo2622_nocopyoffload` | `tiny_1wg_split0` | `cold_new_alloc` | 0/120 (`9.5` µs) | 0/120 (**`225.8`** µs) | 0/120 (`14.3` µs) |
| `neo2622_nocopyoffload` | `tiny_1wg_split0` | `warm_same_buf` | 0/120 (`9.2` µs) | 0/120 (**`218.6`** µs) | 0/120 (`13.8` µs) |
| `neo2622_nocopyoffload` | `small_1tile_ff` | `cold_new_alloc` | 0/120 (`9.6` µs) | 0/120 (**`229.4`** µs) | 0/120 (`14.3` µs) |
| `neo2622_nocopyoffload` | `small_1tile_ff` | `warm_same_buf` | 0/120 (`9.4` µs) | 0/120 (**`76.7`** µs) | 0/120 (`14.1` µs) |
| `neo2622_nocopyoffload` | `multi_wg_ctrl` | `cold_new_alloc` | 0/120 (`56.2` µs) | 0/120 (**`271.0`** µs) | 0/120 (`61.6` µs) |
| `neo2622_nocopyoffload` | `multi_wg_ctrl` | `warm_same_buf` | 0/120 (`55.4` µs) | 0/120 (**`269.6`** µs) | 0/120 (`60.7` µs) |

## Honest Scope Caveat

The original Wave-28R tiny `QK` snippet was not checked into git. This standalone regression tests the real `b70::dsv41_moe_int8::QuantKernel<sycl::half, false>` (`split=0` single-WG 1-thread shape plus `1`-tile FF and `288`-WG positive control) on `turind8` Card 5 (`kernel 7.0.0-38`, `GuC 70.83.0`). A `0/8,640` result here does **not** prove `#651` is globally resolved under other kernels, reclaim pressure, or driver/firmware stacks; keep the standalone reproducer available for future driver checks without adding blanket `q.wait()` calls.
