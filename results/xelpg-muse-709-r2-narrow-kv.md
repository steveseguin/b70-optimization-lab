# Windows Xe-LPG Muse R2 Narrow K/V Qualification (#709)

30 December 2026 · AI-5090 · Intel Core Ultra 7 265K · Windows 11 Pro x64 · Intel(R) Graphics Xe-LPG (`8086:7d67`, `0000:00:02.0`, 64 CUs, driver `32.0.101.9261`)

- models: opus=none kimi=none astra=review carbon=none codex=prior-2026-12-29-probe+guard
- playbook: no-change (replicates and qualifies the existing Windows Xe-LPG per-shape selective R2 guard from `16876d4127`; no B70/G31 code changes)
- Machine-readable receipt: [xelpg-muse-709-r2-narrow-kv.json](xelpg-muse-709-r2-narrow-kv.json)
- Prior baseline receipt: [windows-xelpg-muse-and-models.md](windows-xelpg-muse-and-models.md) · [muse-r2.csv](../arcane/windows/muse-r2.csv)

## Artifacts & Environment

- Model: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`15,686,273,440` bytes, SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`)
- Worker binary: `arcane/build/windows-xe-lpg/arcane.exe` (SHA-256 `ca59393fd850b8033c2329f5d319553a4554e49e2ba132014257026c18e6d3dc`)
- Probe binary: `arcane/build/windows-xe-lpg/muse_probe.exe` (SHA-256 `76d34ccf5f60fdda0e7d70163b3c35122fc090de2e227701cbbe199c1f8f75a6`)
- Host compiler: 100% idle across all probe and E2E runs (`0` GPU/WHEA/Display/crash events in Windows System & Application logs; `0` orphan processes).

## 1. Compiler-Idle Paired ABBA Probe (`muse_probe.exe` × 4 fresh processes)

Four fresh processes (`0..3`) alternated initial arm order and executed 12 matched ABBA/BAAB blocks per shape (48 blocks/shape × 36 shapes = **1,728/1,728 valid blocks**, **0 invalid timer wraps**, **7,200/7,200 bit-exact output & 32-word guard buffer checks**). Ratio = `generic_device_us / R2_device_us` (paired log-mean across 4 processes, two-sided 95% Student-$t$ interval, `df = 3`, acceptance floor `lo95 >= 0.99`).

### Narrow K/V (`N = 256, K = 6656`)

| Rows (`M`) | `attn_k` ratio `[lo95, hi95]` | `attn_v` ratio `[lo95, hi95]` | `lo95 >= 0.99` | Steady base / R2 (µs, K) | Policy Decision |
| ---: | ---: | ---: | :---: | ---: | --- |
| 16 | `0.74485` `[0.68800, 0.80639]` | `0.75359` `[0.68072, 0.83427]` | No | `202.5 / 265.8` | Keep generic SIMD fallback |
| 17 | `0.93737` `[0.83968, 1.04643]` | `0.92718` `[0.84018, 1.02319]` | No | `265.8 / 297.6` | Keep generic SIMD fallback |
| 31 | `1.67999` `[1.62678, 1.73494]` | `1.66033` `[1.59318, 1.73031]` | Yes | `540.7 / 324.8` | Keep R2 tile |
| 32 | `1.13464` `[1.09818, 1.17232]` | `1.11576` `[1.06222, 1.17199]` | Yes (idle) | `369.7 / 329.7` | Retain conservative fallback (`16876d4127`: Dec 29 `lo95 = 0.779`, ~40 µs delta) |
| 155 | `1.14123` `[1.13125, 1.15130]` | `1.12380` `[1.10334, 1.14463]` | Yes | `1767.6 / 1562.8` | Keep R2 tile |
| 256 | `1.07016` `[1.04296, 1.09807]` | `1.07681` `[1.04359, 1.11108]` | Yes | `2827.9 / 2620.3` | Keep R2 tile |

### Larger Projections (`M = 16, 17, 31, 32, 155, 256`)

| Projection (`N × K`) | Min ratio (`M`) | Max ratio (`M`) | Lowest `lo95` | Verdict |
| --- | ---: | ---: | ---: | --- |
| `attn_q` (`4096 × 6656`) | `1.10963` (`M=17`) | `1.36422` (`M=31`) | `1.08505` (`M=17`) | All 6 widths pass `lo95 >= 0.99` |
| `attn_output` (`6656 × 4096`) | `1.03292` (`M=17`) | `1.29723` (`M=31`) | `0.93646` (`M=17`; `>=1.139` elsewhere) | Keep existing R2 policy |
| `ffn_gate` (`19968 × 6656`) | `1.11280` (`M=17`) | `1.34567` (`M=31`) | `1.10474` (`M=17`) | All 6 widths pass `lo95 >= 0.99` |
| `ffn_down` (`6656 × 19968`) | `1.13974` (`M=17`) | `1.51578` (`M=31`) | `1.12517` (`M=17`) | All 6 widths pass `lo95 >= 0.99` |

## 2. Fresh-Process E2E ABBA (`check_worker.py`, `ctx = 512`, Lossless F16 KV)

Four fresh processes per width in `B70_XE_LPG_MUSE_TILES = 0, 1, 1, 0` order (`restored = 0`, greedy, `14.98 GiB` VRAM):

| Prompt | Gen | Generic prefill (tok/s) | Tiled+Selective R2 prefill (tok/s) | Mean Prefill Speedup | Generic / Tiled TTFT (s) | Identical Output SHA-256 (4/4 trials) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `P16` | 12 | `6.148 / 6.278` | `7.923 / 7.933` | **1.276× (+27.6%)** | `2.603 / 2.549` → `2.020 / 2.017` | `89b0a9819b73dd13c5b4d919fd1a4ae3fe90ea620022836830403233b1a008a4` |
| `P32` | 12 | `6.359 / 6.337` | `8.336 / 8.276` | **1.308× (+30.8%)** | `5.033 / 5.050` → `3.839 / 3.867` | `751baedf1916862c38ec641e4ad48a6da3e0cc078718cbad646d5546d4bbc05a` |
| `P159` (chat) | 24 | `6.245 / 6.242` | `8.297 / 8.283` | **1.328× (+32.8%)** | `25.462 / 25.474` → `19.163 / 19.196` | `c796ccf972145d9a011c1056e74b423858dd50c6bce37563bc6fc0ab5777ca6e` |

## 3. CPU Dispatch & G31 Isolation

- `arcane/tests/check_xe_lpg_muse_dispatch.py` on `arcane.exe`: **17/17 PASS**.
- `arcane/include/kernels/dpas/xe_lpg_muse_tiles.hpp` remains strictly guarded by `#if !defined(_WIN32) || !defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY) #error`, and `B70_XE_LPG_MUSE_SELECTIVE_R2=1` in [CMakeLists.txt](../arcane/CMakeLists.txt) applies exclusively to `WIN32 && B70_XE_LPG` `src/models/muse_tu.cpp` (0 changes to Linux or G31/B70 builds; verified by [test_xe_lpg_muse_709_cpu.py](../arcane/tests/test_xe_lpg_muse_709_cpu.py)).
- Policy conclusion: the selective narrow fallback already landed in `16876d4127` (`N=256, K=6656, M in {16, 17, 32}`) is confirmed on idle Windows Xe-LPG silicon and preserved unchanged, closing `#709`.
