# Arcane L0 Runtime — Wave-25T Report (`2026-12-22`)

**Headline:** Completed **Phase 0** ground-truth `PROF=0` vs `PROF=1` tax audit across Regimes A, B, and C, plus cross-platform (`libze_loader.so.1` / `ze_loader.dll`, zero link-time `libze_loader`/`libsycl` dep) **Phase 1** (`L0Kernel` + `L0ZebinModule`, Card 4) and **Phase 2** (`L0ReplayApi` + `zex_graph` / Closed CL / Mutable CL, Card 5) proofs — **zero model TU edits**, **zero GPU faults (`TOTAL_NEW_GPU_FAULTS=0`)**.

---

## 1. Phase 0 — Ground-Truth Host / SYCL / UR Tax Audit (`PROF=0` vs `PROF=1`)

| Regime A Case | `PROF=0` tok/s | `PROF=0` ms/step | `PROF=1` `gpu_busy` | `tp_sync` / `idle_gaps` | `launches/step` | `PROF=0` non-GPU tax | `PROF=1` distortion |
|---|---:|---:|---:|---:|---:|---:|---:|
| `q4_1x_lossless` (`DF2=7`) | 234.48 | 11.524 | 10.920 ms | 0.008 / 0.258 | 842.3 | **0.604 ms (5.2%)** | -30.0% |
| `q4_1x_balanced` (`DF2=7`) | 247.20 | 11.948 | 11.000 ms | 0.008 / 0.270 | 918.2 | **0.948 ms (7.9%)** | -29.8% |
| `q4_4x_lossless` (`TP=4, DF2=7`) | 341.14 | 7.921 | 5.594 ms | **1.724** / 0.434 | 947.5 | **2.327 ms (29.4%)** | **-41.6%** |
| `q4_4x_balanced` (`TP=4, DF2=7`) | 357.96 | 8.063 | 5.722 ms | **1.695** / 0.453 | 979.8 | **2.341 ms (29.0%)** | **-41.9%** |
| `ink_1x_lossless` (`MTP=7`) | 172.41 | 18.888 | `draft 0.939 / dec 9.277` | `draft 0.011 / dec 0.996` | `81 / 676` | (mixed) | -24.0% |
| `q4_s32_wide_bal` (`B=32`) | 1,032.38 | 31.000 | 28.706 ms | 0.009 / 6.237\* | 1,238.0 | 2.294 ms (7.4%)\* | -18.4% |

*\*Includes one-time step-0 `wide_vmm_grow` (`2.430 ms/step` amortized over 36 steps).*

- **Regime B (`DeepSeek 6× EP6`):** CLI prompt hit early 6-tok EOS (`balanced`: `31.82` vs `27.50 tok/s`; `lossless`: `18.42` vs `17.19 tok/s`). Ground-truth `W 32` unprofiled UR-contention baseline from Wave-25R: `EP6_PARALLEL_DISPATCH=0` **`70.39 ms`** vs `=1` **`71.13 ms`** (`+0.68 to +0.74 ms/step`).
- **Regime C (Fat-Binary `VmRSS`/`Pss` & ELF):**
  - `arcane/build/b70_engine`: **`206.4 MiB`**, of which **`__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen` = `171.44 MiB` (`83.1%`)**.
  - Cached `.o` breakdown: `mla_moe_tu.o` `67.85 MiB`, `mla_tap_tu.o` `64.21 MiB`, `qwen4_tu.o` `49.25 MiB`, `qwen35_tu.o` `32.88 MiB`, `muse_tu.o` `26.86 MiB`, `other_models_tu.o` `25.90 MiB`, `lfm3_tu.o` `23.02 MiB`, `mver3_tu.o` `19.28 MiB`, `inkling2_tu.o` `14.10 MiB`, `b70_engine_main.o` `1.77 MiB`.
  - `1× --print-dispatch` (pre-`zeInit`): **`0.018 s`**.
  - `1× Qwen4 s32 bal` (`--serve`): `ready=11.65s`, `VmRSS=388.3 MiB`, `Pss=385.72 MiB`, `VmHWM=857.74 MiB`.
  - `6×1 Qwen4 s32 bal` (`universal_server.py`): `ready=51.63s`, **`total_VmRSS=2,048.0 MiB`**, **`total_Pss=1,242.4 MiB`**, `RssAnon=1,083.2 MiB`, `RssFile=964.8 MiB`, **`VmHWM=807–816 MiB/proc`**.

---

## 2. Phase 1 — Direct `L0Kernel` & `L0ZebinModule` (`Claude Opus 5.6 high`, **5-for-5**, Card 4)

Files: `arcane/include/runtime/l0_kernel_dispatch.hpp`, `arcane/tests/test_w25t_l0_kernel_dispatch_cpu.cpp` (ASan/UBSan PASS on both system L0 and NEO 26.44 SDK headers; zero `libze_loader`/`libsycl` link dep).

- **Two real spec catches corrected:**
  1. `zeCommandListAppendLaunchKernelWithArguments` is **NOT stateless** (spec + live Card-4 test confirmed it overwrites kernel args; header enforces 1 `L0Kernel` clone/thread for both launch paths).
  2. Real build-log APIs are `zeModuleBuildLogGetString` and `zeModuleBuildLogDestroy` (not `zeModuleGetBuildLog`).
- **Carbon Pro Audit (`9b719abd`):** `0 P0, 1 P1, 8 P2` — P1 (`L0GroupSize` -> `ze_group_size_t` / `decltype(&zeCommandListAppendLaunchKernelWithArguments)`) + 2 P2 cleanups applied and re-verified on both SDKs (`W25T_L0_KERNEL_DISPATCH_CPU_PASS=1`).

| Seam | Mechanism | Speed | Key Data (NEO 26.44 / System L0) |
|---|---|---|---|
| **1A** Direct launch | **GO** | Host cost only | `N=1200`, 2-arg: `submit` `1.860 → 1.314 µs` (**`1.42×`** NEO) / `1.736 → 1.206 µs` (**`1.44×`** sys); SYCL `nd_launch` gets `0.24 µs` free; neutral at `>= 5 µs`. |
| **1B** `.zebin` sidecar | **GO** | Neutral (`0.993×` NEO) | `ocloc` compile **`0.15–0.31 s`**, `.zebin` load **`0.29 ms`** (vs `42.8–159.3 ms` SPIR-V), `0-ULP`, `0` spill, zero-sync `SYCL → L0Kernel → SYCL`. |
| **1C** 6-thread contention (1 card) | **GO** (cloned handles) | **NO-GO** for UR-bypass claim | 6t: `8.516 → 5.965 ms` (`1.43×` NEO), `7.248 → 4.552 ms` (`1.59×` sys), **but 6 processes hit `1,908k` vs `679k/s` for 6t in 1 process** (driver-internal lock below UR). |

---

## 3. Phase 2 — Mutable CL & `zex_graph` Record-Replay (`Codex Astra 6.3 high`, Card 5)

Files: `arcane/include/runtime/l0_replay_graph.hpp`, `arcane/tests/test_w25t_l0_replay_graph_cpu.cpp` (`168` checks ASan/UBSan PASS on both SDKs; zero `libze_loader`/`libsycl` link dep).

- **Carbon Pro Audit (`441b9b7b`):** **`0 P0, 0 P1, 6 minor P2`** (1-line doc comment on `update()` corrected). Every table entry matched `wrapped.csv`/`native.csv` to the last printed digit.
- **Driver Capability Matrix (NEO `1.18.40734+8` & System `1.15.38646+7`):**
  - `ZE_experimental_immediate_command_list_append` 1.0: `ZeDynLoader` hit -> PASS
  - `ZE_experimental_mutable_command_list` 1.1 (flags `0x7f`): `ZeDynLoader` hit -> PASS
  - `ZE_experimental_record_replay_graph` 1.0: `zeDriverGetExtensionFunctionAddress` hit -> PASS
- **Parity:** **`0-ULP`** across ALL chain lengths (`20, 80, 200, 600`), ALL 3 durations (`~1, ~5, ~15 µs`), ALL 64 changing steps (`6,144` comparisons/cell, `768` timed runs, `TOTAL_NEW_GPU_FAULTS=0`).

### Cold `PROF=0` ABBA (`600` kernels, NEO 26.44 / System L0)

| Target µs | Driver | SYCL submit · ms | Direct L0 × | Closed CL × | Mutable CL × | Graph Replay × (submit µs) |
|---:|---|---:|---:|---:|---:|---:|
| **~1 µs** | **NEO 26.44** | `1,120.3 µs · 72.28 ms` | `1.3742×` | **`1.8584×`** (`13.5 µs`) | `1.5562×` (`125.4 µs`) | **`1.8292×`** (`12.9 µs`, `86.5×` submit!) |
| **~1 µs** | System L0 | `1,166.7 µs · 77.60 ms` | `1.5267×` | `1.3284×` (`93.0 µs`) | `1.1969×` (`186.2 µs`) | **`1.3680×`** (`81.3 µs`) |
| **~5 µs** | NEO 26.44 | `1,113.9 µs · 196.82 ms` | `1.0053×` | `1.0263×` | `0.9727×` | `1.0222×` (`13.2 µs`) |
| **~15 µs** | NEO 26.44 | `1,117.8 µs · 584.38 ms` | `0.9994×` | `1.0123×` | `1.0003×` | `1.0131×` (`13.5 µs`) |

**Verdict:** **`GO`** for gated model trial of device `StepParams` + `zex_graph` / fixed closed CL on long, launch-bound chains (`< 3 µs/kernel`). **`NO-GO`** for blanket default or per-kernel Mutable CL as first choice.

---

## 4. Ranked Recommendations for Wave-25U

1. **`TP=4` (`q4_4x`) `tp_sync=1.72 ms/step` (`29%` of step!) + `1×` `idle_gaps` + multi-card 1C check (1 card/thread):** Biggest measured latency/tok/s gap in Phase 0 (`2.33 ms/step` non-GPU-busy on `4× B70`!).
2. **Phase 3 — On-demand external `.zebin` architecture packs:** Decouple the **`171.44 MiB` (`83.1%`)** offload bundle into per-family `.zebin` packs to cut `6×1` `VmRSS`/`VmHWM` (`~850 MiB/proc` peak), startup time (`51.6 s`), and `ocloc` rebuild latency.
3. **Gated Phase 2 trial (`L0ExecutableGraph` / closed CL + `StepParams*`):** Apply only where real `B70_PROF` shows long `< 3 µs` kernel chains (not `q4_1x` `13 µs/launch` or `ink_draft` `11.6 µs/launch` unless sub-kernels split).
4. **Fast kernel iteration:** Use `L0ZebinModule` + `ocloc` (`0.15–0.31 s` compile, `0.29 ms` load) for isolated Card-4/5 micro-kernel tuning.
