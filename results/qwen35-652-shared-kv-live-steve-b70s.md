# Issue `#652` Stage 2 — Live Arc Pro B70 `B70_PROF=1` & Cold-DRAM Paired-Row SplitK Verification (`steve-b70s`)

- **Verdict:** **REJECT paired-row union-span shared-FP16-KV load (`0.3564×–0.9909×` across ALL 35 tested configs; keep production `xe2_gqa_splitk.hpp` and engine binary unchanged)**
- **Host / GPU:** `steve-b70s` — `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:43:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`)
- **Toolchain:** Linux `7.0.0-56-generic`, `Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0 (2026.3.0.20261206)`, `ocloc 26.44.40734.11`
- **Base commit:** `adb45443e8` (zero production edits; zero engine rebuild)
- **Timestamp (UTC):** `2026-12-30T13:55:56Z`
- **Machine-readable receipt:** [qwen35-652-shared-kv-live-steve-b70s.json](qwen35-652-shared-kv-live-steve-b70s.json)
- **Stage 1 reference:** [qwen35-652-shared-kv-load-screen.md](qwen35-652-shared-kv-load-screen.md)

## Executive Summary

1. **Live `Qwen3.5-9B-Q8_0.gguf` `B70_PROF=1` (`H=16/4, HD=256`, 8 full-attn layers, `--kv f16 --mode lossless`, `DIFF=0`):**
   - `attn` bucket grows linearly from **`2.429 ms/step` (`10.54%`)** at `P=4,861` → **`4.709 ms/step` (`19.14%`)** at `P=16,201` → **`8.078 ms/step` (`29.01%`)** at `P=32,768` → **`14.685 ms/step` (`42.41%`)** at `P=65,536`!
   - Live `attn` bucket slope across `4,861 → 16,201` (`+11,340` tok) is **`0.0251 µs/tok/layer`** (`+285 µs/layer`); standalone `GqaSplitKPartKernel` `4,096 → 16,384` (`+12,288` tok) is **`0.0237 µs/tok/layer`** (`+291 µs/layer` P+M avg, inflated by `+24.6%` first-arm `old_a` variance) and **`0.0202 µs/tok/layer`** on warm `old_b` / part-only (`+248.2 µs/layer`, `~20%` lower than live `attn`, which also includes QKV/Wo/norm/RoPE).
2. **Standalone `GqaSplitKPartPairedKernel` (`HD ∈ {128, 256}`, `BUILD_S=6`, `DIFF=0`):**
   - **`.ze_info`:** `images=2, kernels=8, spills=0, private_kernels=0, thread_buffer_kernels=0`.
   - **`0-ULP` parity:** **`207/207 PASS`** (`204` positive `memcmp == 0` checks across `HD={128,256}`, `nh={16,24}`, `pos0={127..4096}`, `swa={0,128}`, `M={1..4}`, poisoned future/expired KV + `3` negative controls with `max_abs_diff = 99.552 / 99.897`).
   - **Performance (large-footprint rings `64–256 MiB`, all 35 observed averages slower; physical cache misses unmeasured):**
     - `qwen35_4b_hd256_steady` (`nh=16, nkv=4, hd=256`, `M=1..4`): **`0.3616×–0.5310×`** (`+88.3%` to `+176.6%` slower)
     - `qwen35_4b_hd256_ceil4096` (`pos0=4095`, `4096→4097`, `M=2..4`): **`0.3564×–0.4711×`**
     - `qwen38_27b_hd256_steady` (`nh=24, nkv=4, hd=256`, `M=2..4`): **`0.3796×–0.9909×`** *(arm-level reversals on `16K/32K M=3` where `old_a` ran higher; all 35 means lose)*
     - `generic_hd128_steady` (`nh=16, nkv=4, hd=128`, `M=2, 4`): **`0.6504×–0.6859×`**
3. **Observed behavior & plausible hypotheses (no HW perf counters collected):**
   - On `qwen35_4b_hd256_steady`, baseline `M=4` is only **`+15.4%` (`4K`) to `+24.3%` (`32K`)** slower than `M=1`, plausibly consistent with L2 sharing across concurrent `M=2..4` work-groups.
   - Doubling `q_reg + acc` (`32→64` FP32 regs/lane for `HD=256`) and halving work-groups/subgroups coincided with logical 1×KV bandwidth dropping from **`161.8–189.9 GB/s` P+M (`202.2 GB/s` part-only at `64K M=1`)** on `qwen35_4b P=65536` (`139.9–173.8 GB/s` across `4K–32K`) to **`64.6–78.3 GB/s`** (`56.4–78.3 GB/s` across all 35 rows) — plausibly occupancy/latency-hiding loss. Even on `M=1`, holding dead `q1`/`acc1` arrays slowed `paired` to `0.41×–0.45×`.
4. **Follow-up direction (separate wave, unmeasured):**
   - Because `attn` is **`42.41%` of `Qwen3.5-9B` decode wall at `64K`**, a future single-row `GqaSplitKPartKernel` study (split count, vectorized loads, unroll/prefetch, HW counters) merits investigation, with no projected E2E gain claimed until benchmarked live.
   - On `Qwen3.8-27B` (`nh=24, nkv=4` → `head_groups=3`), baseline `M=3` jumps **`1.79×–2.18×`** P+M (`2.28×` part-only at `64K`) over `M=2` (plausibly wave quantization at `96 WGs/row`).

## 1. Live `Qwen3.5-9B-Q8_0.gguf` `B70_PROF=1` (`M=1`, `--kv f16 --mode lossless`)

> **Environment note:** `qwen35-4b-w4a16` is safetensors (not GGUF), the `Qwen3.8-27B` symlink points to unmounted `/mnt/usb-models`, and `Qwen3.8-Flash-Next-FP8` (173 GiB) exceeds 32 GiB VRAM. `Qwen3.5-9B-Q8_0.gguf` has the **exact same attention geometry as `Qwen3.5-4B`** (`L=32`, 8 full-attention layers, `H=16/4, HD=256`). Because `--lookup` is unsupported for `arch=qwen35` and no standalone `mtp-Qwen3.5-9B.gguf` is on disk, live profiling measured `M=1` decode `attn` share (`VRAM = 9.17–11.08 GiB`, `engine SHA-256 = 8c617b8b…`, `DIFF=0`).

| `P` (tokens) | `--ctx` | VRAM (GiB) | Decode `wall` (ms/step) | `attn` bucket (ms/step) | `attn` `%wall` | `attn` µs/layer (8 layers) | Notes |
|---:|---:|---:|---:|---:|---:|---:|---|
| `4,861` | `5,120` | `9.17` | `23.058` | `2.429` | **`10.54%`** | `303.66` | `--prompt`, prefill `1555.0 tok/s`, decode `42.24 tok/s` |
| `16,201` | `18,432` | `9.58` | `24.601` | `4.709` | **`19.14%`** | `588.61` | `--prompt`, prefill `1486.2 tok/s`, decode `39.66 tok/s` |
| `32,768` | `34,816` | `10.08` | `27.842` | `8.078` | **`29.01%`** | `1009.75` | `--serve` chunked `F` + `G2 16` (`426.94 ms`) |
| `65,536` | `67,584` | `11.08` | `34.624` | **`14.685`** | **`42.41%`** | `1835.64` | `--serve` chunked `F` + `G2 16` (`528.70 ms`) |

## 2. Standalone Cold-DRAM ABBA (Part+Merge Inclusive & Part-Only)

Full 35-row dataset is in [qwen35-652-shared-kv-live-steve-b70s.json](qwen35-652-shared-kv-live-steve-b70s.json). Key rows:

| Suite | `P` | `M` | Ring (MiB) | `old` P+M (ms) | `paired` P+M (ms) | Speedup (P+M) | `old` → `paired` Part-Only (ms) | `old` / `paired` 1×KV GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen35_4b_hd256_steady` | `4096` | `1` | `80.0` | `0.1023` | `0.2343` | `0.4364×` | `0.0855 → 0.2178` | `164.0 / 71.6` |
| `qwen35_4b_hd256_steady` | `4096` | `2` | `80.0` | `0.1071` | `0.2776` | `0.3860×` | `0.0907 → 0.2609` | `156.7 / 60.5` |
| `qwen35_4b_hd256_steady` | `4096` | `3` | `80.1` | `0.1113` | `0.2390` | `0.4655×` | `0.0945 → 0.2223` | `150.7 / 70.3` |
| `qwen35_4b_hd256_steady` | `4096` | `4` | `80.1` | `0.1181` | `0.2827` | `0.4179×` | `0.1014 → 0.2660` | `142.1 / 59.4` |
| `qwen35_4b_hd256_ceil4096` | `4096` | `2` | `80.0` | `0.1045` | `0.2932` | `0.3564×` | `0.0878 → 0.2766` | `160.5 / 57.2` |
| `qwen35_4b_hd256_steady` | `32768` | `2` | `128.0` | `0.7793` | `2.0625` | `0.3778×` | `0.7600 → 2.0459` | `172.2 / 65.1` |
| `qwen35_4b_hd256_steady` | `32768` | `4` | `128.0` | `0.9596` | `2.1082` | `0.4552×` | `0.8488 → 2.0954` | `139.9 / 63.7` |
| `qwen35_4b_hd256_steady` | `65536` | `1` | `256.0` | `1.4136` | `3.4277` | `0.4124×` | `1.3277 → 3.4094` | `189.9 / 78.3` |
| `qwen35_4b_hd256_steady` | `65536` | `4` | `256.0` | `1.6593` | `4.1543` | `0.3994×` | `1.5608 → 4.1401` | `161.8 / 64.6` |
| `qwen38_27b_hd256_steady` | `4096` | `2` | `80.0` | `0.1087` | `0.2771` | `0.3922×` | `0.0919 → 0.2604` | `154.3 / 60.6` |
| `qwen38_27b_hd256_steady` | `4096` | `3` | `80.1` | `0.1950` | `0.2448` | `0.7968×` | `0.1785 → 0.2281` | `86.0 / 68.6` |
| `qwen38_27b_hd256_steady` | `32768` | `3` | `128.0` | `1.7905` | `1.8070` | `0.9909×` | `1.7005 → 1.7898` | `75.0 / 74.3` |
| `qwen38_27b_hd256_steady` | `65536` | `4` | `256.0` | `3.1721` | `4.2753` | `0.7420×` | `3.1669 → 4.2649` | `84.6 / 62.8` |
| `generic_hd128_steady` | `4096` | `2` | `64.0` | `0.0930` | `0.1430` | `0.6504×` | `0.0769 → 0.1267` | `90.2 / 58.7` |
| `generic_hd128_steady` | `32768` | `4` | `128.0` | `0.6959` | `1.0251` | `0.6788×` | `0.6728 → 1.0079` | `96.4 / 65.5` |

> **Timing-arm & methodology caveats:** 17 rows at `P >= 16384` show `>10%` `old_a` vs `old_b` first-arm inflation (e.g., `qwen35_4b P=16384 M=2`: `0.4696` vs `0.3619 ms`), while `paired` stays `<=0.2%` at `P >= 32768` — meaning `old_avg` slightly flatters `paired` (e.g., `qwen38_27b P=32768 M=3` is `0.944×` vs warm `old_b`, worse than reported `0.9909×`). Standalone prototypes are throwaway `/tmp` benchmarks (`reinterpret_cast` vector loads over `sycl::half` arrays; not promoted to production).

## 3. Side Observation (`GqaSplitKMergeKernel` `NaN`-Skip)

- `GqaSplitKMergeKernel` (`arcane/include/kernels/attention/xe2_gqa_splitk.hpp:337,341,350`) checks `if (ms[s * 2 + 1] > 0.0f)`, which evaluates `false` for `NaN`, silently dropping `NaN`-sum splits rather than propagating `NaN` to `out` (contradicting line `359`'s `std::isnan(g_sum)` guard).
- In our negative control (`GqaSplitKPartNegCtrlKernel`, a separate unguarded kernel rather than a mask-only mutation of `GqaSplitKPartPairedKernel`), large finite poison (`K=+10.0, V=+100.0`) produced `max_abs_diff = 99.552` (`HD=128`) and `99.897` (`HD=256`, both `nh=16` and `nh=24`). If this harness is reused later, add `std::isfinite` checks and a mask-only mutation directly on `GqaSplitKPartPairedKernel`.

## 4. Fault Audit

- `PRE_FAULTS=113`, `POST_FAULTS=113`, `DIFF=0` (`TOTAL_NEW_GPU_FAULTS=0`) across standalone GPU benchmark and all 4 live `Qwen3.5-9B` `B70_PROF=1` runs.
