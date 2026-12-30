# Issue `#618` Stage 2 — Live Arc Pro B70 `.ze_info`, Precision & Prefill ABBA (`steve-b70s`)

- **Host / GPU:** `steve-b70s` — `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:43:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`)
- **Toolchain:** Linux `7.0.0-56-generic`, `Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0 (2026.3.0.20261206)`, `ocloc 26.44.40734.11`
- **Base commit:** `adb45443e8` (zero production header or engine edits — **no Qwen4 checkpoint exists on `steve-b70s`** for live E2E quality/parity gating)
- **Timestamp (UTC):** `2026-12-30T13:48:54Z`
- **Standalone AOT binary:** `/tmp/w618_w652/bench_q8p_618_unbias_gpu_v2` (`BUILD_S=7`, SHA-256 `795d5d20c0df79b4a8f6f0de94589ced25ba22ee8875c8b12c99d23f07de2c4f`, flags `-fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -fno-fast-math -ffp-contract=off`)
- **Machine-readable receipt:** [q8p-618-live-steve-b70s.json](q8p-618-live-steve-b70s.json)
- **Stage 1 reference:** [q8p-618-unbias-cancellation-screen.md](q8p-618-unbias-cancellation-screen.md)

## Key Takeaway (Do NOT Blindly Apply `f - kBiasF32` to `Int8Kernel`!)

1. **`.ze_info` (all 12 kernels):** `images=1, kernels=12, spills=0, private_kernels=0, thread_buffer_kernels=0`.
2. **Fault audit:** `PRE_FAULTS=113`, `POST_FAULTS=113`, `DIFF=0` (`TOTAL_NEW_GPU_FAULTS=0`).
3. **Critical live hardware finding on `Int8Kernel<WN, false, float>` (`qwen4_q8p_prefill_fast.hpp`):**
   - **Immediate `f -= kBiasF32` (`imm_sub`)** achieves **`408×–4,100×` better `rel_l2`** on the checked `16×16` corner, **but costs `+6.22%` to `+17.21%` latency** on Arc Pro B70 because it adds `512` scalar FP32 subtractions per 32-wide dot block across `MT=4`.
   - **Zero-bias `xmx::dpas(0, v, ai)` + `es::simd<float, 128>(s)` (`i32_cvt`)** yields **matching rounded FP64 error metrics** (`rel_l2 = 8.535e-08..2.078e-07`, **`408×–4,100×` better**; mathematically identical to `imm_sub` for `|int_dot| <= 520,192 < 2²⁴`) while cutting overhead to **`+0.01%..+0.80%`** on multi-slot `M=512, K=4096` (`+3.27%` at `M=1024`, `+5.51%` half-WG `M=256`, `+5.56%..+6.50%` single-slot `1×17 MiB`, `+9.09%` gather `K=512`).
4. **Critical live hardware finding on HC-INT8 inner loop (`qwen4_hc_int8_prefill_fast.hpp`):**
   - On **`HcDown` (`K=8192, GB=4`, single-slot L2-hot `2.1 MiB` W)**, **`imm_sub` observed average was `1.0194×–1.0211×` (`-1.90%` to `-2.06%`) faster** than deferred `pre` while improving `rel_l2` **`18.1×–45.6×`** (single-run average; no independent repeat trials).
   - On **`HcUp` (`K=256, GB=2`, single-slot L2-hot `0.53 MiB` W)**, **`imm_sub`** was **`+0.96%..+1.50%`** (`i32_cvt` **`+0.65%..+0.97%`**) while improving `rel_l2` **`5.7×–190.5×`**.

> **Recommendation for Qwen4 Checkpoint Hosts:** Keep production Qwen4 headers unchanged until verified on a host with a real Qwen4 checkpoint. When promoting `#618`, test **`i32_cvt` (`dpas(0)` + `float(s)`)** for `qwen4_q8p_prefill_fast.hpp` (`Int8Kernel`) and **`imm_sub` (`f -= kBiasF32`)** for `qwen4_hc_int8_prefill_fast.hpp` (`HcDown`/`HcUp`) — do NOT blindly apply `f -= kBiasF32` to `Int8Kernel`!

## Measured Live Card-0 ABBA & FP64 Precision

### 1. `Q8pPrefillKernel` (exact `Int8Kernel<WN, false, float>` geometry: `WM=16, MT=4, KC=256, NB=3`)

| Workload | `old` (deferred) ms | `imm_sub` ms (vs old) | `i32_cvt` ms (vs old) | `old` `rel_l2` / `max_abs` | `imm_sub` = `i32_cvt` `rel_l2` / `max_abs` | Precision Gain (`rel_l2`) |
|---|---:|---:|---:|---:|---:|---:|
| `wn1_normal` `512×4096×4096` (cold `4×17 MiB`) | `0.1098` | `0.1166` (`0.9414×` / `+6.22%`) | **`0.1107`** (`0.9921×` / **`+0.80%`**) | `8.475e-05` / `7.837e-02` | `2.078e-07` / `1.498e-04` | **`408×`** |
| `wn1_alt` `512×4096×4096` (`1×17 MiB`) | `0.1010` | `0.1184` (`0.8532×` / `+17.21%`) | `0.1066` (`0.9473×` / `+5.56%`) | `7.793e-04` / `4.257e-01` | `1.901e-07` / `1.565e-04` | **`4,100×`** |
| `wn1_cancel` `512×4096×4096` (`1×17 MiB`)* | `0.0826` | `0.0931` (`0.8864×` / `+12.82%`) | `0.0879` (`0.9389×` / `+6.50%`) | `0.000e+00` / `0.000e+00` | `0.000e+00` / `0.000e+00` | exact control |
| `wn1_halfwg` `256×4096×4096` (cold `4×17 MiB`) | `0.0726` | `0.0796` (`0.9122×` / `+9.63%`) | `0.0766` (`0.9477×` / `+5.51%`) | `8.475e-05` / `7.837e-02` | `2.078e-07` / `1.498e-04` | **`408×`** |
| `wn1_large` `1024×4096×4096` (cold `4×17 MiB`) | `0.2209` | `0.2364` (`0.9343×` / `+7.03%`) | `0.2281` (`0.9683×` / `+3.27%`) | `8.475e-05` / `7.837e-02` | `2.078e-07` / `1.498e-04` | **`408×`** |
| `wn2_normal` `512×2048×4096` (cold `6×8.5 MiB`) | `0.0549` | `0.0585` (`0.9385×` / `+6.56%`) | **`0.0549`** (`0.9999×` / **`+0.01%`**) | `1.020e-04` / `1.043e-01` | `1.879e-07` / `1.989e-04` | **`543×`** |
| `wn2_gather` `512×2048×512` (`1×1.1 MiB`, `K<1024`) | `0.0088` | `0.0102` (`0.8662×` / `+15.45%`) | `0.0096` (`0.9167×` / `+9.09%`) | `4.004e-05` / `1.292e-02` | `8.535e-08` / `2.765e-05` | **`469×`** |

*\*Note: In this synthetic `wn1_cancel` pattern, `d*kBias` is always exact in FP32 for any single binary16 `d`, and here `d ∈ {0.02, 0.05, 0.1}` with `idot = ±204,800` kept running `acc = 52,328,448.0` and `dsum = 4.15869140625` unrounded (`rel_l2=0.0`); the Stage 1 CPU `W3b` test covers the general opposite-sign cancellation regime where deferred unbias loses `6,299×` L2 precision. Also note `wn1_alt`, `wn1_cancel`, and `wn2_gather` used `w_slots=1`, and `wn1_cancel` uses repetitive `{+100,-100,0}` W / constant `64` X (compression-friendly).*

### 2. `HcLoopBenchKernel` (exact `rescale` + `add_block` inner math; standalone single-team L2-hot kernel)

| Workload | `old` (`pre`) ms | `imm_sub` ms (vs old) | `i32_cvt` ms (vs old) | `old` `rel_l2` / `max_abs` | `imm_sub` = `i32_cvt` `rel_l2` / `max_abs` | Precision Gain (`rel_l2`) |
|---|---:|---:|---:|---:|---:|---:|
| `hc_down_normal` (`256×256`, `K=8192, GB=4`) | `0.0271` | **`0.0265`** (**`1.0211×` / `-2.06%`**) | `0.0275` (`0.9835×` / `+1.67%`) | `1.535e-05` / `1.949e-02` | `3.367e-07` / `6.071e-04` | **`45.6×`** |
| `hc_down_extreme` (`256×256`, `K=8192, GB=4`) | `0.0270` | **`0.0265`** (**`1.0194×` / `-1.90%`**) | `0.0275` (`0.9811×` / `+1.92%`) | `9.182e-06` / `1.924e+00` | `5.066e-07` / `1.121e-01` | **`18.1×`** |
| `hc_up_normal` (`256×2048`, `K=256, GB=2`) | `0.0066` | `0.0067` (`0.9905×` / `+0.96%`) | `0.0067` (`0.9904×` / `+0.97%`) | `1.223e-05` / `2.699e-03` | `6.420e-08` / `2.081e-05` | **`190.5×`** |
| `hc_up_extreme` (`256×2048`, `K=256, GB=2`) | `0.0066` | `0.0067` (`0.9852×` / `+1.50%`) | `0.0067` (`0.9936×` / `+0.65%`) | `3.598e-07` / `1.266e-02` | `6.282e-08` / `2.712e-03` | **`5.7×`** |

### Scope & Audit Caveats
- `HcLoopBenchKernel` benchmarks the exact `rescale` + `add_block` inner math using byte-offset `es::gather<hf, 16>` with a single L2-hot weight allocation (`2.1 MiB` HC-down, `0.53 MiB` HC-up) and without the multi-team `KS=3/4` SLM reduction of full `HcDownInjectInt8Kernel` or the `sigmoid_fast`/FWHT epilogue of `HcUpPreMeanInt8Kernel`. Full-kernel AOT `.ze_info` + real-model prefill ABBA must run on a host carrying a Qwen4 checkpoint before merging production edits.
- Prototype harness checks only a `16×16` (Q8P) / `8×16` (HC) output corner without `std::isfinite` assertions or full-output `memcmp` between `imm_sub` and `i32_cvt`; JSON `*_ms` values are rounded to 4 decimals (causing minor apparent drift vs unrounded `printf` ratios such as `hc_up_normal` `0.9905×`). An independent scalar FP32 audit emulation of `wn2_normal` gave `rel_l2=1.816e-7` vs reported `1.879e-7` (likely FP32 accumulation order). Standalone prototype uses default `sycl::malloc_device` allocation (4 KiB page-aligned on Level Zero) and is not promoted to production.
- First prototype run (`v1`, before adding `i32_cvt`) also reproduced the `Int8Kernel` `imm_sub` regression (`+5.17%` to `+16.37%` slower) with `0` spills / `DIFF=0`. (`v1` had an element-vs-byte offset bug in `HcLoopBenchKernel`'s `es::gather<hf, 16>`, fixed in `v2` above.)
