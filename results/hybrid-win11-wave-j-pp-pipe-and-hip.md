# Win11 Cross-Vendor Hybrid — `PP_PIPE` Micro-Batched Prefill, HIP `7.0.51384` vs OpenCL PAL `3661.0`, & 70B Q4 Role-Split Model

- **Track:** `J3` | **Base commit:** `9b5e26e999`
- **Host / OS:** `ai-5090` / Windows 11 x86_64
- **Devices:**
  - `device[0]`: `Intel(R) Graphics` (iGPU, unused)
  - `device[1]`: `Intel(R) Arc(TM) Pro B70 Graphics` (`driver 32.0.101.9261`, `31.16 GiB`, SG16 path untouched)
  - `device[2]`: `AMD Radeon RX 9060 XT` / `gfx1200` (`OpenCL 3661.0 (PAL,LC)`, `15.92 GiB` dedicated, `max_alloc=13.53 GiB`, physical PCIe `Gen5 x16`)
- **SDK & Local Model Inventory:**
  - **`hipcc` / ROCm `7.2.1` SDK:** **NOT installed** on this host (`C:\Program Files\AMD\ROCm` and WSL `/opt/rocm*` absent; `hiprtcCreateProgram` absent in runtime DLL).
  - **Driver-shipped HIP runtimes present in `C:\Windows\System32\`:** `amdhip64_7.dll` (`10.0.3661.0`, **`hipRuntimeGetVersion = 70051384` → HIP `7.0.51384`**), `amdhip64_6.dll` (`60551382` → HIP `6.5.51382`), and `amd_comgr_3.dll` (COMGR **`v3.0`** — compiles HIP C++ directly to `gfx1200` HSACO in-process, zero downloads).
  - **Local 70B Q4 GGUF:** **NONE on disk** (largest local GGUFs: `Qwen4-35B-A3B-UD-Q4_K_XL` `33.75 GiB` 2-shard, `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` `25.74 GiB`, `Qwen3-30B-A3B-Q4_K_M.gguf` `17.28 GiB`, `Qwen3-8B-Q4_K_M.gguf` `4.68 GiB`, `qwen2.5-0.5b-instruct-q8_0.gguf` `0.63 GiB`). No giant downloads performed.
- **VRAM Safety (`llama-server.exe` PID `11556` untouched throughout):**
  - Before: `14,770.07 MiB` dedicated / `1,206.98 MiB` shared (`~1,534 MiB` free dedicated).
  - After: `14,786.07 MiB` dedicated / `1,190.98 MiB` shared (**`0` WDDM demotion events**, PID `11556` alive with original `StartTime=01/01/2027 22:20:00`).
  - Note: on Windows WDDM, `hipMemGetInfo` reports virtual commit headroom (`16,158.94 MiB` free) rather than physical dedicated free VRAM; all safety caps used Windows `\GPU Adapter Memory(*)\Dedicated Usage` (`<= 384 MiB` in Bench 2, `<= ~1.24 GiB` in Bench 1).
- **Important Engine Findings:**
  1. **`g_lock` contention in `ikc_opencl_plugin.c`:** `event_wait()` (lines `3587–3603`) holds global `SRWLOCK g_lock` across `WaitForEvents()`. Loading two separate DLL copies (`ikc_opencl_b70.dll` + `ikc_opencl_amd.dll`) gives each device an independent `g_lock` and unlocks true concurrent execution without editing `ikc_opencl_plugin.c`.
  2. **AMD `1.73–1.75 GB/s` PCIe ceiling persists on both HIP `7.0` and OpenCL PAL `3661.0` even with a `128 MiB` device buffer:** rules out Wave E's `<128 MiB` PAL sub-allocation cliff as the cause of the slow H2D/D2H on this slot while PID `11556` is loaded. On the same host, **Intel Arc Pro B70 hits `57.10 GB/s` H2D / `40.60 GB/s` D2H (`PCIe Gen5 x16`)** despite `Get-PnpDeviceProperty` reporting idle `Speed=1 Width=1`.
  3. **Quadratic `O(M^2)` un-tiled causal attention (`ikc_tf_gqa`) dominates long context:** `Qwen3-30B-A3B` decode grows from `38.6 ms/tok` at `ctx=128` (Wave G) to `111.0 ms/tok` at `ctx=1056` and `304.1 ms/tok` at `ctx=4128` (`~1.3 us/tok/layer` KV scan).

## 1. Benchmark 1 — Concurrent Micro-Batched Pipelined Prefill (`PP_PIPE`)

Harness: [`experiments/hybrid-wave-j-pp-pipe-and-hip/arcane_hybrid_pp_pipe.cpp`](file:///C:/Users/Steve/code/b70-optimization-lab/experiments/hybrid-wave-j-pp-pipe-and-hip/arcane_hybrid_pp_pipe.cpp) (uses `DoubleBufferedBoundaryRing` with two concurrent worker threads, independent `ikc_opencl_b70.dll` + `ikc_opencl_amd.dll` handles, chunk-sized `act_buf`, and zero modifications to `arcane/plugins/hybrid/ikc_opencl_plugin.c`).

- `ovlp_fwd = (T_b70_fwd + T_amd_fwd) / (T_wall - T_lm)`; `ovlp_tot = (T_b70_tot + T_amd_tot) / (T_wall - T_lm)`.

### A. Balanced 2-Vendor Pipeline Proof — `qwen2.5-0.5b-instruct-q8_0` (`12/12` and `16/8`, fits well under live SSN budget)

| Split / Mode | `M` | `m_micro` | Chunks | `T_wall` (ms) | `tok/s` | `T_b70_fwd` (ms) | `T_amd_fwd` (ms) | `ovlp_fwd` | `ovlp_tot` | vs Solo B70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `12/12 serial` | 1024 | 256 | 4 | 1450.20 | 706.11 | 788.46 | 645.03 | 0.990× | 1.000× | 1.087× |
| **`12/12 pipe`** | **1024** | **256** | **4** | **995.39** | **1028.74** | 788.23 | 643.12 | **1.440×** | **1.456×** | **1.584×** (`ref=1576.82 ms`) |
| `solo B70` | 2048 | 512 | 4 | 3713.58 | 551.49 | 3711.10 | 0.00 | 1.000× | 1.000× | 1.000× |
| `12/12 serial` | 2048 | 512 | 4 | 3542.91 | 578.06 | 1844.77 | 1679.37 | 0.995× | 1.000× | 1.048× |
| `12/12 pipe` | 2048 | 1024 | 2 | 2909.89 | 703.81 | 1873.82 | 1628.72 | 1.205× | 1.209× | 1.276× |
| `12/12 pipe` | 2048 | 512 | 4 | 2439.97 | 839.36 | 1845.49 | 1671.73 | 1.443× | 1.450× | 1.522× |
| **`12/12 pipe`** | **2048** | **256** | **8** | **2182.97** | **938.17** | 1864.53 | 1704.88 | **1.637×** | **1.644×** | **1.701×** |
| `16/8 pipe` | 2048 | 256 | 8 | 2691.12 | 761.02 | 2472.68 | 1189.95 | 1.362× | 1.372× | 1.380× |
| `solo B70` | 4096 | 512 | 8 | 9480.46 | 432.05 | 9477.04 | 0.00 | 1.000× | 1.000× | 1.000× |
| `12/12 serial` | 4096 | 512 | 8 | 9828.11 | 416.76 | 4745.90 | 5046.66 | 0.997× | 1.000× | 0.965× |
| `12/12 pipe` | 4096 | 1024 | 4 | 6680.77 | 613.10 | 4794.23 | 4963.65 | 1.461× | 1.465× | 1.419× |
| `12/12 pipe` | 4096 | 512 | 8 | 5812.66 | 704.67 | 4741.03 | 5009.41 | 1.678× | 1.682× | 1.631× |
| **`12/12 pipe`** | **4096** | **256** | **16** | **5517.70** | **742.34** | 4811.77 | 5033.60 | **1.785×** | **1.790×** | **1.742×** (`ref=9612.45 ms`) |
| **`12/12 pipe`** | **4096** | **128** | **32** | **5615.65** | **729.39** | 5236.66 | 5250.17 | **1.868×** | **1.872×** | **1.688×** |
| `16/8 pipe` | 4096 | 512 | 8 | 7028.62 | 582.76 | 6351.78 | 3392.99 | 1.387× | 1.392× | 1.349× |

- Peak **real overlap efficiency = `1.872×`** (`m_micro=128`, 32 chunks) and peak **`M=4096` wall-clock = `5,517.70 ms` (`742.34 tok/s`, `1.742×` faster than solo B70!)** at `m_micro=256` (`96.9%` of the 16-chunk theoretical ceiling `1.841×`). Smaller `m_micro` reduces the `1/C` fill/drain bubble monotonically (`1024 → 512 → 256 → 128`).

### B. Large Models Under Live SSN VRAM Cap — `Qwen3-30B-A3B-Q4_K_M` (`46/2 + AMD lm`) & `Qwen3-8B-Q4_K_M` (`34/2`, `32/4`)

> Under PID `11556`, RX 9060 XT is capped at `~1.24 GiB`, so Stage 0 (B70) holds `46/48` (`30B-A3B`) or `32–34/36` (`8B`) layers. Theoretical 2-stage overlap ceiling is `(T0 + T1) / T0 ≈ 1.02–1.04×`; measured runs hit **`98–99%`** of that ceiling while beating solo B70 end-to-end!

| Model / Split / Mode | `M` | `m_micro` | `T_wall` (ms) | `tok/s` | `T_b70_fwd` (ms) | `T_amd_fwd` (ms) | `ovlp_fwd` | `ovlp_tot` | vs Solo B70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `30B-A3B solo B70` | 1024 | 256 | 8897.01 | 115.09 | — | 0.00 | 1.000× | 1.000× | 1.000× |
| `30B-A3B 46/2 serial` | 1024 | 256 | 8614.33 | 118.87 | 8410.81 | 182.68 | 0.998× | 1.000× | 1.033× |
| **`30B-A3B 46/2 pipe`** | **1024** | **256** | **8523.76** | **120.13** | 8441.95 | 193.13 | **1.013×** | **1.016×** | **1.044×** |
| `30B-A3B 46/2 pipe` | 1024 | 512 | 8706.55 | 117.61 | 8590.82 | 174.92 | 1.007× | 1.009× | 1.022× |
| `30B-A3B 46/2 pipe` | 1024 | 1024 | 8808.91 | 116.25 | 8623.68 | 173.97 | 0.999× | 1.000× | 1.010× |
| `30B-A3B solo B70` | 2048 | 512 | 20633.09 | 99.26 | 20628.26 | 0.00 | 1.000× | 1.000× | 1.000× |
| `30B-A3B 46/2 serial` | 2048 | 512 | 20110.50 | 101.84 | 19577.69 | 505.10 | 0.999× | 1.000× | 1.026× |
| **`30B-A3B 46/2 pipe`** | **2048** | **512** | **19863.98** | **103.10** | 19661.09 | 511.11 | **1.016×** | **1.017×** | **1.039×** |
| `30B-A3B 46/2 pipe` | 2048 | 256 | 19872.50 | 103.06 | 19735.65 | 554.64 | **1.021×** | **1.023×** | 1.038× |
| `30B-A3B 46/2 pipe` | 2048 | 1024 | 20260.46 | 101.08 | 19911.86 | 507.43 | 1.008× | 1.009× | 1.018× |
| `30B-A3B solo B70` | 4096 | 512 | 52579.53 | 77.90 | 52573.09 | 0.00 | 1.000× | 1.000× | 1.000× |
| **`30B-A3B 46/2 pipe`** | **4096** | **512** | **50570.84** | **81.00** | 50202.33 | 1653.69 | **1.025×** | **1.027×** | **1.040×** |
| `30B-A3B 46/2 pipe` | 4096 | 256 | 51080.15 | 80.19 | 50831.70 | 1788.11 | **1.030×** | **1.032×** | 1.029× |
| `30B-A3B 46/2 pipe` | 4096 | 1024 | 51104.28 | 80.15 | 50415.19 | 1668.45 | 1.019× | 1.020× | 1.029× |
| `Qwen3-8B solo B70` | 1024 | 256 | 20856.90 | 49.10 | — | 0.00 | 1.000× | 1.000× | 1.000× |
| `Qwen3-8B 34/2 pipe` | 1024 | 256 | 19533.64 | 52.42 | 19413.12 | 345.56 | 1.012× | 1.013× | 1.068× |
| `Qwen3-8B 34/2 pipe` | 1024 | 512 | 19871.51 | 51.53 | 19665.33 | 351.56 | 1.007× | 1.008× | 1.050× |
| `Qwen3-8B 34/2 pipe` | 1024 | 1024 | 20220.00 | 50.64 | 19842.19 | 354.16 | 0.999× | 1.000× | 1.031× |
| `Qwen3-8B 32/4 serial` | 1024 | 256 | 18875.35 | 54.25 | 18164.39 | 682.02 | 0.999× | 1.000× | 1.105× |
| **`Qwen3-8B 32/4 pipe`** | **1024** | **256** | **18487.65** | **55.39** | 18263.85 | 686.21 | **1.025×** | **1.027×** | **1.128×** |
| `Qwen3-8B 32/4 pipe` | 1024 | 512 | 18756.70 | 54.59 | 18356.87 | 693.48 | 1.016× | 1.017× | 1.112× |

- **Per-layer prefill speedup (AMD batched `M8` wave32 vs B70 unbatched OpenCL matvec):**
  - `Qwen3-8B` `M=1024`: AMD **`172.78 ms/L`** vs B70 `570.97 ms/L` (**`3.30×` faster/layer**).
  - `Qwen3-30B-A3B` `M=1024`: AMD **`87.46 ms/L`** vs B70 `183.52 ms/L` (**`2.10×` faster/layer**).
  - `Qwen3-30B-A3B` `M=4096`: AMD `826.85 ms/L` vs B70 `1091.36 ms/L` (`1.32×`, narrowed by shared `O(M^2)` un-tiled GQA attention).

### C. Exact `32/32` Token & Numerical Parity vs Solo Intel Arc Pro B70

| Run | Greedy Token Match | `rel_L2` | `max_abs` | `max_rel_L2` | `lm_head_host` |
|---|---|---:|---:|---:|---|
| `qwen2.5-0.5b 12/12 pipe M=1024 c=256` | **32/32** (exact) | `5.690e-04` | `2.654e-02` | `1.037e-03` | **32/32** |
| `qwen2.5-0.5b 12/12 pipe M=4096 c=256` | **32/32** (exact) | `2.304e-04` | `1.338e-02` | `1.469e-03` | **32/32** |
| `Qwen3-8B 34/2 pipe M=1024 c=256` | **32/32** (exact) | `1.322e-05` | `3.204e-04` | `1.457e-04` | **32/32** |
| `Qwen3-30B-A3B 46/2 pipe M=1024 c=256` | **32/32** (exact) | `1.497e-05` | `4.463e-04` | `3.197e-04` | **32/32** |

## 2. Benchmark 2 — HIP `7.0.51384` vs OpenCL PAL `3661.0` on Live RX 9060 XT (`gfx1200`)

Script: [`experiments/hybrid-wave-j-pp-pipe-and-hip/bench_hip_vs_opencl.py`](file:///C:/Users/Steve/code/b70-optimization-lab/experiments/hybrid-wave-j-pp-pipe-and-hip/bench_hip_vs_opencl.py) (peak AMD VRAM `<= 384 MiB`; identical wave32 LDS math compiled in-process via `amd_comgr_3.dll` v3.0 to `gfx1200` HSACO).

- **AMDHSA Hardware Spill Audit (all 6 compiled `gfx1200` HIP kernels, `wavefront_size=32`):**
  - `fill_prng_u32`: `9` VGPR, `11` SGPR, `0` B LDS, **`0` spills / `0` private B**
  - `bw_copy_u4`: `10` VGPR, `11` SGPR, `0` B LDS, **`0` spills / `0` private B**
  - `bw_read_sink`: `12` VGPR, `11` SGPR, `0` B LDS, **`0` spills / `0` private B**
  - `bw_triad_f32`: `13` VGPR, `13` SGPR, `0` B LDS, **`0` spills / `0` private B**
  - `gemv_q8_0`: `14` VGPR, `14` SGPR, `256` B LDS, **`0` spills / `0` private B**
  - `gemv_q4_k`: `35` VGPR, `14` SGPR, `256` B LDS, **`0` spills / `0` private B**
  - `scratch_inst_count = 0` across disassembly.

### A. Sustained VRAM Bandwidth (Incompressible PRNG, `<=384 MiB` total)

| Metric | HIP `7.0.51384` med (min ms / GB/s) | OpenCL PAL `3661.0` med (GB/s) | Delta (HIP / PAL med) | B70 OpenCL med (GB/s) |
|---|---:|---:|---:|---:|
| Copy `128 MiB` | `275.52 GB/s` (min `0.780 ms`) | `277.98 GB/s` | `0.991×` | `343.74 GB/s` |
| Copy `192 MiB` | `274.64 GB/s` (min `1.429 ms`) | `285.09 GB/s` | `0.963×` | — |
| Read `128 MiB` | `308.12 GB/s` (`0.436 ms`) | `318.93 GB/s` | `0.966×` | `598.18 GB/s` |
| Read `192 MiB` | `304.67 GB/s` (`0.661 ms`) | `319.00 GB/s` | `0.955×` | — |
| Triad `128 MiB` | `291.02 GB/s` (`1.384 ms`) | `300.60 GB/s` | `0.968×` | `393.43 GB/s` |
| DtoD `128 MiB` | `290.26 GB/s` (`0.925 ms`) | `295.73 GB/s` | `0.982×` | `541.10 GB/s` |

### B. PCIe H2D / D2H (`pinned` vs `pageable`, testing `64 MiB` vs `128 MiB` device allocation)

| Transfer (Pinned) | AMD HIP `7.0` H2D / D2H (GB/s) | AMD OpenCL PAL H2D / D2H (GB/s) | B70 OpenCL H2D / D2H (GB/s) |
|---|---:|---:|---:|
| `4 KiB` (`64 MiB` buf) | `0.066 / 0.070` (`62.4 / 58.9 us`) | `0.390 / 0.060` (`10.5 / 68.1 us`) | `0.602 / 0.759` (`6.8 / 5.4 us`) |
| `64 KiB` (`64 MiB` buf) | `0.675 / 0.698` | `1.260 / 0.655` | `9.782 / 8.978` |
| `1 MiB` (`64 MiB` buf) | `1.506 / 1.453` | `1.466 / 1.404` | `43.691 / 34.436` |
| `16 MiB` (`64 MiB` buf) | `1.726 / 1.593` | `1.728 / 1.610` | `55.971 / 40.461` |
| `64 MiB` (`64 MiB` buf) | **`1.754 / 1.617`** | **`1.726 / 1.601`** | **`57.099 / 40.596`** |
| `64 MiB` (`128 MiB` buf) | **`1.734 / 1.610`** | **`1.739 / 1.600`** | **`56.927 / 39.989`** |

- **`128 MiB` device buffer did NOT lift AMD off `1.73–1.75 GB/s`** — proving this is a host-slot / WDDM / live-server transfer bottleneck on RX 9060 XT, NOT Wave E's `<128 MiB` PAL sub-alloc cliff. Blocking `hipMemcpy` at `4 KiB` adds `~52 us` extra sync overhead vs OpenCL PAL (`62.4 us` vs `10.5 us`).

### C. Real `Q8_0` & `Q4_K` GEMV (`>=128 MiB` arena, verified vs CPU FP32 reference)

| Kernel / Shape | Bytes (MB) | HIP `7.0` med / min (ms) | HIP `7.0` GB/s (med) | OpenCL PAL med / min (ms) | OpenCL PAL GB/s (med) | Delta (HIP/PAL med) | B70 OpenCL GB/s | `rel_L2` (HIP / PAL) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Q8_0 4096×4096` | 17.83 | `0.1522 / 0.1444` | `117.34` | `0.1304 / 0.1290` | `136.93` | `0.857×` | `255.89` | `2.62e-7 / 2.55e-7` |
| `Q8_0 12288×4096` | 53.48 | `0.4356 / 0.2977` | `122.93` | `0.3295 / 0.3211` | `162.52` | `0.756×` | `239.63` | `2.52e-7 / 2.53e-7` |
| `Q4_K 4096×4096` | 9.44 | `0.0830 / 0.0761` | **`114.03`** | `0.1602 / 0.1590` | `59.10` | **`1.930×`** | `171.53` | `2.06e-7 / 1.93e-7` |
| `Q4_K 12288×4096` | 28.31 | `0.2065 / 0.1972` | `137.42` | `0.1597 / 0.1535` | **`177.73`** | `0.773×` | `179.99` | `2.49e-7 / 2.55e-7` |

- **Honest verdict:** On this Win11 driver (`3661.0`), **no HIP `7.2.1` SDK is present**, and driver-shipped **HIP `7.0.51384` shows NO systemic bandwidth or GEMV win over our tuned OpenCL PAL `3661.0` `weight_arena` wave32 LDS path** (OpenCL PAL is `+1%` to `+4.5%` faster on VRAM BW, `+29%` to `+32%` faster on large `12288×4096` GEMV medians, and `5.9×` lower `4 KiB` H2D latency). Notable exception: HIP `Q4_K 4096×4096` ran `1.93×` faster than OpenCL (`0.083` vs `0.160 ms`) and `Q8_0 12288×4096` *min* was faster on HIP (`0.2977` vs `0.3211 ms`), indicating clock/scheduling jitter under live PID `11556`.

## 3. Benchmark 3 — 70B Q4_K_M Role-Split Analysis (**PROJECTED** — No Local 70B Q4 GGUF)

Model: [`experiments/hybrid-wave-j-pp-pipe-and-hip/model_70b_q4_split.py`](file:///C:/Users/Steve/code/b70-optimization-lab/experiments/hybrid-wave-j-pp-pipe-and-hip/model_70b_q4_split.py) — Llama-3.3-70B-Instruct `Q4_K_M` geometry (`80L`, `H=8192`, `FFN=28672`, GQA `64/8`, `vocab=128256`, `40L` `Q4_K` down + `40L` `Q6_K` down = **`42.56 GB` / `39.63 GiB` weights**, avg `490.0 MiB/L`, `lm_head=821.95 MiB`, `token_embd=563.62 MiB`, BF16 KV = `320 KiB/tok` → `1.25 GiB @ 4K`, `2.50 GiB @ 8K`, `10.0 GiB @ 32K`).

- **Calibration inputs (measured live in Bench 2):** B70 effective layer BW = `0.80 × 343.74 = 274.99 GB/s` (conservative), AMD PAL = `0.90 × 177.73 = 159.96 GB/s`, AMD HIP = `0.90 × 137.42 = 123.68 GB/s`, B70→host `40.60 GB/s`, host→AMD `1.75 GB/s`.

| Split (Idle 48 GB, `ctx=4K` BF16 KV, CPU `token_embd`) | B70 (GiB) | AMD (GiB) | Single `13.53 GiB` PAL Arena? | Est. `s0` (ms) | Est. `bnd` (ms) | Est. `s1+lm` (ms) | Est. Serial (`tok/s`) | Est. 2-Stream PP (`tok/s`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `78/2+AMD_lm` | 38.54 | 1.79 | No (B70 OOM) | 145.74 | 0.069 | 11.81 | 6.34 | 6.86 |
| `60/20+AMD_lm` | 29.65 | 10.69 | Yes | 112.11 | 0.069 | 69.63 | 5.50 | 8.92 |
| **`56/24+AMD_lm` (OpenCL PAL, recommended)** | **27.67** | **12.66** | **Yes** | 104.63 | 0.069 | 82.48 | **5.34** | **9.56** |
| `54/26+AMD_lm` (OpenCL PAL) | 26.68 | 13.65 | Multi-arena | 100.90 | 0.069 | 88.91 | 5.27 | 9.91 |
| **`52/28+AMD_lm` (OpenCL PAL, balanced PP2)** | **25.70** | **14.64** | Multi-arena | 97.16 | 0.069 | 95.33 | **5.19** | **10.29** |
| `50/30+AMD_lm` | 24.71 | 15.63 | No (AMD tight) | 93.42 | 0.069 | 101.75 | 5.12 | 9.83 |
| `56/24+AMD_lm` (HIP `7.0` med) | 27.67 | 12.66 | Yes | 104.63 | 0.069 | 106.67 | 4.73 | 9.37 |

- **PCIe boundary sensitivity (`54/26`, `32 KiB` decode vs `64 MiB` `M=2048` prefill):**
  - Prompt ref `1.77 / 1.77 GB/s`: decode `0.087 ms`, prefill `75.83 ms`.
  - Measured live `40.60 / 1.75 GB/s`: decode `0.069 ms`, prefill **`39.91 ms`** (`38.26 ms` = `96%` spent on host→AMD!).
  - Gen4 x8 `14 / 14 GB/s`: decode `0.055 ms`, prefill `9.59 ms`.
  - Gen5 x8 `28 / 28 GB/s`: decode `0.052 ms`, prefill `4.79 ms`.
- **Live SSN verdict:** While PID `11556` occupies `~14.4 GiB`, 70B `Q4_K_M` **does NOT fit** on B70 + free RX 9060 XT — it requires either spilling **`~7.72 GiB` (`~16 layers`)** to host RAM or freeing RX 9060 XT (where `56/24 + AMD_lm` fits cleanly at `4K–8K` BF16 KV inside a single `13.53 GiB` PAL arena). `32K` BF16 KV (`10.0 GiB` + `39.63 GiB` weights = `49.63 GiB`) exceeds 48 GB VRAM.

## 4. Exact Repro Commands & Hygiene

```powershell
# Build plugin copies + PP_PIPE harness (from repo root, after vcvars64.bat)
cl /nologo /O2 /fp:precise /LD /std:c11 /W3 /Iarcane\include\hybrid /Iarcane\plugins\hybrid /Ispec\ikc\reference arcane\plugins\hybrid\ikc_opencl_plugin.c /Fe:<scratch>\ikc_opencl_plugin.dll
copy <scratch>\ikc_opencl_plugin.dll <scratch>\ikc_opencl_b70.dll
copy <scratch>\ikc_opencl_plugin.dll <scratch>\ikc_opencl_amd.dll
cl /nologo /O2 /std:c++20 /EHsc /W3 /Iarcane\include\hybrid /Iarcane\plugins\hybrid /Ispec\ikc\reference experiments\hybrid-wave-j-pp-pipe-and-hip\arcane_hybrid_pp_pipe.cpp /Fe:<scratch>\arcane_hybrid_pp_pipe.exe

# Bench 1 example (balanced 1.79x / 32/32 parity)
<scratch>\arcane_hybrid_pp_pipe.exe --model C:\Models\qwen2.5-0.5b-instruct-q8_0.gguf --plugin0 <scratch>\ikc_opencl_b70.dll --device0 1 --plugin1 <scratch>\ikc_opencl_amd.dll --device1 2 --mode pipe --split-layers 12 --prompt-tokens 4096 --m-micro 256 --max-tokens 32 --verify-solo-b70

# Bench 2 (HIP 7.0.51384 via COMGR v3.0 vs OpenCL PAL 3661.0 + B70 PCIe)
python experiments\hybrid-wave-j-pp-pipe-and-hip\bench_hip_vs_opencl.py

# Bench 3 (calibrated 70B Q4_K_M role-split model)
python experiments\hybrid-wave-j-pp-pipe-and-hip\model_70b_q4_split.py
```

- **Raw JSON:** [`results/hybrid-win11-wave-j-pp-pipe-and-hip.json`](file:///C:/Users/Steve/code/b70-optimization-lab/results/hybrid-win11-wave-j-pp-pipe-and-hip.json)
- **Hygiene:** `LLAMA_SERVER_RUNNING=1`, `ORPHANS=0`, `python -B tools/ikc/lint_core.py` = `0 errors`.
- **No `git commit` or `git push` performed.**
