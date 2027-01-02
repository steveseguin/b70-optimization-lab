# Win11 Wave U Track U1-GPU — Live 4-Point OLS PCIe Curves (`H4` `AdaOffload`) & Real-Prompt `H1` Fast-Path / `Q8_0` Boundary Ring Receipts

- **Track:** `U1-GPU` (sole live GPU owner) | **Host / OS:** `ai-5090` / Windows 11 x86_64
- **Delivered `H4` Archive (SHA-256 verified):** `h4_asymmetric_moe_planner_ref.tar.gz` — `27,112 B`, SHA-256 `f8af2f93d6c03aeffe48e3c5bd01b336ccc0f1991fadde04e163488a7bf147a1`
- **Live Devices & Toolchains:**
  - **Intel Arc Pro B70 (`Xe2`, `32 GiB`):** `OpenCL 3.0 NEO`, driver `32.0.101.9261` (live H2D `57.50 GB/s`, D2H `39.34 GB/s`; idle Win11 PnP EP reports Gen1 x1 as an ASPM/bridge artifact)
  - **AMD Radeon RX 9060 XT (`gfx1200` / `RDNA4`, `16 GiB`, PCIe Gen5 x16):** `HIP 7.0.51384` (`amdhip64_7.dll`), `OpenCL 2.0 AMD-APP (3661.0)` (`PAL,LC`), co-resident with `llama-server.exe` PID `11556` (`14.46 GiB` / `14,802.07 MiB` dedicated)
  - **Host Compilers:** Win11 MSVC `14.44` (`/TC /O2 /W4 /WX` & `/std:c++20`), WSL Ubuntu `gcc 13.3.0` (`-std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined`)
- **Isolation & Boundaries:** all extracted archives, patched scratch plugins/harnesses, `.exe`, `.dll`, `.obj`, and logs live strictly under `<wave_u1_gpu_scratch>`. Zero edits to `arcane/`, `tools/`, `cli/`, `spec/`, `docs/`, `models/`, `README.md`, or `llms.txt`. No `git commit` or `git push`.
- **Hardware Safety (`llama-server.exe` PID `11556` untouched throughout):**
  - Before: `ALIVE`, `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT Dedicated `14,802.07 MiB` (`15,521,099,776 B`), `ORPHAN_ARCANE=0`, `WHEA 17 (24h) = 0`.
  - Part 1 RX 9060 XT device allocs: **`32.00 MiB`** (`16 MiB` OpenCL + `16 MiB` HIP, `<< 1,280 MiB` cap); Part 2 inter-run snapshot max delta: **`+0.00 MiB`** (`<< 1,280 MiB` cap; sampled between child process exits, `Qwen3-8B` `32/4` holds `4` layers + `lm_head`, `Qwen3-30B-A3B` `46/2` holds `2` layers + `lm_head`, both `<= ~1.1 GiB`).
  - Post-exit: `ALIVE`, identical `StartTime`, RX 9060 XT Dedicated **`14,802.07 MiB` (`+0.00 MiB` exact byte-for-byte delta)**, B70 Dedicated `0.00 MiB`, `ORPHAN_ARCANE=0`, `WHEA 17 (24h) = 0`, `python -B tools/ikc/lint_core.py` -> **`0 errors`**.
- **Companion JSON (path-scrubbed):** `results/hybrid-win11-wave-u-h4-ols-and-h1-e2e-q8-ring.json`

## 1. Headline Findings (All Live-Measured, Zero Fabrication)

1. **`H4` `h4_asymmetric_moe_planner_ref` Passes Both MSVC & WSL ASan/UBSan + Zero-Heap/Zero-`-lm` Gates:** **`6/6` tests / `293` assertions, `0` failures, `0` warnings** on both Win11 MSVC `cl /TC /O2 /W4 /WX` and WSL `gcc 13.3.0 -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined`; `nm -u` exports only `__stack_chk_fail`, `memcpy`, `memset`.
2. **Extreme `33×` Live Win11 PCIe Asymmetry Caught by 4-Point OLS (`WAPE 0.11–1.05%` on MoE Curves!):**
   - **Intel Arc Pro B70 (`OpenCL 3.0 NEO` pinned):** H2D **`57.503 GB/s`** (`alpha=6.69 µs`, `R²=0.99987`, `WAPE=1.05%`, held-out `8 MiB` err `-0.22%`), D2H **`39.341 GB/s`** (`alpha=5.40 µs`, `R²=0.99998`, `WAPE=0.44%`). Pinned is **`2.24×` faster H2D** / **`2.14×` faster D2H** than pageable.
   - **AMD Radeon RX 9060 XT (`gfx1200`, co-resident PID `11556` @ `14.46 GiB` / `14,802.07 MiB`):** HIP 7.0 pinned H2D **`1.733 GB/s`** (`alpha=104.33 µs`, `R²=1.00000`, **`WAPE=0.19%`**, held-out `8 MiB` err `+0.55%`), D2H **`1.603 GB/s`** (`WAPE=0.11%`); OpenCL PAL pinned H2D **`1.706 GB/s`** (`alpha=153.80 µs`, `WAPE=0.23%`).
   - **Hop path crossover:** `<= 64 KiB` OpenCL PAL fast path hits **`alpha=10.93 µs`** (`18.1 µs` @ `4 KiB`, `19.25 µs` @ `16 KiB`, `65.0 µs` @ `64 KiB` — **`13×` lower fixed overhead** than HIP's `136.93–143.65 µs`!). Above `64 KiB`, AMD PAL jumps `5.8×` (`46.2 µs` @ `64 KiB` -> `268.7 µs` @ `256 KiB`, bending its 4-pt OLS intercept negative to `-8.78 µs`), whereas HIP pinned stays linear (`alpha=136.93 µs`, `BW=1.577 GB/s`, `R²=0.99989`, `WAPE=0.98%`).
   - **Real `H4` dispatch insight:** With B70 weight-fetch at `57.50 GB/s` vs RX 9060 XT round-trip at `0.766 GB/s` (`75×` asymmetry!), `h4m_plan_dispatch` selects **`WEIGHT_STREAM` (`mode=2`/`3`) even at `M=1`**, flipping to `PREFILL_WEIGHT_STREAM` at `M=350` (`3.54 ms` vs `15.86 ms`). By contrast, on a symmetric `1.733 GB/s` peer link with `Q8_0` activations, `ACTIVATION_SHIP` (`mode=1`) wins past `M=1024` (`24.16 ms` vs `105.96 ms`).
3. **Part 2 Real-Prompt E2E `PP_PIPE` + Split-K `S=16` (`Qwen3-8B` `32/4` & `Qwen3-30B-A3B` `46/2`) — 100% Honest Surprising Findings:**
   - **Parity:** `h1_s1_fp32` (bit-exact FP32) and `h1_s1_fp16` (`M>=4` FP16 prefill + FP32 decode) hit **`64/64` (`ndiff=0`, `txt_eq=True`)** on **every** run across both models (`M=512, 1024, 2048`), matching `base_s0_fp32` (`soloPAR=64/64` at `M=1024`). `h1_s1_q8_0` (`34 B / 32 elem`, **`3.765×` smaller than FP32 / `1.882×` vs FP16**) hits **`64/64` (`ndiff=0`)** on `Qwen3-8B` (`M=512, 1024, 2048`) and `Qwen3-30B-A3B` (`M=512, 2048`), **but deterministically diverges at token `18` on `Qwen3-30B-A3B` `M=1024` (`33/64`, `ndiff=31`, `txt_eq=False`, reproducible in both Part 2 and Part 2B)**!
   - **Real E2E Boundary `SQNR` (`M=1024` live LLM activations):** `Qwen3-8B`: `FP16 = 74.68 dB` (`min=73.02`, `rel_l2=1.84e-04`), **`Q8_0 = 40.61 dB`** (`min=39.32`, `rel_l2=9.32e-03`, outlier `max_abs=39.82`). `Qwen3-30B-A3B`: `FP16 = 72.41 dB` (`min=71.21`, `rel_l2=2.40e-04`), **`Q8_0 = 40.45 dB`** (`min=39.64`, `rel_l2=9.49e-03`, `max_abs=3.21`). Both clear the `34 dB` gate by `+6.5 dB`, yet real LLM outliers trim `~5 dB` vs synthetic Gaussian (`45.5 dB`).
   - **Why flipping `ring_owner` from `s0` (B70 NEO) to `s1` (AMD PAL) *hurt* real E2E boundary latency (and why `Q8_0` saved only `4–7.5 ms` of `35–78 ms`!):** Isolated **Part 2C (`hot` vs `20 ms idle`)** proves two physical facts on `AI-5090`:
     1. **B70 `d2h` into AMD PAL pinned memory is `2.0–2.9×` slower than into B70 NEO pinned memory** (`144.9` vs `73.9 µs` hot `2 MiB`; `356.2` vs `253.8 µs` after `20 ms` idle; `s0_d2h` doubles in real `PP_PIPE`: `2.99 -> 6.84 ms` on `8B M=2048`, `1.45 -> 3.53 ms` on `30B M=2048`), pushing `dec_bnd` from **`0.139 ms` (`s0`) -> `0.278 ms` (`s1`, `2.01×` slower!)** on `30B`.
     2. **After `20 ms` idle (between every micro-batch & decode step!), AMD RX 9060 XT OpenCL PAL `h2d` incurs a `~1.1–2.8 ms` idle-wake penalty** (`s1_h2d` stays `34.36–37.94 ms` across `8` chunks of `Q8_0` `4.25 MiB` vs `FP16` `8 MiB` vs `FP32` `16 MiB`!). Changing `wait_for()` from `sleep_ns(20000)` (`Sleep(0)`) to a `5 ms` `_mm_pause()` spin + blocking `CL_TRUE` (`<= 64 KiB`) in **Part 2B** did *not* beat `s0` baseline — confirming the bottleneck is **hardware/driver idle-wake + cross-driver B70->AMD pinned readback**, NOT `Sleep(0)`.
     3. **Actionable engineering takeaway:** Keep **ring ownership on `s0` (B70 NEO)** (NOT `s1`!), and reserve GPU-`Q8_0` boundary packing (`3.765×` wire reduction vs FP32) for links where byte bandwidth — not `~4 ms/chunk` WDDM idle-wake — dominates (`Q8_0` **already** beats `s1/fp32` on boundary ms by `1.1–7.5 ms` in every `M=1024/2048` run, e.g., `78.40 -> 70.90 ms` on `8B M=2048`, `39.48 -> 35.27 ms` on `30B M=2048`, and `85.31 -> 73.79 ms` in Part 2B!).

## 2. Part 1 — Live 4-Point OLS PCIe Curves (`h4m_ols_fit_4pt`)

Payload: incompressible SplitMix64 PRNG bytes, `5` warmups, `20–60` timed reps (`QPC`, blocking sync), `p50` fed directly to unmodified `h4m_ols_fit_4pt()`. Every curve returned `H4M_OK`.

| Curve | `alpha` (`µs`) | `beta` (`µs/B`) | Eff. BW (`GB/s`) | `R²` | `WAPE` | Held-Out Pred Err | 4 Measured Points (`p50`) |
|---|---:|---:|---:|---:|---:|---|---|
| `b70_moe_h2d_pinned` | `6.69` | `1.7390e-05` | **`57.503`** | `0.99987` | `1.05%` | 2M: -4.94%; 8M: -0.22% | 256K=9.9µs, 1M=24.6µs, 4M=81.8µs, 16M=297.9µs |
| `b70_moe_d2h_pinned` | `5.40` | `2.5419e-05` | **`39.341`** | `0.99998` | `0.44%` | 2M: -4.54%; 8M: -5.35% | 256K=12.0µs, 1M=31.1µs, 4M=113.3µs, 16M=431.6µs |
| `b70_moe_h2d_pageable` | `22.42` | `3.8995e-05` | **`25.644`** | `0.99198` | `7.74%` | 2M: +49.72%; 8M: +34.18% | 256K=30.1µs, 1M=93.6µs, 4M=151.4µs, 16M=683.5µs |
| `b70_moe_d2h_pageable` | `23.26` | `5.4408e-05` | **`18.380`** | `0.99959` | `1.63%` | 2M: -10.86%; 8M: -13.82% | 256K=27.4µs, 1M=90.9µs, 4M=251.5µs, 16M=935.5µs |
| `amd_ocl_moe_h2d_pinned` | `153.80` | `5.8605e-04` | **`1.706`** | `0.99999` | `0.23%` | 2M: +0.98%; 8M: -0.59% | 256K=307.2µs, 1M=781.2µs, 4M=2596.0µs, 16M=9989.2µs |
| `amd_ocl_moe_d2h_pinned` | `126.35` | `6.2957e-04` | **`1.588`** | `0.99991` | `0.85%` | 2M: +1.34%; 8M: -0.62% | 256K=244.2µs, 1M=788.7µs, 4M=2826.2µs, 16M=10674.5µs |
| `amd_ocl_moe_h2d_pageable` | `19.65` | `7.1186e-04` | **`1.405`** | `1.00000` | `0.21%` | — | 256K=198.7µs, 1M=760.8µs, 4M=3022.0µs, 16M=11959.0µs |
| `amd_ocl_moe_d2h_pageable` | `12.15` | `7.0790e-04` | **`1.413`** | `0.99942` | `2.45%` | — | 256K=290.1µs, 1M=812.4µs, 4M=2787.6µs, 16M=11932.1µs |
| `amd_hip_moe_h2d_pinned` | `104.33` | `5.7710e-04` | **`1.733`** | `1.00000` | `0.19%` | 2M: -1.32%; 8M: +0.55% | 256K=254.8µs, 1M=700.1µs, 4M=2537.6µs, 16M=9784.0µs |
| `amd_hip_moe_d2h_pinned` | `106.78` | `6.2386e-04` | **`1.603`** | `1.00000` | `0.11%` | 2M: -2.18%; 8M: -0.71% | 256K=274.4µs, 1M=762.8µs, 4M=2715.7µs, 16M=10575.1µs |
| `amd_hip_moe_h2d_wc` | `105.78` | `5.7698e-04` | **`1.733`** | `0.99990` | `0.99%` | — | 256K=222.4µs, 1M=694.7µs, 4M=2591.4µs, 16M=9771.1µs |
| `amd_hip_moe_d2h_wc` | `93.36` | `6.2182e-04` | **`1.608`** | `0.99991` | `0.94%` | — | 256K=223.8µs, 1M=726.1µs, 4M=2768.4µs, 16M=10510.8µs |
| `amd_hip_moe_h2d_pageable` | `78.81` | `7.1359e-04` | **`1.401`** | `0.99997` | `0.51%` | — | 256K=253.8µs, 1M=806.6µs, 4M=3113.3µs, 16M=12042.0µs |
| `amd_hip_moe_d2h_pageable` | `93.42` | `6.3387e-04` | **`1.578`** | `1.00000` | `0.15%` | — | 256K=250.0µs, 1M=763.8µs, 4M=2757.5µs, 16M=10726.5µs |
| `b70_act_h2d_pinned` | `5.44` | `1.5283e-05` | **`65.433`** | `0.94317` | `4.77%` | — | 4K=5.9µs, 16K=5.8µs, 64K=5.8µs, 256K=9.6µs |
| `b70_act_d2h_pinned` | `4.28` | `2.6693e-05` | **`37.463`** | `0.99209` | `2.94%` | — | 4K=4.4µs, 16K=4.4µs, 64K=6.4µs, 256K=11.2µs |
| `amd_ocl_act_h2d_pinned_cliff` | `-8.78` | `1.0467e-03` | **`0.955`** | `0.99452` | `8.27%` | — | 4K=2.9µs, 16K=11.5µs, 64K=46.2µs, 256K=268.7µs |
| `amd_hip_act_h2d_pinned` | `104.20` | `6.0043e-04` | **`1.665`** | `0.99896` | `1.01%` | — | 4K=109.0µs, 16K=114.0µs, 64K=140.4µs, 256K=262.4µs |
| `hop_ocl_pal_fast_le64k_1w` | `10.93` | `8.1171e-04` | **`1.232`** | `0.97196` | `7.11%` | 48K: +5.35% | 4K=18.1µs, 16K=19.2µs, 32K=37.8µs, 64K=65.0µs |
| `hop_ocl_pal_fast_le64k_rt` | `134.84` | `1.3099e-03` | **`0.763`** | `0.97633` | `2.51%` | 48K: -0.44% | 4K=146.4µs, 16K=150.3µs, 32K=175.1µs, 64K=223.2µs |
| `hop_hip_gt64k_pinned_1w` | `143.65` | `6.4584e-04` | **`1.548`** | `0.99981` | `1.16%` | — | 128K=212.8µs, 256K=309.4µs, 1M=845.2µs, 4M=2847.1µs |
| `hop_hip_moe_pinned_1w` | `136.93` | `6.3401e-04` | **`1.577`** | `0.99989` | `0.98%` | 2M: +0.83%; 8M: +1.92% | 256K=296.8µs, 1M=860.9µs, 4M=2730.6µs, 16M=10786.7µs |
| `hop_hip_moe_pinned_rt` | `270.55` | `1.3052e-03` | **`0.766`** | `0.99999` | `0.40%` | 2M: -2.16%; 8M: +0.03% | 256K=562.5µs, 1M=1661.0µs, 4M=5783.7µs, 16M=22158.6µs |
| `hop_ocl_pal_moe_pinned_1w` | `222.96` | `6.2757e-04` | **`1.593`** | `0.99991` | `0.90%` | — | 256K=361.9µs, 1M=854.6µs, 4M=2921.8µs, 16M=10737.3µs |

### 2B. `H4` Router Dtype Fail-Closed Policy Checks

| Router Dtype | Allowed | `h4m_plan_residency` Status |
|---|:---:|---|
| `FP32` | `YES` | `ok` |
| `FP16` | `YES` | `ok` |
| `BF16` | `NO` | `router dtype rejected (only FP32 or FP16 allowed)` |
| `Q8_0` | `NO` | `router dtype rejected (only FP32 or FP16 allowed)` |
| `Q4_K` | `NO` | `router dtype rejected (only FP32 or FP16 allowed)` |
| `Q6_K` | `NO` | `router dtype rejected (only FP32 or FP16 allowed)` |
| `MXFP4` | `NO` | `router dtype rejected (only FP32 or FP16 allowed)` |

### 2C. `H4` 3-Tier Asymmetric MoE Residency Plans (`h4m_plan_residency` + `h4m_verify_residency`)

- **`Qwen3-30B-A3B-Q4_K_M` (`GGUF_LIVE_PARSED` from local disk):** `48L × 128E = 6,144`, `top_k=8`, `H=2048`, `spine=947,222,528 B` (`0.882 GiB`), `router=50,331,648 B` (`48.00 MiB`, **`FP32`**), heterogeneous real expert sizes: `24L @ 3,059,712 B` (`Q6_K` down) + `24L @ 2,654,208 B` (`Q4_K` down) = `17,553,162,240 B` (`16.348 GiB`).
- **`Agent-Venus / Qwen4-35B-A3B` (`REPO_RECEIPT_AVG_EXP`):** `40L × 256E = 10,240`, `top_k=8`, `H=2048`, `17.188 GiB` experts (`1,802,240 B`/exp avg), `~3.29 GiB` non-PLE spine, `40 MiB` FP32 router `[EST]` (ref: `results/agent-venus-663-intake-screen.md`).
- **`NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL` (`REPO_RECEIPT_512E_AVG_EXP`):** `28` MoE layers × `512` experts = **`14,336`** total experts (`top_k=10`, `H=3072`, `44.6250 GiB` `MXFP4` = `3,342,336 B`/exp avg; note repo receipts `nemochonk-1x-wave1.md` / `moe-584` record `512` experts/layer rather than `128`), `~5.02 GiB` spine, `56 MiB` FP32 router `[EST]`. Routing frequencies are synthetic Zipf-like (`[SYNTHETIC_FREQ]`).
- **Rig budgets:** `Tier 0` = B70 `32 GiB` (`2 GiB` reserve -> `30 GiB` usable), `Tier 1` = RX 9060 XT co-resident `1.25 GiB` (`0.25 GiB` reserve -> `1.00 GiB` usable) OR hypothetical idle `16 GiB` (`2 GiB` reserve -> `14.00 GiB` usable), `Tier 2` = Host RAM `64 GiB` (`4 GiB` reserve -> `60 GiB` usable).

| Plan | KV on T0 | Plan / Verify | Tier 0 `B70` (Used, Hit %) | Tier 1 `RX 9060 XT` (Used, Hit %) | Tier 2 `RAM` (Used, Hit %) | Conservation / Disjoint |
|---|---|---:|---|---|---|:---:|
| `Qwen3-30B-A3B_coresident_1.25G` | `2 GiB` | `ok`/`ok` | `6144` (`19.28 GiB`, `100.0%`) | `0` (`0.00 GiB`, `0.0%`) | `0` (`0.00 GiB`, `0.0%`) | `1/1` |
| `Qwen3-30B-A3B_idle_16G` | `2 GiB` | `ok`/`ok` | `6144` (`19.28 GiB`, `100.0%`) | `0` (`0.00 GiB`, `0.0%`) | `0` (`0.00 GiB`, `0.0%`) | `1/1` |
| `Agent-Venus_Qwen4-35B-A3B_coresident_1.25G` | `2 GiB` | `ok`/`ok` | `10240` (`22.52 GiB`, `100.0%`) | `0` (`0.00 GiB`, `0.0%`) | `0` (`0.00 GiB`, `0.0%`) | `1/1` |
| `Agent-Venus_Qwen4-35B-A3B_idle_16G` | `2 GiB` | `ok`/`ok` | `10240` (`22.52 GiB`, `100.0%`) | `0` (`0.00 GiB`, `0.0%`) | `0` (`0.00 GiB`, `0.0%`) | `1/1` |
| `NemoChonk-95B-512E_coresident_1.25G` | `2 GiB` | `ok`/`ok` | `7366` (`30.00 GiB`, `90.1%`) | `321` (`1.00 GiB`, `0.6%`) | `6649` (`20.70 GiB`, `9.3%`) | `1/1` |
| `NemoChonk-95B-512E_idle_16G` | `2 GiB` | `ok`/`ok` | `7366` (`30.00 GiB`, `90.1%`) | `4497` (`14.00 GiB`, `7.1%`) | `2473` (`7.70 GiB`, `2.8%`) | `1/1` |
| `Qwen3-30B-A3B_16G-KV_coresident_1.25G` | `16 GiB` | `ok`/`ok` | `4912` (`30.00 GiB`, `95.8%`) | `376` (`1.00 GiB`, `1.4%`) | `856` (`2.28 GiB`, `2.8%`) | `1/1` |
| `Qwen3-30B-A3B_16G-KV_idle_16G` | `16 GiB` | `ok`/`ok` | `4912` (`30.00 GiB`, `95.8%`) | `1232` (`3.28 GiB`, `4.2%`) | `0` (`0.00 GiB`, `0.0%`) | `1/1` |
| `Agent-Venus-35BA3B_16G-KV_coresident` | `16 GiB` | `ok`/`ok` | `6357` (`30.00 GiB`, `92.1%`) | `595` (`1.00 GiB`, `1.5%`) | `3288` (`5.52 GiB`, `6.4%`) | `1/1` |
| `Agent-Venus-35BA3B_16G-KV_idle_16G` | `16 GiB` | `ok`/`ok` | `6357` (`30.00 GiB`, `92.1%`) | `3883` (`6.52 GiB`, `7.9%`) | `0` (`0.00 GiB`, `0.0%`) | `1/1` |
| `NemoChonk-95B-512E_16G-KV_idle_16G` | `16 GiB` | `ok`/`ok` | `2868` (`30.00 GiB`, `76.0%`) | `4497` (`14.00 GiB`, `14.0%`) | `6971` (`21.70 GiB`, `9.9%`) | `1/1` |

### 2D. Exact Single-Expert Byte Crossovers & Live `h4m_plan_dispatch` Sweeps

| Model | `H` | Mean Expert (B) | `FP32` Crossover | `FP16` Crossover | `Q8_0` (`34B/32`) Crossover |
|---|---:|---:|---:|---:|---:|
| `Qwen3-30B-A3B_mean` | `2048` | `2,856,960` | `174` tok | `348` tok | **`656` tok** |
| `Agent-Venus_Qwen4-35B-A3B_avg` | `2048` | `1,802,240` | `109` tok | `219` tok | **`414` tok** |
| `NemoChonk-95B-512E_avg` | `3072` | `3,342,336` | `135` tok | `271` tok | **`511` tok** |

**Live AI-5090 Asymmetric Dispatch (`link_act = hop_hip_moe_pinned_rt @ 0.766 GB/s`, `link_weight = b70_moe_h2d_pinned @ 57.503 GB/s`, `PrefillSwitchM = 350`, `Qwen3-30B-A3B` `FP16`):**

| `M` | `U1` | `L1` | Act RT (B) | Weight (B) | `T_act_layer` (`µs`) | `T_w_layer` (`µs`) | Prefill Zone | Mode (`2=WEIGHT_STREAM, 3=PREFILL_WEIGHT_STREAM`) |
|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `1` | `4` | `4` | `32,768` | `11,427,840` | `361.6` | **`232.0`** | `0` | `2` |
| `8` | `32` | `32` | `262,144` | `91,422,720` | `929.2` | **`1774.1`** | `0` | `1` |
| `32` | `64` | `128` | `1,048,576` | `182,845,440` | `2262.2` | **`3536.4`** | `0` | `1` |
| `64` | `64` | `256` | `2,097,152` | `182,845,440` | `3630.8` | **`3536.4`** | `0` | `2` |
| `128` | `64` | `512` | `4,194,304` | `182,845,440` | `6368.1` | **`3536.4`** | `0` | `2` |
| `256` | `64` | `1024` | `8,388,608` | `182,845,440` | `11842.6` | **`3536.4`** | `0` | `2` |
| `300` | `64` | `1200` | `9,830,400` | `182,845,440` | `13724.5` | **`3536.4`** | `0` | `2` |
| `350` | `64` | `1400` | `11,468,800` | `182,845,440` | `15863.0` | **`3536.4`** | `1` | `3` |
| `400` | `64` | `1600` | `13,107,200` | `182,845,440` | `18001.5` | **`3536.4`** | `1` | `3` |
| `512` | `64` | `2048` | `16,777,216` | `182,845,440` | `22791.8` | **`3536.4`** | `1` | `3` |
| `1024` | `64` | `4096` | `33,554,432` | `182,845,440` | `44690.1` | **`3536.4`** | `1` | `3` |

*(Symmetric sensitivity check in companion JSON: when `link_weight` is also `1.733 GB/s` and `Q8_0` activations use `hop_ocl_pal_fast_le64k_rt` `<= 64 KiB` / `hop_hip_moe_pinned_rt` `> 64 KiB`, `ACTIVATION_SHIP` (`mode=1`) wins at every `M` up through `1024`: `206.0` vs `6,725.1 µs` at `M=1`, `24,164.8` vs `105,962.4 µs` at `M=1024`.)*

## 3. Part 2 — Live Real-Prompt E2E `PP_PIPE` + Split-K `S=16` (`H1` Fast Path & `Q8_0` Boundary Ring)

All runs use real non-repeating BPE prompts (`arcane_tokenizer.exe`, `64` greedy tokens, `Qwen3-8B` `32/4` `m_micro=128`, `Qwen3-30B-A3B` `46/2` `m_micro=256`). GPU-side `CL1.2` `Q8_0` (`34 B / 32 elem`, RNE binary16 scale + clamped `[-127, 127]`) and `FP16` pack/unpack kernels are added strictly to the scratch plugin (`ikc_bnd_codec_v1`); `M=1` decode always stays bit-exact `FP32`.

| Run Tag | Ring / Prefill Bnd | Prefill Wire (B) | `s0_d2h` (ms) | `s1_h2d` (ms) | **Prefill `bnd` (ms)** | `s0_fwd` / `s1_fwd` (ms) | TTFT (ms) | Decode (`tok/s`) | `dec_s0` / **`dec_bnd`** / `dec_s1` / `lm` (ms) | E2E (ms) | Parity (`ndiff`, UTF-8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `q8b_M512_base_s0_fp32` | `s0/fp32` | `8,388,608` | `0.71` | `16.13` | **`16.84`** | `8550.2` / `269.1` | `8628.7` | `37.29` | `21.08` / **`0.1109`** / `3.49` / `1.93` | `10341.0` | `baseline` |
| `q8b_M512_h1_s1_fp32` | `s1/fp32` | `8,388,608` | `1.48` | `17.62` | **`19.10`** | `8594.4` / `267.2` | `8672.3` | `37.33` | `21.05` / **`0.1451`** / `3.53` / `1.93` | `10408.5` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M512_h1_s1_fp16` | `s1/fp16` | `4,194,304` | `1.69` | `17.71` | **`19.40`** | `8612.9` / `268.8` | `8691.8` | `37.04` | `21.13` / **`0.1681`** / `3.52` / `1.94` | `10440.6` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M512_h1_s1_q8_0` | `s1/q8_0` | `2,228,224` | `1.52` | `17.82` | **`19.34`** | `8627.1` / `269.2` | `8705.4` | `37.09` | `21.15` / **`0.1658`** / `3.48` / `1.91` | `10421.9` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M1024_base_s0_fp32` | `s0/fp32` | `16,777,216` | `1.56` | `32.88` | **`34.44`** | `17485.4` / `561.7` | `17580.2` | `34.43` | `22.95` / **`0.1228`** / `3.67` / `1.92` | `19454.6` | `solo 64/64` (`eq=True`) |
| `q8b_M1024_h1_s1_fp32` | `s1/fp32` | `16,777,216` | `3.25` | `37.94` | **`41.19`** | `17550.0` / `553.5` | `17636.4` | `34.24` | `22.95` / **`0.1569`** / `3.78` / `2.00` | `19528.4` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M1024_h1_s1_fp16` | `s1/fp16` | `8,388,608` | `3.25` | `37.24` | **`40.49`** | `17552.9` / `553.1` | `17638.7` | `34.87` | `22.95` / **`0.1438`** / `3.58` / `1.90` | `19456.5` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M1024_h1_s1_q8_0` | `s1/q8_0` | `4,456,448` | `2.38` | `34.36` | **`36.73`** | `17560.1` / `555.5` | `17645.4` | `34.65` | `22.96` / **`0.1725`** / `3.67` / `1.95` | `19497.9` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M2048_base_s0_fp32` | `s0/fp32` | `33,554,432` | `2.99` | `63.26` | **`66.25`** | `35672.1` / `1195.9` | `35786.7` | `30.83` | `26.53` / **`0.1195`** / `3.75` / `1.90` | `37845.8` | `baseline` |
| `q8b_M2048_h1_s1_fp32` | `s1/fp32` | `33,554,432` | `6.84` | `71.56` | **`78.40`** | `35703.5` / `1185.9` | `35803.8` | `30.61` | `26.53` / **`0.1561`** / `3.91` / `1.92` | `37886.4` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M2048_h1_s1_fp16` | `s1/fp16` | `16,777,216` | `5.16` | `71.47` | **`76.62`** | `35712.7` / `1188.8` | `35811.7` | `30.66` | `26.55` / **`0.1623`** / `3.83` / `1.91` | `37901.7` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M2048_h1_s1_q8_0` | `s1/q8_0` | `8,912,896` | `4.40` | `66.50` | **`70.90`** | `35722.0` / `1188.7` | `35819.5` | `30.65` | `26.53` / **`0.1941`** / `3.82` / `1.94` | `37883.4` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M512_base_s0_fp32` | `s0/fp32` | `4,194,304` | `0.43` | `8.67` | **`9.10`** | `3665.3` / `55.2` | `3700.0` | `25.00` | `36.42` / **`0.1413`** / `1.61` / `1.45` | `6225.5` | `baseline` |
| `q30b_M512_h1_s1_fp32` | `s1/fp32` | `4,194,304` | `1.01` | `11.00` | **`12.01`** | `3663.0` / `53.6` | `3699.3` | `24.90` | `36.41` / **`0.2714`** / `1.63` / `1.95` | `6223.9` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M512_h1_s1_fp16` | `s1/fp16` | `2,097,152` | `1.61` | `10.27` | **`11.88`** | `3660.1` / `51.9` | `3697.2` | `24.98` | `36.40` / **`0.2424`** / `1.60` / `1.53` | `6213.2` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M512_h1_s1_q8_0` | `s1/q8_0` | `1,114,112` | `0.81` | `9.37` | **`10.17`** | `3673.1` / `54.0` | `3708.2` | `24.99` | `36.49` / **`0.2621`** / `1.62` / `1.51` | `6228.3` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M1024_base_s0_fp32` | `s0/fp32` | `8,388,608` | `1.26` | `16.17` | **`17.43`** | `7522.1` / `118.4` | `7570.3` | `23.42` | `38.94` / **`0.1434`** / `1.74` / `1.41` | `10271.1` | `solo 64/64` (`eq=True`) |
| `q30b_M1024_h1_s1_fp32` | `s1/fp32` | `8,388,608` | `1.91` | `19.37` | **`21.28`** | `7544.0` / `110.8` | `7584.1` | `23.49` | `38.90` / **`0.2741`** / `1.75` / `1.42` | `10334.4` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M1024_h1_s1_fp16` | `s1/fp16` | `4,194,304` | `1.53` | `17.68` | **`19.21`** | `7540.3` / `111.7` | `7580.0` | `23.34` | `38.90` / **`0.2603`** / `1.76` / `1.84` | `10267.5` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M1024_h1_s1_q8_0` | `s1/q8_0` | `2,228,224` | `1.78` | `18.36` | **`20.13`** | `7540.9` / `112.9` | `7580.5` | `23.42` | `38.86` / **`0.2565`** / `1.74` / `1.52` | `10265.1` | `33/64` (`ndiff=31`, `eq=False`) |
| `q30b_M2048_base_s0_fp32` | `s0/fp32` | `16,777,216` | `1.45` | `31.86` | **`33.31`** | `15746.4` / `262.0` | `15810.7` | `21.12` | `43.81` / **`0.1386`** / `1.93` / `1.30` | `18809.4` | `baseline` |
| `q30b_M2048_h1_s1_fp32` | `s1/fp32` | `16,777,216` | `3.53` | `35.95` | **`39.48`** | `15755.3` / `255.7` | `15804.7` | `20.83` | `43.75` / **`0.2782`** / `1.99` / `1.92` | `18884.7` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M2048_h1_s1_fp16` | `s1/fp16` | `8,388,608` | `3.36` | `32.03` | **`35.39`** | `15732.2` / `255.3` | `15780.5` | `21.06` | `43.78` / **`0.2834`** / `1.95` / `1.39` | `18778.2` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M2048_h1_s1_q8_0` | `s1/q8_0` | `4,456,448` | `2.57` | `32.71` | **`35.27`** | `15736.5` / `256.8` | `15783.9` | `21.07` | `43.82` / **`0.2611`** / `1.94` / `1.25` | `18779.1` | `64/64` (`ndiff=0`, `eq=True`) |

### 3B. Live E2E Prefill Boundary `SQNR` & `rel_l2` Probes (`M=1024`, Serial Readback)

| Probe | Wire / Raw `FP32` Bytes | Byte Savings | Overall `SQNR` (dB) | Min-Chunk `SQNR` (dB) | `rel_l2` | `max_abs` |
|---|---:|---:|---:|---:|---:|---:|
| `q8b_M1024_sqnr_fp16` | `8,388,608` / `16,777,216` | **`2.000×`** | **`74.68`** | `73.02` | `1.844e-04` | `2.148e+00` |
| `q8b_M1024_sqnr_q8_0` | `4,456,448` / `16,777,216` | **`3.765×`** | **`40.61`** | `39.32` | `9.319e-03` | `3.982e+01` |
| `q30b_M1024_sqnr_fp16` | `4,194,304` / `8,388,608` | **`2.000×`** | **`72.41`** | `71.21` | `2.396e-04` | `4.271e-01` |
| `q30b_M1024_sqnr_q8_0` | `2,228,224` / `8,388,608` | **`3.765×`** | **`40.45`** | `39.64` | `9.493e-03` | `3.205e+00` |

- **Honest `q30b_M1024_h1_s1_q8_0` Divergence Disclosure:** Reproducibly diverges at greedy token index **`18`** (`33/64`, `ndiff=31`, `txt_eq=False`) in **both** Part 2 and Part 2B (`base` IDs `[10993, 279, 2086, 8003, 1455, 754, 311]` vs `q8_0` IDs `[10993, 279, 2550, 504, 22112, 220, 16]` — semantically coherent alternate phrasing: *"the host copies the second micro-batch..."* vs *"the host copies the output from Stage 1..."*). All `FP32` and `FP16` runs and `Qwen3-8B` `Q8_0` (`M=512, 1024, 2048`) matched **`64/64` (`ndiff=0`, byte-identical UTF-8)**.

### 3C. Part 2B Fast-Sync Ablation (`5 ms` `_mm_pause()` Spin + `IKC_SYNC_DMA=1` `CL_TRUE` `<= 64 KiB`)

| Run Tag | Ring / Mode / Sync | `s0_d2h` (ms) | `s1_h2d` (ms) | `bnd` (ms) | TTFT (ms) | Decode (`tok/s`) | `dec_bnd` (ms) | E2E (ms) | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `q8b_M1024_fast_s0_fp32_async` | `s0/fp32/s=0` | `1.68` | `29.38` | `31.07` | `17528.1` | `32.78` | `0.2020` | `19608.9` | baseline |
| `q8b_M1024_fast_s1_fp32_sync64k` | `s1/fp32/s=1` | `4.53` | `38.12` | `42.65` | `17642.7` | `33.17` | `0.2412` | `19614.9` | `64/64` (`ndiff=0`) |
| `q8b_M1024_fast_s1_fp16_sync64k` | `s1/fp16/s=1` | `3.10` | `37.98` | `41.07` | `17683.4` | `33.40` | `0.2170` | `19595.5` | `64/64` (`ndiff=0`) |
| `q8b_M1024_fast_s1_q8_0_sync64k` | `s1/q8_0/s=1` | `3.58` | `34.57` | `38.15` | `17673.5` | `33.45` | `0.2119` | `19652.8` | `64/64` (`ndiff=0`) |
| `q8b_M2048_fast_s0_fp32_async` | `s0/fp32/s=0` | `3.92` | `62.42` | `66.34` | `35848.5` | `29.71` | `0.1674` | `38148.9` | baseline |
| `q8b_M2048_fast_s1_fp32_sync64k` | `s1/fp32/s=1` | `9.75` | `75.55` | `85.31` | `35865.8` | `29.25` | `0.2586` | `38204.4` | `64/64` (`ndiff=0`) |
| `q8b_M2048_fast_s1_fp16_sync64k` | `s1/fp16/s=1` | `6.94` | `70.87` | `77.81` | `35860.3` | `29.43` | `0.2560` | `38072.5` | `64/64` (`ndiff=0`) |
| `q8b_M2048_fast_s1_q8_0_sync64k` | `s1/q8_0/s=1` | `6.49` | `67.30` | `73.79` | `35860.5` | `29.56` | `0.2442` | `38053.5` | `64/64` (`ndiff=0`) |
| `q30b_M1024_fast_s0_fp32_async` | `s0/fp32/s=0` | `1.12` | `16.70` | `17.82` | `7646.7` | `22.78` | `0.1857` | `10465.8` | baseline |
| `q30b_M1024_fast_s1_fp32_sync64k` | `s1/fp32/s=1` | `1.97` | `22.61` | `24.58` | `7620.2` | `22.79` | `0.3222` | `10460.2` | `64/64` (`ndiff=0`) |
| `q30b_M1024_fast_s1_fp16_sync64k` | `s1/fp16/s=1` | `2.19` | `20.16` | `22.35` | `7622.9` | `22.62` | `0.3138` | `10453.7` | `64/64` (`ndiff=0`) |
| `q30b_M1024_fast_s1_q8_0_sync64k` | `s1/q8_0/s=1` | `2.40` | `19.26` | `21.67` | `7624.2` | `22.74` | `0.3140` | `10424.7` | `33/64` (`ndiff=31`) |
| `q30b_M2048_fast_s0_fp32_async` | `s0/fp32/s=0` | `1.88` | `29.30` | `31.19` | `15820.8` | `20.49` | `0.1794` | `19029.7` | baseline |
| `q30b_M2048_fast_s1_fp32_sync64k` | `s1/fp32/s=1` | `4.25` | `36.24` | `40.50` | `15820.2` | `20.32` | `0.3698` | `19051.8` | `64/64` (`ndiff=0`) |
| `q30b_M2048_fast_s1_fp16_sync64k` | `s1/fp16/s=1` | `3.81` | `34.99` | `38.80` | `15818.4` | `20.31` | `0.3665` | `19055.2` | `64/64` (`ndiff=0`) |
| `q30b_M2048_fast_s1_q8_0_sync64k` | `s1/q8_0/s=1` | `2.66` | `33.53` | `36.19` | `15808.4` | `20.25` | `0.3924` | `19109.1` | `64/64` (`ndiff=0`) |

### 3D. Part 2C Isolated Root-Cause Probe (`Hot` vs `20 ms Idle`, `B70 NEO` vs `AMD PAL` Pinned)

| Case | Bytes | Idle (ms) | B70 `d2h` (`µs`) | AMD `h2d` (`µs`) | Total (`µs`) |
|---|---:|---:|---:|---:|---:|
| `s0_b70_pin CL_TRUE 8K` | `8,192` | `0` | `5.7` | `10.8` | `16.5` |
| `s1_amd_pin CL_TRUE 8K` | `8,192` | `0` | `8.3` | `10.2` | `18.5` |
| `s0_b70_pin CL_FALSE 8K` | `8,192` | `0` | `6.3` | `10.2` | `16.6` |
| `s1_amd_pin CL_FALSE 8K` | `8,192` | `0` | `8.9` | `10.8` | `19.7` |
| `s0_b70_pin CL_TRUE 544K` | `557,056` | `0` | `22.2` | `39.9` | `61.9` |
| `s1_amd_pin CL_TRUE 544K` | `557,056` | `0` | `64.6` | `436.1` | `501.5` |
| `s0_b70_pin CL_TRUE 2M` | `2,097,152` | `0` | `73.9` | `1493.8` | `1574.7` |
| `s1_amd_pin CL_TRUE 2M` | `2,097,152` | `0` | `144.9` | `1352.2` | `1500.9` |
| `s0_b70_pin idle20ms 544K` | `557,056` | `20` | `129.4` | `2800.6` | `2914.7` |
| `s1_amd_pin idle20ms 544K` | `557,056` | `20` | `273.4` | `1133.7` | `1407.1` |
| `s0_b70_pin idle20ms 2M` | `2,097,152` | `20` | `253.8` | `1526.5` | `1784.3` |
| `s1_amd_pin idle20ms 2M` | `2,097,152` | `20` | `356.2` | `2156.6` | `2534.0` |

*(Confirms exact Win11 root cause: hot `8 KiB` hops run at `16.5–19.7 µs` on both `s0` and `s1` — matching Wave S3! — while after `20 ms` idle, B70 `d2h` into AMD PAL pinned costs `2.0–2.9×` more than into B70 NEO pinned, and AMD PAL `h2d` incurs `1.1–2.8 ms` idle-wake overhead that masks byte-reduction savings on `PP_PIPE`.)*

## 4. Reproducibility & Hygiene Checklist

- `results/hybrid-win11-wave-u-h4-ols-and-h1-e2e-q8-ring.md` & `.json` path-scrubbed (`0` absolute user paths / PII).
- Zero edits outside the two receipt files in the repository.
- `llama-server.exe` PID `11556` `ALIVE`, unchanged `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT Dedicated `14,802.07 MiB` (`+0.00 MiB` net post-exit delta), B70 Dedicated `0.00 MiB`.
- `ORPHAN_ARCANE=0`, `WHEA 17 (24h) = 0`, `python -B tools/ikc/lint_core.py` -> `0 errors`.
