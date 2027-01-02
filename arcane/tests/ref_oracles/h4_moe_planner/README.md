# H4 Reference Oracle — `AdaOffload` 3-Tier Asymmetric MoE Residency & Activation-Shipping Planner

> **Status:** Pure ISO C99 MIT-0 zero-heap, zero-libm reference oracle (`h4m_` / `H4M_` namespace) for **Backlog H4** (`BACKLOG_2027.md:115`, `research/kernel_and_hybrid_optimizations.md` §4.3).
> **Notice:** All model geometries, Zipf routing distributions, and latency/bandwidth curves below are synthetic **`[MODEL_ASSUMPTION]`** simulations — **NEVER cite these numbers as real silicon receipts!**

## Files & Exact Sizes

| File | Bytes | Lines | Role |
| :--- | ---: | ---: | :--- |
| `h4_moe_planner.h` | 14,838 | 343 | Public ISO C99 API, `h4m_` / `H4M_` enums, structs, policy constants |
| `h4_moe_planner.c` | 43,525 | 1,278 | Zero-heap, zero-libm planner, verifier, 4-pt centered OLS, dispatch cost model |
| `test_h4_moe_planner.c` | 46,361 | 1,031 | 6-suite / 293-assertion verification harness (synthetic rigs, OLS, crossover, negative/`0xA5` tests) |
| `README.md` | *(this file)* | — | Design notes, `nm -u` proof, `[MODEL_ASSUMPTION]` sim tables, integration checklist |

License: **`MIT-0`** (`SPDX-License-Identifier: MIT-0`). Distinct namespace `h4m_` / `H4M_` (zero collisions across `scratch/`).

---

## Architecture & Guarantees

1. **Disjoint 3-Tier Residency Planner (`h4m_plan_residency`)**
   - **Tier 0** (fast-BW GPU, e.g. `RTX 5090 32 GiB` / `TITAN RTX 24 GiB`): holds `dense_spine_bytes + router_bytes + hot_kv_bytes` + hottest `K_0` routed experts.
   - **Tier 1** (bulk-VRAM GPU, e.g. `32 GiB Arc Pro B70` @ `608 GB/s` — `6–10×` faster than DDR5): holds optional `tier1_kv_bytes` + exclusive next-hottest complement experts.
   - **Tier 2** (Host RAM / `O_DIRECT` NVMe): cold tail experts exceeding Tier 0 + Tier 1.
   - **Strict Route Flip guard:** `h4m_is_router_dtype_allowed()` accepts **ONLY `FP32` or `FP16`** routers (`H4M_ERR_ROUTER_DTYPE_REJECTED` on `Q4_K`, `Q8_0`, `Q4_0`, `Q6_K`, `MXFP4`, `NVFP4`, `MXFP8`, `FP8_E4M3FN`, `FP8_E4M3FNUZ`, `INT8`, `INT4`, `BF16`, `INVALID`, or out-of-range tags). Note `BF16` is also rejected because `TITAN RTX (sm_75)` lacks native BF16 Tensor Cores.
   - **Explicit dtype tag masks:** Optional `tier*_supported_dtypes_mask` guards prevent silently mixing `fp8_e4m3fn` vs `fp8_e4m3fnuz`, `mxfp4` vs `nvfp4`, or placing FP8 experts on `sm_75`.
   - **Deterministic zero-heap sorting:** Iterative bottom-up mergesort (`O(N log N)` worst-case, zero recursion, zero heap) orders experts by descending `freq`, tie-broken by ascending `(layer_id, expert_id)`, then packs strictly monotonic frequency prefixes (`freq(T0) >= freq(T1) >= freq(T2)`).
   - **Exact conservation & zero duplicates (`xe-serve` Union Law):** An internal audit verifies `tier0 + tier1 + tier2 == total_experts`, every `(layer_id, expert_id)` appears in exactly one tier, and all reserves/budgets are respected before a single byte is written to caller output buffers.
   - **Standalone verifier (`h4m_verify_residency`):** Lets any runtime audit externally generated placement tables against the same conservation, disjointness, dtype, and budget invariants.

2. **4-Point Centered OLS Latency Fitter (`h4m_ols_fit_4pt` / `h4m_ols_predict_us`)**
   - Fits `time_us = intercept_us + slope_us_per_byte * bytes` using overflow-safe means and centered two-pass sums (`s_xx`, `s_xy`, `s_yy`).
   - Reports SI effective bandwidth (`1 / (slope * 1000)` GB/s), `R²`, `WAPE %` (matching `AdaOffload`'s reported `1.99% WAPE` metric in `arXiv:2611.10219v1`), and `max_abs_err_us`.
   - Fail-closed guards: rejects `NULL`, `NaN`/`Inf` (via bit-level IEEE-754 `memcpy` inspection, zero libm), negative `bytes`/`time_us`, zero mean latency (`H4M_ERR_DEGENERATE_FIT`), identical or ill-conditioned `X` (`s_xx <= 1e-14 * x_max²`, `H4M_ERR_SINGULAR_X`), negative slope (`H4M_ERR_NEGATIVE_SLOPE`), invalid fit structs, and negative predictions (`H4M_ERR_NEGATIVE_PREDICTION`).

3. **Activation-Shipping vs Weight-Streaming & `M >= 300..400` Prefill Switchover (`h4m_plan_dispatch`)**
   - Computes exact round-trip `[n_e, H]` activation bytes (`2 * L_1 * row_bytes`) vs unique expert weight bytes (`U_1 * expert_weight_bytes`) and exact integer single-expert byte crossover token count `floor((expert_weight_bytes - 1) / (2 * row_bytes))`.
   - Evaluates the `AdaOffload` 3-branch overlapped layer cost equation:
     - Activation-shipping: `T_act_layer = max(T_0_local, t_act + T_1 + T_fetch, T_cpu)`
     - Weight-streaming (DMA overlaps local compute): `T_weight_layer = max(max(T_0_local, t_w_link + T_fetch) + T_0_extra, T_cpu)`
   - Optional `use_token_compute_fits = 1` adds 4-pt OLS per-token activation-byte compute fits (`L_1 * act_row_bytes`) to faithfully capture compute-bound `T(L, U)` prefill scaling.
   - Enforces configurable `prefill_switch_m` strictly inside `[300, 400]` (`H4M_ERR_INVALID_THRESHOLD` otherwise): below threshold favors activation shipping (unless weight streaming is strictly cheaper); at/above threshold (`prefill_zone_entered = 1`) switches to `H4M_DISPATCH_PREFILL_WEIGHT_STREAM` **when cheaper**, otherwise stays on `H4M_DISPATCH_ACTIVATION_SHIP`.

4. **Fail-Closed `0xA5` Sentinel Preservation**
   - Every public function validates arguments, capacities, alignment (8-byte scratch slab), arithmetic overflows (`uint64_t` and `size_t`), and internal audits before writing any output byte. Every negative test verifies `0xA5` byte-for-byte preservation.

---

## Build, Verification & Zero-Heap Proof

Command run inside `scratch/h4_asymmetric_moe_planner_ref/`:

```bash
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined \
    h4_moe_planner.c test_h4_moe_planner.c -o test_h4_moe_planner
./test_h4_moe_planner
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -c h4_moe_planner.c -o h4_moe_planner.o
nm -u h4_moe_planner.o
rm -f test_h4_moe_planner h4_moe_planner.o
```

Result:
- **6 / 6 tests passed, 0 failed, 293 assertions** (zero compiler warnings, zero ASan/UBSan findings).
- **`nm -u h4_moe_planner.o` output (zero heap, zero libm):**

```text
                 U memcpy
                 U memset
                 U __stack_chk_fail
```

*(Note: `test_h4_moe_planner.c` uses `malloc`/`free` strictly in the test harness for `5,120`–`6,144`-expert fixture arrays; `h4_moe_planner.c` itself has zero heap and zero `<stdlib.h>`/`<math.h>` includes.)*

---

## Synthetic `[MODEL_ASSUMPTION]` Simulation Results

> **Warning:** Every row below is a **synthetic model simulation** (`[MODEL_ASSUMPTION]`), **NOT** a live `gguf_dump` size check and **NOT** a real GPU silicon benchmark receipt.

### 1. 3-Tier Disjoint Residency (`2 GiB` reserve per GPU, `64 GiB` RAM Tier 2 w/ `4 GiB` reserve, Zipf-like synthetic freq)

| Synthetic Model (`[MODEL_ASSUMPTION]`) | Rig (`Tier 0 + Tier 1`) | Router | Tier 0 Experts (Used / Usable, Hit %) | Tier 1 `B70` Experts (Used / Usable, Hit %) | Tier 2 RAM Experts (Used, Hit %) | Scratch |
| :--- | :--- | :---: | :--- | :--- | :--- | ---: |
| `Mistral 5 Nano 95B`-like (`40L×128E=5,120`, `H=4096`, `MXFP4`, `9,728,000 B`/exp, `4G` spine, `4G` T0 KV, `1G` T1 KV) | `TITAN RTX 24G + B70 32G` | `FP16` (40 MiB) | `1,540` (`21.99 / 22.00 GiB`, `75.5%`) | `3,200` (`29.99 / 30.00 GiB`, `22.9%`) | `380` (`3.44 GiB`, `1.6%`) | `97,280 B` |
| `Mistral 5 Nano 95B`-like (same geometry) | `RTX 5090 32G + B70 32G` | `FP16` (40 MiB) | `2,423` (`29.99 / 30.00 GiB`, `84.7%`) | `2,697` (`25.43 / 30.00 GiB`, `15.3%`) | **`0`** (`0.00 GiB`, `0.0%`) | `97,280 B` |
| `Qwen3-30B-A3B`-like (`48L×128E=6,144`, `H=2048`, `Q4_K`, `1,730,304 B`/exp, `3.2G` spine, `12G` T0 KV, `2G` T1 KV) | `TITAN RTX 24G + B70 32G` | `FP32` (48 MiB) | `4,190` (`22.00 / 22.00 GiB`, `92.2%`) | `1,954` (`5.15 / 30.00 GiB`, `7.8%`) | **`0`** (`0.00 GiB`, `0.0%`) | `116,736 B` |
| `Qwen3-30B-A3B`-like (`20G` T0 KV, `+8 GiB` extra hot KV) | `RTX 5090 32G + B70 32G` | `FP32` (48 MiB) | `4,190` (`30.00 / 30.00 GiB`, `92.2%`) | `1,954` (`5.15 / 30.00 GiB`, `7.8%`) | **`0`** (`0.00 GiB`, `0.0%`) | `116,736 B` |

### 2. Noisy 4-Point OLS Recovery (`[MODEL_ASSUMPTION]`)

- Synthetic target: `15.0 us + bytes / 608,000` (`608 GB/s` nominal `B70` BW) with `±0.18..0.30 us` jitter across `{100 KB, 500 KB, 2 MB, 8 MB}`.
- Recovered: `intercept = 15.145 us`, `eff_bw = 623.31 GB/s`, `R² = 0.998434`, `WAPE = 0.891%` (matches textbook closed-form OLS to `< 1e-11` / `< 1e-16` slope).

### 3. Activation-Shipping vs Weight-Streaming Crossover Sweep (`[MODEL_ASSUMPTION]`)

Assumptions: `H = 4096` `BF16` (`8 KiB`/row), `E = 128`, `top_k = 8`, `expert_weight_bytes = 1,730,304 B` (`1.65 MiB` `Q4_K` block multiple; single-expert round-trip byte crossover at `105` tokens), `prefill_switch_m = 350`, `link_act = 15 us + 30 GB/s`, `link_weight = 20 us + 50 GB/s`, `T0_w = 2 us + 1,350 GB/s`, `T1_w = 5 us + 450 GB/s`, `T0_tok = 4.0e-5 us/B` (`25 GB/s`, `~0.33 us/tok`), `T1_tok = 1.6e-4 us/B` (`6.25 GB/s`, `~1.31 us/tok`), `T0_local = 45 + 0.15*M us`.

| `M` | `U_1` | `L_1` | Act Round-Trip | Weight Total | `T_act_layer` | `T_weight_layer` | Prefill Zone (`>=350`) | Selected Mode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `1` | `4` | `4` | `64.0 KiB` | `6.60 MiB` | **`45.1 us`** | `166.9 us` | `0` | `ACTIVATION_SHIP` |
| `8` | `32` | `32` | `512.0 KiB` | `52.80 MiB` | **`202.5 us`** | `1,180.9 us` | `0` | `ACTIVATION_SHIP` |
| `64` | `64` | `256` | `4,096.0 KiB` | `105.61 MiB` | **`741.4 us`** | `2,402.7 us` | `0` | `ACTIVATION_SHIP` |
| `299` | `64` | `1,196` | `19,136.0 KiB` | `105.61 MiB` | **`2,486.9 us`** | `2,710.7 us` | `0` | `ACTIVATION_SHIP` |
| `300` | `64` | `1,200` | `19,200.0 KiB` | `105.61 MiB` | **`2,494.3 us`** | `2,712.0 us` | `0` *(cost keeps act-ship at `switch_m=300` too)* | `ACTIVATION_SHIP` |
| `350` | `64` | `1,400` | `22,400.0 KiB` | `105.61 MiB` | `2,865.7 us` | **`2,777.6 us`** | `1` | `PREFILL_WEIGHT_STREAM` |
| `400` | `64` | `1,600` | `25,600.0 KiB` | `105.61 MiB` | `3,237.1 us` | **`2,843.1 us`** | `1` | `PREFILL_WEIGHT_STREAM` |
| `1024` | `64` | `4,096` | `65,536.0 KiB` | `105.61 MiB` | `7,871.8 us` | **`3,661.0 us`** | `1` | `PREFILL_WEIGHT_STREAM` |

---

## `[MODEL_ASSUMPTION]` Items Requiring Live Verification

1. `Mistral 5 Nano 95B` tensor geometry (`40L`, `128E`, `top_k=4`, `H=4096`, `9,728,000 B`/expert, `4 GiB` spine) — replace via live `gguf_dump` before presetting.
2. `Qwen3-30B-A3B` per-expert byte size (`1,730,304 B` = `1.65 MiB` used here to match §4.3's example; real `Q4_K_M` checkpoints may be `~2.6 MiB`/expert) — replace via live `gguf_dump`.
3. Link and compute 4-pt OLS curves (`30 GB/s` WC round-trip, `50 GB/s` PCIe H2D, `1,350`/`450 GB/s` effective BW, `4.0e-5`/`1.6e-4 us/B` prefill token slopes) — replace with measured 4-point microbench profiles per GPU pair and PCIe link width/gen.
4. Monotonic rank-prefix packing: strictly guarantees `freq(T0) >= freq(T1) >= freq(T2)` (optimal for uniform expert sizes); heterogeneous-size models could optionally investigate bin-packing only if waste exceeds 1–2 experts.
5. `M >= 300..400` prefill threshold bounds are taken from `AdaOffload` (`arXiv:2611.10219v1`) as cited in `research/kernel_and_hybrid_optimizations.md:263`; confirm exact crossover on real `B70` + `TITAN RTX` / `RTX 5090` silicon.
6. Synthetic Zipf-like routing frequency distribution (`1 / (rank + jitter)`) — replace with real logged EMA hit counters (e.g., 1-in-16 sampled steps) per workload (`code`, `chat`, `long-ctx`).

---

## Integration Checklist (`steve-b70s` + `AI-5090` + `TurinD8` post-reboot)

- [ ] **`steve-b70s` (L0 / SYCL MoE engine & WC transport)**
  - Wire `h4_moe_planner.{h,c}` into the hybrid MoE loader using caller-owned startup arena scratch (zero runtime heap).
  - Run `h4m_verify_residency()` on every dynamic promotion/demotion swap boundary before flipping expert residency tables.
  - Collect real 4-point OLS timings for `link_act_fit` (paired with `hybrid_wc_ring_ref` Tier-A WC ping-pong), `link_weight_fit` (`ord=1 COPY`), `tier1_exec_fit` (`B70`), and `tier1_tok_exec_fit` (prefill sweeps `M ∈ {1, 8, 64, 256, 300, 350, 400, 1024}`).
  - Enforce hard load-time assertion that router tensors are `FP32` or `FP16` (fail-closed on quantized routers) and pass explicit `tier*_supported_dtypes_mask` (`MXFP4` vs `NVFP4`, `E4M3FN` vs `E4M3FNUZ`).
- [ ] **`AI-5090` (Win11 build / hybrid plugin host / CI)**
  - Cross-build `h4_moe_planner.c` with MSVC `/W4 /WX` (C99/C11) and clang/gcc `-std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off`.
  - Add `test_h4_moe_planner.c` (and `nm -u` zero-heap gate on Linux) to Fast CPU CI.
  - Replace `[MODEL_ASSUMPTION]` table entries with real `gguf_dump` expert byte sizes for `Qwen3-30B-A3B` and `Mistral 5 Nano 95B`.
  - Profile real `RTX 5090 + B70` (or `RX 9060 XT + B70`) 4-pt OLS samples under WDDM `< 50 ms` spin cap and verify `WAPE ≤ 2%` against held-out `(L, U)` points.
- [ ] **`TurinD8` (Post-reboot `580.196.11` live `TITAN RTX sm_75 + B70 32G` qualification)**
  - *Guardrails: zero-compile on `TurinD8`, `MemAvailable >= 4.5 GiB`, never auto-reboot.*
  - Verify `TITAN RTX` `tier0_supported_dtypes_mask` excludes `FP8_E4M3FN`, `FP8_E4M3FNUZ`, and native `BF16` TC (with `BF16 → FP16` range-clamp guard `max|x| > 32768 → FP32`).
  - Run live AB/BA comparing `1× B70 + host RAM` vs `TITAN RTX 24G (Tier 0) + B70 32G (Tier 1) + RAM (Tier 2)` on `Mistral 5 Nano 95B`: verify `ndiff = 0`, `KL ≤ 2.0e-3`, `top1 ≥ 98.5%`, `0` GPU faults, `0` EPYC CTO resets, router `FP16`/`FP32` verified.
  - Record signed hardware receipts separately from this doc's `[MODEL_ASSUMPTION]` tables.
