# Stage 1 Audit & Policy: Shape-Selective Direct 16-Bit KV DPAS Decode at Deep Context (`#580`)

- **Date:** 2026-12-30
- **Issue:** `#580` — Audit Arcane's existing GQA decode shapes (`Qwen3.8-27B`, `Qwen3.5-9B`, `Muse 1.5`, `Gemma-4`) against upstream MIT `llama.cpp #32486` (`+9.1% @ 131K` on Arc Pro B70) and Dec 28 MIT `llama.cpp #36121` (`7898305d...`, `D128` indexed/padded K/V rows with aggregate-active-query-head crossover), and deliver a strictly default-OFF shape-selector policy header + CPU test (`../arcane/include/runtime/f16_kv_dpas_decode_policy.hpp`, `../arcane/tests/test_f16_kv_dpas_decode_policy_580_cpu.cpp`) without touching `xe2_gqa_splitk.hpp`.
- **Verdict:** **`STAGE 1 GO` (SHAPE-SELECTIVE, DEFAULT-OFF)** — High deep-context payoff (`≥ 4K–32K` global layers) for `G × M ≥ 6` (`75%–100%` Xe2 8-row XMX utilization: Muse global `HD=128`, Qwen3.8-27B `24/4` & TP2 `12/2`, and speculative verify `M=2..8`); strict rejection on short/SWA layers, `HD=512` (Gemma-4 global GRF-128 spill risk), low-`G` `M=1`, non-FP16 KV, and 1-plane Lossless.

---

## 1. Upstream MIT Evidence & Xe2 XMX DPAS Physics

- **`llama.cpp #32486` (MIT, Arc Pro B70):** Demonstrated **`+9.1%` decode speedup at `131K` context** using direct 16-bit KV DPAS decode on `BMG-G31` without quantizing KV down to Q8/INT4.
- **`llama.cpp #36121` (`7898305d...`, Dec 28, MIT):** Extended direct 16-bit KV DPAS for `D128` (`head_dim = 128`) with indexed/padded K/V rows and showed the critical **aggregate-active-query-head crossover**: because each Xe2 `dpas.8x8` tile executes **`8` query rows simultaneously** (`M_tile = 8`), padding waste is `1 - Q_eff / (8 · ceil(Q_eff / 8))` where **`Q_eff = (n_heads / n_kv_heads) · M`**.
- **Existing Arcane SIMT Baseline (`../arcane/include/kernels/attention/xe2_gqa_splitk.hpp`, read-only audit):**
  - `GqaSplitKPartKernel` (`SG=16`, `NSG=8`, `kGqaSplitkMaxSplits=32`, `HD ∈ {128, 256, 512}`) keeps split boundaries a pure function of `row_len` for 0-ULP `M`-invariance across `M=1..8`.
  - At short context (`< 4K`) or SWA windows (`≤ 2048`), SIMT split-K is already launch/latency-bound with exact FP32 accumulation; at deep global context (`32K–256K`), FP16 KV decode becomes arithmetic + cache-reuse sensitive when `Q_eff ≥ 6`.

---

## 2. Arcane Model Shape Utilization & Crossover Matrix

Using `select_direct_f16_kv_dpas(...)` (`../arcane/include/runtime/f16_kv_dpas_decode_policy.hpp`):

| Model / Layer | Per-Rank `(Q / KV)` | GQA Ratio `G` | `HD` | `M` | `Q_eff = G·M` | DPAS Tiles (`ceil(Q_eff/8)`) | XMX Row Utilization | Padding Waste | Policy Decision (`enabled=1`, Balanced/Speed, FP16 KV) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Muse 1.5 global (`16/2`)** | `16 / 2` | `8` | `128` | `1` | `8` | `1` | **`100.0%`** | **`0.0%`** | **ADMIT (`kv_len ≥ 4K`, native `HD=128`)** — ideal target! |
| **Muse 1.5 SWA (`W=2048`)** | `16 / 2` | `8` | `128` | `1` | `8` | `1` | `100.0%` | `0.0%` | **REJECT** (`effective_kv_len ≤ 2048 < 4K` crossover) |
| **Muse / G=4 (`16/4`)** | `16 / 4` | `4` | `128` | `1` | `4` | `1` | `50.0%` | `50.0%` | **ADMIT ONLY at `kv_len ≥ 32K`** (else `M ≥ 2` → `Q_eff=8`, `100%`) |
| **Qwen3.8-27B (`TP1 24/4`)** | `24 / 4` | `6` | `256` | `1` | `6` | `1` | **`75.0%`** | `25.0%` | **ADMIT (`kv_len ≥ 8K`, `allow_hd256_tiled=1`)** |
| **Qwen3.8-27B (`TP2 12/2`)** | `12 / 2` | `6` | `256` | `1` | `6` | `1` | **`75.0%`** | `25.0%` | **ADMIT (`kv_len ≥ 8K`, `allow_hd256_tiled=1`)** — same `G=6`! |
| **Qwen3.8-27B (`M=4` verify)** | `24 / 4` | `6` | `256` | `4` | `24` | `3` | **`100.0%`** | **`0.0%`** | **ADMIT (`kv_len ≥ 8K`, `0%` waste!)** |
| **Qwen3.5-9B (`16/4`)** | `16 / 4` | `4` | `256` | `1` | `4` | `1` | `50.0%` | `50.0%` | **ADMIT ONLY at `kv_len ≥ 32K` (`allow_hd256_tiled=1`)** (`M=2` → `100%`) |
| **Gemma-4 local (`8/4`)** | `8 / 4` | `2` | `256` | `1` | `2` | `1` | `25.0%` | `75.0%` | **REJECT** (`Q_eff=2 < 4` & `75%` waste); **ADMIT only at `M ≥ 4` (`100%`)** |
| **Gemma-4 global (`HD=512`)** | `16 / 2` | `8` | `512` | `1..8` | `8..64` | `1..8` | `100.0%` | `0.0%` | **REJECT (`UnsupportedHeadDim`)** — GRF-128 register spill risk! |

---

## 3. Strict Lossless & 16-Bit KV Invariance Gate

1. **No Quantized-KV Substitution:** `select_direct_f16_kv_dpas` rejects `KvDtype::Q8_0` and `KvDtype::Fp4` fail-closed (`NonFp16KvForbidden`). Direct 16-bit KV DPAS strictly serves the `--kv f16` lane.
2. **Lossless Lane Protection:** Single-plane FP16 DPAS truncates FP32 `Q` to FP16 and reassociates accumulations relative to SIMT `GqaSplitKPartKernel`. Therefore `QualityLane::Lossless` is **rejected fail-closed (`LosslessExactGuard`)** unless an explicit 2-plane exact-Q split contract (`allow_lossless_2plane = true`) is built and bit-verified!
3. **Default-OFF:** `B70_F16_KV_DPAS_DECODE` defaults strictly to `0` (`DisabledByPolicy`).

---

## 4. Stage 1 Verdict & Stage 2 Handoff

- **Verdict:** **`STAGE 1 GO`** — Start Stage 2 on **`HD=128` (`Muse` global layers & `Flint 1.1` `32/4` `G=8` `HD=128`!)** where `Q_eff = 8` achieves `100%` Xe2 XMX tile utilization with `0%` padding waste and fits `grf_size<128>` with 0 spills, then extend to `2×128`-tiled `HD=256` for `Qwen3.8-27B` (`G=6`, `75%` at `M=1` / `100%` at `M=4`) after `steve-b70s` finishes its active `xe2_gqa_splitk.hpp` wave.
