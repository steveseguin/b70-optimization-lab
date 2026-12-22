# Wave-25V Report — Inkling-2-Mini Wide Non-Lossless Overhaul (`+19.52%` Live `s32`, **`909.2 tok/s`**, All 6 Target Buckets **`-46.5%`**) + DeepSeek-V4.1 `M=32` / Prefill V2 (`0-ULP`)

- **Date:** 2026-12-22
- **Base Commit:** `70e73c41db` (Wave-25U)
- **Tracked Source Files (Wave-25V):**
  - Track A (`inkling2_tu.o` ONLY): `arcane/include/kernels/quant/xe2_inkling_wide_fast.hpp` (new), `arcane/src/models/inkling2_wide.hpp`
  - Track B (`mla_moe_tu.o` ONLY): `arcane/src/models/deepseek41_unsloth_bal_m32.hpp`, `arcane/src/models/deepseek41_q8p_prefill_fast.hpp`, `arcane/src/models/deepseek41_graph.hpp`
- **Final Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `5e963b3c55696bf14935baa50abfe2425b588d7dceb5e6a60d22cf2a35c269dd`
  - Size: `217,645,600 B` (`208 MiB`, `+973,376 B` vs Wave-25U)
  - Incremental Builds: initial `6/8` TUs reused (`inkling2_tu.o` + `mla_moe_tu.o`), final `tb=0` polish `7/8` TUs reused (`inkling2_tu.o` only)
- **ELF `.ze_info` Spill Audit:** `images=61 raw_entries=8297 thread_buffer_kernels=33` (**+0** vs Wave-25U), **`W25V_KERNELS=25 W25V_BAD_SPILLS=0`** (all 25 new kernels verified `grf=128 spill=0 priv=0 scr=0 tb=0` — including `DenseK<..., false>`, which dropped from `328 B` → `136 B` → **`0 B`** `private_space` and eliminated 40 prologue `store.ugm` stores via branchless `uintptr_t` bitmasking!).
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`c0f25e44`): `0 P0 / 1 P1` (extreme synthetic FP16 overflow / `es::min/max` NaN swallow / `split2` inf-inf; safe on normal Inkling weights) `/ 2 P2` — applied direct `#include <stdexcept>` and `q.is_in_order()` checks in `launch_dense`, `launch_rows`, `launch_head`, `launch_control`.
  - Track B (`e2b19b7c`): **`CLEAN`** (`0 P0 / 0 P1 / 4 P2`) — applied `size_t` pitch cast in `deepseek41_q8p_prefill_fast.hpp:88`.
- **Hygiene & Safety:** `test_tu_decoupling.py` (`2/2 OK`), `arcane/scripts/lint-do-not-repeat.py` (`OK`), `bmg` & `lnl -DB70_XE_LPG` syntax PASS, `TOTAL_NEW_GPU_FAULTS=0`.

## 1. Track A — Inkling-2-Mini Wide Non-Lossless Overhaul (`Claude Opus 5.6 high`, **7-for-7**, Card 4)

Hit its 20m timebox (`TRACK_A_RC=124`) after finishing **all 4 families** (`xe2_inkling_wide_fast.hpp`, `0 B` extra persistent VRAM, `!nvfp4_dpas_on` Lossless untouched). Opt-out toggles (all default `1` under `nvfp4_dpas_on`): `B70_INK_WIDE_FAST_PROJ`, `B70_INK_WIDE_FAST_HEAD`, `B70_INK_WIDE_FAST_TAIL`, `B70_INK_WIDE_FAST_CTL`.

### 1.1 Standalone Card-4 Benchmarks (NEO 26.44 & System L0, `BAD=0` everywhere)
- **V1 `dense` / `attn_output` / `scalar attn_q`:**
  - `dense L5 full M=32`: `88.96 → 65.23 µs` (**`1.356×`**, `cos >= 0.999999944`)
  - `dense L20 M=32`: `90.19 → 65.78 µs` (**`1.367×`**)
  - `dense L23 full M=32`: `98.27 → 68.63 µs` (**`1.436×`**)
  - `attn_output` + fused wide conv/res (`M=32`): `27.15 → 20.83 µs` (**`1.303×`**, `WO SPT1 V2` **`1.330×`**, `cos=0.999999961`, `states cos=1.000000000`)
  - `scalar attn_q` (`Q5_K`): `M=16` `108.38 → 56.54 µs` (**`1.916×`** NEO / `1.892×` sys), `M=32` `181.75 → 58.63 µs` (**`3.100×`** NEO / `3.085×` sys, `cos=0.999999957`)
- **V2 `output head` (`Q6_K [2304, 201024]`, ~379 MiB):**
  - NEO 26.44: `M=16` `2,260.16 → 902.20 µs` (**`2.491×`**), `M=24` `3,394.92 → 1,028.81 µs` (**`3.291×`**), `M=32` `3,516.04 → 1,063.56 µs` (**`3.300×`**, `cos=0.999999941`, **`top1 32/32`**)
  - System L0: `M=16` **`2.431×`**, `M=24` **`3.266×`**, `M=32` **`3.281×`**
- **V3 `tail experts` (`blk.20..23`, `Q5_K`/`Q4_K`/`Q5_0`/`IQ4_XS`/`IQ4_NL`, `cos >= 0.999999824`):**
  - `L20` NEO: `pool128` **`1.160× / 1.189×`**, `pool40` **`1.256× / 1.395×`** (`M=16/32`)
  - `L22` NEO: `pool128` **`1.185× / 1.223×`**, `pool40` **`1.287× / 1.475×`**
  - `L23` NEO: `pool128` **`1.244× / 1.270×`**, `pool40` **`1.346× / 1.502×`**
  - System L0 (ran concurrently with `b1` NEO): `BAD=0`, `1.109–1.423×`
- **V4 `feedback control` & `router` (`cos=1.000000000`):**
  - `control nm3`: `M=16` `30.34 → 18.92 µs` (**`1.605×`** NEO / `1.665×` sys), `M=32` `52.28 → 18.25 µs` (**`2.859×`** NEO / `2.883×` sys)
  - `control nm1`: `M=16` `12.81 → 11.12 µs` (**`1.154×`** NEO / `1.127×` sys), `M=32` `19.54 → 11.42 µs` (**`1.711×`** NEO / `1.736×` sys)
  - `router`: `M=16` `8.47 → 4.75 µs` (**`1.785×`** NEO / `1.741×` sys), `M=32` `9.93 → 4.71 µs` (**`2.109×`** NEO / `2.048×` sys, **`ordered top8 32/32`**)

### 1.2 Live Card-0 Verification (NEO 26.44, Unprofiled ABBA Honesty Gates)
- **Lossless `0-ULP`:** `INK_W25V_LL_S16_0ULP_PASS=1` (`ctx=16384`, `restored=1600 next=296 gen32_match=32/32`), `INK_W25V_LL_S32_0ULP_PASS=1` (`ctx=8192`, `restored=1600 next=296 gen32_match=32/32`).
- **`s16` Balanced `q8_0` (`pos=2048`):** `27.250 / 25.280 / 25.290 / 27.430 ms` → `27.340 → 25.285 ms` (`585.2 → 632.8 tok/s`, **`1.0813×` / `+8.13%`**, **`256/256` = `100.0%` token match vs W25U**).
- **`s32` Balanced `q8_0` (`pos=2048`):** `42.070 / 35.190 / 35.200 / 42.060 ms` → **`42.065 → 35.195 ms` (`760.7 → 909.2 tok/s`, `1.1952×` / `+19.52%`, `-6.87 ms/step`!)**, **`492/512` = `96.1%` token match vs W25U**.

### 1.3 Live `B70_PROF:inkling-wide` `s32` Balanced Breakdown (vs Wave-25S)

| Bucket (`s32` Balanced `q8_0`, 1× B70) | W25S (ms/step) | **W25V (ms/step)** | Delta | Speedup |
|---|---:|---:|---:|---:|
| **`wall`** (`891.0` vs `901.0` lnch/step) | `39.454` | **`33.063`** | **`-6.391 ms`** | **`1.193×`** |
| `dense projection` | `3.988` | **`2.136`** | `-1.852 ms` | **`1.867×`** |
| `output head` | `2.881` | **`1.114`** | `-1.767 ms` | **`2.586×`** |
| `tail experts` | `2.906` | **`1.792`** | `-1.114 ms` | **`1.622×`** |
| `feedback control` | `1.764` | **`0.925`** | `-0.839 ms` | **`1.907×`** |
| `attention output projection` | `1.664` | **`1.107`** | `-0.557 ms` | **`1.503×`** |
| `router projection` | `0.501` | **`0.252`** | `-0.249 ms` | **`1.988×`** |
| **Combined 6 target buckets** | **`13.704`** | **`7.326`** | **`-6.378 ms` (`-46.5%`)** | **`1.871×`** |
| Remaining: `nvfp4 experts` (`42.0%`), `attention` (`32.3%`) | `24.400` | `24.577` | — | — |

### 1.4 Multi-Card HTTP Serving Receipt (`4×1` Clean, `6×1` Host-RAM Note)
- **Clean `4×1` (`0;1;2;3`, `slots=32`, `mode=balanced`, `kv=q8_0`, `B70_HOST_CACHE_MB=256`, `err=0`, `faults=0`, `EARLYOOM_4X1_CLEAN=1`, Peak VRAM `29.394 GiB`):**
  - `independent` (`2,233` tok, `C=64`, `64/64`): **`510.8 tok/s`** (`1,064.9` steady, `6,176.2` PF), **`ITL p50/p95 = 35.8 / 38.3 ms`** (vs W25S `38.1 / 40.8 ms`)
  - `shared_prefix` (`2,267` tok, `C=64`, `64/64`, `hit=77.6%`): **`925.9 tok/s`** (`1,159.8` steady, `15,433.2` PF), **`ITL p50/p95 = 33.7 / 37.0 ms`** (vs W25S `36.9 / 39.2 ms`)
- *Host-RAM note:* `6×1` `s32` attempts hit `earlyoom` SIGTERM on `universal_server.py` (`0` GPU faults, `0` engine bugs) solely because the host's Antigravity `language_server` (PID `753621`) is holding **`5.99 GiB` (`37.6%`)** of the `15.5 GiB` host RAM while idle (`8.0 GiB` idle headroom vs `~6.9 GiB` for 6× Inkling replicas). `s16 8K` `6×1` completed `48/48` (`err=0, faults=0`, `313.0 tok/s`, `hit=32.5%`, `ITL p50=28.0 ms, p95=184.3 ms` under swap pressure).

## 2. Track B — DeepSeek-V4.1 `M=32` / Prefill V2 (`Codex Astra 6.3 high`, Card 5)

Retained 3 bitwise-exact `0-ULP` optimizations behind **`B70_DSV41_M32_V2`** (default `1`; `0` restores original dispatch): paired 32-col `Q8_0_P` dual QKV (`EsimdQ8PDualQkvM32Nt2Kernel`, `M=17..32`), reusable 2D `X` descriptors for grouped `wo_a` (`EsimdQ8PFp16GroupedWoAV2Kernel`) and `wq_b + RoPE` (`EsimdQ8PFp16WqbRopeKernel<4, true>`) at `M=17..32` or `M >= 64` (`M=33..63` flat, kept original).

- **Standalone Card-5 ABBA (`0-ULP`, `grf=128`, `0 B` spill/private/scratch):**
  - Dual QKV FP16 `M=32`: **`1.238×` NEO / `1.201×` sys** (FP32 `1.253× / 1.239×`)
  - Grouped `wo_a`: `M=32` **`1.169×` NEO / `1.190×` sys**, `M=512` **`1.148×` / `1.145×`**
  - `wq_b + RoPE`: `M=32` **`1.020×` NEO / `1.017×` sys**, `M=512` **`1.105×` / `1.106×`**
- **Clean NO-GOs (logged in `DO-NOT-REPEAT.md`):**
  - **ALL `.st.uc` weight-load arms across dense AND all 4 MoE formats** (regression everywhere on cold DRAM: `Q8_0_P` `0.15–0.25×`, `Q6_K` `0.46–0.76×`, `IQ2_XXS` `0.43–0.51×`, `IQ1_M` `0.83–0.89×`, `IQ1_S` `0.38–0.47×`, `IQ2_XS` `0.40–0.51×`).
  - `shexp` dual-DPAS X-dedup fusion & `dpmsg` (`0.90–0.99×`), `wo_b`/`down` `nt2` (`0.73–0.91×`), `mt2` / `pack` (`0.67–1.09×`).
- **Live `6× B70 EP=6` (`UD-IQ2_XXS` + `engram-MXFP8`, NEO 26.44):**
  - **Lossless `0-ULP`:** `DSV41_W25V_S32_LOSSLESS_0ULP_PASS=1`.
  - **Unprofiled ABBA (`W25U → W25V → W25V → W25U`, `EXACT_DEC=True`, `EXACT_PF=True`):**
    - `W32`: `70.55 / 70.28 / 70.80 / 70.49 ms` → `70.52 → 70.54 ms` (`453.8 → 453.7 tok/s`, **`0.9997×`**, flat within `0.02 ms` noise).
    - `WC512` (`4×2048`): `1,304.6 / 1,302.3 / 1,308.0 / 1,305.2` → `1,304.9 → 1,305.1 tok/s` (**`1.0001×`**, flat within `0.2 tok/s` noise).
  - **`BLOCK_PROFILE=1` vs Wave-25P (`WC512` `8,192` tok):** `qkv_proj_s` `0.6325 → 0.6171 s` (**`-15.4 ms`, `-2.4%`**), `wo_ab_s` `0.8661 → 0.8468 s` (**`-19.3 ms`, `-2.2%`**); `W32` `wo_ab_s` `1.0010 → 0.9900 s` (**`-11.0 ms`, `-1.1%`**). End-to-end gain is bounded because `ep_moe_s` + host dispatch dominate `6× EP6` wall (`2.33–3.01 s`).

## 3. Next Wave — Wave-25W
Implement **Phase 3 7-pack `dlopen()` `.so` architecture** per `/tmp/w25u_trackB_summary.md` (`libarcane_{mla_moe,qwen4,qwen35,muse,other_models,lfm3,inkling2}.so` + `B70_STATIC_PACKS=1` fallback) — cuts incremental relink from ~9 min to seconds and reduces per-process fat-binary overhead across multi-replica `6×1` serving on 15 GiB hosts!
