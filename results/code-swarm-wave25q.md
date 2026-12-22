# Wave-25Q Report — `steveseguin/b70-soft-mxfp4` Priorities 3 & 4 (Zero-Repack `MXFP4` + Raw-Syscall `io_uring` `O_DIRECT` `engram-MXFP8`)

- **Date:** 2026-12-21
- **Base Commit:** `55d3a3b3e4` (Wave-25P)
- **Tracked Files:** `arcane/include/kernels/moe/xe2_dsv41_mxfp4_moe.hpp` (`321` diff lines, Track A), `arcane/src/models/deepseek41_engram.hpp` (`+300/-39`, Track B), `arcane/tests/test_w25q_engram_uring_cpu.cpp` (`245` lines, Track B).
- **Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):** SHA-256 `246f856e01f768b95d55b3f631f1d2b877278191d751fda3a1f8e4240f58fb23` (`215,559,624 B`, `206 MiB`, `-319,512 B` vs Wave-25P).
- **Incremental Build:** **7/8 TUs reused** — ONLY `mla_moe_tu.o` recompiled.
- **ELF `.ze_info` Spill Audit:** `images=61 raw_entries=8238 thread_buffer_kernels=33` (`0` new spills/scratch vs Wave-25P). All 14 `Mxfp4Moe` kernels verified `GRF=128`, `0 B` spill (SLM `2048 B` for `Down=true`, `0 B` for `Down=false`).
- **Independent Read-Only Audits (Carbon Pro):** Track B (`265e22ce`) **`CLEAN`** (`0 P0 / 0 P1 / 6 P2`); Track A (`cd68ef96`) **`CLEAN`** on code/UB/accuracy/spill (`0 P0 / 0 code P1`; sole P1 GPU gate closed by `test_dsv41_w22w_stage3_formats_gpu.py --gpu` on Card 4: `W22W_GPU_PASS`, `TOTAL_NEW_GPU_FAULTS=0`).
- **Host & GPU Gates:** `test_w25q_engram_uring_cpu.cpp` (plain + `-DW25Q_INJECT -Wl,--wrap=syscall -no-pie` ASan/UBSan PASS), `W20X` (`1,418,497` checks), `W22C` (`935,232`), `W24F` (`63,648`), `W22W_GPU_PASS` (`161,545` checks, `MOE_PASS exact_rows=3708`, `SOURCE_CONTRACT_OK`, `TU_SYNTAX_OK mla_moe_tu.cpp BMG-G31`), `w23f_{sys,neo}` (`60` comparisons / `2,246,656` values `max_ulp=0`), `w22t_{sys,neo}` (`22` comparisons `min_cosine=0.999997477`, `E8M0_PASS values=256 memcmp=0`).
- **Safety:** `TOTAL_NEW_GPU_FAULTS=0`, `0` errors, `0` `earlyoom` kills.
- **Reference Provenance:** Read-only inspection of `steveseguin/b70-soft-mxfp4` (`63b3d0be`) via `gh api` (never cloned or modified).

## 1. Headline Verdict

| Lever | Scope | Verdict | Result |
|---|---|---|---|
| Zero-repack `MXFP4` 4-op FP16 subnormal `E2M1` unpack | `xe2_dsv41_mxfp4_moe.hpp` (`LosslessKernel` & `Mxfp4MoeInlineDecKernel` untouched) | **GO** | `gateup` **`1.74–4.32×`**, `down` **`1.86–3.97×`** on Card 4; fixed **`112,555` down + `2` gateup `edge` `nonfinite` → `0`**. |
| Raw-syscall `io_uring` `O_DIRECT` `engram-MXFP8` reader | `deepseek41_engram.hpp` (`B70_DSV41_ENGRAM_URING_DIRECT`, default `1` on Linux, `<= 2 MiB` bounce cap) | **GO** | Cold `189 GiB` ABBA **`1.48–1.65×`** (8/8 blocks won at every M); **`0 / 1,055,693`** `mincore` page-cache insertions; live `WC512` **`+4.2%`** (`1,141.2 → 1,188.6 tok/s`, wait max **`297.90 → 24.70 ms`**). |
| 3-class SLRU expert eviction policy | `dsv41_expert_tier.hpp` (offline replay, untouched) | **NO-GO** | Only `+0.17%` (`iq2_4`), `+0.21%` (`q3_4`), `+0.76%` (`iq2_2`) fewer misses vs `DecayedLfuTracker`; `-9.14%` on bursty synthetic. |
| Tier-2 `io_uring` whole-matrix / 1 MiB read ring | `dsv41_expert_tier.hpp` (cold NVMe ABBA, untouched) | **NO-GO** | `1.0094×` whole (`29/54` blocks), `1.0006×` (`batch=8`) / `0.9948×` (`batch=16`) 1 MiB vs production `O_DIRECT` `pread` pool. |
| 16-ch striped `MXFP4` (`s5`, load-time/ingest repack) | Standalone probe (`abba_3b_neo.log`) | **Wave-25R LEAD** | Beats Tier 3A `repo` by another **`1.22–1.53×`** at `M >= 6`; had `ACC_FAIL fails=1` on synthetic `edge2` (`nonfinite=6686`) — handle edge scale when wiring in Wave-25R. |

## 2. Track A: Zero-Repack `MXFP4` MoE (`xe2_dsv41_mxfp4_moe.hpp`, Claude Opus 5.6 `high`, Card 4)

- **Opus 5.6 Trial Evaluation (2-for-2):** Strong engineering, zero refusal/nerfing; proved Xe2 FP16 `xmx::dpas<8, RC, float>` preserves `0.5 * 2^-14` (`0x0200`) subnormals on Card 4 and caught baseline `edge` nonfinite bug (`112,555` down + `2` gateup `nonfinite → 0`). *(Hit `timeout 1500` right before writing prose summary; all code & logs complete.)*
- **NEO 26.44 Cold ABBA (`abba_final_neo.log`, raw `17 B/block` GGML MXFP4, zero repack):**
  - `gateup`: `M=1` `uploaded` `250.29 → 73.92 µs` (**`3.385×`**), `inline` `247.15 → 57.20 µs` (**`4.321×`**); `M=6` `uploaded` `398.05 → 166.11 µs` (**`2.396×`**), `inline` `391.79 → 152.58 µs` (**`2.567×`**); `M=32` `1491.21 → 860.25 µs` (**`1.743×`**); `M=512` `5493.87 → 3064.95 µs` (**`1.796×`**).
  - `down`: `M=1` `uploaded` `85.49 → 25.85 µs` (**`3.307×`**), `inline` `86.33 → 21.76 µs` (**`3.966×`**); `M=6` `uploaded` `160.58 → 82.55 µs` (**`1.945×`**), `inline` `161.44 → 87.16 µs` (**`1.858×`**); `M=32` `753.26 → 366.48 µs` (**`2.056×`**); `M=512` `2536.30 → 1027.81 µs` (**`2.465×`**).
- **Accuracy (`acc_final_neo.log`):** `gateup vs_fp64 rel_l2` `1.021e-6 → 6.511e-7`; `down vs_fp64 rel_l2` `2.235e-7 → 1.576e-7`; `M1==M32==M512`, `inline==uploaded:1`; `edge` `nonfinite` **`2 → 0` (gateup)** and **`112,555 → 0` (down)**.
- **Wave-25R Lead (`s5` 16-ch striped vs Tier 3A `repo`, `abba_3b_neo.log`):** `gateup M=32` `854.41 → 557.58 µs` (**`1.533×`**), `M=512` `3016.82 → 2065.97 µs` (**`1.461×`**), `M=6 uploaded` **`1.057×`**; `down M=6 uploaded/inline` **`1.222× / 1.304×`**, `M=32` **`1.233×`**, `M=512` **`1.237×`** (`M=1` slower at `0.453–0.793×`, so keep Tier 3A for `M=1`).

## 3. Track B: Raw-Syscall `io_uring` `O_DIRECT` `engram-MXFP8` (`deepseek41_engram.hpp`, Codex Astra 6.3 `high`)

- **Cold `189 GiB` `engram-MXFP8` ABBA (8/8 blocks won at every M, `0` resident pages in `mincore`):**
  - `M=32` (`768` rows): `2.4470 →` **`1.6576 ms` (`1.4763×`)** (`mincore` `0 / 13,057` vs `13,063 / 13,063` buffered).
  - `M=512` (`12,288` rows): `36.0197 →` **`22.2074 ms` (`1.6220×`)** (total `mincore` across all M: **`0 / 1,055,693`** vs `1,055,895 / 1,055,895`).
  - `M=2048` (`49,152` rows): `144.7691 →` **`87.8568 ms` (`1.6478×`)**.
- **Design & Safety:** `32` workers × depth `8` × `8 KiB` = **`<= 2 MiB`** bounce cap across all modules/readers; zero `liburing` dependency; automatic fallback to `MappedFile::read_at` (`B70_DSV41_ENGRAM_URING_DIRECT=0` forces buffered path). `49,152/49,152` real MXFP8 rows byte-for-byte & `12,582,912` decoded FP32 values `0-ULP`.
- **NO-GOs (`dsv41_expert_tier.hpp` untouched):** 3-class SLRU (`+0.17%` to `+0.76%` miss reduction vs `DecayedLfuTracker`; `-9.14%` bursty) and Tier-2 `io_uring` whole-matrix/1 MiB ring (`1.0094×` whole, `1.0006×` / `0.9948×` 1 MiB vs `O_DIRECT` `pread` pool).

## 4. Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` errors, `0` `earlyoom`)

- **`s32` Lossless (`UD-IQ2_XXS`):** **`DSV41_W25O_S32_LOSSLESS_0ULP_PASS`** (`16/16, 16/16, 1/1, 1/1`).
- **`s32` Balanced `W 32`:** `61.68 ms / 518.8 tok/s` (`Engram wait` max **`10.007 → 0.037 ms`** [`270×` lower tail], avg `0.029 → 0.025 ms`, `handoff_engram_s 0.250 → 0.243 s`).
- **`s32` Balanced `WC 512` `4×2048`:** `1,158.3 →` **`1,162.7 tok/s`** (`7.05 s`).
- **Live `WC 512` `engram_ab` (`B70_DSV41_ENGRAM_URING_DIRECT=0` vs `1`):**
  - `d0` (`0`): `7.179 s` (**`1,141.2 tok/s`**), `Engram wait` max **`297.904 ms`**, `delta_Cached=+1,557,644 KiB` (`+1.56 GiB` page-cache growth).
  - `d1` (`1`, default): `6.892 s` (**`1,188.6 tok/s`**, **`+4.2%`**), `Engram wait` max **`24.704 ms`** (`12×` lower tail), `delta_Cached=-191,688 KiB` (zero page-cache pollution).
- **Live `UD-Q3_K_XL` `6× B70` smoke (`--moe-host-gb 1`):** **`Q3_SMOKE_PASS load=47.6s gen=16tok in 1.56s (10.25 tok/s) VmRSS=1316.6 MiB head=[223, 275, 229, 223, 275, 229]`**.

## 5. Targeted `6× B70` Code-Swarm Showcase (`bench_code_swarm.py`, `1×6 s32 bal`, zero manual env flags)

| Config | Workload | C | W25P Out tok/s | W25Q Out tok/s | W25P → W25Q Uncached PF | W25P → W25Q ITL p50 (ms) | Notes |
|---|---|---:|---:|---:|---|---|---|
| DeepSeek `1×6 s32 bal 2K` | independent | 32 | 113.4 | **114.35** | `1154.9 →` **`1167.9`** | `86.08 →` **`85.95`** | `TTFT p50 47.08 → 46.53 s` |
| DeepSeek `1×6 s32 bal 2K` | independent | 64 | 111.89 | **112.52** | `951.7 →` **`957.0`** | `86.27 →` **`85.98`** | `ITL p95 450.3 → 448.2 ms` |
| DeepSeek `1×6 s32 bal 2K` | shared_prefix | 32 | 252.03 | **257.18** | `710.8 →` **`712.0`** | `84.85 → 85.22` | `steady 263.0 → 268.0` |
| DeepSeek `1×6 s32 bal 2K` | shared_prefix | 64 | 263.29 | **264.00** | `349.3 →` **`350.5`** | `85.40 →` **`85.32`** | `steady 269.8 → 270.4` |
| DeepSeek `1×6 s32 bal 8K` | shared_prefix | 32 | 138.78 | 110.30 | `1028.8 →` **`1098.9`** (`+6.8%`) | `88.86 →` **`88.63`** | Hit rate `83.94% → 75.82%` (`-8.12 pp`, `~19.5K` extra uncached tokens raised `TTFT p50` `29.7 → 43.6 s`) |
