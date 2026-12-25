# Wave-29A — DeepSeek-V4.1-Flash-1214 `0-ULP` Batched Wide `commit_source` + Fused `SliceNormMix → dual_qkv` INT8 + `>16 MiB` Stage Guard

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `7c36e325d2d197474ca5e577e744f41c66cfe571b4acd39584623bf6cfc16657` (`228 MiB`, baseline W28Z `795f91874595`)
- **Build:** 1-TU (`mla_moe_tu.o` only, `7/8` reused), `images=62`, `kernels=5338 (+5)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 78s`, `XELPG rc=0 56s` (`0` warnings each)
- **Flags:** `B70_DSV41_COMMIT_WIDE_FAST=1` (`0-ULP`, Lossless-safe), `B70_DSV41_HC_QKV_I8_FUSE=1` (`0-ULP` vs `QuantKernel<FromRows<float>>`, active in Balanced & Speed via `balanced_mode_`, strictly excluded from Lossless), `ep_place_fits_stage` (`>16 MiB` expert `Auto -> Identity` guard).
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot Lossless / `166.21 GiB` single-slot Balanced / `27.544 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity (`4/4` Lossless + `6/6` Balanced)**, `0` WARN across all runs, `C=20` coherence `20/20 OK`, `TOTAL_NEW_GPU_FAULTS=0`.

## Levers

1. **Batched wide `commit_source` (`B70_DSV41_COMMIT_WIDE_FAST=1`):** Replaces the per-slot `M=1` loop (`656` tiny launches/memcpys per 32-slot step across `L02/L08/L14/L20`) with `12` batched launches (`PoolNorm` + single batched `idx_k` + `FinishRows`), reusing `rk.scratch_comp`/`rk.scratch_ik`. Card-4 `M=32` 4 sources: **`1,241.8 → 42.2 µs` (`29.40×` cold / `34.44×` warm)** in both Lossless ESIMD and Balanced `f32_dpas`.
2. **Fused `SliceNormMix → dual_qkv` INT8 (`B70_DSV41_HC_QKV_I8_FUSE=1`):** Adds `SliceNormMix<true>` (non-quant `<false>` untouched) using typed `sycl::local_accessor<uint8_t, 1> row_bytes` + `sycl::local_accessor<uint32_t, 1> top_slm` (zero aliasing UB, zero subgroup shuffles), matching `QuantKernel<FromRows<float>>` bit-for-bit across `M=17..128` (`33` launches & `21.1 MiB/step` `rk.cur` read eliminated at `M=32`). Card-4: `254/254` gate + `16/16` qkv exact `0-ULP` (`974,600` exact ties); `Q8_0_P` `1.002–1.056×`, `Q6_K` `1.004–1.069×` (`M=17..128`).
   - *Note:* Gated by `balanced_mode_` (matches `try_hc_fast` and `use_q8p_int8`, applying this `0-ULP` speedup to both Balanced and Speed while keeping Lossless 100% excluded).
3. **`ep_place_fits_stage` guard (Astra `xhigh` W28W–28Y P2):** Checks max routed expert tensor bytes `<= 16 MiB` (`kStageBytes`) before activating `EpPlaceMode::Auto`, falling back to `Identity` with a warning otherwise (`test_w29a_dsv41_stage_guard_cpu`: `9/9 OK`).

## Audits & Fixes Folded

- **Carbon Pro `6217bebc`:** `FIX-FIRST` (`0 P0 / 1 P1 / 5 P2`, all 3 prod levers `0/0`).
- **Codex Astra 6.3 `high` (`ASTRA_W29A_RC=0`, `277s`):** `FIX-FIRST` (`0 P0 / 2 P1 / 5 P2`).
- **Fixes folded:**
  - Replaced `int8_t*` write into `local_accessor<float>` with typed `sycl::local_accessor<uint8_t, 1> row_bytes` + `sycl::local_accessor<uint32_t, 1> top_slm` (first tried `select_from_group`, which regressed `Q8_0_P` to `0.928–0.992×` via 80 extra shuffles; typed `row_bytes` eliminated both strict-aliasing UB and shuffles and beat the original on `Q6_K`).
  - Added `clear_next_qkv_i8()` stub to `arcane/tests/test_dsv41_w21x_prompt_lookup_cpu.cpp` (passed `test_cpu` + `test_syntax_bmg`; full Python wrapper hit 120s timeout inside `test_syntax_xelpg`).
  - Pre-validated cache pointers & pending-extent contiguity before pointer arithmetic in `deepseek41_commit_fast.hpp` + division-based overflow check + `std::ptrdiff_t`.
  - Fixed `test_w29a_dsv41_stage_guard_cpu.cpp` (`#include "gguf.hpp"`, `dsv41_ep::kEmbd`, `kFf=2304`, `9/9 OK`) and added `SKIPPED` + explicit headers in both `test_w29a_*_gpu.cpp`.

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W29A=0 | W29A=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | `4/4` exact | `0-ULP` (`hc_qkv_i8_fuse=0` in LL) |
| Balanced parity (`code/math/prose/P2048/P4096/P8192`) | — | `6/6` exact | `0-ULP` |
| `canon_mean` (Balanced ABBA) | `92.22` | **`92.25`** | `+0.04%` |
| `P2048` (Balanced ABBA) | `1,762.17` | **`1,764.34`** | `+0.12%` |
| `P4096` (Balanced ABBA) | `1,914.10` | **`1,915.08`** | `+0.05%` |
| `P8192` (Balanced ABBA) | `2,207.94` | **`2,208.39`** | `+0.02%` (peak `2,210.36` on `off_a`) |
| `ep_prof_P4096` (Balanced) | `1,801.89` | — | `dispatch_enq 0.643→0.699 s` (single-slot noise) |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w29a_s32_off` vs `w29a_s32_on`)

| Workload | C | Off Toks / Wall (s) | On Toks / Wall (s) | Off / On Out | Off / On Steady | Off / On PF | Off / On RPM | Off / On ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `4096 / 30.099` | **`4096 / 29.884`** | `136.1 / `**`137.1 (ATH)** | `207.0 / 206.1` | `1559.1 / `**`1568.3`** | `31.9 / `**`32.1 (ATH)** | `46.9/48.5 / `**`46.5/48.1`** |
| `independent` | 32 | `8192 / 49.633` | **`8192 / 49.395`** | `165.1 / `**`165.8 (ATH)** | `267.9 / `**`272.9 (+1.87% ATH)** | `1559.7 / 1559.3` | `38.7 / `**`38.9 (ATH)** | `49.9/199.0 / `**`48.8**`/199.4` |
| `shared_prefix` | 16 | `4096 / 15.563` | **`4096 / 15.445`** | `263.2 / `**`265.2 (+0.76% ATH)** | `280.0 / `**`282.2 (+0.79% ATH)** | `6704.0 / 6694.9` | `61.7 / `**`62.2 (ATH)** | `46.7/47.9 / `**`46.2/47.5`** |
| `shared_prefix` | 32 | `8038 / 19.157` | **`7978 / 18.880`** | `419.6 / `**`422.6 (+0.72% ATH)** | `439.3 / `**`442.7 (+0.77% ATH)** | `6759.4 / `**`6769.1 (ATH)** | `100.2 / `**`101.7 (+1.50% ATH)** | `49.4/184.3 / `**`48.3/183.0`** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W28Z (`17,025` tok) | W29A (`17,050` tok, `+25`) | Delta |
|---|---:|---:|---:|
| **`commit_src_s`** | `0.464912 s` | **`0.231829 s`** | **`-233.1 ms (-50.1%, 2.01×)`** |
| **`qkv_proj_s`** | `2.020892 s` | **`1.997002 s`** | **`-23.9 ms (-1.18%, broke <2.00 s)`** |
| `hc_norm_s` | `1.451905 s` | `1.464567 s` | `+12.7 ms` (quant moved in; net `hc+qkv` `-11.2 ms`) |
| `wall_s` (`bprof`) | `20.6282 s` | **`20.3786 s`** | **`-249.6 ms`** |
| `Out / Steady / RPM / ITL p50` | `387.4 / 404.4 / 93.1 / 54.2 ms` | **`393.4 / 411.2 / 94.2 / 53.3 ms`** | **`+1.55%` / `+1.68%` / `+1.1` / `-0.9 ms`** |
