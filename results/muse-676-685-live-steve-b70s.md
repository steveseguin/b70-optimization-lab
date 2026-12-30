# Muse `#676` & `#685` Live Card-0 Hardware Verification (`steve-b70s`)

- **Date (UTC):** `2026-12-30`
- **Host / GPU:** `steve-b70s` — `1× Intel Arc Pro B70` (`0000:43:00.0`, Card 0, driver `1.18.40734+11`)
- **Kernel Faults (`journalctl -k`):** **`TOTAL_NEW_GPU_FAULTS=0`** across all three runs (`#676` since `2026-12-30 07:04:37 UTC`, `#685` pre-fix since `2026-12-30 07:24:04 UTC`, `#685` seal since `2026-12-30 07:55:27 UTC`).
- **Overall Summary:**
  - **`#676` (Wave X regime-split suite, `fd610cefa8`):** **PASS — `3/3` binaries, `9,560/9,560` checks, `0` failures** (`11` dispatch children + `64` insufficient-tile skips in `2x`; `2` QKV children in `2h`; `4` regime children + `SKIPS=9` in `2p` poison prepare).
  - **`#685` Post-`0abce0a672` Green Seal (Card 0, `ede9cfe6ed`):** **PASS — `BUILD_685_SEAL_OK`, `GPU_MUSE_2D_PARTIAL PASS checks=3187 failures=0`, `TOTAL_NEW_GPU_FAULTS=0`** (`repack` `290/0`, `exact` `3004/0`, `accuracy` `3186/0` pre-final check, `8/8` `EXACT_ENV_CHILD` `624/624 PASS`).
  - **`#685` Pre-Fix Historical Baseline (`a30a77a4b5`):** **FAIL — `BUILD_685_OK`, `GPU_MUSE_2D_PARTIAL FAIL checks=3178 failures=46`** (documented below; both root causes were fixed in AI-5090 Wave AD `0abce0a672`).

## `#685` Post-`0abce0a672` Green Seal — Live Card-0 Results (`ede9cfe6ed`)

Compiled standalone `arcane/tests/test_muse_2d_q8p_int8_gpu.cpp` (post-Wave AD `0abce0a672`, full `build.sh` `-I` include flags, `-fsycl-device-code-split=per_kernel -fsycl-max-parallel-link-jobs=4`) into `/tmp/w685_seal/test_muse_2d_q8p_int8_gpu` and executed `--no-bench` on Card 0 (`ONEAPI_DEVICE_SELECTOR=level_zero:0`).

- **Timestamp (UTC baseline):** `2026-12-30 07:55:27` · **Journal faults:** `4543 → 4543` (**`TOTAL_NEW_GPU_FAULTS=0`**)
- **Exit / Verdict:** `RUN_685_SEAL_EXIT=0` · **`GPU_MUSE_2D_PARTIAL PASS checks=3187 failures=0`**
- **Stages:**
  - `STAGE repack`: `0.8 s`, `checks=290`, `failures=0`
  - `STAGE exact`: `3.6 s`, `checks=3004`, `failures=0` (`neg_zero_inputs=1077798`, `0-ULP: yes`)
  - `STAGE accuracy`: `0.9 s`, `checks=3186` (pre-final `check(stages > 0)` bringing total to `3187`), `failures=0`
- **All `8/8` `EXACT_ENV_CHILD` M8 rollback configs:** every child passed **`624/624`, `failures=0`, `neg_zero_inputs=960607`**.
  1. `AHEAD=1 FAST=1 M8=1` (unset defaults) — `624/624 PASS`
  2. `AHEAD=1 FAST=1 M8=1` (explicit) — `624/624 PASS`
  3. `AHEAD=1 FAST=1 M8=0` (rollback) — `624/624 PASS`
  4. `AHEAD=1 FAST=1 M8=1` (explicit `M8=1`, `AHEAD/FAST` unset) — `624/624 PASS`
  5. `AHEAD=1 FAST=1 M8=0` (rollback `M8=0`, `AHEAD/FAST` unset) — `624/624 PASS`
  6. `AHEAD=0 FAST=1 M8=1` (`AHEAD=0` overrides `M8=1`) — `624/624 PASS`
  7. `AHEAD=1 FAST=0 M8=1` (`FAST=0` overrides `AHEAD=1 M8=1`) — `624/624 PASS`
  8. `AHEAD=0 FAST=0 M8=0` — `624/624 PASS`

> Note: On the synthetic `int8` accuracy summary, `N=64 K=1024 normal` prints `exact 0.0e+00` because that shape is unmeasured and zero-initialized at `test_muse_2d_q8p_int8_gpu.cpp:1113-1119`; max measured exact error across measured shapes is `4.8e-07` (`N=6656 K=19968 heavy`), and synthetic `int8` FP64 errors are `6.45e-03 .. 2.75e-02`.

## `#676` — Live Card-0 Results (`fd610cefa8`)

Compiled sequentially with `icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel` into `/tmp/w676_gpu/` (clean repo tree).

| Test Binary | Flags / Defines | Verdict | Checks | Failures | Notes |
|---|---|---|---:|---:|---|
| `test_muse_2x_gqa16_q8_slm_gpu` | `--verify` | `GPU_MUSE_2X_GQA_SLM PASS` | `4001` | `0` | All `11` `DISPATCH_ENV_CHILD` passed (`2× S8_V2=1`: `32/32` each; `6× S8_V2=1`: `25/25` each; `3× S8_V2=0`: `39/39` each); `64` `SKIPPED s=4 (insufficient tiles)` cases. |
| `test_muse_2h_mixed_qkv_hybrid_kv_gpu` | `-DW2H_PARTS=1 --no-bench` | `GPU_MUSE_2H_PARTIAL PASS` | `382` | `0` | `QKV_M32_CHILD M32_SPLIT=1`: `16/16`; `M32_SPLIT=0`: `14/14`; `STAGE qkv 0.7 s`. |
| `test_muse_2p_q8_kv_s8_dpas_gpu` | `--no-bench` | `GPU_MUSE_2P_Q8KV PASS` | `5177` | `0` | All `4` `REGIME_CHILD` passed (`SLM=0 V2=1`, `SLM=0 V2=0`, `SLM=1 V2=1`, `SLM=1 V2=0`: `21/21` each); `SKIPS=9` (`gqa poison prepare refused H=32/KV=2 pos=3000 swa=19`: `2×` each for `M=4,7,16` + `1×` each for `M=17,24,32`). |

## `#685` Pre-Fix Historical Baseline — Live Card-0 Results (`a30a77a4b5`, superseded by `0abce0a672` PASS above)

Compiled `arcane/tests/test_muse_2d_q8p_int8_gpu.cpp` with the same `build.sh` SYCL flags (`-fsycl-max-parallel-link-jobs=4`) into `/tmp/w685_gpu/` and executed `--no-bench` on Card 0 (`ONEAPI_DEVICE_SELECTOR=level_zero:0`).

- **Wide signed-zero (`N=528`, `N=4096`):** **PASS** (100% `0-ULP` & exact `+0.0f` bits `0x00000000`).
- **Narrow kpar16 signed-zero (`N=128`, `K=6656`, `16×(-1), 16×(0)`):** **PASS**.
- **All `8` `fork+execve` M8 rollback child configs:** every child executed `624` checks with **`615/624 PASS` and `9/624 FAIL`** (strictly the 9 `N=512` rows `M ∈ {5,6,7,8,9,16,22,23,24}`).
  1. `AHEAD=1 FAST=1 M8=1` (unset defaults) — `615/624`
  2. `AHEAD=1 FAST=1 M8=1` (explicit) — `615/624`
  3. `AHEAD=1 FAST=1 M8=0` (rollback) — `615/624`
  4. `AHEAD=1 FAST=1 M8=1` (explicit `M8=1`, `AHEAD/FAST` unset) — `615/624`
  5. `AHEAD=1 FAST=1 M8=0` (rollback `M8=0`, `AHEAD/FAST` unset) — `615/624`
  6. `AHEAD=0 FAST=1 M8=1` (`AHEAD=0` overrides `M8=1`) — `615/624`
  7. `AHEAD=1 FAST=0 M8=1` (`FAST=0` overrides `AHEAD=1 M8=1`) — `615/624`
  8. `AHEAD=0 FAST=0 M8=0` — `615/624`

### Root Cause of `N=512` Failures (`41/46`, Test-Fixture Bug — Not a Production Kernel Bug)

- Wave AA (`decc69623f`, `arcane/tests/test_muse_2d_q8p_int8_gpu.cpp:630-656` parent and duplicated child fixture at `L729-748`) fills the signed-zero fixture with alternating `(-1, 0, -1, 0, ...)` int8 codes (`scale = 2^-24`, `X = 2^-126`).
- That pattern underflows to `-0.0f` (`-2^-150`) only in **wide `SimtXmxQ80`** (`N > 512`), which pairs adjacent `(2k, 2k+1)` (`-1 + 0 = -1`), so `+0.0f` normalization yields `0x00000000`.
- `N = 512` routes to **narrow `SimtQ80PKpar` / `launch_gemv_kpar`**, which pairs `(l, l+16)`. For every even `l`, **both** codes are `-1`, producing `(-2^-126 + -2^-126) × 2^-24 = -2^-149` — a **non-zero** FP32 subnormal.
- Both `launch_gemv_kpar` and `SimtQ80PKpar` computed the **exact same** non-zero subnormal (`0-ULP` parity **PASSED** on line 652). Only the invalid `same_bits(got, +0.0f)` assertion failed (`L654` parent: `33` `N=512` rows; `L747` child: `8 × 9 = 72` `N=512` rows rolled up into `8` parent failures).
- **Recommended follow-up (for Wave AA owner):** fix **both** the parent fixture (`L636`/`L654`) **and** the duplicated child fixture (`L734`/`L747`) — either restrict `same_bits(got, +0.0f)` to `exp_fam == 0` (`N > 512`) or use the half-split `16×(-1), 16×(0)` pattern (as line 668 already does for `N=128`) on `N=512`. `arcane/tests/test_muse_2d_q8p_int8_gpu.cpp` was not edited here because it is outside this wave's `--owns`.

### Additional `STAGE accuracy` Failures (`41 → 46`, Separate & Unresolved, Uncovered via `--only accuracy`)

Because `check()` suppresses printing after failure `#40`, the combined `--no-bench` run hid the `5` failures inside `STAGE accuracy` (`checks=3177` pre-final `check(stages > 0)` at `L1351` bringing total to `checks=3178`, `failures=46`). Re-running `--only accuracy` (`1.1 s`, `checks=174 failures=5`) revealed the exact 5 lines (separate from the `N=512` fixture bug):

- `FAIL int8 row bits N=4096 K=6656 M=2`
- `FAIL int8 row bits N=4096 K=6656 M=3`
- `FAIL int8 row bits N=4096 K=6656 M=8`
- `FAIL int8 row bits N=4096 K=6656 M=9`
- `FAIL int8 row bits N=4096 K=6656 M=16`

All 9 synthetic `int8` FP64 accuracy checks (`6.45e-03 .. 2.75e-02`, max measured exact error `<= 4.8e-07`; min `0.0e+00` is omitted because an unmeasured shape remains zero-initialized at `test_muse_2d_q8p_int8_gpu.cpp:1085-1093`) and `QuantKernel` sharing checks passed. This `int8 row bits` `memcmp` mismatch against the `M=32` reference (`L1107-1114`) on `M=2,3,8,9,16` (`N=4096, K=6656`) remains unresolved; an unconfirmed hypothesis is the documented `M<=16` reduction-order change in `arcane/src/models/muse_glimmer_q8p_int8.hpp:1100-1148` (requires an isolated GPU experiment).
