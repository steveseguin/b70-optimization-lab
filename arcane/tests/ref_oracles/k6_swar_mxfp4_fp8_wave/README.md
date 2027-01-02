# `k6_swar_mxfp4_fp8_wave_ref` — Pure ISO C99 MIT-0 Reference Oracle (`K6`)

Standalone, zero-heap, zero-`libm`, freestanding ISO C99 reference oracle for **`K6`: Branchless 3-Op SWAR `MXFP4` / `FP8` Unpackers & Runtime `xe_core_count` 2-K-Slice/SG Wave-Folding Planner** (`BACKLOG_2027.md:95`).

Uses a clean, collision-free `k6sw_` / `K6SW_` namespace (zero overlap with `ikc_numerics_and_fp8_spec_kit` `ikc_num_*` or other `scratch/` kits).

- **License:** MIT-0 (`SPDX-License-Identifier: MIT-0`)
- **Freestanding Headers (`k6_swar_wave.h` / `k6_swar_wave.c`):** `<limits.h>`, `<stddef.h>`, `<stdint.h>` only (no `<math.h>`, `<stdlib.h>`, `<string.h>`, `<stdio.h>`, `<stdbool.h>`).
- **Undefined Behavior:** Strictly unsigned shifts throughout; verified clean under `-fsanitize=address,undefined` and `-Wpedantic -Wshadow -Wconversion -Wstrict-prototypes -Wmissing-prototypes`.

---

## Files & Exact Sizes

| File | Bytes | Lines | Role |
| :--- | ---: | ---: | :--- |
| `k6_swar_wave.h` | `17,518` | `384` | Public `k6sw_` / `K6SW_` API, constants, structs & status codes (C99 + C++17 clean) |
| `k6_swar_wave.c` | `38,569` | `1,035` | Freestanding zero-heap, zero-`libm`, zero-libc implementation |
| `test_k6_swar_wave.c` | `53,306` | `1,039` | Exhaustive oracle harness (`4` suites, `343,133` assertions, independent FP64 oracle) |
| `README.md` | see `stat` | — | Spec summary, `nm -u` proof, `[MODEL_ASSUMPTION]` targets & `steve-b70s` checklist |

---

## Exact Numerical & Dispatch Contracts

### 1. Branchless 3-Op SWAR `MXFP4` (`E2M1`) + Exact `UE8M0` Bias Fold
- **OCP `MXFP4` block:** `32` elements/block (`1 B` `UE8M0` scale + `16 B` packed `E2M1`, low nibble first = `17 B`).
- **`UE8M0` scale:** `0x00 = 2^-127` (NOT `0.0`), `0xFE = 2^+127`, `0xFF = NaN` (per OCP MX & `xmx_ftz_tf32_numerics_spec.md` §3.2).
- **Core 3-op branchless SWAR unpackers (unsigned shifts only):**
  - `k6sw_swar_mxfp4_pair_to_fp16x2_scaled` (2-code/dword): `((x << 12) & 0x80008000u) | ((x << 9) & 0x0E000E00u)` → FP16x2 `* 2^-14`.
  - `k6sw_swar_mxfp4_x8_to_fp16_scaled_bits` (8 nibbles / `uint32_t`): emits exact `E2M1 * 2^-14` (`±0.5` as FP16 subnormals `0x0200`/`0x8200`, `-0.0` as `0x8000`).
  - `k6sw_swar_mxfp4_x8_to_fp32_scaled_bits` (8 nibbles / `uint32_t`): emits exact `E2M1 * 2^-126` (`±0.5` as FP32 subnormals `0x00400000`/`0x80400000`).
- **Exponent-bias fold overflow hazard (caught by exhaustive `256`-scale check):**
  - Folding `2^+14` into a single FP32 scale `2^(e8m0 - 127 + 14)` is normal FP32 only for **`e8m0 <= 240`**; for `e8m0 ∈ [241..254]`, a single folded FP32 scale overflows to `+Inf` (corrupting `0.0 * Inf = NaN` and normal values like `1.0 * 2^114`!).
  - Folding `2^+126` into a single FP32 scale `2^(e8m0 - 1)` is normal FP32 only for **`e8m0 <= 128`**.
  - `k6sw_ue8m0_fold_fp16_scale` / `k6sw_ue8m0_fold_fp32_scale` expose `direct_valid` (`0` outside safe range) AND always provide a split pair `(scale_s1_bits, scale_s2_bits)` of strictly normal IEEE-754 binary32 powers of two whose sequential multiply `(v * s1) * s2` is bit-exact against FP64 for **all `16 × 255 = 4,080`** non-NaN pairs (plus canonical qNaN `0x7FC00000u` for `e8m0 == 0xFF`).
- **Pure-integer FTZ-proof paths:** `k6sw_mxfp4_apply_ue8m0_from_fp16_scaled`, `k6sw_swar_mxfp4_x8_to_fp32_bits_ue8m0`, and `k6sw_mxfp4_decode_block32_fp32_bits` (`reject_nan_scale = 1` leaves `0xA5` sentinel untouched on `0xFF`).

### 2. Branchless SWAR `FP8` Unpackers (`E4M3FN` vs `E4M3FNUZ`, Fail-Closed Tags)
- **`K6SW_FP8_DIALECT_E4M3FN` (OCP):** bias `7`, `0x7F`/`0xFF = NaN` (FP16 `0x7E00`, FP32 `0x7FC00000`), `0x80 = -0.0`, no Inf, max `±448.0`, subnormals `±m * 2^-9`. Scaled FP16 fold = `2^+8` (`256.0f`, `0x43800000u`); scaled FP32 fold = `2^+120` (`0x7B800000u`).
- **`K6SW_FP8_DIALECT_E4M3FNUZ` (CDNA3):** bias `8`, `0x80 = NaN` only, **no `-0.0`**, no Inf, `0x7F`/`0xFF = ±240.0`, subnormals `±m * 2^-10`. Scaled FP16 fold = `2^+7` (`128.0f`, `0x43000000u`); scaled FP32 fold = `2^+119` (`0x7B000000u`).
- **Silent-mixing proof tested:** `0x38` = `1.0` (FN) vs `0.5` (FNUZ); `0x7F` = NaN (FN) vs `+240.0` (FNUZ); `0x80` = `-0.0` (FN) vs NaN (FNUZ).
- **Fail-closed dialect gate:** Missing (`K6SW_FP8_DIALECT_NONE = 0`), ambiguous (`K6SW_FP8_DIALECT_AMBIGUOUS = 0xFE`), unknown, or mismatched `(src_dialect, expected_dialect)` pairs return a non-zero `k6sw_status_t` **without modifying a single byte** of the destination buffer (`0xA5` sentinel intact).
- Covers both **2-code/dword** (`x2_to_fp16x2_scaled_bits`, `x2_to_fp32_bits`) and **4-code/dword** (`x4_to_fp16_scaled_bits`, `x4_to_fp16_bits`, `x4_to_fp32_scaled_bits`, `x4_to_fp32_bits`) SWAR lane-parallel unpackers (including branchless 3-bit subnormal normalization in the unscaled variants).

### 3. Runtime `xe_core_count` 2-K-Slice/SG Wave-Folding Planner
- Parameterized solely by runtime `cfg->xe_core_count` ∈ `[1..1024]` (`32` B70, `20` B580/B65 Super, `16` B50, plus arbitrary counts such as `1`, `7`, `64`, `1024`). Zero hardcoded `G31` `32`-core logic (`K6SW_XE_CORES_B70` is a reference constant unused by `k6_swar_wave.c`).
- Round-robin WG placement across all `xe_core_count` cores before stacking `wg_in_xc`, and wave-striped K-slice bijection: `tile_id = wave * (wave_sgs * max_k_slices_per_sg) + slice_slot * wave_sgs + global_sg` (`max_k_slices_per_sg <= 2`). Every SG stays busy on slice slot `0` before any SG folds slice slot `1`.
- **Xe2 `0x78000013` load-crash guard (`k6sw_check_xe2_launch`):**
  - Rejects `grf_count != 128 && grf_count != 256` (`K6SW_ERR_BAD_GRF`).
  - Rejects `simd_size != 16 && simd_size != 32` (`K6SW_ERR_BAD_SIMD`).
  - Rejects `grf_count == 256 && wg_size > 512` (`K6SW_ERR_XE2_GRF256_WG512`, enforced for both SIMD16 and conservatively SIMD32 per `xmx_ftz_tf32_numerics_spec.md` §4).
  - Rejects `grf_count == 128 && wg_size > 1024` (`K6SW_ERR_XE2_GRF128_WG1024`).
- Fail-closed on `xe_core_count == 0` / `>1024`, `k_dim == 0`, `k_tile > 65536`, `sg_per_wg == 0` / `>64`, `wg_per_xc_hint > 16`, `max_k_slices_per_sg > 2`, `uint32_t`/`uint64_t` overflow, OOB tile/slot, and corrupted `plan` structs — leaving output structs `0xA5`-untouched.

---

## Verification & Zero-Heap / Zero-`libm` Proof

Verified with `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` on Linux x86-64 (compiled binaries removed afterward):

```sh
# 1. Freestanding zero-symbol proof (-O2 and -O3)
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion \
    -Wstrict-prototypes -Wmissing-prototypes -ffp-contract=off -ffreestanding \
    -c k6_swar_wave.c -o k6_swar_wave_o2.o
nm -u k6_swar_wave_o2.o
size k6_swar_wave_o2.o

gcc -std=c99 -O3 -Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion \
    -Wstrict-prototypes -Wmissing-prototypes -ffp-contract=off -ffreestanding \
    -c k6_swar_wave.c -o k6_swar_wave_o3.o
nm -u k6_swar_wave_o3.o
size k6_swar_wave_o3.o

# 2. Full test harness under ASan + UBSan (-O2) and -O0 (no -lm)
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -fsanitize=address,undefined k6_swar_wave.c test_k6_swar_wave.c -o test_k6_swar_wave
./test_k6_swar_wave
gcc -std=c99 -O0 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    k6_swar_wave.c test_k6_swar_wave.c -o test_k6_swar_wave_o0
./test_k6_swar_wave_o0

# 3. C++17 header syntax check
printf '#include "k6_swar_wave.h"\n' | g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wpedantic -I. -
```

### Observed Outputs
- **`nm -u k6_swar_wave_o2.o`:** *(completely empty — `0` undefined symbols)*
- **`nm -u k6_swar_wave_o3.o`:** *(completely empty — `0` undefined symbols)*
- **`size k6_swar_wave_o2.o` (`-O2`):** `text = 7840`, `data = 0`, `bss = 0`, `dec = 7840` (`0x1ea0`)
- **`size k6_swar_wave_o3.o` (`-O3`):** `text = 9929`, `data = 0`, `bss = 0`, `dec = 9929` (`0x26c9`)
- **ASan + UBSan (`-O2`):** `SUMMARY: tests=4 checks=343133 failures=0`
- **`-O0`:** `SUMMARY: tests=4 checks=343133 failures=0`
- **`g++ -std=c++17 -fsyntax-only`:** PASSED (zero warnings/errors)

### Test Suite Breakdown (`4` tests, `343,133` assertions)
1. `test_mxfp4_exhaustive_and_bias_fold`: Exhaustive `16 × 256 = 4,096` `E2M1 × UE8M0` pairs (`memcmp == 0` vs independent FP64 oracle) across FP16-scaled+integer-apply, FP32-scaled+integer-apply, live IEEE-754 FP32 split-scale `(s1 * s2)`, and direct-scale (`e8m0 <= 240` FP16 / `<= 128` FP32); `256`-byte 2-code/dword `pair_to_fp16x2_scaled`; all `8` nibble lane independence sweep; `12`-scale 32-element OCP block decode + strict NaN `0xA5` sentinel preservation; `NULL` checks.
2. `test_fp8_both_dialects_and_fail_closed`: Exhaustive `256` `E4M3FN` + `256` `E4M3FNUZ` encodings across all `4` byte lanes (`x4` scaled/unscaled FP16/FP32 + live fold-factor multiply) and both lanes (`x2` FP16x2 scaled + FP32) with poison neighbor bytes; explicit `0x38`/`0x7F`/`0x80`/`0xFF` divergence checks; full `10`-case fail-closed dialect mismatch/missing/ambiguous/unknown matrix × all `6` unpackers asserting `0xA5` untouched; `NULL` checks.
3. `test_wave_folding_planner`: Full `K` coverage, zero overlap/gap, bijection (`map_tile <-> lookup_slot`), `<= 2` K-slices/SG cap, tail idle slot `0xA5` preservation, and runtime Xe-core utilization across `32` (B70), `20` (B580/B65 Super), `16` (B50), `1`, `7`, `64`, and `1024` Xe-cores × `9` `k_dim` values; B70/B580/B50 2-slice wave-count checks; `UINT32_MAX` overflow-safe `k_dim`; `grf==256 && wg_size > 512` (`0x78000013`) refusal & boundary allows; `0`-core, bad `grf`/`simd`, `sg*simd` overflow, OOB, and corrupt-plan fail-closed checks.
4. `test_helpers_and_strings`: `f32 <-> bits`, `fp16 -> fp32` edges, `mul_pow2` (NaN, `±Inf`, `±0.0`, subnormal normalize, RNE tie-to-even, `INT32_MIN`/`INT32_MAX` overflow safety), and status/dialect string tables.

---

## `[MODEL_ASSUMPTION]` — Backlog Targets (NOT Silicon Receipts)

> Zero Arc `B70` / `B580` / `B50` / `B60` / `B65 Super` GPU benchmarks were executed for this CPU reference oracle. Every performance number below is copied verbatim as a **`[MODEL_ASSUMPTION]`** target from `BACKLOG_2027.md:95` and **MUST NOT** be cited as a measured silicon receipt:

- **`[MODEL_ASSUMPTION]`** Target **`+10–17%` kernel MBU** on `Mistral 5 Nano` `MXFP4` & `Inkling-2` `MXFP8` kernels (target **`+3%+` E2E**) once branchless SWAR unpack + runtime wave folding land in Xe2 SYCL/ESIMD/OpenCL kernels.
- **`[MODEL_ASSUMPTION]`** Target **`+2–9.6%` MBU** from removing lane-divergent `if (ch == 0)` branches inside unpackers.
- **`[MODEL_ASSUMPTION]`** Scaling claims to `B60` / `B580` / `B50` / `B65 Super` remain **`N/A`** until native silicon receipts are captured (no `--vram-cap` simulation mixing).

---

## `steve-b70s` `K6` Integration Checklist

1. **Do NOT enable `-cl-denorms-are-zero` / FTZ on SWAR unpack kernels:** Per `xmx_ftz_tf32_numerics_spec.md` §2.3 & `audit_xe2_pack.py` (`XE2005`), FTZ flushes `E2M1` `±0.5` (`0x0200`/`0x8200`) and `E4M3` subnormals in vector FP16 ALU before the scale fold. Keep `FP16` subnormals preserved directly into `DPAS.fp16` (or use pure-integer/FP32 scaling).
2. **Handle `UE8M0` high-range scales (`e8m0 >= 241` for FP16 fold `+14`):** Check `direct_valid` before emitting a single-multiply folded FP32 scale `2^(e8m0 - 113)`. Either emit the split normal pair `(s1, s2)` when `e8m0 > 240`, or reject/route `e8m0 == 0xFF` (NaN) explicitly per OCP MX.
3. **Fail-closed dialect tags at kernel dispatch boundary:** Pass explicit `fp8_e4m3fn` vs `fp8_e4m3fnuz` tags from GGUF/IKC metadata all the way to the kernel specialization (`256.0f` vs `128.0f` FP16 fold!). Reject missing/ambiguous `"fp8"`/`"e4m3"` tags before launching GPU kernels.
4. **Replace any hardcoded `32`-core `G31` constants:** Query runtime `zeDeviceGetProperties` / `sycl::info::device::max_compute_units` Xe-core count and feed it directly into `k6sw_wave_plan_dispatch`.
5. **Keep `k6sw_check_xe2_launch` before `zeKernelCreate`:** Block `grf_count == 256 && wg_size > 512` (`0x78000013`) at both CI (`audit_xe2_pack.py` `XE2001`) and runtime load time.
6. **Check regressions & acceptance gates (`BACKLOG_2027.md:95`):**
   - Run `ndiff = 0` parity vs `k6_swar_wave` on both 2-code/dword and 8-code/dword (`MXFP4`) / 4-code/dword (`FP8`) unpackers.
   - Capture native AB/BA MBU receipts at `32` (`B70`) and `20` (`B580`/`B65 Super`) / `16` (`B50`) Xe-core wave counts confirming `≥ +10%` `MXFP4` expert MBU with `0` faults and `0 B` spills.
