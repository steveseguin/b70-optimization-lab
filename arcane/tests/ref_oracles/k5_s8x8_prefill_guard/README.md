# K5 Zero-Repack `s8×s8` Prefill (`16r8x1c`), `Local=512` Tile Mapper & `grf==256 && wg>512` Guard — Reference Oracle

**License:** `MIT-0` (Zero-Clause MIT)  
**Backlog Ticket:** `K5` (`BACKLOG_2027.md`, Traps #5, #13, and #16; blueprint `research/spec_xe2_runtime_and_kernel_wins.md §4.1, §4.3`)  
**Namespace:** `k5_` / `K5_`

Pure freestanding ISO C99 reference oracle with **zero heap allocation**, **zero `libm`**, and **zero libc undefined symbols** (`nm -u` completely empty under `-ffreestanding -fno-stack-protector` at `-O0`, `-O2`, and `-O3`).

## What Is Included

| File | Purpose |
| :--- | :--- |
| `k5_s8x8_guard.h` | Pure freestanding C99 header (`<limits.h>`, `<stddef.h>`, `<stdint.h>` only). Compile-time guards `K5_STATIC_ASSERT_GRF_WG`, `K5_STATIC_ASSERT_GRF_WG_NAMED`, and `K5_STATIC_ASSERT_PREFILL_KERNEL`. |
| `k5_s8x8_guard.c` | Implementation: `16r8x1c` VNNI B-operand & `8r16x1c` `short8` A-operand packers/unpackers, symmetric row quantization, overflow-safe `s8×s8 -> i32 -> FP64` dot/`dpas.8x8`/GEMM oracles, `Local=512` (`8×4` SGs) vs rejected `Local=256` (`4×4` SGs) tile mapper with `GROUP_SIZE_M` L2 swizzle, `bmg_g31` / `bmg_g21` alignment & L2-strip checks, hard `0x78000013` runtime guard, and zero-heap `IKCVEC2` parser + CRC-32C verifier. |
| `gen_vectors.py` | Deterministic Python 3 stdlib-only generator producing `vectors/*.ikcvec` + `vectors/manifest.json` (`< 1 MiB` total). Zero temp binaries, zero timestamps. |
| `vectors/k5_16r8x1c_and_gemm_v2.ikcvec` | 22 cases (`819,456 B`): normal, sparse unit-impulse permutation trap, unaligned tail zero-pad, `-128 × -128`, `K=131071` just-below `INT32_MAX`, `K=131072` fail-closed/saturating `+INT32` overflow, `K=132105` fail-closed/saturating `-INT32` overflow, odd/unaligned GEMM with garbage stride padding, bad stride, bad align, bad `K % 4`, `NaN` scale, FP64 overflow. |
| `vectors/k5_tile_and_grf_guard_v2.ikcvec` | 25 cases (`6,336 B`): `B70`/`B65`/`B60`/`B580`/`B50` tile map + wave-folding (`k_fold`), tail tile, rejected `Local=256 (4×4)`, rejected `grf=256, wg=1024` & `wg=528` (`0x78000013`), `grf=128, wg=2048`, `num_sg` mismatch, `slm_bytes > 0`, non-zero spill, non-zero extra VRAM, non-`short` A-operand, `W4A4`, `FP64 .spv`, bad target/stride/align/OOB `pid`. |
| `vectors/manifest.json` | Machine-readable pack sizes, case counts, and SHA-256 digests (`530 B`). |
| `test_k5_s8x8_guard.c` | Hosted C99 test harness (`19,059` assertions) verifying every API, exhaustive 512 single-impulse `16r8x1c` checks, exhaustive 65,536 `s8×s8` products, tile-mapper bijectivity, canary buffer immutability on error, both `.ikcvec` packs, and CRC/magic/truncation tamper detection. |

Total `vectors/` size: **`826,322 B`** (`< 1,048,576 B` = 1 MiB budget).

## Core Guarantees & Fail-Closed Guards

1. **Zero-repack `16r8x1c` B-operand (`intel_sub_group_2d_block_read_transpose_32b_16r8x1c`):**
   - Packs a `16N × 32K` (`512 B`, `128 × uint32_t`) tile directly from row-major `B_i8[N, K]` inside the K-loop iteration (`0` repack, `0 B` SLM, `0 B` permanent extra weight VRAM). Out-of-bounds tail lanes zero-fill.
   - Companion `8r16x1c` A-operand (`8M × 32K`, `256 B`, `128 × uint16_t`) models the SIMD16 `short8` A-operand rule (`intel-xpu-backend-for-triton#474`).
   - Exact `s8×s8 -> i32 -> FP64` tiled GEMM matches the naive row-major reference bit-for-bit (`memcmp == 0`).
   - Accumulates in `int64_t` to eliminate C99 signed `int32_t` UB; `K5_ACC_FAIL_CLOSED_I32` returns `K5_ERR_INT32_OVERFLOW` without mutating outputs, while `K5_ACC_SATURATE_I32` clamps to `[INT32_MIN, INT32_MAX]` and reports saturation counts.
2. **`Local=512` (`8×4` SGs) vs rejected `Local=256` (`4×4` SGs, Trap #16):**
   - `WG = 256M × 128N`, `SG = 32M × 32N` (`4×2 = 8` `dpas.8x8` tiles = `64` accumulator GRFs, `192` GRFs headroom in 256-GRF mode).
   - `Local=256` (`4×4` SGs) explicitly fails with `K5_ERR_LOCAL256_REJECTED`.
   - `GROUP_SIZE_M` swizzle (default `8`) verified bijective across full and partial tile grids.
3. **Hard `0x78000013` load-crash guard (Trap #5):**
   - Compile-time `K5_STATIC_ASSERT_GRF_WG(grf_size, simd_size, wg_size)` rejects `grf_size == 256 && wg_size > 512` (SIMD16), `grf_size == 128 && wg_size > 1024`, non-SIMD16, and non-multiple WG sizes in ISO C99, C11+, and C++11+.
   - Runtime `k5_validate_grf_wg` / `k5_validate_kernel_desc` returns `K5_ERR_XE2_GRF256_WG512_CRASH` with `ze_hazard_code = 0x78000013u`. Also rejects `num_sg` mismatches, `slm_bytes != 0`, `spill/private/scratch != 0`, `extra_weight_vram_bytes != 0`, `uses_short_a_operand != 1`, `uses_w4a4 != 0`, and `uses_fp64_spv != 0`.

## Exact Verification Commands

```bash
# 1. Regenerate deterministic .ikcvec packs and verify byte-identical across 2 runs
python3 gen_vectors.py && sha256sum vectors/* > /tmp/k5_r1.sha256
python3 gen_vectors.py && sha256sum vectors/* > /tmp/k5_r2.sha256
diff -u /tmp/k5_r1.sha256 /tmp/k5_r2.sha256 && rm -f /tmp/k5_r1.sha256 /tmp/k5_r2.sha256

# 2. Pure freestanding compile + empty `nm -u` check (-O0, -O2, -O3)
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 "$OPT" -ffreestanding -fno-stack-protector -ffp-contract=off \
      -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
      -c k5_s8x8_guard.c -o /tmp/k5_guard_fs.o
  test -z "$(nm -u /tmp/k5_guard_fs.o)"
  rm -f /tmp/k5_guard_fs.o
done

# 3. C++17 header compatibility check
printf '#include "k5_s8x8_guard.h"\nK5_STATIC_ASSERT_GRF_WG(256, 16, 512);\nint main() { return 0; }\n' \
  | g++ -std=c++17 -x c++ - -I. -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -fsyntax-only

# 4. Negative compile-time guard checks (all must fail to compile)
for CASE in "256,16,1024" "256,16,528" "128,16,2048" "256,32,512"; do
  ! printf '#include "k5_s8x8_guard.h"\nK5_STATIC_ASSERT_GRF_WG(%s);\n' "$CASE" \
      | gcc -std=c99 -x c - -I. -fsyntax-only 2>/dev/null
  ! printf '#include "k5_s8x8_guard.h"\nK5_STATIC_ASSERT_GRF_WG(%s);\n' "$CASE" \
      | g++ -std=c++17 -x c++ - -I. -fsyntax-only 2>/dev/null
done

# 5. Full hosted test suite with ASan + UBSan (-O0, -O2, -O3)
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 "$OPT" -ffp-contract=off \
      -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
      -fsanitize=address,undefined -fno-omit-frame-pointer \
      k5_s8x8_guard.c test_k5_s8x8_guard.c -o /tmp/test_k5_bin
  /tmp/test_k5_bin && rm -f /tmp/test_k5_bin
done
```

Verified on GCC 13.3.0 / Python 3.12.16 (Linux x86_64): **`PASS: 19059/19059 checks passed (0 failures)`** at `-O0`, `-O2`, and `-O3`; `nm -u` completely empty at all three optimization levels.

## `[MODEL_ASSUMPTION]` & Honesty Notes

- **No fabricated silicon benchmarks:** This package is a CPU C99 mathematical & contract oracle only. It contains **zero** measured GPU throughput, latency, spill, KL, or PPL numbers. Target SKU constants (`xe_core_count`, `l2_bytes`, `vram_bytes`, `pin_bw_gbps`) mirror the engineering blueprint (`spec_xe2_runtime_and_kernel_wins.md`). `BMG_G31_B65`, `BMG_G21_B60`, `BMG_G21_B580`, and `BMG_G21_B50` are explicitly flagged `is_silicon_verified = 0` pending native SKU receipts.
- **`[MODEL_ASSUMPTION]` Logical tile layout (`16r8x1c` / `8r16x1c`):** Register-major word order `words[k_group * 16 + n_local]` (little-endian 4× `int8` along `K`) and `words[m_local * 16 + k_pair]` (little-endian 2× `int8` along `K`) model the mathematical transpose of `intel_sub_group_2d_block_read_transpose_32b_16r8x1c` and `intel_sub_group_2d_block_read_16b_8r16x1c`. **`[VERIFY_HDR]`:** Confirm exact argument units (bytes vs elements) and IGC internal SIMD16 channel permutation against the target `cl_intel_subgroup_2d_block_io` / `cl_intel_subgroup_matrix_multiply_accumulate` headers (`IGC >= 2.43.9`).
- **`[MODEL_ASSUMPTION]` Alignment & L2 strip caps:** `K5_ALIGN_HW_2D_BLOCK` enforces `64 B` base alignment, `>= 64 B` and `64 B`-aligned row pitch, and `K % 4 == 0` (`[VERIFY_HDR]` against Xe2 LSC 2D block IO hardware rules). Transient `w_strip_to_i8` L2 strip caps are set to `8 MiB` on `bmg_g31` (per blueprint `§4.1`) and `6 MiB` (`1/3` of `18 MiB` L2) on `bmg_g21`.
- **`[MODEL_ASSUMPTION]` `.ikcvec` `pack_id = 105`:** Uses the `IKCVEC2` `64 B` header / `64 B` TOC entry format (`CRC-32C` Castagnoli `0x82F63B78`, header CRC computed over `[0..64)` with bytes `[28..32)` zeroed). `pack_id = 105` is reserved to avoid colliding with core IKC packs `1..8`.
- **In-memory `C99` usage note:** In strict ISO C99, invoke `K5_STATIC_ASSERT_GRF_WG` at file scope to avoid `-Wunused-local-typedefs`. In C11+ and C++11+, it expands to `_Static_assert` / `static_assert` and works at any scope.
- **Zero-repack contract:** `k5_b_pack_16r8x1c_matrix` / `k5_b_unpack_16r8x1c_matrix` are **oracle-only** helpers for round-trip testing. Production K5 kernels keep row-major weights with `0 B` permanent VNNI repack in VRAM.

## MIT-0 License

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
