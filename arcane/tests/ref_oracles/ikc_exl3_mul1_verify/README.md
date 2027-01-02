# `ikc_exl3_mul1_and_verify_ref` — Clean-Room MIT-0 Reference Kit (`I5`)

Standalone, zero-heap, zero-`libm`, freestanding ISO C99 reference implementation and verification suite for **BACKLOG Ticket `I5`** (`BACKLOG_2027.md:145`): **`IKC-EXL3-MUL1` + `KRQ1`/`K8V4` KV Page Descriptor + `DFlash-2`/`DBlaze` 4-Tap Draft ABI + `row=1` vs `row=M` Speculative-Verify Argmax-Flip Contract**.

Uses a collision-free `ikc5_` / `IKC5_` namespace (zero overlap with `ikc_*`, `ikc_num_*`, `ikc_xv_*`, or `k6sw_*`).

- **License:** MIT-0 (`SPDX-License-Identifier: MIT-0` — Zero-Clause MIT, no attribution required).
- **Freestanding Headers (`ikc_exl3_verify.h` / `ikc_exl3_verify.c`):** `<limits.h>`, `<stddef.h>`, `<stdint.h>` **only** (zero `<stdlib.h>`, `<math.h>`, `<string.h>`, `<stdio.h>`, `<stdbool.h>`).
- **Zero-Heap / Zero-`libm` / Zero-`libc` Proof:** `nm -u` is **completely empty** under `gcc -ffreestanding -fno-stack-protector` at `-O0`, `-O2`, and `-O3`; `data = 0`, `bss = 0`.
- **Fail-Closed Sentinel Hygiene:** Structural/validation errors return non-zero `ikc5_status_t` without modifying output buffers (`0xA5` sentinel preserved); only `IKC5_ERR_NON_FINITE` (parity checker) and `IKC5_ERR_BUFFER_TOO_SMALL` (MoE `src[2]` required-byte diagnostics) write diagnostic fields as explicitly documented in `ikc_exl3_verify.h`.

---

## Clean-Room Audit Note

This kit was authored strictly clean-room from:
1. Public mathematical definitions: Sylvester-Hadamard transform (`H[i,j] = (-1)^popcount(i & j)`), sliding-window multiplicative-hash trellis codebook mechanics (`QTIP` public concept, `arXiv:2406.11235`), IEEE-754 binary16/bfloat16/binary32/binary64 bit formats, and CRC32C Castagnoli (`0x82F63B78` reflected).
2. Internal interface specifications in `research/spec_ikc_v2_and_api_conformance.md`, `research/ikc_adoption_playbook.md`, `research/competitor_xeserve_bline.md`, and `BACKLOG_2027.md`.

**Audit attestation:**
- **Zero copied GPL or external vendor code** (`ExLlamaV3`, `llama.cpp`, `xe-serve`, `b-line`, `exl3xpu`, `llamAmpere`, `vllm.cpp`, or `TensorFold`).
- **Zero fabricated vendor binary constants:** ExLlamaV3's internal `mul1` multiplier/scale polynomial and `xe-serve`'s internal `KRQ1` tile-packing constants were **not** verified in the research corpus and are **deliberately not hardcoded**. Callers supply verified format constants via `ikc5_exl3_mul1_cfg_t` and explicit bit/offset fields in `ikc5_kv_page_desc_t`.
- `mcg` (`codebook_id = 1`) and `3inst` (`codebook_id = 2`) fail closed with `IKC5_ERR_UNSUPPORTED_CODEBOOK` per `spec_ikc_v2_and_api_conformance.md` §5.1.

---

## Files & Exact Sizes

| File | Bytes | Lines | Role |
| :--- | ---: | ---: | :--- |
| `ikc_exl3_verify.h` | `27,101` | `546` | Public `ikc5_` / `IKC5_` API, structs, constants, status codes (C99 + C++17 clean) |
| `ikc_exl3_verify.c` | `75,511` | `2,152` | Freestanding zero-heap, zero-`libm`, zero-`libc` ISO C99 implementation |
| `test_ikc_exl3_verify.c` | `41,845` | `926` | Hosted test suite (`6` suites, `4,096` assertions + negative controls) |
| `README.md` | see `stat` | — | Clean-room audit note, `[MODEL_ASSUMPTION]` table, wire layouts, verification log |

---

## Module Summary

### 1. Clean-Room `WHT128` (`IKC5_WHT_N = 128`)
- `ikc5_wht128_butterfly_f64`: 7-stage butterfly (`stride = 1,2,4,8,16,32,64`), aliasing-safe (`in == out`), exact unnormalized `H_128 * x` (`WHT(WHT(x)) == 128 * x`) or orthonormal `(H_128 / sqrt(128)) * x` via exact binary64 constant `0x3fb6a09e667f3bccULL` (zero `libm`).
- `ikc5_wht128_naive_ref_f64`: Direct `O(N^2)` Sylvester parity oracle `(-1)^popcount(i & j)`.
- `ikc5_wht128_unpack_sign_bits` & `ikc5_wht128_apply_signed_f64`: Strict `{-1, +1}` `suh` (pre-sign) / `svh` (post-sign) glue.
- `ikc5_wht128_check_involution_f64`: Reports exact `max_i |WHT(WHT(x))[i] - 128*x[i]|`.
- Rejects `NULL`, `NaN`, `Inf`, and invalid signs fail-closed (`0xA5` sentinel untouched).

### 2. Parameterized `EXL3 (mul1)` `16x16` Tile Reference & Fused Slices
- `ikc5_exl3_validate_cfg`: Accepts strictly `codebook_id == 0` (`IKC5_EXL3_CB_MUL1`); rejects `MCG` (`1`), `3INST` (`2`), unknown IDs, even `mul_const`, out-of-range `state_bits` (`8..16`), `out_mant_bits` (`1..16`), or non-positive/non-finite `scale`.
- `ikc5_exl3_pack_tile16x16_u8` / `unpack_tile16x16_u8`: Exact LSB-first `2..8 bpw` round-trip (`64..256 B` per `256`-element tile), pre-validating all symbols before writing output.
- `ikc5_exl3_pack_tile16x16_frac` / `unpack_tile16x16_frac`: Variable-step `1.50..8.00 bpw` (`bpw_x100` in `[150..800]`, explicitly covering `150`, `200`, `250`, `300`, `312`, `365`, `400`, `417`, `500`, `600`, `700`, `800`), matching integer pack byte-for-byte when `total_bits = 256 * bpw`.
- `ikc5_exl3_mul1_decode_sym_f64` / `decode_tile16x16_f64`: Sliding `state_bits` trellis update + modulo-`2^32` odd-multiplier hash + UB-free two's-complement signed extraction in `k`-tile-major `[row_k * 16 + col_n]` order.
- `ikc5_exl3_validate_fused_slices`: Validates `QKV` (3 slices), `gate+up` (2 slices), or plain (1 slice) alignment and computes `svh_offset` / `tile_col_offset`, rejecting zero/misaligned/non-zero-trailing slices and overflow.
- `ikc5_exl3_tile16x16_gemm_f64`: Pure FP64 `C[M,16] = A[M,16] @ W[16,16]` oracle for `row=1` vs `row=M` tile parity checks.

### 3. MoE `MUL_MAT_ID` `src[2]` Safe Bounds & Index Validation
- `ikc5_validate_mul_mat_id_src2`:
  - Validates `M, top_k, E, K, N`, alignments, power-of-two `weight_align_bytes`, non-overlapping `src[2]` row stride (4-byte aligned, byte-by-byte LE read — never triggers unaligned load UB), overflow-safe slab byte requirements.
  - Catches OOB expert ID (`>= E` -> `IKC5_ERR_OOB_EXPERT`), negative expert ID (`< 0` -> `IKC5_ERR_NEG_EXPERT`, with optional strict `-1` sentinel mode), and duplicate `(token, expert)` hazards (`IKC5_ERR_DUP_TOKEN_EXPERT`, using caller-owned bitset in `O(1)` when `>= 2*ceil(E/8)` bytes or zero-heap `O(top_k^2)` fallback when `seen_scratch == NULL`).
  - Reports `bad_token`, `bad_slot`, `bad_expert_id`, `duplicate_count`, `masked_count`, `active_pairs`, `unique_experts_used` (when bitset provided), and `required_*_bytes`.
- `ikc5_validate_mul_mat_id_dst_map`: Catches duplicate `(token, slot) -> dst_row` overwrite collisions (`IKC5_ERR_DST_COLLISION`), OOB, and negative indices.

### 4. `K8V4` / `KRQ1` KV Page Descriptor & `DFlash-2` / `DBlaze` 4-Tap Draft ABI

**KV Page Wire Layout (`IKCKVP1\0`, `96 B`, explicit little-endian + CRC32C):**
- `[0..8)` magic `"IKCKVP1\0"`, `[8..92)` 21 `uint32_t` LE fields (`version=1`, `format`, `flags`, `layer_id`, `page_id`, `num_kv_heads`, `head_dim`, `page_tokens`, `group_size`, `valid_tokens`, `k_bits`, `v_bits`, `scale_elem_bytes`, `k_data_offset`, `k_scale_offset`, `k_zero_offset`, `v_data_offset`, `v_scale_offset`, `v_zero_offset`, `page_total_bytes`, `reserved=0`), `[92..96)` CRC32C over `[0..92)`.
- Enforces CRC32C before parsing fields, 16-byte alignment on `k_data`/`v_data`, `scale_elem_bytes` alignment on active aux regions, zero offsets for inactive flags, `valid_tokens <= page_tokens`, unknown-flag rejection, slab bounds, and full pairwise non-overlap across all 6 regions.
- `K8V4` sizing transparency (verified by `ikc5_kv_page_metrics`):
  - Payload-only (`k=8b, v=4b`, no scales): `0.75 B/elem` = **`0.375× FP16`** (matches `spec_multigpu_fleet_6x_b70_2027.md:211`).
  - `K` scaled (`group_size=32, FP16 scale`), `V` unscaled: `K=1.0625 B, V=0.50 B` → **`0.78125 B/elem`** (`0.390625× FP16`, matches `spec_b70_doctor_and_never_oom.md:1339`).
  - Both `K` and `V` scaled (`group_size=32, FP16 scale`): `K=1.0625 B, V=0.5625 B` → **`0.8125 B/elem`** (`0.40625× FP16`).

**4-Tap Draft ABI Wire Layout (`IKCD4T1\0`, `80 B`, explicit little-endian + CRC32C):**
- `[0..8)` magic `"IKCD4T1\0"`, `[8..76)` 17 `uint32_t` LE fields (`version=1`, `drafter_kind` ∈ `{DFLASH2, DBLAZE, DBLAZE_P8, GENERIC_4TAP}`, `flags`, `target_num_layers`, strictly ascending `tap_layers[4]`, `hidden_dim`, `draft_block_size`, `max_batch_gate`, `tap_dtype`, `tap_stride_bytes`, `lm_head_vocab`, `lm4_ple_active`, `conf_gate_x1000`, `reserved=0`), `[76..80)` CRC32C over `[0..76)`.
- Non-fatal advisory warnings: `IKC5_DRAFT_WARN_LM4_PLE_DFLASH2` (`xe-serve #106` `-30%` accept pitfall), `IKC5_DRAFT_WARN_MOE_TREE_FANOUT` (`PlateauTree` MoE fanout guard), `IKC5_DRAFT_WARN_HIGH_BATCH_GATE` (`max_batch_gate > 4`).

### 5. `row=1` vs `row=M` Speculative-Verify Argmax-Flip Contract Checker
- `ikc5_check_verify_parity_f32` & `ikc5_check_verify_parity_batch_f32`:
  - Computes exact FP64 top-1/top-2 (strictly lowest-index tie-breaker), `margin_row1`, `margin_rowm`, `rowm_gap_on_row1_top1 = z_M[top1_M] - z_M[top1_1]`, `max_abs_logit_diff`, and local IEEE-754 ULP bound `max(abs_margin_tol, rel_ulp_mult * ulp(max(|top1_1|, |top1_M|), verify_dtype))`.
  - Scans all vocab entries to detect whether casting `row=1` logits to FP16 or BF16 itself overflows, ties, or flips `top1` (`fp16_cast_would_flip_or_tie`, `bf16_cast_would_flip_or_tie`).
  - Fail-closed flip classes: `NONE_STABLE`, `NEAR_TIE_STABLE`, `QUANT_COLLAPSE`, `NEAR_TIE_EXACT`, `NEAR_TIE_PRECISION`, `HARD_DIVERGENCE` (always `passed = 0`), `NON_FINITE` (always `IKC5_ERR_NON_FINITE`, `passed = 0`).

---

## `[MODEL_ASSUMPTION]` Table (Non-Vendor / Synthetic Parameters)

| Item | Value / Convention in This Kit | Status |
| :--- | :--- | :--- |
| `IKC5_EXL3_SYNTH_MUL1_CONST` | `0x9E3779B1u` (public golden-ratio odd constant) | **`[MODEL_ASSUMPTION]`** — synthetic demo fixture only; NOT an ExLlamaV3 constant |
| `IKC5_EXL3_SYNTH_STATE_BITS` / `MANT_BITS` / `SCALE` | `16` / `12` / `2^-11` | **`[MODEL_ASSUMPTION]`** — synthetic signed two's-complement map (no Gaussian LUT/erf) |
| Fractional `bpw_x100` framing | `total_bits = ceil(256 * bpw_x100 / 100)`, cumulative floor step widths | **`[MODEL_ASSUMPTION]`** — generic clean-room bit-packing reference |
| `WHT128` packed sign-bit polarity | `bit=0 -> +1`, `bit=1 -> -1`, LSB-first `uint32_t[4]` | **`[MODEL_ASSUMPTION]`** — documented polarity convention |
| `IKC5_KV_FMT_KRQ1` | Generic `2..8` bpw K/V + optional scale/zero offsets (`IKCKVP1\0`) | **`[MODEL_ASSUMPTION]`** — vendor-neutral descriptor; does NOT encode private `xe-serve` `KRQ1` internals |
| `IKC5_DRAFT_4TAP` (`IKCD4T1\0`) | 4 ascending layer taps + `max_batch_gate=4` warning threshold | **`[MODEL_ASSUMPTION]`** — portable ABI envelope; `B<=4` warning aligns with `BACKLOG_2027.md` `K8` |
| `rel_ulp_mult` (parity checker) | `2.0` in tests | **`[MODEL_ASSUMPTION]`** — caller-configurable margin multiplier |
| GPU Silicon Receipts | None executed in this CPU kit | **`N/A`** — no Arc `B70`/`B580`/`B50`/`B60`/`B65 Super` benchmark claims made |

---

## Verification Commands & Observed Outputs

Verified with `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` on Linux x86-64 (temporary binaries removed afterward):

```sh
# 1. Freestanding zero-heap / zero-libm / zero-libc proof (-O0, -O2, -O3)
gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
    -Wstrict-prototypes -Wmissing-prototypes -Werror -ffp-contract=off \
    -ffreestanding -fno-stack-protector -O2 -c ikc_exl3_verify.c -o /tmp/ikc5_o2.o
nm -u /tmp/ikc5_o2.o
size /tmp/ikc5_o2.o

gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
    -Wstrict-prototypes -Wmissing-prototypes -Werror -ffp-contract=off \
    -ffreestanding -fno-stack-protector -O0 -c ikc_exl3_verify.c -o /tmp/ikc5_o0.o
nm -u /tmp/ikc5_o0.o

gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
    -Wstrict-prototypes -Wmissing-prototypes -Werror -ffp-contract=off \
    -ffreestanding -fno-stack-protector -O3 -c ikc_exl3_verify.c -o /tmp/ikc5_o3.o
nm -u /tmp/ikc5_o3.o
size /tmp/ikc5_o3.o

# 2. ASan + UBSan test runs at -O0, -O2, -O3 (no -lm)
for opt in -O0 -O2 -O3; do
  gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
      -ffp-contract=off -fsanitize=address,undefined "$opt" \
      ikc_exl3_verify.c test_ikc_exl3_verify.c -o /tmp/test_ikc5
  /tmp/test_ikc5
done

# 3. C++17 header + extern "C" link check
printf '#include "ikc_exl3_verify.h"\n#include <cassert>\nint main(){ uint8_t m[9]={49,50,51,52,53,54,55,56,57}; assert(ikc5_crc32c(0u,m,9u)==0xE3069283u); return 0; }\n' \
  | g++ -x c++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -I. - -x none /tmp/ikc5_o2.o -o /tmp/ikc5_cpp_link
/tmp/ikc5_cpp_link
```

### Observed Outputs
- **`nm -u` at `-O0`, `-O2`, `-O3`:** *(completely empty — `0` undefined symbols)*
- **`size` (`-O2`):** `text = 16103`, `data = 0`, `bss = 0`, `dec = 16103` (`0x3ee7`)
- **`size` (`-O3`):** `text = 20704`, `data = 0`, `bss = 0`, `dec = 20704` (`0x50e0`)
- **ASan + UBSan (`-O0` / `-O2` / `-O3`):** `SUMMARY: tests=6 checks=4096 failures=0` (all 3 optimization levels)
- **`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` header + link check:** `CPP17_LINK_OK`
- **Heap-macro poison compile (`-Dmalloc=FORBIDDEN -Dcalloc=FORBIDDEN -Drealloc=FORBIDDEN -Dfree=FORBIDDEN`):** `POISON_AND_NM_EMPTY_OK`
- **Code-only forbidden-token scan (comments stripped):** `ikc_exl3_verify.h hits: []`, `ikc_exl3_verify.c hits: []`
- **Exhaustive FP16 cross-check vs Python `struct.pack('<e', f)`:** `65536/65536` roundtrip + `20000/20000` RNE exact match

---

## Integration Notes (`xe-serve` / `exl3xpu` / `llamAmpere` / `b-line` / `steve-b70s`)

1. **Supply verified `EXL3` constants at load time:** Populate `ikc5_exl3_mul1_cfg_t` with the audited format multiplier/scaling (with `is_synthetic_demo = 0`); keep `mcg` / `3inst` rejected fail-closed until explicitly specified.
2. **Gate MoE `MUL_MAT_ID` launches:** Run `ikc5_validate_mul_mat_id_src2` (and `ikc5_validate_mul_mat_id_dst_map` when using flattened output scatter) on non-contiguous `src[2]` strides to block `llamAmpere`-style `src[2]` collisions and duplicate overwrite hazards.
3. **Wire `K8V4`/`KRQ1` page headers & `row=1` vs `row=M` parity:** Persist the `96 B` CRC32C-guarded `IKCKVP1\0` header alongside paged slabs so `0.75` vs `0.78125` vs `0.8125 B/elem` scale/zero layouts are never confused, and run `ikc5_check_verify_parity_batch_f32` inside speculative CI gates to separate harmless near-tie precision flips from real `HARD_DIVERGENCE` bugs.
