# `k10_gpu_grammar_sampler_ref` — Pure ISO C99 MIT-0 Reference Oracle (`K10`)

Standalone, zero-heap, zero-`libm`, freestanding ISO C99 reference oracle for **`K10`: Zero-D2H GPU Grammar Bitmask + Sparse Penalties + Deterministic Top-64 `516 B` D2H Readback** (`BACKLOG_2027.md:99`).

Uses a clean, collision-free `k10s_` / `K10S_` namespace with zero symbol or struct overlap with `scratch/dmtp_gumbel_sampler_ref/ref_gpu_sampler.h` (`GpuBitmaskBuffer`, `SparseLogitMod`, `SamplerRowParams`, `SamplerReadback516`, `FLAG_*`, `SPARSE_FLAG_*`, `MODE_*`, `SortRec`).

- **License:** MIT-0 (`SPDX-License-Identifier: MIT-0`)
- **Dependencies:** `<stddef.h>`, `<stdint.h>`, `<limits.h>` only (no `<math.h>`, `<stdlib.h>`, `<string.h>`, `<stdio.h>`).

---

## Files & Sizes

| File | Bytes | Lines | Role |
| :--- | ---: | ---: | :--- |
| `k10_gpu_sampler.h` | `8,726` | `213` | Public `k10s_` / `K10S_` API, constants, packet layout & status enum (C99 + C++17 clean) |
| `k10_gpu_sampler.c` | `21,521` | `645` | Freestanding zero-heap, zero-`libm` oracle implementation |
| `test_k10_gpu_sampler.c` | `43,601` | `993` | Test harness with independent `malloc`+`qsort` full-vocab CPU oracle, stress & negative matrix |
| `README.md` | see `stat` | — | Spec summary, `nm -u` proof, `[MODEL_ASSUMPTION]` estimates & `steve-b70s` checklist |

---

## Contract & `516 B` Little-Endian D2H Packet Layout

- **Vocab limit:** `1 .. 262,144` (`K10S_MAX_VOCAB`), LSB-first packed byte bitmask `<= 32,768 B` (`32 KiB`, `K10S_MAX_BITMASK_BYTES`). Trailing bits `>= vocab_size` in the final byte are ignored when validating non-emptiness.
- **Disallowed masking:** Exact IEEE-754 `-INFINITY` via bit pattern `0xFF800000u` (no `<math.h>`).
- **Sparse penalties / `logit_bias`:** Up to `4,096` entries (`K10S_MAX_SPARSE`), strictly ascending `token_id < vocab_size` (fail-closed on duplicate, unsorted, OOB, unknown flag bits, or non-finite `bias`). Global `rep_penalty` must be finite and strictly `> 0.0f`; `freq_penalty` and `presence_penalty` must be finite.
- **Canonical application order (allowed tokens only, exact IEEE-754 binary32 with `-ffp-contract=off`):**
  1. `repeat` (when `F_REPEAT && count > 0 && rep_penalty != 1.0f`): `(x > 0.0f) ? (x / rep_penalty) : (x * rep_penalty)`
  2. `freq` (when `F_FREQ && count > 0 && freq_penalty != 0.0f`): `x - ((float)count * freq_penalty)`
  3. `presence` (when `F_PRES && count > 0 && presence_penalty != 0.0f`): `x - presence_penalty`
  4. `bias` (when `F_BIAS`): `x + bias`
  5. Reject post-transform `NaN` (`K10S_ERR_NAN_LOGIT`) and canonicalize `-0.0f` (`0x80000000u`) to `+0.0f` (`0x00000000u`).
- **Deterministic Top-64 ranking:** Descending logit (`-0.0 == +0.0`), ties broken strictly by ascending `token_id`. Unused slots when `allowed_count < 64` are padded with `(token_id = 0xFFFFFFFFu, logit = 0xFF800000u)`.
- **Fail-closed guarantee:** Every error returns a non-zero `k10s_status_t` leaving destination buffers (packet, `logits_out`, `*out_allowed_count`, or `out_decoded`) completely untouched — including in-place `logits_in == logits_out` calls and `NaN` on masked-out tokens or post-transform overflow (`(+Inf) - (+Inf)`).

### SoA Wire Format (`K10S_PACKET_BYTES = 516 B`, little-endian)

| Byte Range | Size | Field |
| :--- | ---: | :--- |
| `[0 .. 255]` | `256 B` | `token_ids[0..63]` (`uint32_t` LE; `0xFFFFFFFFu` for unused slots) |
| `[256 .. 511]` | `256 B` | `logits[0..63]` (IEEE-754 binary32 LE; `0xFF800000u` for unused slots) |
| `[512 .. 515]` | `4 B` | `meta` (`uint32_t` LE: bits `0..7` = `valid_count`, bits `8..15` = `flags`, bits `16..23` = `version` (`1`), bits `24..31` = `0`) |

**Metadata `flags` (bits `8..15`):**
- `0x01` `K10S_META_FLAG_MASK_ENABLED`
- `0x02` `K10S_META_FLAG_SPARSE_APPLIED`
- `0x04` `K10S_META_FLAG_PADDED` (`valid_count < 64`)
- `0x08` `K10S_META_FLAG_TRUNCATED` (`allowed_count > 64`)
- `0x10` `K10S_META_FLAG_POS_INF_SEEN`
- `0x20` `K10S_META_FLAG_NEG_INF_ALLOW`

### Exact D2H Byte Ratio (Arithmetic, Not Silicon Benchmark)

- Against `BACKLOG_2027.md:99` baseline `600,000 B/tok` (`~600 KB`/tok, e.g. ~150K-vocab FP32 logits): `600,000 / 516 = 1,162.79x` (`~1,162.8x`, matching the backlog's rounded `1,160x`).
- Against full `262,144`-token FP32 logits (`1,048,576 B/tok`): `1,048,576 / 516 = 2,032.12x`.

---

## Verification & Zero-Heap / Zero-`libm` Proof

Tested with GCC `13.3.0` on Linux x86-64 (compiled binaries deleted after verification):

```sh
# 1. Freestanding compile + zero-symbol proof (no libc, no libm, no heap)
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -ffreestanding \
    -c k10_gpu_sampler.c -o k10_gpu_sampler.o
nm -u k10_gpu_sampler.o
size k10_gpu_sampler.o

# 2. Full test suite with ASan + UBSan (no -lm)
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -fsanitize=address,undefined k10_gpu_sampler.c test_k10_gpu_sampler.c \
    -o test_k10_gpu_sampler
./test_k10_gpu_sampler

# 3. Strict warning / O3 / O0 / C++17 header syntax checks
gcc -std=c99 -O3 -Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion \
    -Wstrict-prototypes -Wmissing-prototypes -ffp-contract=off -ffreestanding \
    -c k10_gpu_sampler.c -o k10_gpu_sampler_o3.o
gcc -std=c99 -O0 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    k10_gpu_sampler.c test_k10_gpu_sampler.c -o test_k10_gpu_sampler_o0
./test_k10_gpu_sampler_o0
echo '#include "k10_gpu_sampler.h"' | g++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I. -
```

### Observed Results

- **`nm -u k10_gpu_sampler.o`:** *(completely empty — `0` undefined symbols: zero `malloc`/`calloc`/`realloc`/`free`, zero `libm`, zero `libc`)* at both `-O2` and `-O3`.
- **`size k10_gpu_sampler.o` (`-O2`):** `text = 5,601 B`, `data = 0 B`, `bss = 0 B`, `dec = 5,601 B`.
- **Test suite:** `SUMMARY: tests=5 checks=799 failures=0` (passed under `-O2 -fsanitize=address,undefined` and `-O0`, zero warnings).
  1. `test_packet_layout_and_le_roundtrip`: exact offsets `0`/`256`/`512`/`516`, LE byte verification, `262143` (`0x0003FFFF`) LE check, guard bytes untouched past `516 B`, `600000 / 516` ratio check, stride-padded decode (`>516 B`).
  2. `test_full_vocab_262k_sparse_4096_parity`: full `262,144`-token vocab + `32,768 B` bitmask + `4,096` sparse entries (including masked-out high bait at token `12345`, ties, `-0.0`, `+0.0`, subnormals, boundary tokens `0`/`262143`) achieving **`0`-ULP `memcmp == 0`** vs independent `malloc`+`qsort` CPU reference (both masked and unmasked, fused and staged, out-of-place and in-place).
  3. `test_penalty_sign_and_order_semantics`: sign-flip `rep_penalty` (`>1` and `<1`, `+`/`-`/`+0`/`-0`), `freq`/`presence`/`bias`, `count == 0` bias-only, non-commutativity proof, underflow `-0.0 -> +0.0`, finite-input overflow to `±Inf` flagged cleanly.
  4. `test_tie_breaking_padding_and_edges`: `-0.0 == +0.0` ascending `token_id` tie-breaks in both orders, 100-way tie, allowed counts `1, 2, 17, 63, 64, 65`, all-`-Inf` allowed tokens, non-multiple-of-8 vocabs (`1, 3, 7, 9, 13`) ignoring trailing mask bits, `+Inf` ties.
  5. `test_fail_closed_negative_matrix`: `NULL`, bad vocab (`0`, `262145`, `0xFFFFFFFF`), truncated logits/bitmask/packet buffers, oversized bitmask (`32769`), all-zero & trailing-bits-only masks, qNaN/`-qNaN`/sNaN (including masked-out token), post-transform `(+Inf)-(+Inf)` `NaN`, invalid `rep`/`freq`/`pres`/`bias` (even when `F_BIAS` unset), `n_sparse = 4097`, duplicate/unsorted/OOB sparse IDs, unknown flags, and 18 tampered-packet decode checks — every case verified `0xA5` sentinel 100% untouched.

---

## `[MODEL_ASSUMPTION]` — Unmeasured Bandwidth & Latency Notes

> No Arc `B70` / `B580` / `B50` / `B60` GPU hardware measurements were taken for this CPU reference oracle. All figures below are analytical back-of-the-envelope estimates only and must NOT be cited as silicon receipts:

- **`[MODEL_ASSUMPTION]`** At PCIe 4.0 x16 practical payload BW (`~20–25 GB/s`, ignoring doorbell/fence latency), copying `600,000 B/tok` full FP32 logits takes `~24–30 µs` of transfer time vs `~20–26 ns` of wire time for `516 B` (doorbell/sync latency `~2–10 µs` dominates small D2H reads unless pipelined with async copy/regular cmdlists).
- **`[MODEL_ASSUMPTION]`** Host-side CPU penalty/grammar work on `150K–262K` logits is eliminated by the `<= 32 KiB` bitmask H2D upload (plus sparse entries `<= 4,096 * 16 B = 64 KiB` max). For `json_schema` / forced tool calls, the `K10` acceptance target of `<2%` decode overhead requires live `B70` + `B580` AB/BA measurement with grammar FSM mask generation included end-to-end.
- **`[MODEL_ASSUMPTION]`** `BACKLOG_2027.md:99`'s `"256-Bin TpGpuSampler"` GPU top-64 algorithm (e.g. radix/histogram selection in Xe2 SLM) is separate from this host reference oracle's sequential `O(V * K)` bounded-stack selection; both must agree `memcmp == 0` on the `516 B` packet.

---

## `steve-b70s` `K10` Integration Checklist

1. **Resolve wire layout once before coding GPU/host bridge:** Note that `scratch/dmtp_gumbel_sampler_ref/ref_types_and_rng.h` uses a header-first AoS `516 B` packet (`SamplerReadback516`), whereas this K10 oracle uses SoA (`256 B` token IDs + `256 B` FP32 logits + `4 B` meta). Pin one canonical `516 B` packet layout across `b70_engine` GPU kernels, host sampler, and `DMTP`/`D3Tree` before merge.
2. **GPU bitmask kernel (`logit_bitmask_f32`):** Pack grammar allowed mask LSB-first (`<= 32,768 B`, up to `262,144` vocab). Compile GPU kernels with strict non-FMA / exact FP32 rounding (`-cl-fp32-correctly-rounded-divide-sqrt` or explicit division semantics matching CPU IEEE-754) and verify empty mask fails closed before launching sampling.
3. **Sparse penalties / `logit_bias` pass:** Sort and deduplicate sparse entries ascending on CPU (or enforce fail-closed validation mirroring `k10s_validate_sparse`), cap at `4,096` entries (spill/fallback cleanly to full-vocab CPU path with explicit flag rather than silently truncating), preserve `x > 0 ? x / rep : x * rep`, and validate `NaN` both raw and post-transform.
4. **Canonical `-0.0f -> +0.0f` and tie-breaking:** Canonicalize `-0.0f` to `+0.0f` before histogram/radix bin indexing so GPU top-64 breaks `-0.0 == +0.0` ties strictly by ascending `token_id`.
5. **Padding & metadata flags:** Pad unused slots when `allowed_count < 64` with `(0xFFFFFFFFu, 0xFF800000u)`, record `valid_count` in meta bits `0..7`, and validate readbacks with `k10s_decode_packet_le` in debug/CI builds.
6. **CI parity & overhead gates (`K10` acceptance):**
   - Run automated `0`-ULP `memcmp == 0` parity test comparing GPU `516 B` D2H packet against `k10s_sample_top64_packet` on `262,144` vocab + `4,096` sparse stress vectors and edge masks (`1`, `63`, `64`, `65`, empty mask fail-closed, `NaN` fail-closed).
   - Benchmark live `json_schema` + forced tool-call decode on `bmg_g31` (`B70`) and `bmg_g21` (`B580`/`B50`/`B60`) confirming `<2%` overhead vs unconstrained decode (reporting native silicon only, no `--vram-cap` mixing).
7. **Reuse in `b70_engine` CPU fallback:** `k10_gpu_sampler.{h,c}` compiles cleanly under C99 and C++17 with zero heap and zero `libm`, so it can serve directly as the CI golden oracle and safe host fallback.
