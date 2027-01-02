# IKC v2 Ticket I4 Reference Kit — `IKC-Q-GGUF-Legacy` + `IKC-IQ4-NL` + `IKC-OCP-MX` / `NVFP4` (`MIT-0`)

Pure freestanding ISO C99 reference library, deterministic Python 3 stdlib binary vector packs (`IKCVEC2`), and host verification suite covering:

- **`IKC-Q-GGUF-Legacy`:** `Q4_K` (144 B/256w), `Q5_0` (22 B/32w), `Q5_1` (24 B/32w), `Q6_K` (210 B/256w), `Q8_0` (34 B/32w), `Q8_1` (36 B/32w + `d * sum(qs)` partial-sum check), exact `scale_min_k4` 6-bit packer/unpacker, and `Q4_K` -> MLX `group_size=32` affine `{scale, bias}` transform (`MLX#5131`: `scale = d*sc`, `bias = -(dmin*mn)`, 5.0 bpw FP16 metadata vs 4.5 bpw `Q4_K` / 16.0 bpw FP16).
- **`IKC-IQ4-NL`:** Canonical 16-entry `ikc_kvalues_iq4nl` table (`{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}`) and 18 B/32w FP64 decoder.
- **Planar SoA `soatile16`:** SoA 16-row tile packer/unpacker/FP64 decoder across all 7 GGUF/IQ4_NL formats (`32B`/`64B`-aligned planes, zero expansion when `rows % 16 == 0`, strict `0x00` tail rows when `rows % 16 != 0`, verbatim bit preservation incl. NaN payloads). This is an IKC-OCPMX-local planar SoA layout (`IKC_LO_LAYOUT_SOATILE16_PLANAR`), **not** canonical `xetile16_v0`.
- **`IKC-OCP-MX` & `NVFP4` (`128x4` scale interleave):** Explicit FP8 dialects (`E4M3FN`, `E4M3FNUZ`, `E5M2` — fail-closed rejection of `E4M3FNUZ` on `MXFP8` and `UE8M0` on `NVFP4`), `E2M1` FP4, `UE8M0` (`0x00 = 2^-127`, `0xFF = NaN`), `MXFP4`/`MXFP8`/`NVFP4` FP64 decoders, `128x4` swizzle packer/unpacker/verifier (2D & batched 3D), row-shuffle re-interleave (`FlashInfer#4087`), batched unaligned `B=3, M=17, K=256` (`FlashInfer#3604`), and MoE intermediate padding `K=2880 -> 2944` (`vllm-torchtpu#3895`).
- **`IKCVEC2` container parser:** Strict little-endian header + TOC + CRC32C validation rejecting bad magic, version, endian tag, truncation, trailing bytes, non-zero reserved bytes, and CRC mismatches.

**License:** `MIT-0` (`SPDX-License-Identifier: MIT-0`).

## Freestanding Guarantees

- `ikc_legacy_ocpmx.{h,c}` include **only** `<stddef.h>` and `<stdint.h>` (zero hosted headers, zero `malloc`/`calloc`/`realloc`/`free`, zero `libm`, zero `memcpy`/`memset` calls).
- Verified **`0` undefined symbols (`nm -u`)** under:
  - `gcc -std=c99 -O2 -ffreestanding -fno-stack-protector -c ikc_legacy_ocpmx.c`
  - `gcc -std=c99 -O3 -ffreestanding -fno-stack-protector -c ikc_legacy_ocpmx.c`
  - `clang -std=c99 -O2 -ffreestanding -fno-stack-protector -c ikc_legacy_ocpmx.c`
- Valid C++17 header inclusion under `g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror`.
- All error paths fail closed and leave caller output buffers unmodified.

## File Map

| File | Purpose |
| :--- | :--- |
| `arcane/include/runtime/ikc_legacy_ocpmx.h` | Pure freestanding ISO C99 / C++17 public header (namespaced `ikc_lo_*` enums/types, codecs, `soatile16`, `128x4`, `IKCVEC2`, enum bridge helpers). |
| `ikc_legacy_ocpmx.c` | Zero-heap, zero-`libm`, zero-libc implementation with strict overflow, aliasing, alignment, NaN, and padding checks. |
| `gen_vectors.py` | Pure Python 3 stdlib deterministic generator emitting `vectors/*.ikcvec` and `vectors/manifest.json`. |
| `test_ikc_legacy_ocpmx.c` | Host test suite executing exhaustive codec checks, adversarial unit/negative controls, and all 41 binary `IKCVEC2` cases (links `-lm` for test reference checks only). |
| `vectors/q_gguf_legacy_v2.ikcvec` | `IKCVEC2` pack (`pack_id=2`, 18 cases incl. 6 negative controls, `449,472 B`). |
| `vectors/ocp_mx_v2.ikcvec` | `IKCVEC2` pack (`pack_id=3`, 23 cases incl. 10 negative controls, `172,032 B`). |
| `vectors/manifest.json` | Checksums (`sha256`, `crc32c`), case inventory, and `[MODEL_ASSUMPTION]` tolerance envelopes (`16,806 B`). |

Total `vectors/` size: **`638,310 B` (`623.3 KiB`, strictly `< 1.5 MiB`)**.

## Verification Commands

```bash
# 1. Verify freestanding zero-undefined-symbol build (GCC & Clang)
TMP=$(mktemp -d)
gcc -std=c99 -O2 -ffreestanding -fno-stack-protector \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
    -c ikc_legacy_ocpmx.c -o "$TMP/lo_gcc.o" && test "$(nm -u "$TMP/lo_gcc.o" | wc -l)" -eq 0
clang -std=c99 -O2 -ffreestanding -fno-stack-protector \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
    -c ikc_legacy_ocpmx.c -o "$TMP/lo_clang.o" && test "$(nm -u "$TMP/lo_clang.o" | wc -l)" -eq 0

# 2. C++17 header check (from repo root; header lives in arcane/include/runtime)
printf '#include "ikc_legacy_ocpmx.h"\nint main(void){return (int)IKC_LO_OK;}\n' > "$TMP/hdr.cpp"
g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -Iarcane/include/runtime -c "$TMP/hdr.cpp" -o "$TMP/hdr.o"

# 3. GCC -O0 / -O2 / -O3 with ASan + UBSan (259,539 checks, 0 failures)
for OPT in -O0 -O2 -O3; do
  gcc -std=c99 $OPT -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
      -fsanitize=address,undefined ikc_legacy_ocpmx.c test_ikc_legacy_ocpmx.c -lm -o "$TMP/t"
  "$TMP/t" vectors
done

# 4. Clang -O0 / -O2 / -O3 (note: libclang_rt.asan is not installed in this VM)
for OPT in -O0 -O2 -O3; do
  clang -std=c99 $OPT -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
        ikc_legacy_ocpmx.c test_ikc_legacy_ocpmx.c -lm -o "$TMP/t_clang"
  "$TMP/t_clang" vectors
done
rm -rf "$TMP"

# 5. Regenerate deterministic vectors (verified byte-identical across runs)
python3 gen_vectors.py
```

## Honesty & `[MODEL_ASSUMPTION]` Notes

- **No vendor silicon receipts are claimed.** This is a host C99 / Python CPU reference kit only; all tolerance envelopes (`exact_int_no_fma`, `mlx_affine_f16`, `ocp_mx_cpu_ref`) are tagged `[MODEL_ASSUMPTION]` until calibrated against real GPU silicon runs.
- **Canonical `xetile16_v0` vs `soatile16`:** Canonical `xetile16_v0` lives in `spec/ikc/reference/ikc_xetile16.h` (specification: `spec/ikc/layouts/xetile16_v0.md`). The planar SoA layout in `ikc_legacy_ocpmx.h` is a separate, self-contained format renamed to **`soatile16`** (`ikc_lo_soatile16_{bytes,pack,unpack,dequant_f64}`, `IKC_LO_LAYOUT_SOATILE16_PLANAR`, `IKC_LO_OP_SOATILE16_REPACK`, `IKC_LO_SOATILE16_ROWS`, `IKC_LO_SOATILE_FLAG_STRICT_ZERO_PAD`) so it is never confused with canonical `xetile16_v0`. It provides 32 B/64 B plane alignment, zero expansion for `N % 16 == 0`, and strict zero-padded tail rows for `N % 16 != 0`.
- **Co-include & symbol namespacing:** `ikc_legacy_ocpmx.h` namespaces its public status/dtype/layout macros and float helpers under `ikc_lo_*` / `IKC_LO_*` so it co-includes cleanly with `spec/ikc/reference/ikc_core.h` and `spec/ikc/reference/ikc_xetile16.h` in both C99 and C++17 with zero symbol collisions.
- **Enum bridge helpers:** `ikc_lo_dtype_to_xetile16_type` maps `Q4_K->12`, `Q6_K->14`, `IQ4_XS->23`, `OCP_MXFP4->39`, `OCP_MXFP8->44` (canonical `spec/ikc/layouts/xetile16_v0.md`). `ikc_lo_dtype_to_ggml_type` maps `Q4_K->12`, `Q5_0->6`, `Q5_1->7`, `Q6_K->14`, `Q8_0->8`, `Q8_1->9`, `IQ4_NL->20`, `OCP_MXFP4->39`, `OCP_MXFP8->43` (GGML `arcane/include/loaders/ggml_types.hpp`). **MXFP8 differs across the two namespaces:** `44u` in canonical `xetile16_v0` vs `43u` in GGML; never interchange them. Both bridges fail closed on NULL or unsupported inputs and leave `*out_*` untouched.
- **Binary vectors not checked in:** `vectors/*.ikcvec` and `vectors/manifest.json` are generated on demand by `gen_vectors.py` (into a temporary directory in CI via `arcane/tests/test_wave13_ref_oracles.py`) and are never committed to the repository.
- **`128x4` scale swizzle:** Implements `[m_tile][k_tile][outer_m (32)][inner_m (4)][inner_k (4)]` matching FlashInfer CuTe-DSL documentation (`idx = m_tile * k_tiles * 512 + k_tile * 512 + outer_m * 16 + inner_m * 4 + inner_k`).
- **Clang sanitizer note:** `clang 18.1.3` passed `-O0`/`-O2`/`-O3` and freestanding `nm -u = 0` with zero warnings, while `ASan`/`UBSan` runtime execution was performed with `gcc 13.3.0` because `libclang_rt.asan` is not installed in this VM.
