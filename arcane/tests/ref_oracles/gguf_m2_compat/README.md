# M2 GGUF Compatibility Reference Oracle (`gguf_m2_compat_oracle_ref`)

Pure **ISO C99**, **MIT-0**, **zero-heap**, **zero-`libm`** reference oracle and synthetic compatibility verifier for **`M2`** (`BACKLOG_2027.md:70`).

- **Namespace:** `gm2_` / `GM2_` (cleanly isolated from engine and sibling `scratch/` modules)
- **Dependencies:** `<stddef.h>`, `<stdint.h>`, `<string.h>` only (no `libm`, no `stdlib`, no `stdio` inside `gguf_m2_compat.{h,c}`)
- **Compiled binaries:** Removed after verification (source + docs only)

---

## 1. Files & Verified Sizes

| File | Bytes | Role |
| :--- | ---: | :--- |
| `gguf_m2_compat.h` | `23,849` | Public MIT-0 C99 API, type traits table, error/warning enums, and `[MODEL_ASSUMPTION]` block-layout notes |
| `gguf_m2_compat.c` | `45,641` | Zero-heap implementation (`n_dims=4` collapse + batch GU audit, IEEE-754 helpers + dequantizers, BF16 cliff detector, alias normalizer) |
| `test_gguf_m2_compat.c` | `46,577` | Test suite using independent `<math.h>` `ldexp()` FP64 oracle (linked only into test binary) |
| `README.md` | *(this doc)* | Verification record, `[MODEL_ASSUMPTION]` audit table, and `steve-b70s` M2 integration checklist |

---

## 2. Verified Citations (Local Workspace Docs Only)

All facts cited as *verified* come strictly from local workspace files read Jan 2, 2027:

- **`BACKLOG_2027.md:70` (`M2`):** `bartowski MiniCPM-o 5.5` has `673` `n_dims=4` tensors + `6` GU mismatches; `I8=24`, `Q2_0=42`, `PTQ1_0=143` across ecosystem; `llama.cpp#33940` (`ple_conv1d` BF16 `10–13x` cliff); aliases `minicpmo5` ↔ `minicpmo5_5` (+ warn missing `rope.section_order=zyxt`), `glm5next` ↔ `glm5-next`, `gemma4_assistant` ↔ `gemma4-assistant`.
- **`scratch/b580_tp2_presets/tp2_fit_calc.py:783`:** *"Wave 8 bartowski audit: 673 nd=4 tensors + 6 MoE blk.{1,2,3,4,5,7} Q4_K/Q5_K mismatches + beta-first ssm_beta_alpha."*
- **`research/spec_quick_model_wins.md`:** `Q2_0 = 42` (`QK2_0=64`, `18 B`, `2.25 bpw`, FP16 `d` + `qs[16]`), `I8 = 24` (`blck_size=1, type_size=1`), `llama.cpp#33940` (`B70` `13x` cliff), `llama.cpp#34322` (`B50` `1,319x` op cliff on `ple_conv1d` / `ssm_beta_alpha`), `llama.cpp#35686` (`minicpmo5` → `minicpmo5_5`, `zyxt`).
- **`research/spec_gguf_security_and_quant_safety.md`:** `GGML_TYPE` trait table (`Q5_1=7 -> IKC=22`, `Q8_0=8`, `IQ4_NL=20`, `I8=24`, `BF16=30`, `TQ1_0=34` `(256, 54 B)`, `TQ2_0=35` `(256, 66 B)`, `MXFP4=39` `(32, 17 B)`, `NVFP4=40` `(64, 36 B)`, `Q2_0=42` `(64, 18 B)`), `PolyStrata#841` trailing-singleton collapse, `F06`/`F21`–`F26` safety gates, `glm5next` → `glm5-next` (`#27773`), `gemma4_assistant` → `gemma4-assistant` (`mtp.*` → `nextn.*`).
- **`research/spec_ikc_v2_and_api_conformance.md:116`:** `IKC_DTYPE_I8 = 4`.

---

## 3. Modules Implemented

1. **Type Traits, `n_dims=4` Collapse & GU Mismatch Batch Audit:**
   - Pure C99 `uint64_t` overflow-checked `gm2_checked_tensor_nbytes()` (no `__int128`, `GM2_MAX_ELEMS_CAP = 1ULL << 42`).
   - Collapses trailing singleton dims (`[R, C, 1, 1]` → `eff_dims=2`, `[H, 1, 1, 1]` → `eff_dims=1`), **preserves interior `1`s** (`[4, 1, 8192, 1]` → `eff_dims=3`), preserves true 4D shapes (`eff_dims=4`), fails closed on `n_dims == 0` / `> 4`, zero/negative dims, unused dims `!= 1`, misaligned `ne[0]`, removed IDs `4`/`5`, and `actual_nbytes != expected_nbytes` (catches legacy group-128 `Q2_0` spoof).
   - `gm2_check_type40_collision()` catches `llama-modchip` / `fractal` hijacking `NVFP4 (40)` and byte-size mismatches.
   - `gm2_check_q2_0_hadamard_flag()` blocks Bonsai-2 Hadamard-flagged `Q2_0` on plain loaders (`Agnes-3.1-Pro 46G` is plain).
   - `gm2_audit_tensor_batch()` uses a 2 KiB stack Bloom filter + exact `memcmp` check to reject duplicates with zero heap, audits synthetic `673` `n_dims=4` tensors + `6` MoE `blk.{1,2,3,4,5,7}` `Q4_K`/`Q5_K` gate/up mismatches (same shape + mixed dtype → `fused_allowed=0` + `GM2_WARN_GU_DTYPE_MISMATCH_SEPARATE`; different shape → fail-closed `GM2_ERR_GU_SHAPE_MISMATCH`).
   - Explicit GGML → IKC bridge (`gm2_ggml_to_ikc_dtype`: `Q5_1=7 -> 22`, `I8=24 -> 4`).
2. **Exact Reference Dequantizers (Write-After-Full-Validation, `0xA5` Sentinel Preserved):**
   - Pure bit-exact IEEE-754 binary16 → binary64/binary32 (rejecting `±0.0`, subnormals, `±Inf`, and `NaN` fail-closed) and exact BF16 → F32 / checked RNE BF16 → F16 (rejecting overflow `> 65504`, subnormals `< 2^-14`, `NaN`, `Inf`).
   - `gm2_q8_0_is_zero_scale_payload()` (`F06`: flags `d ∈ {0x0000, 0x8000}` with non-zero `qs[]`).
   - `gm2_dequant_i8_raw()` (`GGML_TYPE_I8 = 24`, 1 B/elem signed, no scale).
   - `gm2_dequant_i8_sym_block()` / `_rows()` (`34 B / 32 elems`, `[MODEL_ASSUMPTION]` — see §5).
   - `gm2_dequant_q2_0_block()` / `_rows()` (`18 B / 64 elems`, `[MODEL_ASSUMPTION]` — see §5).
   - `gm2_dequant_tq1_0_block()` (`54 B / 256 elems`, `[MODEL_ASSUMPTION]` — see §5).
   - `gm2_dequant_ptq1_0_block()` (`54 B / 256 elems`, `[MODEL_ASSUMPTION]` — gated by `allow_assumed_layout` returning `GM2_ERR_ASSUMED_LAYOUT_BLOCKED` when `0`!).
   - All multi-block routines pre-validate every block scale before writing output; base-3 routines reject `qs >= 243` and `qh >= 81` before writing output.
3. **`ple_conv1d` BF16 `MUL_MAT` Cliff Detector (`#33940` / `#34322` / `F21`):**
   - Flags `BF16 (30)` `ple_conv1d.weight`, `.conv1d.weight`, `ssm_beta_alpha.weight`, `ssm_a`, `ssm_dt.bias`, `*_norm.weight`, `.norm.weight` → unconditional value-converting `F32` promotion.
   - Flags odd/small batched BF16 (`ne[0] <= 16 && n_elems <= 2^20`, or `ne[2] > 1 && ne[0] <= 64`) → `F16_IF_IN_RANGE`, resolved concretely by `gm2_detect_bf16_cliff_with_data()` (`1e10`, `NaN`, `Inf`, or subnormal `< 2^-14` falls back to `F32`).
   - Clean negatives: `ple_conv1d` in `F16`/`F32`, `ple_value [2048, 2048]` BF16, and standard dense BF16 `[4096, 11008]`.
4. **Bidirectional Architecture Alias Normalizer & Structural Fingerprint Table:**
   - `minicpmo5` ↔ `minicpmo5_5` (`clip.projector_type`, requires `v.blk.26.` + `27` layers + `scale_factor ∈ {4, 16}` + `clip` or unset; paired with `qwen35moe` warns and defaults missing `rope.section_order` to `"zyxt"`, hard-fails on conflict `!= "zyxt"` or `rope.dimension_sections len != 4`).
   - `glm5next` ↔ `glm5-next` (`general.architecture`, `block_count` read as `uint64_t` in `[1, 128]`, rejects mixed `glm5next.*` + `glm5-next.*` prefixes, checks `expert_count > 0`, `1 <= expert_used_count <= expert_count`, KDA/MLA metadata, `blk.0.`).
   - `gemma4_assistant` ↔ `gemma4-assistant` (`general.architecture`, requires exclusive `nextn.*` XOR `mtp.*` namespace, remaps `mtp.* -> nextn.*` with warning, checks `block_count ∈ [1, 16]`, non-adapter, matching target `embedding_length` & `vocab_size`).
   - Strict identifier validation (`[A-Za-z0-9._-]`, bounded length) rejects null, empty, overlength, embedded NUL, whitespace, control/ANSI bytes, slashes, and shell/punctuation injection characters.

---

## 4. Build, Test & Zero-Heap `nm -u` Proof

Environment: `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0`, `/usr/bin/nm`.

```bash
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -c gguf_m2_compat.c -o gguf_m2_compat.o
nm -u gguf_m2_compat.o
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -Wshadow -fsanitize=address,undefined \
    gguf_m2_compat.c test_gguf_m2_compat.c -lm -o test_gguf_m2_compat
./test_gguf_m2_compat
rm -f gguf_m2_compat.o test_gguf_m2_compat
```

### Exact `nm -u gguf_m2_compat.o` Output

```text
                 U memcmp
                 U __stack_chk_fail
                 U strlen
```

Zero `malloc`, `calloc`, `realloc`, `free`, `strdup`, or `libm` symbols.

### Test Suite Results

```text
=== M2 GGUF Compatibility Reference Oracle Test Suite ===
  [PASS] test_type_traits_and_ikc_bridge
  [PASS] test_ndims4_collapse_and_fail_closed
  [PASS] test_bartowski_673_batch_and_6_gu_mismatches
  [PASS] test_fp16_scales_and_i8_dequant
  [PASS] test_q2_0_dequant_vs_oracle
  [PASS] test_tq1_0_and_ptq1_0_dequant_vs_oracle
  [PASS] test_bf16_cliff_detector
  [PASS] test_alias_table_and_fingerprints
Summary: 8 tests, 262186 assertions, 0 failures
```

- Covers all `65,536` IEEE-754 binary16 encodings against `<math.h>` `ldexp()` FP64 oracle (bit-exact `memcmp`).
- Covers all `256` `int8` codepoints including `-128` (`0x80`), all `256` packed `Q2_0` byte patterns (`4^4` code tuples) plus full `640`-wide `180 B` row, all `243` valid `qs` (`0..242`) + `81` valid `qh` (`0..80`) ternary base-3 codepoints, and rejection of all invalid `qs` (`243..255`), `qh` (`81..255`), and `11` bad FP16 scales (`±0.0`, `±subnormals`, `±Inf`, `±qNaN`, `sNaN`) leaving `0xA5` sentinels untouched.
- Zero compiler warnings (including `-Wpedantic -Werror -Wshadow`) and zero ASan/UBSan findings.

---

## 5. `[MODEL_ASSUMPTION]` Block-Layout Notes

Upstream `ggml-quants.c` and PrismML `PTQ1_0` C headers are **NOT** mounted in this workspace. Every unmounted wire detail below is explicitly tagged `[MODEL_ASSUMPTION]` in both `gguf_m2_compat.h` and `GM2_TYPE_TABLE[].is_assumed_layout = 1`:

| Quant / Function | Locally Verified | `[MODEL_ASSUMPTION]` (Must Verify Against Live Upstream) |
| :--- | :--- | :--- |
| **`I8` scaled (`gm2_dequant_i8_sym_block`)** | `GGML_TYPE_I8 = 24` is raw unquantized `int8` (`1 B/elem`, no scale); `GGML_TYPE_Q8_0 = 8` is `34 B / 32 elems` (`f16 d` + `int8[32]`). | Treats generic symmetric-scaled `I8` block as identical to verified `Q8_0` (`d` LE at `[0..1]`, `int8 qs[32]` at `[2..33]`). **Never** route `type 24` into `Q8_0`! |
| **`Q2_0` (`GGML_TYPE_Q2_0 = 42`)** | ID `42`, `QK2_0 = 64`, `18 B` (`2.25 bpw`), scale-first (`f16 d` at `[0..1]`, `qs[16]` at `[2..17]`). | Exact bit-lane unpack order and zero-point offset: modeled as sequential LSB-first `(qs[j/4] >> (2*(j%4))) & 3` with signed level `code - 2 ∈ {-2, -1, 0, +1}`. Confirm vs mounted `ggml-quants.c` `dequantize_row_q2_0` (e.g. sequential vs split-quarter layout, `-2` vs `-1.5` vs `-1` offset). |
| **`TQ1_0` (`GGML_TYPE_TQ1_0 = 34`)** | ID `34`, `blck_size = 256`, `type_size = 54 B` (`1.6875 bpw`). | Exact field order and base-3 digit ordering: modeled as scale-last `qs[48]` (5 trits/byte, `0..242`) + `qh[4]` (4 trits/byte, `0..80`) + `f16 d` at `[52..53]`, trit `(byte % 3) - 1`. Note `log2(3) ≈ 1.585` bpw payload only; `54 * 8 / 256 = 1.6875` bpw with scale & byte rounding. |
| **`PTQ1_0` (PrismML ID `143`)** | Distinct ID `143` (not `TQ1_0 = 34`), ternary pack referenced by PrismML Bonsai checkpoints. | Block size, byte size (`52 B` = `1.625 bpw` vs `54 B` = `1.6875 bpw` vs `128`-elem group), field order, and scale encoding are **unmounted**. Modeled as scale-first `f16 d` at `[0..1]` + `qs[48]` + `qh[4]` (`54 B / 256`). **Gated fail-closed** (`GM2_ERR_ASSUMED_LAYOUT_BLOCKED`) unless caller explicitly passes `allow_assumed_layout = 1`. |

---

## 6. `steve-b70s` M2 Integration Checklist

- [ ] **Cross-check `[MODEL_ASSUMPTION]` layouts live:** Diff `gm2_dequant_q2_0_block`, `gm2_dequant_tq1_0_block`, and `gm2_dequant_ptq1_0_block` against mounted mainline `ggml-quants.c` / PrismML `PTQ1_0` source before enabling in `b70_engine`. Keep `PTQ1_0 (143)` fail-closed until verified bytes land.
- [ ] **Verify real `Q2_0` header checks:** Confirm `Agnes-3.1-Pro 46G` shard 1 passes `ne[0] % 64 == 0`, `nbytes == (n_elems / 64) * 18`, and carries no Hadamard flag; reject legacy group-128 `type=42` and `llama-modchip`/`fractal` `type=40`.
- [ ] **Keep `I8 (24)` and `Q5_1 (7)` namespaces isolated:** Verify `type_traits[24]` reads `1 B/elem` unquantized (never `Q8_0 (8)` `34 B`), and map `GGML_TYPE_Q5_1 (7) -> IKC_DTYPE_Q5_1 (22)`.
- [ ] **Wire `n_dims=4` trailing-singleton canonicalizer + independent `gate`/`up` dispatch:** Keep interior `1`s (e.g. `ple_conv1d [4, 1, 8192]`); on `bartowski MiniCPM-o 5.5`, disable fused identical-dtype `gate+up` specifically on the 6 mixed `blk.{1,2,3,4,5,7}` `Q4_K`/`Q5_K` MoE pairs (separate matmuls) and hard-reject shape mismatches.
- [ ] **Enable value-converting `BF16 -> F32/F16` promotion at load:** Never relabel `BF16 (30)` as `F16 (1)`. Assert zero `ple_conv1d`, `conv1d`, or `ssm_beta_alpha` tensors remain `BF16` post-load; verify `ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M` vs `UD-Q4_K_XL` `tg128` ratio `>= 0.85x` on `1x B70` (no `8,192 x 5 = 40,960` oneDNN exec spike).
- [ ] **Wire structural alias table + `zyxt` warning:** Accept `minicpmo5 -> minicpmo5_5` (with 27L SigLIP + `scale_factor ∈ {4,16}` fingerprint), default missing `qwen35moe.rope.section_order` to `"zyxt"` with `WARN` (reject explicit `!= "zyxt"`), accept `glm5next -> glm5-next` (no mixed prefix), and accept `gemma4_assistant -> gemma4-assistant` (`nextn.*` XOR `mtp.*`, matching target dims).
- [ ] **Run `Dell T2` validation matrix:** Verify `bartowski MiniCPM-o 5.5` loads cleanly, run 6-cell OCR + dense-table pairing parity across OpenBMB/Bartowski/Xylolabs, and keep `LCO-*` / `LES 2.0` explicitly rejected.
