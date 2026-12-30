# Issue #585 — Static Screening of Bit-Identical One-Shift FP4 Unpack in Arcane (Inkling & Muse)

Date: 2026-12-30
Scope: Static codebase screening only (zero production kernel or format changes).
Host: AI-5090 (Windows 11) — static audit across all `arcane/include/**` and `arcane/src/**` FP4/E2M1 unpack paths, plus exhaustive CPU bit-exactness verification.

## 1. Executive Summary

Compared to `xe-serve` #397 (where an E2M1 one-shift unpack candidate was weighed against MXFP8/LUT-heavy paths), Arcane's FP4 landscape across **Inkling-2-Mini** and **Muse Glimmer 1.5** is **inverted**:

1. **Inkling-2-Mini has two primary `ELIGIBLE_FOR_STANDALONE_SCREEN` hot NVFP4 unpack paths** (and zero MXFP8 paths anywhere in the repo). All routed experts in layers `blk.0..19` use `GGML_NVFP4` (`E2M1` 4-bit codes with `UE4M3` sub-block scales), and both active Xe2 DPAS backends currently unpack 4-bit codes to scaled IEEE-754 `half` via separate sign/magnitude shift+mask+OR expressions (19 bitwise vector/scalar ops per 8 codes):
   - **Priority 1 (ESIMD, Balanced/Speed, `M=2..512`):** `b70::nvfp4_dpas_m8::unpack_nvfp4_vnni_f16` in [`arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_m8.hpp`](../arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_m8.hpp) (lines 190–223; bit-twiddling at lines 201–205), also reused directly by [`arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_wide.hpp`](../arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_wide.hpp) (lines 117, 355, 361, 474).
   - **Priority 2 (SPMD SG16, Lossless 3-part BF16 XMX DPAS, `M=1..512`, `TP=1/2/4`):** `b70::nvfp4::detail::hpair<SH>` / `decode_b` in [`arcane/include/kernels/quant/xe2_nvfp4.hpp`](../arcane/include/kernels/quant/xe2_nvfp4.hpp) (lines 387–418).
2. **Muse Glimmer 1.5 has ZERO eligible paths for a float one-shift FP4 unpack:**
   - `muse_matrix_type_ok` in [`arcane/src/models/muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp) (lines 351–365) **does not accept `GGML_NVFP4`** (rejected at model load). Production Muse weights use `Q4_K`, `IQ4_XS`, `IQ3_S`, `IQ2_S`, `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16` (`NOT_E2M1_FP4`).
   - Opt-in global FP4 KV (`B70_MUSE_GLOBAL_KV_FP4=1`) uses `b70::muse::fp4kv::expand_nibbles` in [`arcane/src/models/muse_glimmer_fp4_kv.hpp`](../arcane/src/models/muse_glimmer_fp4_kv.hpp) (lines 198–208), which unpacks E2M1 directly into two's-complement **`int8_t`** units (`{0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}`) for `s8` XMX DPAS — not floating-point widening (`NOT_E2M1_FP4` for IEEE-754 float one-shift).
   - The generic `GGML_MXFP4` fallback permitted by `muse_matrix_type_ok` (line 355) routes through `launch_gemm` to `ggml_elem::mxfp4_code` in [`arcane/include/loaders/ggml_types.hpp`](../arcane/include/loaders/ggml_types.hpp) (lines 1516–1519), which uses the packed 32-bit immediate LUT `0xC8643210u >> (4u * (code & 7u))` (`ALREADY_LUT_OR_PAIRED`), and no production Muse checkpoint ships MXFP4 weights.
3. **Out-of-scope families (`OUT_OF_SCOPE_OTHER_FAMILY`, noted for completeness):** DeepSeek-V4.1 MXFP4 Balanced ESIMD DPAS (`xe2_dsv41_mxfp4_moe.hpp:663-680`), LFM3/dense NVFP4 DPAS (`xe2_gemv.hpp:3474-3487`), DeepSeek-V4.1 FP4 KV (`xe2_dsv41_kv_fp4.hpp:493-500,606`, `xe2_dsv41_attn.hpp:1078-1079`), and NemoChonk MXFP4 XeTile16 (`nemochonk_ops.hpp:201-203`) also perform multi-op shift/mask/OR E2M1 float unpacking and could be screened separately if those families become optimization targets.

## 2. Bit-Exactness Verification (All 16 E2M1 Codes & All 65,536 `uint16_t` Halfwords)

### 2.1 Why the one-shift trick is bit-identical to Arcane's current FP16 unpack

Arcane's `unpack_nvfp4_vnni_f16` (`xe2_nvfp4_moe_dpas_m8.hpp:201-205`) and `hpair<SH>` (`xe2_nvfp4.hpp:387-392`) convert each 4-bit E2M1 nibble `(s, e1, e0, m0)` into a raw IEEE-754 binary16 bit pattern `(s << 15) | (e1 << 11) | (e0 << 10) | (m0 << 9)` (representing `kv(code) * 2^-15`, including exact FP16 subnormals `0x0200` / `0x8200` for codes `1` / `9` and `-0.0` `0x8000` for code `8`), then multiply by the pre-scaled `2^15`-compensated `UE4M3` block scale.

When a nibble `(s, e1, e0, m0)` is positioned in the top 4 bits (bits `12..15`) of a **signed 16-bit lane** `int16_t`:
- An arithmetic right shift by 3 (`asr 3`) replicates sign bit `s` across bits `12..15` while moving `(e1, e0, m0)` down into bits `9..11`.
- Masking with `0x8E00u` clears the replicated sign bits in `12..14` while preserving bit `15` (`s`) and bits `11..9` (`e1, e0, m0`) — in one signed shift + one AND instead of two shifts + two ANDs + one OR per pair!

Specifically, for a 16-bit lane `h16` packing four nibbles `[n3 (15:12), n2 (11:8), n1 (7:4), n0 (3:0)]`:

| Current expression (`xe2_nvfp4_moe_dpas_m8.hpp` / `xe2_nvfp4.hpp`) | Equivalent signed-`int16_t` one-shift form | Bit-exact? |
|---|---|---|
| `pm = ((w >> 3u) & 0x0E000E00u) \| (w & 0x80008000u)` (`hpair<-3>`) | `uint16_t(int16_t(h16) >> 3) & 0x8E00u` | **Exact (65,536/65,536)** |
| `p1 = ((w << 1u) & 0x0E000E00u) \| ((w << 4u) & 0x80008000u)` (`hpair<1>`) | `uint16_t(int16_t(h16 << 4) >> 3) & 0x8E00u` | **Exact (65,536/65,536)** |
| `p5 = ((w << 5u) & 0x0E000E00u) \| ((w << 8u) & 0x80008000u)` (`hpair<5>`) | `uint16_t(int16_t(h16 << 8) >> 3) & 0x8E00u` | **Exact (65,536/65,536)** |
| `p9 = ((w << 9u) & 0x0E000E00u) \| ((w << 12u) & 0x80008000u)` (`hpair<9>`) | `uint16_t(int16_t(h16 << 12) >> 3) & 0x8E00u` | **Exact (65,536/65,536)** |

### 2.2 Exhaustive Machine Check

Verified offline via Python across:
- All `4 × 65,536 = 262,144` `(SH ∈ {9, 5, 1, -3}, h16 ∈ [0, 65535])` inputs: **0 mismatches** (`EXHAUSTIVE_BIT_EXACT_OK`).
- All 16 E2M1 codes (`0..15`) decoded as IEEE-754 `half * 32768.0`: exact match to `{+0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0}`, including FP16 subnormals (`0x0200` → `+1.0`, `0x8200` → `-1.0`) and exact `-0.0` (`0x8000`) sign-bit parity.
- For reference, NemoChonk's 32-bit FP32 `mxfp4_code_top(top)` (`nemochonk_ops.hpp:201-203`) also matches `uint32_t(int32_t(top) >> 6) & 0x81C00000u` across all 16 top-nibble codes (`0..15`).

### 2.3 Why ESIMD (`xe2_nvfp4_moe_dpas_m8.hpp`) is the strongest Xe2 target

- **ESIMD (`unpack_nvfp4_vnni_f16`):** `w` is `es::simd<uint32_t, 16>`. Reinterpreting via `auto h = w.bit_cast_view<int16_t>()` exposes a native `es::simd<int16_t, 32>` vector directly on Xe2 SIMD16/32 integer ALUs.
  - Current `emit_dword` does 19 vector bitwise ops (`7` shifts + `8` ANDs + `4` ORs) per 8 codes (38 per 16-K step across `lo` + `hi`).
  - One-shift `int16_t` form (`pm`: `asr 3` + `and`; `p1`/`p5`/`p9`: `shl 4/8/12` + `asr 3` + `and`, or chained `h <<= 4` across `pm -> p1 -> p5 -> p9` saving shift immediates) drops `emit_dword` to **11 vector ops** (`3` `shl` + `4` `asr` + `4` `and`, zero `or`), cutting unpack integer ALU by **~42%** without introducing any LUT loads or extra register pressure.
  - Note on chaining: computing `pm` from `h`, then `h <<= 4` for `p1`, `h <<= 4` for `p5`, `h <<= 4` for `p9` keeps only a single live working `simd<int16_t, 32>` register (`0` extra GRFs), though IGC scheduling must still be checked via `ocloc` / Xe2 ISA disassembly to confirm 0 spills and no `dpas` issue-bubble regressions.
- **SPMD (`xe2_nvfp4.hpp:hpair<SH>`):** Each work-item holds a scalar `uint32_t` lane (two packed 16-bit halves). Because SPMD cannot natively emit packed 16-bit `asr` on a `uint32_t` without splitting into two `int16_t` lanes (via `sycl::vec<int16_t, 2>` or low/high `int16_t` extraction), IGC may either fuse packed word `asr` cleanly or add packing overhead (`mov`/`shl`/`or` to re-form `uint32_t`). Therefore `hpair<SH>` is **eligible** (bit-exact and hot across Lossless `M=1..512`, `TP=1/2/4`), but **must be gated on `ocloc` ISA + register/spill inspection** before benchmarking.

## 3. Complete Per-Path Screening Matrix

### 3.1 In-Scope Families: Inkling-2-Mini & Muse Glimmer 1.5

| Family | File & Lines | Function / Kernel | Dispatched Formats & Call Sites | Current Unpack Expression (Verbatim / Summary) | Verdict |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | [`arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_m8.hpp`](../arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_m8.hpp) L190–223 (core L201–205) | `b70::nvfp4_dpas_m8::unpack_nvfp4_vnni_f16` (also reused by [`xe2_nvfp4_moe_dpas_wide.hpp`](../arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_wide.hpp) L117, L355, L361, L474) | `GGML_NVFP4` routed experts `blk.0..19` (Balanced/Speed ESIMD DPAS `M=2..512`); dispatched from [`inkling2_graph.hpp`](../arcane/src/models/inkling2_graph.hpp) L593, L645, L758 & [`inkling2_wide.hpp`](../arcane/src/models/inkling2_wide.hpp) L1009 | `((w << 9u) & 0x0E000E00u) \| ((w << 12u) & 0x80008000u)` (and shifts `1/4`, `5/8`, `-3/0`); 19 vector bit ops / 8 codes | **`ELIGIBLE_FOR_STANDALONE_SCREEN`** (Priority 1 — native ESIMD `int16_t` `asr 3` + `& 0x8E00`) |
| **Inkling-2-Mini** | [`arcane/include/kernels/quant/xe2_nvfp4.hpp`](../arcane/include/kernels/quant/xe2_nvfp4.hpp) L387–418 (`hpair<SH>` L387–392, `decode_b` L400–418) | `b70::nvfp4::detail::hpair<SH>` & `decode_b` (`ProdK::seg` L632/L701, `WideFullRawK::run` L1346) | `GGML_NVFP4` routed experts `blk.0..19` (Lossless 3-part BF16 XMX DPAS `M=1..512`, `TP=1/2/4`); dispatched from [`xe2_inkling_ops.hpp`](../arcane/src/models/xe2_inkling_ops.hpp) L3718, L3838, L4018, L4280; [`tp_p2p_ink.hpp`](../arcane/include/runtime/tp_p2p_ink.hpp) L206, L239; [`inkling2_graph.hpp`](../arcane/src/models/inkling2_graph.hpp) L652–765; [`inkling2_wide.hpp`](../arcane/src/models/inkling2_wide.hpp) L1004–1028 | `(m & 0x0E000E00u) \| (s & 0x80008000u)` across `hpair<9>`, `hpair<1>`, `hpair<5>`, `hpair<-3>`; 19 bit ops / 8 codes | **`ELIGIBLE_FOR_STANDALONE_SCREEN`** (Priority 2 — SPMD scalar `uint32_t`, check `ocloc` ISA/GRF/0-spill first) |
| **Inkling-2-Mini** | [`arcane/src/models/inkling2_graph.hpp`](../arcane/src/models/inkling2_graph.hpp), [`arcane/src/models/xe2_swa_relpe_q4.hpp`](../arcane/src/models/xe2_swa_relpe_q4.hpp) | Tail experts `blk.20..23`, dense projections, DFlash-2, wide Q4 KV | `Q5_K`, `Q4_K`, `IQ4_XS`, `Q5_0`, `IQ4_NL`, Q4 KV (no MXFP8 anywhere in repo) | Non-E2M1 integer/k-quant/IQ4 formats | **`NOT_E2M1_FP4`** |
| **Muse Glimmer 1.5** | [`arcane/src/models/muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp) L351–365 | `muse_matrix_type_ok` (production weight gate) | `Q4_K`, `IQ4_XS`, `IQ3_S`, `IQ2_S`, `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16` (`GGML_NVFP4` explicitly absent/rejected) | Non-E2M1 quantizations | **`NOT_E2M1_FP4`** |
| **Muse Glimmer 1.5** | [`arcane/src/models/muse_glimmer_fp4_kv.hpp`](../arcane/src/models/muse_glimmer_fp4_kv.hpp) L198–208 (called L520, L642, L780; dispatched [`muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp) L5202–5421) | `b70::muse::fp4kv::expand_nibbles` | Opt-in Global FP4 KV (`B70_MUSE_GLOBAL_KV_FP4=1`) | 19-op SWAR unpacking E2M1 nibbles straight to two's-complement **`int8_t`** (`{0,±1,±2,±3,±4,±6,±8,±12}`) for `s8` XMX DPAS | **`NOT_E2M1_FP4`** (for float widening — target operand is `int8_t`, not FP16/BF16/FP32) |
| **Muse Glimmer 1.5** | [`arcane/include/loaders/ggml_types.hpp`](../arcane/include/loaders/ggml_types.hpp) L1516–1519 (via `muse_matrix_type_ok` L355 → `launch_gemm` → [`xe2_gemv.hpp`](../arcane/include/kernels/dpas/xe2_gemv.hpp) L10045) | `ggml_elem::mxfp4_code` | Generic `GGML_MXFP4` fallback (not shipped in production Muse checkpoints) | `int((0xC8643210u >> (4u * (code & 7u))) & 15u)` immediate packed LUT | **`ALREADY_LUT_OR_PAIRED`** |

### 3.2 Out-of-Scope Families (Documented for Completeness Only)

| Family | File & Lines | Function / Path | Current Unpack | Verdict |
|---|---|---|---|---|
| **LFM3 / Generic Dense NVFP4** | [`arcane/include/kernels/dpas/xe2_gemv.hpp`](../arcane/include/kernels/dpas/xe2_gemv.hpp) L3474–3487 (`XmxExactGemmKernel<GGML_NVFP4>::unpack_q32`); SIMT [`ggml_types.hpp`](../arcane/include/loaders/ggml_types.hpp) L360–365 (`nvfp4_val`) | Generic dense `GGML_NVFP4` DPAS & SIMT fallback | DPAS: `((q << 9) & 0x0E000E00u) \| ((q << 12) & 0x80008000u)` (identical to `hpair`); SIMT: 16-entry `int8_t` LUT | **`OUT_OF_SCOPE_OTHER_FAMILY`** (DPAS path matches `hpair` if LFM3 is screened later) |
| **DeepSeek-V4.1 MXFP4 MoE (Balanced ESIMD)** | [`arcane/include/kernels/moe/xe2_dsv41_mxfp4_moe.hpp`](../arcane/include/kernels/moe/xe2_dsv41_mxfp4_moe.hpp) L663–680 (`block_dot`) | DeepSeek-V4.1 MXFP4 Balanced ESIMD DPAS | `((v & 0x00070007u) << 9) \| ((v << 12) & 0x80008000u)` (multi-mask/shift/OR; note: unlike `xe-serve`, NOT a paired LUT) | **`OUT_OF_SCOPE_OTHER_FAMILY`** (would be eligible if DeepSeek-V4.1 is screened separately) |
| **DeepSeek-V4.1 MXFP4 (Lossless SIMT / DSpark)** | [`arcane/include/kernels/quant/xe2_dsv41_mxfp4.hpp`](../arcane/include/kernels/quant/xe2_dsv41_mxfp4.hpp) L64–67 (`mxfp4_value`), L387–420 (`fast_half`) | DeepSeek-V4.1 Lossless SIMT & DSpark | SIMT: `0xC8643210u` imm LUT (`ALREADY_LUT_OR_PAIRED`); DSpark: intentional `es::bfn` sign separation as FMA barrier | **`OUT_OF_SCOPE_OTHER_FAMILY`** |
| **DeepSeek-V4.1 FP4 KV** | [`arcane/include/kernels/quant/xe2_dsv41_kv_fp4.hpp`](../arcane/include/kernels/quant/xe2_dsv41_kv_fp4.hpp) L493–500, L606; [`arcane/include/kernels/attention/xe2_dsv41_attn.hpp`](../arcane/include/kernels/attention/xe2_dsv41_attn.hpp) L1078–1079 | DeepSeek-V4.1 FP4 KV dequant | Multi-mask/shift/XOR E2M1 to float | **`OUT_OF_SCOPE_OTHER_FAMILY`** |
| **NemoChonk MXFP4 XeTile16** | [`arcane/src/models/nemochonk_ops.hpp`](../arcane/src/models/nemochonk_ops.hpp) L201–203 (`mxfp4_code_top`) | NemoChonk MXFP4 FP32 subnormal unpack | `(top & 0x80000000u) \| ((top >> 6) & 0x01C00000u)` → exact 1-line match to `uint32_t(int32_t(top) >> 6) & 0x81C00000u` | **`OUT_OF_SCOPE_OTHER_FAMILY`** (would be eligible if NemoChonk is screened later) |
| **XeBit4 / ShExp** | [`arcane/include/kernels/moe/xe2_shexp_dpas_m8.hpp`](../arcane/include/kernels/moe/xe2_shexp_dpas_m8.hpp), `xe2_xebit4*.hpp` | Signed 4-bit integer kernels | Signed 4-bit integer (not E2M1) | **`NOT_E2M1_FP4`** |

## 4. Recommended Next Step (Handoff to B70 Qualification Lane)

1. **Close Muse Glimmer 1.5 as `NOT_APPLICABLE` for #585:** Do not spend B70 benchmark cycles on Muse — it has zero `GGML_NVFP4` weight paths, its global FP4 KV unpacks directly to `int8_t` for `s8` DPAS, and its unused generic MXFP4 fallback already uses the 32-bit immediate LUT.
2. **Hand two Inkling-2-Mini NVFP4 paths to `steve-b70s` for standalone B70 screening (under a feature guard / standalone microbench first, never touching production defaults until proved):**
   - **Target A (Primary):** `b70::nvfp4_dpas_m8::unpack_nvfp4_vnni_f16` (`xe2_nvfp4_moe_dpas_m8.hpp:190-223`, covering both `dpas_m8` and `dpas_wide` Balanced/Speed `M=2..512`). Measure:
     1. `ocloc` / Xe2 ISA instruction count & GRF spill check (`0` spills required).
     2. Bit-exactness parity against the current unpack across all 16 E2M1 codes on device (including `0x0200`/`0x8200` subnormals and `0x8000` `-0.0`).
     3. Interleaved ABBA latency (`M=2, 4, 8, 16, 32, 64, 128, 512`) on physical Arc Pro B70 to confirm whether `~42%` unpack ALU reduction translates to wall-clock speedup or is fully hidden behind VRAM/XMX DPAS latency.
   - **Target B (Secondary):** `b70::nvfp4::detail::hpair<SH>` (`xe2_nvfp4.hpp:387-392`, covering Lossless 3-part BF16 XMX DPAS `M=1..512`, `TP=1/2/4`). Inspect `ocloc` ISA first; only run ABBA if IGC emits fewer instructions with `0` spills and no `uint32_t` ↔ `int16_t[2]` repack penalty.
