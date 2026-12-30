# Issue #592 — Q4_F Fractional-Offset INT4 Format Screen & Conformance Oracle (Stage 1)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; pure C++20 `-fno-fast-math` conformance oracle)  
**Scope:** Stage 1 Q4_F bit-level format specification matching upstream `llama.cpp #35521 ggml-common.h`, IEEE-754 binary16 conformance oracle, FP64 dot-product parity, and conditional Muse-1.5-30B footprint/bpw comparison (zero production model-loader or GPU kernel edits).  
**Conformance header:** [`arcane/include/kernels/quant/q4_f_conformance.hpp`](../arcane/include/kernels/quant/q4_f_conformance.hpp) (zero `std::getenv`, zero mutable static state, `arcane_kernel_gate.py env-check --strict-allowlist` clean).  
**Test harness:** [`arcane/tests/test_q4_f_conformance_592_cpu.cpp`](../arcane/tests/test_q4_f_conformance_592_cpu.cpp) (`538/538 PASS` under GCC ASan+UBSan and Clang ASan+UBSan, `detect_leaks=1`).

---

## 1. Exact Upstream Q4_F Wire Layout (`132` Bytes / `256` Weights = `4.125` bpw)

Matches upstream `llama.cpp #35521 ggml-common.h` (`{ ggml_half d; ggml_half o; uint8_t qs[128]; }`) and preserves Meta's official **`Muse-Glimmer-1.5-30B-INT4`** group-256 asymmetric fractional zero-point checkpoint directly with **0 lossy requantization** (unlike Q4_K, which forces 32-elem sub-block re-quantization onto integer 6-bit sub-scales/mins):

| Field | Offset | Size | Type & Semantics |
| :--- | ---: | ---: | :--- |
| `d` | `0` | `2 B` | IEEE-754 binary16 scale (`ggml_half d`, little-endian) |
| `o` | `2` | `2 B` | IEEE-754 binary16 fractional offset (`ggml_half o`, e.g., `-7.375` = `0xC760` LE `60 c7`) |
| `qs[128]` | `4` | `128 B` | `256` unsigned 4-bit nibbles `q_i in [0, 15]`: even `2k` in low nibble (`qs[k] & 0x0F`), odd `2k+1` in high nibble (`qs[k] >> 4`) |
| **Total (`BlockQ4F`)** | — | **`132 B`** | **`4.125 bits/weight`** (`offsetof(d)==0, offsetof(o)==2, offsetof(qs)==4, sizeof==132`, `alignof==2`, zero padding) |

- **Exact dequantization law:** `w_i = (float(q_i) + fp16_to_fp32(o)) * fp16_to_fp32(d)`.
- **Exact little-endian static wire fixture verified:** `00 3c 60 c7 21 00 ...` (`d = 0x3C00 = 1.0f`, `o = 0xC760 = -7.375f`, `qs[0] = 0x21` -> `q_0 = 1, q_1 = 2`) decodes bit-identically (`0 ULP`) to `w_0 = -6.375f`, `w_1 = -5.375f`, `w_2..255 = -7.375f`.
- **Factored GPU/DPAS dot-product identity:** `dot(w, x) = scale * (sum_i (q_i * x_i) + offset * sum_i x_i)` (requiring only one extra scalar `xsum` accumulation per 256-weight group!).

---

## 2. Conformance Verification Results (`538/538 PASS`, GCC & Clang ASan+UBSan)

| Check Suite | Result | Measured Precision / Coverage |
| :--- | :---: | :--- |
| **Upstream Wire Layout & Static LE Fixture** | **PASS** | `offsetof(d)==0, offsetof(o)==2, offsetof(qs)==4, sizeof==132`; fixture `00 3c 60 c7 21 00...` decodes `w[0] == -6.375f` (`0 ULP`) |
| **Nibble Round-Trip** | **PASS** | Exact `4.125 bpw`, `256/256` nibble round-trip bit-exact |
| **Meta Fractional-Offset Preservation (`-7.375`)** | **PASS** | **0 ULP** (`bit_cast<uint32_t>` identical) vs exact `(q + o) * d` |
| **Exhaustive IEEE-754 binary16 RNE** | **PASS** | **`63,488 / 63,488`** finite binary16 bit patterns round-trip bit-exact (`+/-0.0`, smallest/largest subnormals `2^-24..`, ties-to-even `0x3C00`/`0x3C02`, max finite `65504.0`, overflow `>= 65520 -> +Inf`, `-Inf`, `qNaN`) |
| **NaN / Inf / Subnormal Header Guard** | **PASS** | `block_headers_finite()` rejects Inf/NaN scale or offset fail-closed; smallest subnormal `2^-24` dequantizes cleanly without UB |
| **Dot-Product Parity vs FP64 (`512` asymmetric blocks)** | **PASS** | Direct FP32 `rel_l2 = 3.012e-07` (`max_abs = 3.178e-05`); Factored FP32 `rel_l2 = 5.192e-07` (`max_abs = 5.944e-05`); Asymmetric INT4 SQNR = **`24.84 dB`** |

---

## 3. Conditional `Muse-Glimmer-1.5-30B` Footprint & Bandwidth Comparison

> **Conditional footprint note:** The `Muse-1.5-30B` trunk figures below are **conditional** on uniform `Q4_F` quantization across all `52` trunk layers (`Q + attn_gate + O + K + V + 3×FFN`) vs uniform `Q4_K` (`144 B / 256`). Real checkpoints with selective higher-bit `Q5_K`/`Q6_K`/`Q8_0` overrides or non-uniform layer precision will differ proportionally.

Exact parameter counts for Muse-1.5-30B (`52` layers, `E = 6656`, `32` Q heads / `2` KV heads / `hd = 128`, `attn_gate`, `F = 19968`, `V = 202048`):
- **Quantized trunk parameters (`52` layers: `Q + attn_gate + O + K + V + 3×FFN`):** `25,163,726,848` (`25.16B`)
- **Embedding + LM-head parameters (`token_embd + output`):** `2,689,662,976` (`2.69B`)

| Format | Block Bytes / 256 | Bits / Weight | Conditional Muse Trunk Size | Conditional Trunk + Embed/Head | Conditional Savings vs `Q4_K` | Requantization Loss vs Meta INT4 Checkpoint |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Q4_F` (this spec)** | **`132 B`** | **`4.125 bpw`** | **`12.084 GiB`** | **`13.376 GiB`** | **`-1.099 GiB` (`-8.33%`)** | **0 (exact lossless pack of group-256 scale + fractional offset)** |
| **`Q4_K` (standard)** | `144 B` | `4.500 bpw` | `13.182 GiB` | `14.592 GiB` | `0.000 GiB` (baseline) | Lossy re-quantization of Meta group-256 fractional offsets into 32-elem sub-blocks |
| **`UD-Q4_K_XL` (mixed)** | mixed (`~154–163 B` eff.) | `~4.80–5.10 bpw` | `~14.1–14.9 GiB` | `~15.6–16.5 GiB` | `+0.9–1.7 GiB` larger | Partial mitigation via higher-bit `Q5_K`/`Q6_K` overrides |

---

## 4. Stage 1 Verdict

- **Verdict: STAGE 1 FORMAT GO for lossless Meta INT4 ingestion & Stage 2 Xe2 DPAS kernel prototyping.**
- Conditionally under uniform trunk quantization, `Q4_F` saves **`1.099 GiB` (`8.33%`)** of Muse-1.5-30B trunk weight bandwidth/VRAM vs `Q4_K` (up to `1.216 GiB` including embed/head) AND preserves Meta's exact group-256 fractional zero-points with **0 ULP requantization loss**.
- **Next (Stage 2 on live B70 hardware):** Evaluate an Xe2 planar/VNNI `Q4_F` GEMV/DPAS prototype (`dot = d * (dpas(q, x) + o * sum(x))`) against existing `Q4_K` DPAS throughput and perplexity on `Muse-Glimmer-1.5-30B-INT4`, verifying `0` spills via standalone AOT `.ze_info` before adding any GGUF/GGML loader type.
