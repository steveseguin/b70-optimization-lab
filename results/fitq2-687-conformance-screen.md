# FITQ 2.0 Integer-Output Trellis CPU Conformance & Effective-Bytes Screen (#687 Stage 1)

CPU-only conformance gate and effective-bytes / runtime-work screen for FITQ 2.0.2 integer-output trellis quantization (`fq4`, `fq5`, `fq6`) vs existing Arcane `XeBit4` and GGML `K-quant` paths.

> [!NOTE]
> This is strictly **Stage 1 CPU-only conformance & effective-bytes screening** (`arcane/include/kernels/quant/fitq2_conformance.hpp`, Apache-2.0 / CC-BY-4.0 attribution to FITQ 2.0.2). Zero changes were made to GGUF, XeBit4, K-quant, or Lossless paths, and **no GPU/B70 hardware speedup is claimed**.

## 1. Exact Effective Bits-Per-Weight (`bpw`) Comparison (Including Metadata)

For a matrix row of width $K$ packed in 128-weight rings (`packed_ring_words(128, b) = ceil(128 * b / 32)` = `16`, `20`, `24` uint32 words for `fq4`, `fq5`, `fq6` respectively) plus per-row stored metadata (`FP32 unit` + `FP32 centre` = `64` bits; `+ 32` bits optional CRC-32):

| Format | Payload Bits / Weight | Metadata Overhead ($K = 6,656$) | Effective `bpw` ($K = 6,656$) | Effective `bpw` ($K = 4,096$) | Effective `bpw` ($K = 19,968$) | vs `Q4_K` (`4.500 bpw`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FITQ 2.0 `fq4`** (row unit+centre+CRC) | 4.000 | +0.0144 | **4.0144 bpw** | 4.0234 bpw | 4.0048 bpw | **−10.8% bytes** |
| **FITQ 2.0 `fq5`** (row unit+centre+CRC) | 5.000 | +0.0144 | **5.0144 bpw** | 5.0234 bpw | 5.0048 bpw | +11.4% (vs `Q5_K` `5.50`: **−8.8%**) |
| **FITQ 2.0 `fq6`** (row unit+centre+CRC) | 6.000 | +0.0144 | **6.0144 bpw** | 6.0234 bpw | 6.0048 bpw | +33.7% (vs `Q6_K` `6.5625`: **−8.4%**) |
| **Arcane `XeBit4`** (16–32 elem group + FP16 scale) | 4.000 | +0.25–0.50 | **4.25–4.50 bpw** | 4.25–4.50 bpw | 4.25–4.50 bpw | −5.6% to 0.0% |
| **GGML `Q4_K`** (`144 B / 256 elems`) | 4.000 | +0.5000 | **4.5000 bpw** | 4.5000 bpw | 4.5000 bpw | baseline |
| **GGML `Q5_K`** (`176 B / 256 elems`) | 5.000 | +0.5000 | **5.5000 bpw** | 5.5000 bpw | 5.5000 bpw | +22.2% |
| **GGML `Q6_K`** (`210 B / 256 elems`) | 6.000 | +0.5625 | **6.5625 bpw** | 6.5625 bpw | 6.5625 bpw | +45.8% |
| **GGML `Q8_0`** (`34 B / 32 elems`) | 8.000 | +0.5000 | **8.5000 bpw** | 8.5000 bpw | 8.5000 bpw | +88.9% |

If a GPU implementation stores per-128-ring FP16 scales in addition to per-row metadata, add `+0.125 bpw` (`4.139 / 5.139 / 6.139 bpw`).

## 2. Full Decode + Pack + Rotation + Centre-Correction Work vs Existing Arcane Paths

| Runtime Stage | Existing `XeBit4` / `Q4_K` (B70 ESIMD / DPAS) | FITQ 2.0 `fq4` / `fq5` / `fq6` | Key Hardware Risk on Intel Xe2 (`BMG-G31`) |
| --- | --- | --- | --- |
| Bit-unpacking | Byte/nibble aligned (`4`-bit / `8`-bit) straight into VNNI / DPAS tiles | Sequential trellis state transitions across packed 32-bit bitstreams (`5`-bit and `6`-bit cross word boundaries!) | Serial trellis dependency inside each ring limits ILP unless parallelized across rings (`K/128` rings); `fq5`/`fq6` cross-word shifts add ALU pressure |
| Activation preprocessing | Direct FP16/BF16 load or single-pass INT8 quant | Normalized FP32 Walsh-Hadamard transform ($O(K \log 128)$ butterflies) + block-128 ties-to-even A8 quant + `qx_sum` | Extra activation pass + barriers before GEMM; must stay fused in SLM on `M=1..8` |
| Signed INT8 XMX dot + centre correction | Direct `DPAS` + scale/min fused | Signed `int8_t` `q_i = u_i - z_off` `DPAS` + explicit `(z_off - stored_row_centre) * qx_sum` correction + `stored_row_unit` | Negligible cost per block-128 once `qx_sum` is precomputed in activation quant |
| Memory footprint (`30B` dense weights) | `Q4_K`: `~16.9 GiB` | `fq4`: `~15.1 GiB` (`−1.8 GiB` vs `Q4_K`) | Only a net decode speedup if trellis unpack + Hadamard stays hidden under B70's `596.90 GB/s` GDDR6 ceiling |

## 3. Stage 1 Conformance Coverage & Honest Verdict

Verified offline in `arcane/tests/test_fitq2_conformance_687_cpu.cpp` (GCC & Clang ASan+UBSan `detect_leaks=1`, `-Wall -Wextra -Werror`, `env-check --strict-allowlist` 0 violations):
- Exhaustive `fq4`/`fq5`/`fq6` packed 32-bit ring decode across full `128`-weight rings and 9 shorter legal ring lengths (`1, 7, 16, 31, 32, 63, 64, 96, 127`), including non-zero trailing pad-bit refusal.
- Factored signed-centre dot parity vs FP64 reference (`< 1e-11`) for both FP32/A16 and block-128 A8 paths across symmetric and asymmetric centres, plus explicit divergence proof when stored per-row `unit` differs from canonical default.
- Deterministic ties-to-even A8 rounding (exact `±0.5, ±1.5, ±2.5, ±3.5` tie checks) and scale-floor protection on zero/sub-floor blocks.
- FP32 Hadamard involution/orthogonality and rotated vs unrotated A16 parity (`< 1e-4`).
- Fail-closed rejection of FITQ v1 codes (`0x14/0x15/0x16`, `format_major=1`), invalid magic/schema, invalid unit/centre, truncated/oversized payloads, and 1-bit planted CRC-32 corruption.

**Honest Stage 1 Verdict:** CPU conformance **PASS**; **NO hardware speedup claim**. Any future Stage 2 GPU kernel prototype must prove `0` spills in `.ze_info` and beat existing `XeBit4`/`Q4_K`/`Q6_K` on live B70 ABBA (including full Hadamard + A8 quant + trellis unpack overhead) before promotion.
