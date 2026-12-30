# Issue #618 — Q8P / HC-INT8 DPAS Unbias Cancellation Precision Screen (Stage 1)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; bit-exact FP32 IEEE-754 simulation, `-O2 -fno-fast-math`)  
**Scope:** Stage 1 CPU precision screen + ALU cost audit (zero production kernel edits).  
**Production targets audited:**
- [`arcane/src/models/qwen4_q8p_prefill_fast.hpp`](../arcane/src/models/qwen4_q8p_prefill_fast.hpp) (`L198-208`, `L353-415`) — deferred post-`K` unbias `fma(dsum, -12582912.0f, acc) * scale` with alternating odd-`K` negation (`if (h) d = -d; dsum += d;`).
- [`arcane/src/models/qwen4_hc_int8_prefill_fast.hpp`](../arcane/src/models/qwen4_hc_int8_prefill_fast.hpp) (`L140-157`, `L230-265`) — group-local pre-subtract `pre = -kBias * (d0 + d1 + d2 + d3)` folded into `rescale(acc, mul, pre)` before 4 `add_block()` calls.

**Reproducible test harness:** [`arcane/tests/test_q8p_unbias_618_cpu.cpp`](../arcane/tests/test_q8p_unbias_618_cpu.cpp) (`16/16 PASS` under GCC ASan+UBSan and Clang ASan+UBSan, `detect_leaks=1`).

---

## 1. Mechanism Audited

Both prefill fast kernels exploit the exact IEEE-754 FP32 integer-in-mantissa representation:
- DPAS accumulates signed `int8 × int8` dot products starting from `kFloatOneAndHalf23 = 0x4b400000` (`12582912.0f = 1.5 × 2²³`).
- Because every 32-element int8 dot product satisfies `|int_dot| <= 32 × 127 × 128 = 520,192 < 2²²`, bit-casting the DPAS `int32` output yields the **exact** FP32 value `f = 12582912.0f + float(int_dot)`, and `f - 12582912.0f` recovers `float(int_dot)` with **0 ULP error**.
- **Where cancellation occurs today:**
  1. **`qwen4_q8p_prefill_fast.hpp` (deferred post-`K` unbias):** Accumulates `acc = fma(f, d, acc)` across all `K / 32` blocks and only subtracts `dsum * 12582912.0f` once at the end of `K`. Whenever even/odd block scales do not cancel cleanly (`|dsum|` large) or the true dot product is small relative to `12582912.0f × sum(|d|)`, `acc` carries an `O(1.26e7 × sum(d))` bias term throughout the `K` loop, discarding up to `16–24` bits of FP32 mantissa precision before final subtraction.
  2. **`qwen4_hc_int8_prefill_fast.hpp` (group-local pre-subtract):** Subtracts `pre = -12582912.0f × (d0 + d1 + d2 + d3)` into `acc` *before* adding the 4 biased `fma(f_j, d_j, acc)` terms. Inside every 128-element scale group, `acc` swings to `-4 × 12582912.0f × d` before cancelling back to the true group dot, losing `10–20` bits of mantissa precision on small or cancelling groups.

---

## 2. Measured Bit-Exact FP32 Error vs FP64 Reference (`K = 4096`, `512` rows)

Exact results from [`test_q8p_unbias_618_cpu.cpp`](../arcane/tests/test_q8p_unbias_618_cpu.cpp) (`GCC` and `Clang` identical to last digit):

### 2.1 `qwen4_q8p_prefill_fast.hpp` (`128` blocks × `32` elements = `K = 4096`)

| Workload | Variant | Relative L2 Error | Max Abs Error | p99 ULP | Max ULP | Rel L2 Improvement vs Current |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **W1: Normal balanced rows** | Current (deferred post-`K`) | `6.718e-05` | `5.349e-02` | `34,741` | `8,049,015` | `1.0×` |
| | Chunk-4 periodic unbias | `1.573e-05` | `8.363e-03` | `22,503` | `412,994` | `4.3×` |
| | **Per-block (`f - kBias`)** | **`1.920e-07`** | **`1.317e-04`** | **`91`** | **`9,440`** | **`350×`** |
| | Per-block + Neumaier | `4.453e-08` | `4.012e-05` | `21` | `3,792` | `1,509×` |
| **W2: Alternating scales (huge `|dsum|`)** | Current (deferred post-`K`) | `3.517e-03` | `8.756e-01` | `2,892,224` | `47,953,309` | `1.0×` |
| | Chunk-4 periodic unbias | `5.149e-05` | `2.177e-02` | `60,901` | `661,023` | `68.3×` |
| | **Per-block (`f - kBias`)** | **`2.122e-07`** | **`1.539e-04`** | **`107`** | **`363`** | **`16,574×`** |
| | Per-block + Neumaier | `4.307e-08` | `3.186e-05` | `21` | `598` | `81,658×` |
| **W3: Near-zero net dot (cancellation)** | Current (deferred post-`K`) | `1.039e+00` | `1.325e+00` | `73,115,109` | `92,563,305` | `1.0×` |
| | Chunk-4 periodic unbias | `4.785e-02` | `6.380e-02` | `116,058,070` | `133,667,484` | `21.7×` |
| | **Per-block (`f - kBias`)** | **`2.091e-07`** | **`9.075e-07`** | **`107`** | **`435`** | **`4,968,914×`** |
| | Per-block + Neumaier | `4.351e-08` | `1.596e-07` | `20` | `85` | `23,879,568×` |

### 2.2 `qwen4_hc_int8_prefill_fast.hpp` (`32` groups × `128` elements = `K = 4096`)

| Workload | Variant | Relative L2 Error | Max Abs Error | p99 ULP | Max ULP | Rel L2 Improvement vs Current |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **W4a: Normal HC-INT8 rows** | Current (`pre = -kBias*sum(d)`) | `5.752e-05` | `7.333e-02` | `22,692` | `44,342` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`2.364e-07`** | **`3.589e-04`** | **`58`** | **`214`** | **`243×`** |
| | Per-block + Neumaier | `5.535e-08` | `8.628e-05` | `18` | `38` | `1,039×` |
| **W4b: HC-INT8 group-local cancellation** | Current (`pre = -kBias*sum(d)`) | `1.583e-02` | `4.516e-02` | `13,641,051` | `143,858,686` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`2.141e-07`** | **`1.312e-06`** | **`107`** | **`224`** | **`73,937×`** |
| | Per-block + Neumaier | `5.606e-08` | `1.861e-07` | `39` | `54` | `282,376×` |

---

## 3. Exact ALU & Register Cost Audit (Xe2 ESIMD)

Per 32-element `K`-block, for `MT` row-blocks of `8 × 16` (`128` outputs each):

| Mechanism | Extra Inner-Loop Vector Ops / Block | Removed Ops / Live Registers | Precision Floor (`rel_l2`) |
| :--- | :--- | :--- | :--- |
| **Current Q8P (deferred post-`K`)** | `0` | Needs `dsum` GRF (`simd<float,16>`), `dsum += d` per block, `if (h) d = -d`, and `MT×8` post-`K` `fma`s | `6.7e-5` normal, `3.5e-3` alt-scale, `>100%` cancel |
| **Chunk-4 periodic unbias** | Adds `sub_acc`/`sub_dsum` GRF pressure (`+MT×128` floats!) + `MT×8` `fma`+`add` every 4 blocks | Still suffers `4.8%` relative error on W3 cancellation | `1.6e-5` normal, `4.8e-2` cancel |
| **Per-block immediate unbias (`f - kBias`)** | **`+MT×8` FP32 `add/sub` (`simd<float,16>`) per DPAS tile** (`1` FP32 add per `8×8×32 = 2048` int8 MACs + `1` FP32 `fma`) | **Drops `dsum` live GRF, drops `dsum += d`, drops post-`K` unbias `fma`s (Q8P), and drops `pre = -kBias*(d0+d1+d2+d3)` (HC-INT8)!** | **`~2.0e-7` across ALL workloads (normal + adversarial!)** |
| **Per-block + Neumaier** | `+5×` FP32 vector ops + `+MT×128` live `c` GRF registers (spills on B70!) | Not viable for ESIMD GRF budget; only `~4×` better than per-block | `~4.5e-8` |

---

## 4. Stage 1 Recommendation

- **Verdict: STAGE 1 GO for Immediate Per-Block Unbias (`f = f - 12582912.0f` before `fma(f, d, acc)`), NO-GO for Chunk-4 and NO-GO for Neumaier in ESIMD.**
- **Why:**
  1. Immediate per-block unbias eliminates the `1.5 × 2²³` bias swing *before* scaling by `d`, cutting relative L2 error by **`243×–350×`** on normal rows and **`16,574×–4.97×10⁶×`** on alternating-scale / cancellation rows (restoring native `~2e-7` FP32 accuracy everywhere).
  2. It requires **zero extra GRF registers** (actually *frees* `dsum` in `qwen4_q8p_prefill_fast.hpp` and eliminates `pre` in `qwen4_hc_int8_prefill_fast.hpp`!), whereas Chunk-4 needs a second accumulator tile and still fails W3 (`4.8%` error), and Neumaier doubles accumulator GRFs.
  3. **Next (Stage 2 on live B70 hardware):** A/B benchmark the `+1` FP32 vector `add` (`f + (-kBias)`) per DPAS tile in `qwen4_q8p_prefill_fast.hpp` and `qwen4_hc_int8_prefill_fast.hpp` on `steve-b70s` (measuring both throughput delta and real Qwen4 prefill logit parity vs FP64/FP32 reference), gated behind standard `0` spill / `0` regression checks.
