# Issue #618 — Q8P / HC-INT8 DPAS Unbias Cancellation Precision Screen (Stage 1)

**Date:** 2026-12-30  
**Host:** `AI-5090` (Windows 11 + WSL2 Ubuntu; bit-exact IEEE-754 binary16 stored scales + FP32 simulation, `-O2 -fno-fast-math`)  
**Scope:** Stage 1 CPU precision screen (zero production kernel edits).  
**Production targets audited:**
- [`arcane/src/models/qwen4_q8p_prefill_fast.hpp`](../arcane/src/models/qwen4_q8p_prefill_fast.hpp) (`L329-334`, `L353-415`) — binary16 (`hf`) weight scales widened to FP32, alternating odd-`K` negation (`if (h) d = -d; dsum += d;`), deferred post-`K` `fma(dsum, -12582912.0f, acc) * scale`, including `K < 1024` gather path (`L325`).
- [`arcane/src/models/qwen4_hc_int8_prefill_fast.hpp`](../arcane/src/models/qwen4_hc_int8_prefill_fast.hpp):
  - `HcDownInjectInt8Kernel` (`L170-305`): actual `K = 8192` (`64` groups × `128` elems = `256` 32-elem blocks), binary16 weight scales (`L238-240`), `KS = 3` (`ROUNDS = 11`, team 2 ragged `10` blocks / `20` groups) and `KS = 4` (`ROUNDS = 8`) team partitioning + SLM reduction (`L295-305`).
  - `HcUpPreMeanInt8Kernel` (`L405-480`): actual `K = 256` (`kLoGroups = 4` groups × `2` weight blocks = `64` elems), binary16 weight scales (`L448-449`), `pre = (d0 + d1) * -kBias`, `lo.mul[0] = s[3]`, `lo.mul[g] = s[g-1]/s[g]`.

**Reproducible test harness:** [`arcane/tests/test_q8p_unbias_618_cpu.cpp`](../arcane/tests/test_q8p_unbias_618_cpu.cpp) (`28/28 PASS` under GCC ASan+UBSan and Clang ASan+UBSan, `detect_leaks=1`).

---

## 1. Mechanism Audited

Both prefill fast kernels encode signed `int8 × int8` DPAS dot products in FP32 by starting DPAS from `kFloatOneAndHalf23 = 0x4b400000` (`12582912.0f = 1.5 × 2²³`). Because every 32-element `int8` dot satisfies `|int_dot| <= 520,192 < 2²²`, `f - 12582912.0f` recovers exact `float(int_dot)` with `0` ULP error.

- **Current Q8P (`qwen4_q8p_prefill_fast.hpp`):** Accumulates `acc = fma(f, d, acc)` across all `K / 32` blocks and subtracts `dsum * 12582912.0f` once post-`K`. Whenever `|dsum|` is non-trivial or non-zero block dots cancel across `K`, `acc` carries an `O(1.26e7 × sum(d))` bias term that truncates low mantissa bits before final unbiasing.
- **Current HC-INT8 (`qwen4_hc_int8_prefill_fast.hpp`):** Folds `pre = -kBias * sum(d_group)` into `rescale(acc, mul, pre)` *before* adding the group's 4 (HC-down) or 2 (HC-up) biased `add_block()` terms, swinging `acc` to `-4 * kBias * d` / `-2 * kBias * d` on every scale group.
- **Candidate (Immediate Per-Block Unbias):** Unbias each DPAS output tile immediately (`dot_f = f - 12582912.0f; acc = fma(dot_f, d, acc)`) so the `1.5 × 2²³` bias never multiplies `d` or enters `acc`.

---

## 2. Measured Bit-Exact Binary16-Scale FP32 Error vs FP64 Reference (`256` Rows / Workload)

All weight scales are quantized to exact IEEE-754 binary16 (`fp32 -> uint16_t -> fp32`) and all block dots are computed from legal `int8_t[32]` vectors (`GCC` and `Clang` identical):

### 2.1 `qwen4_q8p_prefill_fast.hpp` (Binary16 `d`, Legal `int8_t[32]` Blocks, Ragged `K`)

| Workload | Variant | Relative L2 Error *(or L2 Err if ref=0)* | Max Abs Error | p99 ULP | Max ULP | Rel L2 / Max Abs Improvement |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **W1: Normal balanced (`K = 4096`)** | Current (deferred post-`K`) | `3.455e-05` | `2.685e-02` | `70,148` | `377,126` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`2.035e-07`** | **`1.665e-04`** | **`86`** | **`289`** | **`170×`** (`rel_l2`) |
| **W2: Alternating binary16 scales (`K = 4096`)** | Current (deferred post-`K`) | `4.424e-04` | `3.579e-01` | `457,121` | `3,178,552` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`2.378e-07`** | **`2.962e-04`** | **`66`** | **`4,754`** | **`1,860×`** (`rel_l2`) |
| **W3a: Per-block exact-zero control (`int_dot=0` all blocks)** | Current / Per-block | `0.000e+00` / `0.000e+00` | `0.0` / `0.0` | `0` / `0` | `0` / `0` | Exact control (binary16 `sum(d)` exact in FP32) |
| **W3b: Paired opposite-sign exact-zero cancel (`ref = 0.0`)** | Current (deferred post-`K`) | `4.850e-01` *(L2)* | `8.000e-02` | — | — | `1.0×` |
| | **Per-block (`f - kBias`)** | **`7.699e-05`** *(L2)* | **`1.663e-05`** | — | — | **`6,299×`** (`L2`) / **`4,811×`** (`max_abs`) |
| **W4: Ragged `K = 320` (`10` blks, `<1024` gather path)** | Current / **Per-block** | `5.261e-05` / **`7.282e-08`** | `8.748e-03` / **`2.159e-05`** | `189,639` / **`85`** | `2,628,936` / **`450`** | **`722×`** (`rel_l2`) |
| **W4: Ragged `K = 640` (`20` blks, `<1024` gather path)** | Current / **Per-block** | `8.681e-05` / **`9.313e-08`** | `2.147e-02` / **`3.855e-05`** | `55,669` / **`22`** | `635,881` / **`44`** | **`932×`** (`rel_l2`) |
| **W4: Ragged `K = 1536` (`48` blks)** | Current / **Per-block** | `1.788e-04` / **`1.128e-07`** | `8.970e-02` / **`6.181e-05`** | `121,470` / **`64`** | `880,164` / **`663`** | **`1,585×`** (`rel_l2`) |

### 2.2 Actual `qwen4_hc_int8_prefill_fast.hpp` Geometries (Binary16 `d`)

| Workload | Variant | Relative L2 Error | Max Abs Error | p99 ULP | Max ULP | Rel L2 Improvement |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **W5a: HC-down `K = 8192`, `KS = 3` (ragged team 2, normal)** | Current (`pre = -kBias*sum(d)`) | `2.459e-05` | `1.371e-02` | `13,572` | `84,280` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`2.197e-07`** | **`1.566e-04`** | **`142`** | **`568`** | **`112×`** |
| **W5b: HC-down `K = 8192`, `KS = 4` (normal)** | Current (`pre = -kBias*sum(d)`) | `2.453e-05` | `1.336e-02` | `10,430` | `83,896` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`1.800e-07`** | **`1.408e-04`** | **`134`** | **`1,080`** | **`136×`** |
| **W5c: HC-down `K = 8192`, `KS = 3` (scale-ratio extremes)** | Current (`pre = -kBias*sum(d)`) | `1.490e-03` | `2.799e-01` | `1,997,989` | `6,982,999` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`3.356e-07`** | **`8.326e-05`** | **`165`** | **`727`** | **`4,440×`** |
| **W6a: HC-up `K = 256` (`4` groups × `2` blocks, normal)** | Current (`pre = -kBias*(d0+d1)`) | `1.429e-05` | `7.718e-03` | `8,543` | `21,220` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`7.298e-08`** | **`4.595e-05`** | **`30`** | **`37`** | **`196×`** |
| **W6b: HC-up `K = 256` (scale-ratio extremes)** | Current (`pre = -kBias*(d0+d1)`) | `1.666e-03` | `1.104e-01` | `2,833,387` | `7,700,805` | `1.0×` |
| | **Per-block (`f - kBias`)** | **`6.523e-08`** | **`8.423e-06`** | **`30`** | **`71`** | **`25,540×`** |

---

## 3. Honest Stage 1 Caveat & Recommendation

> [!IMPORTANT]
> **GRF register usage, spill counts, and wall-clock prefill throughput impact are strictly theoretical until measured on live B70 hardware via standalone AOT `.ze_info` inspection and inclusive prefill ABBA benchmarking.** Do NOT assume zero-spill or zero-latency impact from source-level instruction counting alone: adding `f - kBias` (`+1` FP32 vector add/sub per DPAS tile) while removing `dsum`/`pre` changes IGC live ranges and scheduling and must pass standalone AOT `.ze_info` (`0` spill) + inclusive prefill ABBA on `steve-b70s` before any production kernel edit is promoted.

- **Verdict: STAGE 1 PRECISION GO for immediate per-block unbias (`f - 12582912.0f`) to advance to Stage 2 live B70 AOT `.ze_info` + inclusive prefill ABBA qualification.**
- Across real binary16 stored scales, legal `int8_t[32]` blocks, ragged `K`-tails, actual HC-down (`K = 8192`, `KS = 3/4`), and actual HC-up (`K = 256`, 2-block groups), immediate per-block unbias cuts FP32 relative L2 error vs FP64 by **`112×–196×`** on normal rows and **`1,860×–25,540×`** on alternating-scale, paired-cancellation, and scale-ratio-extreme rows (restoring `~6.5e-8..3.4e-7` native FP32 precision).
