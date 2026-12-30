# Issue #585 — NVFP4 One-Shift Unpack (Card-0 B70 Live Microbenchmark)

- **Date:** `2026-12-30`
- **Host / Device:** `steve-b70s` — `Intel(R) Arc(TM) Pro B70 Graphics` (`BMG-G31`, `0000:43:00.0`, Card 0)
- **Screening Basis:** [fp4-585-one-shift-unpack-screen.md](fp4-585-one-shift-unpack-screen.md)
- **JSON Receipt:** [fp4-585-one-shift-live-steve-b70s.json](fp4-585-one-shift-live-steve-b70s.json)
- **Production changes:** **None** (standalone binary, zero engine rebuild)
- **`.ze_info` (cold-DRAM binary):** `images=3, kernels=19, spills=0, spill_kernels=[], resource_kernels=[], private_kernels=0, thread_buffer_kernels=0` (SHA-256 `e6420c9773db5d1ed039e3674b88953c3bc9a0dcb43d6a36f80f98c6d6a0f274`)
- **Checks / Faults:** **`15/15 PASS`**, `PRE_FAULTS_585_COLD=113, POST_FAULTS_585_COLD=113, DIFF_585_COLD=0` (`TOTAL_NEW_GPU_FAULTS=0`; via `journalctl -k -b --no-pager | grep -cE 'Engine reset|GPU HANG|Page fault|fault'`)

## Executive Verdict

- **Target A — ESIMD `unpack_nvfp4_vnni_f16` ([xe2_nvfp4_moe_dpas_m8.hpp](../arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_m8.hpp):190–223): `MODEST_GO` (ALU / L2 / `M=2..8` win; largely bandwidth-hidden at cold-DRAM `M=16..512`)**
  - **`0-ULP` bit-exact** across all `65,536` `uint16_t` halfwords (`262,144` halfs, including `+0.0`, `0x0200` / `0x8200` subnormals, and `0x8000` `-0.0`).
  - **`0` spills / `0` private / `0` thread-buffer** across all 19 kernels.
  - **Unpack-only ALU ceiling:** **`1.297×–1.302×` (`−22.89%..−23.21%`)**.
  - **L2-warm (`~1.34 MiB` unique weights):** **`1.088×–1.106×` (`−8.09%..−9.61%`)** across `M=2..512` (see JSON `target_a_esimd_dpas_l2_warm_ref`).
  - **True cold-DRAM (`48 MiB` ring, `27.0 MiB` unique weights/pass, distinct per-pass output slices):** **`1.035×–1.046×` (`−3.41%..−4.40%`)** at `M=2..8`, compressing to **`1.000×–1.017×` (`−0.03%..−1.63%`)** at `M=16..512` behind GDDR6 bandwidth! *(Thanks to Codex Astra 6.3 P1 #5 for catching the initial `1.34 MiB` L2-resident indexing bug.)*
  - **Prototype mismatch note:** Initial `indep` prototype used inline signed `(h0 << 4) >> 3` expressions and produced **`98,304` mismatches** under `icpx 2026.3.0 / ocloc 26.44`. Switching to unsigned `uint16_t` left-shift plus an explicit `es::simd<int16_t, 32>` variable before arithmetic `>> 3` eliminated all mismatches (`0/262,144`). Exact root cause was not isolated between signed-left-shift UB vs IGC expression folding.
- **Target B — SPMD `hpair<SH>` ([xe2_nvfp4.hpp](../arcane/include/kernels/quant/xe2_nvfp4.hpp):387–392): `REJECT`**
  - `0` mismatches across `262,144` words, **but `0.578×` (`+73.11%` slower)** due to scalar `uint32_t` ↔ `int16_t[2]` split/repack overhead.

## Target A — ESIMD `unpack_nvfp4_vnni_f16` ABBA Results

### Unpack-Only ALU Ceiling

| Variant | Latency (ms) | Speedup vs Old | Delta | `0-ULP` |
|---|---:|---:|---:|---|
| `old` (production) | `0.2606` | `1.000×` | — | ref |
| `chained` (`uint16_t` `u <<= 4` → `int16_t` `>> 3` `& 0x8E00u`) | **`0.2009`** | **`1.297×`** | **`−22.89%`** | `PASS` |
| `indep` (`uint16_t` `u << {4,8,12}` → `int16_t` `>> 3` `& 0x8E00u`) | **`0.2001`** | **`1.302×`** | **`−23.21%`** | `PASS` |

### True Cold-DRAM `48 MiB` Ring (`27.0 MiB` unique weights/pass, distinct outputs) + `xmx::dpas<8, RM>`

| `M` | `RM` | Passes | `old` (ms) | `chained` (ms / speedup / delta) | `indep` (ms / speedup / delta) | `0-ULP` |
|---:|---:|---:|---:|---|---|---|
| 2 | 2 | 1 | `0.0429` | `0.0414` (`1.036×` / `−3.51%`) | `0.0415` (`1.035×` / `−3.41%`) | `PASS` |
| 4 | 4 | 1 | `0.0432` | `0.0416` (`1.038×` / `−3.66%`) | `0.0415` (`1.040×` / `−3.86%`) | `PASS` |
| 8 | 8 | 1 | `0.0451` | `0.0432` (`1.043×` / `−4.08%`) | `0.0431` (`1.046×` / `−4.40%`) | `PASS` |
| 16 | 8 | 2 | `0.0983` | `0.0983` (`1.000×` / `−0.03%`) | `0.0980` (`1.003×` / `−0.35%`) | `PASS` |
| 32 | 8 | 4 | `0.1960` | `0.1955` (`1.003×` / `−0.27%`) | `0.1928` (`1.017×` / `−1.63%`) | `PASS` |
| 64 | 8 | 8 | `0.3947` | `0.3896` (`1.013×` / `−1.31%`) | `0.3920` (`1.007×` / `−0.68%`) | `PASS` |
| 128 | 8 | 16 | `0.7999` | `0.7925` (`1.009×` / `−0.92%`) | `0.7940` (`1.007×` / `−0.73%`) | `PASS` |
| 512 | 8 | 64 | `3.2083` | `3.1963` (`1.004×` / `−0.37%`) | `3.2031` (`1.002×` / `−0.16%`) | `PASS` |

*(For comparison, the initial `1.34 MiB` L2-warm run measured `1.088×–1.106×` across `M=2..512`; raw values preserved in [fp4-585-one-shift-live-steve-b70s.json](fp4-585-one-shift-live-steve-b70s.json).)*

## Target B — SPMD `hpair<SH>` ABBA Results

| Variant | Latency (ms) | Speedup vs Old | Delta | `0-ULP` |
|---|---:|---:|---:|---|
| `old` (production) | **`0.0683`** | `1.000×` | — | ref |
| `one_shift` (`int16_t[2]`) | `0.1182` | `0.578×` | `+73.11%` slower | `PASS` |

## Promotion Recommendation

Target A (`uint16_t` left-shift + explicit `es::simd<int16_t, 32>` arithmetic `>> 3` `& 0x8E00u`) is a clean `0-ULP`, `0-spill` candidate for Inkling-2-Mini **small-`M` / L2-warm** regimes (`~3.5%–4.4%` cold at `M=2..8`, `~8%–10%` L2-warm), but **mostly bandwidth-hidden (`0.0%–1.6%`)** at cold-DRAM `M=16..512` — qualify end-to-end on Inkling-2-Mini before claiming E2E gain. Keep **Target B** (`xe2_nvfp4.hpp:hpair<SH>`) untouched.
