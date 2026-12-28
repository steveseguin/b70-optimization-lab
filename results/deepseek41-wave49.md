# Wave-49 — DeepSeek-V4.1-Flash-1214 (`mla_moe_tu.o`)

- **Date:** 2026-12-28 (UTC)
- **Models:** `models: opus=W49 kimi=W49 astra=W49 carbon=W49`
- **Playbook:** `playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`
- **Baseline:** `451c96d1d9` (`ed22c9248133455ac177b836576284007ca2f67863439656ce62477bd7eb5e4e`)
- **Wave-49 Binary:** `b7b522e2a584f4b8e663bec92c76d4ac72b247ed29bb61b2c70bc3ce497e8225` (`64` images, `6182` kernels [`+12` vs W48], `spills=6 [+0]`, `private=19 [+0]`, `thread_buffer=31 [+0]`, `new_or_changed=[]`)
- **Hash-pinned headers intact:**
  - `xe2_dsv41_lossless_mla_fast.hpp`: `7305a8497fe7e53828c9d0d7f329aa975bf9777ee54677e2d8dc8227442e6bd9`
  - `qwen4_q8p_prefill_fast.hpp`: `2f8e74ae105b71cfe653f40d60bec60883a301189f71b1b4011f216fe8ee0b9b`
  - `qwen4_hc_prefill_fast.hpp`: `2ee0de59511f118e8315a855a5355c0e9ed9b17e4b7822023f5abac43a59e8e2`
- **HostCacheKey / VRAM:** `0` new bits, `0 B` extra VRAM

## Summary

- **Track A — `B70_DSV41_HC_PF_1PASS` (default ON, exact `"0"` rollback, Claude Opus 5.6 `high`) — SHIPPED (`0-ULP`):**
  - Balanced 1-pass `hc_norm` (`Combine=true`, `M=160..512`, `PfTransposeKernel` + `PfRowKernel<0/1>`, `fp_mode::denorm_allow`, `max_work_group_size >= 512`). Keeps the collapsed row `h` in registers until RMSNorm finishes (writing `cur` once) and transposes `w_fn` into `491,520`-float scratch (`rk.q`) per ≤256-row wave.
  - `Combine=false` (`try_hc_entry_fast`) reached `1.09×` cold at `M=512` (below the `1.15×` gate) and was left off. Uncached cache hints on `streams` were `2–6×` slower and dropped.
  - **Card-4 ABBA (`0000:a3:00.0`, `48/48` bitwise cases `0` diffs, `grf=128 spill=0 priv=0 ptmb=False`):**
    - Cold: `M=160` **`1.516×`** (`103.1→68.0 µs`), `M=256` **`1.356×`** (`134.2→99.0 µs`), `M=384` **`1.208×`** (`212.1→175.5 µs`), `M=512` **`1.330×`** (`295.0→221.8 µs`)
    - Rotated: `1.366× / 1.303× / 1.191× / 1.228×`
    - Realistic live-`f` + write-back: `1.147× / 1.202× / 1.142× / 1.265×`
- **Track B1 — `B70_DSV41_Q8P_SLM_PF` (default ON, exact `"0"` rollback, Kimi K3.1 Pro `high`) — SHIPPED (`0-ULP`):**
  - Cross-model read-only reuse of hash-pinned `qwen4_q8p_prefill_fast.hpp` (`!B70_SHARED_HOST_ONLY && !B70_XE_LPG`), gated on `qwen4_q8p::shape_ok` and 64B alignment.
  - **Card-4 cold-DRAM ABBA (`n=25`, `0` diffs):** `sh_down` `M=128/256/512` **`1.141× / 1.685× / 1.494×`**, `wo_b` `M=256/512` **`1.727× / 1.839×`**, `sh_gate_up` **`1.255–1.960×`**, `wq_a` **`1.283–1.352×`**.
- **Track B2 `Q6_V2` — `B70_DSV41_LL_PF_Q6_V2` (default ON, exact `"0"` rollback, Kimi K3.1 Pro `high`) — SHIPPED (`0-ULP`):**
  - Barrier-free, zero-SLM `x0`/`x1` register double-buffering in `LlPfFastQ6Kernel<FAM, C, true>`, keeping default L1/L2 caching (no `WSTREAM`).
  - **Card-4 cold-DRAM ABBA (`n=20`, `0` diffs):** `q6k_wq_b` `1.004–1.019×`, `q6k_wo_b` `1.014–1.030×`, `q6k_wq_a` `1.026–1.042×` (`M=512` `0.990×`), `q6k_wo_a` `1.010–1.025×`, `q6k_dual_qkv` `1.009–1.040×`, `q6k_engram` `1.020–1.021×` (`-303 µs/pass` at `M=512`).
- **Pruned / Reverted NO-GOs:**
  - `Q8_WSTREAM` (`0.952–1.011×`, single `1.054×` outlier `wq_a M=32`), `Q5_WSTREAM` (`0.994–1.019×`), `Q6_WSTREAM` (`0.951–0.972×` regression across shapes), `Q5_V2` (`0.981–1.021×`, `640 B` spill on `kShexp`), and B3 `B70_DSV41_LOSSLESS_MLA_V4_OPT` (`0.975–1.008×`, `-2.5%` on `ratio=0`, fully reverted).
- **Track C — Kimi K3.2 Flash `high`:** Created `arcane/tests/test_dsv41_w49_cpu.py` (`19/19 PASS`), registered in `.github/workflows/repository-hygiene.yml` (`--require-track-a --require-b1 --require-b2-q6`).

## Dual Independent Read-Only Audits

- **Gemini 4 Carbon Pro:** CLEAN on all 3 production tracks (`0` P0/P1 in engine code); flagged CI test false-pass gaps (fixed).
- **Codex Astra 6.3 (`high`):** Caught Track A **P0** (`PfRowKernel` missing `fp_mode::denorm_allow`) + **P2** (`max_work_group_size >= 512` check) + `test_dsv41_w49_cpu.py` false-pass/CI gaps (fixed & re-verified); B1 and Q6 runtime CLEAN.
- **Pre-build gates:** `test_dsv41_w46` (`10/10`), `w47` (`7/7`), `w48 --require-track-a` (`8/8`), `w49 --require-track-a --require-b1 --require-b2-q6` (`19/19`), `syn.sh default` (`rc=0`), `syn.sh lpg` (`rc=0`).

## Live `6× B70 EP=6` Verification (`W49_LIVE_DONE ok=True`)

- `TOTAL_NEW_GPU_FAULTS=0`, `journal_k_b_delta=0`, `journal_cursor_delta=0`, `elapsed=2711.0s`.
- **Balanced 4-arm ABBA + rollbacks (`B70_DSV41_HC_PF_1PASS=0`, `B70_DSV41_Q8P_SLM_PF=0`) — exact identical 64-token SHAs across all 6 arms:**

| Workload | `old_a1` | `new_b1` | `new_b2` | `old_a2` | Old Mean | New Mean | Delta | Speedup | `rb_hc_pf_1pass` | `rb_q8p_slm_pf` | SHA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P2048`** | 809.31 | 793.73 | 793.56 | 807.59 | 808.450 ms | **793.645 ms** | **-14.805 ms** | **`1.01865×` (+1.87%)** | 805.53 ms | 787.65 ms | `9fae1f63581f` |
| **`P4096`** | 1347.64 | 1325.96 | 1317.64 | 1345.60 | 1346.620 ms | **1321.800 ms** | **-24.820 ms** | **`1.01878×` (+1.88%)** | 1348.59 ms | 1315.44 ms | `447a25d6b990` |
| **`P8192`** | 2411.67 | 2350.21 | 2351.10 | 2409.30 | 2410.485 ms | **2350.655 ms** | **-59.830 ms** | **`1.02545×` (+2.55%)** | 2411.52 ms | 2365.15 ms | `6178bd65d940` |

- Balanced domain decode `code/math/prose`: `160.395/160.349/157.808 → 160.457/160.339/157.876 tok/s` (exact SHAs `4a87fac3b105` / `0017d9f29463` / `bf2fa7f0150e`). Note `rb_hc_pf_1pass` returns straight to W48 (`805.53/1348.59/2411.52 ms`), confirming Track A delivers essentially the full live Balanced speedup; `rb_q8p_slm_pf` is within single-arm noise on P2048/P4096 and `+14.5 ms` slower on P8192.
- **Lossless 4-arm ABBA + rollback (`B70_DSV41_LL_PF_Q6_V2=0`) — exact identical 64-token SHAs across all 5 arms:**

| Workload | `old_a1` | `new_b1` | `new_b2` | `old_a2` | Old Mean | New Mean | Delta | Speedup | `rb_q6_v2` | SHA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P2048`** | 4307.62 | 4302.88 | 4286.52 | 4327.34 | 4317.480 ms | **4294.700 ms** | **-22.780 ms** | **`1.00530×` (+0.53%)** | 4331.81 ms | `9fae1f63581f` |
| **`P4096`** | 6996.69 | 7014.75 | 7005.74 | 7042.64 | 7019.665 ms | **7010.245 ms** | **-9.420 ms** | **`1.00134×` (+0.13%)** | 7020.01 ms | `447a25d6b990` |
| **`P8192`** | 12722.60 | 12674.92 | 12696.43 | 12687.30 | 12704.950 ms | **12685.675 ms** | **-19.275 ms** | **`1.00152×` (+0.15%)** | 12734.72 ms | `6178bd65d940` |

- Lossless domain decode `code/math/prose`: `81.599/78.178/79.136 → 81.666/81.466/80.078 tok/s` (exact SHAs; `ll_old_a1` had a transient slowdown on math/prose at `74.894/78.166`, while `ll_old_a2` matched `81.461/80.107`). Every workload's `ll_new` mean beat both `ll_old` mean and `ll_rb_q6_v2`.
- **`O mode 0→R→1→R→0` round-trip:** `ok=True`, `rt_exact=True`, `roundtrip_sha_match=True` (`LL0=5083.78 ms`, `BAL=952.80 ms`, `LL_RT=4323.29 ms`).

## Operational Note

- `arcane/scripts/build.sh` links to `/tmp/b70-engine-build/b70_engine` and does **not** automatically overwrite `arcane/build/b70_engine`; always audit `.ze_info` and install from `/tmp/b70-engine-build/b70_engine` and verify the installed SHA-256 matches.
