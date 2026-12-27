# Wave-48 — DeepSeek-V4.1-Flash-1214 (`mla_moe_tu.o`)

- **Date:** 2026-12-27 (UTC)
- **Models:** `models: opus=W48 kimi=W48 astra=W48 carbon=W48`
- **Playbook:** `playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`
- **Baseline:** `4bdb6300d6` (`af3383cbba11ee09b9ac4279fc9a67f36c44abd3cb00c71ef98232c32db2014f`)
- **Wave-48 Binary:** `ed22c9248133455ac177b836576284007ca2f67863439656ce62477bd7eb5e4e` (`64` images, `6170` kernels [`+30` vs W47], `spills=6 [+0]`, `private=19 [+0]`, `thread_buffer=31 [+0]`, `new_or_changed=[]`)
- **Hash-pinned `xe2_dsv41_lossless_mla_fast.hpp`:** intact (`7305a8497fe7e53828c9d0d7f329aa975bf9777ee54677e2d8dc8227442e6bd9`)
- **HostCacheKey / VRAM:** `0` new bits, `0 B` extra VRAM

## Summary

- **Track A — `RaggedH64V3Kernel` (`B70_DSV41_MLA_RAGGED_H64_V3`, default ON, exact `"0"` rollback, Claude Opus 5.6 `high`) — SHIPPED (`0-ULP`):**
  - Replaced V1's K/V format-conversion and SLM transpose overhead with direct gather-K (`es::gather<uint32_t, 128, 8>`), transposed-V DPAS with single-gather P, `16h×1t` Q·Kᵀ / `16h×32d` P·V thread split (halving K/V SLM loads), 2D block loads for Q, and split-barrier fetch/K-store overlap (`SLM=131072 B`, `grf=128 spill=0 priv=0 ptmb=False`, `8/8` entries `BAD=[]`).
  - V1 `RaggedH64Kernel` remains untouched for exact `"0"` rollback and contexts exceeding `2,097,152` compressed rows (`32-bit` offset guard).
  - **Card-4 Post-P0 Cold-DRAM ABBA (`n=30`, `1,160` cases + `200` repeats, `0` differing bits, `0` GPU faults):**
    - Prod `<1,0,0>` (`M=512, sel=512, r=16`): `565.6 → 470.8 µs` (**`1.201×`**)
    - Prod `<1,0,0>` (`M=512, sel=512, r=1`, all 512 keys visible): `1047.0 → 851.0 µs` (**`1.230×`**)
    - Early layer `<1,0,0>` (`M=512, sel=0, r=0`): `270.8 → 213.2 µs` (**`1.270×`**)
    - FP4 `<1,0,1>` (`r=16` / `r=1`): `594.5 → 530.2 µs` (**`1.121×`**) / `1155.1 → 1034.2 µs` (**`1.117×`**)
- **Track B — `LlPfFastQ8V2Kernel` / `LlPfFastQ5V2Kernel` (Kimi K3.1 Pro `high`) — NO-GO & REVERTED:**
  - Passed `0` differing bits and `grf=128 spill=0 priv=0 ptmb=False` (`6/6` kernels), **but regressed `0.828×–0.990×` across all 8 shapes** (`wq_b 0.990×`, `wo_b 0.828×`, `sh_down 0.873×`, `wo_a 0.850×`, `shexp 0.863×`, `dual_qkv 0.887×`, `q5k_shexp 0.877×`, `q5k_sh_down 0.850×`).
  - Root cause: per-block/per-quartet `es::fence<local>` + `split_barrier` + SLM round-trips hurt L1-resident low-`MT` (`8–16`) dense prefill kernels (unlike W47A's 512-row skewed MoE `gather` that thrashed L1). Reverted cleanly (`deepseek41_lossless_pf_fast.hpp` untouched).
- **Track C — Kimi K3.2 Flash `high`:** Created `arcane/tests/test_dsv41_w48_cpu.py`, registered in `.github/workflows/repository-hygiene.yml` (`--require-track-a`, `python3 -B`), and built `/tmp/w48_live_gate.py`.

## Dual Independent Read-Only Audits

- **Codex Astra 6.3 (`high`):** Caught **P0** null-pointer arithmetic UB in `RaggedH64V3Kernel::fetch()` on empty compressed tiles (`!(mine ? s.any[1] : s.any[0])` falling through to `a.comp + dim` and FP4 null base), plus P1 inverse-RoPE FMA note and P1/P2 gaps in `test_dsv41_w48_cpu.py`.
- **Gemini 4 Carbon Pro:** Independently caught the exact same `fetch()` empty-tile null-pointer UB, plus the same `test_dsv41_w48_cpu.py` gaps and `python3 -B` CI nit.
- **Fixes Applied:** Added `if (!(mine ? s.any[1] : s.any[0])) { s.k = 0u; return t; }`, tightened `test_dsv41_w48_cpu.py` (exact `SLM`/`slm_init<SLM>()`, paired `signal`/`wait`, `n_comp <= V3::kMaxCompRows`, non-negated dispatch, V1 `else` fallback, quoted colon-path regex), re-verified on Card 4 (`W48A_REVERIFY_OK`), passed `11/11` DeepSeek CPU suites + strict `w46`/`w47`/`w48 --require-track-a`, and passed `syn.sh default` (`rc=0 97.97s`) and `syn.sh lpg` (`rc=0 56.98s`).

## Live `6× B70 EP=6` Verification (`W48_LIVE_DONE ok=True`)

- `TOTAL_NEW_GPU_FAULTS=0`, `journal_k_b_delta=0`, `journal_cursor_delta=0`.
- **Balanced 4-arm ABBA + `bal_rb_mla_v3` (`B70_DSV41_MLA_RAGGED_H64_V3=0`) — exact identical 64-token SHAs across all 5 arms:**

| Workload | `old_a1` | `new_b1` | `new_b2` | `old_a2` | Old Mean | New Mean | Delta | Speedup | `rb_mla_v3` | SHA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P2048`** | 847.32 | 816.10 | 811.15 | 840.32 | 843.820 ms | **813.625 ms** | **-30.195 ms** | **`1.03711×` (+3.71%)** | 840.32 ms | `9fae1f63581f` |
| **`P4096`** | 1396.15 | 1364.14 | 1360.17 | 1405.77 | 1400.960 ms | **1362.155 ms** | **-38.805 ms** | **`1.02849×` (+2.85%)** | 1400.21 ms | `447a25d6b990` |
| **`P8192`** | 2503.20 | 2444.74 | 2446.41 | 2515.61 | 2509.405 ms | **2445.575 ms** | **-63.830 ms** | **`1.02610×` (+2.61%)** | 2501.27 ms | `6178bd65d940` |

- Domain decode `code/math/prose`: `160.415/160.447/157.728 → 160.385/160.102/157.684 tok/s` (exact SHAs `4a87fac3b105` / `0017d9f29463` / `bf2fa7f0150e`).
- **Lossless golden regression check:** `P2048=4309.03 ms`, `P4096=7053.81 ms`, `P8192=12720.65 ms` (all 3 golden SHAs exact).
- **`O mode 0→R→1→R→0` round-trip:** `ok=True`, `rt_exact=True`, `roundtrip_sha_match=True` (`LL0=5111.4 ms`, `BAL=989.84 ms`, `LL_RT=4298.73 ms`).

*(Note: initial `bal_new_b1` hit a transient host `MemAvailable 244 MiB < 256 MiB` load abort and was cleanly completed via `--resume --ll-golden-only` with `ok=True` and zero GPU faults.)*

## Next — Wave-49 (Scout Complete)

- Balanced 1-pass `hc_norm` (`M>=160`, est. `-30 to -38 ms P2048` / `-120 to -152 ms P8192`, diagnosing the 75× under-modeled `streams` traffic).
- Balanced `Q8_0_P` `sh_down` SLM-staged XMX (`qwen4_q8p::Kernel`, `0-ULP`, est. `-8 to -14 ms P2048`).
- Barrier-free Lossless `0-ULP`: `L1<streaming>, L2<cached>` on unique per-thread weight loads (`Q8`/`Q6`/`Q5`) + `Q5_K` `lsc_load_2d` + `Q6_K` `x` dbl-buf + `mla_v4` Pass-1 `k[2][8]`.
- Diagnostic: Card-0 `2400 MHz` + `+24.9%` hit skew (`B70_DSV41_EP_HITS_HIST=1`).
