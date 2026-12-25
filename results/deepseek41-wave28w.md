# Wave-28W — DeepSeek-V4.1-Flash-1214 `0-ULP` `TopkDpasWide32` + Adaptive `iters` + `RoPE` CS Table Reuse

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `2df3875568b28b130f03877ecc2335de4dff7ba5400043d42e45997101b6e743` (`226 MiB`, baseline W28V `cf75f1126d35`)
- **Build:** 1-TU (`mla_moe_tu.o` only, `7/8` reused), `images=62`, `kernels=5307 (+3)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 77s warnings=0`, `XELPG rc=0 57s warnings=0`
- **Flags:** `B70_DSV41_TOPK_WIDE32=1`, `B70_DSV41_ROPE_CS_REUSE=1` (no `HostCacheKey` bit; `0-ULP` bit-exact)
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot / `27.543 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** `10/10` exact `0-ULP` parity (`4/4` Lossless + `6/6` Balanced), `0` WARN, `C=20` coherence `20/20 OK`, `TOTAL_NEW_GPU_FAULTS=0`

## Audits & Fixes Folded

- **Carbon Pro `8bb4aa66`:** `GO` (`0/0/4 P2`)
- **Codex Astra 6.3 `high` (`task-112174`):** `0/2/4 P2` (`32,784` scorer cases & `1,092` sorting-network stages PASS). All fixes folded: clamped `topk_wide32_merge_lanes` against `max_work_group_size`, enforced 16B alignment (`scores`/`idx`/`stride`) + `max_wg >= 256` before `select_topk_wide32`, fixed `1064`B comment, added `rk.sel_scores &&` guard in `rope_cs_table`, logged `topk_wide32=%d rope_cs_reuse=%d` on `ready in` line, and wrapped `arcane/tests/test_w28w_dsv41_topk_wide32_gpu.cpp` in `#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)`.
- **Periodic Astra 6.3 `xhigh` sweep (`2c2a383e7a..7af2fbc512`, W28T–W28V):** `GO` (`0/0/4 P2`).

## Card-4 Microbenchmark (Opus 5.6, `/tmp/w28w_opus_report.md`)

- `select_topk_wide` at `M=17..32` (`1,550` rows, `32` slots): **`226–248 → 77–95 µs` (`2.5–3.2×`)**: `Dedup 19→12.3 µs`, `Score 43–69→28–49 µs` (adaptive `iters`), `Merge 170–173→42.5–53 µs` (`256→1,024` lanes).
- `1,160/1,160` `memcmp`, `245/245` `RoPE` CS reuse checks, `grf=128 spill=0 priv=0 tb=0`, `0` faults.

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W28W=0 | W28W=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | `4/4` exact | `0-ULP` |
| Balanced parity (`code/math/prose/P2048/P4096/P8192`) | — | `6/6` exact | `0-ULP` |
| `canon_mean` (Balanced) | `93.19` | `93.26` | `+0.08%` |
| `P2048` (Balanced) | `1,735.07` | `1,734.53` | `-0.03%` |
| `P4096` (Balanced) | `1,869.66` | `1,869.68` | `+0.00%` |
| `P8192` (Balanced, peak `2,168.21`) | `2,165.91` | `2,165.39` | `-0.02%` |
| `ep_prof_P4096` (Balanced) | `1,758.82` | `1,773.52` | `+0.84%` |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w28w_off` vs `w28w_on`)

| Workload | C | Off Out / Steady | On Out / Steady | Off / On PF | Off / On RPM | Off / On ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `134.9 / 208.3` | `134.7 / 204.6` | `1549.5 / 1546.3` | `31.6 / 31.6` | `47.5 / 47.5` |
| `independent` | 32 | `162.4 / 264.4` | **`162.5 / 263.2`** | `1546.0 / 1541.5` | **`38.1 / 38.2`** | **`51.9 / 50.6` (-1.3)** |
| `shared_prefix` | 16 | `260.0 / 276.4` | **`260.0 / 276.5`** | `6586.4 / 6599.6` | `60.9 / 60.9` | `47.2 / 47.2` |
| `shared_prefix` | 32 | `408.5 / 427.6` | **`410.9 / 430.1`** | `6639.9 / 6633.8` | **`97.5 / 98.7` (ATH)** | **`51.1 / 50.1` (-1.0)** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W28V (`17,067` tok) | W28W (`17,089` tok) | Delta |
|---|---:|---:|---:|
| `select_topk_s` | `0.812906 s` | **`0.597594 s`** | **`-215.3 ms` (`-26.5%`, `1.36×`)** |
| `handoff_engram_s` | `0.920654 s` | `0.886438 s` | `-34.2 ms` |
| `Out tok/s` / `Steady` | `379.1 / 395.2` | **`384.6 / 401.5`** | **`+1.45%` / `+1.59%`** |
| `RPM` / `ITL p50` | `90.6 / 56.1 ms` | **`91.6 / 55.1 ms`** | `+1.0 rpm` / `-1.0 ms` |
