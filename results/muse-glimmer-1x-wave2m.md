# Muse Glimmer 1.5 (`UD-Q5_K_XL`, 1× Arc Pro B70) — Wave-2M Receipt

models: opus=fa2-exact-0ulp+wiring kimi=k3.1-pro(fa2-proto+exp)+k3.2-flash(harness+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0
- **Title:** Tier 2B Lossless `0-ULP` `FA2-128 Exact` (`EsimdFa2Attn128ExactKernel`, `0` barriers, `grf_size<128>`) + `df2_ll` Fast Speculative Drafter (`B70_MUSE_DF2_FAST_DRAFT`, `+0` kernels, `0-ULP` emitted tokens)
- **Binary:** `acc403ef962da767051cf4c9fea26ef08fe9456ba280c9ae8a7a44f2c279233c` (`243M`, dual-installed to `arcane/build/b70_engine` and `~/.local/bin/b70_engine`; baseline Wave-2L `de845820ed53a2fc5b2162aaba06bc5b25486974ac41684bb0c47922f7ff1735`, `HEAD = 8ce48bf73b`)
- **Scope (`muse_tu.o` ONLY):**
  - `arcane/src/models/muse_glimmer_fa2_128.hpp` (`EsimdFa2Attn128ExactKernel`, `fa2_exact::exp`, `fa2_128_exact_ok`, `try_launch_fa2_128_exact`, LPG/host stubs)
  - `arcane/src/models/muse_glimmer_tree.hpp` (`fa2_128_exact_policy_enabled`)
  - `arcane/src/models/muse_glimmer_dflash.hpp` (by-value `fast_draft` remapping to `balanced_mode_` inside drafter only)
  - `arcane/src/models/muse_glimmer_graph.hpp` (`B70_MUSE_FA2_128_EXACT`, `B70_MUSE_DF2_FAST_DRAFT`, startup logs)
  - `arcane/tests/test_muse_2m_fa2_exact_gpu.cpp` (new, decoupled, `12s` compile, `3` kernels)
  - Zero `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o`, `arcane_zeinfo.py`, or `MuseLayerKvDesc` edits.
- **Build & Spill Audits:** `build.sh` `rc=0` in `770s` (`243M`, `muse_tu.o` + `mla_moe_tu.o` rebuilt, `6/8` reused); `arcane_zeinfo.py --baseline` `images=62`, `kernels=5758 (+7)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`; raw `audit.py` on `b70_engine`: `{'kernels': 626, 'bad': 0}` (`+1` Muse kernel); `syn.sh bmg` `rc=0, 74s, 0e/0w`, `syn.sh lpg` `rc=0, 47s, 0e` (4 pre-existing `xe2_ops.hpp:2682` warnings).

## Env Rollback Switches
- `B70_MUSE_FA2_128_EXACT` (auto/`1`; `=0` falls back to `launch_gqa_attn_impl<false>`; active at `M >= 32`, FP16 K/V, with `B70_FA_XMX` & `B70_FA_XMX_EXT` on; also covers `B70_MUSE_FA2_128=0` fallback).
- `B70_MUSE_DF2_FAST_DRAFT` (auto/`1`; `=0` restores exact Lossless drafter kernels; target verifier stays 100% `SimtXmx` + `Schedule::Serial` + FP16 KV; `HostCacheKey` unaffected).

## Key Technical Breakthroughs (`grf_size<128>` ceiling, `0` spills, `0` barriers, `20 KiB/WG` thread-private SLM)
- **Root cause of Stage 1's `1–2 ULP` diff & `3,328 B` spill:** ESIMD flushed denormals, used approximate `1/x`, and fused `sum * alpha + mass` even with `-ffp-contract=off`.
- **Exact math fix:** `sycl-floating-point-control` (`round_to_nearest | denorm_allow`), `es::div_ieee`, runtime-arg anti-contraction `uint32_t(a.M < 0)`, and `fa2_exact::exp` matching `sycl::exp` on **all `2^32` inputs**.
- **Memory & occupancy:** moved `Q` into thread-private SLM (`2,048 B` Q + `512 B` score per thread = **`20 KiB/WG` thread-private SLM**), `0` barriers, `IN_FLIGHT=2` + `lsc_prefetch_2d`, staying inside `grf_size<128>` with `0` spills.

## Dual Read-Only Audits & Folded Fixes (0 P0s)
- **Carbon Pro (`de57de0d`):** `SHIP` (`0 P0 / 0 P1 / 2 P2 / 4 P3`) — folded `IsESIMDKernel=false` comment fix and gated `df2_fast_active` startup log wording.
- **Codex Astra 6.3 `high` (`task-5337`):** `FIX-FIRST` (`0 P0 / 1 P1 / 2 P2 / 1 P3`) — ALL folded: P1 `uint32_t(a.M < 0)` runtime-arg anti-contraction zero (replaces `tid / H_WG`); P2#1 explicit paired `max(x[0:16], x[16:32])` before `hmax`; P2#2 `sum.merge(kept + mass, sees)` and masked `denom=1.0f` before `es::div_ieee`; P3 clarified `FA2-128 exact` startup log wording.

## Standalone Card-0 Verification (`t2m_fa2_exact`, `12s` compile, `audit {'kernels': 3, 'bad': 0}`)
- **`Part A`:** `checks=48 failures=0`.
- **`Part A2 exp`:** **`0 differences in 2^32 arguments`** (`fa2_exact::exp` vs `sycl::exp`).
- **`Part B`:** **`644 cases in 0.948 s, nan_pairs=191232 nan_sign_diffs=0 checks=1981 failures=0`**.
- **Cold-DRAM ABBA (`128 MiB` flush, `rounds=5`, `13` layers, `ref / exact`):**

| KV / SWA | `M` | `pos0=0` | `pos0=2048` | `pos0=4096` | `pos0=8192` |
|---|---|---|---|---|---|
| global | `256` | `3.853x` (`34.8 us/L`) | `8.284x` (`200.0 us/L`) | `7.786x` (`411.3 us/L`) | `7.139x` (`883.7 us/L`) |
| global | `512` | `4.820x` (`73.8 us/L`) | `5.672x` (`505.8 us/L`) | `5.330x` (`1022.7 us/L`) | `5.249x` (`2021.8 us/L`) |
| swa=`2048` | `256` | `3.840x` | `4.457x` (`250.3 us/L`) | `4.461x` | `4.466x` |
| swa=`2048` | `512` | `4.808x` | `3.893x` | `3.910x` | `3.898x` |

## Live Card-0 ABBA (`B70_PROF=1`, `TOTAL_NEW_GPU_FAULTS=0`, ALL Lossless SHAs `0-ULP` EXACT)

### `plain_ll` (`FA2_OFF` vs `ON`)
| Workload | `FA2_OFF` (`tok/s`, `ms`) | Wave-2M `ON` (`tok/s`, `ms`) | Speedup / Delta | vs Wave-2K | SHA (`12`) |
|---|---|---|---|---|---|
| `P2048` | `723.7` (`2830.1 ms`) | **`792.2` (`2585.1 ms`)** | **`+9.5%`, `-245 ms`** | **`1.78x`** (`444.2 tok/s`) | `72bbf20b2ce6` |
| `P4096` | `700.3` (`5848.8 ms`) | **`790.9` (`5179.2 ms`)** | **`+12.9%`, `-670 ms`** | **`1.80x`** (`439.3 tok/s`) | `e3e04cea2f5e` |
| `code` | — | `622.9 P / 22.50 D` | `0-ULP` | — | `dfddca5525e4` |
| `math` | — | `696.8 P / 22.50 D` | `0-ULP` | — | `6b8fa94bc693` |
| `prose` | — | `636.0 P / 22.48 D` | `0-ULP` | `attention 4.921 → 1.244 ms` (`3.96x`, `0.45%` wall) | `2876ef1b54c0` |

### `df2_ll` `DF2_FAST_DRAFT` ON vs OFF (`math_g128`, SHA `41873888adcf`, `0-ULP`, identical `tok/step`)
| `spec` | Decode OFF → ON (`tok/s`) | Prefill OFF → ON (`tok/s`) | `df2_draft` (`ms`) | `df2_commit prefill` (`ms`) | `tok/step` OFF / ON |
|---|---|---|---|---|---|
| `s3` | `54.25 → 57.82` (`+6.6%`) | `582.9 → 662.6` (`+13.7%`) | — | — | — |
| `s7` | `57.41 → 62.46` (`+8.8%`) | `583.4 → 655.0` (`+12.3%`) | `14.727 → 6.384` (`2.31x`) | `28.164 → 1.920` (`14.67x`) | `5.52 / 5.52` |
| `s15` | `54.77 → 60.33` (`+10.1%`) | `583.0 → 653.5` (`+12.1%`) | `21.022 → 5.270` (`3.99x`) | `28.295 → 1.956` (`14.47x`) | `9.07 / 9.07` |

### `df2_ll` `s3` `gen=256` (`0-ULP`)
- `code`: `48.68 D` (`586.3 P`, `dfddca5525e4`)
- `math`: `57.62 D` (`674.5 P`, `6b8fa94bc693`)
- `prose`: `37.98 D` (`612.2 P`, `2876ef1b54c0`)

### `df2_ll` `DDTree=1` Probe (`DF2_FAST_DRAFT=1`, all `0-ULP`)
| `spec` | `code` D (`tok/s`) | `math` D (`tok/s`) | `prose` D (`tok/s`) |
|---|---|---|---|
| `s7` | `38.30 → 41.85` (`+9.3%`) | `61.05 → 65.61` (`+7.5%`) | `28.75 → 31.70` (`+10.3%`) |
| `s15` | `22.28 → 26.48` (`+18.9%`) | `45.44 → 52.24` (`+15.0%`) | `15.31 → 18.65` (`+21.8%`) |

### `df2_spd` (`B70_PROF=1`, zero regression vs Wave-2L)
- `P2048`: `2068.6 tok/s` (`990.1 ms`, `72bbf20b2ce6`)
- `math`: `1705.5 P / 172.79 D` (`6b8fa94bc693`)
- `code`: `1313.4 P / 94.63 D`
- `prose`: `1546.5 P / 61.85 D`
- Wave-2L prefill ratio (`cur/base`): `P2048 0.9982`, `math 1.0013`, `code 1.0462`, `prose 0.9991`.

### Safety
- `O mode 0/1/0/2/0` ×5 all `14e42e803951`, `code64=874876ba89b7`, CLI `17*23=391` PASS, `TOTAL_NEW_GPU_FAULTS=0`.

## Next (Wave-2N — Scouted via Carbon Pro `8a3ac0d3`)
1. **Rank #1 — `B70_MUSE_BAL_M16=1`:** ~20 LOC, `0` kernels, `0 B` VRAM → fixes `{6,3,15}` `M=8` trap (`df2_bal 98.7–106.4 → ~120.4 tok/s`, `+13–22%`).
2. **Rank #2 — `M=17..32` SplitKernel + `Q5_K down WK=3` + `ddtree_cut`:** `SplitKernel WM=2, WN=2, MT=2 P32_OUT` for `M=17..32` + `kL1CachedPastL2=3` + `Q5_K down WK=3` + `ddtree_cut` sweep → breaks `Wide-DDTree M=32` wall (`58.0–59.8 → ~50.2–51.8 ms/step`, `df2_spd 120.4 → ~127–133 tok/s`, `df2_bal → ~127–133 tok/s`).
3. **Rank #3 — `ToScratch32` contiguous scales:** contiguous `[K/256][pad32(M)][8]` scales (`P32_ROW=true`, cuts `P32_ALL=1` overhead `+2.95 → ~+0.2–0.4 ms/step`, `1.6–2.4x` lower `relL2`).
