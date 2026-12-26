# Muse Glimmer 1.5 (`UD-Q5_K_XL`, 1× Arc Pro B70) — Wave-2N Receipt

models: opus=bal-m16+mt4-gu32-down4 kimi=k3.2-flash(harness+runner+receipts) astra=xhigh-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0
- **Title:** Tier 1A+1B Balanced `M=16` Parity (`B70_MUSE_BAL_M16=1`, `+0` kernels, `0 B` VRAM) + 1-Fold `MT=4, WM=1, WK=1 P32_OUT` `gate_up` & `MT=4, WK=4` `down` (`M=17..32`, `B70_MUSE_KQ_GU32_P32=1`)
- **Binary:** `55cb8a1d0a07bce484eb3da463e9c45307362eb3736cb92a3d34a03cf91b79df` (`243M`, dual-installed to `arcane/build/b70_engine` and `~/.local/bin/b70_engine`; baseline Wave-2M `acc403ef962da767051cf4c9fea26ef08fe9456ba280c9ae8a7a44f2c279233c`, `HEAD = b83f6e7861`)
- **Scope (`muse_tu.o` ONLY):**
  - `arcane/src/models/muse_glimmer_graph.hpp` (`B70_MUSE_BAL_M16=1` auto/`1`, packed-count + `kq_xmx_on_`/`q8p_xmx_on_` + min-M + `kq_int8_on()` guard, sticky lifetime-once log, `O mode` switching, `Q4_K` Meta untouched)
  - `arcane/src/models/muse_glimmer_kq_int8.hpp` (`kGu32Ks=1, kDown32Ks=4`, `past_l2_m32`, `MT=4 WM=1 WN=2 P32_OUT` for `p256` & `p32` with `if (i & 1) d = -d;` & `mac_p32` exact bias cancellation, `B70_MUSE_KQ_GU32_P32=1` rollback, `B70_MUSE_KQ_NO_EXACT` standalone guard)
  - `arcane/tests/test_muse_2f_gu_down_p32_gpu.cpp` (updated for 1-fold / `2N` contracts)
  - `arcane/tests/test_muse_2g_m32_p32_gpu.cpp` (updated for `2N` contracts)
  - `arcane/tests/test_muse_2n_m32_gu_p32_gpu.cpp` (new)
  - Zero `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o`, `arcane_zeinfo.py`, `muse_spec_policy.hpp`, or `MuseLayerKvDesc` edits.
- **Build & Spill Audits:** `syn.sh lpg` `OK` (`0e`); `build.sh` `rc=0` in `774s` (`243M`, `6/8` reused); `arcane_zeinfo.py --baseline` `images=62`, `kernels=5763 (+5)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`; raw `audit.py` on `b70_engine`: `{'kernels': 634, 'bad': 0}`.

## Env Rollback Switches
- `B70_MUSE_BAL_M16` (auto/`1`; Balanced `M=16` parity with `+0` kernels and `0 B` VRAM; `=0` restores Wave-2M Balanced `M=8` tile selection).
- `B70_MUSE_KQ_GU32_P32` (default `1` in Balanced/Speed for `M=17..32`; `=0` rolls back to the Wave-2M `gate_up`/`down` kernels; Lossless `0-ULP` path is unaffected).
- `B70_MUSE_KQ_NO_EXACT` (standalone guard switch in `muse_glimmer_kq_int8.hpp`).

## Key Architectural Pivot (Data-Driven)
- **First sweep (`t2n_sweep`, `WM=2, WN=2, MT=2 P32_OUT`):** 10–30% slower than baselines (`Q5_K gu p256` `636–643 us` vs `447 us`, `Q5_K down WK=3` `255 us` vs `220 us`) because `WM=2` loads and folds every tile twice.
- **Pivoted to 1-fold `MT=4, WM=1` (`t2n_sweep_v2`, `W2N_SWEEP=1`):** `WK=1` beat `WK=2/4` by `25–30%` (zero K-split reduction barrier, and `kPastL2` on `Q5_K` eliminates L2 thrashing).
- **Bias cancellation math:** `mac_p32` cancels `kBiasF` (`1.5*2^23`) exactly per 32-K block versus `close_block`'s `dsum*kBiasF` cancellation (`~5e-5 relL2` difference between the two rounding orders, mathematically confirmed by Codex Astra `xhigh`).

## Dual Read-Only Audits (`0 P0` on both)
- **Carbon Pro (`ac84e2a6`):** `FIX-FIRST` (`0/1/2/4`) — production code clean; folded stale `2F` assertions, `bal_m16` `kq_xmx_on_`/`q8p_xmx_on_` + min-M guard, `past_l2_m32` comment, and `2N` `kGu32Ks=1` + `p256 edge_x` test coverage.
- **Codex Astra 6.3 `xhigh` (`task-5614`, 4-wave `2K–2N` cumulative sweep):** `0/1/4/2` — barriers, SLM, cache hints, `p256` math, and `2K–2M` cumulative interactions all PASS; confirmed `mac_p32` vs `close_block` cancellation math; kept `B70_MUSE_KQ_GU32_P32=1` default ON in Balanced/Speed (`Lossless 0-ULP` unaffected, `=0` rollback tested, live ABBA verified `{0,1}`).

## Standalone Card-0 Verification (`t2n_prod_post`, `78s`, `audit {'kernels': 398, 'bad': 0}`)
- **`GPU_MUSE_2N PASS checks=381 failures=0`:** production `kGu32Ks=1` + `p256 edge_x` + `0`-byte-diff `memcmp == 0`. (In the exploratory `t2n_sweep_v2` `W2N_SWEEP=1` sweep, 54 `close_block` bit-comparison checks differed at `~5e-5` `relL2` due to `mac_p32` vs `dsum*kBiasF` bias-cancellation order; the production bit-exact test gate passes `381/381`.)
- **`gate_up` `M=32` production bench:**

| Quant | Input | Baseline (`us`) | Wave-2N (`us`) | Bandwidth | Speedup |
|---|---|---|---|---|---|
| `Q5_K` | `p256` | `445.57` (`WK4 WM2 FP32`) | **`377.81`** (`MT4 WK1 kPastL2`) | `483.7 GB/s` | `1.179x` |
| `Q6_K` | `p256` | `485.36` (`WK4 WM2 FP32`) | **`440.99`** (`MT4 WK1 L1C=0`) | `494.5 GB/s` | `1.101x` |
| `Q5_K` | `p32` | `553.28` (`MT4 WK1 P32_OUT`) | **`448.91`** (`MT4 WK1 kPastL2`) | `407.1 GB/s` | `1.233x` |
| `Q6_K` | `p32` | `507.29` (`MT4 WK1 P32_OUT`) | **`503.65`** (`MT4 WK1 L1C=0`) | `432.9 GB/s` | `1.007x` |

- **`down` `M=32` (`t2n_sweep_v2` `p32`):** `Q5_K` `MT4 WK4 L0` `221.30 -> kPastL2` `203.13 us` (`449.8 GB/s`, `1.090x`); `Q6_K` `WK3 L0` `263.23 -> WK4 L0` `256.82 us` (`424.5 GB/s`, `1.025x`).

## Live Card-0 ABBA (`B70_PROF=1`, `TOTAL_NEW_GPU_FAULTS=0`, `WAVE2N_LIVE_ALL_PASS`)

### Lossless `0-ULP` Golden Parity (`7/7` exact SHAs)
- `plain_ll`: `code/math/prose/P2048` all exact (`plain_ll P2048` `803.8 tok/s` prefill, SHA `72bbf20b2ce6`; decode `22.49 D`, SHAs `dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0`).
- `df2_ll_s3`: `code/math/prose` `48.67 / 57.73 / 38.00 D` (all `0-ULP` golden SHAs).

### `df2_bal` `BAL_M16=0 -> 1` (`+0` kernels, `0 B` VRAM)
| Workload | `BAL_M16=0` (`tok/s`) | `BAL_M16=1` (`tok/s`) | Delta | `tok/step` OFF → ON | `wall` (`ms`) |
|---|---|---|---|---|---|
| `code` | `88.70` | `97.64` | `+10.1%` | — | `47.05 → 47.78` |
| `math` (exact Lossless SHA `6b8fa94bc693`) | `126.15` | `185.49` | `+47.0%` | — | `47.13 → 47.50` |
| `prose` | `55.19` | `59.67` | `+8.1%` | — | `46.84 → 47.41` |
| **Mean** | **`90.01`** | **`114.27`** | **`+26.9%`** | **`4.54 → 5.83`** | **`47.01 → 47.56`** |

### `df2_spd_wide` (`Wide-DDTree M=32`, `cut=0.02`) `GU32_P32=0 -> 1`
- **Per-step timings (`ms`):** `gate_up` `24.15 -> 19.16` (`-4.99 ms`), `down` `14.85 -> 12.32` (`-2.53 ms`), `wall` `60.94 -> 53.12` (`-7.82 ms`).
- **Decode throughput (`tok/s`):**
  - `code`: `88.16 -> 109.75` (`+24.5%`, `+16.0%` vs `spd_w0` `94.63`)
  - `math`: `152.81 -> 166.49` (`+9.0%`)
  - `prose`: `51.16 -> 58.36` (`+14.1%`)
  - **Mean:** **`97.38 -> 111.53 tok/s` (`+14.5%`, beats `spd_w0` `109.73`)**.
- **`cut` sweep & drift controls:** `cut=0.02 / 0.01 / 0.005` virtually tied (`111.53 / 111.46 / 111.28 tok/s`); `w0_post` control drift `1.0` (`109.728 -> 109.732 tok/s`); `df2_bal_wide_best` `106.17 tok/s`.

### Safety
- `O mode 0/1/0/2/0` ×5 all `14e42e803951`, `code64=874876ba89b7`, CLI `17*23=391` PASS, `TOTAL_NEW_GPU_FAULTS=0`.

## Next (Wave-2O — Scouted via Carbon Pro `fecc8561`)
1. **Rank #1 — Head shortlist + fused Top-16:** zero-copy BPE-prefix (`gpt2`/`inkling2`) + EOS band `12500` + dynamic active-band `df2_head` shortlist + fused Top-16 (`-1.35 to -1.55 ms/step`, `0 B` VRAM, `100% 0-ULP` target verify).
2. **Rank #2 — Fixed-budget Wide-DDTree + Graft:** fixed-budget Wide-DDTree (`B=31`, `cut=0.0` fill) + Graft CPU n-gram branch (`0 ms` extra GPU wall on `M=32`, `+2–6%` `tok/step`).
3. **Rank #3 (deferred) — `df2_ffn` & `df2_conv_proj`:** `df2_ffn` (`down WK=3` + `Q4_K kPastL2` + `P32_OUT`) + `df2_conv_proj PARTS=1` (`-0.30 to -0.45 ms/step`).
4. **Closed / explained levers:** `~22 ms` prefill idle gap is one-time req-1 lazy JIT warmup (`99.4–99.7%` busy on req 2+); last tap is `il=50` (`df2_commit` `0.36 ms`, skip overlap); SYCL Graph deferred (`< 0.35 ms/step`); `kq_qkv_mixed WM=2` dropped (`0.03%`).
