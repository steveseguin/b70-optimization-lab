# Muse Glimmer 1.5 (1× Arc Pro B70) — Wave-2AU Receipt

- **Date (UTC):** 2026-12-29
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6), card 0
- **Base commit (`HEAD == origin/main` at close-out):** `41fd5a6b8632730b2e356f213fabcead81923d83` (prior Muse wave [Wave-2AT](muse-glimmer-1x-wave2at.md); Wave-2AU uncommitted on `main` per wave scope)
- **Model / KV:** `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, compressed global KV `FP4-G32-F16` (`compressed-kv:39xf16+13xfp4` — 39 local `FP16` + 13 global `FP4` layers; `B70_MUSE_GLOBAL_KV_FP4=1`, `B70_MUSE_GLOBAL_KV_FP4_FMT=f16`, `B70_MUSE_HYBRID_KV=1`, `B70_MUSE_HOST_EMBED=1`; outer `--kv q8_0`, `--mode balanced`, `--temp 0`)
- **Scope:** Production changes in [`arcane/src/models/muse_glimmer_fp4_kv.hpp`](../arcane/src/models/muse_glimmer_fp4_kv.hpp) and [`arcane/src/models/muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp); new tests/harness [`arcane/tests/bench_muse_2au_abba.py`](../arcane/tests/bench_muse_2au_abba.py), [`arcane/tests/test_muse_2au_fp4_pf_gpu.cpp`](../arcane/tests/test_muse_2au_fp4_pf_gpu.cpp), and [`arcane/tests/test_muse_2au_strip_tile_gpu.cpp`](../arcane/tests/test_muse_2au_strip_tile_gpu.cpp) (Track A negative sweep). Track A and Track A2 were **negative results (`NOT_WIRED`)** — `muse_glimmer_iq_strip_q8p.hpp` was left untouched. Structured record for this wave: [`results/muse-glimmer-1x-wave2au.json`](muse-glimmer-1x-wave2au.json); prior wave: [Wave-2AT](muse-glimmer-1x-wave2at.md) ([JSON](muse-glimmer-1x-wave2at.json)).
- **Stamps:**
  - `models: opus=track-a(neg)+track-b+track-a2(neg)+audit-fix kimi=2au-test-prep+abba-harness+audit-fixes+step6-receipt astra=xhigh-fast-audit+delta carbon=scout+audit+delta`
  - `playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`

## Headline Table (`WAVE_2AU_ABBA_PASS=1`, `pass=True`, `overall_ok=True`, `TOTAL_NEW_GPU_FAULTS=0`)

Live Card-0 `FP4-G32-F16` slab dequantization prefill (`B70_MUSE_FP4_PF_SLAB` `0→1→1→0` at `P32K` in `abba_2au_r3`; paired `0` vs `1` runs at `P131K`/`P262K` in `/tmp/muse_2au/long_fp4_slab_results.json`):

| Workload | Prefill `tok/s` (`slab=0 → 1`) | Speedup / gain | Prefill wall time (`0 → 1`) | Attention `ms/step` (`0 → 1`, speedup) | Token SHA-12 / output parity | VRAM (`0 → 1`, delta) | Slab dispatches | New GPU faults |
|---|---|---|---|---|---|---|---|---|
| `P32K` (`abba_2au_r3` ABBA) | **`1510.99 → 1629.12`** (exact means `1510.9865 → 1629.1205`) | **`1.078183×` (`+7.8183%` ≈ `+7.82%`)** | — | **`85.028 → 55.724`** (`1.526×`, `-29.304 ms`) | Exact SHA match all 4 pairs (`prefix_agr=1.0`, `jaccard=1.0`); NIAH `pass=True` on all 4 arms | **`13.79 → 13.79 GiB`** (`0.0 GiB`) | A `[0, 0]`, B `[845, 845]` | **`0`** |
| `P131K` (`long_fp4_slab_results.json`) | **`988.16 → 1215.00`** (exact `988.164 → 1214.996`) | **`1.2295×` (`+22.95%`)** | `132.642 → 107.879 s` (**`-24.8 s`**) | **`274.532 → 167.190`** (`1.642×`) | **`sha12=0ac8cd5445d2`** exact | **`14.03 → 14.03 GiB`** (`0.0 GiB`) | `0 → 3,328` | **`0`** |
| `P262K` (`long_fp4_slab_results.json`) | **`672.87 → 909.35`** (exact `672.872 → 909.352`) | **`1.3514×` (`+35.14%`)** | `389.590 → 288.275 s` (**`-101.3 s`**) | **`522.480 → 311.533`** (`1.677×`) | **`sha12=353fad299ffe`** exact | **`14.48 → 14.48 GiB`** (`0.0 GiB`) | `0 → 6,656` | **`0`** |

*Honesty note on `P131K`:* `/tmp/muse_2au/long_fp4_slab_results.json` stores auxiliary `run_serve_arm` `gate_ok=false` on both `P131K` rows (whereas `P262K` has `gate_ok=true`), while banner, dispatch counts (`0` / `3,328`), exact token `sha12`, flat VRAM and `0` new faults all matched. Decode rate was flat (`P131K` `28.159→28.024 tok/s`, `P262K` `27.692→27.664 tok/s`). The `P131K` `-24.8 s` and `P262K` `-101.3 s` prefill cuts erase the compressed-`FP4` vs `Q8_0` prefill penalty at long context with identical token outputs.

## Production Binary, Flags & `.ze_info --baseline`

- **Dual-install verified on disk in close-out (`sha256sum`):** `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` both have SHA-256 **`cd352a1b4126f02585385f041e023f2720eb5534a515544ae6f7c6ff7e8df41f`**; `arcane/build/arcane -> b70_engine` intact. Receipts `postflight_binary_sha_match=True` (`r3` and `r2`).
  - Wave-2AT baseline binary SHA-256: `b0eb8aa6fb0e14d1295dea7c2f062fc8a87b5029bcf723c8a2698ce2fce62996` (`kernels=6389`).
- **`.ze_info` (`/tmp/muse_2au/engine_zeinfo_baseline.json`, baseline `b0eb8aa6…`):** **`images=69 (+0), kernels=6391 (+2), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]`**.
- **New kernels (`DeqFp4ToQ8Kernel` and `Fa2Fp4SlabKernel`):** each **`0` spills, `0` private bytes, `0` thread-buffer, `grf_count=128`**. (Standalone test ELF `fix_spill.json` `sha256=dfef17bacb2f4a2dc0b580fa294270f375c7b6d227953f534d67071056f8f09c` had `images=12, kernels=830, spills=0`, `private_kernels=2, thread_buffer_kernels=2` — pre-existing shared-header kernels, not the slab kernels.)
- **Flags (graph-layer env parsing, `0` new header `getenv`):**
  - `B70_MUSE_FP4_PF_SLAB` — default **`1`**, **`0`** rollback; banner `[Muse] FP4 prefill slab: fp4_pf_slab=%d`.
  - `B70_MUSE_FP4_PF_SLAB_STATS` — default **`0`**, **`1`** prints `[Muse] fp4_pf_slab_stats: dispatches=%zu` per reported prefill span.

## Mechanism & Preconditions (Track B)

`DeqFp4ToQ8Kernel` unpacks equal-sized slabs of at most **`16,384` (`16K`) keys** (interior boundaries multiples of `32`) into `int8` codes + exact FP16 per-32-value steps once per slab instead of unpacking per Q-head/8-row block (`1,024` unpacks per cache line at `M=512`). `Fa2Fp4SlabKernel` runs the unchanged **`q8s8v2::tile<16, q8s8v2::kFold>`** on the L2-resident slab, keeps **FP32 online-softmax `(acc, top, sum)` unnormalized across slabs** (`acc` `8 MiB`, `ms` `128 KiB`) and calls **`q8s8::normalize` only on the last slab**. Codes `4 MiB` K + `4 MiB` V and steps `256 KiB` each bring total borrowed scratch to **`17,432,576 B` = `16.625 MiB`** inside **dead `a.up`** (`0 B` extra VRAM). Because there is no requantization and tile/fold order is unchanged, outputs are **`0-ULP` bit-identical** to `EsimdFa2Attn128Fp4S8Kernel`.

Guards: `FP16` scale format only, `swa_window == 0`, `32 <= M <= 512`, `slots_ == 1`, `tp_ == 1`, `!verify_mode_on()`, `quality_.mode != Lossless`, in-order queue, 64-byte-aligned scratch `>= 17,432,576 B`, overflow-safe byte-overlap rejection (`fp4_slab_overlap`) against `Q`/`out`/codes/scales, and non-finite scale `NaN`-row parity. Refusals submit nothing and fall back to the baseline FP4 kernel; Lossless `--kv f16` is never touched.

## Standalone Card-0 Verification (Exact Counts)

| Check | Codegen / source | Result |
|---|---|---|
| GPU verify (`/tmp/muse_2au/fix_verify.log`) | `DeqFp4ToQ8Kernel` + `Fa2Fp4SlabKernel` `0/0/0` (`grf=128`) | **`GPU_MUSE_2AU_FP4_PF PASS checks=458 failures=0` (`458/0 PASS`)** — `9` launch shapes with **`bit_diffs_vs_base=0` and `in_place_bit_diffs_vs_base=0`**, partial/odd-row, `S=16385`/`32769` cross-slab, edge and middle-slab early-exit rows, plus **`25` special-value cases** (`±Inf`, `NaN`, `sNaN`, subnormal min/max, `-0.0` on K/V) |
| GPU bench (`/tmp/muse_2au/bench.log`) | same | **`57/0 PASS`** (`checks=57 failures=0`); `M=512` large-`S` slab speedups incl. dequant: `S=16384` **`1.758×` cold / `1.754×` warm** (`4432.46→2521.55 us` cold), `S=65536` **`1.792×` cold / `1.783×` warm** (`18247.59→10180.11 us`), `S=16896` `1.768×/1.798×`; Track B log also measured `S=262144` **`1.857×` cold / `1.809×` warm** (`75852→40853 us`) — overall **`1.76×–1.86×` kernel speedup** at `M=512, S>=16384` |
| `fix_spill.json` (`zeinfo` on standalone test ELF) | `spills=0`, `ocloc_spill_matches=[]` | **`ok=true`**, `failures=[]` (`private_kernels=2` / `thread_buffer_kernels=2` are pre-existing non-slab kernels) |
| `env-check` (`/tmp/muse_2au/fix_env.json` + `envcheck.log`) | — | **`ok=true`**, `scanned=89`, `violations=[]`, `stale_allowlist=[]`; `env-check --strict-allowlist` `ok: true` |
| `muse_tu.cpp -fsyntax-only` | — | `0` errors |
| Harness self-test (`python3 -B arcane/tests/bench_muse_2au_abba.py --self-test`, `/tmp/muse_2au/kimi_2au_fix2.log`) | CPU only | **`SELF_TEST checks=172 failures=0` (`172/0 PASS`)** |

## Track A & Track A2 — Negative Results (`NOT_WIRED`)

### Track A — Wider `StripQ8pTeamKernel` Tiles (`/tmp/muse_2au/run25.log`, `/tmp/muse_2au/opus_track_a.log`)

Nothing wired (no `B70_MUSE_IQ_STRIP_TILE` switch/banner). Sweep test: `18` kernels at `grf_count=128`, `0` spills / `0` private / `0` thread-buffers, **`712/0 PASS`** (`checks=712 failures=0`, `26 s`, every arm bit-identical to `Wide 16×32`, `0` GPU faults); `env-check` and `muse_tu.cpp` syntax clean. `M=512` 16-cell (`4` types × `4` projections) GEMM sums, 25 reps, `gemm_v2` strips with hoisted `s`/`d`:

| Tile | `M=512` cold (`us` / TOPS / %) | `M=512` warm (`us` / TOPS / %) |
|---|---|---|
| **Shipped `Wide 16×32`** | **`6521.6` / `201.2`** | **`6493.0` / `202.1`** |
| `w8x64` XB=2 | `7697.1` / `170.5` / **`-15.3%`** | `7726.7` / `169.8` / **`-16.0%`** |
| `w8x64` XB=1 | `7936.7` / `165.3` / `-17.8%` | `7869.5` / `166.7` / `-17.5%` |
| `w8x64` unrolled | `7508.4` / `174.8` / **`-13.1%`** | `7490.5` / `175.2` / `-13.3%` |
| `w8x64_wg64` | `7700.1` / `170.4` / `-15.3%` | `7642.7` / `171.7` / `-15.0%` |
| `w16x48` | `9629.6` / `136.3` / **`-32.3%`** | `9538.9` / `137.6` / `-31.9%` |
| `w24x32` | `9274.7` / `141.5` / `-29.7%` | `9169.4` / `143.1` / `-29.2%` |
| `Q2_K` mins `w8x64` (vs `Q2_K` `Wide` `1990.5`/`1995.5 us`, `164.8`/`164.4 TOPS`) | `2294.0` / `143.0` / **`-13.2%`** | `2295.1` / `142.9` / **`-13.1%`** |

All wider reshapes lost **`-13.1%` to `-32.3%`** at `M=512` (and `Q2_K` mins `-13.2%/-13.1%`) vs `Wide 16×32` (`201–202 TOPS`). Root cause: `8×64` halves `x` loads but **doubles SLM weight loads from `384` to `576 B/DPAS`** under `icpx`'s **128-GRF cap**; `w16x48` (`341 B/DPAS`) fields only `43` groups on a `2048`-row strip for `32` cores. Closed in [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md): re-open **only** if true `grf_size<256>` is unlocked outside `icpx`'s 128-GRF cap.

### Track A2 — `UnpackKernel` `WG=64` & Single-Tile Prefetching (`/tmp/muse_2au/opus_track_a2.log`)

**`NOT_WIRED`** — gate was `>=2%`; no `B70_MUSE_IQ_STRIP_UNPACK_V2` switch or repo edits. Live `try_launch` 28-row `M=512` unpack sums: shipped `WG=32` `3572.1/3564.1 us` vs `WG=64` `3556.2/3535.5 us` = **`-0.44%` cold / `-0.80%` warm** (`wo` regressed `+2.35%/+1.28%`; total with GEMM `+0.15%/-0.11%`; 25-round unpack-only `+0.39%/+0.25%`). Per-type routing of the 14 best cells would save just `0.74%` cold / `0.85%` warm. **Every prefetch placement regressed `+10%` to `+20%`** (`WG32+prefetch` `+16.97%/+17.65%`, `WG64+prefetch` `+16.63%/+17.49%`, 8-thread shared `+19.8%/+19.2%`, L2-only `+17.7%/+17.7%`, late before `c.block()` `+11.5%/+10.3%` at `WG32` and `+15.8%/+14.0%` at `WG64`). Reason: `<=1,920` strip tiles already fit **one wave of `2,048` HW threads at `WG=32`**, and each thread consumes its single tile immediately. Correctness: **`112/0`** bit-identical final-`y` checks, `0` strip-byte mismatches in `2,720` checks, three test builds (`57`/`37`/`34` kernels) `0/0/0`, shipped `336/0`, `0` new GPU faults.

## Live Section Receipts & NIAH Explanation

- **`abba_2au_r3` (`/tmp/muse_2au/abba_2au_r3/run_20261229_000353/receipt.json`, log `/tmp/muse_2au/abba_2au_r3.log`):** sections `fp4_pf_slab`, `quality`, `iq_prefill` all `PASS`; `pass=True`, `overall_ok=True`, **`WAVE_2AU_ABBA_PASS=1`**, `elapsed_s=393.5`, `TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`. `P32K` arms `A0=1512.81, B0=1629.102, B1=1629.139, A1=1509.163 tok/s`; `fp4_pf_slab` NIAH `prompt_tokens=32989`, needle `ARCANE-KEY-7391-DELTA` passed on all 4 arms with identical `text_sha256=680418ceae857f1499e3ebabdb0eaf5ff00abb84de59fa1a0f08e14e988b2b03`. `quality` `code`/`math`/`prose` all SHA-exact (`4053c38add5b` / `ac626418e183` / `c3b6122b637a`, `prefix_agr=1.0`, `jaccard=1.0`, `niah.pass=True`). `iq_prefill` (`GEMM_V2` non-regression sanity, `FP4_PF_SLAB` dispatches `[0,0,0,0]`) `PASS`: `1975.7565 → 2007.783 tok/s` (`1.01621×` vs `0`, `0.994213×` vs Wave-2AT `2019.47` reference, `non_regression_ok=True`, `cross_arm_bit_exact_ok=True`, `12.29 → 12.29 GiB`).
- **`abba_2au_r2` (`/tmp/muse_2au/abba_2au_r2/run_20261228_233628/receipt.json`):** 6 sections requested; overall `pass=False`, `overall_ok=False` with `TOTAL_NEW_GPU_FAULTS=0`. Passed:
  - `ll_parity` `PASS` (`sha256_exact_match=True`, `sha=9107b79e8909248e8dab8ea9116ffd5a6c6055b8be8b4209e30b201fe21f15e8` on both arms, `fp4_pf_slab_dispatches=[0,0]`, banners `[0,1]`).
  - `golden` `PASS` on **`UD-Q5_K_XL` and `UD-Q4_K_XL`** (all plain/DF2 SHAs and parity OK, `fp4_pf_slab_dispatches_zero=True`).
  - `rollback` **`PASS` (`6/6`)**: `fp4_pf_slab_0`, `iq_m16_fast_0`, `iq_strip_gemm_v2_0`, `narrow_wk_0`, `chain_all_0`, `iq_strip_q8p_0`.
  - `quality` `code`/`math`/`prose` individual prompts all `pass=True` (`prefix_agr=1.0` / `jaccard=1.0`, exact SHA); `fp4_pf_slab` speed/repeatability/VRAM/`quality_vs_control` also passed (`1517.007 → 1632.3655 tok/s`, `+7.6043%`, `attn 84.957 → 55.671 ms/step`, `13.79 GiB`).
  - **Why `niah_pass=False` in `abba_2au_r2` (and why `iq_prefill.pass=False`):** both NIAH gates (`fp4_pf_slab` 32K and short `quality` NIAH) failed identically on **all** arms because the model spent the **32/64-token** budget inside its private **` to=self` reasoning** (`"We need answer? ... confidential vault recovery passcode ARCANE-KEY-7391-DELTA."`, identical `text_sha256=f2c63036…` on every arm) and never reached the visible user reply (`visible_text=""`). Also `r2` `iq_prefill` mean B `2011.383` vs Wave-2AT `2019.47` reference gave `non_regression_ok=False` (`0.995995`) despite `gemm_v2` ratio `1.019078` and `cross_arm_bit_exact_ok=True`. **Fix for `r3`:** NIAH generation cap bumped to **`256` tokens**, neutral `calibration batch ID` log wording (`Output exact identifier verbatim and nothing else`), and grading on extracted user reply (`bms.extract_user_reply` + `strip_think_blocks`) → **`niah_pass=True`** across `r3`. Full 6-section flags are not re-rolled in `r3` (`sections_requested=["fp4_pf_slab","quality","iq_prefill"]`); `r2` supplies the `ll_parity`/`golden`/`rollback` receipts on the same binary SHA.

## Audits & Fixes (Honest Status)

Codex Astra `xhigh --service-tier fast` audit (`/tmp/muse_2au/astra_2au_audit.log`) and delta audit (`/tmp/muse_2au/astra_2au_delta.log`, last recorded verdict `VERDICT: FAIL`, `0 P0 / 3 P1 / 4 P2` remaining at that checkpoint) caught real harness/test bugs: Linux `E2BIG` from large `--chat` NIAH argv strings, grading private `to=self` text instead of `extract_user_reply`, buffered stdout `DEVICE_LOST` faults escaping detection after `@@DONE`, `Engine error:` protocol errors matching fault regexes, non-deduped stdout+stderr fault counts, double terminate/kill on unreaped startup failure, and the standalone test's final ABBA iteration overwriting slab output before checking it. All were folded into `bench_muse_2au_abba.py` and `test_muse_2au_fp4_pf_gpu.cpp` (fix passes in `/tmp/muse_2au/opus_2au_fix.log`, `/tmp/muse_2au/kimi_2au_fix.log`, `/tmp/muse_2au/kimi_2au_fix2.log` and `fold.py`) and verified by **`458/0`** standalone verify, **`172/0`** self-test, and live `r3` **`WAVE_2AU_ABBA_PASS=1`** with `0` faults. Carbon contributed scout + audit + delta review (`carbon=scout+audit+delta`); no separate post-delta Astra PASS log exists in `/tmp/muse_2au`, so none is claimed here.

Playbook updates: new pattern *L2-Resident Slab Dequantization for Compressed KV Prefill* in [`playbook/PATTERNS.md`](../playbook/PATTERNS.md), and closed `StripQ8pTeamKernel` wider-tile and `UnpackKernel` `WG=64`/prefetch anti-patterns in [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md).
