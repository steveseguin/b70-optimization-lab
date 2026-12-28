# Muse Glimmer 1.5 (1× Arc Pro B70) — Wave-2AP Receipt

- **Date (UTC):** 2026-12-28
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6), card 0, `--kv f16` (full 16-bit KV)
- **Scope:** Muse graph/dflash headers (`arcane/src/models/{muse_glimmer_graph.hpp,muse_glimmer_dflash.hpp,muse_glimmer_dflash_host.hpp}`), new `arcane/src/models/muse_glimmer_iq_strip_q8p.hpp`, new tests `arcane/tests/{test_muse_2ap_iq_strip_gpu.cpp,test_muse_2ap_gumbel_cpu.cpp}`, runner `scripts/bench_muse_2ap_abba.py`, plus docs/receipts. Zero edits to `arcane/include/**`, `mla_moe_tu.o` (source), `AGENTS.md`, `b70_engine.cpp`. No commits or pushes made in this wave.
- **Stamps:**
  - `models: opus=track_a_v1_v2_and_audit_fixes kimi=track_b_and_p1_closure_and_closeout astra=dual_audit_plus_delta_reaudit(headers_0_0) carbon=design_scout_plus_dual_audit_plus_delta_PASS(0_0_5)`
  - `playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)`

## Headline Results

1. **Track A — On-the-Fly INT8 Weight-Strip Unpack + L2-Bounded K-Chunking (`<= 14 MiB`) + Wide `16×32` Tile (`B70_MUSE_IQ_STRIP_Q8P=1` default, Balanced/Speed prefill only):**
   - **Live Card-0 ABBA (`GSQ-RCO-IQ3_XXS` Balanced `P2048`, `0→1→1→0`):** **`665.098 → 1,172.214 tok/s` (`1.7625×`, `+76.25%`, receipt ratio `1.762469`)** at **`12.29 → 12.29 GiB` VRAM (`0 B` extra VRAM)**. Runs: `A0=665.821` (`disp=0`), `B0=1,173.800` (`disp=1140`), `B1=1,170.627` (`disp=1140`), `A1=664.374` (`disp=0`); `arm0_arm3_greedy_sha_equal=True`, `a0_eq_a1=True`, `b0_eq_b1=True` (`rb_equal=True` on rollback/greedy-equal gates).
   - **Honest precision label:** strip prefill is **lossy vs Balanced FP16 DPAS by rounding activations `x` to `int8`** (weights exact: grid integer codes × unrounded FP32 scales; K-partition-invariant summation). Cross-arm prefill greedy SHAs differ as expected (`a035bd5b990f` arm0 vs `4a3fcd551a13` arm1). **Never used in Lossless, verify (`verify_mode_on()`), decode, `slots != 1` or `tp != 1`** — and `=0` rollback restores exact `arm0` SHA and speed (`iq_strip_0_rollback.iq0_sha_equal=True`).
   - **Standalone kernel bench (`test_iq_strip_v3`, honest shipped `DpasKernel` baseline `<32,2>` for `IQ4_XS`/`Q3_K` and `<16,2>` for the other benched types):** `M=512 warm` combined **`1.99×`** (non-two-scale range **`1.93×–2.39×`** across all 4 shapes; `IQ2_S` `1.35×–1.41×` because its `K/16` scale ratios require two DPAS per 32 K).
2. **Track B — Shared-Seed `philox_gumbel` DF2 Speculative Proposal Alignment (`B70_MUSE_DF2_GUMBEL=1` default, proposal-only `0-ULP`, `0 B` extra VRAM):**
   - **Lossless sampled parity (`--mode lossless`, chain `K=3`, `temp=1.0, top_p=0.95, top_k=64, seed=42`):** **`PASS` on BOTH models — `plain == df2(g1) == df2(g0)` (`100%` exact token SHA match)** while improving sampled decode acceptance:
     - `UD-Q5_K_XL`: total 3-job steps `129 → 123` (`-4.7%`); `prose` steps `52 → 46`, `tok/step` `2.44 → 2.76` (**`+13.1%`**, exact `2.4423 → 2.7609`), `prose` decode `47.247 → 53.336 tok/s` (`+12.9%`).
     - `GSQ-RCO-IQ3_XXS`: total 3-job steps `132 → 124` (`-6.1%`); `prose` steps `52 → 47`, `tok/step` `2.44 → 2.70` (**`+10.7%`**, exact `2.4423 → 2.7021`), `prose` decode `54.131 → 59.93 tok/s` (`+10.7%`).
   - **Balanced sampled decode (`spec=15` DDTree):** flat **`0.992×`–`1.003×`** overall on both models (`PASS` on both): `GSQ-RCO-IQ3_XXS` `158.034 → 156.741 tok/s` (`prose +5.7%` `91.96→97.18`, `code` `103.08→98.29`, `math` `279.07→274.75`, `cross_arm_sha_equal=True`); `UD-Q5_K_XL` `119.944 → 120.274 tok/s` (`prose +2.0%` `74.28→75.78`, `code` `105.30→105.04`, `math` `180.25→180.01`). See anti-pattern notes on why Balanced `DDTree` already covers low-entropy `code`/`math` branches.
   - **Rollback:** `=0` exact rollback verified on all 4 rollback checks; all 4 A/B/parity/rollback sections PASS and `TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`.

## Defaults, Eligibility & Rollbacks

| Lever | Default & Scope | Exactness / Memory Contract | Rollback & Telemetry |
|---|---|---|---|
| IQ weight-strip Q8P (`muse_glimmer_iq_strip_q8p.hpp`) | `B70_MUSE_IQ_STRIP_Q8P=1`; `B70_MUSE_IQ_STRIP_Q8P_MIN_M=256` (default `kMinRows=256`; strict `strtol` requires `2 <= v <= INT_MAX`, full-string match, no leading whitespace, no `ERANGE`, else `WARN` + fallback `256`). Requires `slots_=1, tp_=1, queue==devs_[0].q, !verify_mode_on(), !gather_, mode != Lossless`, `M >= min_m`, and permuted I-quant or K23 DpasKernel eligibility. Covers 10 types (`8` I-quants + `Q2_0` + `Q3_K`; `Q2_K` excluded because of `mins` — caller falls back to `launch_fast_dpas`). Header itself has zero `getenv`. | **Lossy in `x` only** (int8 activation rounding, `~0.62%` `relL2` vs exact-weight FP64 oracle); weights exact. Borrows dead activation buffers (`Room` in `a.attn`/`a.up`/`a.gate`) via `plan()` size/alignment/overlap/overflow checks; `try_launch()` refuses before submitting anything so fallback runs cleanly. **`0 B` extra VRAM** (`12.29 → 12.29 GiB`). Lossless & verify untouched. | `B70_MUSE_IQ_STRIP_Q8P=0` exact rollback verified (`iq_strip_0_rollback` PASS, `iq0_sha_equal=True`). `B70_MUSE_IQ_STRIP_STATS=0|1` (default `0`; `=1` prints per-request `[Muse] iq_strip_stats: dispatches=N` including `0`). |
| DF2 shared-seed Gumbel proposal (`muse_glimmer_dflash{,_host}.hpp`) | `B70_MUSE_DF2_GUMBEL=1` default; active iff `enabled && temp > 0 (finite) && !greedy && !has_rep_penalty && n_banned == 0` and finite valid `top_p`/`min_p`. Inactive at `temp=0` / greedy / rep-penalty / bans → unchanged non-Gumbel code path (bitwise-identical proposals). `B70_MUSE_DF2_GUMBEL_POOL` clamped `[16, 64]` (default `64`). | **Proposal-only `0-ULP`**: target verification and emitted-token verification rules unchanged; Lossless `plain == df2(g1) == df2(g0)` `100%` SHA match. Slot `s` noise `sampler::philox_gumbel(seed, base_pos + s, id)` with `base_pos = uint64_t(pos_)` = target conditioning `abs_pos = pos_ + s` (never `pos_ + s + 1`). USM `k_pool=64` top-k via `launch_df2_local_topk` (`Df2TopKKernel`) borrowing dead `p.s.attn` with bounds/overlap guards (`gumbel_attn_ws_ok`), fallback to preallocated `p.topk_keys` USM — never `sampler::launch_local_topk` on the Gumbel path. **`0 B` extra VRAM** (`14.11 → 14.11`, `22.63 → 22.63 GiB`). | `B70_MUSE_DF2_GUMBEL=0` exact rollback verified (`gumbel0_greedy_golden_{UD-Q5_K_XL,UD-Q4_K_XL}` and `gumbel0_rollback_matches_g0` all PASS). `B70_MUSE_DF2_GUMBEL_STATS=0|1` (default `0`; `=1` prints `[Muse] df2_gumbel_stats: dispatches=N`). |

## Production Binary & `.ze_info --baseline`

- **Dual-installed atomically:** `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` (`arcane` symlink intact). Both re-hashed on disk in close-out to **`7559a84fc5fac453e0ba85242b812fe44acb8dab3e789365d44ac457093a23a4`**. Receipt `postflight_binary_sha_match=True`.
- **`.ze_info --baseline` vs Wave-NC7 (`9d4a726d...`):** `images=69 (+1)`, `kernels=6334 (+17)`, `spills=19 (+0)`, `private_kernels=17 (+0)`, `thread_buffer_kernels=42 (+0)`, **`new_or_changed=[]`** — 17 new spill-free kernels, zero codegen changes to pre-existing kernels.

## Live Card-0 ABBA Details (raw receipts on disk, `--kv f16`)

### Golden Gate: First Full Run vs Exact-Binary Rerun

- **First full live run** (`/tmp/muse_2ap/abba_2ap/run_20261228_170838/receipt.json`, `elapsed_s=454.5`): top-level `pass=False`, `overall_ok=False` **solely** because the `golden` section enforced `tokens_count == gen_limit` (`n_gen=4`) on `P4096_prose`. In the first run's `golden` section, **both `UD-Q5_K_XL` and `UD-Q4_K_XL` already had `shas_ok=True`, `df2_sha_ok=True`, and `df2_parity=True`** (all golden token SHAs matched, including `P4096_prose` `sha12=e3e04cea2f5e`); the only gate error was `P4096_prose: n_gen=1 != gen_limit=4 (early EOS or short generation)` because `P4096_prose` hits its golden EOS at token 1 (`gen_tokens=1, eos=True`). The other 4 sections (`iq_prefill`, `sampled`, `ll_parity`, `rollback`) all had `pass=True`. `total_new_gpu_faults=0` (`journal=0, stderr=0`).
- **Golden-only rerun after harness fix** (`allow_early_eos_jobs={"P4096_prose"}` in `scripts/bench_muse_2ap_abba.py`; **no engine rebuild/relink**): `/tmp/muse_2ap/abba_2ap_golden/run_20261228_171836/receipt.json` on the **exact same binary** SHA-256 `7559a84f...`:
  - `UD-Q5_K_XL`: `pass=True, shas_ok=True, df2_sha_ok=True, df2_parity=True`
  - `UD-Q4_K_XL`: `pass=True, shas_ok=True, df2_sha_ok=True, df2_parity=True`
  - **`pass=True`, `overall_ok=True`, `WAVE_2AP_TRACK_B_PASS=1`, `TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)`.**

### Section 1: `iq_prefill` (`PASS`, Balanced `GSQ-RCO-IQ3_XXS` `P2048`)

| Arm | `B70_MUSE_IQ_STRIP_Q8P` | `P2048` Prefill (`tok/s`) | Prefill `ms` | `iq_strip` dispatches | VRAM (`GiB`) |
|---|---|---|---|---|---|
| `A0` | `0` | `665.821` | `3075.90` | `0` | `12.29` |
| `B0` | `1` | `1,173.800` | `1744.76` | `1140` | `12.29` |
| `B1` | `1` | `1,170.627` | `1749.49` | `1140` | `12.29` |
| `A1` | `0` | `664.374` | `3082.60` | `0` | `12.29` |
| **ABBA mean** | — | **`665.098 → 1,172.214`** (`1.7625×`, `+76.25%`) | — | — | `12.29 → 12.29` (`0 B` extra) |

`arm0_arm3_greedy_sha_equal=True`, `a0_eq_a1=True`, `b0_eq_b1=True`; `=0` rollback equality (`iq0_sha_equal=True`, `rb_equal=True`) verified in `rollback`.

### Section 2: `sampled` (`PASS` on both models; Balanced `spec=15`, `temp=1.0, top_p=0.95, top_k=64, seed=42`, `gen=128`)

| Model | Mean decode `tok/s` (`0 → 1`) | Ratio | `prose` | `code` | `math` | VRAM | Cross-arm SHA vs `g0` |
|---|---|---|---|---|---|---|---|
| `GSQ-RCO-IQ3_XXS` (`balanced_fp16_dpas`) | `158.034 → 156.741` | `0.992×` (`0.991816`) | `91.96 → 97.18` (`+5.7%`) | `103.08 → 98.29` | `279.07 → 274.75` | `14.11 → 14.11 GiB` (`0 B` extra) | `cross_arm_sha_equal=True` (`arm1/2/3_vs_g0` all `True`) |
| `UD-Q5_K_XL` (`balanced_s8_dpas`) | `119.944 → 120.274` | `1.003×` (`1.002750`) | `74.28 → 75.78` (`+2.0%`) | `105.30 → 105.04` | `180.25 → 180.01` | `22.63 → 22.63 GiB` (`0 B` extra) | `arm1_vs_g0=False, arm2_vs_g0=False, arm3_vs_g0=True` |

Within-arm repeatability (`a0_eq_a1`, `b0_eq_b1`) and `gate_ok` pass on every run of both models. The harness reports cross-arm SHA equality separately from the Balanced speed gate: on `UD-Q5_K_XL` `balanced_s8_dpas`, `GUMBEL=1` proposals change non-`0-ULP` Balanced target verify shapes so sampled tokens diverge from `g0`, while the `GUMBEL=0` rollback (`arm3`) matches `g0` exactly.

### Section 3: `ll_parity` (`PASS` on both models; `--mode lossless`, chain `K=3`, `temp=1.0, top_p=0.95, top_k=64, seed=42`, `gen=128`)

`plain == df2(g1) == df2(g0)` on every prompt (`plain_eq_df2_gumbel1_sha=True`, `plain_eq_df2_gumbel0_sha=True`, `parity_errors=[]`) — **100% exact token SHA parity** while proposals only change which candidates are offered to the unchanged target verification:

| Model | Full token SHA-256 (`code` / `math` / `prose`, shared by `plain`, `df2(g1)`, `df2(g0)`) | Steps `G0 → G1` (all 3 jobs) | `prose` steps & `tok/step` | `prose` decode `tok/s` | VRAM (with drafter `G0 → G1`) |
|---|---|---|---|---|---|
| `UD-Q5_K_XL` | `code=47b44573…a5af`, `math=298a1f37…166e`, `prose=18bb7f79…6458` | `129 → 123` (`-4.7%`) | `52 → 46`, `2.44 → 2.76` (`+13.1%`) | `47.247 → 53.336` | `22.63 → 22.63 GiB` (`plain` without draft `20.81 GiB`) |
| `GSQ-RCO-IQ3_XXS` | `code=f0786591…6946`, `math=d9be457d…f7f5`, `prose=8becc488…b550` | `132 → 124` (`-6.1%`) | `52 → 47`, `2.44 → 2.70` (`+10.7%`) | `54.131 → 59.93` | `14.11 → 14.11 GiB` (`plain` without draft `12.29 GiB`) |

Per-prompt step counts (`df2_stats_all`): `UD-Q5_K_XL` `G0=[43, 34, 52]` vs `G1=[41, 36, 46]`; `GSQ-RCO-IQ3_XXS` `G0=[45, 35, 52]` vs `G1=[43, 34, 47]`. Observed `df2_gumbel` startup banner `on` (`G1`) / `off` (`G0`), `gumbel_dispatches_all` for `G1` `[41, 36, 45]` / `[43, 34, 46]` and `0` on all `G0` arms.

### Section 4: `rollback` (`PASS`, all 4 checks)

- `gumbel0_greedy_golden_UD-Q5_K_XL`: `pass=True, shas_ok=True`
- `gumbel0_greedy_golden_UD-Q4_K_XL`: `pass=True, shas_ok=True`
- `gumbel0_rollback_matches_g0`: `pass=True, g0_sha_equal=True` (and dispatch count `0` verified)
- `iq_strip_0_rollback`: `pass=True, iq0_sha_equal=True`

### GPU Faults

`TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)` across both the full run and the golden rerun (`journal_faults=0`, `stderr_faults=0` on every worker). No model server left running.

## `B70_PROF=1` Before → After (`GSQ-RCO-IQ3_XXS P2048`, `2461` tokens, 5 prefill steps)

Raw logs `/tmp/muse_2ap/prof_iq3_p2048.log` (before, `B70_MUSE_IQ_STRIP_Q8P=0` baseline path) vs `/tmp/muse_2ap/prof_iq3_p2048_after.log` (after):

| Prefill bucket | Before `ms/step` | After `ms/step` | Speedup | Launches/step (`before → after`) |
|---|---|---|---|---|
| `gate_up` | `373.775` | `203.372` | `1.84×` | `156.0 → 4,060.0` |
| `down` | `198.126` | `100.954` | `1.96×` | `52.0 → 1,972.0` |
| `qkv_gate` | `81.891` | `48.090` | `1.70×` | `211.0 → 1,099.0` |
| `wo` | `41.191` | `18.318` | `2.25×` | `53.0 → 453.0` |
| **4 GEMMs total** | **`694.983`** | **`370.734`** | **`1.87×`** (`-324.249 ms/step`) | `472.0 → 7,584.0` |

- **`PREFILL` wall under `B70_PROF=1`:** `2461 tok in 3706.13 ms (664.0 tok/s)` → `2461 tok in 2364.54 ms (1040.8 tok/s)`. Bucket `wall` `735.460 → 412.094 ms/step` (`1.49 → 0.837 ms/tok`), `gpu_busy` share `98.4% → 96.2%`, total prefill launches `735.6 → 7,847.6/step` (strip GEMM launches are ~`40–51 us` each vs `388–3,810 us` monolithic generic kernels, so splitting into K-chunked strips cuts aggregate GEMM GPU time nearly in half despite ~10× launch count). `[Muse] iq_strip_stats: dispatches=1425` (`1425` total across the run's prefill calls), `NEW_FAULTS=0`.
- **Sampled decode profile** (`/tmp/muse_2ap/prof_iq3_sampled_df2_after.log`, decode `17` steps / `31` tokens, `1.82 tok/step`, `wall=42.400 ms/step`, `gpu_busy=37.050 ms/step`):
  - `df2_draft = 4.951 ms/step` (vs `5.153 ms/step` in `/tmp/muse_2ap/prof_iq3_bal_df2.log` before).
  - `df2_topk = 0.258 ms/step` vs `0.114 ms/step` before (`prof_iq3_bal_df2.log`) — the wider `k_pool=64` USM pool adds `+0.144 ms/step` of GPU top-k work vs narrow 16-wide top-k, with no per-step `sycl::buffer` allocation and `0 B` extra VRAM.
  - `qkv_gate -> qkv_gate` idle gap `4.643 ms/step` (vs `7.660 ms/step` in `prof_iq3_bal_df2.log`); `df2_gumbel_stats: dispatches=16`.

## Standalone Gates

1. **GPU strip test** (`arcane/tests/test_muse_2ap_iq_strip_gpu.cpp`, binary `test_iq_strip_v3`, compiled with full `build.sh` FP flags `-O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31`):
   - **ELF / spills:** `22/22` kernels (`10 UnpackKernel`, `1 QuantKernel`, `4 StripQ8pTeamKernel` [wide/tall × two-scale], `6 DpasKernel` baselines, `1 CopyKernel`), **`0` spills / `0` private kernels / `0` thread-buffer kernels** (`0/0/0`).
   - **CLI fail-closed:** `OK: --type 6 rejected` (types ≥ 6 have no `DpasKernel` baseline in this test, so full-section runs on them are refused), `OK: empty --only rejected` (`rc=2`, zero tests run is a failure, never a silent pass).
   - `guards`: **`1101/1101`** (`checks=1101 failures=0 PASS`) — `plan()`/`try_launch()` refusal boundaries (`min_strip_bytes()`, 1-byte-short room, alignment, overlap, overflow), swizzle bijections, NaN/Inf/`-0.0`/tiny `x` containment, and **nothing written on refusal**.
   - `exact`: **`1951/1951`** (`checks=1951 failures=0 PASS`) — integer `x` in `[-127, 127]` represented exactly in `int8`, verified against FP64 sums of exact FP32 weights: **`relL2` range `3.504e-08 … 6.401e-07`** (gate `<= 1e-6`), proving **zero weight rounding** across strips and K-parts.
   - `parity`: **`1373/1373`** (`checks=1373 failures=0 PASS`) — gaussian `x` rounded to `int8`: `relL2` range `6.200e-03 … 6.421e-03` (gate `1e-2`) vs FP64 exact-weight sums, with FP16 `DpasKernel` beside it at `M=512` (`relL2` `2.070e-04 … 2.090e-04`).
   - `bench`: **`4752/4752`** (`checks=4752 failures=0 PASS`) — ABBA vs the honest shipped `DpasKernel` baseline as `launch_fast_dpas()` takes it (`2` teams, `wide_rows(t)` rows: **`<32,2>` production baseline for `IQ4_XS` and `Q3_K`**, `<16,2>` for the other benched types), cold (L2 flushed) and warm, `M=512/256/188`; also asserts `wide` `16×32` and `tall` `32×16` tiles give identical bits. **`M=512 warm` combined across all rows: `1.99×`**, `J_FAULTS_BEFORE=4499`, `J_FAULTS_AFTER=4499` (`NEW_FAULTS=0`).
   - **`M=512 warm` per-type ratios (`DpasKernel us / strip us`, `M=512` uses strip path since `min_m=256`):**

     | Shape (`N × K`) | `IQ3_S` | `IQ3_XXS` | `IQ2_S` (two-scales) | `IQ4_XS` (`32/2` base) | `Q3_K` (`32/2` base) | `IQ1_S` |
     |---|---|---|---|---|---|---|
     | `19968 × 6656` (`gate_up`-like) | `2.25×` (`3244.4→1443.0 us`) | `2.13×` (`3056.2→1431.8`) | `1.41×` (`2867.2→2030.3`) | `2.39×` (`3611.2→1509.3`) | `2.22×` (`3350.4→1511.2`) | `2.31×` (`2987.8→1294.7`) |
     | `6656 × 19968` (`down`-like) | `2.03×` (`3546.8→1751.0 us`) | `1.93×` (`3429.5→1774.5`) | `1.35×` (`3253.9→2407.0`) | `2.21×` (`3950.1→1790.0`) | `2.17×` (`3847.1→1770.9`) | `2.00×` (`3274.3→1636.8`) |
     | `4096 × 6656` | `2.15×` (`671.5→312.7 us`) | `2.05×` (`653.8→318.7`) | `1.40×` (`640.1→456.0`) | `2.28×` (`755.7→332.0`) | `2.10×` (`724.8→345.5`) | `2.15×` (`621.0→288.2`) |
     | `6656 × 4096` | `2.23×` (`702.1→315.0 us`) | `2.10×` (`676.5→322.6`) | `1.41×` (`651.8→461.8`) | `2.24×` (`764.2→341.0`) | `1.98×` (`669.9→339.1`) | `2.26×` (`652.6→288.3`) |

   - **Other `M` and explicit skips:** at `M=256` warm ratios are `1.09×–1.49×`; at `M=188` the graph stays on `DpasKernel` (`min_m=256`, because `M=188` lost in v1 and standalone warm is only `1.03×–1.21×`). In this standalone binary, `Q2_0`, `IQ1_M`, `IQ2_XS`, `IQ2_XXS` have no `DpasKernel` baseline instantiated, so the test prints explicit `SKIPPED bench of <type>: no DpasKernel in this test` lines (never silent skips) and refuses `--only bench` on them with exit `2`.
2. **CPU Gumbel unit test** (`arcane/tests/test_muse_2ap_gumbel_cpu.cpp`, compiled with `-O2 -std=c++20 -Wall -Wextra -Werror`): **`PASS checks=5347 failures=0`** (zero compiler warnings) — covers pool truncation order (`top_k`/`top_p`/`min_p` before Gumbel), fixed-point mass math matching `xe2_sampler.hpp`, `abs_pos` alignment on both chain (`positions[m]=pos_+m`) and tree (`positions[m]=pos_+depth`, parent `depth[m]==s`, explicit guard `abs_pos != pos_ + s + 1`), inactive-mode passthrough (`temp=0`, rep penalty, bans), pool clamping and env parsing.
3. **ABBA runner self-test:** `python3 scripts/bench_muse_2ap_abba.py --self-test` → **`SELF_TEST checks=147 failures=0`** (fail-closed mutations, cursor/fault/reap guards, per-request dispatch checks, CLI validation, early-EOS allowlist).
4. **Env-isolation gate:** `python3 arcane/tests/arcane_kernel_gate.py env-check --strict-allowlist` → **`ok: true`** (`scanned=86`, `violations=[]`, `stale_allowlist=[]`; re-verified read-only during close-out).

## Dual Audit Trail

| Stage | Carbon Pro | Codex Astra 6.3 (`high`, read-only) | Disposition |
|---|---|---|---|
| Initial audit | `BLOCK (0/4/10)` | `BLOCK (0/9/11)` | All P0/P1 findings triaged and fixed in disjoint Muse headers/tests/scripts; re-audited. |
| Re-audit | `BLOCK (0/3/6)` | `BLOCK (0/7/8)` | Remaining P1s closed (including C++ workspace bounds/overlap guards, Gumbel direct USM fallback, sentinel/counter lifecycle, strict `MIN_M` `strtol` parsing). |
| Final delta re-audit | **`PASS (0/0/5)`** (`5` informational P2 notes, `0` P0/P1) | **`0/0` on ALL C++/SYCL/GPU headers & tests**; verdict `BLOCK (0/4/2)` **solely for 4 Python-only P1s + 2 P2s** in `scripts/bench_muse_2ap_abba.py` (`/tmp/muse_2ap/astra_delta_audit.log`) | All 4 Python P1s (worker reaping confirmation, fault-cursor ordering gap, per-request rather than last-request dispatch verification, `B70_MUSE_DF2_GUMBEL_STATS=1` on matched G0 rollback) and both P2s (abort-path latched journal fault counts preserved in receipt; `--self-test` no longer bypasses `--cards`/`--timeout-s` CLI validation) fixed and re-verified via `SELF_TEST checks=147 failures=0` plus the live full ABBA and golden-rerun receipts above. No engine relink required (`7559a84f…` unchanged). |

## Playbook Curation (`playbook/PATTERNS.md` & `playbook/ANTI-PATTERNS.md`)

Merged in place (curated principles, not chronological wave logs):

- **`PATTERNS.md` additions:**
  1. *On-the-Fly INT8 Weight-Strip Unpack + L2-Bounded K-Chunking (`<= 14 MiB`) + Wide `16×32` Tile* — in `§2 Compute / Cache-Bound Prefill` (mechanism, `0 B` borrowed-scratch VRAM contract, Balanced/Speed-only lossy-in-`x` scoping, `min_m=256` and `two_scales` limits, rollbacks, `1.76×` E2E / `1.99×` kernel results).
  2. *Shared-Seed `philox_gumbel` Speculative Proposal Alignment* — in `§3 Speculative Decoding` (`abs_pos = pos_ + s` conditioning alignment, pre-truncation `top_k`/`top_p`/`min_p` rules, USM `k_pool=64` over dead `p.s.attn` scratch, Lossless exact-SHA results vs flat Balanced `DDTree` expectation).
- **`ANTI-PATTERNS.md` additions:**
  1. *Unchunked Strip Unpack Thrashing `24 MiB` L2 + `MT=4` Low Occupancy* — `Cache/Memory/Register Traps` (`0.69×–1.02×` `K=19968` `down` regression fixed to `1.93×–2.32×` class by `<= 14 MiB` K-chunking and `16×32` Wide tile; `two_scales` exception documented).
  2. *Hidden Per-Step `sycl::buffer` Allocation in `sampler::launch_local_topk`* — `Cache/Memory/Register Traps` (`768 KiB`-class transient buffer allocation/destruction and buffer-accessor mixing per draft step vs caller-USM `Df2TopKKernel`).
  3. *Shared-Seed Gumbel Pool Overhead vs `DDTree` Coverage on Low-Entropy Balanced Decode* — `Speculative Decoding & Policy Traps` (`0.992×–1.003×` flat Balanced `code`/`math` under `DDTree` vs `+10.7%–+13.1%` Lossless chain prose `tok/step` win).

## Raw Evidence & Repo References

- Raw receipts (on disk, outside Git): `/tmp/muse_2ap/abba_2ap/run_20261228_170838/receipt.json` and `/tmp/muse_2ap/abba_2ap_golden/run_20261228_171836/receipt.json`.
- Raw profiler logs (on disk): `/tmp/muse_2ap/prof_iq3_p2048.log`, `/tmp/muse_2ap/prof_iq3_p2048_after.log`, `/tmp/muse_2ap/prof_iq3_bal_df2.log`, `/tmp/muse_2ap/prof_iq3_sampled_df2_after.log`.
- Standalone GPU gate raw output: `/home/steve/.gemini/antigravity/brain/6d3a5d8c-e332-499b-a77c-03f4813560c0/.system_generated/steps/19343/output.txt` (earlier unchunked v1/v2 `down` regressions in steps `19207`/`19215`, Wide-tile sweep in steps `19272`/`19276`).
- Machine-readable receipt: [results/muse-glimmer-1x-wave2ap.json](muse-glimmer-1x-wave2ap.json). Prior wave receipts: [results/muse-glimmer-1x-wave2am.md](muse-glimmer-1x-wave2am.md), [results/nemochonk-1x-wave7.md](nemochonk-1x-wave7.md) (Wave-NC7 `9d4a726d…` `.ze_info` baseline).
- Code & harness in repo: [muse_glimmer_iq_strip_q8p.hpp](../arcane/src/models/muse_glimmer_iq_strip_q8p.hpp), [muse_glimmer_dflash.hpp](../arcane/src/models/muse_glimmer_dflash.hpp), [muse_glimmer_dflash_host.hpp](../arcane/src/models/muse_glimmer_dflash_host.hpp), [muse_glimmer_graph.hpp](../arcane/src/models/muse_glimmer_graph.hpp), [test_muse_2ap_iq_strip_gpu.cpp](../arcane/tests/test_muse_2ap_iq_strip_gpu.cpp), [test_muse_2ap_gumbel_cpu.cpp](../arcane/tests/test_muse_2ap_gumbel_cpu.cpp), [bench_muse_2ap_abba.py](../scripts/bench_muse_2ap_abba.py).
- Playbook: [playbook/PATTERNS.md](../playbook/PATTERNS.md), [playbook/ANTI-PATTERNS.md](../playbook/ANTI-PATTERNS.md), hardware ceilings [playbook/hardware/intel-bmg-g31.md](../playbook/hardware/intel-bmg-g31.md).
