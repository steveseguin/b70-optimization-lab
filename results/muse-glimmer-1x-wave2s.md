# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2S Receipt

models: opus=q8p-simtxmx+q6k-r1-0ulp kimi=k3.2-flash(wide-sampled+wide-q8kv+ll-adapt+tests+runner+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31)
- **Title:** `SimtXmxQ80Fast` Q8P Kernel (`B70_MUSE_Q8P_SIMTXMX_FAST=1` default) + `Q6_K` `R=1+X` `0-ULP` NaN-Sign Fix + Wide Sampled Chat / Wide Q8 KV (`auto`) + Opt-In `LL_ADAPT` (`=0` default) (`muse_tu.o` ONLY)
- **Base HEAD:** `54b9bd9b6b` (Wave-2R)
- **Final binary:** `27779813ab5958a64e96a95fc593b65ee50dd33b5f6c3eeb3ecf3ee040e12724` (`246M`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths sha256-verified identical)
- **Scope (`muse_tu.o` ONLY for `b70_engine`):** 9 files total (8 modified in `git diff --stat`: `628 insertions(+), 72 deletions(-)`, plus 1 new untracked standalone test TU `tests/test_muse_2s_q8p_simtxmx_gpu.cpp`). Zero edits to `arcane/include/**` or `deepseek41_*.hpp`. Contracts preserved: `--kv f16` default, `--mode lossless` 100% `0-ULP`, Q4_K Meta untouched, `MuseLayerKvDesc` 7-field ABI untouched, `B70_MUSE_WIDE_TREE=0` default unchanged (`wide_rows_` stays `0` → `0 B` extra default VRAM), and `B70_MUSE_LL_ADAPT=0` default (opt-in).
- **Structured receipt:** [muse-glimmer-1x-wave2s.json](muse-glimmer-1x-wave2s.json) (prior wave: [muse-glimmer-1x-wave2r.md](muse-glimmer-1x-wave2r.md) / [muse-glimmer-1x-wave2r.json](muse-glimmer-1x-wave2r.json)).

## Track A — `SimtXmxQ80Fast` Q8P, `Q6_K` `R=1+X` NaN-Sign Fix & Per-Band `prof_emit` (Opus 5.6)

- **Files (Track A):**
  - `arcane/src/models/muse_glimmer_q8p_int8.hpp`
  - `arcane/src/models/muse_glimmer_kq_int8.hpp`
  - `arcane/src/models/muse_glimmer_exact_team.hpp`
  - `arcane/tests/test_muse_2s_q8p_simtxmx_gpu.cpp` (new)
  - `arcane/tests/test_muse_2r_simtxmx_gpu.cpp`
  - `arcane/tests/test_muse_2l_exact_prefill_gpu.cpp`

### A1 — `SimtXmxQ80Fast` (`B70_MUSE_Q8P_SIMTXMX_FAST=1` default / `0` = Wave-2R)

- **Mechanism:** 1-inst `esx::fma(a,b,minus0)` + `R=1/2/4` + `X2D` + `PastL2`. Identical bits vs the Wave-2R `SimtXmxQ80` path; `=0` rolls back to Wave-2R `wide_cols()` on `SimtXmxQ80`.
- **Standalone cold-DRAM ABBA speedups vs `B70_MUSE_Q8P_SIMTXMX_FAST=0`:**

| Shape `M` | Speedups |
|---|---|
| `M=16` | `wq 3.178x`, `wq+gate 3.182x`, `wo 2.388x`, `down 3.453x` (`3768→1092 us`), `gate_up 3.303x` |
| `M=8` | `1.393–1.868x` |
| `M=6` | `1.267–1.423x` |
| `M=4` | `1.076–1.157x` |

### A2 — `Q6_K` `R=1+X` NaN-Sign Fix (`muse_glimmer_kq_int8.hpp`)

- **Mechanism:** split `p1[MR]`/`p2[MR]` dot loops before `fma()` eliminates the 2 NaN sign-bit flips that kept Wave-2R `Q6_K` at `R2+X` — now `0-ULP` (`Q6_K` `R=1+X` enabled).
- **Cold-DRAM ABBA speedups:**
  - `M=16` `Q6_K`: `down 1.386x`, `wo 1.403x`, `gate_up 1.480x`, `qkv 1.743x`.
  - `M=6` wide `Q5_K` `R=2+X`: `gate 1.167x`.

### A3 — `ExactTeamKernel` Per-Band `prof_emit` (`muse_glimmer_exact_team.hpp`)

- Per-band `prof_emit` callback in `launch_bands` / `try_launch_kq` — closes the Wave-2R deferred caveat where the profiling event covered only the last band at `M>256`.

## Track B — Wide Sampled Chat, Wide Q8 KV & Opt-In `LL_ADAPT` (Kimi K3.2 Flash)

- **Files (Track B):**
  - `arcane/src/models/muse_glimmer_graph.hpp`
  - `arcane/src/models/muse_glimmer_gqa16_decode.hpp`
  - `arcane/tests/test_muse_2p_q8_kv_s8_dpas_gpu.cpp` (`q8_wide` `M=32` `use_s8=0/1`)
- **`muse_glimmer_graph.hpp`:**
  - `B70_MUSE_WIDE_SAMPLED` (`auto` default = auto/on, `1`, `0`): allows sampled chat on a `kq` head when wide tree is active.
  - `B70_MUSE_WIDE_Q8_KV` (`auto` default = auto/on, `1`, `0`): post-repack `wide_rows_` clamp enabling wide tree on `--kv q8_0` (`gqa16_xmx_q8_` + `kq`/`q8p` target). When `B70_MUSE_WIDE_TREE=0` (default), `wide_rows_` stays `0` so both add `0 B` of default VRAM.
  - `B70_MUSE_LL_ADAPT` (`0` default, opt-in `=1`): `{3,3,7,true}` + DDTree `0-ULP` verify on a `kq`/`q8p` target. Lowercases `ddtree_env_` once (Astra P2 #2).
- **`muse_glimmer_gqa16_decode.hpp`:** Carbon P2 #3 `bad_sum` NaN propagation in `EsimdGqa16SplitKQ8` wrapped in `if constexpr (WIDE)` (also Astra P1 #1) — narrow instantiation bit behavior untouched.

## Env Knobs & Defaults

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_Q8P_SIMTXMX_FAST` | `1` (`SimtXmxQ80Fast` ON) | `=0` rolls back to Wave-2R `SimtXmxQ80` |
| `B70_MUSE_WIDE_SAMPLED` | `auto` (auto/on) | `auto` / `1` / `0`; only active with wide tree |
| `B70_MUSE_WIDE_Q8_KV` | `auto` (auto/on) | `auto` / `1` / `0`; inactive when `B70_MUSE_WIDE_TREE=0` |
| `B70_MUSE_WIDE_TREE` | `0` (unchanged) | `wide_rows_ = 0` by default → `0 B` extra VRAM |
| `B70_MUSE_LL_ADAPT` | `0` (opt-in) | `=1` enables `{3,3,7,true}` + DDTree `0-ULP` verify; stays `0` (below `s7_ddtree` live) |
| `--kv` / `--mode` | `f16` / lossless 100% `0-ULP` | Unchanged; Q4_K Meta and 7-field `MuseLayerKvDesc` ABI untouched |

## Spill & Binary Gates (`arcane_zeinfo.py --baseline Wave-2R Wave-2S`)

- **Dual-installed binary** (`27779813…`, `246M` at `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`):
  - `images=62`, `kernels=5823` (`+21` vs Wave-2R `5802`)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)`
  - `new_or_changed=[]`

## Standalone GPU Verification (all `0/0/0` spills) & Syntax

- **`GPU_MUSE_2S PASS 432/432`, `0/0/0` spills** — `memcmp==0` including NaN/Inf and `1.46M` subnormals.
- **`GPU_MUSE_2R PASS 1264/1264`, `0/0/0` spills** — `Q6_K` `R=1+X` + `exact_chunks` `M=6,9..15,17,31`.
- **`GPU_MUSE_2L PASS 1073/1073`, `0/0/0` spills** — odd bands `M=257/511/513` on `y0..y3`.
- **`GPU_MUSE_2P_Q8KV PASS 642/642`, `SKIPS=0`, `spills=0/0/0`** — re-verified after `if constexpr (WIDE)`.
- **Syntax:** BMG + explicit `-DB70_XE_LPG` → **`SYN_EXPLICIT_LPG_OK`**.

## Dual Read-Only Audits (`0` `icpx`/`ocloc` running during audits)

- **Carbon Pro (`30c03f11`):** `PASS` (`0 P0 / 0 P1 / 2 P2 / 6 info`).
- **Codex Astra 6.3 `high` (`189,966` tokens):** `FIX-FIRST` (`0 P0 / 1 P1 / 4 P2 / 3 info`).
- **Folded fixes (all inside `muse_tu.o` scope):**
  1. **Astra P1 #1** (also Carbon P2 #3): `if constexpr (WIDE)` around `bad_sum` in `EsimdGqa16SplitKQ8` (NaN propagation restricted to wide instantiation).
  2. **Astra P2 #2:** lowercase `ddtree_env_` once.
  3. **Carbon info:** `wide_q8_kv=%s` startup log.

## Live Card-0 Verification (`/tmp/wave2s_live.json`, log `/tmp/w2s_live.log`)

- **Verdict:** `WAVE2S_LIVE_ALL_PASS` — `all_pass=true`, `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Correctness & hygiene:** **30/30 cases ran with `error=null`, `0` total `sha_mismatches`, `0` `new_gpu_faults`**; `load_s` across all 30 cases was `7.25–8.36 s`.
- **Runner bug fix note (`/tmp/run_w2s_live.py:333`):** an earlier runner invocation passed `'112'`/`'115'`/`'118'` instead of `'1.12'`/`'1.15'`/`'1.18'` for `B70_MUSE_WIDE_ADAPT_RATIO`. Fixed at line 333 (`ratio = f"{int(arm.rsplit('_', 1)[1]) / 100.0:.2f}"`) and re-run clean; **all numbers below are from the clean re-run** whose `env_overrides` carry `'1.12'`, `'1.15'`, and `'1.18'`.

### Sampled Chat `WIDE_SAMPLED` (`samp_chat`, `S temp=0.7 top_p=0.95 seed=42`, `--kv f16`, `mode=speed`, palindrome `m16,112,115,118,118_b,115_b,112_b,m16_b`)

| Arm (`WIDE_SAMPLED=1`) | `code` D | `math` D | `prose` D | Overall mean D | Ratio vs `m16` |
|---|---:|---:|---:|---:|---:|
| `df2_spd_samp_m16` (`WIDE_TREE=0`) | `96.0905` | `205.129` | `59.3235` | `120.181` | `1.0000` |
| `df2_spd_samp_wide_adapt_112` | `94.5045` | `188.5165` | `60.179` | `114.4` | `0.9519` (`-4.81%`) |
| `df2_spd_samp_wide_adapt_115` | `104.895` | `193.436` | `62.629` | `120.32` | `1.0012` (`+0.12%`) |
| `df2_spd_samp_wide_adapt_118` | `105.17` | `188.5775` | `60.5445` | `118.0973` | `0.9827` (`-1.73%`) |

- **Honest readout:** **`wide_adapt_115` in sampled chat is neutral overall** (`+0.12%` mean: **`code +9.2%`**, **`prose +5.6%`**, **`math -5.7%`** — gains on code/prose offset by a math regression). `112` (`-4.81%`) and `118` (`-1.73%`) are net negative overall against `m16` (`120.181`). All wide arms confirmed `wide_sampled_log_on=True` and `wide_tree_rows_logged=32` (`m16` has `0`).

### `--kv q8_0` Wide KV (`q8_kv_wide`, `B70_MUSE_HYBRID_KV=1`, `B70_MUSE_Q8_KV_S8_DPAS=1`, `B70_MUSE_WIDE_Q8_KV=1`)

| Arm | `P2048_prose` D (`n`, SHA12) | `P4096_prose` D (`n`, EOS, SHA12) | 2-job `overall_mean_decode_tok_s` |
|---|---|---|---:|
| `q8_m16` (`WIDE_TREE=0`) | `71.1315` (`n=128`, `a4c56813bd20`) | `18.3875` (`n=1`, `eos=true`, `e3e04cea2f5e`) | `44.7595` |
| `q8_wide_adapt_112` (`RATIO=1.12`) | `153.785` (`n=128`, `746654173ce6`) | `15.7035` (`n=1`, `eos=true`, `e3e04cea2f5e`) | `84.7442` |
| `wide_112 / m16` ratio | **`2.162x`** | `0.854x` (1-token artifact) | — |

- **Honest readout:** **`q8_wide` `P4096_prose` stopped at `n=1` EOS (`e3e04cea2f5e`) on BOTH arms** (and on `plain_ll` `P4096_prose` too). Its `15.70–18.39 tok/s` D measures a single decoded token (`tok_per_step=1.0`) and pulls the 2-job overall mean (`84.7442` vs `44.7595`) into a meaningless artifact — **do not read `2.162x` into the overall mean; the real win is `P2048_prose` `71.1315 → 153.785 tok/s` (`2.162x`, `tok_per_step` `3.74 → 8.47`)**. `P4096_prose` SHA12 is identical across arms; `P2048_prose` SHA12 differs between `m16` and `wide_adapt_112` (`speed` mode, not a lossless `0-ULP` contract; runner `sha_mismatches=[]` on every case).

### Lossless `df2_ll` `Q8P_SIMTXMX` ABBA (`B70_MUSE_Q8P_SIMTXMX_FAST` `0` vs `1`, `0-ULP` preserved)

All arms produced identical SHA12s per prompt (`code=dfddca5525e4`, `math=6b8fa94bc693`, `prose=2876ef1b54c0`, `math_g128=41873888adcf`) — **100% `0-ULP` lossless**.

| Group (`DDTREE`) | `Q8P_SIMTXMX=0` mean D | `Q8P_SIMTXMX=1` mean D | Ratio | Gain | Code D | Math D | Prose D | `math_g128` D |
|---|---:|---:|---:|---:|---|---|---|---|
| `df2_ll_s3_lin` (`0`, `s3`) | `52.801` | `53.8025` | `1.019` | **`+1.90%`** | `50.7995→51.698` | `60.1695→61.368` | `39.756→40.545` | `60.479→61.599` |
| `df2_ll_s7_ddtree` (`1`, `s7`) | `53.8135` | `55.2719` | `1.0271` | **`+2.71%`** | `43.876→44.986` | `68.752→70.832` | `33.3805→34.2705` | `69.2455→70.999` |
| `df2_ll_s15_ddtree` (`1`, `s15`) | `44.6789` | `48.3353` | `1.0818` | **`+8.18%`** | `30.078→32.543` | `59.5285→64.655` | `21.231→23.068` | `67.878→73.075` |

- **`Q6_K` `down` kernel drop shows up in `down_ms`:** at `s7_ddtree` `down_ms` drops `~19.04–19.11 → 17.76–17.85 ms` (`math_g128` `18.04–18.07 → 16.94–16.97 ms`); at `s15_ddtree` `down_ms` drops `41.19–41.25 → 33.42–33.65 ms` (`math_g128` `35.28–35.30 → 29.14–29.18 ms`).

### `LL_ADAPT=1` (`df2_ll_ll_adapt`, `Q8P_SIMTXMX=1`) — Kept Opt-In (`=0`)

- **`B70_MUSE_LL_ADAPT=1` mean D `53.4723`** (`code 42.8445`, `math 67.096`, `prose 33.9265`, `math_g128 70.022`), `ll_adapt_policy_log_ok=True`, and **all SHA12s remain `0-ULP` lossless** (`dfddca5525e4 / 6b8fa94bc693 / 2876ef1b54c0 / 41873888adcf`).
- **Why default stays `B70_MUSE_LL_ADAPT=0`:** `LL_ADAPT=1` (`53.4723`) stays **below `s7_ddtree`** `Q8P_SIMTXMX=1` (`55.2719`, `-3.25%`). It is correct and `0-ULP`, just slower than fixed `s7` DDTree, so it remains opt-in.

### Regression Cases (`plain_ll` 5/5 exact, speed & balanced) & Safety

- **`plain_ll` (`mode=lossless`, no draft, `load_s=7.25 s`): `5/5` SHA12s exact vs Wave-2R** (and `0` `sha_mismatches`):

| Job | `P` (`tok/s`) | `D` (`tok/s`) | `n` | `wall` (ms) | SHA12 (== Wave-2R) |
|---|---:|---:|---:|---:|---|
| `code` | `560.191` | `22.417` | `256` | `40.213` | `dfddca5525e4` |
| `math` | `685.185` | `22.435` | `256` | `40.166` | `6b8fa94bc693` |
| `prose` | `631.357` | `22.425` | `256` | `40.170` | `2876ef1b54c0` |
| `P2048_prose` | `797.585` | `28.52` | `4` | `42.067` | `72bbf20b2ce6` |
| `P4096_prose` | `780.898` | `21.053` | `1` (`eos=true`) | `42.801` | `e3e04cea2f5e` |

| Case | Mode | `load_s` | `code` D | `math` D | `prose` D | Mean D | SHA12 (`code/math/prose`, all == Wave-2R) |
|---|---|---:|---:|---:|---:|---:|---|
| `df2_spd_m16` | `speed` (`WIDE_TREE=0`) | `8.29` | `94.543` | `172.699` | `61.806` | `109.683` | `4eba0d386d7c / 6b8fa94bc693 / 9e90791bb033` |
| `df2_spd_wide_adapt_112` | `speed` (`WIDE_TREE=1, WIDE_ADAPT=1, RATIO=1.12`) | `8.24` | `113.291` | `177.564` | `62.591` | `117.815` | `623da30ffc15 / 6e2c398b7abd / b463b681a54c` |
| `df2_bal_m16` | `balanced` (`WIDE_TREE=0`) | `8.18` | `97.743` | `185.321` | `59.692` | `114.252` | `449dd4dd1a13 / 6b8fa94bc693 / 8f11167316bf` |

- **Safety:** `O mode` sequence `0/1/0/2/0` ×5 all **`14e42e803951`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`), `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `safety.ok=true`, `new_gpu_faults=0` (`TOTAL_NEW_GPU_FAULTS=0`).

## Next (Wave-2T Scout Preview — Scout `f1f9e3e2` + Track B2 Sidecar `o200k` Recall Gate)

1. **Rank #1 — `FA2-128` `Q8 S8` Inner-Loop `Q`-SLM Fusion + `H_WG=16`:** attacks the Wave-2P `pos=65536, M=512` gap (`17.29 ms` Q8 S8 vs `13.28 ms` FP16, `1.302x`) by fusing Q into SLM and raising `H_WG` to `16` in `muse_glimmer_fa2_128.hpp`.
2. **Rank #3A — `ExactTeam` `Q5_K`/`Q8_0_P` `w`-hoist:** hoist weight loads out of the inner dot loop for `Q5_K` / `Q8_0_P` `ExactTeamKernel` paths.
3. **Track B2 sidecar `o200k` token-row permutation recall gate:** permuting token rows by `o200k` frequency, top-`30,720` rows reach **`98.24% / 99.99% / 99.11%`** recall vs contiguous **`89.48% / 87.80% / 83.24%`**.
