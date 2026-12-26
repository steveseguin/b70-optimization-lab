# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2W Receipt

models: opus=simtxmx-ahead-0ulp+set-kq-head kimi=k3.1-pro(q8p-simtxmx-ahead-reverted)+k3.2-flash(runner+receipts) astra=xhigh-cumul-2u-2w carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** `SimtXmxAheadKernel` (`B70_MUSE_SIMTXMX_WM=1` default / `=0` rollback to Wave-2S `SimtXmxKernel`, **0 B** extra default VRAM, **0** new spills, strict `0-ULP` Lossless) + Track 2 `B70_MUSE_DF2_HEAD_FAST_LL=1` Default Drafter Head `kq_int8`/`q8p_int8` in Lossless (target verification **100% `0-ULP`**) + Track A2 `SimtXmxQ80Ahead` **Reverted** (`0.36x–0.97x`) + Empirical ASCII `vocab-freq` Gate **Reverted** (`-4.92%` / `-15.00%` / `-4.78%` live) + Folded Astra `xhigh` & Carbon Fixes
- **Base HEAD:** `283ab30451` (`283ab30451f07dba42583837216135d1ed06cc2c`, Wave-2V commit) on `main`. All Wave-2W work left **uncommitted** in the working tree (no `git commit` / `git push`).
- **Final binary:** sha256 `b235e0b33a3b583c854addc0942ea0dbf55040b1849866cbcde90fe28c881beb` (`262,269,856` bytes, `251M`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths sha256-verified identical). Baseline Wave-2V binary sha256 `cdea2f6b6a5cc7041e56c47df5c8a892437a086f6188bbccf6729a8c53f86358`. Build (`/tmp/w2w_build.log`): `Built unified Arcane (/tmp/b70-engine-build/b70_engine) successfully`.
- **Scope:** strictly `muse_tu.o` sources + its standalone test (**`3 files changed, 533 insertions(+), 108 deletions(-)`** per `git diff --stat`): `arcane/src/models/muse_glimmer_kq_int8.hpp` (`SimtXmxAheadKernel` + guards), `arcane/src/models/muse_glimmer_graph.hpp` (`set_kq_head` fast path + `init_df2_short_head` `Rollback` + `kq_tag` sentinels + stderr line), `arcane/tests/test_muse_2r_simtxmx_gpu.cpp` (strict parity gates + 32 independent rows + benches). Reverted files `muse_glimmer_q8p_int8.hpp` and `arcane/share/muse-vocab-freq.txt` are clean in `git status`.
- **Structured receipt:** [muse-glimmer-1x-wave2w.json](muse-glimmer-1x-wave2w.json) (prior wave: [muse-glimmer-1x-wave2v.md](muse-glimmer-1x-wave2v.md) / [muse-glimmer-1x-wave2v.json](muse-glimmer-1x-wave2v.json)).

## Track 1 — `SimtXmxAheadKernel` (`B70_MUSE_SIMTXMX_WM=1` Default, Opus 5.6)

- **Design (`arcane/src/models/muse_glimmer_kq_int8.hpp`):** new `SimtXmxAheadKernel` for exact `SimtXmx` (`exact_rows` Q5_K / Q6_K int8-DPAS path):
  - **Transposed 2D `lsc_load_2d`** for activations `x`.
  - **Double-buffered lookahead:** activation tiles `h`/`hn` and scale/stage state `s`/`sn` prefetched ahead of compute so weight loads and dot products overlap.
  - **Single-pass `M=9..15`** (ahead dispatch up to `M=16`) avoiding second-chunk output merges; ahead lanes selected by `ahead_lanes()` for **Q5_K `M=5..16`** and **Q6_K `M=9..16`**.
  - **Q6_K `R=1` `MR>8` `p1`/`p2` dot-product separation:** restores Wave-2S separation of Q6_K dot products from their scale FMAs (fixing the NaN-sign-flip regression caught by Astra P1-1 on `edge=4`/`edge=5`), eliminating NaN-sign flips vs `GemvMRKernel`.
  - **`0 B` extra default VRAM** and **0 new spills** (`ahead_spills=0`; production zeinfo spills stay `19 (+0)`).
- **Switch & rollback:** `B70_MUSE_SIMTXMX_WM=1` **default** (`=0` rolls back to Wave-2S `SimtXmxKernel`, `kExact2S`; `B70_MUSE_SIMTXMX_FAST=0` still disables exact `SimtXmx` altogether to `kExact2Q`). Reads `B70_MUSE_SIMTXMX_WM` once via `simtxmx_tune()`.

### Standalone Cold-Cache ABBA vs Wave-2S (`2S → 2W` µs, speedup `2S/2W`)

**Q5_K `M=5..16`: `1.024x–1.637x` across all shapes** (`/tmp/w2w_simtxmx_run.log` lines 42–69):

| Matrix | `M=5` | `M=7` | `M=8` | `M=9` | `M=12` | `M=15` | `M=16` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gate_up` | `452.8 → 382.0` (**`1.186x`**) | `590.0 → 448.8` (**`1.315x`**) | `640.0 → 549.7` (**`1.164x`**) | `955.1 → 590.6` (**`1.617x`**) | `956.9 → 713.1` (**`1.342x`**) | `1188.4 → 849.5` (**`1.399x`**) | `1204.9 → 883.1` (**`1.364x`**) |
| `down` | `238.4 → 232.8` (**`1.024x`**) | `327.5 → 277.5` (**`1.180x`**) | `368.7 → 302.7` (**`1.218x`**) | `552.4 → 366.0` (**`1.509x`**) | `569.4 → 440.7` (**`1.292x`**) | `716.1 → 532.3` (**`1.345x`**) | `735.7 → 549.8` (**`1.338x`**) |
| `head` | `2130.4 → 1737.8` (**`1.226x`**) | `2773.3 → 2057.5` (**`1.348x`**) | `3123.0 → 2625.5` (**`1.189x`**) | `4895.4 → 3070.8` (**`1.594x`**) | `5339.4 → 3951.6` (**`1.351x`**) | `6738.3 → 4734.5` (**`1.423x`**) | `6980.7 → 4955.2` (**`1.409x`**) |
| `qkv_gate` | `86.7 → 82.8` (**`1.046x`**) | `109.1 → 96.0` (**`1.136x`**) | `122.2 → 102.6` (**`1.191x`**) | `166.6 → 101.8` (**`1.637x`**) | `184.6 → 131.1` (**`1.407x`**) | `212.9 → 147.9` (**`1.439x`**) | `199.9 → 158.8` (**`1.259x`**) |

**Q6_K `M=9..16` (ahead range): `1.022x–1.601x` with 0 `SimtXmxAheadKernel` spills** (`/tmp/w2w_s1_bench_q6.log`, full `M=5..16` log; `GPU_MUSE_2R PASS checks=6 failures=0` bench checks):

| Matrix | `M=9` | `M=12` | `M=15` | `M=16` |
|---|---:|---:|---:|---:|
| `gate_up` | `939.7 → 586.8` (**`1.601x`**) | `976.0 → 718.4` (**`1.359x`**) | `1014.9 → 818.2` (**`1.240x`**) | `902.0 → 882.5` (**`1.022x`**) |
| `down` | `472.4 → 400.3` (**`1.180x`**) | `475.6 → 448.5` (**`1.060x`**) | `545.6 → 498.9` (**`1.094x`**) | `552.6 → 511.5` (**`1.080x`**) |
| `head` | `4579.9 → 2915.5` (**`1.571x`**) | `4817.1 → 3781.5` (**`1.274x`**) | `5527.1 → 4537.9` (**`1.218x`**) | `5159.9 → 4944.0` (**`1.044x`**) |
| `qkv_gate` | `129.2 → 107.2` (**`1.205x`**) | `144.6 → 125.5` (**`1.152x`**) | `168.5 → 137.7` (**`1.224x`**) | `155.6 → 141.3` (**`1.101x`**) |

Outside the ahead range (`M<5` or Q6_K `M=5/7/8`) the kernel stays on non-ahead `SimtXmx` and timings are parity (`0.995x–1.135x` in the `M=5/7/8` rows).

### Standalone Strict Parity, NaN-Bit Gates & Spills (`/tmp/w2w_s1_verify.log`)

- **Post-fold result:** `GPU_MUSE_2R PASS checks=6220 failures=0`, covering **`40,120` rows** (`0-ULP phase: checks=6220 failures=0 rows=40120; reference has NaN +3675836 -7256447, Inf 2399756, zero +93760 -0`).
- **Strict comparison rules (folded Astra P1-1):**
  - **Baseline Wave-2Q `SimtXmxKernel` and `GemvMRKernel` references:** strict unconditional **`memcmp==0`** on `edge=0,1,2,3,6` (`edge=6` adds signed-zero/decimal-scale cases; `GemvMRKernel` 1-row vs 16-row launch also verified `memcmp==0`).
  - **`edge=4` (Inf and NaN):** **strict `memcmp` vs `GemvMRKernel` for 2W ahead rows** (`Q5_K M=5..16`, `Q6_K M=9..16`) — proving `0` NaN-sign flips in the ahead dispatch domain; other non-ahead combinations require exact equality on every non-NaN element.
  - **Exact non-NaN bit equality everywhere:** on `edge=4` non-ahead and dense-payload `edge=5` (random-payload NaNs + Inf), every non-NaN float must match by `memcmp`; only both-NaN payload-bit differences are counted as `INFO` (never `PASS` with a real bit difference). The earlier pre-fold NaN-payload-tolerant log (`/tmp/w2w_simtxmx_run.log` `FAIL checks=2814 failures=431`) was superseded by the `p1/p2` fix and this strict gate.
- **Test binary zeinfo (`/tmp/w2w_s1_ze.txt`):** sha256 `d06d133627e19ecbc12a83e6946439a1fc3f6d623ac6268de4a92df92ec70628`, `images=15`, `kernels=1689`, **`0` spills on all `SimtXmxAheadKernel` kernels**. (The test binary's 3 listed spill kernels are pre-existing unrelated specializations: `MoeGroupedIQuantXmxFastKernel<22,6,8,1>` 192 B and `GemvMRKernel<1014,{8,7},2>` 2880/896 B.)
- **Syntax checks:** `muse_tu.cpp` passes G31 and LPG syntax compiles — **`SYN_G31_OK`**, **`SYN_LPG_OK`** (`/tmp/w2w_s1_syn_g31.log`, `/tmp/w2w_s1_syn_lpg.log`, warnings only).

## Track 2 — Drafter Head Fast `kq_int8`/`q8p_int8` in Lossless (`B70_MUSE_DF2_HEAD_FAST_LL=1` Default, Opus 5.6)

- **Behavior (`arcane/src/models/muse_glimmer_graph.hpp` `set_kq_head`):** when `df2_fast_draft_ && df2_head_fast_ll_ && quality_.mode == QualityMode::Lossless && kq_int8_on()` and `rows >= (head_.type == GGML_Q8_0_P ? q8p_min_m_ : kq_min_m_)` and `head_.K <= bf16x2_max_k_`, the drafter's head projection uses `muse::kq::try_int8` (or `muse::q8p::try_int8` for `GGML_Q8_0_P`) into `bf16x2_scratch` `prefill_packed` (`p32 = kq_use_p32(rows)`) instead of the exact `project(...)` path. In the live `ll_df2_abba` ABBA, `B70_MUSE_DF2_HEAD_FAST_LL=0` was held fixed on both `wm0` and `wm1` arms to isolate Track 1's `SimtXmxAheadKernel` speedups cleanly; Track 2 ships enabled (`=1`) by default.
- **Rollback & bounds:** `B70_MUSE_DF2_HEAD_FAST_LL=0` forces the exact `project(devs_[0].q, head_, src, dst, rows)` path; small rows `< min_m` stay on `SimtXmx`.
- **Target verification 100% exact `0-ULP`:** the fast projection only changes **drafter proposals**; target verification is unchanged and enforced by golden SHAs on every Lossless run (`wm_sha_comparison` `all_wm1_match_wm0_sha=true`, `all_exact_golden_enforced=true` on all 3 `ll_df2` groups, `plain_ll` `5/5` golden SHAs).
- **Scratch-metadata guards (folded Astra P2-5):** non-reusable sentinel `a.kq_tag.set(s.use, nullptr, 0, 0)` is installed on `a.kq_tag` / `s.use.int8` **before** `try_int8` (and before `try_df2_head_topk`) so partially submitted work can never be mistaken for valid cached `prefill_packed` rows; previous `kq_tag`/`s.use.int8` are restored **only** on a guaranteed no-submission refusal, and `a.kq_tag.x` is cleared on success.
- **Observability (folded Carbon P3-4):** stderr startup line now prints `[Muse] DFlash-2 fast draft in lossless: ... (kq_head=fast|exact)`.

## Track A2 — `SimtXmxQ80Ahead` (Kimi K3.1 Pro) — **REVERTED**

- **Idea:** apply the double-buffered ahead structure to planar `Q8_0_P` weights (`SimtXmxQ80Ahead` in `arcane/src/models/muse_glimmer_q8p_int8.hpp`).
- **Correctness & spills before revert:** **`1536/1536` checks `0-ULP`** (`0-ULP phase: checks=1536 failures=0, results with NaN 16703088, Inf 79430, subnormal 7534194`, `GPU_MUSE_2W PASS checks=1536 failures=0`, `/tmp/w2w_q8p_run.log`). Test binary zeinfo (`/tmp/w2w_q8p_ze.txt`): sha256 `98a8bf5414932feda736ff46ceb4ee90bae9531e0683ce82ef61dc50edf57091`, `images=6`, `kernels=740`, **`0/0/0` spills/private/thread-buffer**.
- **Performance: `0.36x–0.97x` vs Wave-2S (`2S`) — slower on every shape:**

| Shape | `M=7` | `M=9` | `M=12` | `M=15` | `M=16` |
|---|---:|---:|---:|---:|---:|
| `down` | `0.4577x` | `0.6981x` | `0.7642x` | `0.8303x` | `0.7285x` |
| `gate_up` | `0.3594x` | `0.6484x` | `0.7393x` | `0.7663x` | `0.7155x` |
| `wq+gate` | `0.4856x` | `0.8754x` | `0.8666x` | `0.9707x` | `0.7142x` |
| `wo` | `0.4951x` | `0.7179x` | `0.7768x` | `0.8400x` | `0.7167x` |

- **Root cause:** **32 B step loads** for weights instead of **256 B tile loads**, capping DRAM throughput at `~94–116 GB/s` vs `~130–295 GB/s` for `2S`.
- **Cleanup:** `muse_glimmer_q8p_int8.hpp` cleanly reverted to HEAD (absent from `git diff --stat` and `git status`).

## Empirical `vocab-freq` ASCII-First Gate — **REVERTED** After Live Regression

- **Offline method & report (`/tmp/w2w_vocab_freq_v2_report.json`):** `o200k_base` ASCII-first merge-rank prior (`0..255` bytes + first `30,432` ASCII o200k IDs + `200000..200031` specials + next `18,432` ASCII o200k IDs) written into `arcane/share/muse-vocab-freq.txt`.
  - **Zero-count rows:** `18,054 → 0` (`new_min_count=849`, `new_max_count=50000`, `validation_ok=true`).
  - **Offline unseen prose OOV cut:** combined prose (`199` tokens) OOV at `K=30,720` dropped **`29.648% → 17.588%`** (`29.65% → 17.59%`), and at `49,152` **`18.593% → 11.055%`** (domain `30K` OOV: urban/climate `20.0% → 12.308%`, science/history `32.877% → 20.548%`).
- **Live empirical gate (`topk_v2_abba`, `/tmp/wave2w_live.json`): regressed ALL 3 groups** —

| `topk_v2_abba` group | Wave-2W `topk0 → topk1` mean D (`tok/s`) | Wave-2W ratio (`1/0`) | Wave-2U delta on same group | Verdict |
|---|---:|---:|---:|---|
| `df2_spd_m16` | `109.7235 → 104.3283` | `0.9508` (**`-4.92%`**) | **`+4.47%`** | Regressed vs both `topk=0` and Wave-2U |
| `wide_adapt_112` (`df2_spd_wide_adapt_112`) | `117.8258 → 100.1573` | `0.85` (**`-15.00%`**) | `-7.49%` | Regressed (`-15.00%` vs `-7.49%` already negative) |
| `df2_ll_s7_ddtree` (Lossless, `100%` SHA match) | `60.0558 → 57.1836` | `0.9522` (**`-4.78%`**) | `-3.65%` | Regressed (`-4.78%` vs `-3.65%`) |

- **Why & cleanup:** file order (not merely merge rank or lower ASCII OOV) governs real draft-tree acceptance/recall, replacing `15,090` of Wave-2U's measured `30,720` auto-shortlist tokens. Reverted cleanly to HEAD via `git checkout` (`arcane/share/muse-vocab-freq.txt` clean in `git status`). This motivates **Wave-2X Rank #3** (real OOD corpus + `49,152` shortlist + `extra_bands` eviction).

## Live Card-0 ABBA & Regression (`/tmp/wave2w_live.json`, `/tmp/w2w_live.log`)

- **Verdict:** `WAVE2W_LIVE_ALL_PASS` (`all_pass=true`, `failures=[]`, `sections=['ll_df2_abba', 'topk_v2_abba', 'regression', 'safety']`, `effort=low`, `card=0`). Terminal log lines: `TOTAL_NEW_GPU_FAULTS=0`, `WAVE2W_LIVE_ALL_PASS`.
- **Protocol (`ll_df2_abba`):** ABBA `0 → 1 → 1 → 0` on `B70_MUSE_SIMTXMX_WM` (`wm0` vs `wm1`, 2 runs per arm), `ctx=8192`, `kv=f16`, `mode=lossless`, `draft=True`, `B70_MUSE_DDTREE=1`, `B70_MUSE_DF2_FAST_DRAFT=1`, `B70_MUSE_FAST_LOAD=1`, `B70_PROF=1`. In these Track-1-isolating arms `B70_MUSE_DF2_HEAD_FAST_LL=0` and `B70_MUSE_Q8P_SIMTXMX_WM=0` were held fixed; shipped defaults enable both Track 1 (`WM=1`) and Track 2 (`DF2_HEAD_FAST_LL=1`).

### `ll_df2_abba` Decode Speed & Bit-Exactness (`wm1` vs `wm0`)

**All 3 groups have `all_wm1_match_wm0_sha=true` and `all_exact_golden_enforced=true`** — every `wm1`/`wm0` run matches golden `code dfddca5525e4`, `math 6b8fa94bc693`, `prose 2876ef1b54c0` (and `math_g128 41873888adcf` for the 4-job groups). **`0` SHA mismatches on all 25 cases.**

| Group | `wm0` mean D (`tok/s`) | `wm1` mean D (`tok/s`) | Mean D ratio `1/0` | `std3` D ratio | Per-job D ratio `code / math / prose (/ math_g128)` | `gate_up_ms` `0 → 1` | `head_ms` `0 → 1` | `df2_head_ms` `0 → 1` |
|---|---:|---:|---:|---:|---|---|---|---|
| `df2_ll_s15_ddtree` (`spec=15`, DDTree) | `48.5966` (`48.60`) | `54.7353` (`54.74`) | **`1.1263` (`+12.63%`)** | `1.1252` (`+12.52%`) | `1.1226 / 1.1266 / 1.125 / 1.1282` | `60.3701 → 49.2449` (`1.2259x`) | `6.0975 → 4.5276` (`1.3467x`) | `2.0614 → 1.7163` (`1.2011x`) |
| `df2_ll_s7_ddtree` (`spec=7`, DDTree) | `55.2186` (`55.22`) | `60.07` (`60.07`) | **`1.0879` (`+8.79%`)** | `1.0888` (`+8.88%`) | `1.0868 / 1.09 / 1.0887 / 1.086` | `33.6167 → 29.2312` (`1.15x`) | `3.2832 → 2.8425` (`1.155x`) | `2.9749 → 1.7336` (`1.716x`) |
| `df2_ll_s3` (`spec=3`, no DDTree) | `51.1792` (`51.18`) | `51.1638` (`51.16`) | `0.9997` (**`-0.03%`**) | `0.9997` (`-0.03%`) | `0.9999 / 0.9996 / 0.9996` | `19.8225 → 19.8245` (`0.9999x`) | `1.7963 → 1.7968` (`0.9997x`) | `1.6372 → 1.6363` |

*(In `df2_ll_s3`, `M` sits at `spec=3` rows per launch below Q5_K's `M>=5` ahead threshold, so Track 1's ahead kernel does not fire and speed is unchanged within `-0.03%`.)*

### Hygiene & Load Times

- Across all **25** timed cases: `error=null` on **`25/25`**, `sha_mismatches=[]` on **`25/25`**, `new_gpu_faults=0` on **`25/25`**, **`TOTAL_NEW_GPU_FAULTS=0`**.
- Runner `load_s` range **`7.27–8.37 s`** (`plain_ll` `7.27 s`; `ll_df2` arms `8.15–8.34 s`).

### Regression (`plain_ll` `5/5` Golden SHAs)

- **`plain_ll`** (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=False`, `load_s=7.27 s`): **`5/5`** golden SHAs (`sha_ok_code/math/prose/P2048_prose/P4096_prose` all `true`).

| Job | `P` (`tok/s`) | Prefill ms | `D` (`tok/s`) | `n` | SHA12 |
|---|---:|---:|---:|---:|---|
| `code` | `545.433` | `344.68` | `22.417` | `256` | `dfddca5525e4` |
| `math` | `683.303` | `298.55` | `22.437` | `256` | `6b8fa94bc693` |
| `prose` | `631.823` | `284.89` | `22.435` | `256` | `2876ef1b54c0` |
| `P2048_prose` | `797.11` | `2569.28` | `28.512` | `4` | `72bbf20b2ce6` |
| `P4096_prose` | `780.555` | `5247.55` | `21.066` | `1` (EOS) | `e3e04cea2f5e` |

### Safety

- `SAFETY ok=True`, `O mode` sequence **`0/1/0/2/0`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`) all **`14e42e803951`**, `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `new_gpu_faults=0`, `TOTAL_NEW_GPU_FAULTS=0`.

## Dual Read-Only Audits & Folded Fixes

- **Codex Astra 6.3 `xhigh` cumulative Wave-2U–2W** (`gpt-6.3-astra`, `reasoning effort: xhigh`, session `01a2b337-4fe8-75b1-b650-843dd21be70b`, `283,274` tokens, `/tmp/w2w_astra_xhigh.log`): `# Verdict — FIX-FIRST` — **`P0: 0 · P1: 1 · P2: 4 · P3: 3`**.
- **Carbon Pro:** `FIX-FIRST` — **`P0=0 / P1=1 / P2=1 / P3=4`**.

### Folded Fixes (all in tree and verified by post-fold standalone + live gates)

1. **Q6_K `R=1` `MR>8` `p1`/`p2` dot-product separation + strict NaN/bit-exactness gates (`Astra P1-1`):** separated Q6_K dot products from scale FMAs in `SimtXmxAheadKernel` (eliminating the NaN-sign flips vs `GemvMRKernel`); restored unconditional `memcmp==0` vs both `2Q` and `GemvMRKernel` on `edge=0,1,2,3,6`, strict `memcmp` vs `GemvMRKernel` on `edge=4` for `2W` ahead rows, and exact non-NaN bit equality everywhere. Post-fold: `checks=6220 failures=0` (`40,120` rows).
2. **`muse-vocab-freq.txt` empirical revert (`Astra P2-2` + `Carbon P1-1`):** restored byte-for-byte to HEAD after the live `topk_v2_abba` regression (`-4.92%` / `-15.00%` / `-4.78%`).
3. **`assign_head`/`assign_step` format-guarded copies (`Astra P2-3`):** field-by-field copies only of initialized ESIMD vectors instead of whole-struct assignment that copied uninitialized members (`hn.qh` on Q6_K, `sn.qh`/`sn.sc` on Q5_K).
4. **Scoped `Rollback` in `init_df2_short_head` (`Astra P2-4`):** RAII rollback object with `release()` catching `alloc_dev`'s `std::runtime_error` (reserve-limit / null-allocation failures before work submission) in addition to `sycl::exception` memory-allocation and `std::bad_alloc`, freeing any partial `d.allocs` additions and restoring `d.total_vram_bytes` while preserving contiguous-prefix fallback.
5. **Non-reusable `kq_tag` sentinel (`Astra P2-5`):** `a.kq_tag.set(s.use, nullptr, 0, 0)` before `try_int8` and `try_df2_head_topk` (also snapshotting/restoring `s.use.int8` on refusal) so partially submitted work can never leave stale BF16/i8fast reuse metadata.
6. **`exact_rows()` guard + `static_assert` (`Carbon P2-1`):** compile-time `static_assert` and runtime guard constraining ahead `MR` template instantiations to `MR=9..15` (ahead path ≤16).
7. **Test independence & coverage (`Astra P3-1`):** `32` independent activation rows (not repeating the first 16) and 4-matrix case coverage in `test_muse_2r_simtxmx_gpu.cpp` so `M=17`/`31` catch wrong second-chunk input offsets; also `GemvMRKernel` 1-vs-16-row `memcmp` check.
8. **`Mats::width()` / `mats_ok` active-count scoping (`Astra P3-2`):** `Mats::width()` sums only `0..count` and `mats_ok` rejects nonzero `n[i]` in inactive slots so stale inactive widths cannot skew offsets or overflow signed math.
9. **Startup observability (`Carbon P3-4`):** `kq_head=fast|exact` added to the DFlash-2 fast-draft stderr line.
- **Deferred:** `Astra P3-3` (`xe2_sampler.hpp` history-window `int32_t` narrowing) — `xe2_sampler.hpp` is outside `muse_tu.o` scope; `muse_glimmer_sample.hpp`'s own side was already guarded in Wave-2V.

## Spill & Binary Gates (`/tmp/w2w_zeinfo.json`)

- **Binary sha256:** `b235e0b33a3b583c854addc0942ea0dbf55040b1849866cbcde90fe28c881beb` (`262,269,856` B, `251M`, dual-installed at `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`, both verified); **baseline Wave-2V sha256:** `cdea2f6b6a5cc7041e56c47df5c8a892437a086f6188bbccf6729a8c53f86358`.
  - `images=64` (`+0` vs Wave-2V `64`)
  - `kernels=5918` (`+26` vs Wave-2V `5892`)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)` — **zero new spills, private-memory, or thread-buffer kernels**; `ahead_spills=0`
  - `new_or_changed=[]` (no existing kernel record changed)

## Env Knobs & Defaults Summary

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_SIMTXMX_WM` | `1` (`SimtXmxAheadKernel` on Q5_K `M=5..16` & Q6_K `M=9..16` ahead lanes, **0 B** extra default VRAM, `0` new spills, `0-ULP` Lossless) | `=0` selects Wave-2S `SimtXmxKernel` (`kExact2S`); `B70_MUSE_SIMTXMX_FAST=0` disables exact `SimtXmx` to `kExact2Q` |
| `B70_MUSE_DF2_HEAD_FAST_LL` | `1` (under `B70_MUSE_DF2_FAST_DRAFT=1` in `Lossless`, drafter head uses `kq_int8`/`q8p_int8` `try_int8` for `rows >= min_m`; target verification 100% `0-ULP`) | `=0` uses exact `project(...)` drafter head path |
| `B70_MUSE_DF2_FAST_DRAFT` | unchanged | Gates Track 2 activation alongside `mode=lossless` |
| `B70_MUSE_DF2_HEAD_TOPK` (Wave-2U) | `0` unchanged (`muse-vocab-freq.txt` reverted to HEAD) | Opt-in `=1` unchanged |

## Wave-2X Scout Queue (Carbon Pro — Queued Next)

1. **Rank #1 — 1-fold `MT=4` `WM=1` + `kPastL2` + `qkv_mixed` for `qkv_gate`/`wo`/`head` at `M=17..32`:** projected **`+2.8–3.5%` on `wide_adapt_112`** (covers wider DDTree `M` ranges beyond Wave-2W's `M<=16` single-pass ahead domain).
2. **Rank #2 — Cooperative `H_WG=16` SLM `Q8_0→FP16` GQA16 decode:** projected **`+3–4%` @ 32K context**, scaling to **`+16–22%` @ 256K context**.
3. **Rank #3 — Real OOD corpus + `49,152` shortlist + `extra_bands` eviction:** replaces the reverted ASCII-only merge-rank `vocab-freq` prior with measured OOD recall and band-aware eviction so shortlist changes are gated on live acceptance rather than offline token OOV alone.

## Receipt Hygiene

This receipt task wrote only `results/muse-glimmer-1x-wave2w.json`, `results/muse-glimmer-1x-wave2w.md`, and prepended the Wave-2W entry to `CURRENT.md` (leaving Wave-2V, Wave-32, Wave-2U, Wave-2T and all older entries byte-for-byte intact). **No source or test files were edited, no builds or GPU commands were run by this receipt task, and no `git commit` or `git push` was run.** Live GPU jobs ran per-case via the runner and stopped after measurement (no resident server left behind).
