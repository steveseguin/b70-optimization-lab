# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2Y Receipt

models: opus=m32-qkv-ks7+df2-shortlist-lru kimi=k3.1-pro(gqa16-slm-twg)+k3.2-flash(runner+cpu-test+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** Track A GQA16 SLM `T_WG=2` Row-Tile Sharing (`B70_MUSE_GQA16_Q8_SLM_TWG=1` default / `=0` rollback to Wave-2X `T_WG=1, AHEAD=1`, Speed `Q8-KV` lane, `0-ULP` vs Wave-2X SLM) + Track B1 DF2 Auto `49,152` Shortlist & Pinned Special-Band LRU (`B70_MUSE_DF2_EXTRA_LRU=1` default / `=0` rollback, `B70_MUSE_DF2_HEAD_TOPK=0` default so `0 B` extra default VRAM) + Track B2 `M=17..32` Narrow Separate `qkv`/`gate` KS7 (`B70_MUSE_KQ_M32_KS7=1` default / `=0` rollback, Speed/Balanced INT8 only) + Folded Carbon Pro & Codex Astra 6.3 `high` Audits. **Lossless target verification is unchanged and bit-exact** (`plain_ll` `5/5` golden SHAs and Lossless `df2_ll_s7_ddtree` `4/4` `0-ULP` golden SHAs across every `TOPK` ABBA arm).
- **Base HEAD:** `5863989c06` (`5863989c060e06b32af857fd4087d09c5f493512`, Wave-2X commit `muse-glimmer(1x): Wave-2X M=17..32 MT=4 split + cooperative FP16 SLM Q8_0 GQA16 decode`) on `main`. `b70_engine_main.o` and `mla_moe_tu.o` were rebuilt from rebased upstream **Wave-35** with **zero** edits from us. All Wave-2Y source work left **uncommitted** in the working tree (no `git commit` / `git push`).
- **Final binary:** sha256 `d756ba88c5b129e1b92f399d741f57ae33a2dc7cb25e5feec6eef98c1499e346` (`266,952,432` bytes, `255M`, dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`; both paths sha256-verified identical). Baseline Wave-2X binary sha256 `7c74116d584232a4f1aa2efd89c6f1129a9634c49ca71dba9b6f60a51d3e4ff7`. Build (`/tmp/w2y_build.log`): `Built unified Arcane (/tmp/b70-engine-build/b70_engine) successfully`.
- **Scope:** strictly **7 code/test files** — 4 `muse_tu.o` headers `arcane/src/models/muse_glimmer_{gqa16_decode,graph,kq_int8,q8p_int8}.hpp` plus tests `arcane/tests/test_muse_2x_{gqa16_q8_slm,m32_split}_gpu.cpp` (modified) and new untracked `arcane/tests/test_muse_2y_shortlist_cpu.py` (tracked `git diff --stat` across the 6 tracked files: `6 files changed, 517 insertions(+), 194 deletions(-)`) + **3 receipt/doc files** (`results/muse-glimmer-1x-wave2y.{json,md}` and `CURRENT.md`). **`0 B` extra default global VRAM** (`B70_MUSE_DF2_HEAD_TOPK=0` default) and **0 new spills** (`19 (+0)`).
- **Structured receipt:** [muse-glimmer-1x-wave2y.json](muse-glimmer-1x-wave2y.json) (prior wave: [muse-glimmer-1x-wave2x.md](muse-glimmer-1x-wave2x.md) / [muse-glimmer-1x-wave2x.json](muse-glimmer-1x-wave2x.json)).

## Track A — GQA16 SLM `T_WG` Row-Tile Sharing (`B70_MUSE_GQA16_Q8_SLM_TWG=1` Default, Kimi K3.1 Pro)

- **Kernel (`muse_glimmer_gqa16_decode.hpp`):** `EsimdGqa16SplitKQ8Slm<H_WG=16, GRF=128, AHEAD=2, WIDE, T_WG=2>` (new 5th template parameter `T_WG`, default `1`).
  - **Shared SLM tile across `T_WG` row tiles:** `T_WG` consecutive `BQ=8` row tiles share one 16-key tile staged in the work-group's SLM. For `T_WG=2` the local range is `{2, 1, 16}` (32 threads) and global row tiles are rounded up to even (`((row_tiles + 1) / 2) * 2`). All threads participate in staging and every work-group barrier; inactive row tiles (`m0 >= a.M`) skip `Q` loads and output stores and return only after the final barrier.
  - **Two SLM layouts (documented in header post-audit):**
    - `T_WG=1` keeps Wave-2X's exact pair-interleaved VNNI stores (16 threads, 2 keys/thread, **16 flag words**, `8,256 B` per buffer, **`16.125 KiB`** total SLM for 2 buffers).
    - `T_WG>=2` uses 32 staging threads (`ltid 0..15` stage `V` via `slm_scatter<uint16_t, 16>`, `ltid 16..31` stage `K` via `slm_scatter<uint32_t, 8>`, **one key per thread**) with **32 flag words** (`kFlagWords=32`, `kBufBytes=8,320 B`, **`16.25 KiB`** total SLM for 2 buffers). Byte coverage and layout match `T_WG=1` exactly (verified by Astra's audit and by standalone `same_rows()` `0-ULP` parity).
  - **Poison flags & `AHEAD=2`:** per-key 1-bit-per-key flags `bad << key_idx` summed with `std::plus<>` over `kFlagWords/2` disjoint words for `K` and `V` (disjoint bits → no carry collisions; audit checked all `65,536` 16-bit masks). `AHEAD=2` prefetches two GDDR6 K/V tiles ahead (`j = 1..AHEAD`) while double-buffered staging runs one barrier per tile.
- **Dispatch, switch & rollback:**
  - Inside `if (v2 && slm && a.n_kv_heads == 2)` and `if constexpr (H_WG == 16 && GRF == 128 && AHEAD == 1)`:
    - `B70_MUSE_GQA16_Q8_SLM_TWG=0` (`!gqa16_q8_slm_twg_enabled()`) → Wave-2X `<16, 128, 1, WIDE>` (`T_WG=1, AHEAD=1`).
    - `TWG=1` (default) with `a.M <= 8` → `<16, 128, 2, WIDE, 1>` (`T_WG=1, AHEAD=2`, single row tile still gets two-tile prefetch).
    - `TWG=1` (default) with `a.M > 8` → `<16, 128, 2, WIDE, 2>` (`T_WG=2, AHEAD=2`, local `{2, 1, 16}`).
  - `B70_MUSE_GQA16_Q8_SLM=0` still bypasses both SLM variants to Wave-2U `EsimdGqa16SplitKQ8S8V2`. `static_assert` requires `T_WG` power of two in `1..4` and `(T_WG == 1 && AHEAD == 1) || AHEAD == 2`.

### Standalone Cold-DRAM Bench (`/tmp/w2y_gqa_bench3.log`)

Protocol: cold-DRAM ABC-CBA, `128 MiB` flush, `H=32 KV=2 layers=13` (`rows=131104`). Compares `V2` (S8 V2), `W2X` (Wave-2X SLM `T_WG=1`), `T_WG=2` (`T2`), and `T_WG=4` (`T4`, included at `M=32`).

Bench gate line: **`GPU_MUSE_2X_GQA_SLM PASS checks=8 failures=0`**.

| `M` | `pos` | `V2` µs | `W2X` µs | `T2` µs (`T2/W2X`) | `T2/V2` | `T4` µs (`T4/W2X`) | `T2 GB/s` (`T4 GB/s` at M=32) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | `16384` | `134.40` | `103.32` | `93.39` (`1.106x`) | **`1.439x`** | — | `95.5` |
| 16 | `32768` | `233.37` | `186.45` | `162.37` (`1.148x`) | **`1.437x`** | — | `109.8` |
| 16 | `65536` | `457.97` | `355.53` | `310.69` (`1.144x`) | **`1.474x`** | — | `114.8` |
| 16 | `131072` | `926.14` | `720.21` | `628.78` (`1.145x`) | **`1.473x`** | — | `113.4` |
| 32 | `16384` | `254.73` | `198.03` | `174.85` (`1.133x`) | **`1.457x`** | `180.56` (`1.097x`) | `51.1` (`49.5`) |
| 32 | `32768` | `471.99` | `367.32` | `321.69` (`1.142x`) | **`1.467x`** | `332.01` (`1.106x`) | `55.5` (`53.7`) |
| 32 | `65536` | `929.32` | `724.05` | `629.68` (`1.150x`) | **`1.476x`** | `647.98` (`1.117x`) | `56.6` (`55.0`) |
| 32 | `131072` | `1838.27` | `1423.44` | `1237.59` (`1.150x`) | **`1.485x`** | `1274.82` (`1.117x`) | `57.6` (`55.9`) |

- `M=16` `T2/W2X` speedups are **`1.106x / 1.148x / 1.144x / 1.145x`** across `pos=16K/32K/64K/131K` (**`1.106x–1.148x`** vs W2X, **`1.437x–1.474x`** vs V2); min times `(V2/W2X/T2)` are `134.15/102.68/92.89`, `229.11/180.12/160.60`, `439.77/342.94/302.51`, `909.69/712.00/622.09` µs.
- `M=32` `T2/W2X` speedups are **`1.133x–1.150x`** vs W2X and **`1.457x–1.485x`** vs V2. `T_WG=2` beats `T_WG=4` by **~3%** at `M=32` (`T4` only reaches `1.097x–1.117x` vs W2X). Standalone `T2 GB/s` at `M=16` is `95.5–114.8 GB/s` — still far below B70 peak DRAM bandwidth (carried into Wave-2Z Rank #1).

### Standalone Strict Verification, `0-ULP` Parity & Spills (`/tmp/w2y_gqa_v5_{1,0,s0}.log`, `/tmp/w2y_gqa_ze5.json`)

- **Three post-fold runs, all green and byte-identical logs:** `B70_MUSE_GQA16_Q8_SLM_TWG=1` (`/tmp/w2y_gqa_v5_1.log`), `=0` (`/tmp/w2y_gqa_v5_0.log`), and `B70_MUSE_GQA16_Q8_SLM=0` (`/tmp/w2y_gqa_v5_s0.log`) each print **`GPU_MUSE_2X_GQA_SLM PASS checks=2168 failures=0`** (**`2168/2168` PASS** across `TWG=1`, `TWG=0`, `SLM=0`; all three log files byte-identical).
- **Verification strength (folded audit upgrades):**
  - **`0-ULP` parity vs Wave-2X:** every `T1`, `T2`, and `T4` run checks `same_rows(got, w2x_out, all_rows)` over **all** output rows (`0-ULP` against `W2X`). Public dispatch checks also use `same_rows(pub, direct, all_rows)` for every rollback combination.
  - **`792` `VERIFY` lines** (`198` each for modes `W2X`, `T1`, `T2`, `T4`), all within FP32 dequantized-KV reference `relL2 <= 2e-3` (observed max `rel` **`2.4617e-4`**; `V2_rel` control bound `5e-3`). Blind rows checked via `same_rows()` `0-ULP`.
  - **`58` explicit `SKIPPED ... s=4 (insufficient tiles)` lines** on small geometries — explicit, never silent.
  - **Coverage:** added **`M=9`** (first production shared-row launch), full tail guards, fresh `clean_h` upload before every variant's clean baseline, and a **true isolated zero-mass partition** test (`M=1`, `kv_pos=16`, `splits=2` (`s=2`), positive nonzero `Q` & `K` codes, `Ksc=-Inf` and `Vsc=NaN` on the isolated tail) exercising the `sum == 0` NaN merge branch deterministically.
- **Test binary zeinfo (`/tmp/w2y_gqa_ze5.json`):** sha256 `ebe33c872dacf215951cbf6e4e00a08f0ad3fdf9c4735d6c17a387b3568c843d`, `images=6`, `kernels=704`, **`0/0/0` spills/private/thread-buffer**.

## Track B1 — Auto `49,152` Shortlist & Pinned Special-Band LRU (`muse_glimmer_graph.hpp`, Opus)

- **Auto shortlist (`init_df2_short_head` / `copy_df2_short_head`):**
  - Tries **`49,152`** rows first (`~214.7 MiB` of `Q5_K`; header comment rounds to `215 MiB`), then falls back gracefully to **`30,720`** rows (`~134.2 MiB`; comment `134 MiB`) if device budget/allocation refuses `49,152` (`static constexpr int kAutoRows[] = {49152, 30720}`). File-open/parse errors set `file_err` and stop row-count fallback immediately (same file cannot fix a missing/corrupt file); stderr logs `[Muse] df2_head_topk shortlist: auto took <N> rows[, not ...]` with refusal reasons.
  - Explicit **`B70_MUSE_DF2_HEAD_SHORTLIST=30720`** pins `30,720` rows for live comparison against `auto`. **`B70_MUSE_DF2_HEAD_TOPK=0` remains the default**, using **`0 B`** extra default shortlist VRAM; `muse-vocab-freq.txt` has `49,152` unique valid token IDs.
- **LRU eviction (`B70_MUSE_DF2_EXTRA_LRU=1` default, `=0` rollback):**
  - `Df2ExtraBands` replaces `df2_extra_bands_` + `df2_band_seen_` + `df2_extra_skip_` with an indexed doubly-linked MRU/LRU list over up to `kCap` (`512`) extra 16-token bands plus `at_[vocab/16]` O(1) lookup and `skip_` masks. New/reused bands move to MRU; on capacity overflow the LRU unpinned band is evicted and its `at_` entry cleared.
  - **Pinned special tokens:** `reset_df2_bands()` records tokens **`200000..200031`** (`for (int32_t tok = 200000; tok < 200032; ++tok) record_df2_token(tok, true)` — bands `12500` and `12501`) with `pinned=true`; pinned entries are never placed in the LRU chain and never evicted until reset. `B70_MUSE_DF2_EXTRA_LRU=0` restores insertion-order freeze (existing bands stay until reset, overflow bands not scored; note it toggles eviction policy, not band tracking itself).
  - **4-slot host staging ring:** `snapshot()` copies `band_`/`skip_` (`count_` elements each) into a `4`-slot `ring_` (`kSlots=4`, **`8 KiB`** ring footprint per Opus report) and returns `View` pointers for that launch, so `touch()`/`reset()` never mutate memory a launch may still read, with **no added waits**. Safety relies on `propose_with()` draining the drafter queue on every path before a slot is reused (`Valid for the next kSlots - 1 calls`). `args.extra_bands_host` and `args.extra_skip_host` are fed from `extra.bands` / `extra.skip`.
- **CPU verification (`/tmp/w2y_cpu_shortlist2.log`, `arcane/tests/test_muse_2y_shortlist_cpu.py`):**
  - Final lines **`HEADER_CONTRACTS=PASS`** and **`PASS`**. All 6 checks PASS: `49152` unique-token data integrity, LRU reference simulation (pinned `200000..200031` bands, MRU retention, LRU unpinned eviction, capacity `512`), and the 4 header contracts `auto_49152_budget_fallback_30720`, `extra_lru_env_default_on_rollback_0`, `special_bands_200000_200031_pinned`, `multi_slot_host_staging_extra_bands` (all 4 regexes tightened post-audit, see Audits).
  - **Scope caveat (honest test boundary):** this Python script checks file data integrity, a Python LRU reference model, and scoped C++ regex contracts — it does **not** execute the C++ `Df2ExtraBands` class. Opus's `/tmp/w2y_trackB.log` separately reports the C++ LRU matching a reference model under ASan/UBSan and the existing head test passing `322/322` with either row count.
  - **Opus caveats on `49,152` (`/tmp/w2y_trackB.log`):** `49,152` costs ~`0.18 ms` more per draft step in Opus's micro-check (`Q5_K`, `600` vs `416 µs`); only **`378`** of the **`18,432`** added rows have a nonzero count in `muse-vocab-freq.txt` (each count `1`). Opus explicitly recommended live comparison against `B70_MUSE_DF2_HEAD_SHORTLIST=30720` before relying on `49,152`.

## Track B2 — `M=17..32` Narrow Separate `qkv`/`gate` KS7 (`B70_MUSE_KQ_M32_KS7=1` Default, Opus)

- **Mechanism (`muse_glimmer_kq_int8.hpp`, `muse_glimmer_q8p_int8.hpp`):**
  - `m32_ks7_env()` (`B70_MUSE_KQ_M32_KS7`, default `1`); `kM32NormKs = 7`, `kM32Q8Ks = 3`.
  - **Post-audit tightened predicate:** `m32_few_columns(width, K, M) = m32_split(M) && K / 256 == 26 && (width == 4096 || width == 4608) && m32_ks7_env()` — i.e. `K = 6656` (`26` tiles of `256 K`) and only the measured separate **attention gate (`4096`)** or **fused Q/K/V (`4608`)** widths. Wave-2X `m32_split` (`M=17..32`) must be on.
  - **`Q5_K` / `Q6_K`:** `WK=7` `MT=4 WM=1` `SplitKernel` (`kM32NormKs`), with `Q5_K` keeping `past_l2_m32` `kPastL2` hint where stream-L2 enables it. Seven threads per 16 columns fill the card's `2048` threads and partition the 26 tiles as `4,4,4,4,4,3,3` (at most 4 tiles/thread vs 3–4 threads leaving ~half the card idle with 7–9 tiles on the slowest thread).
  - **`Q8_0_P` separate `qkv` (`width=4608`):** `Q8SplitKernel<kM32Q8Ks=3, 2>` (`Q8SplitKernel<3, 2>`, `WM=2` two 16-row halves with 3 threads each, partition `9,9,8`) when `!force_ks && m32_few_columns(...)`. In Opus's report Q8 `qkv` stays two halves of 16 rows because that already gave `1.07x`.
  - **`wo` left untouched:** `wo` has 16 K tiles (divides evenly by 4) and no thread/prefetch/grouping variant reached `1.05x` on any format in Opus's sweep; all-Q8 fused and fused `Q6+Q5` `qkv_gate` launches are also unchanged.
  - **Rollback:** `B70_MUSE_KQ_M32_KS7=0` restores Wave-2X kernels for A/B in one binary; `B70_MUSE_KQ_M32_SPLIT=0` disables `m32_split()` and therefore KS7 with it.
- **Standalone cold-DRAM wins vs Wave-2X (`M=24 / M=32`, `/tmp/w2y_trackB.log`):**

| Mix (separate `qkv` / `gate`) | `M=24` speedup | `M=32` speedup |
|---|---:|---:|
| `Q8+Q6` | **`1.076x`** | **`1.089x`** |
| `Q8+Q5` | **`1.077x`** | **`1.082x`** |
| `Q5+Q6` | **`1.117x`** | **`1.154x`** |

*(The `kq_int8.hpp` comment also records per-shape wins on the narrow launches: `Q6_K` gate `1.20x/1.22x`, `Q/K/V` `1.12x/1.14x`, `Q5_K` `1.20x/1.22x` and `1.13x/1.15x`, and `Q8` QKV two-halves `WK=3` at `1.07x`.)* Opus's pre-live estimate was **~`0.35–0.41 ms` per step (~`0.7%`)** end-to-end; see the live `m32_qkv_abba` section below for what actually happened on Card 0.

### Standalone Strict Verification & Spills (`/tmp/w2y_m32_v1.log`, `/tmp/w2y_m32_v0.log`, `/tmp/w2y_m32_ze.json`)

- **`B70_MUSE_KQ_M32_KS7=1` (env unset, default verified):** **`GPU_MUSE_2X_M32 PASS checks=1122 failures=0`** (`1122/1122` PASS, wiring line `B70_MUSE_KQ_M32_KS7=1`).
- **`B70_MUSE_KQ_M32_KS7=0`:** **`GPU_MUSE_2X_M32 PASS checks=1121 failures=0`** (`1121/1121` PASS, wiring line `B70_MUSE_KQ_M32_KS7=0`). The 1-check difference vs `v1` is solely the `if (!std::getenv("B70_MUSE_KQ_M32_KS7")) check(kq::m32_ks7_env(), ...)` default-value assertion that runs only when the env var is unset.
- **Accuracy vs Wave-2W and FP32 reference (identical in `v1` and `v0` except wiring count):**
  - Separate `qkv`/`gate` checks in log: `Q5_K` `relL2` vs Wave-2W **`<= 4.35e-05`** (vs FP32 `<= 7.85e-03`), `Q6_K` **`<= 5.12e-05`** (`<= 7.91e-03`), `Q8_0_P` **`0.00e+00`** (`<= 7.52e-03`, bit-identical to Wave-2W). Mixed `Q6_K+Q5_K` `<= 4.97e-05`, `Q8_0_P+Q6_K` `<= 3.14e-06`, `Q8_0_P+Q5_K` `<= 1.11e-06`, `Q5_K+Q6_K` `<= 4.95e-05` vs Wave-2W. (Matches Opus's report that sum-order changes on `Q5_K`/`Q6_K` stay at `relL2` at most ~`5e-5`.)
  - `HeadArgmax` `Q5_K` and `Q6_K`: `208 rows, 6 left to the logits, 0 other picks than Wave-2W` in both runs.
  - KS7 wiring matrix checks `M=17, 24, 31, 32` for separate `qkv` and `gate` (`Q5_K`, `Q6_K`, `Q8_0_P`) plus `wo` and `force_ks` guards under `M32_SPLIT=1/0` and `KS7=1/0`.
- **Spills/zeinfo (`/tmp/w2y_m32_ze.json`):** sha256 `f5ada7b8266bc7f8ebb3ee27ee5cb361e28d8126c42c1c9956cb7a80d6c79d07`, `images=3`, `kernels=28`, **`0/0/0` spills/private/thread-buffer**.

## Live Card-0 ABBA, Regression & Safety (`/tmp/w2y_live.log`, `/tmp/wave2y_live.json`)

- **Verdict:** **`WAVE2Y_LIVE_ALL_PASS`** (`all_pass=true`, `failures=[]`, `skipped=[]`, `m32_qkv_skipped=false`, `sections=['gqa16_slm_twg_abba', 'df2_topk_49k_abba', 'm32_qkv_abba', 'regression', 'safety']`, `effort=low`, `card=0`). Terminal lines: `TOTAL_NEW_GPU_FAULTS=0`, `WAVE2Y_LIVE_ALL_PASS`.
- **Hygiene across all 35 cases:** `error` non-null on **`0`** cases, case `sha_mismatches` empty on **`35/35`**, `new_gpu_faults` sum **`0`**, `dmesg_fault_line_delta=0`, `TOTAL_NEW_GPU_FAULTS=0`. Runner `load_s` range **`7.1–9.34 s`** (`plain_ll` `7.1 s`). No server left running.

### Track A Live `gqa16_slm_twg_abba` (`B70_MUSE_GQA16_Q8_SLM_TWG` ABBA `0 → 1 → 1 → 0`)

- **Protocol:** `mode=speed`, `draft=True`, `kv=q8_0` (**pre-existing GQA Q8-KV Speed test lane** from Wave-2U/2X — default KV stays 16-bit, and `plain_ll` below ran `kv=f16`), `B70_MUSE_GQA16_Q8_SLM=1`, `B70_MUSE_HYBRID_KV=1`, `B70_MUSE_FAST_LOAD=1`, `B70_PROF=1`, 2 runs per arm, `n=128`.
- **Bit-exactness (`0-ULP` across arms observed):** **`all_arm1_match_arm0_sha=true` and `all_bit_identical=true` on all 3 groups** (`all_four_abba_runs_bit_identical_per_job=true` for every job). Runner sets `zero_ulp_enforced=false` in Speed mode ("Speed-mode SHA agreement across arms is reported, not a failure gate"), and `T_WG=2` nevertheless matched `T_WG=1` bit-for-bit live, matching standalone `same_rows()` `0-ULP`.

| Group / Protocol | `twg_0` mean D → `twg_1` mean D (`tok/s`) | Mean D ratio `1/0` | Per-job D ratio | `dec_attn_ms` `0 → 1` (speedup) | Wall `ms` `0 → 1` (wall speedup / `Δ` ms) | `P_tok/s` ratio | SHA12 |
|---|---:|---:|---|---|---|---:|---|
| `gqa16_slm_twg_m16` (`ctx=65536`, `WIDE_TREE=0`, `P16384`/`P32768`) | `72.1167 → 72.3875` | **`1.0038` (`+0.38%`)** | `P16384 1.0026` / `P32768 1.0047` | `3.3585 → 3.1603` (**`1.0627x`**; `P16384` `1.0458x` `2.6695→2.5525`, `P32768` `1.0742x` `4.0475→3.768`) | `50.3485 → 50.1587` (`1.0038x` / `-0.1898 ms`) | `0.9992` | `5bf7093f75e2` / `c708c3becde8` (identical both arms) |
| `gqa16_slm_twg_m32_wide` (`ctx=65536`, `WIDE_TREE=1 WIDE_ADAPT=0`, `P32768`) | `111.814 → 112.4555` | **`1.0057` (`+0.57%`)** | `P32768 1.0057` | `5.5865 → 5.237` (**`1.0667x`**) | `56.3215 → 55.982` (`1.0061x` / `-0.3395 ms`) | `1.0002` | `b8cb46037bcb` (identical both arms) |
| `gqa16_slm_twg_ctx131k` (`ctx=131072`, `B70_MUSE_HOST_EMBED=1`, `WIDE_TREE=0`, `P65536`) | `72.1935 → 72.86` | **`1.0092` (`+0.92%`)** | `P65536 1.0092` | `6.0145 → 5.4915` (**`1.0952x`**) | `53.3145 → 52.8` (`1.0097x` / `-0.5145 ms`) | `0.9997` | `787868e68ce4` (identical both arms) |

`T_WG=2` is a clean, bit-identical live win over `T_WG=1`: decode attention time improves **`1.0627x–1.0952x`** and mean D improves **`+0.38%` to `+0.92%`** across all three groups (largest gain at 131K context), with prefill unchanged (`0.9992x–1.0002x`) and `qkv_gate`/`wo`/`head` at parity (`~0.998–1.001x`).

### Track B1 Live `df2_topk_49k_abba` (`B70_MUSE_DF2_HEAD_TOPK` ABBA `0 → 1 → 1 → 0`, `EXTRA_LRU=1` fixed)

- **Protocol & scope note:** toggles `B70_MUSE_DF2_HEAD_TOPK` (`0` vs `1`) with **`B70_MUSE_DF2_EXTRA_LRU=1` fixed on every arm** and `B70_MUSE_DF2_HEAD_SHORTLIST` unset (`auto` tries `49,152` first), `B70_MUSE_FAST_LOAD=1`, `B70_PROF=1`, 2 runs per arm. This measures **drafter shortlist TOPK head scoring on vs off** (with auto `49,152` target and LRU active in both arms) — it is **not** an isolated `49,152` vs `30,720` comparison and **not** an isolated `EXTRA_LRU=1` vs `0` comparison.

| Group (`ctx=8192`, `kv=f16`, 2 runs/arm) | `topk_0` mean D → `topk_1` mean D (`tok/s`) | Mean D ratio `1/0` | Per-job D ratio `code / math / prose` (+ `math_g128`) | Wall `ms` `0 → 1` (wall speedup / `Δ` ms) | `P_tok/s` ratio | SHA parity (`0` vs `1`) |
|---|---:|---:|---|---|---:|---|
| `df2_topk_49k_spd_m16` (`mode=speed`, `WIDE_TREE=0`, `n=256`) | `109.7642 → 116.587` | **`1.0622` (`+6.22%`)** | `1.1519 / 1.0259 / 1.0261` | `47.4548 → 46.218` (`1.0268x` / `-1.2368 ms`) | `1.0058` | Differs on `code`/`prose`, same on `math` (`all_arm1_match_arm0_sha=false`); bit-repeatable within each arm |
| `df2_topk_49k_spd_wide_adapt_112` (`mode=speed`, `WIDE_TREE=1 WIDE_ADAPT=1 RATIO=1.12`, `n=256`) | `112.9997 → 109.418` | **`0.9683` (`-3.17%`)** | `1.0351 / 0.9433 / 0.938` | `50.4772 → 49.1648` (`1.0267x` / `-1.3124 ms`) | `0.9891` | Differs on `code`/`prose`, same on `math`; bit-repeatable within each arm |
| `df2_ll_s7_ddtree_topk_abba` (`mode=lossless`, `DDTREE=1 FAST_DRAFT=1`, `n=256`/`128`) | `60.0344 → 59.4681` | **`0.9906` (`-0.94%`)** | `0.9187 / 1.009 / 1.0042` (+ `math_g128 1.0113`) | `73.5102 → 72.5131` (`1.0138x` / `-0.9971 ms`) | `1.0072` | **`all_arm1_match_arm0_sha=true`, `zero_ulp_enforced=true`** — all `4/4` golden SHAs on all 4 arms |

- Speed SHAs (`0 → 1`): `df2_topk_49k_spd_m16` `code` `4eba0d386d7c → 52b23dfc1f66`, `math` `6b8fa94bc693` (same), `prose` `9e90791bb033 → d0cf7aba05eb`; `wide_adapt_112` `code` `7acb47bd1da9 → 2e082242e7a4`, `math` `6e2c398b7abd` (same), `prose` `2c8d25f680c5 → cb57269b59af`.
- Lossless `df2_ll_s7_ddtree` golden SHAs on every arm: `code dfddca5525e4`, `math 6b8fa94bc693`, `prose 2876ef1b54c0`, `math_g128 41873888adcf` (target verification `100%` unchanged — shortlist touches only drafter proposals).
- Mixed result to read plainly: `TOPK=1` gave **`+6.22%`** mean D on `spd_m16` (`code` D `94.6355 → 109.008`), but **regressed `-3.17%`** on `wide_adapt_112` (`math`/`prose` D ratios `0.9433`/`0.938`) and `-0.94%` mean D on Lossless `s7_ddtree` despite wall-ms improvements in all three. **`B70_MUSE_DF2_HEAD_TOPK=0` therefore remains default OFF**, and Opus's recommended isolated `49152` vs `30720` comparison was not run by this live script.

### Track B2 Live `m32_qkv_abba` (`B70_MUSE_KQ_M32_KS7` ABBA `0 → 1 → 1 → 0`, runner `M32_ENV=B70_MUSE_KQ_M32_KS7`)

- **Protocol:** `ctx=8192`, `kv=f16`, `mode=speed`, `draft=True`, `B70_MUSE_FAST_LOAD=1`, `B70_PROF=1`, 2 runs per arm, `n=256`, `B70_MUSE_KQ_M32_SPLIT=1` (default) in both arms.

| Group | `m32_0` mean D → `m32_1` mean D (`tok/s`) | Mean D ratio `1/0` | Per-job D ratio `code / math / prose` | `qkv_gate_ms` `0 → 1` (speedup) | `wall_ms` `0 → 1` (wall speedup / `Δ` ms) | `P` ratio | SHA behavior |
|---|---:|---:|---|---|---|---:|---|
| `m32_qkv_wide32` (`WIDE_TREE=1 WIDE_ADAPT=0`) | `119.3637 → 117.2748` | **`0.9825` (`-1.75%`)** | `1.0362 / 0.9698 / 0.9255` | `6.9375 → 6.3613` (**`1.0906x`**; per-job `1.0957 / 1.0935 / 1.0825`) | `52.1408 → 51.724` (`1.0081x` / `-0.4168 ms`) | `0.9984` | `all_arm1_match_arm0_sha=false` (`code`/`prose` differ, `math` same `6b8fa94bc693`); repeatable within each arm |
| `m32_qkv_wide_adapt_112` (`WIDE_TREE=1 WIDE_ADAPT=1 RATIO=1.12`) | `113.1215 → 113.0023` | **`0.9989` (`-0.11%`)** | `0.8985 / 1.0828 / 0.9475` | `6.615 → 6.2247` (**`1.0627x`**; per-job `1.0534 / 1.0621 / 1.0728`) | `50.8325 → 50.4758` (`1.0071x` / `-0.3567 ms`) | `1.002` | `all_arm1_match_arm0_sha=false` (all 3 differ across arms); repeatable within each arm |

- **Honest readout:** KS7 does exactly what it was designed to do on the GEMM — `qkv_gate_ms` drops **`1.0627x–1.0906x`** (and `wo`/`head` stay at parity: `wo` `2.869 → 2.8777 ms` and `2.7937 → 2.7985 ms`), and step wall time improves by `-0.36` to `-0.42 ms` (`1.0071x–1.0081x` wall speedup). **However, end-to-end mean D did not improve in either live Speed group**: changing `Q5_K`/`Q6_K` FP32 sum order on the 17–32-row lanes altered draft tokens/acceptance (`code`/`prose` SHAs change; per-job D ratios swing e.g. `code 0.8985` / `math 1.0828` on `wide_adapt_112` and `prose 0.9255` on `wide32`), offsetting the kernel win in mean D (`0.9825` and `0.9989`). Rollback `B70_MUSE_KQ_M32_KS7=0` is verified.

### Regression (`plain_ll` `5/5` Golden SHAs — Lossless Unchanged)

- **`plain_ll`** (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=False`, `load_s=7.1 s`): **`5/5`** golden SHAs (`sha_ok_code/math/prose/P2048_prose/P4096_prose` all `true`, `sha_mismatches=[]`, `meanD=23.3776`, `mean_decode_tok_s=22.4303`).

| Job | `P` (`tok/s`) | Prefill ms | `D` (`tok/s`) | `n` | SHA12 |
|---|---:|---:|---:|---:|---|
| `code` | `546.957` | `343.72` | `22.422` | `256` | `dfddca5525e4` |
| `math` | `679.389` | `300.27` | `22.432` | `256` | `6b8fa94bc693` |
| `prose` | `631.579` | `285.0` | `22.437` | `256` | `2876ef1b54c0` |
| `P2048_prose` | `798.179` | `2565.84` | `28.527` | `4` | `72bbf20b2ce6` |
| `P4096_prose` | `781.869` | `5238.73` | `21.07` | `1` | `e3e04cea2f5e` |

- **Canonical Lossless `df2_ll_s7_ddtree` regression** (`ctx=8192`, `kv=f16`, `mode=lossless`, `draft=True`, `load_s=8.23 s`): **`4/4`** golden SHAs (`sha_ok_code/math/prose/math_g128` all `true`, `meanD=59.4292`, `mean_decode_tok_s=53.371`); SHAs `dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0` / `41873888adcf`.
- **Default-on Speed sanity `df2_spd_m16`** (`ctx=8192`, `kv=f16`, `mode=speed`, `draft=True`, `load_s=8.14 s`): `error=None`, `sha_mismatches=[]`, `new_gpu_faults=0`, mean D **`109.6333 tok/s`** (`code 94.556`, `math 172.564`, `prose 61.78`).

### Safety

- `SAFETY ok=True`, `O mode` sequence **`0/1/0/2/0`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c`) all **`14e42e803951`**, `code64=874876ba89b7`, `cli_391=True` (`cli_returncode=0`, `cli_17x23_ok=True`), `new_gpu_faults=0`, `TOTAL_NEW_GPU_FAULTS=0`. No server left running.

## Dual Read-Only Audits & Folded Fixes

- **Carbon Pro** (`c6e95ba0-e16d-4388-b73f-3212b1a35942`): **`0 P0, 0 P1, 5 P2, 6 P3`**.
- **Codex Astra 6.3 `high`** (`gpt-6.3-astra`, `reasoning effort: high`, session `01a2b3cd-26e9-7df3-9c4d-c7686a90b208`, `/tmp/w2y_astra_audit.txt`): **No P0 findings. One P1, six P2, and three P3 findings.** (`0 P0, 1 P1, 6 P2, 3 P3`).

### Folded Fixes (all in tree; post-fold standalone, syntax, CPU and live gates all green)

1. **Narrow `T_WG=4` oversized-shift UB (`Astra P1 #1`):** narrow non-`WIDE` nibble mask changed from `uint32_t(a.depth >> (rt * 32))` to **`active ? uint32_t(a.depth >> (rt * 32)) : 0u;`** — inactive `rt=2,3` threads at `M<=16` no longer shift the 64-bit `depth` by 64/96 bits, while still participating in staging and barriers.
2. **Allocation-failure fallback hardening (`Astra P2 #2`):** `std::bad_alloc` guard around host frequency file open/parse (so host OOM refuses cleanly instead of escaping), skip duplicate file read across auto row-count fallback, and **`d.allocs.reserve(d.allocs.size() + 2)`** (with `std::bad_alloc` catch + rollback) before device allocations so `allocs.push_back` cannot throw untracked after `malloc_device`.
3. **KS7 dispatch shape tightening (`Astra P2 #3`):** `m32_few_columns` tightened to `width == 4096 || width == 4608` (with `m32_split(M)` and `K / 256 == 26`) so unmeasured narrow K/V-only and TP-sharded widths do not silently get the `WK=7`/`WK=3` sum-order change.
4. **Python contract regexes tightened (`Astra P2 #4` / `Carbon P2 #1`):** all **4 regexes** in `test_muse_2y_shortlist_cpu.py` scoped to their specific function/class and asserting the actual expressions. Astra had demonstrated all 4 false-passing against reversed `49152/30720` order, disabled pinning, 1-slot ring, and forced-off LRU; post-fix `/tmp/w2y_cpu_shortlist2.log` passes `HEADER_CONTRACTS=PASS` / `PASS`.
5. **GQA test verification strengthened (`Carbon P2 #3/#4` + `Astra P2 #5/#6/#8`, `test_muse_2x_gqa16_q8_slm_gpu.cpp`):** full tail guard, **`same_rows()` `0-ULP` full-row parity vs `W2X`** (plus public-vs-direct dispatch `0-ULP` `same_rows`), fresh **`clean_h`** upload immediately before each variant's clean baseline run, **`M=9`** coverage, and **true isolated zero-mass** test at **`M=1, kv_pos=16, s=2` with `K=-Inf` and `V=NaN`** (positive nonzero `Q` & `K` codes on the isolated tail) instead of the old `M=16, kv_pos=512` fixture whose partition still had 8 finite prefix tiles.
6. **SLM doc comment corrected:** header now documents **`16.125 KiB`** (`T_WG=1`, 16 flag words) and **`16.25 KiB`** (`T_WG>=2`, 32 staging threads, 1-key/thread scatter, 32 flag words) separately.

### Deferred to Wave-2Z Cumulative `xhigh` Sweep

- **`ks7_off` in `verify_cell()`** (`Astra P2 #7`, `test_muse_2x_m32_split_gpu.cpp`): `c.ks7_off` is benchmarked and `KS7=0` is verified via a separate `B70_MUSE_KQ_M32_KS7=0` process (`1121/1121` PASS), but `verify_cell()` in a single process still compares against `before` (Wave-2W) rather than running `c.ks7_off` directly.
- **`q8p gate=4096 WK=4`** (`Q8_0_P` gate width `4096` `WK` qualification).
- **`EsimdGqa16SplitKQ8Slm` `if (active)` compute skip** (skipping inner-loop compute for inactive row tiles beyond current Q/output/shift guards).
- **Pre-2X parity tests `test_muse_2p` / `test_muse_2c`** (cross-regime byte-identity assumptions against pre-2X arithmetic).
- **`Astra P1.1`** (`bad_v` fixup using FP16 `p` matching `q8kv::v_cold`, vs reading FP32 `s` directly which would add register pressure / thread-buffer spill risk).

## Spill & Binary Gates (`/tmp/w2y_zeinfo.json`)

- **Binary sha256:** `d756ba88c5b129e1b92f399d741f57ae33a2dc7cb25e5feec6eef98c1499e346` (`266,952,432` B, `255M`, dual-installed at `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`, both sha256-verified identical); **baseline Wave-2X sha256:** `7c74116d584232a4f1aa2efd89c6f1129a9634c49ca71dba9b6f60a51d3e4ff7`.
  - `images=64` (`+0` vs Wave-2X `64`)
  - `kernels=5957` (`+8` vs Wave-2X `5949`)
  - `spills=19 (+0)`, `private=19 (+0)`, `thread_buffer=44 (+0)` — **zero new spills, private-memory, or thread-buffer kernels**
  - `new_or_changed=[]` (no existing kernel record changed)
- **Syntax checks:** `SYN_G31_OK` (`/tmp/w2y_syn_g31_2.log`, 802 warnings, warnings only), `SYN_LPG_OK` (`/tmp/w2y_syn_lpg_2.log`, 494 warnings, warnings only), `SYN_T1_LPG_OK` (`/tmp/w2y_syn_t1_lpg.log`) and `SYN_T2_LPG_OK` (`/tmp/w2y_syn_t2_lpg.log`) (test LPG logs contain only `-ffp-model=precise` vs `-ffp-contract=off` override warnings).

## Env Knobs & Defaults Summary

| Flag | Default | Rollback / Isolation |
|---|---|---|
| `B70_MUSE_GQA16_Q8_SLM_TWG` | `1` (`T_WG=2, AHEAD=2` shared SLM tile for `M>8` when SLM active and `n_kv_heads==2`; `T_WG=1, AHEAD=2` for `M<=8`) | `=0` restores Wave-2X `T_WG=1, AHEAD=1` (`EsimdGqa16SplitKQ8Slm<16,128,1,WIDE>`). `B70_MUSE_GQA16_Q8_SLM=0` bypasses all SLM variants to S8 V2. |
| `B70_MUSE_KQ_M32_KS7` | `1` (`M=17..32` `m32_split` only, `K/256==26` (`K=6656`), `width==4096` gate or `width==4608` QKV: `Q5_K`/`Q6_K` `WK=7 MT=4 WM=1`, `Q8_0_P` QKV `WK=3 WM=2`; Speed/Balanced INT8 only) | `=0` restores Wave-2X `M32` `WK=4` / `WK=3` kernels. `B70_MUSE_KQ_M32_SPLIT=0` disables `m32_split` and KS7. Never active in Lossless target verification. `wo` and fused launches untouched. |
| `B70_MUSE_DF2_EXTRA_LRU` | `1` (LRU eviction of unpinned extra bands at capacity `512`; tokens `200000..200031` bands pinned; 4-slot `8 KiB` host snapshot ring) | `=0` restores prior insertion freeze (first bands stay until reset). Affects drafter context bands only. |
| `B70_MUSE_DF2_HEAD_SHORTLIST` | `auto` (tries `49,152` rows, falls back to `30,720` if budget refuses; stops fallback on file error) | `=30720` pins the Wave-2U/2X `30,720`-row count; `=0` scores all rows. Only allocated/used when shortlist head path is enabled. |
| `B70_MUSE_DF2_HEAD_TOPK` | **`0`** (`0 B` extra default shortlist VRAM; default unchanged) | `=1` enables the shortlist drafter head + top-16 INT8 launch (draft proposals only; Lossless target stays `0-ULP`). |

## Wave-2Z Scout Summary (Scout `9320ea86-9ca1-493b-b1a1-b53463d4289a` — Queued Next)

*(Numbers below are the scout's measurements/projections, not new Wave-2Y measurements.)*

1. **Rank #1 — `EsimdGqa16SplitKQ8Slm` LSC/SLM-read-bound fix:** scout identifies the SLM kernel as **LSC/SLM-read-bound** (`6.8–6.9 TB/s` LSC rate, **7.6% slower than FP16 at 64K** despite being DRAM-light). Proposed fix: **`BK=32` + contiguous `64 B` stores + `BQ=16, HD=64`**, projected **`+4–6%` @ 64K, `+8–11%` @ 131K, `+14–20%` @ 256K**.
2. **Rank #2 — `0-ULP` `SimtXmxQ80Ahead` with proper tile loads:** **`256 B` tile loads + double-buffered + `MR=9..15`**, **`0-ULP`**, projected **`+4.8–6.4%`** on `df2_ll_s15_ddtree` (addressing Wave-2W's reverted 32 B step-load `Q80` version that was bandwidth-starved).
3. **Rank #3 — `FA2-128 Q8 S8 V2` `BQ=16, HD=64`:** tile geometry change projected **`+5–12%`** prefill at **`32K–256K`**.
- **Scheduled audit:** cumulative **`xhigh`** Codex Astra 6.3 sweep across **`2X–2Z`**, which will also pick up the Wave-2Y deferred items listed above.

## Receipt Hygiene

This receipt task wrote only `results/muse-glimmer-1x-wave2y.json`, `results/muse-glimmer-1x-wave2y.md`, and prepended the Wave-2Y entry to `CURRENT.md` directly above Wave-2X (leaving Wave-2X, Wave-35, Wave-2W and all older entries below byte-for-byte untouched). **No source or test files were edited by this receipt task, no builds or GPU commands were run by this receipt task, and no `git commit` or `git push` was run.** Live GPU jobs ran per-case via the runner and stopped after measurement (no resident server left behind).
