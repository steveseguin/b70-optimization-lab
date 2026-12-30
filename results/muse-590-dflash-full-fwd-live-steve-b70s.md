# Muse `#590` — DFlash-2 Full-Forward Geometry Live Card-0 ABBA (`B70_MUSE_DFLASH_FULL_FORWARD`)

- Overall OK: **`True`** · Status: **`ok`**
- Recommendation: **`keep_default_off`** · `recommend_default_flip`: **`False`**
- `TOTAL_NEW_GPU_FAULTS`: **`0`** · `journal_ok`: `True` · `faults_clean`: `True`
- Created (UTC): `2026-12-30T11:02:42.320644+00:00` · Updated: `2026-12-30T12:41:57.145612+00:00` · Card: `0`
- Engine: `$HOME/b70-optimization-lab/arcane/build/b70_engine` · Model: `$HOME/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf` · Draft: `$HOME/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
- KV / mode: `q8_0` / `speed` · `--max-new`: `64` · `--abba-reps`: `4` (schedule `[0, 1, 1, 0]`) · `--skip-prof`: `False`
- **Merged provenance:** Part 1 (`108` runs, completed-run faults=`0`) + Part 2 tail (`1` run(s), completed-run faults=`0`, timeout-kill CCS resets=`1`, `timeout 5400 hit on final run 109/109 (lossless_parity P=65536 cap=7 ff=1); 1 timeout-induced CCS engine reset at 07:32:42 local (12:32:42Z), 0 faults on all 108 Part 1 completed runs and all Part 2 tail runs`); `lossless_oracle_64k_sha256_identical=True`, continuous `journalctl -k --since` `2026-12-30 11:02:42 UTC`.
  - Timeout-kill reset line (verbatim): `Dec 30 07:32:42 steve-b70s kernel: xe 0000:43:00.0: [drm] Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=2, state=0x289`

## 0. Scope, protocol and metric definitions (`#590`)

- **Scope (`full-backbone / short-selector`):** B70_MUSE_DFLASH_FULL_FORWARD=1 runs the 5-layer DFlash-2 backbone on all 16 trained rows (forward_rows = row_limit = min(16, max_new, remaining_ctx) = 16 for max_new>=16 and multi-K ctx) while LM head + proposal selector run on verify_cap rows. When OFF (default), backbone forward rows == verify_cap + 1 (4/6/8 rows for verify_cap 3/5/7). Truncated proposal tail [verify_cap .. forward_rows-2] is never read, copied or verified; LM head + selector see only verify_cap proposal positions, so token proposals passed to target verification are unchanged in contract and every proposed token is target-verified (lossless).
- **Target-only oracle:** Deterministic target-only greedy oracle per context P: no --draft, no --spec (Muse CLI rejects literal `--spec 0`; --mtp 0 without draft/spec is target-only spec=0), explicit `--temp 0 --top-k 1`, B70_PROF=0, fresh --serve process. In `--mode lossless --kv f16`, every run must match 100% exact target-only greedy token IDs (and terminal EOS signature) or fail closed. In `--mode speed --kv q8_0`, M>=4 vs M=1 crosses the kq_xmx / M1_FAST kernel boundary, so within-arm repeatability is enforced fail-closed while oracle/cross-arm parity is logged transparently.
- **`--spec-stats` note:** b70_engine has no `--spec-stats` CLI flag; `--serve` calls `eng.set_spec_stats(true)` unconditionally (b70_engine.cpp:3112), producing `[Muse] DFlash-2 steps=...` on stderr.
- **Default policy:** B70_MUSE_DFLASH_FULL_FORWARD stays default OFF. `recommend_default_flip=True` is only a recommendation signal when the preregistered gate passes on a fault-free, 100% parity-exact matrix; changing any default still requires the owner's decision.
- **Fresh process & state isolation:** a brand-new `--serve` process is launched and cleanly stopped (`Q` + reap) for every single run; KV and DFlash-2 history are never reused across `FULL_FORWARD=0` vs `1` (or across repeats).
- **ABBA environment:** `B70_MUSE_DDTREE=0`, `B70_MUSE_PL_BYPASS=0`, `B70_PROF=0` (uncontaminated wall-clock), fixed `--spec <verify_cap>` (explicit `--spec` disables depth adaptation), `B70_MUSE_DFLASH_FULL_FORWARD=0` vs `1`. Ambient Muse switches are stripped.
- **Telemetry barrier:** synchronous `R` (`@@OK`) after `@@DONE` before reading the stderr slice so `finish_request()` DFlash-2 lines are present. Missing `[Muse] DFlash-2 steps=...` on a drafted run or any banner mismatch fails closed.
- **Metric formulas:** `n_emitted = len(gen_ids)` (wire `@@TOK` count == `@@DONE n`; `G2` prints the prefill-produced `pending_tok` first); `n_decoded = max(0, n_emitted - 1)` (tokens decoded after that first token, matching `bench_muse_682_roles_slm.py`); `tok_s = n_decoded*1000/decode_ms`; `ms/tok = decode_ms/n_decoded`; `ms/step = decode_ms/steps`; `accepted/step = kept/steps`; `committed/step = (kept+steps)/steps`; `accept_rate = kept/guessed`. `Δ% = 100*(v1-v0)/v0` (`1` = `FULL_FORWARD=1` vs `0` = `FULL_FORWARD=0`): positive `tok/s` Δ = faster; negative `ms/tok`, `ms/step`, `draft_ms`, `verify_ms` Δ = faster.

## 1. Primary chain-mode ABBA matrix (`B70_PROF=0`, `B70_MUSE_DDTREE=0`, `B70_MUSE_PL_BYPASS=0`)

Note: In `--mode speed --kv q8_0`, target-only (`M=1`, FP16 GEMV + `M1_FAST`) and drafted (`M>=4`, `kq_xmx` int8 activations + `SplitKQ8Slm`) cross a numerical kernel boundary and are not guaranteed bit-identical. Speed enforces **within-arm repeatability** and reports `oracle` / `cross_arm` parity transparently; exact 100% target-only greedy parity is enforced strictly in `--mode lossless --kv f16` (see Section 4b).

| P | verify_cap | tok/s 0 | tok/s 1 | Δ tok/s % | ms/tok 0→1 | Δ ms/tok % | ms/step 0→1 | accepted/step 0→1 | committed/step 0→1 | Runs/arm | Repeat | 0==1 | Oracle parity |
|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---|---|---|
| 8192 | 3 | 79.55 | 79.27 | -0.35% | 12.571→12.616 | 0.35% | 46.587→46.752 | 2.706→2.706 | 3.706→3.706 | 2/2 | True | True | True |
| 8192 | 5 | 89.54 | 95.67 | 6.84% | 11.168→10.453 | -6.40% | 46.905→47.036 | 3.200→3.500 | 4.200→4.500 | 2/2 | True | True | True |
| 8192 | 7 | 102.29 | 102.12 | -0.17% | 9.776→9.793 | 0.17% | 47.376→47.457 | 3.846→3.846 | 4.846→4.846 | 2/2 | True | True | True |
| 16384 | 3 | 63.48 | 74.08 | 16.70% | 15.754→13.499 | -14.31% | 47.261→47.248 | 2.000→2.500 | 3.000→3.500 | 2/2 | True | True | False |
| 16384 | 5 | 83.15 | 88.47 | 6.39% | 12.026→11.304 | -6.00% | 47.352→47.475 | 2.938→3.200 | 3.938→4.200 | 2/2 | True | True | False |
| 16384 | 7 | 88.21 | 101.58 | 15.16% | 11.336→9.844 | -13.16% | 47.612→47.706 | 3.200→3.846 | 4.200→4.846 | 2/2 | True | True | False |
| 65536 | 3 | 54.98 | 66.24 | 20.48% | 18.188→15.096 | -17.00% | 49.818→50.054 | 1.739→2.316 | 2.739→3.316 | 2/2 | True | False | False |
| 65536 | 5 | 74.43 | 74.30 | -0.17% | 13.435→13.458 | 0.17% | 49.790→49.875 | 2.706→2.706 | 3.706→3.706 | 2/2 | True | True | False |
| 65536 | 7 | 60.07 | 69.96 | 16.47% | 16.648→14.293 | -14.14% | 49.943→50.027 | 2.000→2.500 | 3.000→3.500 | 2/2 | True | False | False |
| 131072 | 3 | 57.15 | 59.86 | 4.74% | 17.499→16.707 | -4.53% | 52.498→52.627 | 2.000→2.150 | 3.000→3.150 | 2/2 | True | True | True |
| 131072 | 5 | 70.25 | 62.70 | -10.74% | 14.235→15.948 | 12.04% | 52.751→52.880 | 2.706→2.316 | 3.706→3.316 | 2/2 | True | True | True |
| 131072 | 7 | 79.23 | 74.18 | -6.37% | 12.622→13.481 | 6.80% | 53.013→53.080 | 3.200→2.938 | 4.200→3.938 | 2/2 | True | True | True |

## 2. Paired deltas (`%`, `FULL_FORWARD=1` vs `0`) across all tracked metrics

`tok/s`, `ms/tok` and `accepted/step` / `committed/step` deltas are from the `B70_PROF=0` ABBA arms (means; medians also in JSON). `draft_ms` and `verify_ms` deltas are from the dedicated single-pair `B70_PROF=1` pass and are diagnostic (never mixed into ABBA wall medians).

| P | verify_cap | Δ tok/s % | Δ ms/tok % | Δ draft_ms % (`B70_PROF=1`) | Δ verify_ms % (`B70_PROF=1`) | Δ accepted/step % | Δ committed/step % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 3 | -0.35% | 0.35% | 3.68% | 0.10% | 0.00% | 0.00% |
| 8192 | 5 | 6.84% | -6.40% | 2.74% | 0.03% | 9.38% | 7.14% |
| 8192 | 7 | -0.17% | 0.17% | 2.55% | 0.12% | 0.00% | 0.00% |
| 16384 | 3 | 16.70% | -14.31% | 8.70% | -0.87% | 25.00% | 16.67% |
| 16384 | 5 | 6.39% | -6.00% | 2.59% | 0.02% | 8.94% | 6.67% |
| 16384 | 7 | 15.16% | -13.16% | 2.76% | 0.00% | 20.19% | 15.38% |
| 65536 | 3 | 20.48% | -17.00% | 3.44% | 0.37% | 33.16% | 21.05% |
| 65536 | 5 | -0.17% | 0.17% | 2.81% | 0.05% | 0.00% | 0.00% |
| 65536 | 7 | 16.47% | -14.14% | 1.13% | 0.20% | 25.00% | 16.67% |
| 131072 | 3 | 4.74% | -4.53% | 2.30% | 0.07% | 7.50% | 5.00% |
| 131072 | 5 | -10.74% | 12.04% | 2.49% | 0.07% | -14.42% | -10.53% |
| 131072 | 7 | -6.37% | 6.80% | 1.53% | -0.13% | -8.20% | -6.25% |

## 3. Dedicated `B70_PROF=1` breakdown pass (1 run per `(P, verify_cap, full_forward)`; diagnostics only)

`draft_ms` = `df2_draft` bucket (or span fallback) ms/step from `[B70_PROF:muse_decode]`; `verify_ms` = residual after `draft_ms` out of total decode ms/step (source column shows profiler wall vs wire). If profiler output format differs, raw unmatched lines are retained in JSON (`prof_split.unparsed_df2_lines`) without failing the run.

| P | verify_cap | FULL_FORWARD | draft_ms/step | verify_ms/step | df2_commit ms/step | prof wall ms/step | total ms/step (source) | ABBA run tok/s (B70_PROF=0 ref mean) | parity | prof_parse_ok |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| 8192 | 3 | 0 | 5.240 | 42.354 | 0.358 | 47.594 | 47.594 (prof_muse_decode_wall_ms_per_step) | 79.55 | True | True |
| 8192 | 3 | 1 | 5.433 | 42.396 | 0.362 | 47.829 | 47.829 (prof_muse_decode_wall_ms_per_step) | 79.27 | True | True |
| 8192 | 5 | 0 | 5.357 | 42.515 | 0.363 | 47.872 | 47.872 (prof_muse_decode_wall_ms_per_step) | 89.54 | True | True |
| 8192 | 5 | 1 | 5.504 | 42.527 | 0.366 | 48.031 | 48.031 (prof_muse_decode_wall_ms_per_step) | 95.67 | True | True |
| 8192 | 7 | 0 | 5.020 | 43.277 | 0.367 | 48.297 | 48.297 (prof_muse_decode_wall_ms_per_step) | 102.29 | True | True |
| 8192 | 7 | 1 | 5.148 | 43.331 | 0.370 | 48.479 | 48.479 (prof_muse_decode_wall_ms_per_step) | 102.12 | True | True |
| 16384 | 3 | 0 | 4.999 | 43.180 | 0.357 | 48.179 | 48.179 (prof_muse_decode_wall_ms_per_step) | 63.48 | False | True |
| 16384 | 3 | 1 | 5.434 | 42.803 | 0.358 | 48.237 | 48.237 (prof_muse_decode_wall_ms_per_step) | 74.08 | False | True |
| 16384 | 5 | 0 | 5.410 | 42.928 | 0.359 | 48.338 | 48.338 (prof_muse_decode_wall_ms_per_step) | 83.15 | False | True |
| 16384 | 5 | 1 | 5.550 | 42.935 | 0.360 | 48.485 | 48.485 (prof_muse_decode_wall_ms_per_step) | 88.47 | False | True |
| 16384 | 7 | 0 | 5.441 | 43.127 | 0.361 | 48.568 | 48.568 (prof_muse_decode_wall_ms_per_step) | 88.21 | False | True |
| 16384 | 7 | 1 | 5.591 | 43.128 | 0.363 | 48.719 | 48.719 (prof_muse_decode_wall_ms_per_step) | 101.58 | False | True |
| 65536 | 3 | 0 | 5.232 | 45.457 | 0.359 | 50.689 | 50.689 (prof_muse_decode_wall_ms_per_step) | 54.98 | False | True |
| 65536 | 3 | 1 | 5.412 | 45.627 | 0.355 | 51.039 | 51.039 (prof_muse_decode_wall_ms_per_step) | 66.24 | False | True |
| 65536 | 5 | 0 | 5.053 | 45.621 | 0.364 | 50.674 | 50.674 (prof_muse_decode_wall_ms_per_step) | 74.43 | False | True |
| 65536 | 5 | 1 | 5.195 | 45.644 | 0.366 | 50.839 | 50.839 (prof_muse_decode_wall_ms_per_step) | 74.30 | False | True |
| 65536 | 7 | 0 | 5.151 | 45.618 | 0.363 | 50.769 | 50.769 (prof_muse_decode_wall_ms_per_step) | 60.07 | False | True |
| 65536 | 7 | 1 | 5.209 | 45.709 | 0.362 | 50.918 | 50.918 (prof_muse_decode_wall_ms_per_step) | 69.96 | False | True |
| 131072 | 3 | 0 | 5.267 | 48.081 | 0.367 | 53.348 | 53.348 (prof_muse_decode_wall_ms_per_step) | 57.15 | True | True |
| 131072 | 3 | 1 | 5.388 | 48.116 | 0.364 | 53.504 | 53.504 (prof_muse_decode_wall_ms_per_step) | 59.86 | True | True |
| 131072 | 5 | 0 | 5.376 | 48.235 | 0.365 | 53.611 | 53.611 (prof_muse_decode_wall_ms_per_step) | 70.25 | True | True |
| 131072 | 5 | 1 | 5.510 | 48.270 | 0.365 | 53.780 | 53.780 (prof_muse_decode_wall_ms_per_step) | 62.70 | True | True |
| 131072 | 7 | 0 | 5.423 | 48.421 | 0.364 | 53.844 | 53.844 (prof_muse_decode_wall_ms_per_step) | 79.23 | True | True |
| 131072 | 7 | 1 | 5.506 | 48.360 | 0.369 | 53.866 | 53.866 (prof_muse_decode_wall_ms_per_step) | 74.18 | True | True |

## 4. Default tree-mode spot-check (`B70_MUSE_DDTREE` unset, `B70_MUSE_PL_BYPASS=0`)

| P | verify_cap | tok/s 0→1 | Δ tok/s % | accepted/step 0→1 | Δ accepted/step % | committed/step 0→1 | Δ ms/tok % | parity | status |
|---:|---:|---|---:|---|---:|---|---:|---|---|
| 8192 | 3 | 70.79→70.60 | -0.26% | 2.316→2.316 | 0.00% | 3.316→3.316 | 0.26% | True | ok |
| 8192 | 5 | 83.42→94.28 | 13.01% | 2.938→3.500 | 19.15% | 3.938→4.500 | -11.52% | False | ok |
| 8192 | 7 | 110.70→110.47 | -0.21% | 4.250→4.250 | 0.00% | 5.250→5.250 | 0.21% | True | ok |
| 65536 | 3 | 63.48→63.42 | -0.11% | 2.150→2.150 | 0.00% | 3.150→3.150 | 0.11% | False | ok |
| 65536 | 5 | 70.29→78.13 | 11.16% | 2.500→2.938 | 17.50% | 3.500→3.938 | -10.04% | False | ok |
| 65536 | 7 | 66.37→69.93 | 5.36% | 2.316→2.500 | 7.95% | 3.316→3.500 | -5.09% | False | ok |

## 4b. Dedicated Lossless FP16 exact-parity check (`--mode lossless --kv f16`, `B70_MUSE_DDTREE=0`, `B70_MUSE_PL_BYPASS=0`)

- All exact target-only greedy token ID parity: **`True`** (`18/18` runs)

| P | verify_cap | FULL_FORWARD | n_emitted | n_decoded | tok/s | accept/step | Exact oracle parity | First diff | Status |
|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 8192 | 3 | 0 | 64 | 63 | 57.74 | 2.316 | True | None | ok |
| 8192 | 3 | 1 | 64 | 63 | 57.66 | 2.316 | True | None | ok |
| 8192 | 5 | 0 | 64 | 63 | 60.48 | 2.938 | True | None | ok |
| 8192 | 5 | 1 | 64 | 63 | 68.14 | 3.500 | True | None | ok |
| 8192 | 7 | 0 | 64 | 63 | 59.42 | 3.846 | True | None | ok |
| 8192 | 7 | 1 | 64 | 63 | 59.47 | 3.846 | True | None | ok |
| 16384 | 3 | 0 | 64 | 63 | 47.73 | 1.864 | True | None | ok |
| 16384 | 3 | 1 | 64 | 63 | 47.56 | 1.864 | True | None | ok |
| 16384 | 5 | 0 | 64 | 63 | 45.18 | 2.150 | True | None | ok |
| 16384 | 5 | 1 | 64 | 63 | 47.25 | 2.316 | True | None | ok |
| 16384 | 7 | 0 | 64 | 63 | 44.79 | 2.938 | True | None | ok |
| 16384 | 7 | 1 | 64 | 63 | 42.64 | 2.706 | True | None | ok |
| 65536 | 3 | 0 | 64 | 63 | 37.33 | 2.000 | True | None | ok |
| 65536 | 3 | 1 | 64 | 63 | 35.51 | 1.864 | True | None | ok |
| 65536 | 5 | 0 | 64 | 63 | 32.34 | 2.150 | True | None | ok |
| 65536 | 5 | 1 | 64 | 63 | 34.10 | 2.316 | True | None | ok |
| 65536 | 7 | 0 | 64 | 63 | 28.96 | 2.500 | True | None | ok |
| 65536 | 7 | 1 | 64 | 63 | 32.95 | 2.938 | True | None | ok |

## 5. Default-OFF recommendation gate (`recommend_default_flip`)

- **`recommend_default_flip`:** `False` · **`recommendation`:** `keep_default_off`
- Thresholds: min cell `tok/s` Δ% ≥ `1.0`, median cell `tok/s` Δ% ≥ `3.0`, parity = `100% exact greedy token IDs in --mode lossless (and within-arm repeatability in --mode speed; Speed M>=4 vs M=1 crosses kq_xmx/M1_FAST)`, faults = `TOTAL_NEW_GPU_FAULTS == 0 and journal_ok == True`.
- Observed: min cell `tok/s` Δ% = **`-10.74%`**, median = **`5.57%`**, max = **`20.48%`**.

| Gate | Pass |
|---|---|
| `all_chain_cells_complete` | `True` |
| `all_runs_100pct_greedy_token_parity` | `True` |
| `all_speed_arms_within_arm_repeatable` | `True` |
| `gpu_faults_clean_and_journal_ok` | `True` |
| `no_fatal_error` | `True` |
| `every_cell_tok_s_delta_positive` | `False` |
| `min_cell_tok_s_delta_pct_at_least_1pct` | `False` |
| `median_cell_tok_s_delta_pct_at_least_3pct` | `True` |

**Reasons:**
- gate failed: every_cell_tok_s_delta_positive
- gate failed: min_cell_tok_s_delta_pct_at_least_1pct
- Keep B70_MUSE_DFLASH_FULL_FORWARD default OFF.

## 6. Oracle and GPU fault audit

- Completed-run `TOTAL_NEW_GPU_FAULTS` = **`0`** (target `0`), `journal_ok` = `True` (fail-closed `journalctl -k` cursor since campaign start, never re-baselined), `faults_clean` = `True`.
- **Continuous-window disclosure:** `0` faults across all `108` completed Part 1 runs and `1` Part 2 tail run(s); **`1` timeout-kill CCS engine reset(s)** occurred when `timeout 5400` terminated the interrupted final kernel (see verbatim line under Merged provenance above).

| Oracle P | ctx | n_emitted | n_decoded | tok/s | tokens_sha256 | status |
|---:|---:|---:|---:|---:|---|---|
| 8192 | 12288 | 64 | 63 | 24.74 | `3eac93d9406de1f35d28e49350f4660cb5df6445f48dae85863a5cea69d2653e` | ok |
| 16384 | 20480 | 64 | 63 | 24.59 | `039e4117d5be163e2bd5ebd0fe9abdeee43df8fc1f37dbc48b3b5660d8420f14` | ok |
| 65536 | 69632 | 64 | 63 | 23.90 | `b52a3b0ee4098937d7ee06d2a222f64a3badbf1159bd1492c3e27b8681991710` | ok |
| 131072 | 139264 | 64 | 63 | 23.33 | `35067b371dfe15b53208d42b49df5a955dc3c83f5eea22f1da1252387db12fbe` | ok |
