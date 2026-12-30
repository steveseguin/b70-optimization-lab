# Muse #682 — Post-fix Verification: M1_FAST without SLM_V2, Roles Opt-in (1x Arc Pro B70)

- Overall OK: **`True`** · Status: **`complete`**
- Created (UTC): `2026-12-30T10:21:09.576776+00:00` · Updated: `2026-12-30T10:55:50.859341+00:00`
- Card: `0` · `TOTAL_NEW_GPU_FAULTS`: **`0`** (`faults_clean=True`, journal_ok=`True`)
- Binary: `$HOME/llm-optimizations/arcane/build/b70_engine` · Model: `$HOME/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf`
- Draft: `$HOME/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` · Gen: `64` · Spec (drafted): `15, 15`
- Groups completed: `postfix_m1, postfix_drafted, postfix_lossless` · Groups selected: `postfix_m1, postfix_drafted, postfix_lossless`
- Campaign policy: fresh `--serve` process per arm-run, never re-baselined journal cursor, synchronous `R` barrier after `@@DONE` before reading stderr slices, leader-only cleanup (no `killpg`).
- Pre-fix W2Z vs W2Y receipt, not changed by this run: `$HOME/llm-optimizations/results/muse-682-roles-slm-live-steve-b70s.json` (sha256 `ee41bd6e3a5c59311adf65cac7d00d39d9c93e985794090c58f253c2f6bc38bf`, created `2026-12-30T08:09:35.943648+00:00`)
- Binary check: the tokenizer process ran with `SLM_V2=0` and `M1_FAST` unset, and its banner had to say `gqa16_m1_fast=on`. A binary from before the fix says `off` there. Banner: `on`
- Note on Speed Q8_0 cross-arm parity: `SLM_V2=0` (Wave-2Y, `T_WG=1/2`, splits `31`/`15`) and `SLM_V2=1` (Roles, splits `16`/`8`) are different split-K reduction trees; pre-fix `16K` narrow showed expected low-order cross-arm divergence at token index 25. Defaulting `SLM_V2=0` restores Wave-2Y while keeping `M1_FAST` active; Lossless FP16 (`postfix_lossless`) bypasses these kernels and holds exact parity (`True`).

## 1. `postfix_m1`

No draft, one row, hybrid K/V (`hybrid(39f16+13q8)`, matching the shipped `--mode speed --kv q8_0` default and pre-fix `nodraft_q8`). `default` sets no switch, `m1_fast_0` is the rollback `B70_MUSE_GQA16_M1_FAST=0`.

| Cell | ctx | M | Arm | Kernel | Splits | Banner | wall ms/step | Δ wall | tok/s | Δ tok/s | Accept | Repeatable | Same tokens across arms | Status |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `postfix_m1_P131072` | 147456 | 1 | `m1_fast_0` | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=1>` | 32 | off | 46.168 | 0.00% | 21.66 | 0.00% | NA | True | True | ok |
| `postfix_m1_P131072` | 147456 | 1 | `default` | `EsimdGqa16M1S8Kernel` | 128 | on | 42.869 | -7.14% | 23.33 | 7.69% | NA | True | True | ok |

Δ is against the first arm of the cell; a negative Δ wall is faster.

## 2. `postfix_drafted`

Hybrid K/V (`hybrid(39f16+13q8)`), matching the 4 regressed pre-fix cells. `default` sets no switch (Wave-2Y SLM), `slm_v2_1` opts in to Roles. Narrow uses `--spec 15`, nominal `M=16`, `WIDE_TREE=0`; wide uses `--spec 15`, nominal `M=32`, `WIDE_TREE=1`, `WIDE_ADAPT=0`.

| Cell | ctx | M | Arm | Kernel | Splits | Banner | wall ms/step | Δ wall | tok/s | Δ tok/s | Accept | Repeatable | Same tokens across arms | Status |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `postfix_drafted_P65536_narrow_spec15` | 131072 | 16 | `default` | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=2>` | 31 | on | 52.556 | 0.00% | 171.25 | 0.00% | 61.5% | True | True | ok |
| `postfix_drafted_P65536_narrow_spec15` | 131072 | 16 | `slm_v2_1` | `EsimdGqa16SplitKQ8Roles` | 16 | on | 52.887 | 0.63% | 170.17 | -0.63% | 60.9% | True | True | ok |
| `postfix_drafted_P65536_wide_spec15` | 131072 | 32 | `default` | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=2>` | 15 | on | 56.417 | 0.00% | 186.11 | 0.00% | 40.1% | True | True | ok |
| `postfix_drafted_P65536_wide_spec15` | 131072 | 32 | `slm_v2_1` | `EsimdGqa16SplitKQ8Roles` | 8 | on | 57.566 | 2.04% | 156.34 | -16.00% | 36.6% | True | True | ok |
| `postfix_drafted_P131072_narrow_spec15` | 147456 | 16 | `default` | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=2>` | 31 | on | 56.459 | 0.00% | 159.41 | 0.00% | 60.9% | True | True | ok |
| `postfix_drafted_P131072_narrow_spec15` | 147456 | 16 | `slm_v2_1` | `EsimdGqa16SplitKQ8Roles` | 16 | on | 57.002 | 0.96% | 157.89 | -0.95% | 60.9% | True | True | ok |
| `postfix_drafted_P131072_wide_spec15` | 147456 | 32 | `default` | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=2>` | 15 | on | 65.364 | 0.00% | 137.69 | 0.00% | 32.9% | True | True | ok |
| `postfix_drafted_P131072_wide_spec15` | 147456 | 32 | `slm_v2_1` | `EsimdGqa16SplitKQ8Roles` | 8 | on | 66.115 | 1.15% | 136.13 | -1.14% | 32.9% | True | True | ok |

Δ is against the first arm of the cell; a negative Δ wall is faster.

## 3. `postfix_lossless`

`--mode lossless --kv f16`, no draft. The token IDs of the two arms must be the same.

| Cell | ctx | M | Arm | Kernel | Splits | Banner | wall ms/step | Δ wall | tok/s | Δ tok/s | Accept | Repeatable | Same tokens across arms | Status |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `postfix_lossless_P65536` | 131072 | 1 | `default` | `F16_GQA16_SplitK_or_FA2(Q8-only switches N/A)` | 32 | off | 51.651 | 0.00% | 19.36 | 0.00% | NA | True | True | ok |
| `postfix_lossless_P65536` | 131072 | 1 | `slm_v2_1` | `F16_GQA16_SplitK_or_FA2(Q8-only switches N/A)` | 32 | off | 51.636 | -0.03% | 19.37 | 0.03% | NA | True | True | ok |

Δ is against the first arm of the cell; a negative Δ wall is faster.
