# Track 2 — Muse `#695` WindowBypass Live Card-0 Verification (`steve-b70s`)

- **Date (UTC):** `2026-12-30T06:03:30Z`
- **Host / GPU:** `steve-b70s` — `1× Intel Arc Pro B70` (Card 0, `0000:43:00.0`, `117 GiB` RAM)
- **Overall Result:** **PASS (`20/20` gated cells, `FINAL_PASS=1`, `WAVE695_EXIT=0`)**
- **Binary:** `arcane/build/b70_engine` (dual-installed identically to `~/.local/bin/b70_engine`, SHA-256 `34d5521208b314aa0e7c9a38f0145be77bc448128cf4b5fc56a4ae31cdade1a0`; baseline pre-`aac89cf29d` SHA-256 `774fc3ef80c9ca3d4b0cf5f2c5abe55f80bcacf2640b70f3730e7ddf78a0777c`)
- **Models:** `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
- **Config:** `--card 0 --kv f16 --ctx 8192 --mode lossless --spec 15 --serve`
- **Hygiene:** `TOTAL_NEW_GPU_FAULTS=0` (`faults_clean=true`, `journal_ok=true`), `unreaped_processes=0`, `orphan_processes=0`
- **Harness:** `arcane/tests/bench_muse_695_bypass_live.py` (`--self-test`: `45/45 PASS`)
- **Spec stats source:** `--serve` calls `set_spec_stats(true)` in `b70_engine` (there is no `--spec-stats` CLI flag).
- **Bypass bound formula (aggregate, not per-step proof):** `b70_engine` prints aggregate summary counters `bypass=steps/guessed/kept`, so the harness gates the **aggregate average** `avg_guessed_per_bypass_step <= initial_bound` and caps aggregate `bypass_kept` by total remaining `max_new - 1` / `ctx - pos - 1` where computable. Here `initial_bound = min(depth, max_new-1, ctx-pos-1, explicit B70_MUSE_DDTREE_NODES if active, 15)` (`0` if cap `<= 0` or `B70_MUSE_PL_BYPASS=0`). Aggregate counters cannot prove individual per-step bounds (e.g., per-step proposals `3+1` at `NODES=2` average `2.0`).
- **Reference cell command:** the target-only greedy reference runs `--mtp 0` with **no `--draft` and no `--spec`** (Muse rejects `--spec 0` on the CLI); it is labeled `reference (--mtp 0)` below rather than implying a literal `--spec 0` flag.

## Wave M (`#733`) Build Blocker Fix Included in This Rebuild

Rebuilding `muse_tu.o` on `HEAD 47855aa92d` initially failed due to a double-nested namespace introduced by Wave M (`c1fe739427`): `arcane/src/models/muse_glimmer_q8p_int8.hpp` had `#include "muse_narrow_wk_policy.hpp"` inside `namespace b70::muse::q8p`, producing `b70::muse::q8p::muse::q8p::*`. CPU tests missed it because they included the policy header at global scope.

- **Fix (`arcane/src/models/muse_glimmer_q8p_int8.hpp`):** moved `#include "muse_narrow_wk_policy.hpp"` above the `#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)` guard at file scope and imported `narrow_wk_shape`, `effective_narrow_wk`, and `narrow_wk_admitted` into `namespace b70::muse::q8p` with `using` declarations.
- **Verification:**
  - `arcane/tests/test_muse_narrow_wk_tp_cpu.cpp` (`g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined`): `MUSE_NARROW_WK_TP_CPU_PASS checks=413 failures=0`.
  - `muse_tu.o` compiled cleanly (`0` errors).
  - `arcane/tests/arcane_zeinfo.py --baseline`: `MUSE new_or_changed: 0` (the `58` diff entries vs the older `774fc3ef…` baseline were strictly outside Muse: `dsv41`, `lfm3`, `gemma4`, `swa_relpe`, and `gqa_attn`).

## Live Card-0 Verification Matrix

All gated cells matched the Lossless reference (run with `--mtp 0`, no `--draft`, no `--spec`) **bit-for-bit (`0-ULP` token parity)** with zero local fault lines. Fixed-length cells require both candidate and reference token counts to equal `max_new`; `eos_stop_parity` requires an actual EOS stop event/token.

| Cell | Case | Pass | bypass steps/guessed/kept | Avg guessed/bypass-step | Bound | Parity vs reference (`--mtp 0`) |
|---|---|---:|---|---:|---:|---:|
| 2 | `NODES=1::copy` | True | `31/31/31` | `1.000` | `1` | True |
| 2 | `NODES=1::non_copy_control` | True | `0/0/0` | `0.000` | `1` | True |
| 2 | `NODES=2::copy` | True | `21/42/42` | `2.000` | `2` | True |
| 2 | `NODES=2::non_copy_control` | True | `0/0/0` | `0.000` | `2` | True |
| 2 | `NODES=7::copy` | True | `8/55/55` | `6.875` | `7` | True |
| 2 | `NODES=7::non_copy_control` | True | `0/0/0` | `0.000` | `7` | True |
| 2 | `NODES=15::copy` | True | `4/59/59` | `14.750` | `15` | True |
| 2 | `NODES=15::non_copy_control` | True | `0/0/0` | `0.000` | `15` | True |
| 2 | `NODES=unset::copy` | True | `4/59/59` | `14.750` | `15` | True |
| 2 | `NODES=unset::non_copy_control` | True | `0/0/0` | `0.000` | `15` | True |
| 3 | `NODES=15::max_new=1` | True | `0/0/0` | `0.000` | `0` | True |
| 3 | `NODES=15::max_new=3` | True | `1/1/1` | `1.000` | `2` | True |
| 3 | `NODES=15::max_new=6` | True | `1/4/4` | `4.000` | `5` | True |
| 3 | `NODES=1::max_new=1` | True | `0/0/0` | `0.000` | `0` | True |
| 3 | `NODES=1::max_new=3` | True | `1/1/1` | `1.000` | `1` | True |
| 3 | `NODES=1::max_new=6` | True | `2/2/2` | `1.000` | `1` | True |
| 4 | `mode_transition::lossless_post_mode0::copy` | True | `4/59/59` | `14.750` | `15` | True |
| 4 | `eos_stop_parity::lossless::copy_eos_prompt` | True | `0/0/0` | `0.000` | `15` | True |
| 5 | `PL_BYPASS=0::NODES=15::copy_rollback` | True | `0/0/0` | `0.000` | `0` | True |
| 5 | `PL_BYPASS=0::NODES=1::copy_rollback` | True | `0/0/0` | `0.000` | `0` | True |

## Key Checks Confirmed

- Explicit `B70_MUSE_DDTREE_NODES={1,2,7,15,unset}` caps the **aggregate average** `avg_guessed_per_bypass_step <= initial_bound` from the summary `bypass=steps/guessed/kept` counters; this does not by itself prove each individual bypass step's proposal count (e.g. `3+1` at `NODES=2` averages `2.0`).
- Non-copy control emits `0/0/0` bypass guesses across every `NODES` setting (with valid DFlash-2 and `bypass=0/0/0` statistics present on multi-token requests).
- Short `max_new={1,3,6}` windows respect `min(depth, max_new-1, bound)` with exact `0-ULP` parity and exact `max_new` token counts on both reference and candidate; eligible short-copy `max_new={3,6}` show positive engagement (`bypass_steps > 0`, `bypass_guessed > 0`), while `max_new=1` (`cap=0`) emits zero bypass guesses.
- On the live copy prompt, `O mode 1` (`balanced_mode1`) and `O mode 0` (`lossless_post_mode0`) both emitted `4/59/59` (`14.750 <= 15`, exact parity with the original lossless baseline); the tightened harness (`--self-test` `45/45`) also rejects no-op `O mode 1` transitions and verifies restored counters against the original lossless baseline. `eos_stop_parity` emitted an actual EOS stop token (`200008` at `done_n=7`, `len_tokens=7`) and passed (`0/0/0` bypass, exact parity with the `--mtp 0` reference).
- `B70_MUSE_PL_BYPASS=0` rollback disables bypass completely (`0/0/0`, effective disabled bound `0` under the tightened harness) at both `NODES=15` and `NODES=1` while preserving exact parity. Empty or malformed `bypass=` tokens are rejected rather than treated as rollback's omitted field.
