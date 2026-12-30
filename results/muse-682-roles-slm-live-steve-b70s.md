# Muse #682 — Roles SLM V2 vs Wave-2Y SLM Qualification (1x Arc Pro B70)

- Overall OK: **`True`** · Status: **`complete`**
- Created (UTC): `2026-12-30T08:09:35.943648+00:00` · Updated: `2026-12-30T09:33:54.115926+00:00`
- Card: `0` · `TOTAL_NEW_GPU_FAULTS`: **`0`** (`faults_clean=True`, journal_ok=`True`)
- Binary: `$HOME/llm-optimizations/arcane/build/b70_engine` · Model: `$HOME/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf`
- Draft: `$HOME/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` · Gen: `64` · Spec (drafted): `15`
- Groups completed: `draft_q8_abba, nodraft_q8, fp16_ref, lossless_fp16_sanity, prof_attn` · Groups selected: `draft_q8_abba, nodraft_q8, fp16_ref, lossless_fp16_sanity, prof_attn`
- Campaign policy: fresh `--serve` process per arm-run, never re-baselined journal cursor, synchronous `R` barrier after `@@DONE` before reading stderr slices, leader-only cleanup (no `killpg`).
- **Merged provenance:** Part 1 (`draft_q8_abba, nodraft_q8`) + Part 2 (`fp16_ref, lossless_fp16_sanity, prof_attn`, stderr logs under `part2/`); `prompts_sha256_identical_across_parts=True`.
- **Post-fix verification (`M1_FAST` decoupled, `SLM_V2` opt-in `default=0`):** see [muse-682-roles-slm-postfix-steve-b70s.md](muse-682-roles-slm-postfix-steve-b70s.md).

## 1. `draft_q8_abba` — equivalent-work wall ms/step vs tok/s (UNINSTRUMENTED ABBA `[0,1,1,0]`)

`SLM_V2=0` = Wave-2Y SLM (`w2y`), `SLM_V2=1` = Roles SLM V2. Narrow uses nominal `M=16` (`--spec 15`, `WIDE_TREE=0`), wide uses nominal `M=32` (`WIDE_TREE=1`, `WIDE_ADAPT=0`). Δ columns are `v1` (Roles) relative to `v0` (W2Y); negative wall-ms delta = faster. `decode tok/s` counts decoded tokens (`output_tokens - 1`, excluding prefill token 0). Active splits are nominal (`M=16/32`); the final verification step shrinks rows near `max_new` (e.g. `P65536` wide baseline verified `148` rows across `6` steps vs `192` implied by fixed `M=32`). Where `bit parity = True` accompanies different `accept` / `tok/s` (e.g. `P32768` narrow `12/51` vs `13/50`; `P65536` wide `6/57` vs `7/56`), split-K rounding shifted draft acceptance by 1 step while target greedy IDs remained identical.

| P | Tree | ctx | spec | M | Active splits 0→1 | wall ms/step 0 | wall ms/step 1 | Δ wall ms/step | tok/s 0 | tok/s 1 | Δ tok/s | accept 0→1 | bit parity | Status |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 16384 | narrow | 32768 | 15 | 16 | 31→16 | 50.015 | 48.491 | -3.05% | 179.95 | 185.60 | 3.14% | 60.9%→58.9% | False | ok |
| 16384 | **wide** | 32768 | 15 | 32 | 15→8 | 53.547 | 53.466 | -0.15% | 130.73 | 130.93 | 0.15% | 21.7%→21.7% | True | ok |
| 32768 | narrow | 65536 | 15 | 16 | 31→16 | 49.508 | 49.618 | 0.22% | 106.04 | 97.67 | -7.90% | 30.4%→27.3% | True | ok |
| 32768 | **wide** | 65536 | 15 | 32 | 15→8 | 55.388 | 55.141 | -0.45% | 94.79 | 95.21 | 0.45% | 16.6%→16.6% | True | ok |
| 65536 | narrow | 131072 | 15 | 16 | 31→16 | 52.594 | 52.809 | 0.41% | 171.12 | 170.42 | -0.41% | 61.5%→60.9% | True | ok |
| 65536 | **wide** | 131072 | 15 | 32 | 15→8 | 56.430 | 57.559 | 2.00% | 186.07 | 156.36 | -15.97% | 40.1%→36.6% | True | ok |
| 131072 | narrow | 147456 | 15 | 16 | 31→16 | 56.314 | 57.047 | 1.30% | 159.82 | 157.76 | -1.28% | 60.9%→60.9% | True | ok |
| 131072 | **wide** | 147456 | 15 | 32 | 15→8 | 65.604 | 66.164 | 0.85% | 137.19 | 136.03 | -0.85% | 32.9%→32.9% | True | ok |

## 2. `nodraft_q8` — strict target-only M=1 3-arm controls (`M1_FAST` isolation)

All three arms use `--mode speed --kv q8_0 --mtp 0` with NO `--draft` and NO `--spec` (`spec=none`), and `B70_MUSE_HYBRID_KV=1`. Comparing `roles_m1_nom1fast` against `w2y_m1` isolates pure Roles M=1 (`M1_FAST=0` on both); comparing `roles_m1_fast` against `roles_m1_nom1fast` isolates `M1_FAST` (`EsimdGqa16M1S8Kernel`) on top of `SLM_V2=1`.

| P | ctx | Arm | SLM_V2 | M1_FAST | Kernel | Active splits (auto) | wall ms/step | tok/s | tok/step | Accept % | Repeatable | Δ wall vs w2y | Isolation reading |
|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| 16384 | 32768 | `w2y_m1` | 0 | 0 | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=1>` | 32 (32) | 40.772 | 24.53 | 1.000 | NA | True | 0.00% | baseline W2Y M=1 (`SLM_V2=0, M1_FAST=0`) |
| 16384 | 32768 | `roles_m1_nom1fast` | 1 | 0 | `EsimdGqa16SplitKQ8Roles` | 16 (32) | 40.699 | 24.57 | 1.000 | NA | True | -0.18% | pure Roles M=1 vs w2y (M1_FAST off) |
| 16384 | 32768 | `roles_m1_fast` | 1 | 1 | `EsimdGqa16M1S8Kernel` | 64 (64) | 40.702 | 24.57 | 1.000 | NA | True | -0.17% | combined Roles+M1_FAST vs w2y (incremental M1_FAST delta in Sec. 6) |
| 32768 | 65536 | `w2y_m1` | 0 | 0 | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=1>` | 32 (32) | 41.581 | 24.05 | 1.000 | NA | True | 0.00% | baseline W2Y M=1 (`SLM_V2=0, M1_FAST=0`) |
| 32768 | 65536 | `roles_m1_nom1fast` | 1 | 0 | `EsimdGqa16SplitKQ8Roles` | 16 (32) | 41.490 | 24.10 | 1.000 | NA | True | -0.22% | pure Roles M=1 vs w2y (M1_FAST off) |
| 32768 | 65536 | `roles_m1_fast` | 1 | 1 | `EsimdGqa16M1S8Kernel` | 64 (64) | 41.106 | 24.33 | 1.000 | NA | True | -1.14% | combined Roles+M1_FAST vs w2y (incremental M1_FAST delta in Sec. 6) |
| 65536 | 131072 | `w2y_m1` | 0 | 0 | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=1>` | 32 (32) | 43.121 | 23.19 | 1.000 | NA | True | 0.00% | baseline W2Y M=1 (`SLM_V2=0, M1_FAST=0`) |
| 65536 | 131072 | `roles_m1_nom1fast` | 1 | 0 | `EsimdGqa16SplitKQ8Roles` | 16 (32) | 43.152 | 23.17 | 1.000 | NA | True | 0.07% | pure Roles M=1 vs w2y (M1_FAST off) |
| 65536 | 131072 | `roles_m1_fast` | 1 | 1 | `EsimdGqa16M1S8Kernel` | 64 (64) | 41.890 | 23.87 | 1.000 | NA | True | -2.86% | combined Roles+M1_FAST vs w2y (incremental M1_FAST delta in Sec. 6) |
| 131072 | 147456 | `w2y_m1` | 0 | 0 | `EsimdGqa16SplitKQ8Slm<AHEAD=2,T_WG=1>` | 32 (32) | 46.165 | 21.66 | 1.000 | NA | True | 0.00% | baseline W2Y M=1 (`SLM_V2=0, M1_FAST=0`) |
| 131072 | 147456 | `roles_m1_nom1fast` | 1 | 0 | `EsimdGqa16SplitKQ8Roles` | 16 (32) | 46.255 | 21.62 | 1.000 | NA | True | 0.20% | pure Roles M=1 vs w2y (M1_FAST off) |
| 131072 | 147456 | `roles_m1_fast` | 1 | 1 | `EsimdGqa16M1S8Kernel` | 128 (128) | 42.897 | 23.31 | 1.000 | NA | True | -7.08% | combined Roles+M1_FAST vs w2y (incremental M1_FAST delta in Sec. 6) |

## 3. `fp16_ref` — FP16 KV reference (`--mode speed --kv f16`, no `B70_MUSE_HYBRID_KV`)

Exact token-ID equality between `SLM_V2=0` and `SLM_V2=1` is required for every non-`vram_limited` pair (Q8 SLM switches do not dispatch on FP16 KV). `vram_limited` is reported cleanly when a draft/FP16 layout refuses VRAM at `NEW_FAULTS=0`.

| Cell | P | Draft | Tree | ctx | wall ms/step 0 | wall ms/step 1 | Δ wall % | Exact token match | Status |
|---|---:|---|---|---:|---:|---:|---:|---|---|
| `fp16_ref_draft_P16384_narrow` | 16384 | True | narrow | 32768 | 48.422 | 48.428 | 0.01% | True | ok |
| `fp16_ref_draft_P16384_wide` | 16384 | True | wide | 32768 | 53.256 | 53.247 | -0.02% | True | ok |
| `fp16_ref_nodraft_P16384` | 16384 | False | no-draft | 32768 | 40.378 | 40.347 | -0.08% | True | ok |
| `fp16_ref_draft_P32768_narrow` | 32768 | True | narrow | 65536 | 49.723 | 49.705 | -0.03% | True | ok |
| `fp16_ref_draft_P32768_wide` | 32768 | True | wide | 65536 | 55.857 | 55.789 | -0.12% | True | ok |
| `fp16_ref_nodraft_P32768` | 32768 | False | no-draft | 65536 | 40.835 | 40.831 | -0.01% | True | ok |
| `fp16_ref_draft_P65536_narrow` | 65536 | True | narrow | 131072 | 52.616 | 52.694 | 0.15% | True | ok |
| `fp16_ref_nodraft_P65536` | 65536 | False | no-draft | 131072 | 41.902 | 41.867 | -0.08% | True | ok |
| `fp16_ref_draft_P131072_narrow` | 131072 | True | narrow | 147456 | 57.731 | 57.736 | 0.01% | True | ok |
| `fp16_ref_nodraft_P131072` | 131072 | False | no-draft | 147456 | 44.162 | 44.185 | 0.05% | True | ok |

## 4. `lossless_fp16_sanity` — `--mode lossless --kv f16 --mtp 0` at P=16384

| SLM_V2 | Output tokens | Steps | wall ms/step | tokens_sha256 |
|---:|---:|---:|---:|---|
| 0 | 64 | 63 | 43.383 | `adb5299cc42733c3de3ee933097d809679e90a6fd6cb3e6a2947d33b15c1f811` |
| 1 | 64 | 63 | 43.386 | `adb5299cc42733c3de3ee933097d809679e90a6fd6cb3e6a2947d33b15c1f811` |

- Exact 100% token-ID match: **`True`** · group pass: **`True`**

## 5. `prof_attn` — INSTRUMENTED spot check (`B70_PROF=1`, Speed Hybrid Q8-KV drafted)

**DIAGNOSTICS ONLY — instrumented with `B70_PROF=1`.** `dec_attn` is the `[B70_PROF:muse_decode]` `attention` bucket (GPU event/sync-pair ms/step), `prof wall ms/step` is the profiler's internal `wall` per step, and `wire wall ms/step` (`decode_ms / steps`) is also measured under `B70_PROF=1`. NONE of these numbers are comparable to uninstrumented ABBA timings.

| P | Tree | SLM_V2 | Active splits | dec_attn (`attention`) ms/step (instr.) | Prof decode wall ms/step (instr.) | Wire wall ms/step (B70_PROF=1) | Steps | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 32768 | wide | 0 | 15 | 5.569 | 56.032 | 59.982 | 12 | ok |
| 32768 | wide | 1 | 8 | 5.473 | 55.692 | 59.628 | 12 | ok |
| 131072 | narrow | 0 | 31 | 10.112 | 57.271 | 61.239 | 7 | ok |
| 131072 | narrow | 1 | 16 | 10.664 | 57.698 | 61.674 | 7 | ok |

## 6. Objective `decision_summary`

- **Equivalent-work rule:** Compare equivalent work: decode wall ms/step = decode_ms / steps alongside decode tok/s (and mean_tokens_per_step) at matched prompt length P, tree mode (narrow M=16 vs wide M=32), KV layout and --spec. ABBA numbers below are UNINSTRUMENTED (B70_PROF=0); prof_attn rows are B70_PROF=1 instrumented diagnostics and excluded from speed claims.
- **Engine defaults:** Harness never changes engine defaults. Lossy defaults remain owner-decision-only; this receipt only reports measurements and exact-parity gates for issue #682 review.
- **`fp16_ref` exact parity all satisfied (or `vram_limited`):** `True`
- **`lossless_fp16_sanity` pass:** `True`
- **vram_limited cells:** `none`

### `draft_q8_abba` equivalent-work deltas (`SLM_V2=1` vs `0`)

| P | Tree | spec | Splits 0→1 | wall ms/step 0→1 | Δ wall ms/step | Δ decode tok/s | Bit identical |
|---:|---|---:|---|---|---:|---:|---|
| 16384 | narrow | 15 | 31→16 | 50.015→48.491 | -3.05% | 3.14% | False |
| 16384 | wide | 15 | 15→8 | 53.547→53.466 | -0.15% | 0.15% | True |
| 32768 | narrow | 15 | 31→16 | 49.508→49.618 | 0.22% | -7.90% | True |
| 32768 | wide | 15 | 15→8 | 55.388→55.141 | -0.45% | 0.45% | True |
| 65536 | narrow | 15 | 31→16 | 52.594→52.809 | 0.41% | -0.41% | True |
| 65536 | wide | 15 | 15→8 | 56.430→57.559 | 2.00% | -15.97% | True |
| 131072 | narrow | 15 | 31→16 | 56.314→57.047 | 1.30% | -1.28% | True |
| 131072 | wide | 15 | 15→8 | 65.604→66.164 | 0.85% | -0.85% | True |

### `nodraft_q8` `M1_FAST` isolation deltas (wall ms/step %, negative = faster)

| P | Pure Roles vs W2Y (`M1_FAST=0`) | M1_FAST on Roles (`roles_m1_fast` vs `roles_nom1fast`) | Combined Roles+M1_FAST vs W2Y |
|---:|---:|---:|---:|
| 16384 | -0.18% | 0.01% | -0.17% |
| 32768 | -0.22% | -0.93% | -1.14% |
| 65536 | 0.07% | -2.92% | -2.86% |
| 131072 | 0.20% | -7.26% | -7.08% |
