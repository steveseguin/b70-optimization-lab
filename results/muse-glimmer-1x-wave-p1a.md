# Wave-P1A Receipt — Muse Multi-Slot Phase B (`M=4` Threshold Alignment, Full 32-Split Lossless Split-K Workspace, Multi-Slot Dead-Scratch Fast Paths)

- Date: `2026-12-29` (UTC) · Host: `steve-b70s` Card `0` (`0000:43:00.0`, `ZE_AFFINITY_MASK=0`, `B70_PROF=0` on every arm, fresh process per arm) · KV: full `f16` (`16-bit`) cache untouched.
- **Verdict: `functional_verification: PASS`**, with honest **`raw_harness_overall_ok: false`** (`overall_ok: false`, `status: "FAIL"`, elapsed `1321.985 s`, `2026-12-29T10:39:14Z → 11:01:16Z`). The only failing harness section is `t1_cliff`'s DF2 completeness gate because its synthetic prompt hit Muse EOS token `200001` at token 3; the follow-up real-prompt 96-token Lossless DF2 check passed **`DF2_96_LOSSLESS_PARITY=EXACT_PASS`**.
- models: opus=impl(muse+server+planner) kimi=tests+bench+receipts astra=audit-xhigh(4-pass) carbon=scout+audit(3-pass)
- playbook: updated(playbook/PATTERNS.md)
- Machine-readable receipt: [`results/muse-glimmer-1x-wave-p1a.json`](muse-glimmer-1x-wave-p1a.json). Raw live receipt: `/tmp/wave_p1a/live/wave_p1a_abba_receipt.{json,md}` (SHA-256 `f321bc48c9be06abefbb86a0fd57efbc26948faa2a82ebd34b6a77ec776bc0a4`).

## 1. Binary, `.ze_info` & Protected Scope

- Dual-installed `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` verified on disk at SHA-256 **`9d3df4a13267072295ba3b3355507d10e024a5370963fb38db78936a1dc5fd9d`**. Wave-P0 baseline backup `/tmp/wave_p1a/backup/b70_engine_wave_p0` (`bcadac9506cf31522fe2f0638af5ef947a0cf19c4d237be6c3b968dd9ca87fbe`).
- `.ze_info --baseline` vs Wave-P0 (`/tmp/wave_p1a/zeinfo_p1a.log`): **`images=71 (+0), kernels=6421 (+0), spills=19 (+0), private=17 (+0), thread_buffer=42 (+0), new_or_changed=[]`**.
- Protected paths: **zero edits** to `deepseek41_*.hpp` (all 33 tracked files), `arcane/include/**` (all 145 files), or `mla_moe_tu.o` source.

## 2. Track 1 (`t1_cliff`): `M=4` `KQ`/`Q8_0_P` Threshold Alignment + Honest DF2 EOS Explanation

Mechanism: lowering `KQ_MIN_M` / `Q8P_MIN_M` default `5 → 4` puts `S=4` Balanced decode (`M=4` rows) onto INT8 DPAS instead of dropping off the `M=4` bucket. ABBA (`KQ/Q8P min_M 5` vs `4`, `UD-Q5_K_XL`, Balanced, `f16` KV, VRAM unchanged in every cell):

| `S` | Mean A (`min_M=5`) tok/s | Mean B (`min_M=4`) tok/s | B/A ratio | Δ | VRAM A→B (GiB) |
|---:|---:|---:|---:|---:|---|
| 1 | 25.10 | 25.105 | `1.0002×` | `+0.02%` (unchanged) | `21.22 → 21.22` |
| 2 | 48.20 | 48.215 | `1.0003×` | `+0.03%` (unchanged) | `21.22 → 21.22` |
| 3 | 69.32 | 69.31 | `0.9999×` | `-0.01%` (unchanged) | `21.63 → 21.63` |
| **4** | **84.225** | **95.99** | **`1.1397×`** | **`+13.97%`** | `22.03 → 22.03` |

The `S=4 / S=3` throughput scaling cliff (`cliff_ratio_s4_over_s3`) moved from **`A_KQ_baseline = 1.2150`** (cliff at `S=4`) to **`B_candidate = 1.3849`** (smooth scaling above `4/3 = 1.333` linear), while `S=1..3` stayed within noise (`±0.03%`).

**Why `t1_cliff` reported `FAIL` in the raw receipt (harness prompt artifact, not a numeric or engine defect):** its DF2 sub-gate requested `gen=96` on a synthetic prompt (`prompt_seed=20261229`) that emitted Muse EOS token **`200001`** at token 3 — `TOKENS 137997,26,200001` **identically across all 5 arms** (plain Lossless reference, Lossless `spec=3`/`spec=7`, Balanced `spec=3`/`spec=7`; logs in `/tmp/wave_p1a/live/logs/t1_*`). With `n_tokens=3` vs `want 96`, the harness correctly marked the DF2 reference incomplete and failed the section.

**Follow-up real-prompt 96-token DF2 check (`/tmp/wave_p1a/live/df2_96/`, 47-token prompt, `ctx=8192`, `kv=f16`):** **`DF2_96_LOSSLESS_PARITY=EXACT_PASS`**. Lossless arms produced **exact `96/96` identical token IDs** vs `plain_ll`:

| Arm | Mode | `spec` | Decode tok/s | Token parity | VRAM (GiB) |
|---|---|---:|---:|---|---:|
| `plain_ll` | `lossless` | 0 | `24.69` | `96/96` reference | `20.81` |
| `df2_ll_s3` | `lossless` | 3 | `50.01` | **`96/96` exact == `plain_ll`** | `22.63` |
| `df2_ll_s7` | `lossless` | 7 | `34.35` | **`96/96` exact == `plain_ll`** | `22.63` |
| `df2_bal_s3` | `balanced` | 3 | `65.07` | Speed arm (Balanced arithmetic) | `22.63` |
| `df2_bal_s7` | `balanced` | 7 | `74.30` | Speed arm (Balanced arithmetic) | `22.63` |

## 3. Track 2 (`t2_gsq_wide`): Lifted `slots_ == 1` Dead-Scratch Fast Paths — `PASS`

Lifting `slots_ == 1` gates on `iq_strip_project`, `iq_m16_project`, and `fp4_pf_slab_` guarded by RAII `SlotView` + `invalidate_iq_strip_act()` (`WIDE_FAST_PATHS=1` vs `=0`, `GSQ-RCO-IQ3_XXS`):

| KV config | `S` | WC chunked prefill A→B tok/s (ratio) | WN decode A→B tok/s (ratio / Δ) | Serve VRAM A→B (GiB) |
|---|---:|---|---|---|
| `f16` `ctx=8192` | 4 | `676.60 → 1662.96` (`2.4578×`) | `133.06 → 140.42` (`1.0553×`, `+5.53%`) | `13.51 → 13.51` (`0 B`) |
| `f16` `ctx=8192` | 8 | `680.46 → 1699.82` (`2.4981×`) | `252.27 → 268.07` (`1.0626×`, `+6.26%`) | `15.14 → 15.14` (`0 B`) |
| `f16` `ctx=8192` | 16 | `682.37 → 1716.47` (`2.5155×`) | `412.62 → 448.32` (`1.0865×`, `+8.65%`) | `18.39 → 18.39` (`0 B`) |
| `hyb_fp4` `ctx=16384` | 4 | `675.52 → 1648.83` (`2.4408×`) | `133.73 → 141.32` (`1.0567×`, `+5.67%`) | `13.33 → 13.33` (`0 B`) |
| `hyb_fp4` `ctx=16384` | 8 | `679.93 → 1686.06` (`2.4798×`) | `254.73 → 271.72` (`1.0667×`, `+6.67%`) | `14.78 → 14.78` (`0 B`) |
| `hyb_fp4` `ctx=16384` | 16 | `681.94 → 1712.20` (`2.5108×`) | `421.87 → 460.43` (`1.0914×`, `+9.14%`) | `17.68 → 17.68` (`0 B`) |

Aggregate: **`2.44×–2.52×` chunked prefill** and **`+5.5%–9.1%` decode** at **`0 B` extra VRAM**. Dispatch counters confirmed activation (`iq_strip` `0 → 2464`, `iq_m16` `0 → 6976` in `f16 S=4` B arms vs `0` in A arms; Balanced/Speed only, Lossless stays excluded).

## 4. Track 3 (`t3_q4_vram`) — `PASS` and Track 4 (`t4_lossless`) — `PASS`

- **Track 3 (`UD-Q4_K_XL`, `hyb_fp4` KV, `ctx=16384`, `<32 GiB` budget):** `S=8` **`16.86 GiB`** (`269.8 tok/s` aggregate decode), `S=16` **`19.75 GiB`** (`509.83 tok/s`) — both comfortably within 32 GiB.
- **Track 4 (Lossless `UD-Q5_K_XL`, `f16` KV, wide split-K across `B=1..16`):** With `WideSlotTable` (`sizeof == 344 B`, branchless ternary `pick()` and prefix-sum `row_of_split()` keeping `priv=0, ptmb=False`) and conditional `kWideScratchFloats` reservation **only when `slots_ == 16`** (`+128 KiB` = `131,072 B` device-local split-K workspace; **`0 B` extra VRAM for `S <= 15`**), every `B=1..16` row keeps its full up to `32` splits (`16 × 32 = 512` total partitions for 32 heads):
  - `B8` (`P=256`): `200/200` exact, `first_diff=null`, VRAM `23.66 GiB` (parity-only coverage).
  - `B15` (`P=256`): `375/375` exact, `first_diff=null`, VRAM `26.50 GiB` (parity-only coverage).
  - `B16` (`P=256`): `400/400` exact, `first_diff=null`, VRAM `26.91 GiB` (parity-only coverage).
  - `B16_long` (`P=2112`): **full `32`-split = `512` total splits exercised**, `400/400` exact, `first_diff=null`, VRAM `26.91 GiB`.
  - Evidence boundary: this is **engine token-ID parity vs a single-sequence greedy reference** (exact greedy output match), not a direct FP32 intermediate `0-ULP` tensor proof.

## 5. CPU / Syntax / Gate / Self-Tests, Audits & Live Safety

- **Tests & gates:** `test_muse_multislot_cpu` **`3,339,564/0`**; `test_muse_2ao_fp4_wiring_cpu` **PASS**; `icpx -fsyntax-only` **Xe2 & `-DB70_XE_LPG` PASS**; `cli/test_b70.py` **`168/168 OK (skipped=12)`** + `PLANNER_CONFLICT_CHECK=PASS` + `PLANNER_P2_8_CHECK=PASS`; `env-check --strict-allowlist` **`ok: true (89/65/12/0/0)`**; `bench_muse_p1a_abba.py --self-test` **`223 checks OK`**.
- **Carbon Pro audits (3-pass):** `3e72820e` `P0=0 P1=1 P2=4 FAIL` → `3cfb9f80` `P0=0 P1=0 P2=4 PASS` → `d10828ba` `P0=0 P1=0 P2=3 PASS`.
- **Codex Astra 6.3 `xhigh` audits (4-pass):** `task-22189` `P0=0 P1=8 P2=5 FAIL` → `task-22331` `P0=0 P1=4 P2=8 FAIL` → `task-22421` `P0=0 P1=2 P2=3 FAIL` → `task-22501` `P0=0 P1=0 P2=2 FAIL`. **Both residual P2s from `task-22501` were fixed and verified** (`BOTH_FINAL_P2_REPROS=PASS` plus `223 checks` self-test OK), giving `P0=0 P1=0` with all known P2s closed.
- **Live GPU health & teardown:** **`TOTAL_NEW_GPU_FAULTS=0`** (`journal=0, stderr=0, stdout=0`, `journal_checked=True`, `journal_error=null`), `unreaped_processes=False` (`unreaped_count=0`), `teardown_issues=0`. No model server left running.

## 6. Next Step

Muse Multi-Slot Phase B is functionally verified on Card 0 (`S=16` full `32`-split Lossless parity, `S=4` Balanced cliff removed, multi-slot dead-scratch prefill/decode fast paths on at `0 B` VRAM). Next campaign work: fold the verified CLI/planner multi-slot surface into the Arcane Multi-Model Studio / Swarm Phase 1 serving lanes, keeping Lossless full 16-bit KV contracts and fresh-process ABBA + real-prompt (non-EOS-truncating) DF2 prompts for gates.
