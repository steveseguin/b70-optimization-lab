# Wave-26D Report — Qwen4 `UD-Q4_K_XL` 32-Row-Tile Grouped MoE Prefill (**`P2048` Bal `1.312×` / `4,006.1 tok/s`**, **`WC512` Bal `1.412×` / `4,364.5 tok/s`**, **`moe_gate_up 3.016×`**, **`moe_down 3.787×`**, **`4×1` HTTP `indep` PF `+28.3%` / out `1,072.0 tok/s`**, **`shared: 1,556.8 tok/s`**), RED CI TU Coupling Fix (`0` Violations) & Same-Build `#566`/`#564` Qualifications (`TOTAL_NEW_GPU_FAULTS=0`)

- **Date:** 2026-12-22
- **Base Commit:** `cd471ebe9d` (Wave-26C)
- **Tracked Source, Tool & Test Files (6 files, strict 1-TU `qwen4_tu.o` rebuild: `7/8` TUs reused!):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_wide_fast.hpp` (`+329`), `arcane/src/models/qwen4_graph.hpp` (`+34/-1`)
  - Track B (host Python only): `tools/analyze_arcane_tu_coupling.py`, `tools/test_analyze_arcane_tu_coupling.py`, `arcane/benchmarks/qualify_wide_tasks.py` (new), `arcane/benchmarks/test_qualify_wide_tasks.py` (new)
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `6f1e5a5575bfa600c57b3424ce0f96ed57f8749041fbb7a459f302d33149617f` (`213 MiB`, `W26D_BUILD_SEC=559` [`9m19s`], **`7/8` TUs reused**)
  - `.ze_info`: **`images=61 kernels=5063 (+5 vs W26C 5058) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) new_or_changed=[]`**
  - `LPG_SYNTAX_OK`: `intel_gpu_lnl_m -DB70_XE_LPG` `-fsyntax-only` `rc=0`
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`8ae2ec15`): `0 P0`, `NEEDS_FIX` noting `[P1]` FP16 clamped `down` slot buffer (`edge` stress `rc=1`, `0` non-finite; live 2K prefill & `#566` real-task qualification verified below) + `[P2]` #5 launcher guards/comment (applied before build: `m_tile`/`max_tiles`/type checks, `d_exp_ids`/`d_exp_wts` non-null/4B alignment, comment update).
  - Track B (`133f904e`): B1 **`CLEAN`**; B2 `0 P0 / 1 P1 / P2` hardening — applied `[P1]` (`--order random` `"AABB"` handling) + `[P2]`s (`ast.keyword`/`RecursionError`, log-space `mcnemar`, `with lock:`, `replica.scheduler` None guard, per-region `resident_gib()`, `ProcessLookupError` in `stop()`, `inherited_engine_env`, `fresh_q8_worker_cold` wording, `"ABBA/BAAB"` label).
- **Hygiene & Safety:**
  - `tools/analyze_arcane_tu_coupling.py --check`: **`Boundary violations (0)`**, `0` unresolved includes
  - `tools/test_analyze_arcane_tu_coupling.py`: **`21/21 OK`**
  - `arcane/tests/test_tu_decoupling.py`: **`2/2 OK`**
  - `arcane/benchmarks/test_qualify_wide_tasks.py`: **`16/16 OK`**
  - `lint-do-not-repeat.py`: OK
  - ASan/UBSan `test_pack_abi_cpu.cpp`: `PACK_ABI_CPU_PASS bytes=256 checks=134`
  - `arcane/tests/test_vit_fast_fp16.py`: PASS (`16` env cases + live `O mode 0->1->2->0`)
  - **Kernel Fault Audit (`journalctl -k --since "2026-12-22 14:15:49"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Qwen4 `UD-Q4_K_XL` 32-Row-Tile FP16 Grouped K-Quant MoE Prefill (`Claude Opus 5.6 high`, **15-for-15**, Card `4` `0000:a3:00.0`)

Toggle: **`B70_QWEN4_PREFILL_FAST=1`** (default ON for Balanced/Speed when `routes = M * top_k >= 3584` [`M >= 448` at top-8, `M >= 598` at top-6]; strictly OFF in `--mode lossless`, verify mode, `XeBit4`, `tp > 1`, and `B70_XE_LPG`). Decodes each `Q4_K`/`Q5_K`/`Q6_K` expert tile once per 32 rows into one FP16 plane with SLM-staged activations (`kPfSlm = 32 KiB`, `25/25` `.ze_info` `GRF=128`, `0 B` spill/priv/scratch/tb).

### 1.1 Card-4 Isolated Cold-DRAM ABBA (NEO 26.44 / System L0)
- `L2 (Q4_K/Q5_K)`: `M=448 top-8` **`1.48× / 1.49×`**, `M=512` **`1.61× / 1.61×`**, `M=1024` **`2.60× / 2.65×`**, `M=2048` **`3.57× / 3.64×`**; `M=598 top-6` **`1.47× / 1.53×`**.
- `L24 (Q5_K/Q6_K)`: `M=448 top-8` **`1.22× / 1.29×`**, `M=512` **`1.36× / 1.43×`**, `M=1024` **`2.19× / 2.34×`**, `M=2048` **`2.91× / 3.12×`**; `M=598 top-6` **`1.22× / 1.29×`**.
- **Cleanly dropped dense kernels (`< 1.15×` or negligible share):** `gdn_qkv` `1.02–1.08×`, `gdn_out` `1.04–1.14×`, `qsa_qkv` `0.99–1.07×`, `qsa_out` `1.03–1.05×`, `shexp_gate_up` `0.59–0.86×`, `shexp_down` `1.26–1.48×` (~0.2% of prefill).

### 1.2 Live Card-0 Parity, `PROF=0` ABBA & `B70_PROF:prefill` (NEO 26.44)
- **Parity (`4/4 EXACT=True`):** `q4g_spec0_ll`, `q4g_df2_ll`, `q4g_p2048_ll` (`PF=0 == PF=1`), `xebit4_df2_ll`. Coherence `coh_q4g_p2048_bal`: `bad=False`, clean code continuation.
- **`P2048` (3,885 tok) `PROF=0` ABBA:**
  - Balanced (`q8_0`): `W26C 1,274.0 ms (3,049.5)` | `PF0 1,272.4 ms (3,053.2)` → **`PF1 969.8 ms (4,006.1 tok/s, 1.312× vs PF0 / 1.314× vs W26C!)`**
  - Speed (`q8_0`): `W26C 1,172.9 ms (3,312.4)` | `PF0 1,168.4 ms (3,325.1)` → **`PF1 944.9 ms (4,111.4 tok/s, 1.236× vs PF0 / 1.241× vs W26C!)`**
- **`WC512` Serve (2,048 tok, 4×512) `PROF=0` ABBA:**
  - Balanced (`q8_0`): `W26C 677.4 ms (3,023.1)` | `PF0 662.4 ms (3,091.8)` → **`PF1 469.2 ms (4,364.5 tok/s, 1.412× vs PF0 / 1.444× vs W26C!)`**
  - Speed (`q8_0`): `W26C 582.8 ms` | `PF0 575.2 ms` | `PF1 577.4 ms` (`0.996×` — expected because `512 × 6 = 3,072 < 3,584` route threshold).
- **`B70_PROF:prefill` (`Q4G P2048` Balanced, `PF0 → PF1`):**
  - `wall`: **`636.662 → 484.224 ms/step` (`-152.44 ms/step`, `1.315×`, `2,970 → 2,850` lnch)**
  - `moe_gate_up`: **`117.211 → 38.857 ms/step` (`3.016×`, `112.2 → 338.5 GB/s`, `120 → 80` lnch)**
  - `moe_down`: **`99.695 → 26.326 ms/step` (`3.787×`, `82.6 → 312.9 GB/s`, `160 → 80` lnch)**
  - **Next giant Wave-26E prefill cliff exposed:** **`qsa_attn` is now `189.512 ms/step` (`39.14%` of total prefill!)**
- **Wide decode non-regression (`W26C → W26D PF1`, 512-tok `WC` seed → 12 `W` steps):**
  - `q4g_s32_bal_q8`: `22.84 → 22.71 ms` (`1,401.1 → 1,409.1 tok/s`, `EXACT_ROWS=False` expected: `512×8=4,096` `WC` used `PF1`)
  - `q4g_s16_bal_q8`: `17.12 → 16.94 ms` (`934.6 → 944.5 tok/s`, `EXACT_ROWS=False` expected)
  - `q4g_s32_spd_q8`: `21.58 → 21.55 ms` (`EXACT_ROWS=True`)
  - `q4g_s32_ll_f16`: `48.01 → 48.04 ms` (`EXACT_ROWS=True`)
  - `xeb_s32_bal_q8`: `20.89 → 20.84 ms` (`EXACT_ROWS=True`)

### 1.3 Live `4×1` HTTP Showcase (`Qwen4 UD-Q4_K_XL`, `0;1;2;3`, `slots=32`, `ctx=8192`, `balanced`, `kv=q8_0`, `C=64`, `B70_HOST_CACHE_MB=256`, `err=0`, `faults=0`, Peak VRAM **`26.493 GiB/card`**)
| Workload | C | N | W26C Out / PF | **W26D Out / Steady / PF / ITL p50/p95** | Gain vs W26C | Hit % | Tasks/min |
|---|---:|---:|---|---|---:|---:|---:|
| **`shared_prefix`** (`2043`) | 64 | 64/64 | `1,515.7` / `26,996.2` | **`1,556.8` / `1,627.2` / `28,195.5` / `23.4 / 29.4 ms`** | **`+2.7%` out / `+4.4%` PF** | `72.8%` | **`364.9`** |
| **`independent`** (`1933`) | 64 | 64/64 | `1,019.4` / `12,630.9` | **`1,072.0` / `1,510.1` / `16,210.2` / `24.2 / 31.3 ms`** | **`+5.2%` out / `+28.3%` PF!** | `0.0%` | **`255.1`** |

---

## 2. Track B — RED CI TU Coupling Fix & Same-Build `#566` / `#564` Qualifications (`Codex Astra 6.3 high` + Carbon Pro `133f904e`)

### 2.1 B1 — RED Linux CI TU Coupling Gate Fixed
- Modeled `PACK_INCLUDE_DIRS = (*INCLUDE_DIRS, "src")` strictly for `pack_abi.hpp` / `pack_adapter.hpp` / `pack_registry.hpp` matching `arcane/scripts/build.sh:167`, classified `pack_abi.hpp`/`pack_adapter.hpp` as intentional shared dynamic-pack interfaces, preserved all 5 known couplings & cross-model failure detection, and fixed `shlex.split` manifest parsing in `tools/test_analyze_arcane_tu_coupling.py` (`0` violations, `21/21` OK, `2/2` TU decoupling OK).

### 2.2 B2 — Same-Build `#566` (`Qwen4 UD-Q4_K_XL`, Card `0`, `512` Paired Tasks) — Receipt: [`qualify-wave26d-566.md`](qualify-wave26d-566.md)
- **`B70_QWEN4_WIDE_FAST=0` vs `=1`:** **`27/64` vs `27/64` (`a_only=0, b_only=0, McNemar p=1.0`) in ALL 4 cells (`s16`/`s32 × 512/2048`)**; `s32 ~2048` ITL p50 `72.04 → 62.03 ms`, SLO goodput **`25.92 → 33.22` correct/min (`+28.2%`)**.
- **`B70_QWEN4_PREFILL_FAST=0` vs `=1`:** **`McNemar p=1.0` in ALL 4 cells** (`s16 ~512 27→28`, `s16 ~2048 27→27`, `s32 ~512 27→28`, `s32 ~2048 27→27`, `code 16/16` across all 8 cells). TTFT p50 **`-20.7%` to `-24.6%`**; `s16 ~512` SLO **`83.10 → 99.95` (`+20.3%`)**, `s16 ~2048` out `51.63 → 66.85` (`+29.5%`), `s32 ~512` SLO **`97.05 → 115.88` (`+19.4%`)**, `s32 ~2048` out **`54.52 → 73.29` (`+34.4%`)**.
- **Shared baseline observations (identical on A and B):** `s16` ragged `[15, 16, 1]` = `0` diffs across all 16 runs; `s32` `[31, 32, 1]` = `1–2` Balanced diffs on both A and B; `continuation_ok=False` fired `2/16` on A and `1/16` on B; `json 0/16` due to markdown fences.

### 2.3 B2 — Same-Build `#564` (`Inkling-2-Mini`, `Q8_0` vs Opt-In `B70_INK_WIDE_KV_Q4=1`, `256` Paired Tasks) — Receipts: [`qualify-wave26d-564-1x.md`](qualify-wave26d-564-1x.md), [`qualify-wave26d-564-4x1.md`](qualify-wave26d-564-4x1.md)
- **Default stays `B70_INK_WIDE_KV_Q4=0`.** Every arm verified requested→effective KV (`q8_0 → q8_0` vs `q8_0 → q4`).
- **`retrieval`: `64/64` (`100%`) on `Q8_0` AND `64/64` (`100%`) on `Q4`.** Every cell saves **`-3.01 GiB/card` VRAM (`25.12 → 22.12 GiB`)**:
  - `1× s32 ~2048`: `27/64` vs `26/64` (`p=1.0`), ITL p95 `65.90 → 56.71 ms`.
  - `1× s32 ~4096`: `23/64` vs `27/64` (`a_only=0, b_only=4, p=0.125`), ITL p95 `77.27 → 66.17 ms`.
  - `4×1 C=64 indep 2048`: `26/64` vs `28/64` (`p=0.6875`), SLO **`57.01 → 62.62` (`+9.8%`)**, out **`362.36 → 373.36 tok/s`**.
  - `4×1 C=64 shared 2048`: `23/64` vs `23/64` (`p=1.0`), SLO **`58.40 → 63.84` (`+9.3%`)**, out **`462.93 → 503.95 tok/s` (`+8.9%`)**.
- **All `40/40` replica prefix checks passed** (`continuation_ok=True`, `mode_change_rejected=True`); `ring_replay 0/6` on both `Q8_0` and `Q4`.
