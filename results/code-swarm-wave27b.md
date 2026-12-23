# Wave-27B: Wide `Q8_0_P` `df2_lm_head` (**`1.878×` live CJK-widened, `SAME_ALL_ROWS=True`!**), `#634` Measured NO-GO & Wave-26K Guards (`37/37 OK`)

- **Base commit:** `604d32ee0a` (Wave-27A)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `c97f569d08bd8bb1dd05f2a58c9737785fc43d100e9b815c17c530cbef713644` (`218 MiB`, `828 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-27A (`96c3a768...`):** `images=62 (+0)`, **`kernels=5173 (+1 exact: WideQ8PK)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 17:23:51"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A Stage 1 — `#634` Fused-Router Selection Network: Measured `NO-GO` (Closed `not_planned`)
- Card `4` (`0000:a3:00.0`), `E=256`, shared-expert gate on, cold ABBA (`80` samples/cell/pass, median `µs/layer`). Gate was `>= 15 µs` or `>= 20%`. `qwen4_prefill_fusion_fast.hpp` untouched; logged in `notes/qwen4-prefill-do-not-repeat.md`.

| `TOPK` | `M` | Full router (`µs`) | No selection (`µs`) | Selection (`µs`) | Share |
|---:|---:|---:|---:|---:|---:|
| `6` | `384` | `25.4-25.7` | `24.4-24.8` | **`0.94-1.04`** | `3.6-4.1%` |
| `6` | `512` | `29.1-29.7` | `28.0-28.7` | **`1.04`** | `3.5-3.6%` |
| `6` | `1024` | `44.6-45.0` | `43.8-44.3` | **`0.73-0.83`** | `1.6-1.9%` |
| `6` | `1838` | `70.8-71.3` | `69.2-69.8` | **`1.46-1.67`** | `2.0-2.4%` |
| `6` | `2048` | `72.1-72.3` | `70.4-70.6` | **`1.67`** | `2.3%` |
| `8` | `384` | `25.6-25.8` | `24.3-24.4` | **`1.35-1.46`** | `5.3-5.6%` |
| `8` | `512` | `29.3-29.4` | `27.8` | **`1.46-1.56`** | `5.0-5.3%` |
| `8` | `1024` | `44.5-44.7` | `43.5-43.7` | **`0.94-1.04`** | `2.1-2.3%` |
| `8` | `1838` | `71.3` | `68.9-69.0` | **`2.29-2.40`** | `3.2-3.4%` |
| `8` | `2048` | `72.4-72.6` | `70.1-70.3` | **`2.29`** | `3.2%` |

GEMM + K-merge alone is `67–69 µs/layer` at `M=1838..2048` (softmax + shared-expert sigmoid ≈ `2 µs`).

---

## 2. Track A Stage 2 — Wide `Q8_0_P` `df2_lm_head` (`B70_QWEN4_DF2_WIDE_LMHEAD=1`, `WideQ8PK`)
- **Author:** Claude Opus 5.6 `high` (**38-for-38**, `9m08s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`2e086fe6`) — **`GO`** (`0` P0, `0` P1, `4` non-blocking P2 notes).
- **Files:** `arcane/src/models/qwen4_df2_wide.hpp` (`+102`), `arcane/src/models/qwen4_dflash2.hpp` (`+10/-5`). `qwen4_graph.hpp` untouched.
- **Design:** `WideQ8PK` (4 weight rows × 8 activation rows/thread, sharing weight rows across up to 32 rows; no SLM/atomics/barriers/extra VRAM; exact bit order of `Q8PBatchEsimdKernel<8>`; OFF for `Lossless`, `verify_mode_on()`, `M <= 8`, repacked heads, non-32-aligned slices). `grf=128 / spill=0 / priv=0 / scratch=0 / tb=False`; `bmg_g31` + `-DB70_XE_LPG` `-fsyntax-only` RC=0.
- **Card-4 cold ABBA (`µs/call`):** `compact 40,960` `M=14 527→219 (2.41×)`, `M=16 410→219 (1.87×)`, `M=32 845→436 (1.94×)`, `M=56 1451→760 (1.91×)`; `compact 81,920` `M=32 1752→950 (1.84×)`; `shortlist 98,304+320` `M=32 2283→1211 (1.89×)`; `full 248,320` `M=16 2814→1574 (1.79×)`, `M=32 5683→3185 (1.78×)`, `M=56 10098→5726 (1.76×)`. **`0` differing bits in `252` runs.**

### 2.1 Live Card-0 CJK Auto-Widened Proof (`widened_passes=96/96`, full `248,320` `Q8_0_P` `lm_head`, `B70_PROF=1`)
| Arm | `med_ms` | `agg_tps` | `wall` ms/step | `gpu_busy` | `df2_lm_head` ms (`launches`, `GB/s`) | `df2_draft` host ms |
|---|---:|---:|---:|---:|---:|---:|
| **`OFF` (`0`)** | `104.51` | `253.3` | `81.061` | `97.7%` | `7.051` (`6.6`, `153.3 GB/s`) | `10.055` |
| **`ON` (`1`)** | **`100.04`** (**`1.0447×`**) | **`264.3`** (**`+4.34%`**) | **`76.719`** (`-4.342 ms`) | **`99.0%`** | **`3.755`** (**`1.878×`**, **`2.0` lnch**, **`287.8 GB/s`**) | **`6.657`** (**`1.510×`**) |

- **`SAME_FIRST_ROW=True`, `SAME_ALL_ROWS=True`** (100% bit-identical across all 12 steps × 8 slots = `306` emitted tokens, `acc=3.30` identical).

### 2.2 Card-0 Default-Shortlist & `B70_MTP_SHORTLIST=0` Honesty Check (`level_zero:2`, `B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` parity (`--mode lossless --kv f16 --dflash DBlaze-FT --spec 7`):** **`5/5 EXACT=True`** (`q4g_flat`, `xeb_flat`, `xeb_wide_s8_df2`, `q4g_wide_s8_df2`, `xeb_wide_s8_df2_fullhead`).
- **Key architectural discovery:** On `Qwen4-35B-A3B-XeBit4`, `mtp_lm_head_short` (`lm_head_draft`) is **`GGML_XEBIT4`**, NOT `GGML_Q8_0_P` (`qwen4_graph.hpp:3726-3746`). Because `has_draft_lmh` keeps `use_mtp_shortlist = true` even when `B70_MTP_SHORTLIST=0` (`qwen4_graph.hpp:3380`), `WideQ8PK` stays dormant on non-widened English/code prompts (`18.7 -> 18.7` launches, `1.789 -> 1.790 ms` at `81,920` rows; `5.281 -> 5.293 ms` at `248,320` `lm_head_draft` rows) and engages when a request **auto-widens** onto `ranks[r].lm_head` (`GGML_Q8_0_P`, §2.1 above). Wave-27C targets both `GGML_XEBIT4` `lm_head_draft` and the `~4,016`-launch `wide_mtp` target verify (including applying `WideQ8PK` to target `lm_head`, `6.22 ms @ 86.9 GB/s`!).
- Redundant `slots=32` `6×1` HTTP run skipped honestly (`qwen4_graph.hpp` untouched; `slots=32` does not run DF2).

| Cell | `c` | `OFF → ON` med ms | `OFF → ON` p95 ms | `OFF → ON` tok/s | `acc` | `same0` | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_c1_bal_q8`** | `1` | `14.40` → **`14.26`** (`1.0098×`) | `19.01` → `15.17` | `408.4` → `419.5` (`1.0271×`) | `5.94` → `5.94` | `True` | `23.72 GiB` |
| **`xeb_c2_bal_q8`** | `2` | `24.06` → **`24.16`** (`0.9962×`) | `27.11` → `29.38` | `369.3` → `366.5` (`0.9923×`) | `4.47` → `4.47` | `True` | `23.72 GiB` |
| **`xeb_c4_bal_q8`** | `4` | `37.08` → **`37.20`** (`0.9968×`) | `45.41` → `45.22` | `332.5` → `328.5` (`0.9880×`) | `3.12` → `3.12` | `True` | `23.72 GiB` |
| **`xeb_c8_bal_q8`** | `8` | `71.50` → **`71.40`** (`1.0014×`) | `85.90` → `88.13` | `347.2` → `346.8` (`0.9989×`) | `3.12` → `3.12` | `True` | `23.72 GiB` |
| **`xeb_c4_bal_f16`** | `4` | `37.45` → **`37.36`** (`1.0023×`) | `45.28` → `45.27` | `352.3` → `353.0` (`1.0021×`) | `3.31` → `3.31` | `True` | `23.70 GiB` |
| **`xeb_c8_bal_f16`** | `8` | `71.91` → **`71.93`** (`0.9998×`) | `85.60` → `85.56` | `372.2` → `372.2` (`1.0001×`) | `3.31` → `3.31` | `True` | `23.70 GiB` |
| **`q4g_c8_bal_q8`** | `8` | `81.00` → **`80.89`** (`1.0014×`) | `85.59` → `85.59` | `411.5` → `411.3` (`0.9996×`) | `4.12` → `4.12` | `True` | `27.53 GiB` |
| **`xeb_c4_bal_q8_fullhead`** | `4` | `38.28` → **`38.28`** (`0.9999×`) | `49.48` → `47.44` | `318.1` → `319.5` (`1.0044×`) | `3.11` → `3.11` | `True` | `23.89 GiB` |
| **`xeb_c8_bal_q8_fullhead`** | `8` | `72.73` → **`72.64`** (`1.0013×`) | `90.42` → `90.27` | `336.5` → `336.6` (`1.0003×`) | `3.11` → `3.11` | `True` | `23.89 GiB` |

---

## 3. Track B — Wave-26K `qwen4_xb_prefill_fast.hpp` Selector Guards & PR Reviews
- **Author:** Kimi K3.2 Flash `high` + Carbon Pro Auditor B (`4c737560`, `GO-WITH-FIXES`: `0` P0, `4` P1, `8` minor P2s — all 4 P1s fixed and re-verified).
- **Files:** `arcane/tests/test_w26k_xb_selector_guards.py` (**`37/37 OK`**, `5.468s`; live AST bindings for `Core`/`ShexpGateUp`/`Quant`, `S.qsa_out_cond_ast`, `S.lgt_grid_asts`/`lgt_block_asts`, `static const bool on =`, `env_explicit`/`env_default`, `#else`/`#elif` preprocessor spans). Zero C++ edits by Track B.
- **Other checks:** `test_w26i_prefill_fusion_guards.py` **`37/37 OK`**, `lint-do-not-repeat.py` **OK**, `tools/check-doc-links.py` **`320` docs, `0` new broken**.
- **Read-only PR reviews (for Wave-27C):**
  - **PR `#629`** (`2fa91a48`, `+13/-0` `.github/workflows/repository-hygiene.yml`): clean & conflict-free; adds `test_w26i_prefill_fusion_guards.py` & `test_dsv41_mxfp4_mixed_stripe_cpu.cpp` to CI.
  - **PR `#617`** (`a4438582`, `4a8d98eb`, `+165/-1` `bench_code_swarm.py` + test): clean & conflict-free (`8/8 OK` offline against `main`); per-request/replica timing & prompt-SHA receipts.
  - Both PRs' `windows-engine-pipe` failure (`test_single_slot_stall_565.SingleSlotProgressTest.test_disconnected_http_waiter_skips_generation`) is inherited from `main`.

---

## 4. Next Wave (Wave-27C)
- **Track A (Opus 5.6 `high`, Card `4`, `qwen4_tu.o`):** Massive **`wide_mtp` (`c=2..8`, `M=16..64`) target-verify speedup** (`4,016` launches/step on `XEB`, `4,036` on `Q4G`): batch `hc_up`, `hc_down_inject`, `gdn_qkv_gate`, `gdn_out`, `qsa_qkv`, `shexp`, `moe_router`, target `lm_head` (`WideQ8PK` directly on `XEB` `6.22 ms @ 86.9 GB/s`!), and `GGML_XEBIT4` `lm_head_draft` (`B70_QWEN4_WIDE_VERIFY_FAST=1`, strictly OFF in `Lossless` and `M <= 8`).
- **Track B (Kimi K3.2 Flash `high`, pure Python/CI):** Cherry-pick/apply PRs `#629` (plus `test_w26k_xb_selector_guards.py`) and `#617`, and inspect PR `#621` / diagnose the inherited `windows-engine-pipe` `test_single_slot_stall_565` failure.
