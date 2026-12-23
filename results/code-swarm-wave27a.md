# Wave-27A: Wide Qwen4 DFlash-2 `Q4_0_P` Trunk DPAS (`Fixes #632`, **`df2_trunk` `1.733×` XEB / `1.791×` Q4G, `8/8` ABBA wins!**) & Track B Hygiene

- **Base commit:** `595b463776` (Wave-26Z)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `96c3a768bf0c420e3498dfcd7aab57d226214888d9a4e2ce22a73144593d392b` (`218 MiB`, `831 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26Z (`7452fd3c...`):** `images=62 (+0)`, **`kernels=5172 (+6 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 16:36:15"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Wide Qwen4 DFlash-2 `Q4_0_P` Trunk DPAS (`B70_QWEN4_DF2_WIDE_DPAS=1`, `Fixes #632`)
- **Author:** Claude Opus 5.6 `high` (**37-for-37**, `7m27s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`8bdf770e`) — **`GO`** (`0` P0, `0` P1, `4` minor P2 notes).
- **Files:** `arcane/src/models/qwen4_df2_wide.hpp` (new), `arcane/src/models/qwen4_dflash2.hpp`, `arcane/src/models/qwen4_graph.hpp` (`+14/-8` existing lines). **`0` extra permanent VRAM**, `M <= 8` / `c=1` untouched, strictly excluded from `Lossless` and `verify_mode_on()`, deterministic ascending non-atomic sum order (no atomic split-K), `6/6` new kernels `grf=128 / spill=0 / priv=0 / tb=0`, B70 + LNL `-fsyntax-only` RC=0.
- **Card-4 cold ABBA (`µs/layer`):** `gate/up+SiLU` `M=16 83.0→32.9 (2.52×)`, `M=32 158.6→50.8 (3.12×)`, `M=64 313.5→96.7 (3.24×)`; `down` `M=16 44.0→17.3 (2.55×)`, `M=32 89.4→22.4 (3.99×)`, `M=64 175.3→42.0 (4.17×)`; `q/o` `M=16 17.3→7.3 (2.36×)`, `M=32 32.4→9.1 (3.57×)`, `M=64 66.9→16.7 (4.01×)`. `0 / 9.0M` words differ vs 8-row DPAS; NaN slot isolation PASS; `216/216` det.

## 2. Track B — Regression & `DO-NOT-REPEAT` Hygiene
- **Author:** Kimi K3.2 Flash `high` (`7m54s`) + Carbon Pro Auditor B (`a9d36172`, `GO-WITH-FIXES`: `0` P0, `3` P1, `6` P2 — all 3 P1s fixed and re-verified).
- **Files:** `arcane/serve/test_generation_default_631.py` (**`17/17 OK`**), `arcane/tests/test_w26i_prefill_fusion_guards.py` (**`37/37 OK`**, real `Router::stage` binary-tree fold + real `qwen4_gdn_v2::ConvF16`/`ConvState<hf>` coverage), `notes/qwen4-prefill-do-not-repeat.md` (unverifiable claims removed).
- **Hygiene:** `arcane/scripts/lint-do-not-repeat.py` **OK**; `tools/check-doc-links.py` **319 docs, 0 new broken links**.

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`level_zero:2`, `B70_HOST_CACHE_MB=0`, `elapsed=648.2s`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16 --dflash DBlaze-FT --spec 7`):** **`4/4 EXACT=True`** (`q4g_flat` len=48, `xeb_flat` len=48, `xeb_wide_s8_df2` steps=6, `q4g_wide_s8_df2` steps=6).

### 3.1 Live Wide DF2 `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_DF2_WIDE_DPAS`, `--dflash DBlaze-FT --spec 7`, `8/8` wins, `8/8` `same0=True`, `8/8` identical `acc`)
| Cell | `c` | `OFF → ON` med ms (speedup) | `OFF → ON` p95 ms | `OFF → ON` tok/s (speedup) | `acc` | `same0` | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_c1_bal_q8`** | `1` | `14.43` → **`14.28`** (**`1.0105×`**) | `18.57` → **`15.19`** | `409.2` → **`418.1`** (**`1.0216×`**) | `5.94` → `5.94` | `True` | `23.72 GiB` |
| **`xeb_c2_bal_q8`** | `2` | `24.45` → **`24.09`** (**`1.0148×`**) | `27.60` → **`26.81`** | `363.7` → **`370.3`** (**`1.0183×`**) | `4.47` → `4.47` | `True` | `23.72 GiB` |
| **`xeb_c4_bal_q8`** | `4` | `37.70` → **`37.00`** (**`1.0189×`**) | `47.05` → **`45.30`** | `325.2` → **`334.1`** (**`1.0272×`**) | `3.12` → `3.12` | `True` | `23.72 GiB` |
| **`xeb_c8_bal_q8`** | `8` | `72.47` → **`71.02`** (**`1.0205×`**) | `87.86` → **`86.11`** | `343.5` → **`350.7`** (**`1.0209×`**) | `3.12` → `3.12` | `True` | `23.72 GiB` |
| **`xeb_c4_bal_f16`** | `4` | `38.50` → **`37.38`** (**`1.0300×`**) | `46.16` → **`45.33`** | `344.0` → **`352.6`** (**`1.0251×`**) | `3.31` → `3.31` | `True` | `23.70 GiB` |
| **`xeb_c8_bal_f16`** | `8` | `73.38` → **`71.89`** (**`1.0206×`**) | `87.50` → **`85.61`** | `364.2` → **`372.0`** (**`1.0213×`**) | `3.31` → `3.31` | `True` | `23.70 GiB` |
| **`q4g_c4_bal_q8`** | `4` | `49.98` → **`48.95`** (**`1.0210×`**) | `53.43` → **`52.21`** | `334.1` → **`341.4`** (**`1.0220×`**) | `4.12` → `4.12` | `True` | `27.53 GiB` |
| **`q4g_c8_bal_q8`** | `8` | `82.67` → **`80.91`** (**`1.0218×`**) | `87.66` → **`85.55`** | `403.0` → **`412.4`** (**`1.0233×`**) | `4.12` → `4.12` | `True` | `27.53 GiB` |

### 3.2 Direct-EOF `B70_PROF=1` (`c=8`, `balanced`, `q8_0`, `0 → 1`)
| Model | `wall` ms/step | `launches/step` | `df2_trunk` ms (speedup, launches) | `df2_draft` host ms | `df2_lm_head` ms (`launches`, `GB/s`) |
|---|---:|---:|---:|---:|---:|
| **`XEB` `0 → 1`** | `73.507 →` **`72.183`** | `4105.6 →` **`4016.4`** | `3.157 →` **`1.822`** (**`1.733×`**, `316.3→227.2`) | `5.577 →` **`4.264`** | `1.769 → 1.793` (`18.7`, `49.9 GB/s`) |
| **`Q4G` `0 → 1`** | `80.591 →` **`79.018`** | `4144.3 →` **`4035.6`** | `3.577 →` **`1.997`** (**`1.791×`**, `332.6→223.8`) | `5.805 →` **`4.246`** | `1.549 → 1.549` (`5.9`, `88.9 GB/s`) |

*(Wave-27B lead: `XEB df2_lm_head` runs `Q8PBatchEsimdKernel<8>` in `<=8`-row chunks — `18.7` launches/step at `49.9 GB/s` reported vs `Q4G` `launch_dense_dpas_m8` `5.9` launches/step at `88.9 GB/s`.)*

---

## 4. Live `6×1` HTTP Code-Swarm Showcase (`--ctx 12288 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)
*(Note: `slots=32` cells do not invoke wide DF2; `xeb_6x1_indep` `793.9` vs Wave-26Z `831.7` has near-identical `TTFT p50` `8,509` vs `8,406 ms` and identical `ITL p50` `20.8` ms, reflecting single-run HTTP variance; `xeb_6x1_shared` hit `77.9%` vs Wave-26Z `74.3%`.)*

| Cell | Prompt (`hit %`) | Out tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms | Req/min | Peak GiB/card | Err/Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_6x1_shared`** | `7317` (`77.9%`) | **`2112.9`** | **`119663.4`** | `4173 / 5240` | `23.3 / 33.2` | `495.2` | `23.176` | `0` / `0` |
| **`xeb_6x1_indep`** | `7585` (`0.0%`) | **`793.9`** | **`35026.4`** | `8509 / 9776` | `20.8 / 23.6` | `186.1` | `22.553` | `0` / `0` |
| **`q4g_6x1_shared`** | `7317` (`75.2%`) | **`1805.6`** | **`94868.1`** | `4716 / 6167` | `25.0 / 84.6` | `423.2` | `26.924` | `0` / `0` |
| **`q4g_6x1_indep`** | `7585` (`0.0%`) | **`746.6`** | **`32855.2`** | `9807 / 10887` | `21.4 / 25.3` | `175.0` | `26.337` | `0` / `0` |
| **`xeb_6x1_s8_df2_indep`** | `1907` (`0.0%`) | **`1288.6`** | **`29223.2`** | `2472 / 3038` | `0.0 / 86.2` | `302.0` | `24.557` | `0` / `0` |

---

## 5. Next Wave (Wave-27B)
- **Track A (Opus 5.6 `high`, Card `4`, `qwen4_tu.o`):** 3-minute `#634` fused-router selection-epilogue profile gate (`M=384..2048`); if `>= 20%` or `>= 15 µs/layer`, implement exact FP32 top-6/8 selection network (`B70_QWEN4_PF_ROUTER_NET=1`); otherwise close `#634` as measured NO-GO and immediately pivot to wide `Q8_0_P` `df2_lm_head` (`B70_QWEN4_DF2_WIDE_LMHEAD=1`).
- **Track B (Kimi K3.2 Flash `high`, pure Python/docs):** Wave-26K `qwen4_xb_prefill_fast.hpp` selector boundary offline unit tests (`#606` follow-up) + read-only inspection of open PRs `#629` and `#617`.
