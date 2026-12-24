# Wave-27E: Wide Qwen4 Target Verify Part 3 (`B70_QWEN4_WIDE_VERIFY_P3=1`: `Q6_K` `lm_head`, `Q8_0_P` `shexp`, `moe_router`, `gdn_beta_alpha`) & PR `#633`

- **Base commit:** `31d7435b8e` (Wave-27D)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `030b8306d924e8490d712b16f1dfafc10ac32baf1252253d71e11bffd6cba82f` (`849 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-27D (`9b50e703...`):** `images=62`, **`kernels=5193`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Live post-install kernel GPU faults (`journalctl -k --since "2026-12-23 20:16:44"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Wide Qwen4 Target Verify Part 3 (`B70_QWEN4_WIDE_VERIFY_P3=1`)
- **Author:** Claude Opus 5.6 `high` (**41-for-41**, `13m47s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`e6698308`) — **`GO`** (`0` P0, `0` P1, `5` minor P2 notes incl. dead-branch `d` pointer in `p3.hpp:172` queued for cleanup).
- **Files:** `arcane/src/models/qwen4_wide_verify_p3.hpp` (new), `arcane/src/models/qwen4_graph.hpp` (`+28/-1`). `arcane/include/**`, `model_factories.hpp`, `qwen4_dflash2.hpp` untouched. **`0` extra permanent VRAM** (`lm_head` reuses existing `512 KiB` XMX scratch reservation), default ON for non-Lossless `9..64` rows inside `VerifyScope` (`tp==1`, `q.is_in_order()`, `=0` / `B70_ESIMD_DECODE=0` / `Lossless` / `M<=8` / `-DB70_XE_LPG` OFF).
- **Offline Card-4 verification (`5/5` targets shipped, `0` M ranges gated out):** `lm_head` Q6_K `1.95×–4.84×`, `shexp_gate_up` Q8_0_P `1.03×–1.69×`, `shexp_down` Q8_0_P `1.50×–3.15×`, `moe_router` BF16 `1.43×–2.48×`, `gdn_beta_alpha` Q8_0_P `1.41×–3.54×`. `747 + 180` parity cases `0` diff bits / `0` OOB / `0` repeat diffs; `80/80` harness kernels `grf=128/spill=0/priv=0/tb=0`; `syn_g31` / `syn_lpg` RC=0; `12` Python + `6` C++ CPU tests PASS; `0` GPU faults.

## 2. Track B — PR `#633` (`5ed72e19ce`: Retained Archive Destinations & Pinned Dry-Run Snapshot) & Wave-27F Scout
- **Author:** Kimi K3.2 Flash `high` (`2m20s`) + Gemini 4 Carbon Pro (`dc2c9926`) — **`GO`** (`0` P0, `0` P1, minor P2 notes).
- **Files:** `docs/windows-long-path-archive-plan.md`, `tools/audit_windows_long_paths.py`, `tools/test_audit_windows_long_paths.py` (`+316/-23`).
- **Verification:** `tools/test_audit_windows_long_paths.py` **`21/21 OK`**, `tools/audit_windows_long_paths.py --check-live-only` **PASS** (`264,904` tracked, `colon_paths=0`, `live_build_input=0`).
- **Wave-27F+ scout leads:** `#636` (device-to-device cross-slot shared-prefix KV copy vs host cache), `#565`/`#571` (serving stall / Windows stdin write bound), `#618`/`#573` (prefill numerical qualification), `#576` (DFly2 B6 DeepSeek drafter).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`level_zero:2`, `B70_HOST_CACHE_MB=0`, `elapsed=591.3s`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16 --dflash DBlaze-FT --spec 7`):** **`4/4 EXACT=True`** (`q4g_flat` len=48, `xeb_flat` len=48, `xeb_wide_s8_df2` steps=6, `q4g_wide_s8_df2` steps=6).

### 3.1 Live Wide DF2 `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_WIDE_VERIFY_P3`, `7/7 same_all_rows=True`, `7/7` identical `acc`)
| Cell | `c` | `OFF → ON` med ms (speedup) | `OFF → ON` p95 ms | `OFF → ON` tok/s (speedup) | `acc` | `same_all_rows` | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`q4g_c1_bal_q8`** | `1` | `11.96` → **`11.92`** (**`1.0029×`**) | `13.38` → **`13.16`** | `165.1` → **`165.6`** (**`1.0029×`**) | `2.00` → `2.00` | `True` | `24.45 GiB` |
| **`q4g_c2_bal_q8`** | `2` | `17.27` → **`17.27`** (**`1.0006×`**) | `21.89` → **`20.56`** | `228.6` → **`233.9`** (**`1.0230×`**) | `2.09` → `2.09` | `True` | `24.45 GiB` |
| **`q4g_c4_bal_q8`** | `4` | `28.39` → **`26.67`** (**`1.0646×`**) | `34.06` → **`31.52`** | `282.7` → **`302.1`** (**`1.0687×`**) | `2.08` → `2.08` | `True` | `25.59 GiB` |
| **`q4g_c8_bal_q8`** | `8` | `59.21` → **`53.12`** (**`1.1145×`**) | `63.60` → **`58.28`** | `468.9` → **`518.6`** (**`1.1060×`**) | `3.43` → `3.43` | `True` | `27.53 GiB` |
| **`xeb_c4_bal_q8`** | `4` | `33.89` → **`33.35`** (**`1.0160×`**) | `37.91` → **`37.06`** | `456.0` → **`463.6`** (**`1.0168×`**) | `3.83` → `3.83` | `True` | `21.78 GiB` |
| **`xeb_c8_bal_q8`** | `8` | `62.97` → **`61.79`** (**`1.0190×`**) | `66.16` → **`64.84`** | `505.6` → **`516.8`** (**`1.0221×`**) | `3.92` → `3.92` | `True` | `23.72 GiB` |
| **`xeb_c8_bal_f16`** | `8` | `65.00` → **`63.18`** (**`1.0288×`**) | `68.42` → **`68.64`** | `520.3` → **`530.4`** (**`1.0195×`**) | `4.20` → `4.20` | `True` | `23.70 GiB` |

### 3.2 Direct-EOF `B70_PROF=1` (`c=8`, `balanced`, `q8_0`, `0 → 1`)
- **`Q4G c=8`:**
  - `OFF`: `steps=14 tokens=352 (25.14 tok/step) | wall=58.814 ms/step (2.339 ms/tok) | gpu_span=58.450 ms/step | gpu_busy=57.826 ms/step (98.9% of span) | span-busy=0.624 ms/step (tp_sync=0.009 + idle_gaps=0.615) | host_outside_gpu=0.364 ms/step | launches=2582.4/step`
  - `ON`:  `steps=14 tokens=352 (25.14 tok/step) | wall=52.436 ms/step (2.086 ms/tok) | gpu_span=52.216 ms/step | gpu_busy=51.699 ms/step (99.0% of span) | span-busy=0.518 ms/step (tp_sync=0.009 + idle_gaps=0.509) | host_outside_gpu=0.219 ms/step | launches=1860.8/step`
  - Buckets: `lm_head` `4.364→1.066 ms` (**`4.094×`**, `5.8→2.0` lnch), `shexp_gate_up` `1.817→1.135 ms` (**`1.601×`**, `231.4→40.0` lnch), `shexp_down` `1.547→0.585 ms` (**`2.644×`**, `231.4→40.0` lnch), `moe_router` `1.290→0.697 ms` (**`1.851×`**, `271.4→80.0` lnch), `gdn_beta_alpha` `1.003→0.305 ms` (**`3.289×`**, `173.6→30.0` lnch).
- **`XEB c=8`:**
  - `OFF`: `steps=14 tokens=400 (28.57 tok/step) | wall=60.831 ms/step (2.129 ms/tok) | gpu_span=60.548 ms/step | gpu_busy=60.039 ms/step (99.2% of span) | span-busy=0.509 ms/step (tp_sync=0.009 + idle_gaps=0.500) | host_outside_gpu=0.283 ms/step | launches=2193.1/step`
  - `ON`:  `steps=14 tokens=400 (28.57 tok/step) | wall=59.795 ms/step (2.093 ms/tok) | gpu_span=59.552 ms/step | gpu_busy=59.065 ms/step (99.2% of span) | span-busy=0.487 ms/step (tp_sync=0.009 + idle_gaps=0.478) | host_outside_gpu=0.243 ms/step | launches=1838.1/step`
  - Buckets: `moe_router` `1.304→0.703 ms` (**`1.855×`**, `282.9→80.0` lnch), `gdn_beta_alpha` `0.996→0.290 ms` (**`3.434×`**, `182.1→30.0` lnch).

---

## 4. Live `6×1` HTTP Code-Swarm Showcase (`--ctx 12288 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)
*(Summary: `q4g_6x1_s8_df2_indep` **`1399.8 tok/s`**, `xeb_6x1_s8_df2_indep` **`1432.6 tok/s`**, `xeb_6x1_shared` (`slots=32`, `hit=76.1%`) **`1962.2 / 103945.4`**.)*

| Cell | Prompt (`hit %`) | Out tok/s | Steady tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms | Req/min | Peak GiB/card | Err/Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q4g_6x1_s8_df2_indep`** | `1907` (`0.0%`) | **`1399.8`** | `1715.2` | **`26594.4`** | `2816 / 3291` | `0.0 / 66.0` | `328.1` | `28.369` | `0` / `0` |
| **`xeb_6x1_s8_df2_indep`** | `1907` (`0.0%`) | **`1432.6`** | `1688.2` | **`32056.5`** | `2284 / 2713` | `0.0 / 74.9` | `335.8` | `24.562` | `0` / `0` |
| **`xeb_6x1_shared`** | `7317` (`76.1%`) | **`1962.2`** | `2430.0` | **`103945.4`** | `4061 / 5534` | `23.4 / 74.1` | `459.9` | `23.176` | `0` / `0` |

---

## 5. Next Wave (Wave-27F)
- **Track A (Opus 5.6 `high`, Card `4`, `qwen4_tu.o`):** `UD-Q4_K_XL` prefill MoE (`qwen4_kq_prefill_fast.hpp`: `moe_gate_up` `36.54 ms @ 360 GB/s` + `moe_down` `25.68 ms @ 321 GB/s` = `62.22 ms/step`, `32.8%` of wall — speeds up both flat & `WC` `6×1`!).
- **Track B (Kimi K3.2 Flash `high`, read-only architecture/design):** Deep-dive **Issue `#636`** (device-to-device cross-slot shared-prefix KV + GDN/QSA state copy vs Arcane's `HostPrefixCache` `WR`/`WC` path).
