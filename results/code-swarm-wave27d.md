# Wave-27D: Wide Qwen4 Target Verify `GGML_XEBIT4` (`XEB c=8` **`+7.8%` → `523.4 tok/s` FP16 / `507.3 tok/s` Q8!**, `-868.6` lnch/step, `6/6 same_all_rows=True`!) & PR `#621`

- **Base commit:** `8951478ae1` (Wave-27C)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `9b50e703546869f604494d09214bd14f7037f6fd040ef2797ef6c3d5b975f4e5` (`219 MiB`, `834 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-27C (`92074a8d...`):** `images=62 (+0)`, **`kernels=5186 (+9 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Live post-install kernel GPU faults (`journalctl -k --since "2026-12-23 19:18:01"`):** **`TOTAL_NEW_GPU_FAULTS=0`**
- **Offline Card-4 harness disclosure:** Excluded `df2_lm_head` standalone parity harness (`t_LMH`, NOT shipped) triggered **4 BCS copy-engine faults** on Card `4` (`0000:a3:00.0`) at `0x000083ac387e0000` (`18:43:55`, `18:44:27`, `18:56:10`, `18:59:12` EST; evidence saved under `/tmp/w27d_opus/fault/` during run). Shipped `fin` kernels passed all 5 parity runs with `0` faults, and all live post-install Card-0 & `6×1` runs had `TOTAL_NEW_GPU_FAULTS=0`.

---

## 1. Track A — Wide Qwen4 `GGML_XEBIT4` Target Verify (`B70_QWEN4_WIDE_VERIFY_XB=1`)
- **Author:** Claude Opus 5.6 `high` (**40-for-40**, `24m32s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`aec56213`) — **`GO`** (`0` P0, `0` P1, `5` minor P2 notes).
- **Files:** `arcane/src/models/qwen4_wide_verify_xb.hpp` (new, `363` lines), `arcane/src/models/qwen4_graph.hpp` (`+30/-1` lines). `qwen4_dflash2.hpp`, `arcane/include/**`, and `model_factories.hpp` untouched. **`0` extra permanent VRAM** on all-XeBit4 models (`shexp_down` reuses `acquire_rot_f32(q, M*513)` below already-reserved `M*2048`), default ON for non-Lossless `9..64` rows inside `VerifyScope` (`tp==1`, `q.is_in_order()`, `=0` / `B70_ESIMD_DECODE=0` / `Lossless` / `M<=8` / `-DB70_XE_LPG` OFF).
- **Thresholds (keeping losing sub-ranges on incumbent):** `gdn_qkv_gate` `M>=15`, `gdn_out`/`qsa_gate_out` `M>=14`, `qsa_qkv`/`shexp_gate_up`/`shexp_down` `M>=9`.
- **Excluded:** `df2_lm_head` (`NO-GO`: row bits depend on slot draft count; `<=0.3 ms` upside).
- **Offline verification:** `0` differing bits vs verbatim incumbents across `M=9..64` (normal + edge/NaN/Inf/3e38 + repeat + no OOB writes); `zi_fin` `74` kernels all `grf=128/spill=0/priv=0/scratch=0/tb=False`; `syn_bmg` rc=0 (`63s`), `syn_lnl` rc=0 (`48s`); `11` Python + `6` C++ CPU tests PASS.

## 2. Track B — PR `#621` (`f8379483`: Windows Queued Disconnect & Urgent-Data Cancellation)
- **Author:** Kimi K3.2 Flash `high` + Gemini 4 Carbon Pro (`1d0d3f6f`) — **`GO`** (`0` P0, `0` P1, `5` minor P2 notes).
- **Files:** `.github/workflows/repository-hygiene.yml` (`+1/-1`, line `1038`, zero overlap with Wave-27C's lines `98–116`), `arcane/serve/test_single_slot_stall_565.py` (`+15/-1`), `arcane/serve/test_universal_server.py` (`+16/-1`), `arcane/serve/universal_server.py` (`+10/-8`).
- **Verification:** YAML `safe_load` OK; CI-cwd `unittest` **`227/227 OK (skipped=5)`** (`14/196/17`); Windows workflow step list **`35/35 OK (skipped=5)`**.
- **Read-only PR reviews (queued for Wave-27E):** PR **`#633`** (`5ed72e19ce`) — **MERGE/APPLY after `#621`** (`21/21` isolated tests OK; only CI failure was pre-`#621` Windows `socketpair()`). PR **`#581`** (`e84b309dcb`) — **SKIP** (conflicting/dirty; `41/51` nonblank added lines already on `main`).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`level_zero:2`, `B70_HOST_CACHE_MB=0`, `elapsed=516.2s`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16 --dflash DBlaze-FT --spec 7`):** **`4/4 EXACT=True`** (`q4g_flat` len=48, `xeb_flat` len=48, `xeb_wide_s8_df2` steps=6, `q4g_wide_s8_df2` steps=6).

### 3.1 Live Wide DF2 `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_WIDE_VERIFY_XB`, `6/6 same_all_rows=True`, `6/6` identical `acc`)
| Cell | `c` | `OFF → ON` med ms (speedup) | `OFF → ON` p95 ms | `OFF → ON` tok/s (speedup) | `acc` | `same_all_rows` | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_c1_bal_q8`** | `1` | `9.78` → **`9.76`** (**`1.0015×`**) | `10.97` → **`10.91`** | `174.4` → **`175.0`** (**`1.0032×`**) | `1.69` → `1.69` | `True` | `20.64 GiB` |
| **`xeb_c2_bal_q8`** | `2` | `14.14` → **`14.02`** (**`1.0084×`**) | `19.16` → **`18.48`** | `219.6` → **`222.8`** (**`1.0147×`**) | `1.66` → `1.66` | `True` | `20.64 GiB` |
| **`xeb_c4_bal_q8`** | `4` | `35.88` → **`34.14`** (**`1.0512×`**) | `40.31` → **`38.03`** | `432.0` → **`454.7`** (**`1.0527×`**) | `3.83` → `3.83` | `True` | `21.78 GiB` |
| **`xeb_c8_bal_q8`** | `8` | `67.86` → **`62.84`** (**`1.0798×`**) | `70.88` → **`65.66`** | `471.9` → **`507.3`** (**`1.0751×`**) | `3.92` → `3.92` | `True` | `23.72 GiB` |
| **`xeb_c8_bal_f16`** | `8` | `69.44` → **`64.39`** (**`1.0784×`**) | `74.46` → **`68.44`** | `485.6` → **`523.4`** (**`1.0778×`**) | `4.20` → `4.20` | `True` | `23.70 GiB` |
| **`q4g_c8_bal_q8`** | `8` | `59.41` → **`59.27`** (**`1.0024×`**) | `63.47` → **`63.35`** | `465.4` → **`468.7`** (**`1.0070×`**) | `3.43` → `3.43` | `True` | `27.53 GiB` |

### 3.2 Direct-EOF `B70_PROF=1` (`c=8`, `balanced`, `q8_0`, `0 → 1`)
- **`XEB c=8`:**
  - `OFF`: `steps=14 tokens=400 (28.57 tok/step) | wall=66.771 ms/step (2.337 ms/tok) | gpu_span=66.378 ms/step | gpu_busy=64.678 ms/step (97.4% of span) | span-busy=1.699 ms/step (tp_sync=0.009 + idle_gaps=1.691) | host_outside_gpu=0.393 ms/step | launches=3061.7/step`
  - `ON`:  `steps=14 tokens=400 (28.57 tok/step) | wall=61.579 ms/step (2.155 ms/tok) | gpu_span=61.258 ms/step | gpu_busy=59.870 ms/step (97.7% of span) | span-busy=1.388 ms/step (tp_sync=0.009 + idle_gaps=1.379) | host_outside_gpu=0.321 ms/step | launches=2193.1/step`
  - Buckets: `gdn_qkv_gate` `5.876→5.035 ms` (**`1.167×`**, `182.1→83.6` lnch), `gdn_out` `2.520→1.882 ms` (**`1.339×`**, `182.1→70.7` lnch), `qsa_qkv` `1.888→1.380 ms` (**`1.368×`**, `60.7→13.6` lnch), `qsa_gate_out` `0.835→0.674 ms` (**`1.239×`**, `70.7→33.6` lnch), `shexp_gate_up` `1.916→0.772 ms` (**`2.482×`**, `242.9→40.0` lnch), `shexp_down` `2.118→0.569 ms` (**`3.722×`**, `451.4→80.0` lnch).
- **`Q4G c=8` (control):**
  - `OFF`: `steps=14 tokens=352 (25.14 tok/step) | wall=59.148 ms/step (2.352 ms/tok) | gpu_span=58.701 ms/step | gpu_busy=57.782 ms/step (98.4% of span) | span-busy=0.919 ms/step (tp_sync=0.009 + idle_gaps=0.910) | host_outside_gpu=0.447 ms/step | launches=2582.4/step`
  - `ON`:  `steps=14 tokens=352 (25.14 tok/step) | wall=59.219 ms/step (2.355 ms/tok) | gpu_span=58.777 ms/step | gpu_busy=57.843 ms/step (98.4% of span) | span-busy=0.934 ms/step (tp_sync=0.009 + idle_gaps=0.924) | host_outside_gpu=0.442 ms/step | launches=2582.4/step`

---

## 4. Live `6×1` HTTP Code-Swarm Showcase (`--ctx 12288 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)
*(Note: `xeb_6x1_s8_df2_indep` reached **`1353.2 tok/s`** vs Wave-27C's `1,351.5 tok/s`; `q4g_6x1_s8_df2_indep` control hit **`1291.4 tok/s`** vs Wave-27C `1,376.1`; `xeb_6x1_shared` `slots=32` ctrl `hit=76.1%` hit `2055.4 / 114138.8`.)*

| Cell | Prompt (`hit %`) | Out tok/s | Steady tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms | Req/min | Peak GiB/card | Err/Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_6x1_s8_df2_indep`** | `1907` (`0.0%`) | **`1353.2`** | `1624.6` | **`26760.9`** | `2812 / 3300` | `0.0 / 78.8` | `317.2` | `24.565` | `0` / `0` |
| **`q4g_6x1_s8_df2_indep`** | `1907` (`0.0%`) | **`1291.4`** | `1562.2` | **`25066.5`** | `2955 / 3471` | `0.0 / 72.4` | `302.7` | `28.369` | `0` / `0` |
| **`xeb_6x1_shared`** | `7317` (`76.1%`) | **`2055.4`** | `2627.8` | **`114138.8`** | `4234 / 5304` | `23.4 / 86.9` | `481.7` | `23.169` | `0` / `0` |

---

## 5. Next Wave (Wave-27E)
- **Track A (Opus 5.6 `high`, Card `4`, `qwen4_tu.o`):** Wide-Verify Part 3 (`B70_QWEN4_WIDE_VERIFY_P3=1`, `M=9..64` inside `VerifyScope`, `tp==1`, non-Lossless, `0` extra VRAM, `0` diff bits):
  - `Q4G` repacked `Q6_K` target `lm_head` (`4.368 ms`, `5.8` lnch, `95.5 GB/s`).
  - `Q4G` `Q8_0_P` `shexp_gate_up` (`1.819 ms`, `231.4` lnch) + `shexp_down` (`1.548 ms`, `231.4` lnch).
  - Both `XEB` & `Q4G`: `moe_router` (`1.295 ms`, `271–283` lnch) and `gdn_beta_alpha` (`0.975–1.018 ms`, `174–182` lnch at `4.1–4.3 GB/s`).
- **Track B (Kimi K3.2 Flash `high`, Python/docs):** Apply PR **`#633`** (`5ed72e19ce`) + run `tools/test_audit_windows_long_paths.py` and `--check-live-only`, plus scan open PRs/issues.
