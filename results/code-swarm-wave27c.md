# Wave-27C: Wide Qwen4 Target Verify `Q8_0_P` (`Q4G c=8` **`+23.5%` → `509.0 tok/s`!**, `XEB c=8` **`+7.6%` → `398.3 tok/s`**, `9/9 same_all_rows=True`!) & Track B CI/Swarm Receipts

- **Base commit:** `65e55baf61` (Wave-27B)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `92074a8df9bd0b8e9796933c7010026f73a46b10de3f330e7c105d8d47736c9d` (`218 MiB`, `831 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-27B (`c97f569d...`):** `images=62 (+0)`, **`kernels=5177 (+4 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 18:17:27"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Wide Qwen4 `Q8_0_P` Target Verify (`B70_QWEN4_WIDE_VERIFY_FAST=1`)
- **Author:** Claude Opus 5.6 `high` (**39-for-39**, `18m37s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`8d2bfd3b`) — **`GO`** (`0` P0, `0` P1, `6` minor P2 notes).
- **Files:** `arcane/src/models/qwen4_wide_verify_fast.hpp` (new, `407` lines), `arcane/src/models/qwen4_graph.hpp` (`+35/-0` lines). **`0` extra permanent VRAM**, default ON for non-Lossless `9..64` rows inside `VerifyScope` (`tp==1`, `=0` restores incumbent, OFF for `Lossless`, `M<=8`, `-DB70_XE_LPG`, or `B70_ESIMD_DECODE=0`).
- **Bit-exactness:** Preserves exact FP32 products, running sums, and final addition order of the `M=1` kernel of each shape (`SplitK`, `Dot4`, `HcUp`, and `qdf2_wide::WideQ8PK` for `lm_head`). `639/639` random Card-4 bit checks passed with `0` differing bits; repeat determinism & NaN/Inf row isolation PASS; `5/5` kernels `grf=128 / spill=0 / priv=0 / scratch=0 / tb=False`; B70 + `-DB70_XE_LPG` `-fsyntax-only` RC=0.

## 2. Track B — PR `#629` + `W26K` CI Step & PR `#617` Code-Swarm Receipts
- **Author:** Kimi K3.2 Flash `high` (`1m02s`) + Gemini 4 Carbon Pro (`7c49530b`) — **`GO`** (`0` P0, `0` P1, `5` P2 notes).
- **Files:** `.github/workflows/repository-hygiene.yml` (`+16`), `arcane/benchmarks/bench_code_swarm.py` (`+45/-1`), `arcane/benchmarks/test_bench_code_swarm.py` (`+121`).
- **Verification:** `test_bench_code_swarm.py` **`8/8 OK`**, `test_w26i_prefill_fusion_guards.py` **`37/37 OK`**, `test_w26k_xb_selector_guards.py` **`37/37 OK`**, `test_dsv41_mxfp4_mixed_stripe_cpu.cpp` (ASan/UBSan/`-Werror`) **`checks=5956 failures=0`**.
- **PR `#621` review (`f8379483`):** Confirmed clean, conflict-free fix for the inherited `windows-engine-pipe` `test_single_slot_stall_565` failure (queued for Wave-27D Track B).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`level_zero:2`, `B70_HOST_CACHE_MB=0`, `elapsed=722.9s`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16 --dflash DBlaze-FT --spec 7`):** **`4/4 EXACT=True`** (`q4g_flat` len=48, `xeb_flat` len=48, `xeb_wide_s8_df2` steps=6, `q4g_wide_s8_df2` steps=6).

### 3.1 Live Wide DF2 `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_WIDE_VERIFY_FAST`, `9/9` wins, `9/9 same_all_rows=True`, `9/9` identical `acc`)
| Cell | `c` | `OFF → ON` med ms (speedup) | `OFF → ON` p95 ms | `OFF → ON` tok/s (speedup) | `acc` | `same_all_rows` | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_c1_bal_q8`** | `1` | `14.39` → **`14.25`** (**`1.0100×`**) | `22.07` → **`15.34`** | `402.4` → **`418.5`** (**`1.0401×`**) | `5.94` → `5.94` | `True` | `23.72 GiB` |
| **`xeb_c2_bal_q8`** | `2` | `24.26` → **`23.06`** (**`1.0518×`**) | `28.01` → **`25.90`** | `366.8` → **`385.2`** (**`1.0500×`**) | `4.47` → `4.47` | `True` | `23.72 GiB` |
| **`xeb_c4_bal_q8`** | `4` | `37.04` → **`35.20`** (**`1.0524×`**) | `45.46` → **`42.52`** | `332.9` → **`348.2`** (**`1.0460×`**) | `3.12` → `3.12` | `True` | `23.72 GiB` |
| **`xeb_c8_bal_q8`** | `8` | `70.98` → **`66.06`** (**`1.0744×`**) | `86.00` → **`80.22`** | `350.1` → **`374.8`** (**`1.0707×`**) | `3.12` → `3.12` | `True` | `23.72 GiB` |
| **`xeb_c8_bal_f16`** | `8` | `72.26` → **`66.55`** (**`1.0859×`**) | `85.53` → **`79.80`** | `370.1` → **`398.3`** (**`1.0761×`**) | `3.31` → `3.31` | `True` | `23.70 GiB` |
| **`q4g_c1_bal_q8`** | `1` | `16.46` → **`16.37`** (**`1.0055×`**) | `24.40` → **`20.95`** | `375.8` → **`382.9`** (**`1.0189×`**) | `6.38` → `6.38` | `True` | `27.53 GiB` |
| **`q4g_c2_bal_q8`** | `2` | `28.51` → **`25.41`** (**`1.1220×`**) | `30.44` → **`26.77`** | `352.8` → **`393.6`** (**`1.1159×`**) | `5.00` → `5.00` | `True` | `27.53 GiB` |
| **`q4g_c4_bal_q8`** | `4` | `49.17` → **`42.74`** (**`1.1504×`**) | `52.52` → **`45.25`** | `340.1` → **`392.8`** (**`1.1552×`**) | `4.12` → `4.12` | `True` | `27.53 GiB` |
| **`q4g_c8_bal_q8`** | `8` | `80.89` → **`65.90`** (**`1.2274×`**) | `85.58` → **`69.13`** | `412.3` → **`509.0`** (**`1.2347×`**) | `4.12` → `4.12` | `True` | `27.53 GiB` |

### 3.2 Direct-EOF `B70_PROF=1` (`c=8`, `balanced`, `q8_0`, `0 → 1`)
- **`XEB c=8`:**
  - `OFF`: `steps=12 tokens=294 (24.50 tok/step) | wall=73.707 ms/step (3.008 ms/tok) | gpu_span=73.271 ms/step | gpu_busy=70.922 ms/step (96.8% of span) | span-busy=2.349 ms/step (tp_sync=0.009 + idle_gaps=2.340) | host_outside_gpu=0.437 ms/step | launches=4016.4/step`
  - `ON`:  `steps=12 tokens=294 (24.50 tok/step) | wall=68.011 ms/step (2.776 ms/tok) | gpu_span=67.651 ms/step | gpu_busy=66.292 ms/step (98.0% of span) | span-busy=1.359 ms/step (tp_sync=0.009 + idle_gaps=1.350) | host_outside_gpu=0.360 ms/step | launches=3018.2/step`
  - Buckets: `lm_head` `6.204→3.824 ms` (**`1.622×`**, `5.9→2.0` lnch), `hc_up` `3.886→2.652 ms` (**`1.465×`**, `932.6→255.5` lnch), `hc_down_inject` `3.572→2.536 ms` (**`1.409×`**, `479.2→162.0` lnch).
- **`Q4G c=8`:**
  - `OFF`: `steps=12 tokens=392 (32.67 tok/step) | wall=80.368 ms/step (2.460 ms/tok) | gpu_span=79.931 ms/step | gpu_busy=77.775 ms/step (97.3% of span) | span-busy=2.155 ms/step (tp_sync=0.009 + idle_gaps=2.147) | host_outside_gpu=0.437 ms/step | launches=4035.6/step`
  - `ON`:  `steps=12 tokens=392 (32.67 tok/step) | wall=65.077 ms/step (1.992 ms/tok) | gpu_span=64.724 ms/step | gpu_busy=63.806 ms/step (98.6% of span) | span-busy=0.918 ms/step (tp_sync=0.009 + idle_gaps=0.909) | host_outside_gpu=0.354 ms/step | launches=2808.2/step`
  - Buckets: `gdn_qkv_gate` `12.345→6.671 ms` (**`1.851×`**, `207.5→60.0` lnch), `gdn_out` `9.679→4.498 ms` (**`2.152×`**, `207.5→60.0` lnch), `qsa_qkv` `3.501→1.868 ms` (**`1.874×`**, `207.5→60.0` lnch), `qsa_gate_out` `1.882→1.506 ms` (**`1.250×`**, `79.2→30.0` lnch), `hc_up` `3.850→3.150 ms` (**`1.222×`**, `560.2→222.8` lnch), `hc_down_inject` `4.188→3.002 ms` (**`1.395×`**, `560.2→162.0` lnch).

---

## 4. Live `6×1` HTTP Code-Swarm Showcase (`--ctx 12288 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)
*(Note: `xeb_6x1_s8_df2_indep` jumped **`1,288.6 → 1,351.5 tok/s` (`+4.9%`, `ITL p95 86.2→81.8 ms`)** vs Wave-27A; `q4g_6x1_s8_df2_indep` hit **`1,376.1 tok/s`** (`steady 1,645.2`, `ITL p95 73.0 ms`). `xeb_6x1_shared` runs `slots=32` without `VerifyScope`, so it is a sanity control; at identical `hit=74.3%` it matches Wave-26Z `1,922.3 / 101,539.7` cleanly — Wave-27A's `2,112.9` had `hit=77.9%`.)*

| Cell | Prompt (`hit %`) | Out tok/s | Steady tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms | Req/min | Peak GiB/card | Err/Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_6x1_s8_df2_indep`** | `1907` (`0.0%`) | **`1351.5`** | `1592.3` | **`29341.5`** | `2499 / 2983` | `0.0 / 81.8` | `316.8` | `24.556` | `0` / `0` |
| **`q4g_6x1_s8_df2_indep`** | `1907` (`0.0%`) | **`1376.1`** | `1645.2` | **`27959.5`** | `2676 / 3138` | `0.0 / 73.0` | `322.5` | `28.369` | `0` / `0` |
| **`xeb_6x1_shared`** | `7317` (`74.3%`) | **`1934.6`** | `2415.7` | **`101520.9`** | `4387 / 5874` | `23.4 / 86.8` | `453.4` | `23.173` | `0` / `0` |

---

## 5. Next Wave (Wave-27D)
- **Track A (Opus 5.6 `high`, Card `4`, `qwen4_tu.o`):** Wide-Verify Part 2 (`B70_QWEN4_WIDE_VERIFY_XB=1`) targeting Wave-27C's top remaining `XEB` `c=8` `VerifyScope` buckets (`15.77 ms` / `1,120` lnch/step = `23.2%` of wall): `GGML_XEBIT4` `gdn_qkv_gate` (`5.78 ms`), `gdn_out` (`2.49 ms`), `qsa_qkv` (`1.86 ms`), `qsa_gate_out` (`0.81 ms`), `df2_lm_head` (`1.79 ms`, `lm_head_draft`), and `shexp_gate_up/down` (`1.80 + 2.05 ms`).
- **Track B (Kimi K3.2 Flash `high`, Python/CI):** Apply PR **`#621`** (`f8379483`, fixing red `windows-engine-pipe` `test_single_slot_stall_565`) + read-only review of PRs `#633` & `#581`.
