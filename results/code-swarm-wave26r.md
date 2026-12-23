# Wave-26R: Single-Launch `BT=32` GDN Prefill (`1.68×` `gdn_step`!), `1024/2048` Wide Cap + `kPfMoeMinRoutes=3072` (`+17–64%` `WC 8K`!), & Opt-In Burst Chunking

- **Base commit:** `dfdc16b3de` (Wave-26Q)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `c6295950788a303c2098c18b83a7b5c80faa42291123d58e1e9a285bae065966` (`217 MiB`, `824 s`, `7/8` TUs reused — `qwen4_tu.o` only, `INCLUDE_DIFF=0`, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26Q:** `images=61 (+0)`, **`kernels=5136 (+1 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 06:44:22"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Single-Launch `BT=32` GDN Prefill + `1024/2048` Wide Cap + `kPfMoeMinRoutes=3072`
- **Author:** Claude Opus 5.6 `high` (Card 4 `0000:a3:00.0`, harvested winning `v8_4row.hpp` `Kernel<32>` after 25m timeout; productionized with clean guards)
- **Auditor:** Gemini 4 Carbon Pro (`07601af8`) — **`GO-WITH-FIXES`** (`0` P0, `1` critical P1 + `4` P2s applied)
  - **P1-1 (Critical):** `configure_prefill_caps()` ran before `devs.emplace_back(...)` in both ctors, so `>= 20 GiB -> 1024` would never have activated. Fixed with `reconfigure_prefill_caps_for_devices()` called right after `devs.emplace_back(...)` in both constructors (resizing `raw_ring_cap`, `ple_rows_buf`, `ple_host_buf`, `h_tok_stage` when changed).
  - **P2s:** Switched to `#include "device.hpp"`, added `hv_off + H_v <= INT_MAX` guard, case-insensitive `enabled()`, `M <= prefill_mb_cap` guard, and updated Gram precision comment (Gram `K K^T` / `Q K^T` uses single-pass FP16 DPAS).
- **Files:** `arcane/src/models/qwen4_gdn_prefill_fast.hpp` (new), `arcane/src/models/qwen4_graph.hpp`, `arcane/src/models/qwen4_wide_fast.hpp` (`INCLUDE_DIFF=0`).

### 1.1 `b70::qwen4_gdn_fast::Kernel<32>` (`qwen4_gdn_prefill_fast.hpp`)
- **Design:** One work-group per v-head (`32` XMX × 4 rows + `16` builders + `8` prep = `56` threads, `kSlm = 121,856 B <= 128 KiB`), **zero global scratch** (`rk.d_gdn_norm` untouched), **30 launches/step instead of 60**, **`BT = 32`** (4× fewer sequential barriers than `BT = 16`), single-pass FP16 XMX DPAS with FP32 state/accumulation/decay/beta/triangular inversion.
- **Guards:** `#ifndef B70_XE_LPG`, `!Lossless`, `!verify_mode_on()`, `std::getenv("B70_GDN_XMX_PREC") == nullptr`, `B70_QWEN4_GDN_FAST` (default `1`; `=0` restores exact `GdnXmxChunkPrepKernel + GdnXmxSeqKernel`).
- **Card-4 (`0000:a3:00.0`) standalone verification:**
  - `.ze_info`: `images=5, kernels=5, spills=0, private_kernels=0, thread_buffer_kernels=0`.
  - Accuracy vs FP32 sequential GDN ref: **`10/10` PASS (`bad=0`)** across `std_M32..2048` (`out rel-L2 = 3.96e-4..4.23e-4`, `state rel-L2 = 3.00e-4..3.04e-4`), `sep_dst_M517` (`src_intact=1`), `hvoff_hfpk_M259`, `neg_g_500_M128`, `beta_zero_M128`.
  - Determinism: **`20/20` exact** at `M=1839`.
  - Speed vs live `GDN_XMX_F16X3`: `M=512` `1.52×` hot / `1.49×` cold; `M=1024` `1.50×` hot / `1.65×` cold; **`M=1839` `1.72×` hot / `1.66×` cold**; **`M=2048` `1.70×` hot / `1.65×` cold**.

### 1.2 Wide Prefill `1024/2048` Cap & `kPfMoeMinRoutes=3072`
- **`configure_prefill_caps()` (`qwen4_graph.hpp`):** Defaults `B70_WIDE_PREFILL_CHUNK_CAP` to **`1024`** on `>= 20 GiB` GPUs (`512` otherwise), ceiling **`2048`**; Lossless `flat_prefill_rows()` stays `MAX_PREFILL_CHUNK` (`256`, `0-ULP` bit-exact).
- **`kPfMoeMinRoutes` (`qwen4_wide_fast.hpp`):** Lowered `3584 → 3072` (matching `kXbPfMinRoutes=3072`), eliminating the `M=512, top_k=6` (`3,072` routes) UD-Q4_K_XL Speed-mode `WC` fallback cliff (`1,351–1,390 ms → 966 ms` even at `cap=512`, and `823 ms` at default `cap=1024` — **`1.64×` vs Wave-26Q!**).

---

## 2. Track B — Opt-In Adaptive Burst Prefill Chunking (`universal_server.py`)
- **Author:** Kimi K3.2 Flash `high` (`1m21s`) + Carbon Pro Auditor B (`0770405b`, `GO-WITH-FIXES`, P1-1/P2-1/P2-4/P2-5 applied).
- **Files:** `arcane/serve/universal_server.py`, `arcane/serve/test_universal_server.py`.
- **Tuning decision (Option A, backed by live 2×2 `6×1` matrix below):** `B70_WIDE_PREFILL_BURST_CHUNK` defaults to `self._prefill_chunk` (`512`) so multi-replica `6×1` swarms never suffer NVMe/ITL burst contention, while setting `B70_WIDE_PREFILL_BURST_CHUNK=1024` opts in for single-replica/low-concurrency pure-prefill bursts (automatically dropping to `512` whenever any uncancelled slot is decoding, and preserving `lcp_target` precedence).
- **Unit tests:** **`242/242` OK** (`196` `test_universal_server.py`, `12` `test_wide_telemetry.py`, `22` `test_prefill_quality_gate.py`, `12` `test_audit_windows_long_paths.py`).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat 48/48`, `xeb_flat 26/26`, `q4g_wide_s16 48/48`).
- **Paired Strict `#619` JSON Gate (`json_4k`, `json_8k`, `needle_8k_late` across 7 cells):** **`21/21` PASS** (`both_pass=20`, **`new_only_fail=0`**, `legacy_only_fail=1`, `exact_hash=20/21`, `coherence_bad=0`).
  *(Note: 3 `code_4k`/`math_4k` pairs truncated mid-CoT at `max_gen=80` in the initial run; re-checked at `max_gen=384` -> **`6/6 ok=True`**.)*

### 3.1 Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0`)
| Cell | `L` | `OFF` ms (`tok/s`) | `ON` ms (`tok/s`) | Speedup | VRAM |
|---|---:|---:|---:|---:|---:|
| **`gdn_xeb_p4k_bal_q8`** (`GDN_FAST` only) | `3,672` | `341.50` (`10,752.7`) | **`331.51` (`11,076.4` ATH!)** | **`1.0301×`** | `20.49 GiB` |
| **`gdn_q4g_p4k_bal_q8`** (`GDN_FAST` only) | `3,672` | `432.56` (`8,489.0`) | **`423.92` (`8,662.1` ATH!)** | **`1.0204×`** | `24.43 GiB` |
| **`gdn_xeb_wc8k_bal_q8`** (`GDN_FAST` only, `cap=1024`) | `7,343` | `750.02` (`9,790.4`) | **`735.87` (`9,978.6` ATH!)** | **`1.0192×`** | `21.32 GiB` |
| **`gdn_q4g_wc8k_bal_q8`** (`GDN_FAST` only, `cap=1024`) | `7,343` | `902.12` (`8,139.8`) | **`884.12` (`8,305.5` ATH!)** | **`1.0204×`** | `25.08 GiB` |
| **`gdn_xeb_p4k_bal_f16`** (`GDN_FAST` only, `f16` KV) | `3,672` | `354.25` (`10,365.7`) | **`344.90` (`10,646.5`)** | **`1.0271×`** | `20.40 GiB` |
| **`full_xeb_wc8k_bal_q8`** (`cap=512,gdn=0` → `1024,1`) | `7,343` | `882.69` (`8,318.9`) | **`736.75` (`9,966.7`)** | **`1.1981×`** | `21.32 GiB` |
| **`full_xeb_wc8k_spd_q8`** (`cap=512,gdn=0` → `1024,1`) | `7,343` | `839.79` (`8,743.9`) | **`701.27` (`10,470.9` ATH!)** | **`1.1975×`** | `21.32 GiB` |
| **`full_q4g_wc8k_bal_q8`** (`cap=512,gdn=0` → `1024,1`) | `7,343` | `1,032.81` (`7,109.7`) | **`884.41` (`8,302.7`)** | **`1.1678×`** | `25.08 GiB` |
| **`full_q4g_wc8k_spd_q8`** (`cap=512,gdn=0` → `1024,1`) | `7,343` | `965.54` (`7,605.0`) | **`823.27` (`8,919.3`)** | **`1.1728×`** | `25.08 GiB` |
| **`moe512_q4g_wc8k_spd`** (`kPfMoeMinRoutes=3072` + `GDN`) | `7,343` | `966.27` (`7,599.3`) | **`948.74` (`7,739.8`)** | **`1.0185×`** | `24.86 GiB` |

### 3.2 Full EOF `B70_PROF=1` (`GDN_FAST=0 → 1`)
- **`xeb_p4k_bal_q8`:** **`gdn_step 11.699 → 6.963 ms/step (1.680×, 5.4→9.0 GB/s)`**, launches `1338.5 → 1308.5 (-30)`, wall `170.546 → 166.227 ms/step`.
- **`q4g_p4k_bal_q8`:** **`gdn_step 11.731 → 6.951 ms/step (1.688×, 5.4→9.1 GB/s)`**, launches `2438.0 → 2408.0 (-30)`, wall `217.644 → 211.969 ms/step` (`gdn_step` is now smaller than `q4g` `gdn_out` `7.785 ms`!).

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | W26Q Baseline | W26R (`burst=1024` opt-in) | **W26R (`chunk=512` default)** |
|---|---|---|---|
| **`xeb_6x1_indep C=48`** | `794.0` out / `34,992.8` PF / `9,240/10,246` TTFT / `23.8` ITL p95 | `752.3` / `32,380.5` / `10,115/11,066` / `23.9` | **`810.8` (+2.1% ATH!) / `35,983.0` (+2.8% ATH!) / `8,837/9,826` (ATH!) / `23.7` (ATH!)** |
| **`q4g_6x1_indep C=48`** | `713.3` out / `30,477.4` PF / `10,400/11,514` TTFT / `23.5` ITL p95 | `639.7` / `26,078.9` / `12,446/13,635` / `56.5` | **`721.2` (+1.1% ATH!) / `30,728.8` (+0.8% ATH!) / `10,259/11,379` (ATH!) / `24.5`** |
| **`xeb_6x1_shared C=96`** | `1,896.4` out / `96,498.8` PF / `5,030/6,272` TTFT / `67.5` ITL p95 | `1,895.0` / `98,087.1` / `4,806/6,199` / `95.9` | **`1,838.5` / `99,647.1` (+3.3% ATH!) / `4,403/5,846` (-12.5% ATH!) / `90.6`** |
| **`q4g_6x1_shared C=96`** | `1,718.7` out / `86,919.2` PF / `5,093/6,658` TTFT / `87.5` ITL p95 | `1,772.2` (+3.1%) / `92,724.7` (+6.7%) / `4,946/6,495` / `82.7` | **`1,756.6` (+2.2%) / `90,457.6` (+4.1%) / `4,884/6,482` / `86.5`** |

---

## 5. Next Wave (Wave-26S) Leads
1. **`hc_combine` (`21.6–21.7 ms/step`, `554–556 GB/s`, `#1` bucket on BOTH `XeBit4` AND `Q4G` prefill!)**
2. **`UD-Q4_K_XL` `mtp_eh` (`10.7 ms/step`, `946` launches) + `mtp_layer` (`~4.3 ms/step`, `360` launches)** & **`gdn_out` (`7.785 ms`, `60` launches vs `30` on `XeBit4`)**
3. **C++ bug backlog:** `#611` (DeepSeek V4.1 MXFP4 down stripe), `#612` (Inkling wide Q8 vs Q4 KV handshake), `#614` (Dynamic Muse `--print-dispatch` DFlash-2 draft check).
