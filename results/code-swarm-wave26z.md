# Wave-26Z: FP16 `Q/K/V/out` GDN Chain (**`XEB 13,104 tok/s` FIRST >13K!**, **`Q4G 10,045` Bal FIRST >10K!**, **`7/7` ATHs!**), & `#631` Context-Room Default

- **Base commit:** `e678f751e3` (Wave-26Y)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `7452fd3c0ae38b780a791e37721b2578a1bca3d6e8ff069dc3cbe07d0b879b28` (`218 MiB`, `826 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26Y (`d3d43a8f...`):** `images=62 (+0)`, **`kernels=5166 (+4 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 15:52:42"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — FP16 `Q/K/V/out` GDN Prefill Chain (`B70_QWEN4_GDN_STEP_V2=1`)
- **Author:** Claude Opus 5.6 `high` (**36-for-36**, `15m22s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`9856ca48`) — **`GO`** (`0` P0, `0` P1, `5` minor non-blocking P2 notes; verified all 5 new kernels `spill=0, priv=0, scratch=0, thread_buffer=False` via `arcane_zeinfo.py`).
- **Files:** `arcane/src/models/qwen4_gdn_prefill_fast.hpp`, `arcane/src/models/qwen4_gdn_step_fast.hpp` (new, `#ifndef B70_XE_LPG`, included only by `qwen4_graph.hpp`), `arcane/src/models/qwen4_graph.hpp`. **`0` extra permanent VRAM**, `B70_QWEN4_GDN_STEP_V2=0` fallback preserved, strictly excluded from `Lossless` and `verify_mode_on()`.
- **Root cause:** `gdn_step` moved ~95 MB of FP32 `Q/K/V/out` per launch (`151 µs` just copying); switching those 4 buffers to FP16 (with exact IEEE `±65504` clamp preserving `±0`/subnormals/`±Inf`/`NaN`) halves DRAM traffic across both `conv1d`, `gdn_step`, and `gdn_norm_sig`.
- **Accuracy (non-bit-identical; fallback `=0` retained):** vs FP64 ref (`M=1839`), old `4.2e-4` → new `5.1e-4`; INT8 out error `1.3365e-2 → 1.3372e-2`; NaN/Inf identical positions; `25/25` determinism; `qwen4_tu.cpp` `-fsyntax-only` RC=0 (B70 & Xe-LPG); `33/33` `#606` guards OK.

## 2. Track B — Omitted `max_tokens` / `num_predict` Defaults to Context Room (`Fixes #631`)
- **Author:** Kimi K3.2 Flash `high` (`4m45s`) + Carbon Pro Auditor B (`f6009d2f`, **`GO`**, `0` P0, `0` P1, minor informational P2 notes).
- **Files:** `arcane/serve/universal_server.py` (`+2/-1` at line `10047-10048`: `512` → `_MAX_GENERATION_TOKENS`, bounded downstream by `_generation_room`), `arcane/serve/test_generation_default_631.py` (`13` new tests).
- **Tests:** **`635/635`** `arcane/serve` tests OK (5 pre-existing skips) + **`40/40`** `arcane/tests` OK + **`33/33`** `#606` guards OK.
- **Release tag check:** confirmed `arcane-v2.4-universal` (`ad86889396`, `universal_server.py:9416`) still carried the `512` default.

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`, full raw outputs retained in `code-swarm-wave26z.json`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat`, `xeb_flat`, `q4g_wide_s16`).
- **Paired Strict `#619` Quality Gate (`30` rows, `GDN_STEP_V2 0 vs 1`, via `parse_g_transcript`):**
  - `json strict 17->17/18`, **`new_only_fail=0`**, **`legacy_only_fail=0`**, `ret=18->18`, **`exact_hash=15/18`**, `text same=0/12` (`coh_bad=0`), `all_same=False` (expected non-bit-identical FP16 I/O tradeoff; `3/3` Lossless controls exact, `B70_QWEN4_GDN_STEP_V2=0` fallback preserved).
  - Failure record(s): `xeb_flat_spd_q8/json_4k`: off=`False` (`json_parse`), on=`False` (`json_parse`), on_text='```json\n{"service":"arc-router","ticket":"INC-4821","checksum":"A7F3C9","count":17,"status":"degraded"}\n```'.

### 3.1 Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_GDN_STEP_V2`, `--spec 0`, **`7/7` ATHs!**)
| Cell | `L` | `OFF` ms (`tok/s`) | **`ON` ms (`tok/s`)** | Speedup | VRAM |
|---|---:|---:|---:|---:|---:|
| **`xeb_p4k_bal_q8`** | `3,676` | `301.92` (`12,175.4`) | **`293.07` (`12,543.2` ATH!)** | **`1.0302×`** | `20.49 GiB` |
| **`xeb_p4k_spd_q8`** | `3,676` | `288.50` (`12,741.8`) | **`280.53` (`13,103.9` ATH!)** | **`1.0284×`** | `20.49 GiB` |
| **`xeb_wc8k_bal_q8`** | `7,352` | `696.09` (`10,561.9`) | **`679.97` (`10,812.2` ATH!)** | **`1.0237×`** | `21.32 GiB` |
| **`q4g_p4k_bal_q8`** | `3,676` | `373.20` (`9,850.0`) | **`365.95` (`10,045.2` ATH!)** | **`1.0198×`** | `24.43 GiB` |
| **`q4g_p4k_spd_q8`** | `3,676` | `346.32` (`10,614.5`) | **`338.45` (`10,861.1` ATH!)** | **`1.0232×`** | `24.43 GiB` |
| **`q4g_wc8k_bal_q8`** | `7,352` | `841.95` (`8,732.1`) | **`825.28` (`8,908.5` ATH!)** | **`1.0202×`** | `25.08 GiB` |
| **`q4g_wc8k_spd_q8`** | `7,352` | `785.27` (`9,362.4`) | **`767.65` (`9,577.3` ATH!)** | **`1.0230×`** | `25.08 GiB` |

### 3.2 Direct-EOF `B70_PROF=1` (`p4k_bal_q8`, `3,676` tok, `steps=2`, `33` lines each)
| Model | `wall` ms/step | `gdn_step` (`GB/s`) | `gdn_conv1d` (`GB/s`) | `gdn_norm_sig` (`GB/s`) |
|---|---:|---:|---:|---:|
| **`Q4G` `0 → 1`** | `181.960 →` **`177.664` (`-4.296 ms`)** | `7.061 →` **`4.598`** (`1.536×`, `9→14`) | `4.819 →` **`3.220`** (`1.497×`, `751→1124`) | `3.858 →` **`3.212`** (`1.201×`, `410→492`) |
| **`XEB` `0 → 1`** | `153.489 →` **`149.843` (`-3.646 ms`, FIRST <150!)** | `7.120 →` **`4.639`** (`1.535×`, `9→14`) | `5.034 →` **`3.435`** (`1.466×`, `719→1054`) | `4.144 →` **`3.759`** (`1.102×`, `382→420`) |

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)
| Cell | Prompt (`hit %`) | Out tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms |
|---|---|---:|---:|---:|---:|
| **`xeb_6x1_shared`** | `7317` (`74.3%`) | **`1922.3`** | **`101539.7`** | **`4351 / 5703`** | `23.4 / 79.9` |
| **`xeb_6x1_indep`** | `7584` (`0.0%`) | **`831.7`** | **`37774.3`** | **`8406 / 9485`** | `20.8 / 23.2` |
| **`q4g_6x1_shared`** | `7317` (`77.0%`) | **`1903.0`** | **`105028.2`** | **`4632 / 6051`** | `25.1 / 67.2` |
| **`q4g_6x1_indep`** | `7584` (`0.0%`) | **`754.7`** | **`33046.8`** | **`9517 / 10651`** | `21.4 / 26.3` |

---

## 5. Next Wave (Wave-27A)
- **Track A (`qwen4_tu.o`):** **`#632`** (wide Qwen4 DFlash-2 `Q4_0_P` trunk DPAS with shared weight tiles across multi-slot batches — deterministic sum order, no atomic split-K), OR fallback **`hc_down_inject` `32×32` tile** (`7.09–7.16 ms/step` across BOTH `XEB` & `Q4G`).
- **Track B (pure host/Python/docs):** top open issue from fresh GitHub check (`#635`/`#634`/`#618`/`#606`/`#604`).
