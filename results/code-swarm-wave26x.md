# Wave-26X: Swapped-Operand `hc_up`/`hc_down_inject` (**100% Bit-Identical**, `7/7` ATHs — **`XEB 12,035/12,571 tok/s`**, **`806.3` out / `35,659` PF `6×1` indep!**), & `#620`/`#622` Host Fixes

- **Base commit:** `6ac0723837` (Wave-26W)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `660a903ce32de644c7ef824c124d6bf9a5089953fab42d4a77251ba81b2bcf7f` (`218 MiB`, `831 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26W (`c75043bb...`):** `images=62 (+0)`, **`kernels=5162 (+4 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 13:56:15"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Swapped-Operand DPAS `hc_up` & `hc_down_inject` (`B70_QWEN4_HC_SWAP=1`)
- **Author:** Claude Opus 5.6 `high` (**34-for-34**, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`f244c4ab`) — **`GO`** (`0` P0, `0` P1, `6` minor non-blocking P2 notes).
- **Files:** `arcane/src/models/qwen4_hc_swap_fast.hpp` (new, 440 lines), `arcane/src/models/qwen4_graph.hpp` (`+11/-6`; only new `#include` is `qwen4_hc_swap_fast.hpp`, included exclusively by `qwen4_tu.cpp` -> **1-TU `qwen4_tu.o`**). `qwen4_hc_int8_prefill_fast.hpp` untouched (`B70_QWEN4_HC_SWAP=0` fallback).
- **Mechanism:** Swaps DPAS operands so weights are plain row loads with next block in flight while activations load through SLM once per work-group, preserving exact FP arithmetic order (**100% bit-identical** vs Wave-26O, `0` extra VRAM, excluded from `Lossless` and `verify_mode_on()`). `down` retains Wave-26O for `M <= 768`.
- **Card-4 standalone (`M=2048`):** `hc_up` `Q4G 1.32×`, `XEB 1.13×`; `hc_down_inject` `1.15×` both; `256/256` bit-identical across 13 row counts × 6 datasets; `20/20` determinism; `4/4` kernels `grf=128, spill=0, priv=0, tb=0`.

## 2. Track B — Exact JSON Whitespace/Hash & Windows Long-Path Audit (`Fixes #620`, `Fixes #622`)
- **Author:** Kimi K3.2 Flash `high` (`2m58s`) + Carbon Pro Auditor B (`e7a1a527`, **`GO`**, `0` P0, `0` P1, `4` minor non-blocking P2 notes).
- **`#620` (`arcane/benchmarks/prefill_quality_gate.py`, `test_prefill_quality_gate.py`):** Preserves exact post-`</think>` suffix verbatim in `final_content` and `content_sha256`; trims only RFC 8259 `' \t\n\r'` for parsing/fence detection.
- **`#622` (`tools/audit_windows_long_paths.py`, `test_audit_windows_long_paths.py`):** UTF-16 code-unit counting (`errors="surrogatepass"`), non-splitting `_truncate_utf16`, 28 reserved Win32 stems incl. `COM¹..³`/`LPT¹..³` checked before first dot and re-checked after truncation/collision suffix.
- **Tests:** **`43/43 OK`** (`test_prefill_quality_gate.py` + `test_audit_windows_long_paths.py`) and **`33/33 OK`** (`test_w26i_prefill_fusion_guards.py`).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat`, `xeb_flat`, `q4g_wide_s16`).
- **Paired Strict `#619` Quality Gate (`30` rows: `Q4G` & `XEB` × `18` chat-JSON + `12` code/math@384, `0` vs `1`):**
  - `json strict 17->17/18`, `new_only_fail=0`, `legacy_only_fail=0`, **`exact_hash=18/18`**, **`text same=12/12`**, `coh_bad=0`, **`all_same=True`**.
  - Raw failure record(s): `xeb_flat_spd_q8/json_4k`: off=`False` (`json_parse`), on=`False` (`json_parse`), same=`True`, text='```json\n{"service":"arc-router","ticket":"INC-4821","checksum":"A7F3C9","count":17,"status":"degraded"}\n```'.

### 3.1 Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_HC_SWAP`, `--spec 0`, **`7/7` ATHs!**)
| Cell | `L` | `OFF` ms (`tok/s`) | **`ON` ms (`tok/s`)** | Speedup | VRAM |
|---|---:|---:|---:|---:|---:|
| **`xeb_p4k_bal_q8`** | `3,676` | `309.08` (`11,893.5`) | **`305.44` (`12,035.2` ATH!)** | **`1.0119×`** | `20.49 GiB` |
| **`xeb_p4k_spd_q8`** | `3,676` | `295.68` (`12,432.6`) | **`292.41` (`12,571.4` ATH!)** | **`1.0112×`** | `20.49 GiB` |
| **`xeb_wc8k_bal_q8`** | `7,352` | `711.27` (`10,336.4`) | **`703.74` (`10,447.0` ATH!)** | **`1.0107×`** | `21.32 GiB` |
| **`q4g_p4k_bal_q8`** | `3,676` | `377.74` (`9,731.6`) | **`373.17` (`9,850.7` ATH!)** | **`1.0122×`** | `24.43 GiB` |
| **`q4g_p4k_spd_q8`** | `3,676` | `350.71` (`10,481.7`) | **`345.97` (`10,625.2` ATH!)** | **`1.0137×`** | `24.43 GiB` |
| **`q4g_wc8k_bal_q8`** | `7,352` | `849.45` (`8,655.0`) | **`842.03` (`8,731.3` ATH!)** | **`1.0088×`** | `25.08 GiB` |
| **`q4g_wc8k_spd_q8`** | `7,352` | `791.18` (`9,292.4`) | **`785.27` (`9,362.4` ATH!)** | **`1.0075×`** | `25.08 GiB` |

### 3.2 Direct-EOF `B70_PROF=1` (`p4k_bal_q8`, `3,676` tok, `steps=2`, `33` lines each)
| Model | `wall` ms/step | `hc_up` ms/step (`GB/s`) | `hc_down_inject` ms/step (`GB/s`) | Top Remaining Buckets (`ON`) |
|---|---:|---:|---:|---|
| **`Q4G` `0 → 1`** | `184.967 →` **`182.664` (`-2.303 ms`)** | `11.250 →` **`8.692`** (`1.294×`, `283.6→367.1`) | `8.113 →` **`7.235`** (`1.121×`, `170.9→191.7`) | `moe_gate_up 36.78`, `moe_down 26.85`, `gdn_qkv_gate 18.68`, `gdn_step 7.15` |
| **`XEB` `0 → 1`** | `154.977 →` **`152.976` (`-2.001 ms`)** | `10.305 →` **`9.170`** (`1.124×`, `309.6→348.0`) | `8.120 →` **`7.096`** (`1.144×`, `170.8→195.4`) | `moe_gate_up 23.30`, `moe_down 20.05`, `gdn_qkv_gate 13.67`, `gdn_step 7.12` |

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)
| Cell | Prompt (`hit %`) | Out tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms |
|---|---|---:|---:|---:|---:|
| **`xeb_6x1_shared`** | `7316` (`76.1%`) | **`1952.5`** | **`103445.5`** | **`4325 / 5609`** | `23.4 / 66.7` |
| **`xeb_6x1_indep`** | `7541` (`0.0%`) | **`806.3`** | **`35659.2`** | **`8463 / 9573`** | `20.8 / 24.0` |
| **`q4g_6x1_shared`** | `7316` (`75.2%`) | **`1829.3`** | **`96636.7`** | **`4630 / 6139`** | `25.0 / 93.3` |
| **`q4g_6x1_indep`** | `7541` (`0.0%`) | **`735.7`** | **`31927.8`** | **`9587 / 10769`** | `21.3 / 26.3` |

---

## 5. Next Wave (Wave-26Y)
- **Track A (`qwen4_tu.o`):** **`XeBit4` `moe_down` (`20.05 ms`, only `288.6 GB/s`!) + `moe_gate_up` (`23.30 ms`) = `43.35 ms/step` (`28.3%` of `XEB` wall!)** in `qwen4_xebit4_prefill_fast.hpp` (or cross-format `gdn_step` `7.1 ms` / `hc_down_inject` `32×32` tile).
- **Track B (pure Python/docs):** **`#627`** (flat-vs-WC first-token assembly helper + CPU/mock regression tests) + **`#630`** (reconcile Wave-26W markdown label attribution cleanly without touching historical JSON evidence).
