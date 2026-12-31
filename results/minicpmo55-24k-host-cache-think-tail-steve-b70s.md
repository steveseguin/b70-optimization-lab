# `[steve-b70s-minicpmo-24k-host-cache-fix]` — `qwen35` / `qwen35moe` Pre-`<think>` Host-Cache Cut

- **Date (UTC):** 2026-12-31
- **Host:** `steve-b70s` — `4× Intel Arc Pro B70` (`BMG-G31`, `23:00.0`, `27:00.0`, `43:00.0`, `47:00.0`, isolated Card 0 via `ONEAPI_DEVICE_SELECTOR=level_zero:0`), `115 GiB` RAM, `icpx 2026.3.0`, `ocloc 26.44.40734.11`, Level Zero `1.18.40734+11`.
- **Models:** `opus=claude-opus-5-6(high,impl) kimi=k3.2-flash(high,tests+ro-audit) astra=gpt-6.3-astra(xhigh,ro-audit-v1+v2) carbon=paused(credit-directive)`
- **Scope:** 1-TU (`qwen35_tu.o`) — created `arcane/src/models/qwen35_host_cache_policy.hpp` and updated `arcane/src/models/qwen35_graph.hpp`; zero edits to `hc_glue.hpp`, `xe2_host_cache.hpp`, `universal_server.py`, or `b70_engine.cpp`; `0` new `getenv()` calls.
- **Dense `qwen35` Bonus:** **YES** — `Qwen 3.8 27B` (`arch=qwen35`) shares `Qwen35Graph` (`qwen35_graph.hpp`) and `QWEN35_ARCHS` think-tail chat formatting in `universal_server.py`, so this fix covers both `qwen35` and `qwen35moe`.
- **Binary v2 (dual-installed `arcane/build/b70_engine` + `.local/bin/b70_engine`):** `9cc76f5643144dd5f1b516d367b5adcea5566e236e628a8588b549731b74bb0d` (baseline `0cd792b3…`), `.ze_info (76, 6590, 19, 17, 42)`, `new_or_changed == []`, `dmesg 2→2 (DIFF=0, TOTAL_NEW_GPU_FAULTS=0)`.

## Root Cause

`universal_server.py` (`format_chat_segments`) appends a transient think tail to every `QWEN35_ARCHS` generation prompt — `<think>\n\n</think>\n\n` (`enable_thinking=False`, MiniCPM-o 5.5 GPT-2 IDs `[248068, 271, 248069, 271]`) or `<think>\n` (`enable_thinking=True`, `[248068, 198]`) — and strips it when rendering prior assistant turns. `Qwen35Graph` previously delegated directly to `hc_glue::prefill(...)` with no pre-`<think>` boundary cut, so every multi-turn prompt missed cached snapshots (`0.0%` hit rate) despite allocating host RAM.

Because MiniCPM-o 5.5 uses GPT-2 byte-BPE with double-newline token `271` (`"\xC4\x8A\xC4\x8A"`), `qwen35_host_cache_policy.hpp` scans both `newline` and `newline2` and matches 17 empty-think-tail patterns (lengths `1..6`, longest first), rejecting non-empty `<think>foo</think>\n\n` and failing closed on malformed or cross-type duplicate GGUF metadata keys.

## Live Card-0 Results (`MiniCPM-o-5_5-Q4_K_M.gguf`)

### Baseline Repro (Unmodified `0cd792b3…`, `HC=2048`, `q8_0`, `balanced`, `ctx=32768`)

| Mode | Turn | Prompt tok | Restored | TTFT (ms) | Notes |
|---|---:|---:|---:|---:|---|
| `think=0` | T1 / T2 / T3 | 26,329 / 26,367 / 26,406 | 0 / **0** / 0 | 6,931.21 / **6,956.06** / 6,960.66 | `lcp12=26325` (`tail_len=4`) |
| `think=1` | T1 / T2 / T3 | 26,327 / 26,365 / 26,404 | 0 / **0** / 0 | 6,892.92 / **6,991.93** / 7,016.98 | `lcp12=26325` (`tail_len=2`) |

### v2 Fixed (`9cc76f56…`, Card 0, `dmesg 2→2 DIFF=0`)

| Suite | Mode | Turn | Prompt tok | Restored (%) | Latency (ms) | Speedup vs T1 | Parity vs `HC=0` |
|---|---|---|---:|---:|---:|---:|:---:|
| `bal_q8_24k_hc2048` | `think=0` | T1 | 26,329 | 0 (0.00%) | 7,079.31 | 1.00× | YES |
| `bal_q8_24k_hc2048` | `think=0` | T2 | 26,367 | **26,325 (99.84%)** | **443.13** | **15.98×** | YES |
| `bal_q8_24k_hc2048` | `think=0` | T3 | 26,406 | **26,363 (99.84%)** | **477.44** | **14.83×** | YES |
| `bal_q8_24k_hc2048` | `think=0` | T2 retry (`#817 c1`) | 26,367 | **26,367 (100.00%)** | **24.36** | 290.6× | YES |
| `bal_q8_24k_hc2048` | `think=1` | T1 / T2 | 26,327 / 26,365 | 0 / **26,363 (99.99%)** | 6,923.29 / **216.50** | **31.98×** | YES / YES |
| `bal_q8_24k_hc1024` | `think=0` | T1 / T2 / T3 | 26,329 / 26,367 / 26,406 | 0 / **26,325 (99.84%)** / **26,363 (99.84%)** | 7,073.20 / **491.17** / **476.71** | **14.40×** / **14.84×** | YES / YES / YES |
| `bal_q8_24k_hc1024` | `think=1` | T1 / T2 | 26,327 / 26,365 | 0 / **26,325 (99.85%)** | 6,937.29 / **472.72** | **14.68×** | YES / YES |
| `lossless_f16_4k_hc1024` | `think=0` | T1 / T2 | 4,289 / 4,327 | 0 / **4,285 (99.03%)** | 1,750.02 / **223.02** | **7.85×** | YES / YES |
| `lossless_f16_4k_hc1024` | `think=1` | T1 / T2 | 4,287 / 4,325 | **4,285 (99.95%)** / **4,323 (99.95%)** | **95.16** / **95.49** | 18.4× vs cold | YES / YES |
| `http_24k` (`/v1/chat/completions`) | `think=0` | T1 / T2 | 26,329 / 26,367 | 0 / **26,325 (99.84%)** | 7,494.82 / **1,014.85** (E2E) | **7.39× E2E** | — |
| `vis_448_ocr` (`448×448` PNG) | `think=0` | VIS / TXT T2 | `vis_rows=64` / 797 | bypassed / **773 (96.99%)** | 418.84 / 288.10 (E2E) | — | — |

*(Note: under `HC=1024`, `T2_retry` after `T3` was evicted by LRU as expected since 1,024 MiB holds 3 × 26.3K snapshots; `parity=True`. On HTTP, `X-Arcane-Prefix-Restored` is emitted when `X-Arcane-Session` is supplied, and `usage.prompt_tokens_details.cached_tokens` always reports restored tokens.)*

## Pure-FP32 Boundary & Lossless Geometry Disclosure

Following Wave `#817` (`lfm3_graph.hpp`) precedent, splitting at `derived_cut` changes final-chunk `M` on cold prefill (e.g., `36 → 32+4`, `68 → 64+4`).

- With `M`-dependent accelerators disabled (`B70_FA_XMX=0 B70_FLASH_DECODE=0 B70_GQA_SPLITK=0 B70_XMX_PREFILL=0 B70_QWEN35_GDN_SLM_PREFILL=0`): **`cold36_32p4` (`exact_24tok=True, first_diff=-1`)** and **`cold68_64p4` (`exact_24tok=True, first_diff=-1`)**.
- Under default `M`-dependent accelerators (`FA_XMX`/`FLASH_DECODE`/`GQA_SPLITK`/`XMX_PREFILL`), true-cold `36`/`68` boundary prompts diverged at later tokens (`first_diff=11/22` with `B70_FA_XMX=1`; `first_diff=5/22` with `B70_FA_XMX=0`), confirming Codex Astra's static diagnosis; `lossless_f16_4k` achieved `4/4` exact 24-token parity vs `HC=0` and `99.03%–99.95%` warm hits.

## Static & CPU Gates

- `arcane/tests/test_qwen35_host_cache_think_tail_cpu.cpp`: **`22/22 PASS`** (ASan+UBSan and `setarch x86_64 -R` TSan; includes cross-type dup keys, dirty-state entry, `CutGuard`/`FutureGuard` throws, JSON mode, `#817 c1` negative control, final-snapshot cancel).
- `test_lfm3_host_cache_think_tail_cpu.cpp` & `test_issue811_host_cache_protection_cpu.cpp`: **PASS** (ASan+UBSan and TSan).
- `test_minicpmo55_stage3a_cpu.py` (`5/5`), `test_minicpmo_w75m5l_contracts_cpu.py` (`4/4`), `test_minicpmo_w75m5m_slice_cache_wiring_cpu.py` (`33/33`), `test_minicpmo_w75m5k_hc_key_cpu.py` (`1/1`).
- `arcane_kernel_gate.py env-check --strict-allowlist`: `ok=true`, `0` getenv, `0` violations.
- `tools/analyze_arcane_tu_coupling.py --check`: `Boundary violations (0)`. `git diff --check`: clean.

## Dual Read-Only Audits

- **Kimi K3.2 Flash (`high`):** `LGTM with minor notes` (`0 P0, 0 P1, 4 P2` — all 4 addressed in v2).
- **Codex Astra 6.3 (`xhigh`) v1:** `BLOCK` (`0 P0, 1 P1, 4 P2`). **v2:** verified all 4 v1 P2s fixed; `0 P0`, `1 P1` (policy/owner-approval note on Wave `#817` Lossless cold chunk-geometry default), `1 P2` (test-only empty-input `CutGuard` placement — fixed post-audit, re-ran ASan+UBSan+TSan, zero production C++ edits) + env-var name note (`B70_QWEN35_GDN_SLM_PREFILL=0` re-verified `exact_24tok=True`).
- **Gemini 4 Carbon Pro:** `paused(credit-directive)`.
