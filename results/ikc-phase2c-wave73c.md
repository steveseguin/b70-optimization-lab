# Wave-73C — IKC Phase 2C Receipt

**Date (UTC):** 2026-12-29 · **Host:** `steve-TURIND8-2L2T` (6× Arc Pro B70, Card 4 = `0000:a3:00.0`, 15 GiB RAM + 35 GiB swap)  
**Base Commit:** `08dc11a1c7` · **Compiler:** `icpx 2026.1.1` · **AOT ocloc:** `26.44.40734.8` (IGC `2.43.9`) · **System NEO:** `26.22.38646.7`  
**models:** `opus=W73C kimi=W73C astra=W73C carbon=W73C`  
**playbook:** `no-change(IKC Phase 2C env/mutable allowlist retirement 12->0 / 2->0, GemvPlan+Dsv41Plan extraction, Astra 0/9/4 fixes)`

## Summary

IKC Phase 2C retired **both** kernel-purity allowlists to **`0 / 0`** (`kernel_gate_env_allowlist.json` `"headers": []`, `kernel_gate_mutable_state_allowlist.json` `"sites": []`; `env-check --strict-allowlist` **and** `--no-allowlist` return `ok: true, scanned=65, total_env_headers=0, direct_getenv=0, direct_any=0, transitive_only=0, mutable_sites=0, violations=[], stale_allowlist=[]`). All `11` remaining `xe2_dsv41_*` headers plus `xe2_gemv.hpp` (23 env flags + 2 mutable scratch pools) were hoisted **in place** via new env-free/SYCL-free runtime headers (`dsv41_ep_types`, `dsv41_plan_types`, `dsv41_plan_config`, `xmx_scratch_pool`, `moe_scratch_pool`, `gemv_plan_runtime`). All **11** actionable Codex Astra 6.3 `xhigh` findings (`BLOCK 0/9/4`; `P2-1` and `P2-2` documented below) were fixed and verified before the build. Unified `build.sh` passed `.ze_info --baseline` (**`+0/+0/+0`**, `71/6423` with `+2` incoming Wave-P2A `fork_slot_kv` kernels, `6/19/31`, `new_or_changed=[]`), and live Card-4 verification confirmed exact Phase 0c `TOKENS` SHA-256 parity across **5/5** model families (`dense`, `qwen4`, `inkling2`, `muse_glimmer`, `mla_moe`) plus **5/5** env-toggle rollback smokes (`prof_lines=0`, **`TOTAL_NEW_GPU_FAULTS=0`**, **`TOTAL_NEW_JOURNAL_ERRORS=0`**).

- **Stage 3A hold preserved:** `0/21` `xe2_dsv41_*` headers demoted (held pending Stage 3A Hy4.1 reuse inventory).
- **Video isolation preserved:** `0` edits under `arcane/include/kernels/video/`; `arcane_ltx25` and `arcane_minimax_h3` remain byte-identical to Wave-72 / `v2.8`, and `arcane_tokenizer` (`e3fac7e6…`) remains byte-identical to Wave-72 / 73A / 73B (differs from `v2.8` / Phase 0c `79456a42…`).
- **Publication boundary preserved:** Zero external IKC publication.

## 1. Track 73C-1, Track 73C-2 & Shared Prelude Changes

- **Shared Prelude:** Added env-free/SYCL-free `arcane/include/runtime/{dsv41_ep_types,dsv41_plan_types,dsv41_plan_config,xmx_scratch_pool,moe_scratch_pool,gemv_plan_runtime}.hpp` (`MIT-0`); hardened `xmx_scratch_pool` and `moe_scratch_pool` with per-queue `unique_ptr<Entry>` keyed by `up->q == q`, `drain_and_free()`, and safe dtors; extended `kernel_plan_{types,config}.hpp` with `GemvPlan` (23 latched readers + `gemv_plan()`).
- **Track 73C-1 (Claude Opus 5.6):** Cleared `xe2_gemv.hpp` (all 23 env vars, both mutable pools, transitive env/`gguf.hpp` includes), `xe2_dsv41_lossless_q5k.hpp`, `xe2_dsv41_lossless_shexp.hpp`, and `xe2_dsv41_woa_strided.hpp` **in place**; wired `gemv_runtime_plan()` / `dsv41_plan()` across all owned model graphs and tests.
- **Track 73C-2 (Kimi K3.2 Flash):** Cleared `8` `xe2_dsv41_*` headers (`mla_fast`, transitive `mla_v4`, `mla_qtile`, `iquant_moe_dpas`, `lossless_q6k`, `lossless_q8_0`, `mxfp4`, `mxfp4_moe`) **in place**; wired `dsv41_plan()` into `deepseek41_graph.hpp` and `deepseek41_dspark.hpp`; added CI-registered `arcane/tests/test_ikc_phase2c_plan_config_cpu.cpp`.
- **Convergence & Retirement:** Wired remaining `deepseek41_graph.hpp`, `deepseek41_bf16_dense.hpp`, `deepseek41_prefill_fast.hpp`, and standalone tests; retired `kernel_gate_env_allowlist.json` (`"headers": []`) and `kernel_gate_mutable_state_allowlist.json` (`"sites": []`).

## 2. Astra 6.3 `xhigh` Pre-Build Audit (`BLOCK 0/9/4` → 11 Fixed, 2 Documented)

Static comparison confirmed `65/0/0/0/0` scan, `[]`/`[]` allowlists, `0/21` DSV41 demotions, `0` video edits, `0` device arithmetic changes, EP layout `832 B` aligned 64, and all 23 GEMV + 22 DSV env spellings/defaults intact.

- **Fixed (11):**
  - **P1-1:** Threaded `const Dsv41Plan&` through `attend_and_update_window_tiled` (`xe2_dsv41_lossless_mla_fast.hpp`), `deepseek41_graph.hpp:7244`, and `test_dsv41_w22i_lossless_mla_v3_gpu.cpp:184-189`.
  - **P1-2:** Wrapped `lut_stage` in `std::unique_ptr<std::vector<uint32_t>>` with `submitted`/`drained` leak-on-unconfirmed-DMA guard (`xe2_dsv41_iquant_moe_dpas.hpp:1644-1668`).
  - **P1-3:** Added `-Iarcane/include/runtime` to `.github/workflows/repository-hygiene.yml:228,283,310`.
  - **P1-4:** Added `#include "dsv41_plan_config.hpp"` and forwarded `dsv41_plan()` / `ws.apply_plan()` in rollback tests (`w22b`, `w22e`, `w22c`, `w22m`, `w22j`, `w22k`, `w23f`).
  - **P1-5:** Forwarded `dsv41_plan()` into `try_launch_dsv41_lossless_q5k_multi_row` and `try_launch_dsv41_lossless_dual_shexp` in `test_dsv41_w22l_q5k_shexp_decode_gpu.cpp`.
  - **P1-6:** Added `#include "gemv_plan_runtime.hpp"` and passed `gemv_runtime_plan()` inside `VerifyScope` in `test_dsv41_w20h_prefill_gpu.cpp`, `test_dsv41_w20q_dspark_q5k_gpu.cpp`, and all 7 `VerifyScope` `launch_gemm` sites in `test_muse_2d_q8p_int8_gpu.cpp` (`:257`, `:333`, plus `:566`, `:625`, `:638`, `:656`, `:932` folded after Carbon Pro DoD audit; `:253` `long_rows` also updated).
  - **P1-7:** Extracted `Dsv41MoeDpasWorkspace::compute_total_bytes()` so `allocate(std::nullptr_t, ...)` never instantiates `d->alloc_dev` on `int`; added direct `dsv41_ep.hpp` and `platform.hpp` includes to `test_dsv41_w20m_iq1m_m512_gpu.cpp`.
  - **P1-8:** Added direct includes to `xe_lpg_gemma_dispatch.hpp` and `test_xe_lpg_qwen4_expert.cpp`.
  - **P1-9:** Updated `MLA_FAST_SHA256` pin (`5e08a89f99adc7671ee441cf1604f773f8c39b329415d0e03fa31e3d8971ff8d`, env-free `Dsv41Plan` hoist; zero device arithmetic changes per Astra audit) in `test_dsv41_w46/48/49_cpu.py`; added optional `ep_types_text` in `w46` `check_track_a` for relocated `EpMxRows::kMinM`.
  - **P2-3:** Threaded `const Dsv41Plan&` into `run_mxfp4_moe_bank_inline` (`xe2_dsv41_mxfp4_moe.hpp`, `deepseek41_graph.hpp:7809`, `test_dsv41_w23f`).
  - **P2-4:** Extended `test_ikc_phase2c_plan_config_cpu.cpp` to exercise real nested `b70::VerifyScope` and `qtile_detail::resolve_qtile_arm()` (`-Iarcane/include/runtime -Iarcane/include/kernels/attention` in CI).
- **Documented Notes (2, non-blocking / inherited):**
  - **P2-1:** First construction of `GemvPlan` / `Dsv41Plan` latches all latched switches at once rather than lazily per kernel specialization; explicitly verified in `test_ikc_phase2c_plan_config_cpu.cpp`.
  - **P2-2:** Inherited same-queue concurrent submission risk in `xmx_scratch_pool` / `moe_scratch_pool` / `qwen4_graph.hpp:7145-7150` (locks release before queue submit); safe under the engine's existing single-submitter-per-queue ownership contract.

## 3. Build & `.ze_info` Baseline Gate

| Binary | SHA-256 | Images / Kernels | Spills / Priv / TB | vs Wave-73B / `v2.8` |
| --- | --- | --- | --- | --- |
| `b70_engine` (`arcane`) | `1f47c2d6…71fb398b` | `71 / 6423` (`+2` Wave-P2A) | `6 / 19 / 31` (`+0/+0/+0`) | `new_or_changed=[]` (dual-installed) |
| `arcane_ltx25` | `b5f584fb…a38112b` | `59 / 59` | `0 / 0 / 0` | Byte-identical to Wave-72 / `v2.8` |
| `arcane_minimax_h3` | `cdc3ee89…b1635ef` | `56 / 56` | `0 / 0 / 0` | Byte-identical to Wave-72 / `v2.8` |
| `arcane_tokenizer` | `e3fac7e6…c3d99d` | host | — | Byte-identical to Wave-72 / 73A / 73B (vs `v2.8` `79456a42…`) |

## 4. Card-4 Live GPU Verification (`systemd-run --user --scope`, `--card 4`, `mode=lossless --kv f16`, `B70_PROF=0`)

| Family | Baseline (`W73B`) | Candidate (`W73C`) | `TOKENS` SHA-256 | Status |
| --- | --- | --- | --- | --- |
| **`dense`** (`MiniCPM5-2B`) | `178.61 tok/s` (`0` lines) | `178.98 tok/s` (`0` lines) | `75e33eabdad8…` (exact == Base & Phase 0c) | PASS |
| **`qwen4`** (`XeBit4 + DBlaze-FT`) | `234.97 tok/s` (`0` lines) | `240.53 tok/s` (`0` lines) | `245b03662ed7…` (exact == Base & Phase 0c) | PASS |
| **`inkling2`** (`UD-IQ4_XS + dflash2`) | `107.21 tok/s` (`0` lines) | `108.93 tok/s` (`0` lines) | `83cbd502fc31…` (exact == Base & Phase 0c) | PASS |
| **`muse_glimmer`** (`30B Q4_K + dflash`) | `78.51 tok/s` (`0` lines) | `79.76 tok/s` (`0` lines) | `a6c741b95331…` (exact == Base & Phase 0c) | PASS |
| **`mla_moe`** (`GLM-4.7-Flash`) | `100.15 tok/s` (`0` lines) | `100.09 tok/s` (`0` lines) | `0eae37e6d027…` (exact == Base & Phase 0c) | PASS |

- **Env-toggle rollback smokes (`--gen 16`, `prof_lines=0`):**
  - `dense_esimd_decode0`: `188.22 tok/s`, `sha=1be957d29a9b`, `rc=0`
  - `qwen4_xmx_prefill0`: `219.06 tok/s`, `sha=24279fa6c2d8`, `rc=0`
  - `qwen4_moe_xmx0`: `223.63 tok/s`, `sha=24279fa6c2d8`, `rc=0`
  - `inkling2_iq_dense_fast0`: `102.72 tok/s`, `sha=e6984dc904be`, `rc=0`
  - `inkling2_iq4xs_dec_fast0`: `102.86 tok/s`, `sha=e6984dc904be`, `rc=0`
- **Journal delta:** `TOTAL_NEW_GPU_FAULTS=0` (`1 → 1`), `TOTAL_NEW_JOURNAL_ERRORS=0` (`0 → 0`).

## 5. Static CI & Host CPU Gates

- `env-check --strict-allowlist` & `--no-allowlist`: `ok: true` (`scanned=65, total_env_headers=0, direct_getenv=0, direct_any=0, transitive_only=0, mutable_sites=0, violations=[], stale_allowlist=[]`)
- `g0-validate --all`: `4/4 ok` · `test_ikc_lints.py`: `12/12 OK` · `test_ikc_phase0a_negatives.py`: `120/120 OK` · `lint_core.py`: `0 errors`
- `test_ikc_phase2c_plan_config_cpu.cpp` (ASan+UBSan+LSan): `checks=332 failures=0 isolated_cases=294`
- `test_deepseek41_dspark_verify_cap_cpu.cpp`: `2520 CPU cases passed`
- `test_dsv41_w46_cpu.py`: `10/10` · `test_dsv41_w48_cpu.py`: `8/8` · `test_dsv41_w49_cpu.py`: `19/19`
- Host-only Batch 2 tests (`w22b` `300/0`, `w22e` `4/0`, `w22c` `123/0`, `w22m` `5/0`, `w22i` `28/0`, `w22j` `25/0`, `w22k` `560/0`, `w22l` `158/0`, `w23f` `49/0`): ALL PASS
- `test_tu_decoupling.py`: `2/2 OK` · `analyze_arcane_tu_coupling.py --check`: `Boundary violations (0)` (`Known couplings: 10`) · `test_analyze_arcane_tu_coupling.py`: `24/24 OK`
- `test_arcane_kernel_gate.py`: `10/10 OK` · `test_w26i_prefill_fusion_guards.py`: `37/37 OK` · `test_w26k_xb_selector_guards.py`: `37/37 OK`
- `icpx -fsycl -fsyntax-only`: `W20M_SYCL_SYNTAX_OK`, `MLA_MOE_TU_SYNTAX_OK`
- `check-doc-links.py`: `499` documents, `0` new broken links

## 6. Carbon Pro DoD Audit (`BLOCK 0/1/2` → All 3 Folded, Test/Doc-Only)

- **P1-1 (folded):** Forwarded `b70::kernel_plan::gemv_runtime_plan()` at the 5 remaining `VerifyScope` `launch_gemm` sites in `arcane/tests/test_muse_2d_q8p_int8_gpu.cpp` (`:566`, `:625`, `:638`, `:656`, `:932`; zero kernel/engine edits, no rebuild required).
- **P2-A (folded):** Forwarded `dplan` in `ref_m1` calls in `arcane/tests/test_dsv41_w22l_q5k_shexp_decode_gpu.cpp:170,176`.
- **P2-B (folded):** Corrected `arcane_tokenizer` provenance wording (`e3fac7e6…` matches Wave-72 / 73A / 73B; differs from `v2.8` / Phase 0c `79456a42…`).
