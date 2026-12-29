# Wave-73B — IKC Phase 2B Receipt

**Date (UTC):** 2026-12-29 · **Host:** `steve-TURIND8-2L2T` (6× Arc Pro B70, Card 4 = `0000:a3:00.0`, 15 GiB RAM + 35 GiB swap)  
**Base Commit:** `b914fdd817` · **Compiler:** `icpx 2026.1.1` · **AOT ocloc:** `26.44.40734.8` (IGC `2.43.9`) · **System NEO:** `26.22.38646.7`  
**models:** `opus=W73B kimi=W73B astra=W73B carbon=W73B`  
**playbook:** `no-change(IKC Phase 2B env/mutable allowlist reduction 22->12 / 7->2, sampler plan extraction, TU coupling fix, Astra 0/7/4 fixes)`

## Summary

IKC Phase 2B reduced the kernel environment allowlist **`22 → 12`** (`0` added; `scanned=65`, `direct_getenv=7`, `direct_any=11`, `transitive_only=1`) and mutable-state allowlist **`7 → 2`** (`0` added; remaining sites are `xe2_gemv.hpp:2763` and `xe2_gemv.hpp:11385`), extracted env-free runtime plans for **10** kernel headers (`xe2_iquant_gguf`, transitive `xe2_iq3_moe_dpas_m8` & `xe2_iq12_moe_dpas_m8`, `xe2_xebit4`, `xe2_gdn_xmx`, `xe2_ops`, transitive `xe2_gdn_replay_esimd`, `xe2_qsa_score_fast`, `xe2_qsa_sparse_fast`, `xe2_sampler`), resolved the incoming Wave-P1B TU coupling violation (`muse_wide_cache_api.hpp`), fixed all **11** Codex Astra 6.3 `xhigh` findings (`BLOCK 0/7/4`), passed `.ze_info --baseline` (**`+0/+0/+0`**, `71/6421`, `6/19/31`, `new_or_changed=[]`), and verified exact Phase 0c `TOKENS` SHA-256 parity across all **4/4** Card-4 model families plus sampled `dense` parity and **4/4** fresh-process env-toggle rollback smokes with **`TOTAL_NEW_GPU_FAULTS=0`** and **`TOTAL_NEW_JOURNAL_ERRORS=0`**.

- **Stage 3A hold preserved:** `0/21` `xe2_dsv41_*` headers demoted (held pending Stage 3A Hy4.1 reuse inventory).
- **Video isolation preserved:** `0` edits under `arcane/include/kernels/video/`; `arcane_ltx25` and `arcane_minimax_h3` byte-identical to Wave-72 / `v2.8`.
- **Publication boundary preserved:** Zero external IKC publication.

## 1. Track 73B-1 & 73B-2 Changes

- **Track 73B-1 (Claude Opus 5.6):**
  - New runtime headers: `iquant_lut_cache.hpp`, `xebit4_scratch_pool.hpp`, `xebit4_int8_mode.hpp`, `xebit4_ptr_meta.hpp`, `prof_sink.hpp` (+ `xebit4_signs.hpp` extracted during Astra fix pass).
  - Cleared **9** kernel headers (`0` env, `0` mutable): `xe2_iquant_gguf.hpp` (+ transitives `xe2_iq3_moe_dpas_m8.hpp`, `xe2_iq12_moe_dpas_m8.hpp`), `xe2_xebit4.hpp`, `xe2_gdn_xmx.hpp`, `xe2_ops.hpp` (+ transitive `xe2_gdn_replay_esimd.hpp`), `xe2_qsa_score_fast.hpp`, `xe2_qsa_sparse_fast.hpp`.
  - Cleaned **5** mutable sites (`xe2_iquant_gguf.hpp`: 2 → `iquant_lut_cache.hpp`; `xe2_xebit4.hpp`: 3 → `xebit4_scratch_pool.hpp`, `xebit4_int8_mode.hpp`).
  - Wired **3** `gemma4_graph.hpp` call sites (`:2919-2925`, `:2985-2987`) to `kernel_plan::ops_dispatch_plan<...>()`.
- **Track 73B-2 (Kimi K3.2 Flash):**
  - New files: `sampler_plan_types.hpp`, `sampler_plan_config.hpp`, `arcane/tests/test_ikc_phase2b_plan_config_cpu.cpp` (registered in `.github/workflows/repository-hygiene.yml`).
  - Cleared `xe2_sampler.hpp` (`0` env, `0` mutable); updated `model_sampling.hpp`, `gemma4_graph.hpp`, and 6 sampler CPU test harnesses.
  - Registered `src/models/muse_wide_cache_api.hpp` in `tools/analyze_arcane_tu_coupling.py` (`PACK_CACHE_APIS` + `KNOWN`), clearing Wave-P1B's boundary violation (`0` violations).

## 2. Astra 6.3 `xhigh` Pre-Build Audit Fixes (`BLOCK 0/7/4`)

Static comparison confirmed `0` device arithmetic changes across **267** operator bodies and **96** device lambdas, `0` video edits, and `0/21` DSV41 demotions. All 11 findings fixed and re-verified:

1. **P1-1:** `muse_glimmer_graph.hpp:5782` and `muse_glimmer_sample.hpp:591,638` pass `::b70::sampler_plan()` (+ `#include "sampler_plan_config.hpp"`).
2. **P1-2:** `test_xe_lpg_qwen4_ops.cpp:228,263` pass explicit `QsaPlan{false,false}` and `OpsDispatchPlan` with `xmx_sparse_attn=false`.
3. **P1-3:** `test_json_schema_mask_unit.py:563-568` adds `-isystem INCLUDE/runtime` unconditionally.
4. **P1-4:** `test_qsa_decode_gpu.cpp:22` includes `../include/runtime/device.hpp`.
5. **P1-5 / P1-6:** `xebit4_scratch_pool.hpp` adds monotonic `pool_id` + `std::optional<sycl::queue>` in `TlsCache`, keys entries per distinct queue handle (eliminating cross-queue live-buffer frees and context-replacement race against `fast_signs`), and guards all 4 growth reallocs with `drain_and_free()`.
6. **P1-7:** `iquant_lut_cache.hpp` and `xebit4_scratch_pool.hpp::get_signs()` track `submitted`/`drained` and retain device (+ heap host sign vector) if completion cannot be confirmed.
7. **P2-1:** `qwen4_graph.hpp:4466` selects `ops_dispatch_plan<true/false>()` by `q8_kv`.
8. **P2-2:** `check_xe_lpg_images.py:33` updated `launch_moe_route` matcher for `OpsDispatchPlan`.
9. **P2-3:** Extracted `xebit4_generate_signs()` into env-free `arcane/include/runtime/xebit4_signs.hpp` (included above `namespace b70` in `safetensors.hpp` and by `xebit4_scratch_pool.hpp`).
10. **P2-4:** Extended `test_ikc_phase2b_plan_config_cpu.cpp` (`127 checks, 87 forked cases, 0 failures` under ASan+UBSan) and fixed `test_tp_sampler_penalty_wait_cpu.py:152` to pass `b70::sampler_plan()`.

## 3. Build & `.ze_info` Baseline Gate

| Binary | SHA-256 | Images / Kernels | Spills / Priv / TB | vs Wave-73A / `v2.8` |
| --- | --- | --- | --- | --- |
| `b70_engine` (`arcane`) | `0494df32…b1261a8` | `71 / 6421` | `6 / 19 / 31` (`+0/+0/+0`) | `new_or_changed=[]` (dual-installed) |
| `arcane_ltx25` | `b5f584fb…a38112b` | `59 / 59` | `0 / 0 / 0` | Byte-identical to Wave-72 / `v2.8` |
| `arcane_minimax_h3` | `cdc3ee89…b1635ef` | `56 / 56` | `0 / 0 / 0` | Byte-identical to Wave-72 / `v2.8` |
| `arcane_tokenizer` | `e3fac7e6…c3d99d` | host | — | Byte-identical to Wave-72 / `v2.8` |

## 4. Card-4 Live GPU Verification (`systemd-run --user --scope`, `--card 4`, `mode=lossless --kv f16`, `B70_PROF=0`)

| Family | Baseline (`W73A`) | Candidate (`W73B`) | `TOKENS` SHA-256 | Status |
| --- | --- | --- | --- | --- |
| **`dense`** (`MiniCPM5-2B`) | `179.50 tok/s` (`0` lines) | `179.05 tok/s` (`0` lines) | `75e33eabdad8…` (exact == Base & Phase 0c) | PASS |
| **`qwen4`** (`XeBit4 + DBlaze-FT`) | `234.97 tok/s` (`0` lines) | `235.49 tok/s` (`0` lines) | `245b03662ed7…` (exact == Base & Phase 0c) | PASS |
| **`inkling2`** (`UD-IQ4_XS + dflash2`) | `107.17 tok/s` (`0` lines) | `107.96 tok/s` (`0` lines) | `83cbd502fc31…` (exact == Base & Phase 0c) | PASS |
| **`muse_glimmer`** (`30B Q4_K + dflash`) | `78.57 tok/s` (`0` lines) | `78.34 tok/s` (`0` lines) | `a6c741b95331…` (exact == Base & Phase 0c) | PASS |
| **`dense` sampled** (`t=0.7 p=0.9 s=42`) | `176.01 tok/s` (`0` lines) | `175.87 tok/s` (`0` lines) | `961b11b7e8e5…` (exact == Base) | PASS |

- **Env-toggle rollback smokes (`--gen 16`, `prof_lines=0`):**
  - `qwen4_gdn_xmx0` (`B70_GDN_XMX=0`): `227.29 tok/s`, `sha=24279fa6c2d8`, `rc=0`
  - `qwen4_xebit4_esimd_xmx0` (`B70_XEBIT4_ESIMD_XMX=0`): `226.04 tok/s`, `sha=24279fa6c2d8`, `rc=0`
  - `inkling2_iq_moe_fast0` (`B70_IQ_MOE_FAST=0`): `97.47 tok/s`, `sha=e6984dc904be`, `rc=0`
  - `dense_sampled_sparse_mask0` (`ARCANE_SPARSE_MASK_MAX=0`): `172.23 tok/s`, `sha=84ae027aa00e`, `rc=0`
- **Journal delta:** `TOTAL_NEW_GPU_FAULTS=0` (`229 → 229`), `TOTAL_NEW_JOURNAL_ERRORS=0` (`39 → 39`).

## 5. Static CI Gates

- `env-check --strict-allowlist`: `ok: true` (`scanned=65, total_env_headers=12, direct_getenv=7, direct_any=11, transitive_only=1, mutable_sites=2, violations=[], stale_allowlist=[]`)
- `g0-validate --all`: `4/4 ok` · `test_ikc_lints.py`: `12/12 OK` · `test_ikc_phase0a_negatives.py`: `120/120 OK` · `lint_core.py`: `0 errors`
- `test_ikc_phase2a_plan_config_cpu.cpp` (ASan+UBSan): `checks=127 (isolated_cases=18) failures=0`
- `test_ikc_phase2b_plan_config_cpu.cpp` (ASan+UBSan): `127 checks, 87 forked cases, 0 failures`
- `test_tu_decoupling.py`: `2/2 OK` · `analyze_arcane_tu_coupling.py --check`: `Boundary violations (0)` · `test_analyze_arcane_tu_coupling.py`: `24/24 OK`
- `test_arcane_kernel_gate.py`: `10/10 OK` · `test_w26i_prefill_fusion_guards.py`: `37/37 OK` · `test_w26k_xb_selector_guards.py`: `37/37 OK`
- `test_w17b_qwen4_json_cpu.py`: `2/2 OK` · `test_w17c_lookup_polish_cpu.py`: `1/1 OK` · `test_tp_sampler_penalty_wait_cpu.py`: `1/1 OK`
- `test_json_schema_mask_unit.py`: `PASS` (8/8 oracle suites, `4,475,592` masked IDs, `111,317` driver calls)
- `check-doc-links.py`: `493` documents, `0` new broken links
