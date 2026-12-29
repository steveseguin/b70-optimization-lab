# Wave-73A — IKC Phase 2A Receipt

**Date (UTC):** 2026-12-29 · **Host:** `steve-TURIND8-2L2T` (6× Arc Pro B70, Card 4 = `0000:a3:00.0`, 15 GiB RAM + 35 GiB swap)  
**Base Commit:** `e358922290` · **Compiler:** `icpx 2026.1.1` · **AOT ocloc:** `26.44.40734.8` (IGC `2.43.9`) · **System NEO:** `26.22.38646.7`  
**models:** `opus=W73A kimi=W73A astra=W73A carbon=W73A`  
**playbook:** `no-change(IKC Phase 2A env/mutable allowlist reduction, 23 demotions, 1 retirement, GraphProf dense/mla_moe, Astra 0/3/3 fixes)`

## Summary

IKC Phase 2A reduced the kernel environment allowlist **`56 → 22`** (`0` added; `scanned=65`, `direct_getenv=11`, `direct_any=18`, `transitive_only=4`) and mutable-state allowlist **`12 → 7`** (`0` added), retired dead `xe_lpg_qwen4_q6_head.hpp` (+ test), demoted **23** clean-boundary non-DSV41 headers to `arcane/src/models/`, hoisted **8** shared headers + **2** unblocked DSV41 transitives to env-free typed configs, cleaned **4** mutable sites in place, wired zero-overhead `GraphProf` (`B70_PROF=1`) into `dense_graph.hpp` and `mla_moe_graph.hpp`, fixed all **6** Astra 6.3 `xhigh` findings (`BLOCK 0/3/3`), passed `.ze_info --baseline` (**`+0/+0/+0`**, `71/6421`, `6/19/31`, `new_or_changed=[]`), and verified exact Phase 0c `TOKENS` SHA-256 parity across all **4/4** Card-4 model families with **`TOTAL_NEW_GPU_FAULTS=0`** and **`TOTAL_NEW_JOURNAL_ERRORS=0`**.

- **Stage 3A hold preserved:** `0/21` `xe2_dsv41_*` headers demoted (held pending Stage 3A Hy4.1 reuse inventory).
- **Video isolation preserved:** `0` edits under `arcane/include/kernels/video/`; `arcane_ltx25` and `arcane_minimax_h3` byte-identical to Wave-72 / `v2.8`.
- **Publication boundary preserved:** Zero external IKC publication.

## 1. Track 73A-1 & 73A-2 Changes

- **New runtime headers:** `kernel_plan_types.hpp`, `kernel_plan_config.hpp`, `iq3s_gu_stats_sink.hpp`, `xebit4_tp_mode.hpp`, `prof_step.hpp` (+ test double `arcane/tests/prof_step_stub.hpp` and `arcane/tests/test_ikc_phase2a_plan_config_cpu.cpp`).
- **Hoisted env-free headers (8 shared + 2 DSV41 transitives):** `xe2_vit_preproc.hpp`, `xe2_vit_ops.hpp`, `xe2_fa2_esimd.hpp`, `xe2_gqa_splitk.hpp`, `xe2_gguf_moe_fast.hpp`, `xe2_kquant_moe_dpas_m8.hpp`, `xe2_dense_kquant_iq4xs_dpas_m8.hpp`, `xe2_gqa_fa_xmx_ext.hpp`, `xe2_dsv41_q5k_prefill_v6.hpp`, `xe2_dsv41_q6k_prefill_v6.hpp`.
- **4 mutable sites cleaned in place (+1 via demotion, `12 → 7`):** `xe2_gdn_xmx.hpp` (`GdnXmxWorkspace`), `xe2_xebit4.hpp` (`xebit4_tp_mode.hpp`), `xe2_iquant_gguf.hpp` (`iq3s_gu_stats_sink.hpp`), `xe2_dsv41_iquant_moe_dpas.hpp` (`out_gu_launches`; header not demoted), plus `xe2_mla_attn.hpp:466` removed from the kernel allowlist by demotion.
- **1 retired header + test:** `arcane/include/kernels/dpas/xe_lpg_qwen4_q6_head.hpp`, `arcane/tests/test_xe_lpg_qwen4_q6_head.cpp`.
- **23 demoted non-DSV41 headers:** `git mv` into `arcane/src/models/` (all `R100`, `0` boundary violations across 9 TUs / 267 headers).
- **`GraphProf` wiring:** `dense_graph.hpp` (`GraphProf{"dense"}`) and `mla_moe_graph.hpp` (`GraphProf{"mla_moe"}`).

## 2. Astra 6.3 `xhigh` Pre-Build Audit Fixes (`BLOCK 0/3/3`)

1. **P1-1 (`xe2_gdn_xmx.hpp`):** `GdnXmxWorkspace::release()` skips `sycl::free` if `bound_q_->wait()` fails (avoids UAF on failed drain).
2. **P1-2 (`kernel_plan_config.hpp`, `xe2_ops.hpp`, 2 Muse tests):** Templated `fa2_esimd_enabled<Q8_KV>()` and `gqa_fa_xmx_plan<Q8_KV>()` so latched caches are specialization-local matching `HEAD` (`Q8_KV=false` no longer reads `B70_FA_XMX_Q8`).
3. **P1-3 (`device.hpp`, `prof_step.hpp`, `prof_step_stub.hpp`, `dense_graph.hpp`, `mla_moe_graph.hpp`):** Separated elapsed GPU barrier spans into `span_rows` / `[B70_PROF:...:spans]` (excluded from `busy_ms` and launch counts), added `prof.sync()` for `tp_allreduce_*` (stays in `tp_sync`), and added `prof.host("sample")` for host-wall sampling without extra GPU barriers.
4. **P2-4 (`model_graph.hpp`, `engine.hpp`, `dense_graph.hpp`, `mla_moe_graph.hpp`):** Added profiler-only `virtual void set_prof_prefill(bool)` + `GraphProf::in_prefill` RAII guards for uncached single-rank prefill and `prefill_append()` without changing `in_prefill_` wire selection.
5. **P2-5 (`prof_step.hpp`):** Guarded `ProfStep::~ProfStep()` against exception unwinding (`std::uncaught_exceptions()`) and skipped empty 0-token steps.
6. **P2-6 (`xe2_dsv41_iquant_moe_dpas.hpp`):** Moved `++*out_gu_launches` after LUT validation and `::b70::prof_emit(ev_gu)`, and documented the optional FP32→FP16 packing event emitted when `prepacked_x_hf` is null.
7. **Test coverage (`test_ikc_phase2a_plan_config_cpu.cpp`):** Checked all `set_env`/`unset_env` return values and added cross-specialization rollback tests (`checks=127`, `isolated_cases=18`, `failures=0` under ASan+UBSan).

## 3. Build & `.ze_info` Baseline Gate

| Binary | SHA-256 | Images / Kernels | Spills / Priv / TB | vs Wave-72 |
| --- | --- | --- | --- | --- |
| `b70_engine` (`arcane`) | `85e5ad18…13a882b` | `71 / 6421` | `6 / 19 / 31` (`+0/+0/+0`) | `new_or_changed=[]` (dual-installed) |
| `arcane_ltx25` | `b5f584fb…a38112b` | `59 / 59` | `0 / 0 / 0` | Byte-identical to Wave-72 / `v2.8` |
| `arcane_minimax_h3` | `cdc3ee89…b1635ef` | `56 / 56` | `0 / 0 / 0` | Byte-identical to Wave-72 / `v2.8` |
| `arcane_tokenizer` | `e3fac7e6…c3d99d` | host | — | Byte-identical to Wave-72 / `v2.8` |

## 4. Card-4 Live GPU Verification (`systemd-run --user --scope`, `--card 4`, `mode=lossless --kv f16`)

| Family | Baseline (`B70_PROF=0`) | Candidate (`B70_PROF=0`) | Candidate (`B70_PROF=1`) | `TOKENS` SHA-256 | `B70_PROF` Checks |
| --- | --- | --- | --- | --- | --- |
| **`dense`** (`MiniCPM5-2B`) | `178.34 tok/s` (`0` lines) | `176.93 tok/s` (`0` lines) | `108.28 tok/s` (`53` lines) | `75e33eabdad8…` (exact == Base & Phase 0c) | `dense_prefill`, `dense_decode` (`591.0` lnch/stp, `98.6%` busy), `:host sample` (`4.059 ms/stp`) |
| **`qwen4`** (`XeBit4 + DBlaze-FT`) | `238.82 tok/s` (`0` lines) | `238.47 tok/s` (`0` lines) | `162.72 tok/s` (`95` lines) | `245b03662ed7…` (exact == Base & Phase 0c) | `[B70_PROF:decode]` PASS |
| **`muse_glimmer`** (`30B Q4_K + dflash`) | `78.54 tok/s` (`0` lines) | `78.50 tok/s` (`0` lines) | `72.99 tok/s` (`73` lines) | `a6c741b95331…` (exact == Base & Phase 0c) | `[B70_PROF:muse_decode]` PASS |
| **`mla_moe`** (`GLM-4.7-Flash`) | `98.13 tok/s` (`0` lines) | `100.07 tok/s` (`0` lines) | `59.51 tok/s` (`72` lines) | `0eae37e6d027…` (exact == Base & Phase 0c) | `mla_moe_prefill`, `mla_moe_decode` (`704.0` lnch/stp), `:spans` (`v_proj`, `q_absorb`, `rope_kv`, `attention`, `moe_route`), `:host sample` (`7.085 ms/stp`) |

- **1-row prefill smoke (`P2-4`):** `dense_1row_prefill_prof1` (`PREFILL 1 tok`) emitted `[B70_PROF:dense_prefill] steps=1 tokens=1` (`:host sample 0.718 ms/step`) and `[B70_PROF:dense_decode] steps=2 tokens=2`.
- **Env-toggle rollback smokes:** `dense_splitk0` (`188.31 tok/s`, `rc=0`), `qwen4_splitk0` (`231.21 tok/s`, `sha=24279fa6c2d8`, `rc=0`), `qwen4_fa2_esimd0` (`227.09 tok/s`, `sha=24279fa6c2d8`, `rc=0`) — all `prof_lines=0`.
- **Journal delta:** `TOTAL_NEW_GPU_FAULTS=0` (`229 → 229`), `TOTAL_NEW_JOURNAL_ERRORS=0` (`39 → 39`).

## 5. Static CI Gates

- `env-check --strict-allowlist`: `ok: true` (`scanned=65, total_env_headers=22, mutable_sites=7, violations=[], stale_allowlist=[]`)
- `g0-validate --all`: `4/4 ok` · `test_ikc_lints.py`: `12/12 OK` · `test_ikc_phase0a_negatives.py`: `120/120 OK` · `lint_core.py`: `0 errors`
- `test_ikc_phase2a_plan_config_cpu.cpp` (ASan+UBSan): `checks=127 (isolated_cases=18) failures=0`
- `test_tu_decoupling.py`: `2/2 OK` · `analyze_arcane_tu_coupling.py --check`: `0` boundary violations (`9` TUs, `267` headers) · `test_analyze_arcane_tu_coupling.py`: `24/24 OK`
- `test_arcane_kernel_gate.py`: `10/10 OK` · 5 Python CPU tests (`q8p_gate_up_r2`, `qwen4_w41`, `dsv41_w33`, `dsv41_w34`, `windows_portability`): `32/32 OK`
- `check-doc-links.py`: `490` documents, `0` new broken links
