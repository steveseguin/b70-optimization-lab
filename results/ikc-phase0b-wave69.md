# Wave-69 — IKC Phase 0b (`xe2_gqa_splitk.hpp:362` Global Scratch Pool Removal)

- **Date:** 2026-12-29 (UTC)
- **models:** `opus=W69 kimi=W69 astra=W69 carbon=W69`
- **playbook:** `no-change (IKC Phase 0b HostPolicy xe2_gqa_splitk global pool removal)`
- **Base commit:** `a8e32f2378` (`ikc(phase-0a, wave-68)`)
- **Plan:** [`docs/ikc-consensus-plan.md`](../docs/ikc-consensus-plan.md) §3 Phase 0b / §4 DoD
- **External publication:** None.

## Summary of Changes

Removed the process-wide mutable global scratch pool (`GqaSplitKScratchPool` / `detail::gqa_splitk_scratch_pool()`) from `arcane/include/kernels/attention/xe2_gqa_splitk.hpp`, replacing it with host-safe `gqa_splitk_workspace_floats(...)`, caller-owned per-queue RAII `b70::GqaSplitKWorkspace`, wrap/overflow-safe overlap and KV aliasing checks before submission, and pre-bind validation in `reserve()`.

### 13 Direct Model-Side Acquisitions Migrated Across 5 Headers

| Header | Count | Functions Migrated |
| --- | --- | --- |
| `arcane/src/models/lfm3_swa_kv_ring.hpp` | 1 | `launch_lfm3_swa_ring512_gqa_splitk_128` |
| `arcane/src/models/muse_glimmer_fp4_kv.hpp` | 3 | `try_launch_gqa16_m1_fp4_s8`, `try_launch_gqa16_fp4_verify_as`, `launch_muse_gqa16_wide_fp4` |
| `arcane/src/models/muse_glimmer_gqa16_decode.hpp` | 7 | `submit_gqa16`, `submit_gqa16_xmx`, `try_launch_gqa16_xmx_as`, `submit_gqa16_xmx_q8`, `submit_gqa16_xmx_q8_s8`, `try_launch_gqa16_m1_s8`, `try_launch_gqa16_xmx_q8_as` |
| `arcane/src/models/muse_glimmer_multislot.hpp` | 1 | `launch_muse_gqa16_wide` |
| `arcane/src/models/muse_glimmer_tree.hpp` | 1 | `launch_muse_gqa_tree` |

Caller-owned `GqaSplitKWorkspace` instances were threaded through `xe2_ops.hpp`, `dense_graph.hpp`, `gemma4_graph.hpp`, `gemma4_mtp.hpp`, `lfm3_graph.hpp`, `muse_glimmer_graph.hpp`, `qwen35_graph.hpp`, `qwen35_mtp.hpp`, and affected GPU/mock tests (39 tracked files modified + 2 new decoupled tests). `qwen4_graph.hpp` uses `rk.d_qfull` (`512×h_loc×HD >= 256×h_loc×(HD+2)`).

Shrank `arcane/tests/kernel_gate_mutable_state_allowlist.json` from **`13 → 12` sites (`7 → 6` headers)**.

## Cross-Model Audits

- **Track 0b-1 (`Codex Astra 6.3 xhigh FAST`):** pool removal, RAII workspace, 13-site migration across 5 headers + graph/test updates.
- **Track 0b-2 (`Kimi K3.2 Flash high`):** decoupled `test_ikc_phase0b_gqa_splitk_cpu.cpp` and `test_ikc_phase0b_gqa_splitk_overlap_gpu.cpp`.
- **Audit (`Claude Opus 5.6 high` on 0b-1, `1/2/4`):** zero production defects; fixed mock structs in `test_wave15i_ple_fuse_mrope_mtp.py` and `test_dense_w22b_issue312_wide_tp_wire_cpu.cpp`, plus `M=64` 8-row sub-batch loop in overlap GPU test (keeping production `M <= 8` cap).
- **Audit (`Gemini 4 Carbon Pro` on 0b-2 & `HostPolicy`, `1/2/10`):** fixed `swa_window < 0` in `gqa_splitk_workspace_floats`, moved `!q.is_in_order()` & overflow checks ahead of `bound_q_.emplace(q)` in `reserve()`, and added overflow-safe KV aliasing check before submit in `launch_gqa_splitk_hd`.

## Verification Results

| Gate | Result |
| --- | --- |
| `test_ikc_phase0b_gqa_splitk_cpu` (ASan+UBSan+LSan `detect_leaks=1`) | **`41,275` checks, `0` fails** |
| `test_wave15i_ple_fuse_mrope_mtp.py` | **`1,033 + 1,033` checks OK** |
| `test_dense_w22b_issue312_wide_tp_wire_cpu.py` | **PASS `3504` wide / `1104` serial / `29688` reductions** |
| `env-check --strict-allowlist` | **`89` scanned, `65` env, `12` mutable sites (`-1`), `0` violations, `0` stale** |
| `test_ikc_phase0a_negatives.py` / `test_ikc_lints.py` | **`113/113` / `12/12` OK** |
| `icpx -fsycl -fsyntax-only` (all 7 TUs) | **`ALL_7_TU_SYNTAX_OK`** |
| Card-4 `test_ikc_phase0b_gqa_splitk_overlap_gpu` (24 async 2-queue rounds) | **`9` kernels, `0/0/0` spills/priv/tb, `70` cases / `5,174` checks / `0` fails (`0-ULP`), `DIFF=0`** |
| Card-4 `test_gqa_splitk_minvariance_gpu` | **`115` kernels, `0` spills, `105` M-invariance cases (`0-ULP`), `DIFF=0`** |
| Unified `b70_engine` SHA-256 (dual-installed) | `66789cf275928c4b23f31d04c45f8d9d7cb87b7c4da25a4ffa407108cda498c8` |
| `.ze_info --baseline` vs `9acd88c3...` | **`images=71 (+0), kernels=6413 (+2), spills=6 (+0), priv=19 (+0), tb=31 (+0), new_or_changed=[]`** |
| Card-4 solo smoke (`LFM2.5-24B-A2B-Q8_0.gguf`, Lossless, `kv=f16`, `temp=0`, `gen=32`) | **PASS (`158.17 tok/s`, `VRAM=23.80 GiB`, `PRE_FAULTS=229 POST_FAULTS=229 DIFF=0`)** |

Wave-69 Phase 0b CPU & allowlist checks registered in `.github/workflows/repository-hygiene.yml`.
