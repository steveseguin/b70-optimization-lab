# Track 1 Production Bugfixes: Raw MoE Lossless/Verify XMX Gating (All 3 Paths) & Split-K Merge NaN Propagation — `steve-b70s`

- **Result:** **PASS** (CPU policy `39,315/0`, extracted production-dispatch recording-stub test `2,561/0` + mutation self-check PASS, CPU sizing `41,275/0`, TDD-red→green Card-0 NaN-merge GPU `307,266/0`, Card-0 overlap GPU `70` cases / `5,174/0`, live Card-0 `LFM2.5-24B-A2B-Q8_0` `M=102` 4-arm dispatch+parity proof all 4 arms `sha=cf5c7265f684a5c3` with Lossless `pf_moe=387.279 ms` scalar vs Balanced XMX `pf_moe=43.251 ms`, `.ze_info` `0` added/removed spills or resource kernels, `DIFF=0`)
- **models:** `opus=claude-opus-5-6(high,timeout-480s) kimi=k3.2-flash(high,track1-tests) astra=gpt-6.3-astra(high,ro-audit+reaudit+delta-check) carbon=gemini-4-pro(ro-audit+reaudit)`
- **playbook:** `updated(playbook/ANTI-PATTERNS.md:60 - GqaSplitKPartEsimd256SlmKernel small-SLM 4 KiB GQA-4 exception met with 0 spills/priv/tb)`
- **Host / GPU:** `steve-b70s` — `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:43:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`)
- **Toolchain:** Linux `7.0.0-56-generic`, `Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0 (2026.3.0.20261206)`, `ocloc 26.44.40734.11`
- **Base commit:** `6e58d7a840`
- **Unified engine binary SHA-256:** `1ebecde662e70c16649cfdeece4c1413ac43689cbba1a002eda8db666359d5b1` (1-TU `qwen35_tu.o` rebuild on top of `2ef74d0fc7e9bed3…`; baseline `8c617b8bf429471ab3836516c42ea202416563f0881a251dce929358b4104d80`)
- **Timestamp (UTC):** `2026-12-30T16:11:16Z`
- **Machine-readable receipt:** [b70-bugfix-lossless-nan-steve-b70s.json](b70-bugfix-lossless-nan-steve-b70s.json)

## Bug 1(a) — Raw MoE Lossless / Speculative Verify XMX Bypass (Fused + Both Standalone Stages)

### Root Cause (at base `6e58d7a840` + first-pass audit P0-1)
1. **Fused path (`arcane/include/kernels/dpas/xe2_gemv.hpp:15527`):** `(!iquant_xmx || (!exact_fp32 && plan.family_rows(M) >= 64))` short-circuited `exact_fp32` for non-iquant XMX types (`Q8_0`, `BF16`, `F16`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_K_P`, `Q5_K_P`, `Q6_K_P`). *(Note: `IQ4_XS` is not accepted by `moe_xmx_type_supported()`.)*
2. **Standalone fallback paths (`xe2_gemv.hpp:15534-15547,15429-15437,15462-15471` — caught by Carbon Pro + Codex Astra first-pass audit P0-1):** Even after gating `launch_moe_ffn_xmx`, the fallback only forced scalar for `exact_fp32 && iquant_gu` / `exact_fp32 && iquant_dn`; for supported non-iquant types it called `launch_moe_gate_up_act(..., !exact_fp32, plan)` and `launch_moe_down_reduce(..., !exact_fp32, plan)`, which only checked `(wtype != GGML_IQ1_S || allow_iq1s_fp16)` and still dispatched `launch_moe_gate_up_act_xmx` and `launch_moe_down_reduce_xmx`.
3. **Caller policy (`arcane/src/models/lfm3_graph.hpp:1917`):** Passed only `quality_mode_ == QualityMode::Lossless`, omitting `|| verifying || verify_mode_on()`.

### Fix
- [moe_xmx_policy.hpp](../arcane/include/runtime/moe_xmx_policy.hpp) defines pure-C++ (SYCL-free):
  - `b70::detail::moe_ffn_allow_xmx(...)` — blocks fused `launch_moe_ffn_xmx` whenever `exact_fp32` is true for ALL quant types.
  - `b70::detail::moe_stage_allow_xmx(...)` — blocks standalone `launch_moe_gate_up_act_xmx` and `launch_moe_down_reduce_xmx` whenever `exact_fp32` is true for ALL quant types.
  - `b70::detail::lfm3_raw_moe_exact_fp32(is_lossless, verifying, verify_mode_on)` — returns `is_lossless || verifying || verify_mode_on`.
- Wired `exact_fp32` directly into `launch_moe_gate_up_act` and `launch_moe_down_reduce` in [xe2_gemv.hpp](../arcane/include/kernels/dpas/xe2_gemv.hpp), removed the `if (exact_fp32 && iquant_*)` split in `launch_moe_ffn`, and added direct `#include "moe_xmx_policy.hpp"` in [lfm3_graph.hpp](../arcane/src/models/lfm3_graph.hpp).

### Verification
- **Extracted production-dispatch recording-stub test (ASan+UBSan `-Werror`):** [test_lfm3_lossless_moe_xmx_dispatch_cpu.py](../arcane/tests/test_lfm3_lossless_moe_xmx_dispatch_cpu.py) — `LFM3_MOE_XMX_DISPATCH_CPU PASS checks=2561 failures=0` + `MUTATION_SELF_CHECK PASS (dropped exact_fp32 caught, rc=1)` (extracts `launch_moe_gate_up_act`, `launch_moe_down_reduce`, and `launch_moe_ffn` verbatim from `xe2_gemv.hpp` across all 16 supported XMX types including `Q4_K_P`/`Q5_K_P`/`Q6_K_P` and all 7 IQ types, mixed pairs, `M=102`, `FF_exp=0`).
- **CPU ASan+UBSan `-Werror` policy sweep:** [test_lfm3_lossless_moe_xmx_policy_cpu.cpp](../arcane/tests/test_lfm3_lossless_moe_xmx_policy_cpu.cpp) — `LFM3_LOSSLESS_MOE_XMX_POLICY_CPU PASS checks=39315 failures=0` (17 types incl. `Q4_K_P`/`Q5_K_P`/`Q6_K_P` and all 7 IQ types, mixed pairs, Balanced verify, negative controls).
- **Live Card-0 `LFM2.5-24B-A2B-Q8_0.gguf` `M=102` 4-Arm Dispatch + Parity Proof (measured on `2ef74d0f…`, `B70_PROF=1`, `--kv f16 --slots 1 --ctx 1024`, `G2 32`, `DIFF=0`):**

| Arm | Mode | `pf_wall` (ms) | `pf_moe` (ms) | `dc_wall` (ms) | `dc_moe` (ms) | 32-tok SHA-256 (16-hex) |
|---|---|---:|---:|---:|---:|---|
| `raw_xmx1_lossless` | `lossless` | `429.293` | `387.279` | `19.202` | `4.206` | `cf5c7265f684a5c3` |
| `raw_xmx0_oracle` | `lossless` | `433.214` | `306.861` | `19.189` | `4.193` | `cf5c7265f684a5c3` |
| `planar_default_lossless` | `lossless` | `172.781` | `133.311` | `19.062` | `3.616` | `cf5c7265f684a5c3` |
| `raw_xmx1_balanced` | `balanced` | `149.515` | `43.251` | `19.222` | `4.199` | `cf5c7265f684a5c3` |

- **Proof:** `raw_xmx1_lossless` (`B70_LFM3_Q8P_MOE=0 B70_MOE_XMX=1 B70_XMX_PREFILL=1 --mode lossless`) ran `pf_moe=387.279 ms` (`1.2621×` of `raw_xmx0_oracle`, **`8.9542×` slower than `raw_xmx1_balanced`** `pf_moe=43.251 ms`); Balanced XMX remained active (`7.0949×` faster than scalar oracle). All 4 arms matched exact 32-token SHA `cf5c7265f684a5c3`.
- **Pre-existing non-MoE observation (out of Track 1a scope):** With `B70_XMX_PREFILL=1` in `--mode lossless`, `shortconv` dropped `105.828 → 27.557 ms`, `attention` `7.359 → 4.598 ms`, and `dense_ffn` `6.404 → 2.181 ms` (separate from MoE; flagged for owner visibility).

## Bug 1(b) — `GqaSplitKMergeKernel` Silent `NaN`-Split Drop

### Root Cause (at base `6e58d7a840`)
`arcane/include/kernels/attention/xe2_gqa_splitk.hpp:337,341,350` filtered splits with `if (ms[s * 2 + 1] > 0.0f)` / `if (!(ms[s * 2 + 1] > 0.0f)) continue;`. A `NaN` in `sum_e` (`ms[s * 2 + 1]`) fails that predicate and silently drops the corrupted split (whereas a `NaN` in `max_s` with positive `sum_e` would pass the predicate and enter `std::max`). The fix guards **both** `ms[s * 2]` and `ms[s * 2 + 1]` unconditionally across all splits (including empty `{NaN, 0.0f}` metadata).

### Fix
Added a subgroup-uniform `has_nan` pre-scan in `GqaSplitKMergeKernel` ([xe2_gqa_splitk.hpp](../arcane/include/kernels/attention/xe2_gqa_splitk.hpp)): checks `std::isnan(sm) || std::isnan(se)` across all `n_splits`, writes `std::numeric_limits<float>::quiet_NaN()` to all output lanes of the head, and returns immediately; finite splits keep `se > 0.0f` (`0-ULP` unchanged).

### Verification (TDD Red → Green)
| Phase | Test | Result | `.ze_info` (images / kernels / spills / priv / tb) | Fault Diff |
|---|---|---|---|---|
| **TDD Red (unfixed `6e58d7a840`)** | `test_gqa_splitk_nan_merge_gpu_unfixed` (piped via `head -n 40`) | **FAIL** loudly (`UNFIXED_RC=141` SIGPIPE after `FAIL: HD=128 Q8_KV=0 (a) key0 K@t=0: out must be NaN but finite/other at h=0 d=0..38`) | — | — |
| **Green (hardened)** | [test_gqa_splitk_nan_merge_gpu.cpp](../arcane/tests/test_gqa_splitk_nan_merge_gpu.cpp) (`+Inf` sentinels, prefilled `run_merge_only`, independent FP64 host ref, `{NaN, 0.0f}` empty-max test, all-empty exact-zero test, `HD ∈ {128,256,512}`, `Q8_KV ∈ {0,1}`) | `GQA_SPLITK_NAN_MERGE_GPU PASS checks=307266 failures=0` | `2 / 9 / 0 / 0 / 0` | `DIFF=0` (`113→113`) |
| CPU sizing gate | `arcane/tests/test_ikc_phase0b_gqa_splitk_cpu.cpp` (ASan+UBSan+LSan `-Werror`) | `test_ikc_phase0b_gqa_splitk_cpu: checks=41275 fails=0` | — | — |
| Overlap GPU gate | `arcane/tests/test_ikc_phase0b_gqa_splitk_overlap_gpu.cpp` | `PASS test_ikc_phase0b_gqa_splitk_overlap_gpu: cases=70 checks=5174 fails=0` | `3 / 10 / 0 / 0 / 0` | `DIFF=0` (`113→113`) |

## Unified Engine `.ze_info` Baseline Diff, Deferred P2 & Caveats
- **Baseline (`8c617b8bf429471a`):** `images=73`, `kernels=6523`, `spills=19`, `private_kernels=17`, `thread_buffer_kernels=42`
- **New (`1ebecde662e70c16`):** `images=73`, `kernels=6527` (`+4` from Track 2), `spills=19`, `private_kernels=17`, `thread_buffer_kernels=42`
- **Exact set diffs:** `spill_kernels added=0 removed=0`, `resource_kernels added=0 removed=0`.
- **Deferred P2 (non-blocking):** `moe_xmx_policy.hpp:12` accepts negative multiples of 32 for `ff_exp` (`launch_moe_ffn` already enforces `FF_exp > 0` at `xe2_gemv.hpp:15529`); left untouched to preserve the final 1-TU `qwen35_tu.o` rebuild scope.
- **Fault-count caveat:** `PRE_FAULTS=113`, `POST_FAULTS=113`, `DIFF=0` uses `journalctl -k -b --no-pager | grep -cE 'Engine reset|GPU HANG|Page fault|fault'` (case-sensitive; narrower than lowercase `xe.*fault|pagefault|catastrophic|ban|reset failed` patterns).
