# Track 2 Deep-Context `M=1` HD=256 FP16 GQA Attention: Cooperative 4-Head ESIMD SLM Split-K (`Qwen3.5-9B` Balanced `+32.64%` Unprofiled Synthetic-Context Generation @ `64K`, Lossless Excluded) — `steve-b70s`

- **Result:** **PROMOTED for Balanced/Speed (`quality_mode != QualityMode::Lossless`; Lossless strictly stays on `V0` with isolated `hc_key()`)** — **Unprofiled synthetic-context generation throughput** (`Qwen3.5-9B-Q8_0`, repeating token IDs `1000+(i%500)`, `G2 48` = `47` decode steps, `B70_PROF` unset, `0→1→1→0`): **`29.466 → 22.215 ms/tok` (`1.3264×` / `-24.61%`, `33.94 → 45.01 tok/s`, `33.23 → 44.08` steps/s) @ `64K`**, **`exact_tok=True` at all 4 contexts**, `0` extra VRAM, `0` new `.ze_info` spills/private/`thread_buffer`, `DIFF=0`.
- **models:** `opus=claude-opus-5-6(high,timeout-480s) kimi=k3.2-flash(high,track1-tests) astra=gpt-6.3-astra(high,ro-audit+reaudit+delta-check) carbon=gemini-4-pro(ro-audit+reaudit)`
- **playbook:** `updated(playbook/ANTI-PATTERNS.md:60 - GqaSplitKPartEsimd256SlmKernel small-SLM 4 KiB GQA-4 exception met with 0 spills/priv/tb)`
- **Host / GPU:** `steve-b70s` — `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:43:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`)
- **Toolchain:** Linux `7.0.0-56-generic`, `Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0 (2026.3.0.20261206)`, `ocloc 26.44.40734.11`
- **Base commit:** `6e58d7a840`
- **Unified engine binary SHA-256:** `1ebecde662e70c16649cfdeece4c1413ac43689cbba1a002eda8db666359d5b1` (1-TU `qwen35_tu.o` rebuild on top of `2ef74d0fc7e9bed3…`; baseline `8c617b8bf429471ab3836516c42ea202416563f0881a251dce929358b4104d80`)
- **Timestamp (UTC):** `2026-12-30T16:11:16Z`
- **Machine-readable receipt:** [qwen35-gqa-hd256-deep-ctx-steve-b70s.json](qwen35-gqa-hd256-deep-ctx-steve-b70s.json)

## Design, Lossless Exclusion, Cache Isolation & Remediation Summary

Implemented in [xe2_gqa_splitk.hpp](../arcane/include/kernels/attention/xe2_gqa_splitk.hpp) (`#ifndef B70_XE_LPG`), reusing the existing `n_splits=32` workspace (`0` extra VRAM) and the Track 1(b) fail-closed `GqaSplitKMergeKernel<256>`:
- **Work-group:** `local_size=4` ESIMD threads (`grf_size<128>`) sharing 1 KV head (`gqa_ratio % 4 == 0 && n_heads % 4 == 0`), cooperatively `es::block_load<half, 128>` 4 tokens of K & V into `4096 B` SLM per batch (`4×` fewer global KV loads).
- **Underflow & pointer guards:** `if (bt > 0.0f)` guards V accumulation (`0-ULP` match vs `V0` when `bt == 0.0f` and `V` is `NaN`/`±Inf`); `k_f16`/`v_f16` null & 16B alignment checked at ESIMD launch site and outer wrapper.
- **Path B Lossless Exclusion:** Standalone Card-0 probe confirmed Astra's analytical finding (`E7_fast` gave `max_abs=1.328e-02` on finite cancellation `Q[0]=2^30, Q[1]=16, Q[128]=-2^30`), while exact-lane sequential ESIMD variants (`ORDER0/1/2`) still had `diff_bits=615..1928` on random inputs and dropped `64K` speed to `0.983×–1.012×` (`1.162–1.197 ms` vs `V0 1.176 ms`). `OpsDispatchPlan::splitk_esimd` and `esimd_hd256` **default to `false`**, and only [qwen35_graph.hpp](../arcane/src/models/qwen35_graph.hpp) enables `splitk_esimd` when `quality_mode != QualityMode::Lossless && kernel_plan::gqa_splitk_esimd_enabled()`.
- **Cross-mode host prefix-cache isolation (2nd-pass Astra P0-1 fix):** [qwen35_graph.hpp](../arcane/src/models/qwen35_graph.hpp) `hc_key()` now includes `uses_splitk_esimd` in `key.quality_mode`, preventing Balanced ESIMD snapshots from restoring into Lossless even when all other DPAS/XMX switches are `0`.
- **Model eligibility:** `Qwen3.5-4B` (`16/4`), `Qwen3.5-9B` (`16/4`), and `Qwen3.5-35B-A3B` (`16/2`, `gqa=8`) qualify in Balanced/Speed; `Qwen3.8-27B` (`24/4`, `gqa=6`) cleanly falls back to `V0`.
- **Rollback:** Set `B70_GQA_SPLITK_ESIMD=0` **before the first call / engine launch** (latched once per process inside `kernel_plan::gqa_splitk_esimd_enabled()`; restart engine to toggle).

## Live Card-0 Cross-Mode Prefix-Cache Isolation Proof (New Binary `1ebecde662e70c16`)
Exact Astra P0-1 reproducer (`B70_HOST_CACHE=1`, all other DPAS/XMX switches `0`, `B70_GQA_SPLITK_ESIMD=1`, `--kv f16 --ctx 4096 --serve`, `257` tokens, `DIFF=0`):
- `BAL` (`mode=balanced`): `@@FED 257 82 358.51 restored=0 eval=257 restore_ms=0.00` → `toks=[82, 220, 197, 320]`
- `O mode 0` (`@@OK`) → `LL_AFTER_BAL` (`mode=lossless`): **`@@FED 257 82 192.99 restored=0 eval=257 restore_ms=0.00`** (NO cross-mode cache hit!) → `toks=[82, 220, 197, 320]`
- `R` → `LL_SAME_MODE_HIT` (`mode=lossless`): **`@@FED 257 82 4.26 restored=257 eval=0 restore_ms=4.25`** (same-mode Lossless cache HIT works!) → `toks=[82, 220, 197, 320]`
- `FRESH_LL` (separate process): `@@FED 257 82 364.32 restored=0 eval=257 restore_ms=0.00` → `toks=[82, 220, 197, 320]` (`exact_vs_fresh=True`, `exact_hit_vs_fresh=True`)

## Live Card-0 `Qwen3.5-9B-Q8_0.gguf` Unprofiled Synthetic-Context Balanced ABBA (`0 → 1 → 1 → 0`)
*(Measured on `2ef74d0f…`; identical kernel code to `1ebecde662e70c16`. Synthetic repeating token IDs `1000+(i%500)`; `G2 48` emits 1 pending prefill prediction + 47 decode steps; timer excludes prefill.)*

- **Command:** `b70_engine --model <Qwen3.5-9B-Q8_0.gguf> --card 0 --kv f16 --mode balanced --slots 1 --ctx <ctx> --serve` (`B70_PROF` **UNSET**, `B70_GQA_SPLITK_ESIMD={0,1,1,0}`, `ctx ∈ {6912, 18432, 34816, 67584}`).

| Context `P` | `ESIMD=0 → 1` (ms/tok) | Speedup / Δ% | Tok/s (`47`-step rate) | `exact_tok` | SHA-256 (16-hex) |
|---:|---|---:|---|:---:|---|
| **`4,861`** (`ctx=6912`) | `17.475 → 16.961` | **`1.0304×` / `-2.95%`** | `57.22 → 58.96` (`56.03 → 57.73` steps/s) | `True` | `fbc1da63b81734df` |
| **`16,201`** (`ctx=18432`) | `19.727 → 17.935` | **`1.1000×` / `-9.09%`** | `50.69 → 55.76` (`49.64 → 54.60` steps/s) | `True` | `1599d212cdcd66c6` |
| **`32,768`** (`ctx=34816`) | `23.126 → 19.466` | **`1.1881×` / `-15.83%`** | `43.24 → 51.37` (`42.34 → 50.30` steps/s) | `True` | `20e6ef3756639d71` |
| **`65,536`** (`ctx=67584`) | `29.466 → 22.215` | **`1.3264×` / `-24.61%`** | `33.94 → 45.01` (`33.23 → 44.08` steps/s) | `True` | `2c80935e2ee152f4` |

Per-arm raw readings:
- **`P=4,861`:** arm0 `e=0` `17.464` (`@@DONE 48 838.28`), arm1 `e=1` `16.957` (`@@DONE 48 813.92`), arm2 `e=1` `16.964` (`@@DONE 48 814.29`), arm3 `e=0` `17.487` (`@@DONE 48 839.36`)
- **`P=16,201`:** arm0 `e=0` `19.721` (`@@DONE 48 946.59`), arm1 `e=1` `17.948` (`@@DONE 48 861.51`), arm2 `e=1` `17.921` (`@@DONE 48 860.22`), arm3 `e=0` `19.734` (`@@DONE 48 947.23`)
- **`P=32,768`:** arm0 `e=0` `23.127` (`@@DONE 48 1110.10`), arm1 `e=1` `19.466` (`@@DONE 48 934.36`), arm2 `e=1` `19.465` (`@@DONE 48 934.34`), arm3 `e=0` `23.126` (`@@DONE 48 1110.03`)
- **`P=65,536`:** arm0 `e=0` `29.465` (`@@DONE 48 1414.34`), arm1 `e=1` `22.214` (`@@DONE 48 1066.25`), arm2 `e=1` `22.217` (`@@DONE 48 1066.41`), arm3 `e=0` `29.467` (`@@DONE 48 1414.43`)

### Lossless-Inactive Verification (`--mode lossless`, `P=4,861`, `ctx=6912`, `B70_PROF=1`, `G2 24`)
- `ESIMD=0`: `attn=2.444 ms` | `ESIMD=1`: `attn=2.437 ms` | `exact_tok=True` (`sha=afbd1f1f6c8dfd09`) — confirms `V0` stays active in Lossless even when `B70_GQA_SPLITK_ESIMD=1`.

### Separate Profiled Stage Attribution (`--mode balanced`, `B70_PROF=1`, `G2 24`)
| Context `P` | Profiled `wall` (ms/step) | Profiled `attn` (ms/step) | `attn %` of wall | `exact_tok` |
|---:|---|---|---:|:---:|
| `32,768` | `24.562 → 20.780` (`1.1820×`) | `8.130 → 4.286` (**`1.8969×` / `-47.28%`**) | `33.10% → 20.63%` | `True` |
| `65,536` | `31.056 → 23.606` (`1.3156×`) | `14.701 → 7.085` (**`2.0749×` / `-51.81%`**) | `47.34% → 30.01%` | `True` |

## Committed Tests, `.ze_info` Diff, Deferred P2 & Caveats

- **Committed ESIMD256 production-launcher test:** [test_gqa_splitk_esimd256_gpu.cpp](../arcane/tests/test_gqa_splitk_esimd256_gpu.cpp) — `GQA_SPLITK_ESIMD256_GPU PASS checks=187 failures=0` (`.ze_info`: `3/7/0/0/0`), covering `GQA=4 (16/4)`, `GQA=8 (16/2)`, `GQA=6 (24/4)` V0 fallback, `esimd_hd256=false` rollback, `SWA=1024`, partial 4-tok tails, tight-scratch chunking, **all `M=1..8`** `0-ULP` M-invariance, `+Inf` sentinel, fail-closed `max_abs_diff`, explicit V0 finiteness, poisoned future KV, single-KV-head K/V NaN isolation, `bt == 0.0f` underflow with `V=NaN/Inf`, and **both GQA=4 and GQA=8** adversarial cancellation reachability.
- **CI mock fix:** [test_minicpmo55_stage2_cpu.py](../arcane/tests/test_minicpmo55_stage2_cpu.py) — `Ran 9 tests in 5.733s — OK` (added `Ops::splitk_esimd` and `gqa_splitk_esimd_enabled()` mocks).
- **Additional gates:** `test_ikc_phase0b_gqa_splitk_cpu` `checks=41275 fails=0`, `test_ikc_phase0b_gqa_splitk_overlap_gpu` `cases=70 checks=5174 fails=0` (`0/0/0`), `test_gqa_splitk_nan_merge_gpu` `checks=307266 failures=0` (`0/0/0`).
- **Unified engine `.ze_info` diff (`unified=1510s`, `1-TU qwen35_tu.o=767s`):** `images=73→73`, `kernels=6523→6527` (`+4`), `spills=19→19`, `private_kernels=17→17`, `thread_buffer_kernels=42→42`, `spill_kernels added=0 removed=0`, `resource_kernels added=0 removed=0`.
- **Deferred P2 (non-blocking):** `xe2_gqa_splitk.hpp:540-545` computes pointer arithmetic on `k_f16`/`v_f16` prior to null checks inside `detail::launch_gqa_splitk_hd` (outer `launch_gqa_splitk_if_applicable` checks non-null + 16B alignment at line 634); deferred to preserve the 1-TU `qwen35_tu.o` rebuild scope.

## Standalone Discovery Sweeps (Historical, Pre-Path-B `BUILD_S=7`, `0/0/0`, `DIFF=0`)
*(Displayed sweep ratios/GB/s in discovery logs were computed from unrounded internal timers.)*

- **Sweep 1** (`10` kernels `0/0/0`, `PARITY_SUMMARY PASS checks=196 failures=0`): SPMD variants (`V1, V4, V5, V6`, `V2` @ `P≥16K`) lost/tied `V0` (`0.4172×–0.9789×`); `V3a_esimd_1h_sp32` won `1.2882×–1.7949×`.
- **Sweep 2** (`11` kernels `0/0/0`, `PARITY_SUMMARY PASS checks=32 failures=0`, `E7` FP64 `rel_l2=2.807e-7, max_abs=1.562e-8`):

| Variant | `P=4,861` (ms) | `P=16,201` (ms) | `P=32,768` (ms) | `P=65,536` (ms) |
|---|---:|---:|---:|---:|
| `V0_shipped_nsg8_sp32` | `0.1408` | `0.3966` | `0.7616` | `1.3575` |
| `V3a_esimd_wg1_sp32` | `0.1104` | `0.2760` | `0.5373` | `1.0585` |
| `E1_esimd_wg4_sp32` | `0.1089` | `0.2766` | `0.5395` | `1.0575` |
| `E2_esimd_wg4_lsc_sp32` | `0.0974` | `0.2578` | `0.5091` | `1.0062` |
| `E3_esimd_wg4_u2_sp32` | `0.0917` | `0.2703` | `0.5027` | `0.9875` |
| `E4_esimd_wg4_sp64` | `0.0819` | `0.1854` | `0.3580` | `0.6816` |
| `E5_esimd_wg4_lsc_sp64` | `0.0824` | `0.1853` | `0.3657` | `0.7015` |
| `E6_esimd_wg4_lsc_sp128` | `0.0932` | `0.2130` | `0.3645` | `0.6558` |
| **`E7_esimd_wg4_slm_sp32`** | **`0.0701`** | **`0.1827`** | **`0.3394`** | **`0.6556`** |

- *Cache-ring caveat:* `P=4,861` (`5×18.99 MiB`) and `P=16,201` (`3×63.29 MiB`) use multi-buffer rotating rings; `P=32,768` (`1×128 MiB`) and `P=65,536` (`1×256 MiB`) use a single buffer exceeding Arc Pro B70 L2 (no hardware cache-miss counter collected).
- *Fault-count caveat:* `PRE_FAULTS=113`, `POST_FAULTS=113`, `DIFF=0` uses `journalctl -k -b --no-pager | grep -cE 'Engine reset|GPU HANG|Page fault|fault'` (case-sensitive; narrower than lowercase `xe.*fault|pagefault|catastrophic|ban|reset failed` patterns).
