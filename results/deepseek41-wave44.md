# DeepSeek-V4.1-Flash Wave-44 Receipt (`mla_moe_tu.o`)

- **Date (UTC):** `2026-12-27`
- **models:** `opus=W44 kimi=W44 astra=W44 carbon=W44`
- **playbook:** `updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md,playbook/hardware/intel-bmg-g31.md)`
- **Binary SHA-256:** `3824c15c8938a8e6698922f21b6d013fe3ac3e94437b2fa825e5f8aa6cf1f845` (baseline Wave-43 `31a343bb4e0199095f363a14e77dc345f08d9bad4f137cf21c9bd66e82d6159f`)
- **Tokenizer SHA-256:** `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24`
- **Build & `.ze_info`:** `W44_LINK_EXIT=0` (`B70_REUSE_OBJ=1 B70_COMPILE_JOBS=1 B70_LINK_JOBS=3 B70_MIN_MEM_GB=1`; all 8 TUs recompiled cleanly after `origin/main` rebase on initial run, then reused `8/8` for `LINK_JOBS=3` AOT link). `.ze_info`: `images=64`, `kernels=6040 (+12)`, `spills=6`, `private_kernels=19`, `thread_buffer_kernels=31`, `new_or_changed=[]`. Raw ELF check on both new kernels: `mla_v4::RopeRowKernel` (`grf=128 spill=0 priv=0 ptmb=False slm=0`) and `mla_v4::Kernel` (`grf=128 spill=0 priv=0 ptmb=False slm=24576`).
- **CI Pin Check:** `arcane/include/kernels/attention/xe2_dsv41_lossless_mla_fast.hpp` untouched (SHA-256 `7305a8497fe7e53828c9d0d7f329aa975bf9777ee54677e2d8dc8227442e6bd9`).
- **Faults:** `TOTAL_NEW_GPU_FAULTS=0`, `journal_k_b_delta=0` across standalone Card-4/Card-5 gates, live 6x B70 EP=6 ABBA/rollback/`O mode`, and Track B2 `EP_PROFILE=1` diagnostic.

## Summary of Changes

1. **Track A — `mla_v4` Register-Tiled ESIMD Lossless MLA (`0-ULP`, `B70_DSV41_LL_MLA_V4`, exact `"0"` rollback, `0` new `HostCacheKey` bits):**
   - New header `arcane/include/kernels/attention/xe2_dsv41_lossless_mla_v4.hpp` + minimal hook in `arcane/src/models/deepseek41_graph.hpp` (leaves hash-pinned `xe2_dsv41_lossless_mla_fast.hpp` untouched).
   - 8-head x 8-key (Pass 1) / 8-head x 32-dim (Pass 2) register tile with inline vISA `mul (M1, 16)` anti-contraction, `denorm_allow` IR attr, explicit `es::properties{es::alignment<4>}` on scalar `slm_block_store<float, 1>`, in-place `RopeRowKernel` staging, and `0-ULP` `-0.0f` / subnormal parity vs V3.
   - Post-audit Card-4 gate: **`2,452/2,452` exact (`8,351,121,408` values, `29,647,554` `-0.0f`, `9,082,970` subnormals, `0` nonfinites, `0` faults)**. Standalone Card-4 ABBA (`M=16..384`): **`1.25x–1.45x`** across all shapes (`M=16 keys=640: 1.450x`, `M=32: 1.386x`, `M=64: 1.374x`, `M=128: 1.347x`, `M=256: 1.327x`, `M=384: 1.333x`).
2. **Track B1 — FP32 `direct_combine_vec4_block` (NO-GO, cleanly reverted):**
   - Passed Card-5 `0-ULP` (`26/26`, `12,295,752` values, `grf=128 spill=0 priv=0 ptmb=False`, `0` faults), but Card-5 local GDDR6 ABBA measured `0.1564 -> 0.1572 ms` (`0.995x`, both saturating `~534 GB/s` local GDDR6). Cleanly reverted per `>=1.15x` gate; deferred to Wave-45 cross-card PCIe Gen5 P2P A/B.
3. **Track B2 — Non-blocking `async_combine_` GPU-timestamp profiling + per-rank skew telemetry (`dsv41_ep.hpp`, `deepseek41_graph.hpp`):**
   - Eliminated Wave-43B1's blocking `cev.wait_and_throw()` under `profile_ep_`, separated `combine_enq_s` / `combine_unprofiled` from GPU-timestamp `combine_s`, rejected `discard_events` queues, cleared state before `wait_and_throw()`, added `!f` + `profile_printed_` guards to `print_ep_profile()`, and drained pending combines before reading `sub_profile()` in `~DeepSeek41Graph()`.
   - Live 6x B70 `B70_PROF=1 B70_DSV41_EP_PROFILE=1` P2048 diagnostic (`CLOSE_RC=0, FAULTS=0, JOURNAL_DELTA=0`):
     - `[DeepSeek41] ep_profile: calls=265 router_d2h=3.142s pre_wait=0.018s dispatch_enq=0.276s experts_wait=1.486s combine=0.434s` (**no `gpu_ts_unavail`**)
     - `[dsv41_ep] ep_profile_rank_hits: r0=79236 r1=66735 r2=63463 r3=73418 r4=67040 r5=71500 max_rank=r0 max_rank_skew=15773` (**+24.9% load skew on `r0` — key Wave-45 lead**)
4. **Track C — CPU/CI gate & EP6 calibration notes:**
   - Added `arcane/tests/test_dsv41_w44_cpu.py` (CI row `--require-track-a` in `.github/workflows/repository-hygiene.yml`), including mandatory `test_track_b2_on_disk` (`9/9 PASS`).
   - Added `notes/2026-12-27-ep6-model-calibration-proposal.md`.
   - Regression CPU tests PASS: `w43_cpu --require-track-a` `10/10`, `w31` `3/3`, `w32` `3/3`.

## Live 6x B70 EP=6 Results (`UD-IQ2_XXS` + `engram-MXFP8` + `DSpark-Q8_0`, `--mode lossless --kv f16 --spec 5 --slots 1`)

| Prompt | W43 old mean (ms) | W44 new mean (ms) | Delta (ms) | Speedup | Prefill tok/s (old -> new) | `LL_MLA_V4=0` (ms) | Exact SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| P2048 | 4981.13 | 4741.78 | **`-239.35`** | **`1.0505x (+5.05%)`** | `411.15 -> 431.91` | 4975.20 (`1.001x`) | `9fae1f63581f` |
| P4096 | 8014.70 | 7669.17 | **`-345.53`** | **`1.0451x (+4.51%)`** | `511.06 -> 534.09` | 8000.77 (`1.002x`) | `447a25d6b990` |
| P8192 | 14485.41 | 13924.01 | **`-561.40`** | **`1.0403x (+4.03%)`** | `565.54 -> 588.34` | 14468.25 (`1.001x`) | `6178bd65d940` |

- **Mean per-length speedup:** `1.04528x` (`ratio_of_total_fed_ms_speedup = 1.04353x`). Decode flat (`82.36/81.97/80.96 -> 81.28/81.95/80.96 tok/s`).
- **`B70_DSV41_LL_MLA_V4=0` rollback:** `ok=True`, banner `ll_mla_v4=0`, `100%` `0-ULP` exact parity, `faults=0`.
- **`O mode 0 -> R -> 1 -> R -> 0` roundtrip:** `ok=True`, `rt_exact=True`, `sha_eq=True`, `LL0=5380.94 ms`, `BAL=1095.45 ms`, `LL_RT=4724.60 ms`, `warmup done in 113.5 ms`, `faults=0`.
- **Minor wrapper note:** `ll_old_a1` recorded `ok=False` in the raw gate JSON despite `close_rc=0, warn_count=0, fault_sig_count=0, new_gpu_faults=0, journal_k_b_delta=0, restored_zero=True, ready_kv='f16'` (sole anomaly: transient `mem_avail_min_gb=0.148`).

## Dual Read-Only Audits & Fixes

- **Codex Astra 6.3 (`high`):** `0 P0, 2 P1, 6 P2`. **Gemini 4 Carbon Pro:** `0 P0, 2 P1, 7 P2`.
- All P1 and clean P2 findings folded before build: explicit `es::properties{es::alignment<4>}` on scalar `slm_block_store<float, 1>`, guarded softmax SLM loads/stores for absent trailing blocks, `selected` + safe-ID overflow guards in `codes()`/`address()`, zeroed invalid `t.k` lanes in Pass 2 `load()`, separated `combine_enq_s`/`combine_unprofiled` from GPU-timestamp `combine_s` (`deferred_combine_prof`), `discard_events` rejection, `wait_phase_combine` state clear before `wait_and_throw()`, `!f`/`profile_printed_` guards in `print_ep_profile()`, pending-combine drain in `~DeepSeek41Graph()`, fixed `mla_pv_out_bits` signed-zero oracle (`(-2^-149) * 0.5 -> -0.0f`), and mandatory `test_track_b2_on_disk`.
