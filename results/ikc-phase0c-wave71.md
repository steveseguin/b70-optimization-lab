# Wave-71 — IKC Phase 0c: Frozen 12-Family Roster, NEO `40734` Launch-Latency Re-Measurement & Live GPU Baselines

- **Date (UTC):** `2026-12-29`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70`, `192 GiB` VRAM, Linux `7.0.0-38-generic`, `icpx 2026.1.1 (2026.1.1.20260724)`, system `NEO 26.22.38646.7` / `1.15.38646+7`, staged `NEO 26.44.40734.8` / `1.18.40734+8`)
- **Binaries (`arcane-v2.8-universal` tag `58e767c2cc`; workspace `git_head` `6915df9798`):** `b70_engine` `ccea4674...`, `arcane_ltx25` `b5f584fb...`, `arcane_minimax_h3` `cdc3ee89...`
- **models:** `opus=W71 kimi=W71 astra=W71 carbon=W71`
- **playbook:** `updated(playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md)`
- **Fault Accounting:** **`TOTAL_NEW_GPU_FAULTS=0`** (`journalctl -k -b` pre/post delta `0` on every run; `189 → 189`)
- **Artifacts:** [`spec/ikc/roster_12_families_v0.json`](../spec/ikc/roster_12_families_v0.json), [`spec/ikc/roster_12_families_v0.md`](../spec/ikc/roster_12_families_v0.md), [`spec/ikc/baselines_phase0c_v0.json`](../spec/ikc/baselines_phase0c_v0.json), [`results/ikc-phase0c-wave71.json`](ikc-phase0c-wave71.json), [`tools/xe_calib/probe_neo40734_launch.cpp`](../tools/xe_calib/probe_neo40734_launch.cpp)

> **Methodological Note (`#741`):** Phase 0c baselines pin **host/driver/compiler-tagged stage breakdowns and unprofiled wall timings** for IKC Phases 1–2 (NOT marketing cross-model speed comparisons). Because historical W71 recorded local paths, prompt text, seed/limits, and an untracked `/tmp/ikc0c/bench_phase0c_baselines.py` runner without per-shard checkpoint SHA-256/revision manifests or serialized LLM/video input token-vector digests, this baseline is explicitly marked **`unqualified_for_matched_comparison`** until matched manifests are pinned (`nemochonk` retains its separate `steve-b70s` host/binary/receipt distinction). Every `B70_PROF=0` run captures unprofiled wall timings and greedy output hashes; `B70_PROF=1` runs are diagnostic stage breakdowns only. `lossless_ledger` (`EXACT`, full `f16` KV) and `optin_ledger` (`BOUNDED`/`LOSSY`) are strictly separated. Denominator gaps are marked explicitly (`null` where uninstrumented, mixed, or whole-run-only), and every row carries an explicit `native_fallback_status` (`not_applicable_pre_migration` when a finite positive `t_total_dev_ms_step` exists; `unavailable_*` with `native_fallback_ms_step = null` and `native_fallback_share = null` whenever the device denominator is missing or uninstrumented). Both machine-readable W71 copies ([`spec/ikc/baselines_phase0c_v0.json`](../spec/ikc/baselines_phase0c_v0.json) and [`results/ikc-phase0c-wave71.json`](ikc-phase0c-wave71.json)) remain byte-identical.

## 1. NEO `40734` ~10× Launch-Latency Anomaly — Re-Measured & Isolated

Built [`tools/xe_calib/probe_neo40734_launch.cpp`](../tools/xe_calib/probe_neo40734_launch.cpp) (`icpx 2026.1.1`, AOT `bmg_g31`, `0` warnings, `images=2 kernels=2 spills=0 private=0 thread_buffer=0`, `rms_norm_row` `max_rel_err=1.148e-07`, `ok=True`, `teardown_ok=True`) and ran all 7 SYCL/Level-Zero paths on Card 4 (`0000:a3:00.0`) under both system `26.22.38646.7` (`1.15.38646+7`) and staged `26.44.40734.8` (`1.18.40734+8`), verifying `sycl_native_queue` and `loaded_libraries` directly.

### `empty_kernel` `N=500` Burst Comparison (`steve-TURIND8-2L2T`, Card 4 `0000:a3:00.0`)

| Run / Driver | `sycl_native_queue` | Path | Submit (µs/k) | Wall (µs/k) | GPU dur (µs) | GPU gap (µs) |
|---|---|---|---:|---:|---:|---:|
| `sys2622_v2_imm` (`1.15.38646+7`) | `immediate_command_list` | `sycl_prof_off` | 1.525 | 1.533 | — | — |
| `sys2622_v2_imm` (`1.15.38646+7`) | `immediate_command_list` | `sycl_prof_on` | 1.914 | 1.958 | 0.521 | 1.458 |
| `sys2622_v2_imm` (`1.15.38646+7`) | `immediate_command_list` | `sycl_prof_on_no_store` | 1.934 | 1.978 | — | — |
| `sys2622_v2_imm` (`1.15.38646+7`) | `None` | `l0_imm_prof_off` | 1.083 | 1.088 | — | — |
| `sys2622_v2_imm` (`1.15.38646+7`) | `None` | `l0_imm_prof_on` | 1.342 | 1.387 | 0.521 | 0.833 |
| `sys2622_v2_imm` (`1.15.38646+7`) | `None` | `l0_reg_prof_off` | 0.328 | 0.803 | — | — |
| `sys2622_v2_imm` (`1.15.38646+7`) | `None` | `l0_reg_prof_on` | 0.504 | 1.886 | 0.417 | 0.938 |
| `sys2622_v1_reg` (`1.15.38646+7`) | `command_queue` | `sycl_prof_off` | 1.244 | 1.306 | — | — |
| `sys2622_v1_reg` (`1.15.38646+7`) | `command_queue` | `sycl_prof_on` | 1.289 | 1.343 | 0.313 | 0.208 |
| `sys2622_v1_reg` (`1.15.38646+7`) | `command_queue` | `sycl_prof_on_no_store` | 1.309 | 1.372 | — | — |
| `neo2644_v2_imm` (`1.18.40734+8`) | `immediate_command_list` | `sycl_prof_off` | 1.565 | 1.570 | — | — |
| `neo2644_v2_imm` (`1.18.40734+8`) | `immediate_command_list` | `sycl_prof_on` | 1.940 | 1.992 | 0.521 | 1.458 |
| `neo2644_v2_imm` (`1.18.40734+8`) | `immediate_command_list` | `sycl_prof_on_no_store` | 1.961 | 2.012 | — | — |
| `neo2644_v2_imm` (`1.18.40734+8`) | `None` | `l0_imm_prof_off` | 1.187 | 1.192 | — | — |
| `neo2644_v2_imm` (`1.18.40734+8`) | `None` | `l0_imm_prof_on` | 1.389 | 1.440 | 0.521 | 0.938 |
| `neo2644_v2_imm` (`1.18.40734+8`) | `None` | `l0_reg_prof_off` | 0.432 | 0.824 | — | — |
| `neo2644_v2_imm` (`1.18.40734+8`) | `None` | `l0_reg_prof_on` | 0.664 | 2.062 | 0.417 | 0.938 |
| `neo2644_v1_reg` (`1.18.40734+8`) | `command_queue` | `sycl_prof_off` | 1.267 | 1.320 | — | — |
| `neo2644_v1_reg` (`1.18.40734+8`) | `command_queue` | `sycl_prof_on` | 1.330 | 1.383 | 0.313 | 0.208 |
| `neo2644_v1_reg` (`1.18.40734+8`) | `command_queue` | `sycl_prof_on_no_store` | 1.321 | 1.378 | — | — |

**Supported conclusion (Card 4, `steve-TURIND8-2L2T`):**
- **Not reproduced on Card 4:** `empty_kernel N=500` ran at **`0.328–1.961 µs/k` submit** (`0.803–2.062 µs/k` wall; `rms_norm_row` reached `2.014 µs/k` submit) across all 7 paths and both `1.15.38646+7` and `1.18.40734+8`, `v2` `immediate_command_list` and `v1` `command_queue` (`sycl_prof_on` adds `+0.375–0.388 µs/k` on `v2_imm` and `+0.045–0.063 µs/k` on `v1_reg`; `xe_calib` ran `2.041–2.147 µs/k` wall).
- **Scope limit:** Burst timers stop before `read_sycl_timestamps()`, so timestamp-query overhead is not timed inside `submit`/`wall`. `zeDeviceGetGlobalTimestamps` measured `13.23–13.32 µs`/call standalone (call frequency per launch unknown).
- **Anomaly provenance (root cause on `steve-b70s` remains unisolated):** [`data/inference-results/hardware/intel-b70-230w-20261227/capture.json`](../data/inference-results/hardware/intel-b70-230w-20261227/capture.json) shows `19.751 µs/k` came from **`steve-b70s`** (`Threadripper PRO 5955WX`, Linux `7.0.0-56-generic`, `icpx 2026.3.0`, `NEO 26.44.40734.11`). Host, CPU, kernel, compiler, and exact NEO build all differ; reproducing on `steve-b70s` stays tracked as a separate host check.

## 2. `xe_calib` Phase 0a Live Hardware Verification (Card 4 `0000:a3:00.0`)

- Built `tools/xe_calib` (`bmg_g31`, `3` images / `23` kernels, `0/0/0` spills/priv/tb).
- Verified live JSON outputs: `hw_profile.schema = "ikc.hw-profile.v1"`, `compatible_profiles = ["xe-calib.v1", "ikc.hw-profile.v1"]`, `compiler_version` + `ocloc_version` populated, `input_fill = high_entropy_prng`, `write_fill = high_entropy_prng_lowbias32`, `profiling_source = "device"`, `dropped_device_samples = 0`, separated `gpu_ms_stats` / `host_ms_stats`. (`flush_mode = "unavailable"` in `--quick` mode.)
- VRAM BW (`512 MiB`): `sys_26.22` `ro_streaming=593.64 GB/s`, `wo_streaming=276.13 GB/s`; `neo_26.44` `ro_streaming=591.52 GB/s`, `wo_streaming=278.64 GB/s`.

## 3. Lossless (`EXACT`, `f16` KV) 12-Family Baseline Ledger

| # | Family | Topology | `decode tok/s` | `ms/step` | `T_total_dev` (decode span / DiT+VAE) | `collective_waits` | `idle_gaps` | `sha_eq` (`prof0==prof1`) | Status / Notes |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | `qwen4` | 1x B70 | 239.92 | 11.42 | 11.250 ms | 0.000 ms | 0.302 ms | `True` | measured |
| 2 | `muse_glimmer` | 1x B70 | 78.39 | 47.27 | 47.025 ms | 0.000 ms | 0.441 ms | `True` | measured (`dflash2=3`, `f16`, repetitive prompt) |
| 3 | `deepseek41` | 6x EP6 | 74.49 | 46.98 | — | — | — | `True` | measured `prof0` (whole-run EP `0.630s`, DSpark `0.114/0.731s`; `prof1` EP `0.609s`, `0.115/0.739s`) |
| 4 | `inkling2` | 1x B70 | 106.77 | 17.88 | — | — | — | `True` | measured (`T_total_dev=null`: mixed spec prefill/decode profile) |
| 5 | `gemma4` | 1x B70 | 39.01 | 25.63 | 23.394 ms | 0.000 ms | 0.606 ms | `True` | measured (4 tok to EOS `106`, HDD load) |
| 6 | `qwen35` | 1x B70 | 50.49 | 62.39 | 62.685 ms | 0.000 ms | 0.457 ms | `True` | measured |
| 7 | `lfm3` | 1x B70 | 72.18 | 30.10 | 30.576 ms | 0.000 ms | 0.680 ms | `True` | measured |
| 8 | `dense` | 1x B70 | 179.01 | 5.59 | — | 0.000 ms | — | `True` | measured (`prof_instrumented=false`) |
| 9 | `mla_moe` | 1x B70 | 100.02 | 10.00 | — | 0.000 ms | — | `True` | measured (`prof_instrumented=false`) |
| 10 | `ltx25` | 4x B70 | video | — | host-wall DiT `3792.8` + VAE `936.7` = `4729.5 ms` (TE `206.2`, ctx `96.8` sep.) | — | — | `n/a` | measured (`total=5032.5 ms`, non-TE `4826.3 ms`) |
| 11 | `minimax_h3` | 2x B70 | video | — | host-wall DiT `41146.2` + VAE `39115.5` = `80261.7 ms` (TE `564.9` sep.) | — | — | `n/a` | measured (`total=101679.8 ms`, non-TE `80261.7 ms`) |
| 12 | `nemochonk` | 1x B70 (pinned steve-b70s) | 33.56 | — | — | 0.000 ms | — | `pinned` | pinned `steve-b70s` NC7 (`host_ram_unavailable_on_6card_lab`) |

## 4. Opt-In (`BOUNDED`/`LOSSY`) 12-Family Baseline Ledger

| # | Family | KV / Arm | `decode tok/s` | `ms/step` | `T_total_dev` (decode span / DiT+VAE) | `collective_waits` | `idle_gaps` | `sha_eq` | Status / Notes |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | `qwen4` | `q8_0` | 271.11 | 11.62 | 11.475 ms | 0.000 ms | 0.342 ms | `True` | measured |
| 2 | `muse_glimmer` | `q8_0` | 368.05 | 34.23 | 34.774 ms | 0.000 ms | 0.543 ms | `True` | measured (`dflash2=15`, `q8_0`, repetitive prompt!) |
| 3 | `deepseek41` | `f16` | 105.52 | 35.12 | — | — | — | `None` | measured `prof0` (whole-run EP `0.774s`, DDTree `8/16`; `prof1` RAM-guard exit, `sha_eq=null`) |
| 4 | `inkling2` | `f16` | 121.17 | 15.75 | — | — | — | `True` | measured (`T_total_dev=null`: mixed spec prefill/decode profile) |
| 5 | `gemma4` | `q8_0` | 50.66 | 19.74 | 21.188 ms | 0.000 ms | 0.606 ms | `True` | measured (4 tok to EOS `106`, HDD load) |
| 6 | `qwen35` | `q8_0` | 67.86 | 46.42 | 47.103 ms | 0.000 ms | 0.419 ms | `True` | measured |
| 7 | `lfm3` | `q8_0` | 69.49 | 30.22 | 30.898 ms | 0.000 ms | 0.664 ms | `True` | measured |
| 8 | `dense` | `q8_0` | 173.23 | 5.77 | — | 0.000 ms | — | `True` | measured (`prof_instrumented=false`) |
| 9 | `mla_moe` | `q8_0` | 100.29 | 9.97 | — | 0.000 ms | — | `True` | measured (`prof_instrumented=false`) |
| 10 | `ltx25` | `--256grf` | video | — | host-wall DiT `3856.0` + VAE `938.6` = `4794.6 ms` (TE `201.0`, ctx `112.3` sep.) | — | — | `n/a` | measured (`0-ULP` == `--no-256grf`, 680 L0) |
| 11 | `minimax_h3` | `--vae-bf16` | video | — | host-wall DiT `41198.2` + VAE `15869.4` = `57067.6 ms` (TE `559.9` sep.) | — | — | `n/a` | measured (`--vae-bf16`, `2.53×` video VAE / `2.46×` combined VAE, lossy) |
| 12 | `nemochonk` | — | — | — | — | — | — | — | `host_ram_unavailable_on_6card_lab` (not pinned in NC7) |

## 5. Audits & Exit Gate

- **Codex Astra 6.3 (`xhigh`, `-s read-only`, `task-132234`):** `BLOCK` (`0` P0, `6` P1, `7` P2) — **all 6 P1s & 7 P2s fixed** (`inkling2` mixed-spec `T_total_dev → null`, `deepseek41` whole-run EP separated from decode steps & `sha_eq=null` on RAM-guard exit, `ltx25` `dit_context_ms` + `host_wall_stage_timers` label, explicit denominator/H2D/gap status fields, `empty_kernel N=500` range `0.328–1.961 µs/k` & unisolated `steve-b70s` conclusion, `lint_core.py` exact `frozenset` + negative tests, `probe_neo40734_launch.cpp` invalid-timestamp/stdout-error checks, `muse_glimmer` inclusive-bucket flag, `minimax_h3` `2.53×` video vs `2.46×` combined VAE).
- **Gemini 4 Carbon Pro (DoD audit `19c9dc38` + Phase 1 Wave-72 scout `d8d3da34`):** Audit `PASS_WITH_FIXES` (`0` P0, `5` P1, `9` P2) — **all 5 P1s & doc/roster P2s fixed** (`roster_12_families_v0.json` `inkling2` `kv=f16`, `qwen4` `kv=q8_0`, `deepseek41` `prof0` vs `prof1` reconciliation, `lint_core.py` exact `frozenset`, Astra verdict recorded). Phase 1 scout delivered (`ggml_types.hpp`, `device_weight.hpp`, `prof_hook.hpp`, 9 freed headers `65 → 56`, `0/21` `xe2_dsv41_*` affected, exact G0–G2 gaps for 5/12 direct families).
- **Exit criteria:** 12/12 roster frozen; 11/12 live + 1/12 honestly pinned (`nemochonk`); Lossless (`EXACT`, `f16` KV) and Opt-In ledgers strictly separated; NEO `40734` anomaly re-measured on one host; `TOTAL_NEW_GPU_FAULTS=0`.
