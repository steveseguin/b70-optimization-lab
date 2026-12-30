# Wave-75M5B1 — MiniCPM-o 5.5 CausalVocoder (`1.83×` Speedup, `−12.79 MiB` VRAM)

models: opus=W75M5B1 kimi=W75M5B1 astra=W75M5B1 carbon=W75M5B1
playbook: docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md

## Summary
Eliminated `im2col`, the `23.43 MiB` `columns_` buffer, and `dot_tail` in `arcane/src/models/minicpmo_vocoder.hpp`:
- Direct tiled Conv1d kernel (`local=(1,64)`, `4` SIMD16 SGs × `16` lanes, `grf_size<128>`, `sub_group_size<16>`, zero banned shuffles/broadcasts, `sycl::fma`, partial-tile spare-row clamping for `post` `18` outputs).
- `Pitch==true` (`cond` 5 layers) retains `RowSum` compensated summation + ELU for exact `f0 > 10.0f` voiced gating.
- Fused branch accumulation (`BranchMode` 0/2/3, aliasing `1 -> 0` to drop duplicate kernel instantiation).
- Disjoint `conv_scratch_` routing with explicit address-range overlap throws in `convolution()`, `snake()`, and `leaky_repeat()`.
- Raised `kBlockFrames` `16 → 50` (48-frame chunking for `>50`) with exact F0-withhold-3-frame `excite()` `lead` phase-reset cadence (verified across 24,400 schedule cases by Codex Astra 6.3).
- Async `staging_busy_` H2D upload on in-order queues, preserving `!in_order_` fallback.

## Card-4 (`0000:a3:00.0`) ABBA Results (`Base → Opt → Opt → Base`, `DIFF=0` Faults)
| Metric | `HEAD` Baseline (pooled mean) | Wave-75M5B1 (pooled mean) | Speedup / Delta |
|---|---:|---:|---:|
| Full 3.16 s turn (standalone Vocoder only) | `122.11 ms` (`RTF 0.0386`) | **`66.76 ms` (`RTF 0.0211`)** | **`1.83×`** |
| Window 0 / 1 / 2 | `33.59 / 40.63 / 47.88 ms` | **`15.52 / 19.27 / 31.97 ms`** | **`2.17× / 2.11× / 1.50×`** |
| Vocoder VRAM | `111.65 MiB` | **`98.87 MiB`** | **`−12.79 MiB`** |
| Standalone component `.ze_info` | `34` kernels `0/0/0` | **`17` kernels `0/0/0`** | **`−17` kernels** |

- **Estimator note (`#790`):** Table means are pooled iteration means (`122.1108 ms` base, `66.7603 ms` opt). Equal-weight arm-pair averages of per-arm `median_turn_ms` (`base1`/`base2` and `opt1`/`opt2`) are **`122.09445 ms`** base and **`66.75945 ms`** opt (`1.829×`).

## Parity, Scope Distinctions & Gates
- **Numerical parity distinction (NOT bit-exact):**
  - **Oracle parity (Card 4 vs `t2w_pcm_24k.f32`, 75,840 samples):** `cos=0.999999999`, `rmse=3.236862e-6`, `max_abs=4.43086e-5` (**close FP32 numerical agreement, NOT bit-exact**). Only `begin_turn(42)` reset repeatability is bit-exact (`0.0`); all edge cases (`1, 16, 50` final-only, `17+3`) passed.
- **Resource count distinction (standalone vs combined binary):**
  - Standalone CausalVocoder `.ze_info`: `1` image, `17` kernels, **`0/0/0`** spills/private/thread-buffer.
  - Combined full binary `.ze_info`: `73` images, `6,500` kernels (`−24` vs `6,524` combined with 5A), unchanged at **`6/19/31 (+0/+0/+0)`**, `MCO_RESOURCE_KERNELS=[]`.
- **Latency scope distinction:**
  - Standalone Vocoder turn latency (`66.76 ms`, `1.83×` component speedup) is distinct from integrated live unit latency and full end-to-end omni request latency — **never multiply standalone component speedups** (Talker `12.88×` × Vocoder `1.83×` is not an end-to-end speedup).
- **`env-check --no-allowlist`:** `ok: true`, `66/0/0/0/0/0`.
- **Live Card-4 full-omni E2E (`88936d085314...`):** `passed: true`, `token2wav` VRAM `1069 → 1056 MiB`, `cos_vs_oracle_wav = 0.999999900`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Audits:** Carbon Pro `PASS` (`0/0/4`, 2 clean P2s fixed); Codex Astra 6.3 `0/2/1` (24,400 phase-cadence cases matched `HEAD`; harness final-only `T * kHop` fixed).
- **CPU tests:** `test_minicpmo55_stage5b1_cpu.py` (offline checks + `#790` receipt arithmetic check; fixture test skips cleanly when `/mnt/fast-ai` is absent), `test_minicpmo55_stage4b_cpu.py` `13/13 OK`.
