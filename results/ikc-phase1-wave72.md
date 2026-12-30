# Wave-72 — IKC Phase 1 Receipt

**Date (UTC):** 2026-12-29 · **Host:** `steve-TURIND8-2L2T` (6× Arc Pro B70, Card 4 = `0000:a3:00.0`, 15 GiB RAM + 35 GiB swap)  
**Base Commit:** `dce22cd743` · **Compiler:** `icpx 2026.1.1` · **AOT ocloc:** `26.44.40734.8` (IGC `2.43.9`) · **System NEO:** `26.22.38646.7`  
**models:** `opus=W72 kimi=W72 astra=W72 carbon=W72`  
**playbook:** `no-change(IKC Phase 1 chokepoint split, decoupled Card-4 oracle tests, and 5/12 direct-family G0-G2 receipts)`

## Summary

IKC Phase 1 cleared all **9/9** Phase-0a-triaged chokepoint headers (`kernel_gate_env_allowlist.json`: **`65 → 56`**, `0` added; `mutable_sites=12`), verified **`+0/+0/+0`** `.ze_info` parity (`71/6421`, `6/19/31`, `new_or_changed=[]`) with **6,421/6,421** `.ze_info` variants exact and **0** `.text.*` diffs inside the 9 freed headers, measured `qwen4_iq3_iq12_moe_dpas` across all 7 types (including `IQ1_S`), and delivered **E2E non-regression receipts for 4/5 direct families live + `nemochonk` Card-4 standalone `experimental` control** (full-model `nemochonk` E2E remains pinned from Phase 0c, `host_ram_unavailable_on_6card_lab`) with **`TOTAL_NEW_GPU_FAULTS=0`**. Per `#746` and `docs/ikc-consensus-plan.md` §2.1–2.2, E2E host-wall / 2-repeat non-regression PASS is explicitly separated below from strict per-bucket device-timestamp `P` and `G2` qualification (marked `unqualified` where device-timestamp `P` or fully bound zero-diff prerequisites are absent).

- **Publication boundary preserved:** Zero external IKC publication (`neural.download/ikc`, public `ikc.pyz`, upstream PRs).
- **Stage 3A hold preserved:** `0/21` `xe2_dsv41_*` headers demoted; `0` edits under `arcane/include/kernels/video/`.

## 1. Track 1A — Chokepoint Split (`65 → 56`, `0` Added)

- **3 new env-free `MIT-0` headers:** `arcane/include/loaders/ggml_types.hpp`, `arcane/include/runtime/device_weight.hpp`, `arcane/include/runtime/prof_hook.hpp` (`ALL_3_HEADERS_ALL_3_MODES_OK` under `B70_SHARED_HOST_ONLY`, `B70_GGUF_METADATA_ONLY`, and both).
- **9 chokepoint-freed headers (`total_env_headers=0` under `--no-allowlist`):** `xe2_q4k_uniform.hpp`, `xe2_q8p_dpas_m8.hpp`, `xe2_q8p_qkv_grouped_m8.hpp`, `xe_lpg_muse_tiles.hpp`, `xe2_shexp_dpas_m8.hpp`, `xe2_depth_mix.hpp`, `xe2_nvfp4.hpp`, `xe2_xebit4_dpas_m8.hpp`, `xe2_qwen35_gdn_fused.hpp`.
- **87 explicit `::b70::prof_emit` call sites** (`51` production, `36` test); `env-check --strict-allowlist` = `ok: true, scanned=89, total_env_headers=56, transitive_only=16, mutable_sites=12, violations=[], stale_allowlist=[]`.
- **`g0-validate --all`:** `4/4 ok: true` · **`test_ikc_phase0a_negatives.py`:** `120/120 OK`.

## 2. Build, `.ze_info` & Embedded `.zebin` Audit

| Binary | SHA-256 | Images / Kernels | Spills / Priv / TB | vs `v2.8` |
| --- | --- | --- | --- | --- |
| `b70_engine` (`arcane`) | `2c99f7ce…f848970` | `71 / 6421` | `6 / 19 / 31` (`+0/+0/+0`) | `new_or_changed=[]` (dual-installed) |
| `arcane_ltx25` | `b5f584fb…a38112b` | `59 / 59` | `0 / 0 / 0` | Byte-identical to `v2.8` |
| `arcane_minimax_h3` | `cdc3ee89…b1635ef` | `56 / 56` | `0 / 0 / 0` | Byte-identical to `v2.8` |
| `arcane_tokenizer` | `e3fac7e6…c3d99d` | host | — | Byte-identical to `v2.8` |

- **Embedded `.zebin` scan (`v2.8` `ccea4674…` vs Wave-72 `2c99f7ce…`):** **6,421/6,421** `.ze_info` variants exact match; **6,385/6,407** unique-name `.text.*` sections byte-identical (14 repeated kernel names across images account for `6,421 − 6,407`); **0** diffs inside the 9 chokepoint-freed headers. **22** unrelated kernels showed ±64 B/scheduling IGC rebuild diffs (`swa_relpe_q4::AttentionK<false>`, `dsv41_f32_fast`, 18 `dsv41_mla_fast`, 2 `muse::iqstrip::dev::UnpackKernel<19|29,32>`). Accordingly, no `--zero-diff-isa-receipt` bypass was claimed, and full live A/A-calibrated ABBA CI was executed (`host_wall_decode_ms` for `qwen4`/`muse_glimmer`; 2-rep repeat hash + byte-identical `v2.8` binaries for `ltx25`/`minimax_h3`).

## 3. Direct Families (`5/12`) E2E Non-Regression vs. Strict `L/N/X/P` & `G2` Qualification (`#746`)

| Family | Mode / Setup | Parity / Checks | Perf / CI (`threshold=0.99`) | E2E Non-Regression | Strict Per-Bucket `P` / `G2` (§2.1–2.2) |
| --- | --- | --- | --- | --- | --- |
| **`qwen4`** | Card 4, Lossless `f16` KV (`host_wall_decode_ms`) | Exact SHA `245b0366…` all runs; `B70_PROF=0` clean; `B70_PROF=1` `31` decode buckets (`858.7` launches/stp) | Initial `n=4`: `INCONCLUSIVE_UNDERPOWERED` (`n_req=5`); powered `n=8` (`16` pairs): `geom=1.001655`, `student_t_lcb=0.998863`, `bootstrap_lcb=0.999506` *(2-proc smoke: `262.53/261.63` vs `265.32/263.22 ms`, `~0.8%` noise)* | **`PASS`** (host-wall E2E) | **`unqualified`** (`host_wall_decode_ms` ≠ device-timestamp `P`) |
| **`muse_glimmer`** | Card 4, Lossless `f16` KV (`host_wall_decode_ms`) | Exact SHA `a6c741b9…` all runs; `B70_PROF=0` clean; `B70_PROF=1` `26` `muse_decode` buckets (`514.8` launches/stp); `q8p_shortlist` **`28/28`** (`0-ULP`, `34` kernels `0/0/0`) | `n=4` (`8` pairs): `geom=0.999704`, `student_t_lcb=0.999107`, `bootstrap_lcb=0.999288` | **`PASS`** (host-wall E2E) | **`unqualified`** (`host_wall_decode_ms` ≠ device-timestamp `P`) |
| **`nemochonk`** | Card 4 standalone (`sycl_event_profiling`, `gpu_device_event_ms`) | `311/311` `0-ULP`, `26` kernels `0/0/0`; A/A cold `0.998–1.006×`, warm `0.985–1.010×` | Cold `1.864×–11.016×`, warm `2.262×–11.313×` (`M1/M8/M64` GPU-vs-GPU); E2E pinned Phase 0c (`host_ram_unavailable_on_6card_lab`) | **`pinned`** (Phase 0c); standalone **`PASS_experimental`** | **`experimental`** (`MXFP4`, standalone device-event control only) |
| **`ltx25`** | 4× B70 `--no-256grf` | Exact 6-key repeat hash `a44ba061…`; `59/59 0/0/0` | `5,011.51 / 4,997.71 ms` (2 reps; byte-identical `v2.8` binary) | **`PASS`** (2-rep repeat hash) | **`unqualified`** (2 repeats alone; missing bound zero-diff prerequisites or calibrated device-timestamp `P`) |
| **`minimax_h3`** | 2× B70 FP32 VAE `--no-mp4` | Exact 4-key repeat hash `0337218c…` (`video_latents`, `audio_latents`, `rgb24`, `wav`); `56/56 0/0/0` | `97,270.88 / 97,657.80 ms` (2 reps; byte-identical `v2.8` binary) | **`PASS`** (2-rep repeat hash) | **`unqualified`** (2 repeats alone; missing bound zero-diff prerequisites or calibrated device-timestamp `P`) |

- **`minimax_h3` harness note:** The initial run rejected `'mp4': ''` under `--no-mp4`; `/tmp/ikc1/run_phase1_g2.py` was patched to pop empty `'mp4'` only when `'--no-mp4'` is in `cmd`, then re-verified cleanly with exit `0`.
- **Fault delta:** `TOTAL_NEW_GPU_FAULTS=0`, `TOTAL_NEW_JOURNAL_ERRORS=0` across initial run, rerun, and all Card-4 standalone tests.

## 4. `qwen4_iq3_iq12_moe_dpas` 7-Type Card-4 Measurement (`oracles_v0.json`)

- **Standalone binary:** `138` kernels, `0/0/0` spills/priv/tb, `24` cases/type across all 7 types (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`), declared `error_bound=0.001` (`status: experimental`, `mode: LOSSY`).
- **`normal_bounded` (FP16-representable SwiGLU, `swiglu_fp16_overflow_count=0`):** **7/7 PASS `<= 0.001`** (`IQ3_S=0.0004337`, `IQ3_XXS=0.0003925`, `IQ2_S=0.0004075`, `IQ2_XS=0.0004048`, `IQ2_XXS=0.0004394`, `IQ1_M=0.0004142`, `IQ1_S=0.0004086`; `min_cosine=0.9999998868`, `nan=0, inf=0`).
- **Out-of-domain `stress_fp16_max` (recorded honestly, not hidden):** **7/7 FAIL `0.001`** (`max_rel_l2=0.99834–0.999999`, `504,048` total SwiGLU FP16 overflows / `60,030–74,886` per type, `nan=0, inf=0`) caused by the production FP16 SwiGLU intermediate clamp in `xe2_iq3_moe_dpas_m8.hpp:491-493` and `xe2_iq12_moe_dpas_m8.hpp:630-632`. Kept `status: experimental` pending a model-level `task_gate_id` and FP16 SwiGLU range ceiling.
