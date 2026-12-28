# Wave-NC2 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` SLRU Hot-Expert Cache, `xetile16` MXFP4 MoE & Safe H2D Receipt

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, `0000:43:00.0`), **Card 0** only
- **Date:** `Dec 28 (UTC)` (`2026-12-28`) · `git_head = 82b2d377bc1a0b049412f1a6eef786c4f1cc176c` (from receipt JSON)
- **Result JSON:** [results/nemochonk-1x-wave2.json](nemochonk-1x-wave2.json) · Prior wave: [results/nemochonk-1x-wave1.md](nemochonk-1x-wave1.md) · Benchmark runner: [scripts/bench_nemochonk_nc2.py](../scripts/bench_nemochonk_nc2.py)
- **`WAVE_NC2_PASS=1 TOTAL_NEW_GPU_FAULTS=0 runs=11/11 aborted=None`** · All runs `--kv f16 --mode lossless` with exact golden token SHA-256
- models: opus=NC2-impl+audit-fix kimi=NC2-harness+bench+receipt astra=NC2-audit+final-recheck(P0=0,P1=0,P2=1-fixed) carbon=NC2-scout+audit
- playbook: updated(PATTERNS.md,ANTI-PATTERNS.md)

## Headline Summary (Honest Scope — Warm Diagnostic, Not Cold OOD)

Wave-NC2 turns the Wave-NC1 host-RAM `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` bring-up into a cached, fast-decode lane on one 32 GiB B70 (`--kv f16 --mode lossless`): a **24,604 MiB SLRU hot-expert VRAM cache** (`cache_slots=7719` at `ctx=4096`, `53.8%` of expert bytes) plus `xetile16` MXFP4 MoE kernels, with `prefetch=0` and `direct_dma=0` safe defaults.

- **Throughput label: `warm_diagnostic_abba` — warm OS-cache 6-token diagnostic ABBA after identical-prompt warmup; NOT a cold-cache OOD headline** (verbatim receipt note: `"Warm OS-cache 6-token diagnostic ABBA after identical-prompt warmup; not a cold-cache OOD headline"`). Prompt is the fixed 6-token `"The capital of France is"`, `--ctx 4096 --gen 32`.
- **Decode (`0→1→1→0`):** `arm0 = 7.06 / 6.44 tok/s` (mean **`6.75 tok/s`**), `arm1 = 17.65 / 17.73 tok/s` (mean **`17.69 tok/s`**; JSON raw `17.689999999999998`), speedup **`2.62×`** vs `arm0` (`decode_tok_s_speedup_arm1_over_arm0 = 2.6207407407407404`) and **`8.98×`** vs Wave-NC1 warm OS-cache `1.97 tok/s`.
- **Prefill (`0→1→1→0`):** `9.4 / 9.7 / 9.7 / 9.4 tok/s` — mean **`9.40 → 9.70 tok/s`** (`1.03×`, `prefill_tok_s_speedup_arm1_over_arm0 = 1.0319148936170213`), **`24.25×`** vs Wave-NC1 `0.4 tok/s` bring-up prefill.
- **Exactness & faults:** all **11/11** runs produced golden SHA-256 **`c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`** (`all_sha_match=true`, `sha_mismatches=[]`, `aborted_reason=null`, `pass=true`). Kernel journal fault counter stayed **`4468 → 4468`** (`TOTAL_NEW_GPU_FAULTS=0`, `journal_qualification_ok=true`).
- **Opt-in prefetch lever:** `optin_prefetch` (`B70_NEMOCHONK_PREFETCH=1`, `B70_NEMOCHONK_DIRECT_DMA=0`) hit **`20.0 tok/s`** decode — **`+13.1%`** over default `prefetch=0` (`17.69 tok/s` warm ABBA mean). Kept **opt-in (`prefetch=0` default)** pending Wave-NC3 multi-prompt ABBA.
- **Rollback attribution:** disabling `xetile16` alone (`rollback_xetile16`) still runs at `16.74 tok/s` with the cache on; disabling the VRAM expert cache (`rollback_vramexpertsmib`, `B70_NEMOCHONK_VRAM_EXPERTS_MIB=0`) drops decode back to `6.58 tok/s`. The **SLRU hot-expert cache is the dominant live lever**, with `xetile16` contributing a smaller incremental decode gain plus higher expert GEMM bandwidth. No model server left running.

## Binary, Tokenizer & `.ze_info` Chain

- **Final binary SHA-256:** `e855cbbb8cc0207cfd855f521149bb98072993557257a2e6a38b7cb352d3764a` (`binary_bytes = 286485296`) — verified identical on disk at both `arcane/build/b70_engine` and `~/.local/bin/b70_engine`.
- **Tokenizer (`arcane_tokenizer`) SHA-256:** `e3fac7e64aa716104879c24123fc1a67f76cfcfdbd95ee268163d0fffec3d99d` — verified identical at `arcane/build/arcane_tokenizer` and `~/.local/bin/arcane_tokenizer`.
- **Whole-binary `.ze_info --baseline` three-step chain** (verified against `/tmp/nc2/engine_zeinfo_diff.json`, `engine_zeinfo_diff_v2.json` and `engine_zeinfo_diff_v3.json`; Wave-NC1 baseline `09a372880ca72f0db3be82886c1d67706d7e6b120b88b77944202b5b82650ae2`):

| Step | Baseline SHA-256 → Candidate SHA-256 | `.ze_info --baseline` result |
|---|---|---|
| 1 | `09a372880ca72f0db3be82886c1d67706d7e6b120b88b77944202b5b82650ae2` → `3c2b1ab0c5747c757859053ec2bac4da6c833e9306304362978ce87708bbb530` | `images=67 (+0), kernels=6250 (+10), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]` |
| 2 | `3c2b1ab0c5747c757859053ec2bac4da6c833e9306304362978ce87708bbb530` → `791643d27b55bcc43df01e5875fcc0e237a7a1752fa9372a59e0747ec54e5ddc` | `images=67 (+0), kernels=6250 (+0), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]` |
| 3 | `791643d27b55bcc43df01e5875fcc0e237a7a1752fa9372a59e0747ec54e5ddc` → `e855cbbb8cc0207cfd855f521149bb98072993557257a2e6a38b7cb352d3764a` | `images=67 (+0), kernels=6250 (+0), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]` |

Net vs Wave-NC1: `+10` new kernels (`6240 → 6250`), `images` unchanged (`67`), and **zero** increase in `spills`, `private_kernels` or `thread_buffer_kernels`, with `new_or_changed=[]` at every step (no pre-existing kernel codegen changed).

## Unit / GPU / CI / Statistical Gates

| Gate | Result | Detail |
|---|---|---|
| `test_nemochonk_ops_cpu` (ASan/UBSan) | **`1,493,877 / 1,493,877` PASS** | Exact CPU property/operator suite |
| `test_nemochonk_ops_gpu` (Card 0) | **`571 / 571` PASS** | Decoupled GPU test `.ze_info`: `32` kernels, `0` spills/priv/tb |
| `test_nemochonk_mxfp4_xetile16_gpu` (Card 0) | **`199 / 199` PASS** | `40` kernels, `0` spills/priv/tb; A/A calibration ratios `0.9949–1.0070` (exact `0.994853–1.006968`); `--skip-bench` re-run after narrowed `d_hi` catch: **`187 / 187` PASS**, `0` spills/priv/tb |
| `abba-ci --threshold 0.99` | **6/6 GPU-vs-GPU buckets PASS** | Exact ratios/LCBs below (`n=16`, `alpha=0.05`, `t_critical=1.753050355699088`, `bootstrap_seed=20261227`); summary `aa_calibration` is `null` (A/A measured separately above) |
| `test_xetile16_v0_registry_cpu` (ASan/UBSan) | **`655 / 655` PASS** | Registry contract + golden vectors |
| `g0-validate nemochonk_mxfp4_g0_manifest.json` | **`ok: true`** | G0 manifest validation after final oracle prose fix |
| `test_arcane_kernel_gate.py` | **`10/10 OK`** | Kernel gate unit tests |
| `env-check --strict-allowlist` | **`ok: true`** | Strict allowlist env check |
| `env-check --no-allowlist` on `xetile16_v0.hpp` & `nemochonk_ops.hpp` | **`ok: true`** | Both headers zero-env clean |
| Journal fail-closed unit test | **`JOURNAL_FAIL_CLOSED_UNIT_TEST=PASS`** | Live runner aborts closed on journal faults |

### `abba-ci --threshold 0.99` GPU-vs-GPU CI Summary (`/tmp/nc2/pilot2_abba_ci_summary.json`, verbatim)

All 6 buckets have `ok: true`, `verdict: PASS`, `n: 16`, `threshold: 0.99`, `alpha: 0.05` and `aa_calibration: null`:

| Bucket | `geom_mean_ratio` | `student_t_lcb` | `bootstrap_lcb` |
|---|---:|---:|---:|
| `mxfp4_expert_up_M1` | `2.6912635081131047` | `2.6667038271087486` | `2.671909267219234` |
| `mxfp4_expert_down_M1` | `1.867931114443249` | `1.860962462259571` | `1.8613128947139914` |
| `mxfp4_expert_up_M8` | `5.713488214124556` | `5.645609023289535` | `5.656494041434562` |
| `mxfp4_expert_down_M8` | `4.18498035879939` | `4.13262433332719` | `4.141162785758704` |
| `mxfp4_expert_up_M64` | `9.357865228354376` | `9.160786532525503` | `9.1684197198583` |
| `mxfp4_expert_down_M64` | `7.130688365105244` | `7.037839919560246` | `7.041083120640285` |

**CPU-vs-GPU pack bucket separated from device-vs-device CI:** `mxfp4_pack_gpu` compares `pack_cpu` (`steady_clock` wall time, `native_mean_ms = 0.313894` ≈ `0.3139 ms`) against `launch_pack_xetile16_mxfp4` (GPU device-event command time, `candidate_mean_ms = 0.012917` ≈ `0.0129 ms`), giving **`24.33×`** (`geom_mean_speedup = 24.332975`, `timing_basis = "cpu_wall_ms_vs_gpu_device_event_ms"`). Because CPU wall and GPU device-event clocks measure different quantities, it is reported separately and excluded from the 6-bucket device-vs-device CI.

## Live Card-0 Suite (`results/nemochonk-1x-wave2.json`, Final Binary `e855cbbb...`)

Configuration flags: `--kv f16 --mode lossless --ctx 4096 --gen 32` (except `ctx32768_smoke` at `--ctx 32768`), prompt `"The capital of France is"`, `B70_PROF=0` except `prof_diagnostic`.

- **Arm definitions:** `arm0` sets `B70_NEMOCHONK_XETILE16=0, B70_NEMOCHONK_VRAM_EXPERTS_MIB=0, B70_NEMOCHONK_PREFETCH=0, B70_NEMOCHONK_DIRECT_DMA=0` (`cache_slots=0`, VRAM `5.36 GiB`). `arm1` is Wave-NC2 defaults (`xetile16=1, cache=auto [24,604 MiB, cache_slots=7719], prefetch=0, direct_dma=0`, all NC2 env keys unset, VRAM `29.39 GiB`).

| Run (`tag`) | Section | Decode `tok/s` | Prefill `tok/s` | VRAM (`GiB`) | Golden SHA | New GPU faults |
|---|---|---:|---:|---:|---|---:|
| `warmup_arm1` | `warmup` (untimed for ABBA) | `0.95` (cold/warming load) | `0.2` | `29.39` | `c5ed0c68…49a73` match | `0` |
| `abba_0_arm0` | ABBA `0` | `7.06` | `9.4` | `5.36` | match | `0` |
| `abba_1_arm1` | ABBA `1` | `17.65` | `9.7` | `29.39` | match | `0` |
| `abba_2_arm1` | ABBA `1` | `17.73` | `9.7` | `29.39` | match | `0` |
| `abba_3_arm0` | ABBA `0` | `6.44` | `9.4` | `5.36` | match | `0` |
| `prof_arm0` | `prof_diagnostic` (`B70_PROF=1`, excluded from warm ABBA) | `6.7` | `9.8` | `5.36` | match | `0` |
| `prof_arm1` | `prof_diagnostic` (`B70_PROF=1`, excluded from warm ABBA) | `14.12` | `9.6` | `29.39` | match | `0` |
| `rollback_xetile16` | rollback (`B70_NEMOCHONK_XETILE16=0`) | **`16.74`** | `9.0` | `29.39` | match | `0` |
| `rollback_vramexpertsmib` | rollback (`B70_NEMOCHONK_VRAM_EXPERTS_MIB=0`) | **`6.58`** | `9.9` | `5.36` | match | `0` |
| `optin_prefetch` | opt-in lever (`B70_NEMOCHONK_PREFETCH=1`, `DIRECT_DMA=0`) | **`20.0`** | `10.0` | `29.39` | match | `0` |
| `ctx32768_smoke` | long-context smoke (`--ctx 32768`) | **`17.57`** | `9.9` | **`29.39`** (`<= 30.1 GiB` cap, `vram_within_cap=true`) | match | `0` |

Full golden SHA on every run: **`c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`** (output text `" Paris. It is the largest city in France and one of the most visited cities in the world. Paris is known for its iconic landmarks such as the Eiffel Tower"`).

Additional verbatim details:
- `ctx32768_smoke`: decode `32 tok in 1764.73 ms` (`17.57 tok/s`), prefill `6 tok in 607.09 ms` (`9.9 tok/s`), `cache_slots=7629` (`vram_gib=29.39 <= vram_cap_gib=30.1`).
- `optin_prefetch`: decode `32 tok in 1550.37 ms` (`20.0 tok/s`), prefill `6 tok in 597.54 ms` (`10.0 tok/s`).
- `prof_diagnostic` (`prof_diagnostic_excluded_from_warm_abba=true`): on `arm1` decode, `h2d_copy` fell from `32.644 → 6.945 ms/step` (`28.0 → 21.3` lnch/step on misses), `moe_up` ran at `433.3 GB/s` (`1.080 ms/step`), `moe_down` at `285.9 GB/s` (`1.637 ms/step`), and `moe_pack_xetile16` at `479.0 GB/s` (`0.411 ms/step`); decode `wall` `141.136 → 62.439 ms/step`. Remaining decode idle gap is `moe_down -> h2d_copy` (`20.896 ms/step`, `21.3` misses/step) plus `stage_cpu_memcpy` (`12.448 ms/step` host time).

## Earlier Diagnostics, Fault Isolation & Edge Smokes

### Diagnostic Binary `791643d2...` (`B70_PROF=1` & edge smokes, `TOTAL_NEW_GPU_FAULTS=0`)

- **SLRU cache efficiency:** hit rate **`69.81%`** (`slots=7719 resident=2963 hits=6852 misses=2963 evictions=0 overflow=0`), PCIe H2D traffic **`31,285.3 → 9,444.6 MiB`** (**`3.31×` less**). Cache slab banner: `24604 MiB, 53.8% of the experts, advise=1 prewarm=0`.
- **Kernel bandwidth (`B70_PROF=1` decode on `791643d2...`):** `moe_up` **`427.5 GB/s`** (`4.14×` vs raw), `moe_down` **`285.9 GB/s`** (`1.89×` vs raw), `moe_pack_xetile16` **`469.4 GB/s`**.
- **Positive edge smokes on `791643d2...` (`0` faults):**
  - `B70_NEMOCHONK_VRAM_EXPERTS_MIB=100` (tiny-cache stress): `cache_slots=31`, `overflow=273`, `SHA=PASS`, **`6.52 tok/s`** decode (overflow path exercised cleanly).
  - `B70_VRAM_CAP_MIB=16384` (16 GiB card cap): `VRAM=13.50 GiB`, `cache_slots=2614`, `hit_rate=69.62%`, `SHA=PASS`, **`18.02 tok/s`** decode — automatic cache sizing honors the universal VRAM cap without OOM.

### Fault Isolation on Intermediate `3c2b1ab0...` → Permanent Fail-Closed Fix

- **Cause (software/transport configuration defect, fixed per repo software-fault policy):** enabling `direct_dma=1` (`B70_NEMOCHONK_DIRECT_DMA=1`) for H2D over **unpinned file-backed `fuseblk`/`mmap` pages** caused a `225.87 ms/step` (`10.63 ms/call`) `h2d_submit` stall plus **`6` `class=bcs Engine memory CAT error [18]: -EINVAL` GPU faults** during `rollback_xetile16` on intermediate binary `3c2b1ab0...`.
- **Fix:** flipped default to **`direct_dma=false`** and added a **3-layer fail-closed guard** refusing `DIRECT_DMA=1` unless host pages are RAM-prewarmed (`B70_NEMOCHONK_PREWARM=ram`). Verified on final binary `e855cbbb...` with negative test `B70_NEMOCHONK_DIRECT_DMA=1` → exit code **`NEG_DMA_RC=2`** and explicit refusal:
  `ERROR: B70_NEMOCHONK_DIRECT_DMA=1 requires B70_NEMOCHONK_PREWARM=ram (file-backed mmap triggers Xe BCS CAT errors)`.
- Final binary `e855cbbb...` then completed all `11/11` live runs with `TOTAL_NEW_GPU_FAULTS=0` and `journal 4468 → 4468`.

## Audit Summary

1. **Carbon Pro audit:** `PASS_WITH_FIXES` (findings folded into Track A/B fixes).
2. **Astra initial audit:** `BLOCK P0=0 P1=7 P2=8` → Track A/B fixes applied.
3. **Astra final audit:** `BLOCK P0=0 P1=2 P2=4` → fixed all `2` P1 and `4` P2 findings.
4. **Astra re-check:** `BLOCK P0=0 P1=0 P2=1` — sole remaining item was prose wording `tested 1..64` in [oracles_v0.json](../arcane/include/kernels/registry/oracles_v0.json) (line 126), which overstated the tested group-count domain. Immediately corrected to the exact tested set (`tested with 1, 6, 8, and 10 groups, including 10-group M1 and 8x8 M64 workloads`) and re-validated with `g0-validate nemochonk_mxfp4_g0_manifest.json` → **`ok: true`**. Narrowed `d_hi` catch re-run of `test_nemochonk_mxfp4_xetile16_gpu --skip-bench` passed `187 / 187`.

## Pilot #2 Status (`experimental` → Deferred G3 `stable` Graduation)

Pilot #2 **stays `"experimental"`** — `@status` in [xetile16_v0.hpp](../arcane/include/kernels/registry/xetile16_v0.hpp), `status` in [layouts_v0.json](../arcane/include/kernels/registry/layouts_v0.json), [oracles_v0.json](../arcane/include/kernels/registry/oracles_v0.json), [nemochonk_mxfp4_g0_manifest.json](../arcane/include/kernels/registry/nemochonk_mxfp4_g0_manifest.json), and [test_nemochonk_mxfp4_xetile16_gpu.cpp](../arcane/tests/test_nemochonk_mxfp4_xetile16_gpu.cpp) remain unchanged.

G3 `stable` graduation is deferred to Wave-NC3 with this explicit 4-item checklist:

1. **Split decoupled GPU test binaries below `< 30` kernels** (current `test_nemochonk_mxfp4_xetile16_gpu` has `40` kernels; `test_nemochonk_ops_gpu` has `32`), keeping `0` spills/priv/tb.
2. **Matched GPU-vs-GPU pack bucket in `abba-ci`** so CI covers **7/7** buckets (replacing the separated CPU-wall-vs-GPU-event `mxfp4_pack_gpu` bucket with a like-for-like GPU device-event comparison).
3. **Run A/A calibration *before* candidate timing** so `aa_calibration` populates the CI summary JSON (currently `null` even though standalone A/A ratios measured `0.9949–1.0070`).
4. **Preregister an A/A-derived gross-regression threshold in the live runner** (rather than an uncalibrated fixed cutoff).

## Wave-NC3 Candidates

1. **Evaluate `prefetch=1` default** (`B70_NEMOCHONK_PREFETCH=1` reached `20.0 tok/s`, `+13.1%` over default `prefetch=0` `17.69 tok/s`) with multi-process/multi-prompt ABBA and `0` faults.
2. **`PREWARM=ram` / pinned staging + OOD multi-prompt cold/warm suite** — move past the single-prompt `warm_diagnostic_abba` to out-of-distribution prompts with explicit cold vs RAM-prewarmed page-cache states (and safely re-evaluate `direct_dma` only on prewarmed/pinned pages).
3. **`mtp-Q8_0.gguf` speculative decoding** (`3.288 GiB` shard already staged) with target-verified Lossless token parity.
4. **Pilot #2 G3 `stable` graduation** via the 4-item checklist above.

## Playbook Curation

Merged first-principles, non-wave-log entries into the playbook:
- `playbook/PATTERNS.md` — *SLRU Hot-Expert Cache in Capped VRAM Over Host-RAM MoE Weights (With Safe Staged H2D)* (Section 5).
- `playbook/ANTI-PATTERNS.md` — *Direct DMA H2D from Unpinned File-Backed FUSE `mmap` Pages* and *Mixing CPU-Wall and GPU-Event Timings in One CI Bucket (and Skipping Pre-Benchmark A/A Calibration)*.
