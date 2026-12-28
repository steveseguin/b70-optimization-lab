# Wave-NC3 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` Multi-Prompt OOD ABBA, `prefetch=1` Default, Safe RAM-Prewarm Direct DMA & Pilot #2 MXFP4 G0–G2 Receipt

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 only), **117 GiB** host RAM class
- **Date:** `Dec 28 (UTC)` (`2026-12-28`) · `git_head = 32edb6fdce09a1fc04792454954b9be0e384e53b` (from receipt JSON)
- **Result JSON:** [results/nemochonk-1x-wave3.json](nemochonk-1x-wave3.json) · Prior wave: [results/nemochonk-1x-wave2.md](nemochonk-1x-wave2.md) · Benchmark runner: [scripts/bench_nemochonk_nc3.py](../scripts/bench_nemochonk_nc3.py) · MXFP4 manifest: [arcane/include/kernels/registry/nemochonk_mxfp4_g0_manifest.json](../arcane/include/kernels/registry/nemochonk_mxfp4_g0_manifest.json)
- **`WAVE_NC3_PASS=1` · `TOTAL_NEW_GPU_FAULTS=0` · `runs=27/27` (`pass=true`, `aborted_reason=null`, `fail_closed_errors=[]`)** · All runs `--kv f16 --mode lossless`, fresh one-shot processes, kernel journal `4469 → 4469`, no model server left running
- models: opus=Track-A1(nemochonk_graph.hpp) kimi=Track-B(ops+tests+manifest+bench_nc3)+receipt astra=high-audit+final-confirm carbon=scout+audit
- playbook: updated(PATTERNS.md,ANTI-PATTERNS.md)

## Headline Summary (Regimes Kept Strictly Separate)

Wave-NC3 promotes `prefetch=1` to default, qualifies `direct_dma=1` safely on RAM-prewarmed anonymous host memory (never unpinned FUSE `mmap`), and moves past the single-prompt warm diagnostic to a **multi-prompt OOD `0→1→1→0` ABBA with exact token SHA parity** on one 32 GiB B70.

- **`warm_os_cache` regime** (`B70_NEMOCHONK_PREWARM=0`, banner `prewarm=0`, `direct_dma=0`, `prefetch=1` on `arm1` vs all NC2/NC3 fast paths off on `arm_ref=0`): **27/27 PASS, `0` GPU faults, 100% exact token SHA parity**. Decode speedups vs cache-off `arm0` are **`2.97×` (golden)** and **`3.96×–4.92×` (OOD gen=128)**.
- **`prewarm_ram` regime** (targeted single-process smokes, `/tmp/nc3/prewarm_ram_smokes.json`, `all_ok=true`, `SMOKES_RC=0`): default `prefetch=1, direct_dma=1` reached **`36.2 tok/s`** decode at `gen=128` with **`87.41%`** cache hit rate, `0` GPU faults and **`0.0 MiB` swap delta**. Explicit `DIRECT_DMA=1` without `PREWARM=ram` still fails closed (`rc=2`, `0` faults).
- **Regime isolation:** `warm_os_cache` and `prewarm_ram` are reported in separate tables and **never mixed in means or speedups** (`regimes_never_mixed_in_means=true`). `prewarm_ram` numbers below are targeted single-process smokes (not a multi-prompt ABBA) and use different `gen` lengths per row.

## Live `warm_os_cache` Multi-Prompt ABBA (`results/nemochonk-1x-wave3.json`)

- **Arms:** `arm0` sets `B70_NEMOCHONK_XETILE16=0, B70_NEMOCHONK_VRAM_EXPERTS_MIB=0, B70_NEMOCHONK_PREFETCH=0, B70_NEMOCHONK_DIRECT_DMA=0` (cache slots `0`, VRAM `5.36 GiB`). `arm1` is Wave-NC3 defaults on (`xetile16=1`, cache auto `24,604 MiB`, `cache_slots=7719` at `ctx=4096`, `prefetch=1`, `direct_dma=0` in `prewarm=0`; VRAM `29.39 GiB`). All runs `--ctx 4096` (except `ctx32768_smoke`), `B70_PROF=0`.
- **Pre-candidate A/A calibration & preregistered floor:** A/A ran and persisted to disk (`09:07:49.148 UTC`) **before** candidate arms started (`09:07:49.156 UTC`, `preregistered_thresholds_written_before_candidates=true`): `n_aa=2` (`n_runs=4`, ref tok/s `6.73 / 6.74 / 6.75 / 6.81`), `sigma_aa_log=0.005208` (`0.005207724070362365`), `gross_regression_ratio_floor=0.951229` (`exp(-max(0.05, 4.0 * sigma_aa_log))`). `gross_regression_failures=[]`, `ood_parity_all_ok=true`, `all_golden_sha_match=true`.

| Prompt (`prompt_id`) | Gen | Decode `0→1→1→0` (`tok/s`) | Mean `arm0 → arm1` (`tok/s`) | Decode speedup | Prefill mean `arm0 → arm1` (`tok/s`) | Token SHA-256 parity (exact `arm0 == arm1`) |
|---|---:|---|---|---:|---|---|
| `golden_france` (`"The capital of France is"`) | 32 | `6.77 / 19.84 / 20.23 / 6.72` | `6.74 → 20.04` (raw `6.745 → 20.035`) | **`2.9703×`** | `9.6 → 10.2` (raw `9.6 → 10.25`, `1.068×`) | `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73` (`golden_france` SHA on all runs) |
| `ood_code` (Levenshtein 2-row prompt) | 128 | `6.91 / 27.48 / 27.22 / 6.89` | `6.90 → 27.35` | **`3.9638×`** | `19.2 → 21.0` (raw `19.2 → 21.05`, `1.096×`) | `90eef2787fdff6a45f06ce2a75302fa124c6dbeb09a282db57a999687d304c6c` (prefix `90eef2787fdff6a4`) |
| `ood_math` (CRT proof-continuation stem) | 128 | `6.91 / 34.42 / 33.70 / 6.93` | `6.92 → 34.06` | **`4.9220×`** | `29.6 → 33.5` (raw `29.65 → 33.5`, `1.130×`) | `85f41ce0887a745f1bc9503412f47da622037dcdbf8438b505feb7d730361466` (prefix `85f41ce0887a745f`) |
| `ood_prose` (night-train / lighthouse) | 128 | `6.86 / 30.13 / 29.91 / 6.85` | `6.86 → 30.02` (raw `6.855 → 30.02`) | **`4.3793×`** | `21.6 → 23.5` (raw `21.6 → 23.45`, `1.086×`) | `c5d3e3eb0a023cb308c31b6238111c05c01d40b1d96b3019c635d44f16fdd1b6` (prefix `c5d3e3eb0a023cb3`) |

Every OOD `arm1` run emitted **exactly `128/128` tokens** (`tokens_count == gen`), so throughput comparisons cover equal token counts rather than early-EOS truncations (see prompt trap below).

### Rollbacks, Profiler-Off Checks & 32K Context Smoke

All rows below matched golden SHA `c5ed0c68…49a73` with `0` new GPU faults:

| Run (`tag`) | Flags / Scope | Decode `tok/s` | Prefill `tok/s` | VRAM (`GiB`) | `load_s` |
|---|---|---:|---:|---:|---:|
| `warmup_arm1` (excluded from ABBA) | defaults on | `19.7` | `10.3` | `29.39` | `5.58` |
| `rollback_xetile16` | `B70_NEMOCHONK_XETILE16=0` | **`19.64`** | `10.0` | `29.39` | `5.60` |
| `rollback_prefetch` | `B70_NEMOCHONK_PREFETCH=0` | **`17.83`** | `10.0` | `29.39` | `5.86` |
| `rollback_vramexpertsmib` | `B70_NEMOCHONK_VRAM_EXPERTS_MIB=0` | **`7.14`** | `10.3` | `5.36` | `5.46` |
| `ctx32768_smoke` | `--ctx 32768` (`vram_within_cap=true`, cap `30.1 GiB`) | **`20.68`** | `10.0` | **`29.39`** | `5.92` |
| `prof_arm0` / `prof_arm1` (`prof_diagnostic`, excluded from ABBA means) | `B70_PROF=1` | `6.47` / `14.55` | `9.9` / `10.1` | `5.36` / `29.39` | `5.55` / `5.70` |

**Attribution:** on the golden prompt, `prefetch=1` default adds **`+2.21 tok/s` (`+12.4%`)** over `prefetch=0` rollback (`20.04` vs `17.83 tok/s` means), justifying promotion from NC2's opt-in to default. `xetile16` alone contributes modestly once cache and prefetch are on (`19.64` vs `20.04`), while the SLRU VRAM expert cache remains the dominant lever (`7.14 tok/s` cache-off).

## Targeted `PREWARM=ram` Smokes (`/tmp/nc3/prewarm_ram_smokes.json`, `SMOKES_RC=0`, Separate Regime)

All runs set `B70_NEMOCHONK_PREWARM=ram` (banner `prewarm=ram`, `cache_slots=7719`, `24,604 MiB` SLRU) and `--kv f16 --mode lossless`; every run had **`0` GPU faults** and **`0.0 MiB` swap delta**.

| Smoke | Overrides (`gen`) | Decode `tok/s` | Prefill `tok/s` | `load_s` | Cache hit | VRAM (`GiB`) | Exactness / guard |
|---|---|---:|---:|---:|---:|---:|---|
| `R1_default_gen128` | defaults: `prefetch=1, direct_dma=1` (`gen=128`) | **`36.2`** | `18.3` | `106.42` | `87.41%` | `29.39` | `PREFIX32_SHA=PASS` (`c5ed0c68…`); full 128-tok SHA `46ccaa37…` |
| `R2_prefetch0_gen32` | `B70_NEMOCHONK_PREFETCH=0, DIRECT_DMA=1` (`gen=32`) | `23.93` | `16.3` | `216.46` | `69.81%` | `29.39` | Full 32-tok golden SHA `c5ed0c68…` (`PREFIX32_SHA=PASS`) |
| `R3_dma0_gen32` | `prefetch=1, B70_NEMOCHONK_DIRECT_DMA=0` (`gen=32`) | `21.94` | `10.5` | `190.85` | `69.81%` | `29.39` | Full 32-tok golden SHA `c5ed0c68…` (`PREFIX32_SHA=PASS`) |
| `NEG_dma1_no_prewarm` | `PREWARM=0, DIRECT_DMA=1` | — (refused) | — | — | — | — | Fail-closed exit **`rc=2`**, **`0` GPU faults** |

R1 `36.2 tok/s` is **`1.73×`** vs the NC3 Probe 1 non-RAM-prewarm reference (`20.92 tok/s`) and **`18.4×`** vs Wave-NC1 warm OS-cache bring-up (`1.97 tok/s`). RAM pre-faulting adds ~`106–216 s` one-time load time (outside timed decode/prefill) and keeps anonymous RAM plus a bounded SLRU cache within host RAM (`0.0 MiB` swap growth). Because R1 (`gen=128`) and R2/R3 (`gen=32`) are single targeted smokes rather than an ABBA matrix, they are cited as qualification evidence for the safe `PREWARM=ram` + `direct_dma=1` path, not pooled with `warm_os_cache` ABBA means.

## Track A1 — `nemochonk_graph.hpp` Transport & Prefetch Defaults

- **`prefetch=true` default:** route ahead of the mixer and copy on a second queue; verified `+12.4%` over `prefetch=0` on golden rollback and `0` faults across all live runs.
- **Auto `direct_dma` via `direct_dma_set`:** when `B70_NEMOCHONK_DIRECT_DMA` is unset, `direct_dma` defaults to `(prewarm == Prewarm::Ram)` (`1` for `PREWARM=ram`, `0` otherwise). Explicit user `B70_NEMOCHONK_DIRECT_DMA` is tracked separately by `direct_dma_set`.
- **Anonymous-RAM `PREWARM=ram` + `POSIX_FADV_DONTNEED`:** expert banks are read ahead sequentially via buffered `read_at` into private anonymous `ram_experts` RAM (not file-backed `mmap`), and `posix_fadvise(..., POSIX_FADV_DONTNEED)` is issued per **`16 MiB`** chunk (`kChunk`) so the OS page cache does not retain a second copy of the `44.62 GiB` banks alongside the RAM buffer. DMA then sources private anonymous RAM, avoiding unpinned FUSE page-pinning faults.
- **Fail-closed semantics & 3-layer guard preserved:**
  - Explicit `DIRECT_DMA=1` with `PREWARM=ram` that cannot prewarm into RAM throws a fatal error (`cannot fall back to mmap`) — never silently falls back to `mmap` with `direct_dma=1`. Unset `direct_dma` on prewarm failure falls back cleanly to `prewarm=mmap` with `direct_dma=0` (with an explicit stderr notice).
  - The 3-layer fail-closed guard refusing `DIRECT_DMA=1` when `PREWARM != ram` remains intact (`NEG_dma1_no_prewarm` exit `rc=2`, `0` faults).
- **`kCopyWorkers=8`** (up from `4`) for host expert staging copies.

## Binary, Tokenizer & `.ze_info`

- **Installed binary SHA-256:** `3d75bc129582b0c99142caf25b088cd6e0059670fe54294bacbad065be297f4b` (`binary_bytes = 286485296`) — verified identical at `arcane/build/b70_engine` and `~/.local/bin/b70_engine`.
- **Tokenizer (`arcane_tokenizer`) SHA-256:** `e3fac7e64aa716104879c24123fc1a67f76cfcfdbd95ee268163d0fffec3d99d` (unchanged from Wave-NC2).
- **Whole-binary `.ze_info --baseline`** (Wave-NC2 `e855cbbb8cc0207cfd855f521149bb98072993557257a2e6a38b7cb352d3764a` → Wave-NC3 `3d75bc12…`):
  `images=67 (+0), kernels=6250 (+0), spills=19 (+0), private_kernels=17 (+0), thread_buffer_kernels=42 (+0), new_or_changed=[]`.
  Track A1 changed host/transport code only — **zero** production kernel image or codegen changes.

## Track B — Decoupled Tests, Matched G2 CI & Gates

- **Header kernel-count split (`nemochonk_ops.hpp`):** compile-time `B70_NEMOCHONK_CORE_ONLY` and `B70_NEMOCHONK_XETILE16_ONLY` partitions (mutually exclusive via `#error` if both defined; defining neither compiles the full unmodified header) without touching shared `arcane/include/**` contracts.
- **Unit / GPU / gate results:**

| Gate | Result | Detail |
|---|---|---|
| `B70_NEMOCHONK_CORE_ONLY` GPU test | **`456/456` PASS** | **`22` kernels**, `0` spills / `0` priv / `0` thread buffers |
| `B70_NEMOCHONK_XETILE16_ONLY` GPU test | **`311/311` PASS** | **`17` kernels** = `15` explicit + `2` `sycl::handler::fill<uint32_t>` (`< 30` G1 cap), `0` spills / `0` priv / `0` thread buffers |
| `test_nemochonk_ops_cpu` (ASan/UBSan) | **`1,493,877 / 1,493,877` PASS** | CPU property/operator suite |
| Kernel gate (`arcane_kernel_gate.py`) | **PASS** | `env-check` + `g0-validate` + **`10/10`** kernel gate unit tests PASS |

### G2 `abba-ci --threshold 0.99 --aa-samples` (`/tmp/nc3/pilot2_abba_ci_7of7.json`, verbatim)

All **7/7** buckets are matched **GPU-vs-GPU** device-event timings (`mxfp4_pack_gpu` was converted from Wave-NC2's separated CPU-wall-vs-GPU-event comparison to like-for-like GPU timings), with `ok=true`, `verdict=PASS`, `n=16`, `alpha=0.05`, and **non-null `aa_calibration`** (`n_aa=16` per bucket). Minimum Student-t LCB across all buckets is **`1.852538×`** (`1.852537883257864`).

| Bucket | `geom_mean_ratio` | `student_t_lcb` | `bootstrap_lcb` | `aa_calibration.sigma_aa_log` |
|---|---:|---:|---:|---:|
| `mxfp4_pack_gpu` | `1.8611` (`1.8611377`) | **`1.852538`** | `1.8532` | `0.015315` |
| `mxfp4_expert_up_M1` | `3.1515` | `3.1057` | `3.1159` | `0.007615` |
| `mxfp4_expert_down_M1` | `2.2760` | `2.2661` | `2.2672` | `0.007627` |
| `mxfp4_expert_up_M8` | `6.7297` | `6.6836` | `6.6885` | `0.025859` |
| `mxfp4_expert_down_M8` | `4.4593` | `4.4025` | `4.4124` | `0.024652` |
| `mxfp4_expert_up_M64` | `11.3269` | `11.2761` | `11.2814` | `0.019131` |
| `mxfp4_expert_down_M64` | `7.3692` | `7.3257` | `7.3308` | `0.011192` |

### Pilot #2 MXFP4 Graduation Status (`experimental` — GRADUATE_STABLE: NO)

`arcane/include/kernels/registry/nemochonk_mxfp4_g0_manifest.json` remains **`"experimental"`**. G0, G1 (`< 30` kernels, isolation, `0` spills) and G2 (`7/7` CI with A/A calibration and live exactness) **all pass**, but **G3 `stable` graduation is NO strictly per Blueprint §7**: `stable` requires `>= 2` real consumers, where one consumer is a **distinct model graph/family** (multiple quant paths inside one model count as 1). This MXFP4 extension currently has **one** consumer (NemoChonk) and sits on the explicit `experimental` shelf pending a second distinct G0–G2-qualified MXFP4 consumer. (The core `xetile16_v0` layout header itself is a separate identity already graduated `stable` in Wave-51; its stability does not promote this model-specific extension.)

## Audit Summary & Raw Non-Chat EOS Prompt Note

- **Codex Astra 6.3 `high` final confirm** (`/tmp/nc3/astra_nc3_confirm.md`): **`VERDICT: PASS (P0=0 P1=0 P2=0)`** and `GRADUATE_STABLE: NO` (second consumer pending). All 5 prior findings from the `BLOCK (P0=0 P1=3 P2=2)` review — manifest `experimental` retention (P1-1), per-regime timestamps (P1-2), strict `[0,1,1,0]` OOD ABBA completeness (P1-3), OOD ratio recompute/consistency check (P2-1), and warmup validity checks (P2-2) — closed.
- **Harness hardening & Carbon Pro:** Carbon Pro **`PASS_WITH_FIXES`** (all findings resolved) + **`14/14` harness unit tests PASS** + **`162` invalid record mutations rejected** (including warmup mutations, fabricated ratios, missing/reordered arms, non-integer/bool fault counts, stale timestamps). Live receipt `evaluate_fail_closed(...) == (True, [])` on `27/27` records.
- **Raw non-chat early-EOS prompt trap (fixed before final suite):** `--prompt` feeds raw non-chat-templated text. An earlier instruction-style math question prompt could finish its answer and emit **EOS before `gen=128`**, breaking fixed-token-count benchmark comparability. `ood_math` was changed to a partial-proof continuation stem (`"... Proof: First, since N = 3 (mod 7), we write N = 7k + 3"`), which generates coherent full `128/128`-token continuations on every arm with exact `arm0 == arm1` parity. The runner enforces `tokens_count == OOD_GEN` in fail-closed evaluation.

## Wave-NC4 Next Wave

- **`0-ULP` MTP `blk.40` speculative decoding** using `mtp-Q8_0.gguf` (`3.288 GiB` staged shard): `32` GDP layers = **`90.56 MiB`** KV/state snapshots, reusing target `output`/`token_embd` tensors to save **`1.594 GiB`** VRAM; projected **`~63–86 tok/s`**. Every drafted token must be verified by the unchanged target model (`--kv f16 --mode lossless`, exact token parity).
- **Secondary follow-ups:** a full multi-prompt `prewarm_ram` ABBA (if promoting RAM prewarm beyond targeted smokes), and qualifying a **second distinct model graph/family** consumer for the MXFP4 extension's G3 `stable` graduation.

## Playbook Curation

Merged in place (curated principles, no wave logs):
- `playbook/PATTERNS.md` — refined *SLRU Hot-Expert Cache in Capped VRAM Over Host-RAM MoE Weights* (qualified `prefetch=1` default, anonymous-RAM prewarm with `POSIX_FADV_DONTNEED` enabling safe direct DMA, regime separation) and *Dual-Audit, `.ze_info` + ELF Spill Audit and Live ABBA Rollback Gates* (pre-candidate persisted A/A floors, strict mutation-tested receipt evaluators, implicit `fill` kernel counting toward G1 caps, matched GPU clocks, Blueprint §7 G3 multi-consumer shelf).
- `playbook/ANTI-PATTERNS.md` — updated *Direct DMA H2D from Unpinned File-Backed FUSE `mmap` Pages* with its satisfied `PREWARM=ram` re-open condition and persistent refusal for file-backed `mmap`, and added *Raw Non-Chat Benchmark Prompts That Stop Early at EOS*.
