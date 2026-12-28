# Wave-NC5 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` `0-ULP` Planar `Q8_0` + Draft-Only `Q1_SYM256` Shadow Head + Fused GDP (`1.0164×–1.1665×` `warm_os_cache` ABBA, `57.42 tok/s` `PREWARM=ram` Smoke, Exact Token Parity, `TOTAL_NEW_GPU_FAULTS=0`)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 `0000:43:00.0`), `Linux 7.0.0-56-generic` (`xe`)
- **Date:** `Dec 28 (UTC)` (`2026-12-28`) · receipt `git_head = 5a465f43cb3a153e72170d5fae44a421e6ec723d` · final binary SHA-256 `219aa252c3f877f568e7fa18524afb2d4d520c65d0710b28f4aafd2683b48895` (`binary_bytes = 286955072`)
- **Result JSON:** [results/nemochonk-1x-wave5.json](nemochonk-1x-wave5.json) · Prior wave: [results/nemochonk-1x-wave4.md](nemochonk-1x-wave4.md) · Benchmark runner: [scripts/bench_nemochonk_nc5.py](../scripts/bench_nemochonk_nc5.py) · Planar Q8 / shadow head: [arcane/src/models/nemochonk_q8_fast.hpp](../arcane/src/models/nemochonk_q8_fast.hpp) · Graph: [arcane/src/models/nemochonk_graph.hpp](../arcane/src/models/nemochonk_graph.hpp) · Fused GDP ops: [arcane/src/models/nemochonk_ops.hpp](../arcane/src/models/nemochonk_ops.hpp)
- **`WAVE_NC5_PASS=1` · `TOTAL_NEW_GPU_FAULTS=0` · `runs=28/28` (`pass=true`, `aborted_reason=null`, `fail_closed_errors=[]`, `evaluate_fail_closed(r) == (True, [])`, journal `4531 → 4531`)** · All runs `--kv f16 --mode lossless`, fresh one-shot processes, `100%` exact token SHA parity (`0-ULP` emitted tokens) on golden + all 3 OOD prompts, VRAM `29.39 GiB` at `ctx=4096` and `ctx=32768` (`vram_cap_gib=30.1`), no model server left running
- models: opus=track-a-impl+audit-fix kimi=track-b-gdp+harness+closeout astra=high-audit+high-final-p0-0-p1-0-p2-3 carbon=design-scout+audit
- playbook: updated(playbook/PATTERNS.md)

## Headline Summary (Regimes Kept Strictly Separate)

Wave-NC5 layers three new `0-ULP` optimizations (plus always-on batched verify argmax) on top of Wave-NC4's `blk.40` MTP drafter (`--spec 3`, `hnorm_post=1`): planar lane-coalesced `Q8_0` repack with pitched output (`B70_NEMOCHONK_Q8_FAST=1` default), a 1-bit sign-projection shadow LM head used **only** for MTP draft proposals (`shadow=2` = `Q1_SYM256` default), and fused recurrent GDP + conv-state kernels (`B70_NEMOCHONK_GDP_FUSE=1` default). Target verification is unchanged and computes full exact logits on every verified token.

- **`warm_os_cache` regime** (`B70_NEMOCHONK_PREWARM=0`, `direct_dma=0`, `prefetch=1`, `--stage-mb 64`): **28/28 PASS, `0` GPU faults, `100%` exact token SHA parity**. Both `arm0` and `arm1` run MTP (`--draft <mtp-Q8_0.gguf> --spec 3`): `arm0` is the Wave-NC4 MTP baseline with `Q8_FAST=0, MTP_SHADOW_HEAD=0, GDP_FUSE=0` (banner `0/0/0`); `arm1` runs NC5 defaults (`1/2/1`, i.e. planar Q8 + `Q1_SYM256` shadow + fused GDP). Decode gains over `arm0`: **`1.0164×` golden**, **`1.0351×` code**, **`1.1665×` math**, **`1.0853×` prose**.
- **`PREWARM=ram` regime** (`PREWARM=ram` + `direct_dma=1`, targeted smokes, `/tmp/nc5/prewarm_ram_nc5.json`): **`overall_ok=true`, 12/12 checks true, `zero_faults=true`, 4/4 `rc=0`**. Default R1 (`Q1_SYM256`, `gen=128`) reached **`57.42 tok/s`** — **`+17.8%` vs same-regime R0 (`48.73 tok/s`)**, **`+20.2%` vs Wave-NC4's `PREWARM=ram` smoke (`47.78 tok/s`)**, and `29.1×` vs the Wave-NC1 `1.97 tok/s` baseline — with exact full 128-token SHA `46ccaa37…`.
- **Why warm-OS-cache ABBA gains are narrower than RAM-prewarm gains:** in `warm_os_cache` (`direct_dma=0`) decode remains dominated by expert H2D staging/page-cache host work and GPU idle gaps (`44.129 ms/step` idle vs `31.402 ms/step` GPU busy even after compute cuts), whereas anonymous-RAM `direct_dma=1` removes file-mapping/page-fault host stalls so dense/GDP/draft compute savings convert directly into tok/s. Also, `arm0` is a strong baseline: it already has NC4 MTP `k=3` and NC5's always-on `launch_argmax_batched` (see Audit P2 #2).
- **Regime isolation:** `warm_os_cache` and `PREWARM=ram` appear in separate tables below and are **never pooled into any mean, ratio or shared table column** (`regimes_never_mixed_in_means=true`). Every cross-wave speed comparison below is strictly within the same regime and same `B70_PROF` / `gen` setting.

## Live `warm_os_cache` Multi-Prompt ABBA ([results/nemochonk-1x-wave5.json](nemochonk-1x-wave5.json))

- **Protocol:** `0→1→1→0` fresh processes at `abba_ctx=4096`, `B70_PROF=0`, `--stage-mb 64` (`stage_mb=64` recorded and cross-checked in every record's env by `evaluate_fail_closed`), `--spec 3`, `expected_hnorm_post=1`. Observed banner flags (`q8_fast`, `shadow`, `gdp_fuse`, `mtp`, `hnorm_post`) and `DECODE` MTP counters (`drafted > 0` on timed `arm1` and non-rollback `arm0`) were verified from child stderr/stdout on every record and OOD warmup, never trusted from requested flags alone.
- **Pre-candidate A/A & preregistered floor:** A/A ran and persisted before any candidate arm (`preregistered_thresholds_written_before_candidates=true`): `n_aa=2` (`n_runs=4`, `tok/s = 22.45 / 23.85 / 22.77 / 23.22`), `sigma_aa_log=0.0289372893`, `gross_regression_ratio_floor=0.8906986207` (`exp(-max(0.05, 4*sigma))`). `gross_regression_failures=[]` and every prompt has `decode_ratio_floor_ok=true`.
- **Untimed OOD warmups & acceptance:** Fault-checked untimed `arm0` OOD warmups ran before each OOD ABBA block (`no_ood_warmup=false`, excluded from all means). Mean accepted drafts per target step on active timed `arm1` runs: **`1.4297`** (`1.429676`, i.e. `2.4297` emitted tokens/step). All OOD runs emitted `tokens_count == 128` (`128/128`) and `ood_parity_all_ok=true`, `all_golden_sha_match=true`.
- **VRAM:** **`29.39 GiB`** on all 28 receipt runs (`arm0` SLRU cache budget shrinks to absorb the shadow head + planar buffers; cap `30.1 GiB` holds at both `ctx=4096` and `ctx=32768`).

| Prompt (`prompt_id`) | Gen | `arm0` decode runs (`tok/s`) | `arm1` decode runs (`tok/s`) | Mean `arm0 → arm1` (`tok/s`) | Decode speedup | Prefill mean `arm0 → arm1` (`tok/s`) | Exact token SHA-256 (`arm0 == arm1`) |
|---|---:|---|---|---|---|---|---|
| `golden_france` (`"The capital of France is"`) | 32 | `23.52 / 22.90` | `23.70 / 23.48` | **`23.210 → 23.590`** | **`1.0164×`** (`1.016372`) | `10.70 → 10.65` | `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73` |
| `ood_code` (Levenshtein two-row prompt) | 128 | `34.57 / 34.96` | `33.08 / 38.89` | **`34.765 → 35.985`** | **`1.0351×`** (`1.035093`) | `20.90 → 20.55` | `90eef2787fdff6a45f06ce2a75302fa124c6dbeb09a282db57a999687d304c6c` |
| `ood_math` (CRT proof-continuation stem) | 128 | `48.31 / 48.13` | `56.69 / 55.81` | **`48.220 → 56.250`** | **`1.1665×`** (`1.166528`) | `31.25 → 32.05` | `85f41ce0887a745f1bc9503412f47da622037dcdbf8438b505feb7d730361466` |
| `ood_prose` (night-train / lighthouse) | 128 | `34.15 / 35.34` | `34.67 / 40.75` | **`34.745 → 37.710`** | **`1.0853×`** (`1.085336`) | `22.35 → 25.15` | `c5d3e3eb0a023cb308c31b6238111c05c01d40b1d96b3019c635d44f16fdd1b6` |

**`ood_code` `arm1` spread (`33.08` / `38.89`) — verified PASS by audit:** the `33.08` candidate run cleared the preregistered `0.890699` floor; both `arm1` runs produced the identical token SHA, `52` steps, `75/153` acceptance, `36,813` hits, `7,706` misses and `24,562.9 MiB` H2D, while both `arm0` controls required one fewer target step. Astra judged this consistent with timing noise (cause of the candidate-to-candidate spread itself cannot be proven from the logs).

### Rollbacks, Profiler Diagnostics & 32K Context Smoke (`warm_os_cache` only)

All rows below emitted exact golden SHA `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`, used `29.39 GiB` VRAM, had `0` new GPU faults, and are **excluded from all ABBA means**:

| Run (`tag` suffix) | Scope / override (verified banner) | Decode `tok/s` | Prefill `tok/s` |
|---|---|---:|---:|
| `prof_arm0` / `prof_arm1` | `B70_PROF=1` on `arm0` (`0/0/0` NC4 levers off) / `arm1` (`1/2/1` NC5 defaults on) | `18.99` / `21.65` | `10.8` / `10.3` |
| `rollback_mtp0` | `B70_NEMOCHONK_MTP=0` (banner `mtp=0, shadow=0, q8_fast=1, gdp_fuse=1`, non-spec) | `21.40` | `11.9` |
| `rollback_q8fast0` | `B70_NEMOCHONK_Q8_FAST=0` (banner `q8_fast=0`, other NC5 levers on) | `25.02` | `11.8` |
| `rollback_mtpshadowhead0` | `B70_NEMOCHONK_MTP_SHADOW_HEAD=0` (banner `shadow=0`) | `23.05` | `11.0` |
| `rollback_gdpfuse0` | `B70_NEMOCHONK_GDP_FUSE=0` (banner `gdp_fuse=0`) | `23.89` | `10.7` |
| `ctx32768_smoke` | `--ctx 32768` (allocation/context smoke, not a full 32K needle) | `24.43` | `11.0` |

## Separate `PREWARM=ram` Targeted Smokes (`overall_ok=true`, 12/12 Checks, `0` Faults)

Qualification runs on the final binary `219aa252…` with `B70_NEMOCHONK_PREWARM=ram`, anonymous-RAM expert banks and `direct_dma=1` (`--kv f16 --mode lossless`, `hnorm_post=1`, raw receipt `/tmp/nc5/prewarm_ram_nc5.json`). **Never mixed with `warm_os_cache` means, ratios or speedups.**

| Smoke | Overrides (`gen`, banner `q8_fast/shadow/gdp_fuse`) | Decode `tok/s` | Steps / tok/step / accept | `cache_slots` | VRAM (`GiB`) | Swap delta (`MiB`) | Token SHA-256 & parity |
|---|---|---:|---|---:|---:|---:|---|
| `R0_nc4_base_gen128` | `0/0/0` (`Q8_FAST=0, MTP_SHADOW_HEAD=0, GDP_FUSE=0`, `gen=128`) | **`48.73`** | `48` steps, `2.65` tok/step, `79/143` (`55.2%`) | `7148` | `29.39` | **`0.00`** | Full 128-tok `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`, prefix-32 `c5ed0c68…` |
| `R1_nc5_q1_gen128` | defaults `1/2/1` (`Q1_SYM256` shadow, `gen=128`) | **`57.42`** (`+17.8%` vs R0) | `49` steps, `2.59` tok/step, `78/146` (`53.4%`) | `7116` | `29.39` | **`0.00`** | Exact full `46ccaa37…` (`==` R0 / NC4 RAM SHA), prefix-32 `c5ed0c68…` |
| `R2_nc5_q2_gen128` | `B70_NEMOCHONK_MTP_SHADOW_HEAD=1` → `1/1/1` (`Q2_SYM128`, `gen=128`) | **`56.97`** (`+16.9%` vs R0) | `48` steps, `2.65` tok/step, `79/143` (`55.2%`, exact match to full Q8_0 / R0) | `7084` | `29.39` | **`-0.01`** (decrease) | Exact full `46ccaa37…` and prefix-32 `c5ed0c68…` |
| `R3_nc5_q1_prof` | `B70_PROF=1` with defaults `1/2/1` (`gen=32`) | **`27.95`** | `13` steps, `2.38` tok/step, `18/36` (`50.0%`) | `7116` | `29.39` | **`0.00`** | Exact golden `c5ed0c68…` (`PREFIX32` PASS) |

Same-regime `PREWARM=ram` comparisons only:

- **R1 `57.42 tok/s`:** `+17.8%` over matched R0 `48.73 tok/s` (`1/2/1` vs `0/0/0`); `+20.2%` over Wave-NC4's commit-`5a465f43cb` `PREWARM=ram` smoke `47.78 tok/s`; `29.1×` the Wave-NC1 `1.97 tok/s` baseline. Load times (`206.34–235.23 s`, outside timed decode) cover anonymous RAM pre-faulting. R1 hit rate `85.02%` (`R0` `84.76%`, `R2` `84.76%`).
- **R0 `48.73` vs Wave-NC4 `47.78 tok/s`:** R0 still runs NC5's binary with `launch_argmax_batched` active (it has no independent rollback flag — Audit P2 #2), so this `+2.0%` delta reflects batched argmax consolidation (and minor run variance), not the three gated levers.
- **R3 profile `27.95 tok/s`:** `+13.7%` over Wave-NC4's matching `PREWARM=ram`, `B70_PROF=1`, `gen=32` smoke (`24.59 tok/s`). All runs stay well within host RAM (`MemAvailable` ~`110.7 GiB` before R0).
- **Swap:** R2 recorded `-0.01 MiB` (a `0.01 MiB` decrease in swap use); the receipt's swap-safety gate passed and Astra confirmed this is harmless — only an overly literal "every row exactly `0.00`" formatting check flagged it.

### `B70_PROF=1` Bucket Delta (`PREWARM=ram`, `gen=32`, `nemochonk_dec` — NC4 vs NC5)

Both profiles decoded **identically structured steps**: `13` target steps, `31` emitted tokens (`2.38 tok/step`), `accept=18/36 (50.0%)`, `18` accepted drafts. Step wall dropped **`85.919 → 75.698 ms/step`** (`-10.221 ms`, `-11.9%`); `gpu_span` `85.737 → 75.531 ms/step`; **`gpu_busy` `41.723 → 31.402 ms/step` (`-10.321 ms`, `-24.7%`)**; `launches` `1654.5 → 1465.3/step` (**`-189.2` launches/step**). Crucially, **`idle_gaps` barely moved: `44.014 → 44.129 ms/step`** — GPU busy share of span fell from `48.7%` (`41.723 / 85.737`) to `41.6%` (`31.402 / 75.531`), leaving `58.4%` of span in idle gaps (`58.3%` of total step wall).

| GPU bucket | NC4 `ms/step` | NC5 `ms/step` (exact) | Delta / ratio | NC5 `%wall` | NC5 `lnch/step` | NC5 notes |
|---|---:|---:|---|---:|---:|---|
| `h2d_copy` | `22.910` | **`22.827`** | `-0.083 ms` (`-0.4%`) | `30.16%` | `344.2` | `25.2 GB/s` — now the #1 GPU bucket |
| `dense_q8_gemm` | `9.813` | **`8.844`** | `-0.969 ms` (`1.11×`) | `11.68%` | `332.0` | `26.64 us/lnch` — mixed live shapes dilute 2.2× peak micro gains |
| `moe_down` | `3.666` | `3.749` | `+0.083 ms` (`+2.3%`) | `4.95%` | `54.8` | `296.8 GB/s` |
| `gdp_prep_rec` | `6.770` | **`3.131`** | **`-3.639 ms` (`2.16×`)** | `4.14%` | **`64.0`** (was `256.0`) | 4× fewer launches, 32 KiB SLM state tile |
| `moe_up` | `2.597` | `2.621` | `+0.024 ms` (`+0.9%`) | `3.46%` | `54.8` | `424.5 GB/s` |
| `hc` | `2.447` | `2.491` | `+0.044 ms` | `3.29%` | `173.0` | `14.40 us/lnch` — tiny-launch chain |
| `mtp_draft` | `6.452` | **`2.098`** | **`-4.354 ms` (`3.08×`)** | `2.77%` | `104.3` | Host `mtp_draft` timer `2.414 ms/step` (was `6.684`) |
| `moe_pack_xetile16` | `2.026` | `2.029` | `+0.003 ms` | `2.68%` | `26.8` | `283.5 GB/s` |
| `head` | `3.120` | **`2.003`** | `-1.117 ms` (`1.56×`) | `2.65%` | `3.0` | Target full-vocab head unaffected in math |
| `shexp` | `2.320` | **`1.880`** | `-0.440 ms` (`-19.0%`) | `2.48%` | `84.0` | `22.38 us/lnch` |
| `router_route` | `1.760` | `1.813` | `+0.053 ms` | `2.39%` | `56.0` | `32.38 us/lnch` |
| `moe_sum_norm` | — | `0.267` | — | `0.35%` | `84.0` | — |
| `mtp_resync` | `0.182` | `0.170` | `-0.012 ms` | `0.22%` | `14.0` | Still negligible |
| `moe_tables` | — | `0.081` | — | `0.11%` | `28.0` | `2.90 us/lnch` |
| `gdp_rollback` | `0.069` | `0.069` | `0.000 ms` | `0.09%` | `1.5` | Flat D2D state restore — still negligible |

Host timers and GPU idle gaps in NC5 R3 (`nemochonk_dec:host` / `:gaps`):

- **Host timers:** `verify_target = 69.038 ms/step` (`0.9` call/stp, overlaps device work; wall `75.698`), **`h2d_submit = 34.780 ms/step`** (`26.8` calls/stp, **`1,299.27 us/call`**, NC4 `35.246 ms/step`), **`routed_wait = 11.176 ms/step`** (`28.0` calls/stp, `399.15 us/call`), `mtp_draft` host `2.414 ms/step`, `routed_wait_submit` `1.531 ms/step`, `mtp_resync` host `0.320 ms/step`, `cache_lookup` `0.054 ms/step`, `gdp_rollback` host `0.038 ms/step`.
- **Top GPU idle gaps:** **`moe_down → moe_pack_xetile16` = `32.392 ms/step`** (`26.8/step`, `1,210.04 us` avg; NC4 `32.905 ms/step` — essentially unmoved) and **`shexp → moe_tables` = `9.113 ms/step`** (`28.0/step`, `325.45 us` avg; NC4 `8.046 ms/step`, `+1.067 ms`). Together these two gaps account for **`41.505` of `44.129 ms/step`** (`94.0%`) of GPU idle time; next gaps are `moe_tables → moe_up` (`0.598`), `hc → hc` (`0.358`) and `head → gdp_rollback` (`0.302 ms/step`). Also observed in the NC5 non-profiled banners: `q8_fast` holds `303` matrices / `3,421.8 MiB` in planar order; the `Q1_SYM256` shadow adds `102 MiB` (`32` SLRU slots) to the drafter (`1816.2 → 1918.2 MiB` on card, `cache_slots 7148 → 7116`), and `Q2_SYM128` adds `204 MiB` (`2020.2 MiB` on card, `cache_slots 7084`).

## Standalone Tests & Static Gates

All results verified on final source/binary `219aa252…` with `0` GPU faults:

| Test / gate | Result |
|---|---|
| `test_nemochonk_q8_fast_gpu` ([test source](../arcane/tests/test_nemochonk_q8_fast_gpu.cpp)) | **`1,029 / 1,029` PASS**; standalone `.ze_info`: `images=4, kernels=25`, **`0` spills / `0` priv / `0` tb**, `0` faults (`/tmp/nc5/q8_fast_zeinfo_v2.json`) |
| `test_nemochonk_gdp_fuse_gpu` ([test source](../arcane/tests/test_nemochonk_gdp_fuse_gpu.cpp)) | Final v2: **`375 / 375` PASS** (includes explicit `M=8` snapshot/non-snapshot parity added after v1), **`0` spills / `0` priv / `0` tb**, `0` faults (`images=2, kernels=24`, `/tmp/nc5/gdp_fuse_zeinfo_v2.json`) |
| `bench_nemochonk_nc5.py --self-test` | **`179 / 179` PASS** (mutation-tested fail-closed evaluator, banner/env cross-checks on all 4 rollbacks, strict-int/bool rejection) |
| `arcane/tests/arcane_kernel_gate.py env-check --strict-allowlist` | **`ok=true`, `scanned=82`, `violations=[]`, `stale_allowlist=[]`** |
| Integrated `.ze_info` vs NC4 | `0` new spills, `0` new private-kernel or thread-buffer entries, `new_or_changed=[]` (below) |

Standalone microbenchmark numbers (`/tmp/nc5/q8_fast_run_v2.log`, `/tmp/nc5/gdp_fuse_run.log`):

- **Planar `Q8_0` GEMV (DRAM, median of 9):**
  - `N=3072 K=12288 M=1`: `0.2154 → 0.1147 ms` (**`1.878×`**, `186.2 → 349.7 GB/s`); `M=4`: `0.2624 → 0.1191 ms` (**`2.204×`**, `152.9 → 336.9 GB/s`).
  - `N=12288 K=3072`: `M=4` `0.1202 → 0.1139 ms` (**`1.056×`**, `333.7 → 352.3 GB/s`); `M=1` `0.1130 → 0.1140 ms` (`0.992×`, already at `~353 GB/s`).
  - Raw `output.weight` shape `N=262144 K=3072` (kept un-repacked): file-layout `M=1` `1.4988 ms` (`570.9 GB/s`); planar M=1 would be `1.002×` and M=4 `0.985×`, confirming excluding `output.weight` costs nothing.
- **`Q1_SYM256` vs `Q2_SYM128` shadow head from DRAM (kernel-sum ms/draft; submit-to-finish in parentheses):**
  - `Q1_SYM256` (`102 MiB`, built in `3.2 ms`, `64` bands of `16,384`): file-layout head **`0.3369 ms`** (`0.3617 ms`; planar head `0.3307 ms`), Top-1 recall **`20/20`** on sharp/medium/tight structured profiles (`3/4` on ambiguous profiles without a clear winner). Breakdown: scan `0.2245`, select `0.0919`, exact rows `0.0177`, argmax `0.0032 ms`.
  - `Q2_SYM128` (`204 MiB`, built in `12.3 ms`, `48` bands of `16,384`): file-layout head **`0.5096 ms`** (`0.5351 ms`; planar head `0.5027 ms`), Top-1 recall **`20/20`** (`4/4` without a clear winner). `Q1` is both smaller/faster and default (`shadow=2`).
- **Fused GDP cold-DRAM 32-layer simulation (64 MiB D2D L2 flush, median of 20 ABBA samples):** `M=1`: `2.4872 → 0.9636 ms` (**`2.5810×`**); `M=4`: `7.0122 → 3.2199 ms` (**`2.1778×`**). *(Provenance note: these timings are from `/tmp/nc5/gdp_fuse_run.log` on the 5-launch vs 2-launch build with 317 checks; v2 added test-only `M=8` parity cases — production kernels unchanged — and ran with `--skip-bench`, reporting `375/375 PASS`.)*

## What Landed (Implementation Details)

- **Planar `0-ULP` `Q8_0` (`nemochonk_q8_fast.hpp`, `B70_NEMOCHONK_Q8_FAST=1` default):**
  - Repacks eligible `Q8_0` matrices once at load into separated planar `int8` codes and FP16 scales (banner: `303` matrices, `3,421.8 MiB` in planar order), giving aligned contiguous vector loads instead of 34 B interleaved rows. Uses `R=2` weight-row pairing on qualifying shapes (`R=1` on production's non-`R=2` shapes; audit verified test oracle matches production's exact R rule) and an **inverted inner `j` loop** that cuts `M=4` register pressure while preserving exact per-output FP32 FMA/reduction order.
  - **`ldY` pitch output (`ldY=16896` for QKV):** `q`, `k` and `v` write straight into their pitched offsets inside `d_raw`, eliminating column-scatter/transpose launches. Arbitrary `M` runs in fixed passes of `8`, `4`, then `1–3` rows so weight traffic does not increase with verify width.
  - **Strict exclusions protecting parity & VRAM:**
    - `N <= 512` matrices stay on `launch_gemv_kpar` because `kpar` sums in a different order from `GemvMRKernel` — repacking them would break the golden SHA (`alpha`, `beta`, router, attention `k`/`v`, DSA indexer; ~`0.3 MiB`/layer vs `62 MiB` packed).
    - **`output.weight` is never repacked and stays raw** (`pack_q8_weights` skips it). This eliminates the **`816 MiB` `TempDevice` repack spike** — largest temporary planar repack allocation drops from **`816 MiB` to `38.25 MiB`** — and provides the raw head for building the shadow copy and running exact row rescore. `token_embd` never routes through `gemm()` and is untouched.
  - **Audit-driven UB/safety hardening:** all narrow/unaligned planar & raw scale/code accesses use `std::memcpy` byte-safe helpers (`load_u16`, `load_u2`, `load_f2`, `store_u16`, `store_u2`) avoiding strict-aliasing UB while preserving alignment; `TempDevice` disarms before freeing; `Card::room()` ownership registration leak closed; rollback `B70_NEMOCHONK_Q8_FAST=0`.
- **Draft-only low-bit shadow head (`Q1_SYM256` default `shadow=2`, `Q2_SYM128` `shadow=1`, `0` off):**
  - Built once from **raw `output.weight` before planar repack** into `MtpState` device buffers (64 B aligned), reducing drafter LM-head cost to 4 launches per draft pass: **scan** (1-bit sign-projection band scores with `NaN → 0` and `±1e28` pre-round clamp) → **select** (synchronized radix/band selection into a typed `uint32_t* shadow_kept` buffer) → **exact row rescore** (true logits for selected rows only, using raw or planar head as appropriate) → **argmax** (`-0.0f` canonicalized equal to `+0.0f`, strict `> -1e38f` sentinel semantics returning token `0` if nothing exceeds it, smallest-token tie-break).
  - **Strictly scoped to MTP draft proposals (`mtp_draft`, `M=1`):** shadow logits never choose an emitted token. Target verification computes full exact logits on the unchanged target weights under `VerifyScope(true)`, which is why R0/R1/R2 all emit byte-identical 128-token SHA `46ccaa37…` even though Q1 acceptance changed (`79/143 → 78/146`) while Q2 acceptance stayed `79/143`.
  - **Graceful OOM fallback (`alloc_shadow()`):** catches **only** recoverable allocation failures (`bad_alloc`, or `runtime_error` mentioning `OOM` / `malloc_device`), frees partial shadow allocations and falls back to the full head; shadow build launches run outside the catch so real kernel/execution errors fail closed. Shape/type/free-VRAM checks also disable shadow cleanly. Rollback `B70_NEMOCHONK_MTP_SHADOW_HEAD=0` (and `=1` selects `Q2_SYM128`).
- **Fused GDP (`B70_NEMOCHONK_GDP_FUSE=1` default, 5 → 2 launches per layer):**
  - `GdpConvStateL2Kernel` fuses conv-state update + causal conv + `SiLU` + Q/K L2 norm + snapshot into one launch (`132` WGs × `64` lanes; Q/K blocks `0..95` L2-normalized via exact `join_lanes` tree and `1.0f / (norm > kL2Eps ? norm : kL2Eps)`, V blocks `96..131` skip L2 norm; writes `state` last after all old-state reads/snapshots).
  - `GdpRecGateNormKernel` stages each head's recurrent state in a **`[128][64]` = `32,768 B` (`32 KiB`) SLM tile** (`24` WGs × `64` lanes, plus a separate `64`-float `red` SLM array), runs the verbatim `GdpRecurrenceKernel` FP32 loop order, copies each lane's private SLM column to `snap` for `m < M-1` (no cross-lane state access/races), fuses `GdpGateNormKernel` math via exact `join_lanes` reduction, writes SLM back to `S[h]` once, and guards `red` reuse with a trailing `group_barrier` per `m`.
  - Result: `gdp_prep_rec` launches drop `256 → 64` per 32-layer step (`64.0 lnch/step` measured live) and bucket time `6.770 → 3.131 ms/step` (`2.16×`), with `memcmp == 0` parity on `mixed`, `out`, `S`, `conv_state` and full snapshot buffers for `M=1..4` and `M=8`, padded/exact strides, untouched spare slot `M-1` (`snap=false` at `M=1`), and `std::invalid_argument` on invalid strides. Rollback `B70_NEMOCHONK_GDP_FUSE=0` restores the original 5 launches.
- **Always-on `launch_argmax_batched` (`nemochonk_graph.hpp`):** consolidates verify argmax launches with bit-identical arithmetic (`0-ULP`, signed-zero and `-1e38f` sentinel semantics verified). It is **not** gated by `Q8_FAST` or any separate env flag, so it runs on both `arm0` and `arm1` (making `arm0` slightly conservative — Audit P2 #2) and in `PREWARM=ram` R0.
- **Harness `scripts/bench_nemochonk_nc5.py`:** adds `B70_NEMOCHONK_Q8_FAST`, `B70_NEMOCHONK_MTP_SHADOW_HEAD`, `B70_NEMOCHONK_GDP_FUSE` to `INHERITED_OVERRIDE_KEYS` (stripped from ambient env unless explicitly requested, recorded on receipt), strictly parses `q8_fast/shadow/gdp_fuse` from `[nemochonk] card <N>:` lines and cross-checks both observed banners and expected child env flags on all arms and all 4 rollbacks. Legacy `bench_nemochonk_nc4.py` was deliberately left byte-untouched (Audit P2 #3).

## Binary & Whole-Image `.ze_info` Diff

- **Binary SHA-256 `5/5` match:** `219aa252c3f877f568e7fa18524afb2d4d520c65d0710b28f4aafd2683b48895` (`286,955,072 B`) verified identical across:
  1. `arcane/build/b70_engine` on disk
  2. `/home/steve/.local/bin/b70_engine` installed binary
  3. `/tmp/nc5/engine_zeinfo_diff_nc5.json` (`sha256`)
  4. `/tmp/nc5/prewarm_ram_nc5.json` (`binary_sha256`)
  5. [results/nemochonk-1x-wave5.json](nemochonk-1x-wave5.json) (`binary_sha256`)
- **`.ze_info --baseline` vs Wave-NC4** (baseline SHA `2fe52fae849fdab8a69f0a7dd36a55a6ccc2ddab3f439fe99f27276176b9adbd`):

| Metric | NC4 | NC5 | Delta |
|---|---:|---:|---:|
| `images` | `67` | `68` | **`+1`** |
| `kernels` | `6250` | `6266` | **`+16`** |
| `spills` | `19` | `19` | **`+0`** |
| `private_kernels` | `17` | `17` | **`+0`** |
| `thread_buffer_kernels` | `42` | `42` | **`+0`** |
| `new_or_changed` | — | `[]` | **no pre-existing kernel codegen changed** |

All 16 added kernels (`+1` image) are spill-free and private/thread-buffer-free; `spills=19 / private=17 / tb=42` are the unchanged pre-existing whole-engine baseline counts.

## Audits (Accurate Record — Final Astra Verdict Is `BLOCK` Strictly on 3 Deferred P2s)

- **Carbon Pro (`design-scout` + audit):** initial code/design audit **`0/1/6`** (`0` P0 / `1` P1 / `6` P2); **all findings folded** into the implementation and tests before the final qualification run.
- **Codex Astra 6.3 initial `high` read-only audit (`/tmp/nc5/astra_nc5_audit.md`):** `BLOCK` (`P0=0, P1=3, P2=5`). Its 3 P1s — (1) strict-aliasing/object-lifetime UB on raw 2-byte-aligned scales and repurposed scratch pointers, (2) non-finite inputs reaching float→`int16_t` rounding UB / `Inf*0` in shadow quantization, (3) shadow OOM throwing through construction instead of falling back — **were all fixed and verified PASS** in the final audit, along with P2s on signed-zero/`-1e38f` argmax parity, exception-cleanup leaks (`TempDevice`, test `DeviceFloats`, `Card::room()`), test-oracle R geometry & `M=8` coverage, and the new harness stripping/recording NC5 flags. Raw `output.weight` exclusion also removed the 816 MiB temporary and passed audit explicitly.
- **Codex Astra 6.3 final `high` read-only audit (`/tmp/nc5/astra_nc5_final.md`, against `5a465f43cb`):**
  **`P0=0 · P1=0 · P2=3` — `VERDICT: BLOCK` (strictly on the 3 deferred non-safety P2s below; NOT a PASS verdict).**
  - **Everything safety/lossless/receipt-related PASSED:** all `20` source/safety rows PASS (raw `output.weight`, byte-safe loads/stores, typed `shadow_kept`, NaN/±Inf sanitization, signed-zero canonicalization, strict `-1e38f` sentinel, `TempDevice` disarm, recoverable shadow OOM fallback & accounting, 64 B shadow alignment, GDP barriers/state/snapshot bounds, shadow selection sync & unchanged target verification, zero forbidden subgroup/host-USM/pinned/mlock calls, no additional UB/races/VRAM leaks); `evaluate_fail_closed(r) == (True, [])`, 28/28 raw hashes match, exact binary SHA 5/5, `.ze_info` spill counts unchanged, RAM smokes 12/12 with 0 GPU faults and swap gate passing, `env-check --strict-allowlist` clean, `git status` clean of protected paths, `git diff --check` clean. The audit explicitly concludes: *"The lossless receipt is valid."* Its `BLOCK` is only for incomplete full prior-finding closure and complete rollback coverage:
  1. **P2 #1 — Balanced-mode `M>=8` prefill bypasses XMX and ignores `B70_VERIFY_CHUNK`:** planar `Q8_0` dispatch runs its planar `R=1` FP32 GEMV path at `M>=8` instead of matrix-unit (XMX) prefill in Balanced (non-lossless) mode, and ignores `B70_VERIFY_CHUNK` (`nemochonk_graph.hpp:158–161,1290–1297`, `nemochonk_q8_fast.hpp:219,248–250`). `B70_NEMOCHONK_Q8_FAST=0` restores the raw XMX/chunked path. Lossless `--mode lossless` target verify is unaffected (`0-ULP` token parity proven on all runs).
  2. **P2 #2 — `launch_argmax_batched` has no independent rollback flag:** verify argmax launch consolidation is arithmetic bit-identical (`0-ULP`), but `arm0` retains it because `Q8_FAST=0 / SHADOW=0 / GDP_FUSE=0` does not disable it — making `arm0` slightly conservative (and R0's `48.73` include part of its benefit).
  3. **P2 #3 — Legacy `scripts/bench_nemochonk_nc4.py` intentionally untouched:** the old script still neither strips nor records the 3 NC5 env switches (`Q8_FAST`, `MTP_SHADOW_HEAD`, `GDP_FUSE`) so running it in a contaminated environment could silently inherit NC5 flags. The new [bench_nemochonk_nc5.py](../scripts/bench_nemochonk_nc5.py) strips/records all 3 and passes `179/179` self-tests; NC4's frozen receipt [nemochonk-1x-wave4.json](nemochonk-1x-wave4.json) predates NC5 and is unaffected.

## Driver / Host Hygiene

`TOTAL_NEW_GPU_FAULTS=0` on the entire `28/28` campaign (journal fault count `4531 → 4531`, `journal_qualification_ok=true`) and `new_faults=0` on all 4 `PREWARM=ram` runs plus standalone GPU tests. No reboot, no driver reset, no power/clock/governor/sysctl changes, no model server left running.

## Wave-NC6 Ready Next Levers (From Measured NC5 Profile & Audit — Projections Not Yet Measured)

All Wave-NC6 targets below come directly from `/tmp/nc5/prewarm_ram_nc5_prof.log` (`nemochonk_dec`, `PREWARM=ram`, `gen=32`, NC5 defaults `1/2/1`). None of the expected gains below is a measurement yet; all must keep `--kv f16 --mode lossless` `0-ULP` target parity.

1. **Close the two dominant H2D / host-staging idle gaps (`41.505` of `44.129 ms/step` GPU idle):**
   - Target `moe_down → moe_pack_xetile16` (**`32.392 ms/step`**, `26.8` gaps/step, `1.210 ms` avg) and `shexp → moe_tables` (**`9.113 ms/step`**, `28.0` gaps/step, `325.45 us` avg). These persisted or grew while `gpu_busy` fell `24.7%`, proving expert staging readiness — not kernel math — is now the critical path.
   - Sub-targets from the same log: GPU **`h2d_copy` = `22.827 ms/step`** (`344.2` copies/step, `66.33 us/copy`, only `25.2 GB/s` effective), host **`h2d_submit` = `34.780 ms/step`** (`26.8` submit calls/step at **`1.299 ms/call`**), host **`routed_wait` = `11.176 ms/step`** (`28.0` calls/step at `399.15 us/call`, plus `routed_wait_submit` `1.531 ms/step`), and MoE GEMM stages waiting on packs: `moe_down` `3.749 ms/step` (`296.8 GB/s`, `54.8` lnch), `moe_up` `2.621 ms/step` (`424.5 GB/s`, `54.8` lnch), `moe_pack_xetile16` `2.029 ms/step` (`283.5 GB/s`, `26.8` lnch).
   - Directions to test: issue/batch expert H2D work earlier (routing/top-k is known well before `shexp` finishes — bridge `shexp → moe_tables`), coalesce the `344` per-step small H2D transfers into fewer larger copies to cut `1.3 ms` host submit stalls, overlap `routed_wait` with independent layer/draft work, and tune SLRU prefetch depth/second-queue overlap under `PREWARM=ram` + `direct_dma=1` while staying under `30.1 GiB` VRAM.
2. **Trim remaining micro-launch and GEMM buckets:**
   - **`dense_q8_gemm` = `8.844 ms/step`** (`332.0` launches/step, `26.64 us/launch`): wide microbench gains (`2.20×` at `N=3072 K=12288`) translated to only `-0.97 ms/step` live because several shapes sit near the ~350 GB/s roof (`1.056×` at `N=12288 K=3072 M=4`, `0.992×` at `M=1`) and planar runs `M` in 8/4/1–3 row passes. Inspect per-shape live `M` distribution before adding geometry; close the deferred `M>=8` Balanced XMX + `B70_VERIFY_CHUNK` P2 at the same time.
   - **`hc` = `2.491 ms/step`** (`173.0` launches/step, `14.40 us/launch`), **`router_route` = `1.813 ms/step`** (`56.0` launches/step, `32.38 us/launch`), **`shexp` = `1.880 ms/step`** (`84.0` launches/step), **`moe_tables` = `0.081 ms/step`** (`28.0` launches/step at `2.90 us/launch`): fuse adjacent `hc` / router / table-prep micro-kernels to cut launch count and the `shexp → moe_tables` handoff.
3. **Sweep MTP draft depth `k=4` and `k=5` (untested — NC5 profile ran `k=3`):**
   - With `mtp_draft` cut to **`2.098 ms/step` GPU / `2.414 ms/step` host** (`3.08×` cheaper), drafting an extra 1–2 tokens per step is now cheap if target verify at `M=k+1` stays in a fast planar GEMV bucket. Measured `k=3` baselines to beat: R1 `2.59` emitted tok/step (`78/146` accept) on `gen=128` RAM prewarm, R2 `2.65` (`79/143`), and NC5 profile `2.38` tok/step (`18/36`) on `gen=32` (`mtp_resync` only `0.170 ms/step` GPU, `gdp_rollback` `0.069 ms/step` — rollback overhead will not block `k=4/5`).
   - Gate `k=4` and `k=5` on fresh `PREWARM=ram` and `warm_os_cache` runs separately (never pooled), checking that wider verify `M=5/6` does not cross a slow planar/launch pass boundary that eats the draft gain, with exact target argmax SHA parity and explicit `--spec` rollback.
4. **Close the 3 deferred Astra P2s:** add `B70_VERIFY_CHUNK`-honoring XMX Balanced prefill for `M>=8` (or restrict planar dispatch to Lossless/verify paths) for P2 #1; add an independent rollback env flag for `launch_argmax_batched` and re-run clean attribution so `arm0` excludes it for P2 #2; either retire/alias callers of `bench_nemochonk_nc4.py` to the NC5 harness or document its env stripping explicitly for P2 #3 (then re-audit to convert Astra's `BLOCK (P0=0 P1=0 P2=3)` into a clean `PASS`).

Rollback summary on current defaults: `B70_NEMOCHONK_Q8_FAST=0` (planar off), `B70_NEMOCHONK_MTP_SHADOW_HEAD=0` (shadow off; `=1` selects Q2), `B70_NEMOCHONK_GDP_FUSE=0` (5-launch GDP), `B70_NEMOCHONK_MTP=0` (disable speculative drafter entirely). `launch_argmax_batched` currently has no separate env rollback (P2 #2). No model server left running.
