# Wave-NC6 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` Level Zero BCS Direct H2D + Async H2D Worker + SLM-Tree Router + Planar/Stream Fusion (`1.2153×–1.3709×` `warm_os_cache` ABBA, `65.91 tok/s` `PREWARM=ram` Smoke, Exact Token Parity, `TOTAL_NEW_GPU_FAULTS=0`, Astra `PASS (P0=0 P1=0 P2=0)`)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 `0000:43:00.0`), `Linux 7.0.0-56-generic` (`xe`)
- **Date:** `Dec 28 (UTC)` (`2026-12-28`) · receipt `git_head = 2e9f9e8c6cc8e627cc8991595289b51c32e3fd92` · final binary SHA-256 `90830d56bd6d672ce589fd839193bb7dcd16c23b4e92a54f754d06d4f022a35d` (`binary_bytes = 288178848`)
- **Result JSON:** [results/nemochonk-1x-wave6.json](nemochonk-1x-wave6.json) · Prior wave: [results/nemochonk-1x-wave5.md](nemochonk-1x-wave5.md) · Benchmark runner: [scripts/bench_nemochonk_nc6.py](../scripts/bench_nemochonk_nc6.py) · Engine graph / L0 transport: [arcane/src/models/nemochonk_graph.hpp](../arcane/src/models/nemochonk_graph.hpp) · Planar Q8 fusions: [arcane/src/models/nemochonk_q8_fast.hpp](../arcane/src/models/nemochonk_q8_fast.hpp) · Router / ops: [arcane/src/models/nemochonk_ops.hpp](../arcane/src/models/nemochonk_ops.hpp) · L0 API: [arcane/include/runtime/device.hpp](../arcane/include/runtime/device.hpp)
- **`WAVE_NC6_PASS=1` · `TOTAL_NEW_GPU_FAULTS=0` · `runs=35/35` (`pass=true`, `aborted_reason=null`, `fail_closed_errors=[]`, `evaluate_fail_closed(r) == (True, [])` re-verified directly on the JSON, journal `4531 → 4531`)** · All runs `--kv f16 --mode lossless`, fresh one-shot processes, `100%` exact token SHA parity (`arm0 == arm1`) on golden + all 3 OOD prompts, VRAM `29.39 GiB` at `ctx=4096` and `ctx=32768` (`vram_cap_gib=30.1`), all 38 raw runs (76 logs — 35 timed/evaluated records + 3 untimed OOD warmups) re-parsed by final audit with `0` errors, no model server left running
- models: opus=track-a-impl+audit-fix kimi=track-b-ops+harness+audit-fix+closeout astra=high-audit+high-final-pass carbon=design-scout+audit
- playbook: updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)

## Headline Summary (Regimes Kept Strictly Separate)

Wave-NC6 attacks the Wave-NC5 profile's two dominant GPU idle gaps (`shexp → moe_tables` `9.113 ms/step` and `moe_down → moe_pack_xetile16` `32.392 ms/step`, together `94.0%` of `44.129 ms/step` idle) plus residual micro-launch buckets, with eight `0-ULP` levers defaulting on (`ram_interleave` effective only in `prewarm_ram`; the other seven effective in both regimes): `RAM_INTERLEAVE`, `ASYNC_H2D` (dedicated post-route H2D worker thread), `L0_H2D` (Level Zero BCS immediate command-list copies via `L0FastApi`), `Q8_FUSE` (planar QKVG + file-layout `kpar` alpha+beta pair + `relu2` in `up`), `BATCHED_ARGMAX` (now independently rollback-gated), `DOWN_RETILE` (ExpertDown SGWG `4→2` on cached experts), `HC_FUSE` (stream read/write fusion) and `FAST_ROUTE` (SLM ping-pong tree `FastRouteKernel`).

- **`warm_os_cache` regime** (`B70_NEMOCHONK_PREWARM=0`, `direct_dma=0`, `prefetch=1`, `--stage-mb 64`): **35/35 PASS, `0` GPU faults, `100%` exact token SHA parity**. Both `arm0` and `arm1` run MTP (`--draft <mtp-Q8_0.gguf> --spec 3`): `arm0` turns off all three NC5 levers (`Q8_FAST=0, MTP_SHADOW_HEAD=0, GDP_FUSE=0`) **and** all eight NC6 keys (`=0`), whereas `arm1` runs NC5 defaults (`q8_fast=1, shadow=2, gdp_fuse=1`) + NC6 defaults. Decode gains over `arm0`: **`1.3709×` golden**, **`1.2153×` code**, **`1.3396×` math**, **`1.2957×` prose**.
- **`PREWARM=ram` regime** (`PREWARM=ram` + `direct_dma=1`, targeted smokes, `/tmp/nc6/prewarm_ram_nc6.json`): **`overall_ok=true`, 23/23 receipt checks true, `zero_faults=true`, all `rc=0`**, `swap <= 0.0 MiB` (`-0.0` on R6), exact SHAs on every row. Default `k=3` R1 (`65.72 tok/s`) reached **`+17.95%`** over same-regime NC6-all-off R0 (`55.72 tok/s`); appended R6 (`ram_interleave=0, down_retile=0`) reached **`65.91 tok/s`** (`+18.25%` vs R0). R5 (`B70_PROF=1`, `gen=32`) reached **`40.01 tok/s`** vs NC5's matching R3 `27.95 tok/s` (**`+43.1%`**).
- **Why L0 BCS transport matters:** bypassing SYCL/UR per-copy submission/event handling removes the `~60 us/call` host tax measured in Probe B (`SYCL_SPLIT` `11.79–12.91 GB/s` wall vs `L0_SPLIT` `22.77 GB/s`, `~1.76×` on anonymous pageable RAM), while the async post-route worker overlaps copy planning/issuance with GPU compute. In `warm_os_cache` single-lever rollbacks, `B70_NEMOCHONK_L0_H2D=0` alone drops golden decode to **`24.73 tok/s`** (vs `31.01–32.03` on the other six NC6-lever rollbacks and `27.99` on `MTP=0`).
- **Regime isolation:** `warm_os_cache` and `PREWARM=ram` are in separate tables below and are **never pooled into any mean, ratio or shared table column** (`regimes_never_mixed_in_means=true`). Cross-wave profile comparisons (`NC5 R3 → NC6 R5`) are strictly within `PREWARM=ram`, `B70_PROF=1`, `gen=32`.

## Live `warm_os_cache` Multi-Prompt ABBA ([results/nemochonk-1x-wave6.json](nemochonk-1x-wave6.json))

- **Protocol:** `0→1→1→0` fresh processes at `abba_ctx=4096`, `B70_PROF=0`, `--stage-mb 64`, `--spec 3`, `hnorm_post=1` on all ABBA runs (`hnorm_post=0` only on `MTP=0` non-spec rollback). Observed banner flags (`q8_fast`, `shadow`, `gdp_fuse` and the NC6 effective flags, including `ram_interleave=0` in `warm_os_cache`) and `DECODE` MTP counters were verified from child logs on every record and OOD warmup. `shadow_mode=2` (`Q1_SYM256`); `stage_mb=64` cross-checked in every record's env.
- **Pre-candidate A/A & preregistered floor:** persisted before any candidate arm (`preregistered_thresholds_written_before_candidates=true`): `n_aa=2` (`n_runs=4`, `tok/s = 21.95 / 21.70 / 22.48 / 23.36`), `sigma_aa_log=0.0352521099`, `gross_regression_ratio_floor=0.8684819821` (`0.868482`, formula `exp(-max(0.05, 4*sigma))`). `gross_regression_failures=[]` and every prompt has `decode_ratio_floor_ok=true` and `complete_0_1_1_0=true`.
- **Untimed OOD warmups & acceptance:** fault-checked untimed `arm0` OOD warmups ran before each OOD block (`no_ood_warmup=false`, excluded from means). Mean accepted drafts per target step on active timed `arm1` runs: **`1.4297`** (`1.429676`, `2.4297` emitted tokens/step). All OOD runs emitted `128/128` tokens (`ood_parity_all_ok=true`, `all_golden_sha_match=true`).
- **VRAM:** **`29.39 GiB`** on all 35 receipt runs (`cache_slots` `7156` on ABBA arms, `7188` on `arm0` / shadow-off rows, `7055` at `ctx=32768`), under the `30.1 GiB` cap at both `ctx=4096` and `ctx=32768`.

| Prompt (`prompt_id`) | Gen | `arm0` decode runs (`tok/s`) | `arm1` decode runs (`tok/s`) | Mean `arm0 → arm1` (`tok/s`) | Decode speedup | Prefill mean `arm0 → arm1` (`tok/s`) | Exact token SHA-256 (`arm0 == arm1`) |
|---|---:|---|---|---|---|---|---|
| `golden_france` (`"The capital of France is"`) | 32 | `22.57 / 22.08` | `30.56 / 30.65` | **`22.325 → 30.605`** | **`1.3709×`** (`1.370885`) | `10.2 → 12.1` | `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73` |
| `ood_code` (Levenshtein two-row prompt) | 128 | `34.22 / 35.13` | `38.42 / 45.86` | **`34.675 → 42.140`** | **`1.2153×`** (`1.215285`) | `19.7 → 20.4` | `90eef2787fdff6a45f06ce2a75302fa124c6dbeb09a282db57a999687d304c6c` |
| `ood_math` (CRT proof-continuation stem) | 128 | `47.36 / 47.16` | `63.58 / 63.04` | **`47.260 → 63.310`** | **`1.3396×`** (`1.339611`) | `30.15 → 28.9` | `85f41ce0887a745f1bc9503412f47da622037dcdbf8438b505feb7d730361466` |
| `ood_prose` (night-train / lighthouse) | 128 | `34.17 / 34.34` | `40.10 / 48.67` | **`34.255 → 44.385`** | **`1.2957×`** (`1.295723`) | `22.4 → 24.25` | `c5d3e3eb0a023cb308c31b6238111c05c01d40b1d96b3019c635d44f16fdd1b6` |

### Rollbacks, Profiler Diagnostics & 32K Context Smoke (`warm_os_cache` only)

All 11 rollback rows and the 32K smoke emitted exact golden SHA `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`, used `29.39 GiB` VRAM and had `0` new GPU faults; all rows below are **excluded from all ABBA means**.

| Run (`tag` suffix) | Scope / override (verified banner) | Decode `tok/s` | Prefill `tok/s` |
|---|---|---:|---:|
| `prof_arm0` / `prof_arm1` | `B70_PROF=1` on `arm0` (NC5+NC6 levers `0`) / `arm1` (NC5+NC6 defaults on) | `19.68` / `27.46` | `9.8` / `11.7` |
| `rollback_l0h2d0` | **`B70_NEMOCHONK_L0_H2D=0`** (all other NC6 levers + NC5 defaults on) | **`24.73`** | `11.5` |
| `rollback_asynch2d0` | `B70_NEMOCHONK_ASYNC_H2D=0` (`l0_h2d=1` remains active) | `31.90` | `11.8` |
| `rollback_q8fuse0` | `B70_NEMOCHONK_Q8_FUSE=0` (`q8_fuse=0` effective token) | `31.64` | `11.8` |
| `rollback_batchedargmax0` | `B70_NEMOCHONK_BATCHED_ARGMAX=0` | `31.31` | `12.3` |
| `rollback_downretile0` | `B70_NEMOCHONK_DOWN_RETILE=0` | `31.84` | `12.3` |
| `rollback_hcfuse0` | `B70_NEMOCHONK_HC_FUSE=0` | `32.03` | `12.6` |
| `rollback_fastroute0` | `B70_NEMOCHONK_FAST_ROUTE=0` | `31.01` | `12.1` |
| `rollback_mtp0` | `B70_NEMOCHONK_MTP=0` (`mtp=0, shadow=0, hnorm_post=0`, non-spec) | `27.99` | `12.4` |
| `rollback_q8fast0` | `B70_NEMOCHONK_Q8_FAST=0` (`q8_fast=0`, `q8_fuse=0` effective) | `31.77` | `12.3` |
| `rollback_mtpshadowhead0` | `B70_NEMOCHONK_MTP_SHADOW_HEAD=0` (`shadow=0`) | `29.62` | `12.3` |
| `rollback_gdpfuse0` | `B70_NEMOCHONK_GDP_FUSE=0` | `31.61` | `12.5` |
| `ctx32768_smoke` | `--ctx 32768` (allocation/context smoke, not a full 32K needle; `cache_slots=7055`) | `30.98` | `12.0` |

**Rollback attribution:** disabling `L0_H2D` (`24.73 tok/s`) is by far the largest single-lever drop — below both `MTP=0` (`27.99`) and all other NC6 rollbacks (`31.01–32.03` for `ASYNC_H2D`, `Q8_FUSE`, `BATCHED_ARGMAX`, `DOWN_RETILE`, `HC_FUSE`, `FAST_ROUTE`). Individual micro-fusion and `DOWN_RETILE`/`HC_FUSE`/`FAST_ROUTE` single-lever toggles in `warm_os_cache` sit inside the run-to-run envelope (`31.01–32.03`); their value is launch-count and idle-gap reduction, not isolated warm-cache tok/s. `ASYNC_H2D=0` alone leaving `L0_H2D=1` at `31.90` likewise shows L0 copy transport dominates once `l0_h2d=1` is active in `warm_os_cache`.

## Separate `PREWARM=ram` Targeted Smokes (`/tmp/nc6/prewarm_ram_nc6.json`, `overall_ok=true`, 23/23 Checks, `0` Faults)

Qualification smokes on final binary `90830d56…` with `B70_NEMOCHONK_PREWARM=ram`, anonymous-RAM expert banks and `direct_dma=1` (`--kv f16 --mode lossless`, `hnorm_post=1`, NC5 `q8_fast=1, shadow=2, gdp_fuse=1` on in **all** rows including R0). **Never mixed with `warm_os_cache` means, ratios or speedups.**

| Smoke | Overrides (`k` / `gen`, NC6 banner tokens `ram_interleave/async_h2d/l0_h2d/q8_fuse/batched_argmax/down_retile/hc_fuse/fast_route`) | Decode `tok/s` | Steps / tok/step / accept | Prefill `tok/s` | Load `s` | VRAM (`GiB`) | Swap (`MiB`) | Token SHA-256 & parity |
|---|---|---:|---|---:|---:|---:|---:|---|
| `R0_nc5_base_gen128` | NC6 all `0` (`0/0/0/0/0/0/0/0`), `k=3`, `gen=128` | **`55.72`** | `49` steps, `2.59` tok/step, `78/146` (`53.4%`) | `17.3` | `148.15` | `29.39` | `0.0` | Full 128-tok `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`, prefix-32 `c5ed0c68…` |
| `R1_nc6_def_k3_gen128` | NC6 defaults all `1` (`1/1/1/1/1/1/1/1`), `k=3`, `gen=128` | **`65.72`** (`+17.95%` vs R0) | `49` steps, `2.59` tok/step, `78/146` (`53.4%`) | `17.1` | `246.07` | `29.39` | `0.0` | Exact full `46ccaa37…` and prefix-32 `c5ed0c68…` |
| `R2_nc6_dr0_k3_gen128` | `down_retile=0` (`1/1/1/1/1/0/1/1`), `k=3`, `gen=128` | **`65.78`** (`+18.05%` vs R0) | `49` steps, `2.59` tok/step, `78/146` (`53.4%`) | `18.0` | `249.82` | `29.39` | `0.0` | Exact full `46ccaa37…` and prefix-32 `c5ed0c68…` |
| `R3_nc6_def_k4_gen128` | defaults, `k=4` (`--spec 4`), `gen=128` | `56.54` (`-14.0%` vs R1) | `49` steps, `2.59` tok/step, `78/193` (`40.4%`) | `18.1` | `239.05` | `29.39` | `0.0` | Exact full `46ccaa37…` |
| `R4_nc6_def_k5_gen128` | defaults, `k=5` (`--spec 5`), `gen=128` | `54.61` (`-16.9%` vs R1) | `46` steps, `2.76` tok/step, `81/225` (`36.0%`) | `18.0` | `244.63` | `29.39` | `0.0` | Exact full `46ccaa37…` |
| `R5_nc6_prof_k3_gen32` | defaults, `B70_PROF=1`, `k=3`, `gen=32` | **`40.01`** (vs NC5 R3 `27.95`, **`+43.1%`**) | `13` steps, `2.38` tok/step, `18/36` (`50.0%`) | `17.0` | `251.24` | `29.39` | `0.0` | Exact golden `c5ed0c685de3…` (`c5ed0c68…` prefix-32 PASS) |
| `R6_nc6_ri0_dr0_k3_gen128` | `ram_interleave=0, down_retile=0` (`0/1/1/1/1/0/1/1`), `k=3`, `gen=128` | **`65.91`** | `49` steps, `2.59` tok/step, `78/146` (`53.4%`) | `18.6` | `236.95` | `29.39` | `-0.0` | Exact full `46ccaa37…` and prefix-32 `c5ed0c68…` |

Additional exact facts & provenance notes:

- **Cache & PCIe telemetry:** `cache_slots=7116` on R0/R1/R2/R5/R6 (`85.02%` hit rate on `gen=128` rows), `7106` on R3 (`86.39%`), `7096` on R4 (`86.52%`), and `65.56%` on the `gen=32` profiled R5. All `mem_avail_before` ~`110 GiB`; zero new kernel journal faults on every run.
- **Branch 2 (honest `load_s` threshold miss — kept binary without rebuilding):** R6's load time **`236.95 s` exceeded the `175 s` Branch-2 threshold** versus R0's `148.15 s` load. Cause: R0 ran first while the `44.62 GiB` expert file was **warm in the OS page cache prior to `POSIX_FADV_DONTNEED`**, whereas R1–R6 loaded cold from the USB RAID (`236.95–251.24 s`). Rebuilding for load speed would have invalidated the already-verified binary; the campaign kept binary `90830d56…`. R6 also **slightly beat both R1 and R2 on all three metrics** (decode `65.91` vs `65.72`/`65.78`, prefill `18.6` vs `17.1`/`18.0` `tok/s`, load `236.95` vs `246.07`/`249.82` s), though the decode margins (`0.19` / `0.13 tok/s`) are small and within single-run noise — `ram_interleave` and `down_retile` show no net live win.
- **Receipt timestamp provenance:** `/tmp/nc6/prewarm_ram_nc6.json` `finished_utc = 2026-12-28T17:56:09.717266+00:00` reflects the original 6-run sweep (R0–R5, whose summary checks `all_6_completed`, `r0_*`…`r4_*` were written then); **R6 was appended afterwards and verified** via the six added `r6_*` checks (`r6_rc0`, `r6_zero_faults`, `r6_swap_ok`, `r6_vram_ok`, `r6_sha_exact`, `r6_banner_ri0_dr0`), all `true` with `overall_ok=true`.
- **MTP depth dead-end (`k=4`, `k=5`):** raising `k` from `3` to `4` drafted `193` proposals instead of `146` across the same `49` target steps and accepted the **exact same `78` tokens** (`2.59 tok/step` unchanged), yet ran `14.0%` slower (`65.72 → 56.54 tok/s`) because extra draft positions pull extra cold experts over PCIe that are rejected without adding emitted tokens. `k=5` accepted only `+3` tokens total (`81` vs `78`, `2.76 tok/step`) for `+79` drafted tokens and fell further to `54.61 tok/s` (`-16.9%`). `k=3` stays default.

### Standalone Pre-Probes (`/tmp/nc6/probes.txt`)

- **Probe A (`RouteKernel` baseline before `FastRouteKernel`):** `28×` router launches cost `1.3176 ms` GPU (`47.06 us/lnch`) at `M=1`, `1.3127 ms` (`46.88 us/lnch`) at `M=4` (`mtp_k3`), `1.3136 ms` (`46.91 us/lnch`) at `M=6` (`mtp_k5`); wall `1.546–1.551 ms` — router time was flat in `M` and launch-chain dominated.
- **Probe B (L0 BCS H2D on anonymous pageable RAM, `L0_INIT ok copy_ord=1 dedicated_bcs=1`):** `JOURNAL_FAULTS: 4486 → 4486` (`delta=0`).

| Transport (anonymous RAM) | Calls / burst | Submit (`ms`) | Wall (`ms`) | Effective `GB/s` (wall) | Host tax (`us/call`) |
|---|---:|---:|---:|---:|---:|
| `SYCL_SPLIT` | `344` | `44.43–48.64` | `44.54–48.75` | `11.79–12.91` | `60.34–72.29` |
| `SYCL_CONTIG` | `172` | `35.48–37.54` | `35.57–37.64` | `15.28–16.16` | `62.93–76.32` |
| `L0_CONTIG` | `172` | `25.30–30.60` | `25.38–30.68` | `18.74–22.65` | — |
| `L0_SPLIT` | `344` | `25.10–25.18` | `25.17–25.25` | **`22.77–22.84`** | — |

`L0_SPLIT` reaches `22.77 GB/s` and `~1.76×` wall speedup over `SYCL_SPLIT` while submitting `2×` as many pieces (`344` vs `172`) — removing the `~60 us/call` SYCL/UR per-copy host tax makes fine-grained split copies cheap. (L0 appends from pageable RAM also block the caller until the copy completes, so appending `344` pieces plus one `HostSynchronize` already serializes completion cleanly.)

### `B70_PROF=1` Bucket Delta (`PREWARM=ram`, `gen=32`, `nemochonk_dec` — NC5 R3 → NC6 R5)

Both profiles decoded identically structured steps: **`13` target steps, `31` emitted tokens (`2.38 tok/step`), `accept=18/36` (`50.0%`)**. Step wall dropped **`75.698 → 53.218 ms/step`** (`-22.480 ms`, **`-29.7%`**); `gpu_span` `75.531 → 53.080 ms/step`; **`gpu_busy` `31.402 → 29.695 ms/step`** (`-5.4%`); **`idle_gaps` `44.129 → 23.385 ms/step` (`-47.0%`)**; `launches` `1465.3 → 898.4/step` (**`-38.7%`**). GPU busy share of span rose from `41.6%` to **`55.9%`**. This is a textbook latency-hiding result: compute itself (`gpu_busy`) barely changed, and almost all of the step-time reduction came from deleting host/wait/idle gaps.

| Metric / GPU bucket (`nemochonk_dec`) | NC5 R3 | NC6 R5 (exact) | Delta / ratio | NC6 `lnch/step` (`us/lnch`, `GB/s`) |
|---|---:|---:|---|---|
| `wall` (`ms/step`) | `75.698` | **`53.218`** | **`-29.7%`** | — |
| `gpu_busy` (`ms/step`) | `31.402` | `29.695` | `-5.4%` | — |
| `idle_gaps` (`ms/step`) | `44.129` | **`23.385`** | **`-47.0%`** | — |
| `launches` (`/step`) | `1465.3` | **`898.4`** | **`-38.7%`** (`-566.9`) | — |
| gap `shexp → moe_tables` (`ms/step`) | `9.113` (`325.45 us` avg, `28.0/step`) | **`0.105`** (`3.76 us` avg, `28.0/step`) | **`-86.8×`** (`-9.008 ms`) | — |
| gap `moe_down → moe_pack_xetile16` (`ms/step`) | `32.392` (`1210.04 us` avg, `26.8/step`) | **`20.957`** (`854.04 us` avg, `24.5/step`) | **`-35.3%`** (`-11.435 ms`) | — |
| `h2d_copy` (SYCL queue bucket) | `22.827` (`66.33 us/lnch`, `25.2 GB/s`) | **absent from `nemochonk_dec` GPU bucket table** | L0 CL copies are not SYCL-queue profiled events | (`h2d` host timers below) |
| `dense_q8_gemm` | `8.844` | `7.844` | `-1.000 ms` (`1.13×` bucket time) | `200.0` (was `332.0`), `39.22 us/lnch` |
| `moe_down` | `3.749` | `3.828` | `+0.079 ms` | `54.8`, `290.7 GB/s` |
| `gdp_prep_rec` | `3.131` | `3.181` | `+0.050 ms` | `64.0`, `49.70 us/lnch` |
| `moe_up` | `2.621` | `2.635` | `+0.014 ms` | `54.8`, `422.3 GB/s` |
| `hc` | `2.491` (`14.40 us/lnch`) | `2.608` (`23.08 us/lnch`) | launches `-34.7%` (`173.0 → 113.0`), bucket ms `+0.117` under prof | `113.0` |
| `moe_pack_xetile16` | `2.029` | `2.100` | `+0.071 ms` | `26.8`, `273.8 GB/s` |
| `head` | `2.003` | `2.010` | `+0.007 ms` | `3.0` |
| `mtp_draft` (GPU) | `2.098` | `1.975` | `-0.123 ms` | `101.5` |
| `shexp` | `1.880` (`22.38 us/lnch`) | `1.972` (`35.21 us/lnch`) | launches `-33.3%` (`84.0 → 56.0`) | `56.0` |
| `router_route` | `1.813` (`32.37 us/lnch`) | **`0.841`** (`15.02 us/lnch`) | **`-0.972 ms` (`2.16×`)** | `56.0` |
| `moe_tables` | `0.081` (`2.90 us/lnch`) | `0.050` (`1.77 us/lnch`) | `-0.031 ms` | `28.0` |
| `mtp_resync` / `gdp_rollback` | `0.170` / `0.069` | `0.169` / `0.068` | flat | `14.0` / `1.5` |

Host timers (`nemochonk_dec:host`, NC5 R3 → NC6 R5):

- **`routed_wait` `11.176 → 0.626 ms/step`** (`28.0` calls/stp; `399.15 → 22.36 us/call`, **`-10.550 ms/step`, `17.9×`**).
- `verify_target` `69.038 → 48.121 ms/step` (`0.9` call/stp, overlaps device work), **`h2d_submit` `34.780 → 33.249 ms/step`** (`26.8` calls/stp, `1,299.27 → 1,242.06 us/call`), plus `h2d_wait` `27.630 ms/step` (`1,032.14 us/call`) and `h2d_half_wait` `0.095 ms/step` in NC6 R5 (`h2d_wait` / `h2d_half_wait` are separate half-copy timers in NC6). `mtp_draft` host `2.414 → 2.495 ms/step`, `routed_wait_submit` `1.531 ms/step` in NC5 (folded into the async handoff path in NC6). Next NC6 idle gap is `moe_down → moe_pack_xetile16` at `20.957 ms/step` (next gaps are all `<= 0.471 ms/step`: `mtp_draft → mtp_draft` `0.471`, `hc → hc` `0.388`, `moe_sum_norm → hc` `0.308`). Standalone `HC_ABBA` (`run_core_fixed.log`): read2 `715.23 → 497.19 us` (`1.44×`), write_read `380.28 → 375.92 us` (`1.01×`); `ROUTE_NC6_ABBA` on post-fix build `M=1/4/6` `3.16×/3.15×/3.15×` (`46.80–46.95 → 14.81–14.91 us/lnch`), initial `run_core.log` `3.19×` (`46.79 → 14.65 us/lnch`).

## What Landed (Implementation Details & Closes Both NC5 Deferred Code P2s)

- **L0 BCS immediate command-list H2D (`L0_H2D=1` default, `B70_NEMOCHONK_L0_H2D=0` rollback):** `L0CopyList` resolves `L0FastApi` (`arcane/include/runtime/device.hpp`) copy entry points and opens one dedicated BCS immediate command list (`create_l0_bcs_imm_cl`) on the device. `open()` first runs a **`cl_sync` probe on the empty command list** so a driver refusing command-list host sync falls back cleanly to the SYCL queue before any expert copy is submitted. `sync()` checks `zeCommandListHostSynchronize` (`cl_sync`) and throws on failure; no per-copy SYCL event or handle crosses into SYCL. Teardown (`close()`, audited after P1-2/P2-1) runs a checked final `cl_sync` **before any host `ram_experts` buffer or device context is released**; if sync fails it refuses to destroy the live list, returns `false`, and **quarantines (deliberately leaks) host buffers, copy queue and device context** rather than letting DMA touch freed memory. `close()` is idempotent and fake-driver tested (`9/9`).
- **Async post-route H2D worker (`ASYNC_H2D=1` default, requires `PREFETCH`; `B70_NEMOCHONK_ASYNC_H2D=0` rollback):** `route()` posts a job to a dedicated `OneJobThread` (`h2d` is the last member of the graph struct so it is destroyed before anything it touches). The worker reads routed IDs, plans SLRU slot assignments/job lists into its own handoff arrays, and issues the first half's expert copies without launching on `dev->q` or touching `prof`; double-buffered `half_read` / `half_copied` events let the model overlap half-1 consumption with half-2 staging. `reset()` clears `half_copied` and resets `ids_ready` so a failed step never poisons the next step's copies. `B70_NEMOCHONK_RAM_INTERLEAVE` (`=1` in `prewarm_ram` banner, `=0` in `warm_os_cache`) pairs `[up|down]` halves side by side in RAM — measured no net gain (see R6 vs R1/R2).
- **SLM-tree `FastRouteKernel` (`FAST_ROUTE=1` default, `B70_NEMOCHONK_FAST_ROUTE=0` rollback):** `64` lanes × `512` experts (`8` experts/lane); precomputes sigmoid `p` and `sel = p + bias` in SLM plus a shared non-finite flag array (`bad` rows fail closed to `ids=-1, wts=0` for all lanes uniformly). Each lane caches its best `(sel, id)` in registers and runs `10` rounds of ping-pong SLM max-reduction trees (`kSlm = 1355` floats = `5,420 B` SLM, no local arrays, no shuffles, exact `routes_before` tie-break matching the original router's order). Includes the **mandatory post-loop `group_barrier`** before lanes read the final probabilities from `slm[kTopP + …]` (closing Astra P1-1 SLM race). Output `wts` uses the verbatim `(p / sum) * kRoutedScale` formula — `0-ULP` token parity.
- **Planar QKVG + exact-kpar alpha/beta + `relu2` + HC fusion (`Q8_FUSE=1`, `HC_FUSE=1` defaults, `=0` rollbacks):** `launch_planar_qkvg` fuses Q/K/V/gate GDP projections into one planar GEMV launch writing into pitched destination slices (`K`/`N`/`ldY` guarded, null-pointer checks added after Carbon P2-4). `alpha`/`beta` (small `N<=512` weights deliberately left in **file layout**) are fused into one `Q8KparPairKernel` (`launch_q8_kpar_pair`) over `Na+Nb` columns that preserves exact `kpar` reduction per output; `relu2` is applied inside planar `up` GEMV. `HC_FUSE` merges stream read/write passes that meet in one launch (`hc` launches `173 → 113/step`). One shared predicate `q8_fused()` drives both the banner and dispatch (`Q8_FUSE` only effective when planar weights are loaded). All launch helpers reject null pointers and partial buffer overlaps while allowing exact in-place `u == out`.
- **Closes NC5 deferred code P2 #1 (`M>=8` Balanced prefill & `B70_VERIFY_CHUNK`):** planar GEMM launches pass `verify_chunk_cap(8, 8)` so row chunks are capped at `8` rows and every row's arithmetic stays independent of surrounding batch shape. `set_quality_mode(mode, ...)` (no-throw, exception-contained) supports `0` (Lossless) and `1` (Balanced): `set_quality_mode(1)` releases/repacks planar `Q8_0` back to file layout (`relayout_q8_weights(planar=false)`) between requests so Balanced chunks `M>=8` run on XMX matrix units in file layout, and `set_quality_mode(0)` restores planar order when `Q8_FAST=1` (file layout gives identical bits in Lossless, so fallback back to Lossless succeeds even if repacking is refused). Temporary storage is released before state commit and uncertain half-way failures set `weights_lost` poison state (throwing on later `reset()`/use rather than serving corrupted weights).
- **Closes NC5 deferred code P2 #2 (batched argmax independent rollback):** `B70_NEMOCHONK_BATCHED_ARGMAX=1|0` now independently gates the consolidated multi-row verify argmax (`launch_argmax_batched` consolidation) vs one argmax launch per verified row; `arm0` explicitly sets it `0`, and rollback `B70_NEMOCHONK_BATCHED_ARGMAX=0` verified `0-ULP` parity live (`31.31 tok/s` golden).

## Standalone Tests & Static Gates

All results verified on final source/binary `90830d56…` with `0` GPU faults:

| Test / gate | Result |
|---|---|
| `test_nemochonk_ops_cpu` (ASan/UBSan CPU ops) | **`1,493,877 / 1,493,877` PASS** |
| `test_nemochonk_q8_fast_gpu` ([test source](../arcane/tests/test_nemochonk_q8_fast_gpu.cpp)) | **`3,253 / 3,253` PASS**, **`0` spills / `0` private / `0` thread buffers** (`images=4, kernels=50`, `/tmp/nc6/zeinfo.log`, test `.so`/binary SHA `68a7b80dbd563d6fccbdbf0c87aceb95a55102949245ae0e33bd1513d0fbe708`) |
| `L0CopyList` fake-driver (`L0FastApi` stub, `/tmp/nc6/l0_fake.log`) | **`9 / 9` PASS** (open probes once, close confirms, idempotent second close, failed empty-list probe falls back & destroys list, missing symbol/CL fallbacks, failed sync throws and keeps list, unconfirmed close keeps list un-destroyed, destroy failure after confirmed sync still confirms) |
| `test_nemochonk_gdp_fuse_gpu` ([test source](../arcane/tests/test_nemochonk_gdp_fuse_gpu.cpp)) | **`375 / 375` PASS** |
| `test_nemochonk_nc6_ops_gpu` (`test_nc6_core`, [test source](../arcane/tests/test_nemochonk_nc6_ops_gpu.cpp)) | **`837 / 837` PASS**, `27` kernels, `0` spills / `0` priv / `0` tb (`0-ULP` HC/router parity + 44 overlap/null rejection guard checks, genuine stream-reset ABBA) |
| `test_nc6_xetile` (`61` checks) | **`61 / 61` PASS**, `21` kernels, `0` spills / `0` priv / `0` tb (includes `DOWN_COLD`/`DOWN_WARM` SGWG 1/2/4 sweep — SG2 `speedup_vs4` `0.983–1.009×` across multi-group cases, no consistent win) |
| `scripts/bench_nemochonk_nc6.py --self-test` | **`278 / 278` PASS** (`SELF_TEST checks=278 failures=0 PASS`, confirmed in Astra final3) |
| `arcane/tests/arcane_kernel_gate.py env-check --strict-allowlist` | **`ok=true`, `scanned=84`, `0` violations (`violations=[]`), `0` stale (`stale_allowlist=[]`)** |
| Integrated engine `.ze_info` vs NC5 | `0` new spills, `0` new private/thread-buffer kernels, `new_or_changed=[]` (below) |

## Binary & Whole-Image `.ze_info` Diff

- **Binary SHA-256 `5/5` match** (`90830d56bd6d672ce589fd839193bb7dcd16c23b4e92a54f754d06d4f022a35d`, `288,178,848 B`):
  1. `arcane/build/b70_engine` on disk (re-verified via `sha256sum`)
  2. `/home/steve/.local/bin/b70_engine` installed binary (re-verified identical via `sha256sum`)
  3. `/tmp/nc6/engine_zeinfo_diff_nc6.json` (`sha256`)
  4. `/tmp/nc6/prewarm_ram_nc6.json` (`binary_sha256`)
  5. [results/nemochonk-1x-wave6.json](nemochonk-1x-wave6.json) (`binary_sha256`)
- **`.ze_info --baseline` vs Wave-NC5** (baseline SHA `219aa252c3f877f568e7fa18524afb2d4d520c65d0710b28f4aafd2683b48895`, `/tmp/nc6/engine_zeinfo_diff_nc6.json`):

| Metric | NC5 | NC6 | Delta |
|---|---:|---:|---:|
| `images` | `68` | `68` | **`+0`** |
| `kernels` | `6266` | `6301` | **`+35`** |
| `spills` | `19` | `19` | **`+0`** |
| `private_kernels` | `17` | `17` | **`+0`** |
| `thread_buffer_kernels` | `42` | `42` | **`+0`** |
| `new_or_changed` | — | `[]` | **no pre-existing kernel codegen changed** |

All 35 added kernel entries are spill-free and private/thread-buffer-free; `spills=19 / private=17 / tb=42` are the unchanged whole-engine baseline counts.

## Audits (Carbon + Codex Astra High: Initial `0/4/12` → Final `VERDICT: PASS (P0=0 P1=0 P2=0)`, All 16 Findings Closed)

- **Carbon Pro (`design-scout` + audit):** code/design audit **`0/1/6`** (`0` P0 / `1` P1 / `6` P2) — all findings folded (including launch null/overlap guards on repack/unpack and GEMM/QKVG/kpar-pair launches) and verified before final qualification.
- **Codex Astra 6.3 `high` read-only audit progression (all read-only, zero repo edits by auditor):**
  1. **Initial audit (`/tmp/nc6/astra_nc6_audit.md`): `BLOCK` (`P0=0, P1=4, P2=12` — 16 findings):**
     - **4 P1s:** (1) `FastRouteKernel` SLM race — lane writing a final probability after the last loop barrier read unsynchronized by others during normalization → added post-loop `group_barrier`; (2) failed L0 sync could free host RAM while DMA still read it (destructor discarded drain errors, `ram_experts` freed before `l0_copy` close) → explicit checked close before freeing buffers + quarantine on unconfirmed completion; (3) `set_quality_mode` transition not exception-atomic (`tmp.release()` after clearing `weights_lost`, exceptions escaping bool interface) → release temporary first, catch/return `false` on recoverable refusal, retain persistent poison (`weights_lost`) after uncertain mutation; (4) harness banner regex accepting malformed suffixes (`l0_h2d=1x`), conflicting duplicate tokens and cross-line fallback fields → strict single complete whitespace-delimited token checks on card banners.
     - **12 P2s:** empty-list host-sync probe in `open()`; unified `q8_fused()` banner/dispatch predicate; `MTP_SPEC` consumed via `take_env()` like other env handoffs; overlapping range guards (`u==streams` unsafe at `M>=2`) with real rejection tests instead of `check(true)`; test flush geometry `{4096,1}` with unique writers; SG2 speedup baseline using its own `m2c` mean; genuine `HC_ABBA` with identical initial stream resets; test oracle byte-index-before-signed-cast UB; separate alpha/beta microbenchmark destination isolation (`beta → g`, `alpha → y`); stripping/recording ambient `B70_VERIFY_CHUNK` in the harness; MTP-off counter parsing & `hnorm_post=0` enforcement; regime-specific rollback lists/metadata (`RAM_INTERLEAVE` excluded from warm-cache rollbacks since already `0` there) and full OOD warmup revalidation.
  2. **Final1 (`/tmp/nc6/astra_nc6_final.md`): `BLOCK (P0=0 P1=1 P2=1)`** — 14/16 findings confirmed FIXED on disk; remaining open: **P1-4** (some non-NC6 effective rollback banner fields still accepted malformed/conflicting values) and **P2-11** (MTP counter mutations could still false-pass). Original measured results explicitly judged valid (`14/16` safety items verified FIXED with line references).
  3. **Final2 (`/tmp/nc6/astra_nc6_final2.md`): `BLOCK (P0=0 P1=0 P2=1)`** — P1-4 confirmed fixed (`98/98` malformed/conflicting banner mutations rejected, `10/10` MTP-off and `518/518` active-MTP counter mutations rejected); one narrow P2-11 gap remained on active-MTP DECODE depth tokens: `nemochonk-mtp=3.5` (`37/37` false passes), duplicate/conflicting `nemochonk-mtp=3, nemochonk-mtp=9x`, `tok/step=2.38x`, and MTP-off `mtp=9x`. Self-test then `273/273`.
  4. **Final3 (`/tmp/nc6/astra_nc6_final3.md`): `VERDICT: PASS (P0=0 P1=0 P2=0)`** — all five mutation classes verified rejected with **zero false passes** (`37/37`, `37/37`, `37/37`, `37/37`, `1/1`, also rejected when followed by a clean `DECODE` line); original receipt `evaluate_fail_closed` reconciliation returned `(True, [])`; all **38 raw runs (76 logs)** re-parsed and checked for banner and MTP agreement with **zero errors**; `--self-test` printed **`SELF_TEST checks=278 failures=0 PASS`**. **All 16 initial findings closed; final verdict `PASS (P0=0 P1=0 P2=0)`.**

## Driver / Host Hygiene

`TOTAL_NEW_GPU_FAULTS=0` across the entire `35/35` campaign (`journal_fault_count` `4531 → 4531`, `journal_qualification_ok=true`), `0` new faults on all 7 `PREWARM=ram` runs, Probe A/B (`4486 → 4486`) and standalone GPU tests. `set -e` AOT builds were run outside timed regions; no reboot, no driver reset, no power/clock/governor/sysctl changes, and no model server left running.

## Wave-NC7 Ready Next Levers (From Measured NC6 Profile — Projections Not Yet Measured)

1. **Attack the remaining `20.957 ms/step` `moe_down → moe_pack_xetile16` idle gap** (`24.5` gaps/step, `854.04 us` avg; all other gaps `<= 0.471 ms/step` now): it is the last large idle block in NC6 R5. Profile where the `854 us` per gap goes (expert pack dependency on late half-2 expert arrivals / cache misses vs pack launch serialization), and overlap `moe_pack_xetile16` for ready half-1 experts with half-2 H2D arrival rather than waiting for the full block.
2. **Close remaining host-side copy-planning/wait time:** `h2d_submit` is still `33.249 ms/step` (`26.8` calls, `1,242 us/call`) and `h2d_wait` `27.630 ms/step` on the host timers (overlapping device work, not additive to step wall). Investigate SLRU slot-allocation/bitmap planning on the worker (`h2d_ids` `3.558 ms/step`, `127 us/call`) and earlier next-layer routing lookahead (predicting next-layer expert misses from current-layer hidden states or prefetching `layer l+1` during `layer l` down-GEMM) — all gated on `0-ULP` exact SHA and `29.39 GiB <= 30.1 GiB` VRAM.
3. **Do not re-run `k=4`/`k=5` blind expansion** without an expert-locality constraint: NC6 proved extra MTP slots that propose non-resident experts lose `14–17%` live even with cheap draft/rollback. Re-open only if draft proposals are restricted to VRAM-resident experts (proposal-only filtering leaves target verification unchanged, so emitted tokens remain `0-ULP` — still verify exact SHA) or SLRU capacity grows enough to cover the wider draft fan-out.
4. **Clean up low-value defaults or keep them documented:** `DOWN_RETILE` (`down_retile=1`) and `RAM_INTERLEAVE` (`ram_interleave=1`) showed no live win (R2 `65.78` / R6 `65.91` vs R1 `65.72`; standalone SG2 `0.983–1.009×`); consider retiring their extra code branches or leaving them opt-in while keeping `L0_H2D`, `ASYNC_H2D`, `FAST_ROUTE`, `Q8_FUSE` and `BATCHED_ARGMAX` (each independently gated). If `ram_interleave` load-time cost is revisited, measure load from a matched cold page-cache state on all arms (R0's `148.15 s` warm-OS-cache load must never be compared to cold USB RAID loads `236.95–251.24 s`).

Rollback summary on current defaults: `B70_NEMOCHONK_L0_H2D=0` (SYCL H2D queue for expert copies), `B70_NEMOCHONK_ASYNC_H2D=0` (synchronous post-route staging), `B70_NEMOCHONK_FAST_ROUTE=0` (NC1 router kernel), `B70_NEMOCHONK_Q8_FUSE=0` (separate planar projections / alpha-beta), `B70_NEMOCHONK_HC_FUSE=0`, `B70_NEMOCHONK_BATCHED_ARGMAX=0`, `B70_NEMOCHONK_DOWN_RETILE=0`, `B70_NEMOCHONK_RAM_INTERLEAVE=0` (`prewarm_ram` only), plus NC5's `B70_NEMOCHONK_Q8_FAST=0`, `B70_NEMOCHONK_MTP_SHADOW_HEAD=0` (or `=1` for Q2), `B70_NEMOCHONK_GDP_FUSE=0` and `B70_NEMOCHONK_MTP=0`. No model server left running.
