# Wave-29E — DeepSeek-V4.1-Flash-1214 Single-FP16 `P` MLA + `0-ULP` Fused Router/Top-6

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `86dd1c9992f00038113ef5f5a1b43a5479d57088d380a2dd21136a95ad51294b` (`233 MiB`, baseline W29D `7a6db87695b6272d1954584192b73e10779ceb1e779fc9baf2479bef1e28b424`)
- **Build:** `6/8` `.o` reused (`mla_moe_tu.o` + `muse_tu.o` compiled), `images=62`, `kernels=5496 (+4)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 79s`, `XELPG rc=0 56s` (`0` warnings each)
- **Flags:** `B70_DSV41_MLA_SINGLE_P=1` (`HostCacheKey` bit `20`, Balanced/Speed-only, exact-`"0"` disables), `B70_DSV41_ROUTER_TOPK_FUSE=1` (`0-ULP`, `0` new `HostCacheKey` bits, gated by `use_f32_fast() && route_topk_fast_`, exact-`"0"` disables)
- **VRAM Delta:** `64 B` (`256 B`-rounded `Rank::router_done` counter per card; `165.98 GiB` single-slot Lossless / `166.21 GiB` single-slot Balanced / `27.544 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** **`4/4` Lossless `0-ULP` (`mla_single_p=0 router_topk_fuse=0` in Lossless)**, **`6/6` Balanced repeat-off, repeat-on, AND same off/on**, `0` WARN, `C=20` coherence **`20/20 OK`**, **`TOTAL_NEW_GPU_FAULTS=0`**.

## Levers

1. **`B70_DSV41_MLA_SINGLE_P=1` (`deepseek41_mla_int8_fast.hpp`):** Templates `RaggedH64Kernel<bool SPLIT_P>` and `WideDirectH64Kernel<bool FUSE_RING, bool SPLIT_P>` to drop `p_lo` (keeping FP16-pair `Q` and full FP16 `K`/`V`), removing a quarter of `P*V` DPAS and half of `P` SLM traffic (`relL2 ~2.35e-4`, `wo_a` INT8 `max_d=1`, `sc_rel<=3.92e-5`).
2. **`B70_DSV41_ROUTER_TOPK_FUSE=1` (`deepseek41_f32_fast.hpp`):** Fuses `try_router` + `try_route_topk_fast` into a single `RouterTopkKernel<C>` launch (`M=13..32`) using 16 zeroed `uint32_t` completion counters (`Rank::router_done`, rezeroed in `finish_reset()`). Uses **L1-bypassing producer stores** (`L1=uncached, L2=write_back`, matching `xe2_hc_dpas_m8.hpp:140-151`) with GPU-scope `fence_flush_op::none` and **one unconditional work-group `es::barrier()`** (`x, b` scoped inside `if (m < router.M)`; `all_exact_finish` loads only the 6 winning `xs[k]` floats via `fresh`).

## Dual Audits & Card-4 Verification

- **Carbon Pro `939bdda7` (v1):** `FIX-FIRST` (`0/3/5`) — producer fence, divergent barriers, `test_wide` 8-group/scale/guard checks.
- **Codex Astra 6.3 `xhigh` cumulative sweep W29C–29E (`task-113798`, `435s`):** `FIX-FIRST` (`W29E: 0/1/5`, `W29C-29D: 0/0/1` — **zero runtime bugs in W29C–29D**). Caught divergent barriers, `lsc_prefetch` pointer-arithmetic UB, `finish_reset()` counter reset, `test_w29e_dsv41_mla_single_p_gpu.cpp` `kv[9]` sliding-window poisoning + `test_wide` 1/8th check, router stress test overwrites, and inherited W29D `test_w29d_dsv41_team_pipe_gpu.cpp` row-65 write-write race. All fixed.
- **Carbon Pro `72c8c589` (v2 delta):** **prod `GO`**, `0/0/2` test-only (both test P2s folded: `ring` `0x5a` guards + finite-bias `mixed-block-finite` + `0x5a` rep re-poisoning).
- **Root-cause perf catch (`rt_gpu_v2` → `rt_gpu_v3`):** `fence_flush_op::evict` + consumer `invalidate` + hoisted `x, b` regressed `rt_abba` from `1.088×` to `0.836–0.915×`. Switching to `BypassL1` (`L1=uncached, L2=write_back`) + `fence_flush_op::none` + narrowed barrier restored **`1.031–1.113×`** with `0` spills (**Carbon Pro `5ecad860`: `GO`**).
- **Card-4 Gates (`TOTAL_NEW_GPU_FAULTS=0`):**
  - `rt_gpu_v3`: `OK router + top 6: 609 cases, 0 failed` (`3` images, `30` kernels, `spills=0 priv=0 tb=0`); cold ABBA (`waited / packet / chained`): `M=13` `1.045/1.039/1.113×`, `M=17` `1.038/1.033/1.098×`, `M=20` `1.049/1.037/1.051×`, `M=24` `1.056/1.043/1.035×`, `M=28` `1.082/1.068/1.092×`, `M=32` `1.031/1.046/1.032×`.
  - `sp_gpu_v2`: `OK mla single_p: 40 cases, 0 failed` (`6` images, `314` kernels, `spills=0 priv=0 tb=0`); cold ABBA (`pos=4096`): `M=32 137.5→128.8 µs (1.067×)`, `M=64 198.1→185.2 (1.070×)`, `M=128 369.5→343.5 (1.076×)`, `M=256 720.3→668.0 (1.078×)`.
  - `tp_gpu_v2`: `OK team pipe: 194 cases, 0 failed`.

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W29E=0 | W29E=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | **`4/4` exact** | `0-ULP` (`mla_single_p=0 router_topk_fuse=0`, `VRAM=165.98 GiB`) |
| Balanced parity (repeat-off / repeat-on / off-vs-on) | — | **`6/6` exact** | `VRAM=166.21 GiB` |
| `canon_mean` (Balanced ABBA) | `99.95` | `99.89` | `-0.06%` |
| `P2048` (Balanced ABBA) | `1,768.53` | **`1,785.06`** | **`+0.93%`** (`-10.73 ms`, ATH) |
| `P4096` (Balanced ABBA) | `1,926.70` | **`1,945.11`** | **`+0.96%`** (`-20.12 ms`, peak **`1,945.66` ATH**) |
| `P8192` (Balanced ABBA) | `2,221.53` | **`2,240.57`** | **`+0.86%`** (`-31.31 ms`, peak **`2,243.19` ATH**) |
| `ep_prof_P4096` (`router_d2h`) | `1,809.21` (`1.311 s`) | **`1,827.15`** (**`1.291 s`**) | **`+0.99%` (`-20 ms`)** |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w29e_s32_off` vs `w29e_s32_on`)

| Workload | C | Off / On Wall (s) | Off / On Out | Off / On Steady | Off / On PF | Off / On RPM | Off / On ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `29.726 / `**`29.566`** | `137.8 / `**`138.5 (+0.51% ATH)** | `213.9 / 210.9` | `1,570.1 / `**`1,584.0 (+0.89% ATH)** | `32.3 / `**`32.5 (ATH)** | `45.9/47.5 / 45.9/47.6` |
| `independent` | 32 | `48.964 / `**`48.511`** | `167.3 / `**`168.9 (+0.96% ATH)** | `273.3 / `**`278.4 (+1.87% ATH)** | `1,565.1 / `**`1,581.9 (+1.07% ATH)** | `39.2 / `**`39.6 (ATH)** | `47.6/194.3 / `**`47.4/194.9`** |
| `shared_prefix` | 16 | `15.298 / `**`15.171`** | `267.7 / `**`270.0 (+0.86% ATH)** | `285.1 / `**`287.4 (ATH)** | `6,739.3 / `**`6,942.1 (+3.01% ATH)** | `62.8 / `**`63.3 (ATH)** | `45.7/47.1 / `**`45.6/46.9 (ATH)** |
| `shared_prefix` | 32 | `18.552 / `**`18.417`** | `430.3 / `**`435.3 (+1.16% ATH)** | `451.4 / `**`456.2 (+1.06% ATH)** | `6,830.1 / `**`6,894.7 (+0.95% ATH)** | `103.5 / `**`104.2 (ATH)** | `47.1/182.4 / `**`46.9/179.5 (ATH)** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29D (`17,117` tok) | W29E (`17,113` tok) | Delta |
|---|---:|---:|---:|
| **`mla_attn_s`** | `2.216716 s` | **`2.090780 s`** | **`-125.9 ms (-5.68%)`** |
| **`router_top6_s`** | `0.483202 s` | **`0.469727 s`** | **`-13.5 ms (-2.79%)`** |
| `handoff_engram_s` | `0.926767 s` | **`0.896472 s`** | `-30.3 ms` |
| `wo_ab_s` | `2.456320 s` | `2.454814 s` | `-1.5 ms` |
| `hc_norm_s` | `1.425420 s` | `1.426910 s` | `+1.5 ms` |
| `qkv_proj_s` | `1.999526 s` | `2.002198 s` | `+2.7 ms` |
| `shexp_s` | `2.032263 s` | `2.039575 s` | `+7.3 ms` |
| `ep_moe_s` | `10.133403 s` | `10.163989 s` | `+30.6 ms` |
| `head_s` | `0.449654 s` | `0.446179 s` | `-3.5 ms` |
| `select_topk_s` | `0.425216 s` | `0.425172 s` | `-0.04 ms` |
| `commit_src_s` | `0.111468 s` | `0.111459 s` | `-0.01 ms` |
| **`wall_s` / `Out` / `Steady`** | `20.0542 s` / `403.16` / `421.70` | **`19.8993 s` / `406.10` / `424.36`** | **`-154.9 ms`** |
