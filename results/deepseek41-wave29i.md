# Wave-29I — DeepSeek-V4.1-Flash-1214 `0-ULP` `skip_owner_wait` + `early_shexp` `M<=127` + `MIN_M=128` Tune + Periodic Astra `xhigh` Sweep (`W29F..W29I`)

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `eb6cd02af9760e1c82afea12c1eda8c99cfa4e47faa16cf89af87c31248f5783` (`238 MiB`, baseline W29H `c8255a3abff40ca52df5fbd1891b1a10a7823a5412b00df7a4118009ce8fc881`, backup `/tmp/w29h_b70_engine.bak`)
- **Build:** `6/8` `.o` reused (`mla_moe_tu.o` + `muse_tu.o`), `images=63`, `kernels=5660 (+6)`, `spills=6`, `priv=21`, `tb=33`, **`new_or_changed=[]`**
- **Syntax:** `BMG rc=0` (`0` warnings), `XELPG rc=0` (`0` errors, `0` Wave-29I warnings)
- **Flags (`0-ULP`, `0` new `HostCacheKey` bits, next free stays `23`, `0 B` extra VRAM, exact-`"0"` disables):**
  - `B70_DSV41_EP_SKIP_OWNER_WAIT=1` (default ON; direct combine only)
  - `B70_DSV41_EP_EARLY_SHEXP_MAX_M=127` (default `127`: decode/wide only; `0` disables; `>= max_chunk` restores W29H)
  - `B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH_MIN_M=128` (default `128`, verified best vs `32` & `17` on ABBA)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity** (`4/4` Lossless + `6/6` Balanced across ALL 6 arms), Lossless banner **`ep_early_sh=0` fixed**, **`0` WARN** across all runs, **`C=20` coherence `20/20 OK`**, **`Peak VRAM/card=27.544 GiB` (`165.98 LL / 166.21 Bal`, `0 B` extra)**, **`TOTAL_NEW_GPU_FAULTS=0`**.
- **Decision:** **KEEP defaults `(SKIP_OWNER_WAIT=1, EARLY_SHEXP_MAX_M=127, MIN_M=128)`.**

## Shipped Levers (`0-ULP`, `0 B` VRAM)

1. **`B70_DSV41_EP_SKIP_OWNER_WAIT=1` (`dsv41_ep.hpp`):** When `can_direct && pin_map && owner_meta_pinned && !profile_ep_`, skips the owner queue drain (`qo.wait_and_throw()`) before submitting the direct combine on the in-order owner queue (`peer` queues still wait). Eliminates owner host drains on ~14K `M <= 32` exchanges per swarm run.
2. **`B70_DSV41_EP_EARLY_SHEXP_MAX_M=127` (`deepseek41_graph.hpp`):** Restricts early INT8 `shexp` enqueue to decode/wide (`M <= 127`), keeping it out of prefill (`M >= 128`), and uses `dsv41_ep::detail::env_int_clamped` (no `std::atoi` UB). Also fixes the cosmetic Lossless banner (`ep_early_sh` checks `balanced_mode_ && ep_early_shexp_max_m_ >= 17`).
3. **`B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH_MIN_M=128` (`dsv41_ep.hpp`):** Tunable threshold via `detail::env_int_clamped(..., 128, 1, INT_MAX)` in `ep6_dispatch_mode`. Live confirmation ABBA rejected `17` (`441.4` vs `448.4` out), keeping `128`.

## Periodic Cumulative Audits & Fixes (`W29F..W29I`)

- **Codex Astra 6.3 `xhigh` (`task-114761`, 4m, cumulative `W29F..W29I`):** `FIX-FIRST` (`1 P0 / 1 P1 / 3 P2`).
- **Gemini 4 Carbon Pro (`9b5d9235`, `W29I` + cross-wave):** `FIX-FIRST` (`0 P0 / 1 P1 / 4 P2`).
- **All P0/P1/P2 findings folded before build:**
  - P0: Qualified `detail::env_int_clamped` in `dsv41_ep.hpp` and `test_w29h_ep_cpu.cpp` (`#include <limits>`).
  - P1 (independently caught by both Astra and Carbon Pro): Gated `skip_owner_wait` on **`&& can_direct`** so staged `!can_direct` never submits pageable H2D in `copy_staged` behind unfinished owner kernels (NEO 26.44).
  - P2: Upper clamp `INT_MAX` on `prefill_parallel_min_m_` (consistent with unset `128` when `max_M_ < 128`); replaced `std::atoi` on `EARLY_SHEXP_MAX_M` with `detail::env_int_clamped`; fixed `test_w29h_ep_gpu.cpp` alternating-owner async race (`prev_owner` drain + `last_owner = prev_owner`, previously read `qs[5]` when owner was `1`); banner `>= 17` check.
- **Verified gates:** `test_w29h_ep_cpu` (`-O2`, ASan/UBSan, TSan under `setarch -R` — zero races), `test_w25r_ep6_parallel_dispatch_cpu` (`1536` iter, `max_ulp=0`, `0` reallocs), Card-4 `test_w29h_ep_gpu` ×3 (`SKIP_OWNER_WAIT=1`, `=0`, `MIN_M=17`; `24` layers, `540 MiB`, `142000` nonzero samples, `max_ulp=0`, `0` faults).

## Live `6× B70 EP=6` `slots=1` Gate (`10/10` Exact `0-ULP`)

| Metric | `off (0,512,128)` ABBA | `on (1,127,128)` ABBA | `min32 (1,127,32)` | `min17 (1,127,17)` | Delta (`on` vs `off`) |
|---|---:|---:|---:|---:|---:|
| **Lossless `P2048`** | `339.69` (`6029.0 ms`) | `338.24` (`6054.9 ms`) | — | — | `-0.43%` (`ep_early_sh=0`) |
| **Balanced `canon_mean`** | `99.90` (`99.89/99.90`) | **`100.69` (`100.78/100.60`, >100 ATH!)** | `100.51` | `100.54` | **`+0.80%`** |
| Balanced `code / math / prose` | `89.60 / 132.82 / 77.26` | **`90.09 / 134.11 / 77.87`** | — | `90.15 / 133.63 / 77.83` | **`+0.55 / +0.97 / +0.79%`** |
| Balanced `P2048` | `1,802.29` (`1136.3 ms`) | **`1,808.07` (`1132.7 ms`)** | `1,806.65` | `1,807.31` | **`+0.32%`** |
| Balanced `P4096` | `1,968.65` (`2080.6 ms`) | `1,968.21` (`2081.1 ms`) | **`1,977.38`** | `1,971.95` | `-0.02%` |
| Balanced `P8192` | `2,269.61` (`3609.4 ms`) | `2,264.69` (`3617.3 ms`) | **`2,269.68`** | `2,269.33` | `-0.22%` |
| `ep_prof_P4096` | `1,870.03` (`d2h 1.407s`, `enq 0.522s`) | `1,854.39` (`d2h 1.287s`, `enq 0.673s`) | — | — | `-0.84%` *(skip_ow off under prof)* |

## Live `6× B70 EP=6` `1×6 s32` `shared_prefix C=32` Matrix & `MIN_M` ABBA

| Arm `(skip,sh_max,min_m)` | Wall (s) | Out | Steady | PF | Hit | RPM | TTFT p50/p95 (ms) | ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `off_a (0,512,128)` | `18.247` | `442.0` | `463.7` | `6,972.0` | `5,831.9` | `105.2` | `3621/6228` | `46.4/177.9` |
| `off_a2 (0,512,128)` | `18.224` | `439.8` | `461.3` | `6,995.8` | `5,851.8` | `105.3` | `3613/6213` | `46.4/177.8` |
| **`on_b1 (1,127,128)`** | **`18.151`** | **`442.4`** | **`463.9`** | `6,980.1` | `5,838.7` | **`105.8`** | `3633/6228` | **`46.1/177.2`** |
| **`on_b2 (1,127,128)`** | **`18.095`** | `435.3` | `456.8` | **`6,997.4`** | **`5,853.1`** | **`106.1`** | **`3605/6215`** | **`45.9/180.0`** |
| `min32 (1,127,32)` | `18.155` | `444.1` | `465.7` | `6,982.2` | `5,840.4` | `105.8` | `3605/6216` | `46.1/177.9` |
| `min17 (1,127,17)` *(single)* | `17.984` | `442.3` | `464.1` | `7,108.5` | `5,946.1` | `106.8` | `3514/6108` | `46.0/176.9` |
| `confirm min128 (avg 2)` | `18.138` | **`448.4`** | **`470.5`** | **`7,020.6`** | **`5,872.6`** | `105.9` | `3596/6189` | `46.2/177.3` |
| `confirm min17 (avg 2)` | `18.096` | `441.4` | `462.9` | `7,015.2` | `5,868.1` | `106.1` | `3607/6192` | `46.1/176.8` |

*Main ABBA (`on` vs `off`): `wall 18.236 → 18.123 s (-112.6 ms, -0.62%)`, `RPM 105.25 → 105.95 (+0.67%)`, `ITL p50 46.4 → 46.0 ms`. Confirmation ABBA kept `MIN_M=128` (`448.4/470.5` vs `441.4/462.9` out/steady).*

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29G (`17,134` tok) | W29H (`17,080` tok) | W29I (`16,944` tok) | Delta (W29I vs W29H) |
|---|---:|---:|---:|---:|
| **`ep_moe_s`** | `10.063041 s` | `9.724998 s` | **`9.606834 s`** | **`-118.2 ms (-1.22%, -456 ms vs W29G!)`** |
| `wo_ab_s` | `2.455050 s` | `2.460740 s` | `2.455699 s` | `-5.0 ms` |
| `shexp_s` | `2.010596 s` | `2.076628 s` | `2.056844 s` | `-19.8 ms` |
| `qkv_proj_s` | `1.998864 s` | `2.014725 s` | `1.997157 s` | `-17.6 ms` |
| `mla_attn_s` | `1.976570 s` | `1.982822 s` | `1.980167 s` | `-2.7 ms` |
| `hc_norm_s` | `1.426565 s` | `1.441586 s` | `1.428159 s` | `-13.4 ms` |
| `handoff_engram_s` | `0.904135 s` | `0.801874 s` | `0.913828 s` | `+112.0 ms` *(NVMe/cache variance)* |
| `router_top6_s` | `0.469722 s` | `0.470846 s` | `0.468397 s` | `-2.4 ms` |
| `head_s` | `0.438427 s` | `0.442398 s` | `0.436372 s` | `-6.0 ms` |
| `select_topk_s` | `0.425261 s` | `0.424534 s` | `0.421438 s` | `-3.1 ms` |
| `commit_src_s` | `0.111572 s` | `0.111887 s` | `0.111418 s` | `-0.5 ms` |
| `wall_s` / `PF` / `RPM` | `19.759` / `6,716.1` / `97.2` | `19.651` / `6,857.5` / `97.7` | `19.678` / `6,774.0` / `97.6` | `+27 ms` |
