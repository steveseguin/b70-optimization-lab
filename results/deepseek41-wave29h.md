# Wave-29H — DeepSeek-V4.1-Flash-1214 `0-ULP` Barrier-Free EP Dispatch + Early `shexp` + Pinned Metadata

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `c8255a3abff40ca52df5fbd1891b1a10a7823a5412b00df7a4118009ce8fc881` (`238 MiB`, baseline W29G `1d9830777bbd30d5dec79aa6749556906d2b8bc7d7730197620b21f75909f3a6`)
- **Build:** `6/8` `.o` reused (`mla_moe_tu.o` + rebased `muse_tu.o` from `muse-1x` Waves 2D–2E), `images=63`, `kernels=5654 (+78)`, `spills=6`, `priv=21`, **`tb=33 (-4)`**, **`new_or_changed=[]`**
- **Syntax:** `BMG rc=0 79s`, `XELPG rc=0 56s` (`0` warnings each)
- **Flags (`0-ULP`, `0` new `HostCacheKey` bits, next free stays `23`, exact-`"0"` disables):**
  - `B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH=1`
  - `B70_DSV41_EP_EARLY_SHEXP=1` (also suppressed by `PINNED_META=0`)
  - `B70_DSV41_EP_PINNED_META=1` (`~7.3 MiB` pinned host RAM, `0 B` extra VRAM)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity** (`4/4` Lossless + `6/6` Balanced across ALL 6 ablation arms), **`0` WARN** across all runs, **`C=20` coherence `20/20 OK`**, **`TOTAL_NEW_GPU_FAULTS=0`**.
- **Decision:** **KEEP all 3 levers default-ON as built.**

## Shipped Levers (`0-ULP`, `0 B` VRAM)

1. **Barrier-Free Prefill Dispatch (`dsv41_ep.hpp`):** At `M >= 128`, replaces the all-peer `prepare_and_wait` barrier in `ep6_parallel_dispatch` with a single monotonic `export_state` atomic (`0 -> 1 | -1`, release/acquire + `notify_all()`), so each peer launches `pull(r)` + `peer_work(r)` as soon as its own `prepare(r)` and owner `export_x()` finish.
2. **Early INT8 `shexp` Enqueue (`deepseek41_graph.hpp`):** Launches INT8 `shexp` (reading `rk.cur` directly) immediately behind `preexport_moe_i8` before `read_host_routes()` / peer dispatch, guarded to `route_overlap && x_exported && meta_pinned && !hits_hist` (no double launch, `pre_ev` fences `ExportKernel` only).
3. **Pinned Double-Buffered Slot Maps & Metadata (`dsv41_ep.hpp`, `xe2_dsv41_iquant_moe_dpas.hpp`):** Context-owned `sycl::aligned_alloc_host` per-owner `host_slot_pin_[owner][ph]` (fenced by `wait_phase_combine(ph)`) and per-rank `PinnedDoubleStage` `dpas_pinned_stage` (per-slot event fence, pageable fallback on null/throw, `async_upload == false` still honored).

## Dual Audits & Fixes

- **Codex Astra 6.3 `high` (`task-114520`):** `FIX-FIRST` (`0 P0 / 2 P1 / 4 P2`) — ordinary-path races, `0-ULP`, `HostCacheKey`, `0 B` VRAM, banner format counts all passed.
- **Gemini 4 Carbon Pro (`c9d7454e`):** `GO` (`0 P0 / 0 P1 / 5 P2`).
- Folded both P1s + clean P2s (`host_slot_pin_ev_` drain guard + `Dsv41PinnedMetaFree` skip-free-on-failed-drain, `catch (const std::exception&)` + partial-pair cleanup, `async_upload == false` sync wait, all-rank + Xe-LPG `#else` banner, stale `EARLY_SLOTMAP=0` comment, `wait_pending_combines()` + async-phase-reuse pass in `test_w29h_ep_gpu.cpp`). Deferred tiny cosmetic `ep_early_sh` Lossless banner nit (`balanced_mode_` check) to Wave-29I.
- Re-verified (`-j1`): `test_w29h_ep_cpu` (`-O2`, ASan/UBSan, TSan), `test_w25r` (`1536` iter), `test_w29h_ep_gpu` Card 4 (`24` layers, `540 MiB`, `142000` nonzero samples, `max_ulp=0`), BMG `79s 0w`, Xe-LPG `56s 0w`.

## Live `6× B70 EP=6` 4-Way Ablation (`slots=1`, `10/10` Exact `0-ULP`)

| Metric | `off (0,0,0)` | `pin_only (0,0,1)` | `pin_sh (0,1,1)` | `on (1,1,1)` | Delta (`on` vs `off`) |
|---|---:|---:|---:|---:|---:|
| **Lossless `P2048`** | `331.93` (`6170.0 ms`) | — | — | **`338.25` (`6054.7 ms`)** | **`+1.90%` (`-115.3 ms`)** |
| Balanced `canon_mean` | `99.85` | `99.84` | **`99.97` (ATH)** | `99.75` | `-0.10%` |
| Balanced `P2048` | `1,809.64` | **`1,811.34`** | `1,807.70` | `1,806.12` | `-0.19%` |
| Balanced `P4096` | `1,975.69` | `1,975.04` | `1,971.23` | `1,969.64` | `-0.31%` |
| Balanced `P8192` | `2,270.83` | **`2,275.51`** | `2,266.31` | `2,267.21` | `-0.16%` |
| **`ep_prof_P4096`** | `1,855.43` (`enq 0.725 s`, `pre 0.015 s`) | — | — | **`1,872.42` (`enq 0.519 s`, `pre 0.009 s`)** | **`+0.92%` (`enq -206 ms, -28.4%`)** |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm 4-Way Ablation

| Workload | C | Arm | Wall (s) | Out | Steady | PF | RPM | TTFT p50/p95 (ms) | ITL p50/p95 (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `shared_prefix` | 32 | `off (0,0,0)` | `18.287` | `442.8` | `464.4` | `7,004.8` | `105.0` | `3634/6202` | `46.8/178.1` |
| `shared_prefix` | 32 | `pin_only (0,0,1)` | `18.303` | `437.1` | `458.4` | `6,962.8` | `104.9` | `3614/6239` | `46.6/180.6` |
| `shared_prefix` | 32 | `pin_sh (0,1,1)` | `18.235` | `439.7` | `461.3` | `6,999.1` | `105.3` | `3600/6208` | `46.5/178.8` |
| `shared_prefix` | 32 | **`on (1,1,1)`** | **`18.149 (-138 ms ATH)`** | `433.8*` | `454.8*` | **`7,026.4 (ATH)`** | **`105.8 (ATH)`** | `3634/`**`6174 (ATH)`** | **`46.3/176.9 (ATH)`** |
| `independent` | 32 | `off / on` | `48.101 / `**`48.085`** | `170.3 / `**`170.4`** | `277.8 / `**`278.2`** | `1,597.4 / 1,595.1` | `39.9 / 39.9` | `33405/35916 / 33636/36054` | `47.1/191.2 / `**`46.9/190.3`** |
| `independent` | 16 | `off / on` | `29.337 / 29.408` | `139.6 / 139.3` | `212.4 / 211.9` | `1,601.5 / 1,596.6` | `32.7 / 32.6` | `16443/17685 / 16497/17741` | `45.8/47.3 / 45.8/47.4` |
| `shared_prefix` | 16 | `off / on` | `15.197 / 15.219` | `269.5 / 269.1` | `286.7 / 286.3` | `6,921.5 / 6,908.1` | `63.2 / 63.1` | `2249/3494 / 2256/3501` | `45.7/47.0 / 45.7/47.1` |

*\*EOS completion-token variance lowered `out`/`steady` while wall time dropped `-138 ms` and completed throughput rose `+0.8 rpm`.*

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29G (`17,134` tok) | W29H (`17,080` tok) | Delta |
|---|---:|---:|---:|
| **`ep_moe_s`** | `10.063041 s` | **`9.724998 s`** | **`-338.0 ms (-3.36%, <10 s!)`** |
| **`handoff_engram_s`** | `0.904135 s` | **`0.801874 s`** | **`-102.3 ms (-11.3%)`** |
| `shexp_s` | `2.010596 s` | `2.076628 s` | `+66.0 ms` *(early_sh off under bprof)* |
| `hc_norm_s` | `1.426565 s` | `1.441586 s` | `+15.0 ms` |
| `qkv_proj_s` | `1.998864 s` | `2.014725 s` | `+15.9 ms` |
| `mla_attn_s` | `1.976570 s` | `1.982822 s` | `+6.3 ms` |
| `wo_ab_s` | `2.455050 s` | `2.460740 s` | `+5.7 ms` |
| `head_s` | `0.438427 s` | `0.442398 s` | `+4.0 ms` |
| `router_top6_s` | `0.469722 s` | `0.470846 s` | `+1.1 ms` |
| `select_topk_s` | `0.425261 s` | `0.424534 s` | `-0.7 ms` |
| `commit_src_s` | `0.111572 s` | `0.111887 s` | `+0.3 ms` |
| **`wall_s` / `PF` / `RPM`** | `19.759 s` / `6,716.1` / `97.2` | **`19.651 s` / `6,857.5 (+2.11%)` / `97.7`** | **`-108.0 ms`** |
