# Wave-28Y — DeepSeek-V4.1-Flash-1214 `0-ULP` `<=16`-Slot Merge `256→1,024` Lanes + Multi-Domain `B70_DSV41_EP_PLACE_AUTO` (Bit `17`)

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `f24f06ef2ac9162e431074bc443796d2283092abd4ab584e00b745d777c32f4f` (`226 MiB`, baseline W28X `c40351cae908`)
- **Build:** 2-TU (`mla_moe_tu.o` + host-only `b70_engine_main.o`, `6/8` reused), `images=62`, `kernels=5310 (+0)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 77s`, `XELPG rc=0 57s`, `MAIN rc=0 4s` (`0` warnings each)
- **Flags:** `B70_DSV41_TOPK_MERGE_WIDE=1` (`0-ULP`), `B70_DSV41_EP_PLACE_AUTO=1` (Balanced/Speed only, `HostCacheKey` bit `17`, precedence `EP_PLACE=0 > EP_PLACE_FILE > EP_PLACE_AUTO > identity`).
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot Lossless / `27.543 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** Lossless `4/4` exact `0-ULP`; **runtime `Balanced (per-block) → O mode 0 (Lossless)` `4/4` exact `0-ULP` vs fresh identity Lossless**; Balanced `6/6` repeat-on deterministic; `0` WARN; `C=20` coherence `20/20 OK`; `TOTAL_NEW_GPU_FAULTS=0`.

## Out-of-Sample Multi-Domain LPT Skew (`dsv41_ep_default_place.hpp`, `40 × 384`, `15,310/15,360` moved)

Fit strictly on equal-weighted `canon (code/math/prose) + P4096 + s32 shared_prefix C=32`:

| Held-Out Unseen Domain | Calls | Default Skew | W28Y LPT Skew | Reduction |
|---|---:|---:|---:|---:|
| `single` (C++/proof/SQL/P8K) | `4,080` | `1.5966×` | **`1.4018×`** | **`-12.20%`** |
| `single P8K` (`M>=256`) | `640` | `1.5781×` | **`1.3731×`** | **`-12.99%`** |
| `single decode` (`M<=16`) | `3,320` | `1.9383×` | **`1.9216×`** | `-0.86%` |
| `s32_indep C=32` | `18,560` | `1.4926×` | **`1.3688×`** | **`-8.29%`** |
| `s32_indep` (`M=17..32`) | `10,200` | `1.4767×` | **`1.3303×`** | **`-9.91%`** |
| `s32_indep` (`M>=256`) | `4,520` | `1.4935×` | **`1.3720×`** | **`-8.13%`** |

## Audits & Fixes Folded

- **Carbon Pro `6e9cb190`:** `GO` (`0/0/6 P2`).
- **Codex Astra 6.3 `high` (`task-112557`):** `FIX-FIRST` (`0/1/5 P2`, all `40/40` permutations verified). Folded: pre-dry-run reject of incompatible `B70_DSV41_EP_PLACE_FILE` (closes pre-existing 7–8 card `global_of[r]` OOB P1), checked `std::strtol`, final `mode=per-block|identity` log, explicit `<cstdlib>/<optional>/<string_view>` in `mla_moe_tu.cpp`, `SKIPPED` guard + `rounds > 0` check in `test_w28y_dsv41_topk_merge_wide_gpu.cpp`.

## Card-4 Microbenchmark (Opus 5.6, `/tmp/w28y_opus_report.md`)

- `<=16`-slot Merge (`2,109/2,109 memcmp`): `slots=1 M=1` `92.7→48.0 µs (1.93× @1550)` / `172.7→83.1 µs (2.08× @4096)`; `16` slots `108.9→65.0 µs (1.67× @1550)` / `209.1→120.1 µs (1.74× @4096)`.
- CPU test `test_dsv41_w28y_ep_default_place_cpu`: `209 checks, 0 failures`.

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W28Y=0 | W28Y=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | `4/4` exact | `0-ULP` |
| Runtime `Balanced → O mode 0 (Lossless)` parity | — | `4/4` exact | `0-ULP` |
| `P2048` (Balanced) | `1,735.26` | **`1,761.80`** | **`+1.53%` (ATH)** |
| `P4096` (Balanced) | `1,872.30` | **`1,906.47`** | **`+1.83%` (ATH, broke `1,906+`)** |
| `P8192` (Balanced) | `2,170.62` | **`2,204.02`** | **`+1.54%` (ATH, broke `2,204+`)** |
| `canon_mean` (Balanced, drift from placement) | `96.49` | `92.07` | `-4.58%` |
| `ep_prof_P4096` (Balanced) | `1,773.01` | `1,775.56` | `+0.14%` |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w28y_off` vs `w28y_on`)

| Workload | C | Off Toks / Wall (s) | On Toks / Wall (s) | Off / On Out | Off / On PF | Off / On RPM | Off / On ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `4096 / 30.228` | **`4096 / 30.058`** | `135.5 / `**`136.3`** | `1561.2 / `**`1562.6`** | `31.8 / `**`31.9`** | `47.5 / `**`46.9`** |
| `independent` | 32 | `8192 / 50.171` | **`8192 / 49.748`** | `163.3 / `**`164.7`** | `1544.6 / `**`1560.4`** | `38.3 / `**`38.6`** | `50.5 / `**`50.3`** |
| `shared_prefix` | 16 | `4096 / 15.767` | **`4096 / 15.611`** | `259.8 / `**`262.4`** | `6607.8 / `**`6670.2`** | `60.9 / `**`61.5`** | `47.3 / `**`46.8`** |
| `shared_prefix` | 32 | `8088 / 19.487` | **`7689 / 19.148`** | `415.1 / 401.6`* | `6622.9 / `**`6715.2`** | `98.5 / `**`100.3 (ATH)** | `50.3 / `**`49.4 (-0.9)** |

*\*`w28y_on` completed `-399` fewer tokens (`-4.9%`); `wall_s` dropped `-339 ms`, `rpm` broke **`100.3`**, `PF` hit **`6,715.2`**, and `ITL p50` broke **`<50 ms` (`49.4 ms`)**.*

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W28X (`17,074` tok) | W28Y (`16,986` tok) | Delta |
|---|---:|---:|---:|
| **`ep_moe_s`** | `10.348707 s` | **`10.257748 s`** | **`-91.0 ms`** |
| `handoff_engram_s` | `0.926521 s` | **`0.813846 s`** | `-112.7 ms` |
| **`select_topk_s`** | `0.591180 s` | **`0.576957 s`** | **`-14.2 ms`** |
| `PF / RPM / ITL p50` | `6419.0 / 91.7 / 55.0 ms` | **`6564.5 / 92.8 / 54.7 ms`** | `+2.27% PF` / `+1.1 rpm` / `-0.3 ms` |
