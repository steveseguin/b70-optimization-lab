# Muse Glimmer `TP1` vs `TP2` vs `TP4` Scaling & `B70_PROF=1` Exchange-Window Profile (`#593` + `#653`)

- **Wave:** `b70-593-653-641-turind8`
- **Verdict:** **`PASS`** (cold `restored=0` verified on all `48` cells, exact `128`-token greedy parity across `TP1`/`TP2`/`TP4` at all `4` prompt lengths in **both** `balanced` and `lossless`, `total_new_gpu_faults=0`)
- **Timestamp (UTC):** `2026-12-30T13:44:22Z`
- **Host:** `steve-TURIND8-2L2T` (`TP1=0000:a3:00.0`, `TP2=0000:03:00.0,0000:23:00.0`, `TP4=0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0`)
- **Pinned Binary:** `b70_engine` SHA-256 `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero C++ rebuild)
- **Model:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`, `L=52`)
- **Config:** `--ctx 16896 --kv f16 --slots 1`, `B70_HOST_CACHE_MB=0`, `128`-tok greedy decode (unprofiled) / `32`-tok (profiled)
- **Total VRAM (`loaded`):** `TP1=14.48 GiB`, `TP2=19.87 GiB`, `TP4=22.22 GiB`

## Unprofiled Scaling (`B70_PROF=0`, Cold `restored=0`)

| Mode | Prompt | `TP1` pf / dec (tok/s) | `TP2` pf / dec (tok/s, vs TP1) | `TP4` pf / dec (tok/s, vs TP1 / TP2) | 128-tok SHA-256 (`TP1==TP2==TP4`) |
|---|---|---:|---:|---:|---|
| `balanced` | `P2048` | `1858.32` / `36.81` | `2564.26` (`1.38x`) / `60.15` (`1.63x`) | `1899.66` (`1.02x`, `0.74x vs TP2`) / `87.45` (`2.38x`) | `51a73ddc50f2` (`eq=true`) |
| `balanced` | `P4096` | `1882.03` / `36.72` | `2710.54` (`1.44x`) / `59.66` (`1.62x`) | `1993.12` (`1.06x`, `0.74x vs TP2`) / `86.22` (`2.35x`) | `7e78b42de02c` (`eq=true`) |
| `balanced` | `P8192` | `1829.81` / `36.49` | `2626.37` (`1.44x`) / `57.75` (`1.58x`) | `1954.58` (`1.07x`, `0.74x vs TP2`) / `81.78` (`2.24x`) | `51a73ddc50f2` (`eq=true`) |
| `balanced` | `P16384` | `1760.68` / `36.04` | `2503.82` (`1.42x`) / `53.96` (`1.50x`) | `1895.47` (`1.08x`, `0.76x vs TP2`) / `73.68` (`2.04x`) | `51a73ddc50f2` (`eq=true`) |
| `lossless` | `P2048` | `768.24` / `35.15` | `1127.8` (`1.47x`) / `58.04` (`1.65x`) | `1125.79` (`1.47x`, `1.00x vs TP2`) / `80.05` (`2.28x`) | `51a73ddc50f2` (`eq=true`) |
| `lossless` | `P4096` | `765.54` / `34.78` | `1161.48` (`1.52x`) / `57.3` (`1.65x`) | `1157.72` (`1.51x`, `1.00x vs TP2`) / `78.28` (`2.25x`) | `7e78b42de02c` (`eq=true`) |
| `lossless` | `P8192` | `750.58` / `33.96` | `1149.15` (`1.53x`) / `55.43` (`1.63x`) | `1144.38` (`1.52x`, `1.00x vs TP2`) / `74.35` (`2.19x`) | `51a73ddc50f2` (`eq=true`) |
| `lossless` | `P16384` | `733.94` / `32.4` | `1125.67` (`1.53x`) / `52.11` (`1.61x`) | `1127.0` (`1.54x`, `1.00x vs TP2`) / `68.18` (`2.10x`) | `51a73ddc50f2` (`eq=true`) |

**Headline finding:** In `balanced` mode, **`TP4` prefill regresses to `0.74x` of `TP2`** (`1993.12` vs `2710.54 tok/s` at `P4096`) and in `lossless` mode `TP4` prefill is flat (`1157.72` vs `1161.48 tok/s`, `1.00x`), even though decode continues scaling strongly (`TP1 -> TP2 -> TP4`: `36.72 -> 59.66 -> 86.22 tok/s` balanced, `34.78 -> 57.30 -> 78.28 tok/s` lossless at `P4096`).

## `B70_PROF=1` Exchange / Sync Window & Amdahl Ceilings (`P4096`, `L=52`)

Non-compute (`allreduce` / TP exchange / sync / launch gap) is derived as `implied_total - sum(compute_ops)` where `implied_total = sum(ms_per_step) / (sum(pct) / 100)`. Overlap ceiling is `1 / max(compute_frac, non_compute_frac)`; full comm-elimination ceiling is `1 / compute_frac`.

| Config | Prompt | Phase | Compute ms (%) | Non-compute / Comm ms (%) | Window (`us/layer`) | `#593` Overlap Ceiling | Comm-Elim Ceiling |
|---|---|---|---:|---:|---:|---:|---:|
| `TP2_balanced` | `P4096` | `prefill` | `113.74` (`60.12%`) | `75.448` (`39.88%`) | `1450.93` | `1.663x` | `1.663x` |
| `TP4_balanced` | `P4096` | `prefill` | `70.693` (`27.5%`) | `186.372` (`72.5%`) | `3584.09` | `1.379x` | `3.636x` |
| `TP2_lossless` | `P4096` | `prefill` | `155.053` (`69.8%`) | `67.086` (`30.2%`) | `1290.11` | `1.433x` | `1.433x` |
| `TP4_lossless` | `P4096` | `prefill` | `130.71` (`59.16%`) | `90.233` (`40.84%`) | `1735.25` | `1.69x` | `1.69x` |
| `TP2_balanced` | `P4096` | `decode` | `15.913` (`93.7%`) | `1.07` (`6.3%`) | `20.58` | `1.067x` | `1.067x` |
| `TP4_balanced` | `P4096` | `decode` | `10.209` (`86.19%`) | `1.636` (`13.81%`) | `31.46` | `1.16x` | `1.16x` |
| `TP2_lossless` | `P4096` | `decode` | `15.876` (`90.1%`) | `1.744` (`9.9%`) | `33.55` | `1.11x` | `1.11x` |
| `TP4_lossless` | `P4096` | `decode` | `10.42` (`80.25%`) | `2.564` (`19.75%`) | `49.32` | `1.246x` | `1.246x` |

- Full `128`-token ID arrays, all `P2048..P16384` `B70_PROF=1` op breakdowns, and derived ceilings for every prompt length are in `muse-593-653-tp1-tp2-tp4-prof-turind8.json`.

## Fault Gate

- `journal_fault_count`: `0`, `stderr_fault_count`: `0`, `total_new_gpu_faults`: `0`, `dmesg_fault_delta`: `null` (`dmesg: read kernel buffer failed: Operation not permitted`)

