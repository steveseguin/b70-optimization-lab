# Issue #579 — DeepSeek-V4.1 EP6 Live Exposed Dense-Projection Trace & Row-Lend Upper Bound (TurinD8)

- **Wave:** `b70-589-579-turind8` | **Status:** `PASS` (**`>10%` dense row-lend ceiling CONFIRMED on ALL 4 configs in both prefill and decode!**)
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, EP6)
- **Engine binary SHA-256:** `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero rebuild)
- **Config:** `P4096`, `G 64`, `--ctx 8192 --kv f16 --slots 1`, `B70_HOST_CACHE_MB=0`

## 1. Unprofiled (`B70_PROF=0`) Speed, VRAM & 64-Token Greedy Parity

| Config | `pf_tps` (ms) | `dec_tps` (ms) | VRAM (GiB) | `min_free` (GiB) | Parity `A==B==C` | `sha[:12]` | Faults |
|---|---|---|---|---|---|---|---|
| `balanced_spec0` | 1042.27 (3929.9) | **34.01** (1881.7) | 158.71 | 5.022 | `True` | `870eeaa07edb` | 0 |
| `balanced_dspark5` | 2111.97 (1939.4) | **133.18** (480.6) | 167.69 | 2.135 | `True` | `870eeaa07edb` | 0 |
| `lossless_spec0` | 529.46 (7736.1) | **25.55** (2505.2) | 158.48 | 5.067 | `True` | `870eeaa07edb` | 0 |
| `lossless_dspark5` | 526.54 (7779.1) | **55.95** (1143.9) | 166.91 | 2.767 | `True` | `870eeaa07edb` | 0 |

> Note: `balanced_spec0_A_unprof` experienced cold OS page cache on prefill (`3929.9 ms`); warm passes ran in `1939–2567 ms`. Decode was unaffected (`34.01` vs `35.00 tok/s`).

## 2. `B70_PROF=1` Per-Phase Spans (`ms/step`)

| Config | Phase | Steps | `wall_ms` | `dev_ms` | `engram_ms` | `ep_coll_ms` | `exchange_ms` | `owner_ms` | `mirror_ms` |
|---|---|---|---|---|---|---|---|---|---|
| `balanced_spec0` | `prefill` | 8 | 320.690 | 320.529 | 0.004 | **173.582** | 166.550 | 4.130 | 2.449 |
| `balanced_spec0` | `decode` | 63 | 28.989 | 28.971 | 0.050 | **8.450** | 7.924 | 0.217 | 0.293 |
| `balanced_dspark5` | `prefill` | 8 | 245.552 | 245.491 | 0.004 | **120.471** | 111.918 | 3.891 | 4.238 |
| `balanced_dspark5` | `verify` | 13 | 33.773 | 33.754 | 0.144 | **12.235** | 11.554 | 0.297 | 0.364 |
| `balanced_dspark5` | `draft` | 13 | 3.581 | 3.558 | 0.000 | **0.352** | 0.331 | 0.000 | 0.000 |
| `lossless_spec0` | `prefill` | 13 | 603.006 | 602.929 | 0.002 | **179.884** | 165.350 | 6.344 | 7.913 |
| `lossless_spec0` | `decode` | 63 | 40.468 | 40.450 | 0.258 | **11.165** | 10.758 | 0.091 | 0.300 |
| `lossless_dspark5` | `prefill` | 13 | 611.686 | 611.625 | 0.002 | **182.384** | 168.281 | 5.610 | 8.223 |
| `lossless_dspark5` | `verify` | 13 | 83.544 | 83.524 | 0.001 | **22.876** | 22.216 | 0.262 | 0.378 |
| `lossless_dspark5` | `draft` | 13 | 8.667 | 8.646 | 0.000 | **0.403** | 0.381 | 0.000 | 0.000 |

## 3. `B70_DSV41_BLOCK_PROFILE=1` Exposed Dense-Projection Share & Row-Lend Ceiling

| Config | Phase | `total_s` | `qkv_proj` | `wo_ab` | `shexp` | `head` | **Dense Total** | `shexp+wo` | `mla` | `moe` | `hc_norm` | `engram` | **5/6 Zero-Comm Ceiling** | `>10%`? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `balanced_spec0` | `prefill` | 2.014 | 15.5% | 6.7% | 12.9% | 1.3% | **36.4%** | 19.6% | 10.8% | 40.7% | 6.7% | 5.4% | **30.4%** | `True` |
| `balanced_spec0` | `decode` | 2.000 | 15.7% | 18.7% | 9.2% | 3.5% | **47.0%** | 27.9% | 10.8% | 29.5% | 8.5% | 4.2% | **39.2%** | `True` |
| `balanced_dspark5` | `prefill` | 1.944 | 13.9% | 7.0% | 12.6% | 0.1% | **33.6%** | 19.6% | 11.1% | 42.3% | 7.4% | 5.6% | **28.0%** | `True` |
| `balanced_dspark5` | `decode` | 0.528 | 12.7% | 16.0% | 10.9% | 3.2% | **42.8%** | 26.9% | 12.0% | 36.6% | 5.8% | 2.9% | **35.6%** | `True` |
| `lossless_spec0` | `prefill` | 7.903 | 17.2% | 22.4% | 10.9% | 1.0% | **51.4%** | 33.3% | 18.9% | 23.5% | 2.3% | 3.9% | **42.9%** | `True` |
| `lossless_spec0` | `decode` | 2.795 | 14.9% | 17.4% | 7.3% | 3.7% | **43.2%** | 24.6% | 21.8% | 22.1% | 5.9% | 7.0% | **36.0%** | `True` |
| `lossless_dspark5` | `prefill` | 7.776 | 17.4% | 22.7% | 11.1% | 0.7% | **51.9%** | 33.8% | 19.0% | 22.9% | 2.3% | 3.9% | **43.3%** | `True` |
| `lossless_dspark5` | `decode` | 1.141 | 8.8% | 18.8% | 5.6% | 4.3% | **37.5%** | 24.4% | 27.8% | 21.2% | 3.4% | 10.0% | **31.3%** | `True` |

## Verdict & Hygiene

- **Row-lend `>10%` ceiling verdict:** **YES across all 4 configs.** Exposed dense projections (`qkv_proj + wo_ab + shexp + head`) account for **~36–47%+** of measured `block_profile` time (with `shexp + wo_ab` alone ~20–28%), placing the ideal zero-comm 6-rank `5/6` split ceiling well above `10%` (real gains must subtract peer gather/reduce overhead).
- **Exact parity & fault hygiene:** `dmesg_fault_delta: null` (restricted); `total_stderr_faults: 0`, `run_new_gpu_faults: 0`, `orphans: 0`.
