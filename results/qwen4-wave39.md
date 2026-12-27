# Wave-39 — Qwen4-35B-A3B (`qwen4_tu.o` 1-TU Harvest)

- **Timestamp:** `2026-12-27T00:52:57Z`
- **Rotation stamp:** `models: opus=W39 kimi=W39 astra=W39 carbon=W39`
- **Overall gate:** `ok=True` | `TOTAL_NEW_GPU_FAULTS=0` | `elapsed=594.1s`
- **Baseline binary:** `/tmp/v26_b70_engine.bak` (`arcane-v2.6-universal`)
- **New binary:** `/home/steve/b70-optimization-lab/arcane/build/b70_engine`

> **Mode honesty:** All Balanced rows use `--mode balanced --kv q8_0` (**lossy KV**; A2/A3 intentionally trade serial single-row bit-exactness for grouped/XMX speed). All Lossless rows use `--mode lossless --kv f16` (**bit-exact `0-ULP`**).

## Changes (1 TU: `qwen4_tu.o` only)

- **A1 (`B70_QWEN4_KQ_Q6_INT8_PREFILL=1`):** `KqDown<14>` (`Q6_K` down INT8 prefill) covering 24/40 trunk layers of `UD-Q4_K_XL` (`Q4_K`/`Q5_K` gate+up, `Q6_K` down) that previously fell back to FP16.
- **A2 (`B70_QWEN4_WIDE_VERIFY_XB_MOE=1`):** `XeBit4` wide-verify grouped MoE (`MT=1`, `M=16..64`, `top_k=6/8`, Balanced/Speed only, `tp=1`, `q.is_in_order()`) replacing ungrouped `M=1` ESIMD MoE.
- **A3 (`B70_QWEN4_WIDE_VERIFY_HEAD_Q8P=1`):** 1-pass FP16 XMX `HeadQ8P<MT>` (`248,320 × 2,048` `GGML_Q8_0_P` `lm_head`, per-tile `surface_height=15`) replacing FP32 `WideQ8PK` on multi-slot verify.

## `.ze_info` Audit (vs `/tmp/v26_zeinfo.json`)

- `images=64` | `kernels=5969` | `spills=6` | `private_kernels=21` | `thread_buffer_kernels=33` | `new_or_changed=[]`

## Stage 1 — `UD-Q4_K_XL` Card-0 Prefill ABBA (`--mode balanced --kv q8_0`, lossy KV)

- `ok=True` | `new_gpu_faults=0`

| Prompt | Old ms | New ms | Old tok/s | New tok/s | Ratio | Delta | Rollback (`Q6=0`) tok/s | Next-tok match | Gen match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2048` | 177.1 | 163.5 | 11574.4 | 12526.7 | 1.0823× | +8.23% | 11909.1 | 1.000 | 1.000 |
| `P4096` | 358.9 | 340.4 | 11413.5 | 12034.7 | 1.0544× | +5.44% | 11373.0 | 1.000 | 1.000 |
| `P8192` | 747.5 | 708.5 | 10958.7 | 11562.1 | 1.0551× | +5.51% | 10945.1 | 1.000 | 1.000 |

## Stage 3 — `XeBit4` Card-0 `c=8` + DBlaze-FT DFlash-2 ABBA (`--mode balanced --kv q8_0`, lossy KV)

- `ok=True` | `new_gpu_faults=0`
- **Aggregate decode:** `739.05` → **`1026.53 tok/s`** (`1.3890×`, **+38.90%**)
- **Step ms:** `86.18` → `62.10 ms` | **tok/slot-step:** `7.961` → `7.969` | **DF2 mean AL:** `—` → `—` | *(info token match: `0.9984`)*

### `XeBit4 c=8` Rollback Smoke Arms

| Arm | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---:|---:|---:|
| `xb_moe_off` | `True` | 783.45 | 81.37 | 7.969 |
| `head_q8p_off` | `True` | 970.87 | 65.66 | 7.969 |
| `both_off` | `True` | 746.67 | 85.38 | 7.969 |

### `B70_PROF=1` Wide-MTP Delta (`ms/step`)

- **Profiled wall ms/step:** `84.305` → `61.505 ms` (`-22.800 ms`)

| Bucket | Old ms/step | New ms/step | Delta ms | Delta % |
|---|---:|---:|---:|---:|
| `moe_gate_up` | 22.641 | 10.750 | -11.891 | -52.52% |
| `moe_down` | 12.127 | 4.524 | -7.603 | -62.69% |
| `moe_ffn_xmx` | — | — | — | — |
| `lm_head` | 4.318 | 1.159 | -3.159 | -73.16% |

## Stage 5 — `6×1` HTTP Code-Swarm Showcase (`--mode balanced --kv q8_0 --slots 8`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | Reference: `v2.5 baseline (Wave-27E code-swarm reference, results/code-swarm-wave27e.json)`

| Cell | Metric | Ref (v2.5) | Old (v2.6) | New (W39) | vs Old (v2.6) | ok |
|---|---|---:|---:|---:|---:|---|
| `xeb_6x1_s8_df2_indep` | `agg_output tok/s` | 1432.6 | 1385.5 | **1496.0** | +7.97% | `True` |
| `xeb_6x1_s8_df2_indep` | `steady_decode tok/s` | — | 1756.1 | **2012.0** | +14.57% | `True` |
| `xeb_6x1_s8_df2_indep` | `agg_prefill tok/s` | — | 28600.7 | **27008.4** | -5.57% | `True` |
| `xeb_6x1_s8_df2_indep` | `ttft_p50 ms` | — | 2514.1 | **2842.8** | +13.07% | `True` |
| `q4g_6x1_s8_df2_indep` | `agg_output tok/s` | 1399.8 | 1423.5 | **1383.5** | -2.81% | `True` |
| `q4g_6x1_s8_df2_indep` | `steady_decode tok/s` | — | 1847.6 | **1803.7** | -2.38% | `True` |
| `q4g_6x1_s8_df2_indep` | `agg_prefill tok/s` | — | 28716.2 | **27473.6** | -4.33% | `True` |
| `q4g_6x1_s8_df2_indep` | `ttft_p50 ms` | — | 2677.0 | **2704.2** | +1.02% | `True` |

> Note: `WC` chunk prefill runs with `wide=true, vmode=false` (`qwen4_graph.hpp:13095`), so none of A1/A2/A3 execute during `WC`; the `±200–329 ms` `6×1` HTTP `ttft_p50` spread reflects multi-replica cold-cache/scheduling variance across runs (`v2.5`: `2,283.5 ms` → `v2.6`: `2,514.1 ms` → `W39`: `2,842.8 ms` on clean `9 GiB` RAM, `3,160.4 ms` earlier at `4.6 GiB` RAM).

## Lossless `0-ULP` Parity (`--mode lossless --kv f16`)

- **Stage 2 (`UD-Q4_K_XL`, `slots=1`):** `ok=True` | `new_gpu_faults=0` | `overall_exact=True` | `exact=4/4`
- **Stage 4 (`XeBit4`, `slots=1` + `slots=8` DBlaze-FT):** `ok=True` | `overall_exact=True` | `new_gpu_faults=0`
  - `slots=8` `all_slots_exact=True` | `overall_match_frac=1.0`
