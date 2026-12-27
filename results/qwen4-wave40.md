# Wave-40 — Qwen4-35B-A3B (Wide-Verify FP16 XMX, `qwen4_tu.o` 1-TU)

- **Timestamp:** `2026-12-27T02-12-13Z`
- **Rotation stamp:** `models: opus=W40 kimi=W40 astra=W40 carbon=W40`
- **Overall gate:** `ok=True` | `TOTAL_NEW_GPU_FAULTS=0` | `elapsed=854.1s`
- **Baseline binary (W39):** `/tmp/w39_b70_engine.bak`
- **New binary (W40):** `/home/steve/b70-optimization-lab/arcane/build/b70_engine`

> **Mode honesty:** All Balanced rows use `--mode balanced --kv q8_0` (**lossy KV**; FP16 XMX wide-verify paths intentionally trade serial single-row bit-exactness for XMX speed and run only outside `QualityMode::Lossless`). All Lossless rows use `--mode lossless --kv f16` (**bit-exact `0-ULP`**).

## Wave-40 Scope & Safety Contract (1 TU: `qwen4_tu.o` only)

- **W40-A1 HC FP16 XMX:** `HcDownVerify` + `HcUpMeanVerify` (`M=9..64`) producing FP16 rotated `CurPack::wide_rot_f16` (XeBit4) or FP16 plane (Q4G).
- **W40-A2 XeBit4 dense / shared-expert XMX:** rotated FP16 `DenseVerify` + `XbShexpGateUpVerify` / `XbShexpDownVerify`.
- **W40-A3 Q8_0_P & router XMX:** `Q8DenseVerify`, Q8 shared expert kernels, and BF16x2 `RouterVerify` shared by both models.
- **Kernels & safety:** all ESIMD kernels derive `Grf128` (128 GRFs, no `grf_size<256>`); finite-only `to_half_keep_nf` preserves Inf/NaN; `can_reuse_cur` rejects `wide_rot_f16` as FP32 rotation; `wide_ring` GDN Out avoids double-FWHT.
- **Rollback flags:** `B70_QWEN4_WIDE_VERIFY_XMX=0`, `HC_XMX=0`, `XB_XMX=0` (XeBit4) / `Q8_XMX=0` (Q4G), `ROUTER_XMX=0`.

## `.ze_info` Summary (`/tmp/w40_zeinfo.json` vs `/tmp/w39_zeinfo.json`)

| Metric | W39 | W40 | Delta (W40-W39) |
|---|---:|---:|---:|
| `images` | 64 | 64 | 0 |
| `kernels` | 5969 | 6001 | 32 |
| `spills` | 6 | 6 | 0 |
| `private_kernels` | 21 | 21 | 0 |
| `thread_buffer_kernels` | 33 | 33 | 0 |

- `new_or_changed` count: `0` | preview: `[]`

## `ptmb` (`per_thread_memory_buffers` / spill) Check Summary

- Source: `inline` | format: `text` | `ok=True` | `hits=31` | `bad=0`
- `ptmb_or_spill_line_count=0` | tail: `['W40_PTMB_CHECK hits=31 bad=0 grf_bad=0']`

## Stage 1 — `XeBit4` Card-0 `c=8` + DBlaze-FT DFlash-2 ABBA (`--mode balanced --kv q8_0`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | `kv=q8_0`
- **Aggregate decode:** `1027.06` → **`1329.61 tok/s`** (`1.2946×`, **+29.46%**)
- **Step ms:** `62.07` → `47.99 ms` | **tok/slot-step:** `7.969` → `7.977` | **DF2 mean AL:** `—` → `—` | *(info token match: `0.9990`)*

### ABBA Arms

| Arm | Role | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---|---:|---:|---:|
| `old_a1` | `old` | `True` | 1022.73 | 62.33 | 7.969 |
| `new_b1` | `new` | `True` | 1324.43 | 48.18 | 7.977 |
| `new_b2` | `new` | `True` | 1334.79 | 47.81 | 7.977 |
| `old_a2` | `old` | `True` | 1031.38 | 61.81 | 7.969 |

### `XeBit4 c=8` Rollback Smoke Arms

| Arm | Env override | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---|---:|---:|---:|
| `xmx_off` | `B70_QWEN4_WIDE_VERIFY_XMX=0` | `True` | 1029.99 | 61.89 | 7.969 |
| `hc_off` | `B70_QWEN4_WIDE_VERIFY_HC_XMX=0` | `True` | 1228.32 | 51.90 | 7.969 |
| `xb_off` | `B70_QWEN4_WIDE_VERIFY_XB_XMX=0` | `True` | 1113.74 | 57.30 | 7.977 |
| `rtr_off` | `B70_QWEN4_WIDE_VERIFY_ROUTER_XMX=0` | `True` | 1329.35 | 47.96 | 7.969 |

### `B70_PROF=1` Wide-MTP Delta (`ms/step`)

- **Profiled wall ms/step:** `62.066` → `48.073 ms` (delta `-13.993 ms`)

| Bucket | Old ms/step | New ms/step | Delta ms | Delta % |
|---|---:|---:|---:|---:|
| `gdn_qkv_gate` | 6.598 | 1.331 | -5.267 | -79.83% |
| `gdn_out` | 2.309 | 0.829 | -1.480 | -64.10% |
| `qsa_qkv` | 1.770 | 0.381 | -1.389 | -78.47% |
| `qsa_gate_out` | 0.808 | 0.248 | -0.560 | -69.31% |
| `hc_down_inject` | 2.971 | 1.284 | -1.687 | -56.78% |
| `hc_up` | 3.266 | 1.012 | -2.254 | -69.01% |
| `shexp_gate_up` | 0.880 | 0.398 | -0.482 | -54.77% |
| `shexp_down` | 0.617 | 0.448 | -0.169 | -27.39% |
| `moe_router` | 0.794 | 0.482 | -0.312 | -39.29% |
| `moe_gate_up` | 10.747 | 10.637 | -0.110 | -1.02% |
| `moe_down` | 4.520 | 4.506 | -0.014 | -0.31% |
| `gdn_step` | 8.841 | 8.842 | 0.001 | 0.01% |
| `qsa_attn` | 5.684 | 5.681 | -0.003 | -0.05% |
| `lm_head` | 1.160 | 1.156 | -0.004 | -0.34% |
| `argmax` | 0.204 | 0.204 | 0.000 | 0.00% |
| `df2_inject` | 1.193 | 1.193 | 0.000 | 0.00% |
| `df2_lm_head` | 2.647 | 2.649 | 0.002 | 0.08% |
| `df2_select` | 0.100 | 0.111 | 0.011 | 11.00% |
| `df2_topk` | 0.314 | 0.314 | 0.000 | 0.00% |
| `df2_trunk` | 2.583 | 2.573 | -0.010 | -0.39% |
| `embed_init` | 0.018 | 0.018 | 0.000 | 0.00% |
| `gdn_beta_alpha` | 0.346 | 0.341 | -0.005 | -1.45% |
| `hc_combine` | 0.664 | 0.671 | 0.007 | 1.05% |
| `hc_norm` | 0.011 | 0.011 | 0.000 | 0.00% |
| `ple_conv_add` | 0.124 | 0.124 | 0.000 | 0.00% |
| `ple_gate_norm` | 0.017 | 0.017 | 0.000 | 0.00% |
| `ple_host_gather` | 0.030 | 0.030 | 0.000 | 0.00% |
| `ple_key_val` | 1.045 | 1.046 | 0.001 | 0.10% |
| `qsa_rope_kv` | 0.542 | 0.538 | -0.004 | -0.74% |

## Stage 2 — `UD-Q4_K_XL (Q4G)` Card-0 `c=8` + DBlaze-FT DFlash-2 ABBA (`--mode balanced --kv q8_0`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | `kv=q8_0`
- **Aggregate decode:** `942.75` → **`1263.07 tok/s`** (`1.3398×`, **+33.98%**)
- **Step ms:** `67.69` → `50.57 ms` | **tok/slot-step:** `7.977` → `7.984` | **DF2 mean AL:** `—` → `—` | *(info token match: `0.9990`)*

### ABBA Arms

| Arm | Role | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---|---:|---:|---:|
| `old_a1` | `old` | `True` | 943.28 | 67.65 | 7.977 |
| `new_b1` | `new` | `True` | 1261.11 | 50.65 | 7.984 |
| `new_b2` | `new` | `True` | 1265.02 | 50.49 | 7.984 |
| `old_a2` | `old` | `True` | 942.22 | 67.73 | 7.977 |

### `UD-Q4_K_XL (Q4G) c=8` Rollback Smoke Arms

| Arm | Env override | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---|---:|---:|---:|
| `xmx_off` | `B70_QWEN4_WIDE_VERIFY_XMX=0` | `True` | 957.67 | 66.76 | 7.992 |
| `hc_off` | `B70_QWEN4_WIDE_VERIFY_HC_XMX=0` | `True` | 1189.36 | 53.76 | 7.992 |
| `q8_off` | `B70_QWEN4_WIDE_VERIFY_Q8_XMX=0` | `True` | 1028.90 | 62.14 | 7.992 |
| `rtr_off` | `B70_QWEN4_WIDE_VERIFY_ROUTER_XMX=0` | `True` | 1287.94 | 49.64 | 7.992 |

### `B70_PROF=1` Wide-MTP Delta (`ms/step`)

- **Profiled wall ms/step:** `66.562` → `49.914 ms` (delta `-16.648 ms`)

| Bucket | Old ms/step | New ms/step | Delta ms | Delta % |
|---|---:|---:|---:|---:|
| `gdn_qkv_gate` | 6.701 | 2.315 | -4.386 | -65.45% |
| `gdn_out` | 4.772 | 1.394 | -3.378 | -70.79% |
| `qsa_qkv` | 1.790 | 0.591 | -1.199 | -66.98% |
| `qsa_gate_out` | 1.600 | 0.310 | -1.290 | -80.62% |
| `hc_down_inject` | 2.954 | 1.256 | -1.698 | -57.48% |
| `hc_up` | 3.140 | 0.914 | -2.226 | -70.89% |
| `shexp_gate_up` | 1.414 | 0.565 | -0.849 | -60.04% |
| `shexp_down` | 0.587 | 0.363 | -0.224 | -38.16% |
| `moe_router` | 0.775 | 0.467 | -0.308 | -39.74% |
| `moe_gate_up` | 10.534 | 10.452 | -0.082 | -0.78% |
| `moe_down` | 6.260 | 6.213 | -0.047 | -0.75% |
| `gdn_step` | 8.748 | 8.706 | -0.042 | -0.48% |
| `qsa_attn` | 5.730 | 5.681 | -0.049 | -0.86% |
| `lm_head` | 1.140 | 1.120 | -0.020 | -1.75% |
| `argmax` | 0.207 | 0.204 | -0.003 | -1.45% |
| `df2_inject` | 1.205 | 1.193 | -0.012 | -1.00% |
| `df2_lm_head` | 1.822 | 1.821 | -0.001 | -0.05% |
| `df2_select` | 0.113 | 0.102 | -0.011 | -9.73% |
| `df2_topk` | 0.314 | 0.314 | 0.000 | 0.00% |
| `df2_trunk` | 2.608 | 2.581 | -0.027 | -1.04% |
| `embed_init` | 0.019 | 0.019 | 0.000 | 0.00% |
| `gdn_beta_alpha` | 0.359 | 0.369 | 0.010 | 2.79% |
| `hc_combine` | 0.667 | 0.663 | -0.004 | -0.60% |
| `hc_norm` | 0.009 | 0.009 | 0.000 | 0.00% |
| `ple_conv_add` | 0.127 | 0.126 | -0.001 | -0.79% |
| `ple_gate_norm` | 0.018 | 0.018 | 0.000 | 0.00% |
| `ple_host_gather` | 0.030 | 0.030 | 0.000 | 0.00% |
| `ple_key_val` | 1.048 | 1.046 | -0.002 | -0.19% |
| `qsa_rope_kv` | 0.544 | 0.538 | -0.006 | -1.10% |
| `shexp_gate_add` | 0.096 | — | — | — |

## Stage 3 — Lossless `0-ULP` Parity (`--mode lossless --kv f16`)

- Stage `ok=True` | `overall_exact=True` | `new_gpu_faults=0`

| Model | Config | Arm ok | Parity ok / exact | Match frac | Stage exact |
|---|---|---|---|---:|---:|
| `XeBit4` | `slots=1` (4 prompts) | `True` | `4/4` exact (`True`) | 1.000000 | `True` |
| `XeBit4` | `slots=8` DBlaze-FT DFlash-2 | `True` | `8/8` slots exact (`True`) | 1.000000 | `True` |
| `UD-Q4_K_XL` | `slots=1` (4 prompts) | `True` | `4/4` exact (`True`) | 1.000000 | `True` |
| `UD-Q4_K_XL` | `slots=8` DBlaze-FT DFlash-2 | `True` | `8/8` slots exact (`True`) | 1.000000 | `True` |

## Stage 4 — `6×1` HTTP Code-Swarm Showcase (`--mode balanced --kv q8_0 --slots 8`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | Baseline: `W39 baseline (/tmp/w39_b70_engine.bak)` | Clean `drop_caches` before each arm

| Cell | Metric | Ref (v2.5) | Old (W39) | New (W40) | New vs W39 | Old ok / New ok |
|---|---|---:|---:|---:|---:|---|
| `xeb_6x1_s8_df2_indep` | `agg_output tok/s` | 1432.6 | 1536.9 | **1627.6** | +5.90% | `True / True` |
| `xeb_6x1_s8_df2_indep` | `steady_decode tok/s` | — | 2014.5 | **2208.7** | +9.64% | `True / True` |
| `xeb_6x1_s8_df2_indep` | `agg_prefill tok/s` | — | 29401.1 | **28689.3** | -2.42% | `True / True` |
| `xeb_6x1_s8_df2_indep` | `ttft_p50 ms (lower is better)` | — | 2519.8 | **2608.3** | +3.51% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `agg_output tok/s` | 1399.8 | 1394.7 | **1609.1** | +15.37% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `steady_decode tok/s` | — | 1816.0 | **2207.1** | +21.54% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `agg_prefill tok/s` | — | 27499.9 | **27705.2** | +0.75% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `ttft_p50 ms (lower is better)` | — | 2731.9 | **2702.6** | -1.07% | `True / True` |
