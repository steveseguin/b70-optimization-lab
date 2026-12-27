# Wave-41 — Qwen4-35B-A3B (Wide DC-GDN, SSM/Conv Slab Split & Batched GDN Span Replay)

- **Timestamp:** `2026-12-27T03-17-36Z`
- **Rotation stamp:** `models: opus=W41 kimi=W41 astra=W41 carbon=W41`
- **Overall gate:** `ok=True` | `TOTAL_NEW_GPU_FAULTS=0` | `elapsed=881.6s`
- **Baseline binary (W40):** `/tmp/w40_b70_engine.bak`
- **New binary (W41):** `/home/steve/b70-optimization-lab/arcane/build/b70_engine`

> **Mode honesty:** All Balanced rows use `--mode balanced --kv q8_0` (**lossy KV**; balanced/lossy KV configurations are not claimed bit-exact to FP16 KV). All Lossless rows use `--mode lossless --kv f16` (**bit-exact `0-ULP`** against the unchanged W40 binary).

## Wave-41 Scope & Safety Contract (1 TU: `qwen4_tu.o`)

- **Wide DC-GDN:** deferred-commit GDN extended to wide slots (`wide_dcgdn_on`, `B70_WIDE_DCGDN` default true). With `dcgdn_on || wide_dcgdn_on`, `n_ssm_slabs == 2` SSM slabs per slot are tracked independently of conv `n_state_slabs` (`slot_ssm_slab`, `slot_ssm_slab_idx`).
- **Separate slab indexing:** `SingleSlotTarget.ssm_slab` / `ssm_slab_or`, `slot_chunk_pass_xmx` and `HostPrefixCache` (`save_slot_host_snapshot` / `visit_rank_snapshot_slices`) separate conv slab from SSM slab. `advance_wide_slots` flips `slot_ssm_slab` only on full accept (`M_s >= 2 && k_s == M_s`), never on `M_s == 1` or partial accept.
- **Replay buffer & batched packer:** `d_gdn_replay_buf` stride/offsets use `gdn_replay_rows` (not hardcoded `MV_MAX` when `wide_dcgdn_on`). `gdn_spans.hpp` supports `float` and `sycl::half` state, `dc_mode` / `final_only_dst`, batched partial-accept replay, no `pos > 2050` cap, `grf_size<128>` (no `grf_size<256>`), and `#ifndef B70_SHARED_HOST_ONLY` guards.
- **Rollback flags:** `B70_WIDE_DCGDN=0` (`dcgdn_off`), `B70_WIDE_GDN_BATCH=0` (`batch_off`).

## `.ze_info` Summary (`/tmp/w41_zeinfo.json` vs `/tmp/w40_zeinfo.json`)

| Metric | W40 | W41 | Delta (W41-W40) |
|---|---:|---:|---:|
| `images` | 64 | 64 | 0 |
| `kernels` | 6001 | 6011 | 10 |
| `spills` | 6 | 6 | 0 |
| `private_kernels` | 21 | 19 | -2 |
| `thread_buffer_kernels` | 33 | 31 | -2 |

- `new_or_changed` count: `0` | preview: `[]`

## `ptmb` (`per_thread_memory_buffers` / spill) Check Summary

- Source: `inline` | format: `text` | `ok=True` | `hits=26` | `bad=0`
- `ptmb_or_spill_line_count=0` | tail: `['W41_PTMB_CHECK hits=26 bad=0 grf_bad=0 grf_hist={128. 26}']`

## Stage 1 — `XeBit4` Card-0 `c=8` + DBlaze-FT DFlash-2 ABBA (`--mode balanced --kv q8_0`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | `kv=q8_0`
- **Aggregate decode:** `1324.55` → **`1513.41 tok/s`** (`1.1426×`, **+14.26%**)
- **Step ms:** `48.18` → `42.16 ms` | **tok/slot-step:** `7.977` → `7.977` | **DF2 mean AL:** `—` → `—` | *(info token match: `1.0000`)*

### VRAM Comparison (Card 0, GiB/card)

- **Peak sampled VRAM (xpu-smi):** `24.321` → **`21.567 GiB/card`** (delta **`-2.754 GiB`**, `-11.32%`)
- Ready-state VRAM old/new GiB: `24.260` / `21.506`

| Arm | Role | ok | Agg decode tok/s | Step ms | tok/slot-step | VRAM max GiB |
|---|---|---|---:|---:|---:|---:|
| `old_a1` | `old` | `True` | 1325.42 | 48.15 | 7.977 | 24.321 |
| `new_b1` | `new` | `True` | 1509.94 | 42.26 | 7.977 | 21.567 |
| `new_b2` | `new` | `True` | 1516.88 | 42.07 | 7.977 | 21.567 |
| `old_a2` | `old` | `True` | 1323.68 | 48.21 | 7.977 | 24.320 |

### `XeBit4 c=8` Wave-41 Rollback Smoke Arms

| Arm | Env override | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---|---:|---:|---:|
| `dcgdn_off` | `B70_WIDE_DCGDN=0` | `True` | 1419.92 | 44.90 | 7.969 |
| `batch_off` | `B70_WIDE_GDN_BATCH=0` | `True` | 1516.28 | 42.04 | 7.969 |

### `B70_PROF=1` Wide-MTP Delta (`ms/step`) — GDN Step, Replay and All Buckets

- **Profiled wall ms/step:** `47.531` → `42.092 ms` (delta `-5.439 ms`)
- Priority buckets not emitted in profile (marked `—`): `wide_gdn_replay, gdn_fused, gdn_conv1d`

| Bucket | Old ms/step | New ms/step | Delta ms | Delta % |
|---|---:|---:|---:|---:|
| `gdn_step` | 8.789 | 3.345 | -5.444 | -61.94% |
| `mtp_gdn_replay` | — | 0.033 | — | — |
| `wide_gdn_replay` | — | — | — | — |
| `gdn_fused` | — | — | — | — |
| `gdn_qkv_gate` | 1.309 | 1.317 | 0.008 | 0.61% |
| `gdn_out` | 0.826 | 0.731 | -0.095 | -11.50% |
| `gdn_beta_alpha` | 0.354 | 0.341 | -0.013 | -3.67% |
| `gdn_conv1d` | — | — | — | — |
| `qsa_qkv` | 0.381 | 0.381 | 0.000 | 0.00% |
| `qsa_gate_out` | 0.239 | 0.249 | 0.010 | 4.18% |
| `qsa_attn` | 5.650 | 5.672 | 0.022 | 0.39% |
| `qsa_rope_kv` | 0.538 | 0.536 | -0.002 | -0.37% |
| `hc_down_inject` | 1.313 | 1.211 | -0.102 | -7.77% |
| `hc_up` | 1.033 | 0.954 | -0.079 | -7.65% |
| `hc_combine` | 0.688 | 0.597 | -0.091 | -13.23% |
| `hc_norm` | 0.011 | 0.013 | 0.002 | 18.18% |
| `shexp_gate_up` | 0.391 | 0.385 | -0.006 | -1.53% |
| `shexp_down` | 0.442 | 0.443 | 0.001 | 0.23% |
| `moe_router` | 0.475 | 0.461 | -0.014 | -2.95% |
| `moe_gate_up` | 10.637 | 10.496 | -0.141 | -1.33% |
| `moe_down` | 4.495 | 4.504 | 0.009 | 0.20% |
| `lm_head` | 1.149 | 1.168 | 0.019 | 1.65% |
| `argmax` | 0.204 | 0.207 | 0.003 | 1.47% |
| `df2_inject` | 1.189 | 1.197 | 0.008 | 0.67% |
| `df2_lm_head` | 2.643 | 2.643 | 0.000 | 0.00% |
| `df2_select` | 0.120 | 0.120 | 0.000 | 0.00% |
| `df2_topk` | 0.314 | 0.314 | 0.000 | 0.00% |
| `df2_trunk` | 2.569 | 2.553 | -0.016 | -0.62% |
| `embed_init` | 0.018 | 0.018 | 0.000 | 0.00% |
| `ple_conv_add` | 0.125 | 0.124 | -0.001 | -0.80% |
| `ple_gate_norm` | 0.017 | 0.017 | 0.000 | 0.00% |
| `ple_host_gather` | 0.030 | 0.030 | 0.000 | 0.00% |
| `ple_key_val` | 1.046 | 1.044 | -0.002 | -0.19% |

## Stage 2 — `UD-Q4_K_XL (Q4G)` Card-0 `c=8` + DBlaze-FT DFlash-2 ABBA (`--mode balanced --kv q8_0`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | `kv=q8_0`
- **Aggregate decode:** `1260.40` → **`1429.24 tok/s`** (`1.1340×`, **+13.40%**)
- **Step ms:** `50.68` → `44.69 ms` | **tok/slot-step:** `7.984` → `7.984` | **DF2 mean AL:** `—` → `—` | *(info token match: `1.0000`)*

### VRAM Comparison (Card 0, GiB/card)

- **Peak sampled VRAM (xpu-smi):** `28.136` → **`25.383 GiB/card`** (delta **`-2.753 GiB`**, `-9.78%`)
- Ready-state VRAM old/new GiB: `28.099` / `25.345`

| Arm | Role | ok | Agg decode tok/s | Step ms | tok/slot-step | VRAM max GiB |
|---|---|---|---:|---:|---:|---:|
| `old_a1` | `old` | `True` | 1270.33 | 50.28 | 7.984 | 28.136 |
| `new_b1` | `new` | `True` | 1423.00 | 44.89 | 7.984 | 25.383 |
| `new_b2` | `new` | `True` | 1435.49 | 44.50 | 7.984 | 25.383 |
| `old_a2` | `old` | `True` | 1250.48 | 51.08 | 7.984 | 28.136 |

### `UD-Q4_K_XL (Q4G) c=8` Wave-41 Rollback Smoke Arms

| Arm | Env override | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---|---:|---:|---:|
| `dcgdn_off` | `B70_WIDE_DCGDN=0` | `True` | 1355.27 | 47.18 | 7.992 |
| `batch_off` | `B70_WIDE_GDN_BATCH=0` | `True` | 1443.77 | 44.28 | 7.992 |

### `B70_PROF=1` Wide-MTP Delta (`ms/step`) — GDN Step, Replay and All Buckets

- **Profiled wall ms/step:** `50.065` → `44.058 ms` (delta `-6.007 ms`)
- Priority buckets not emitted in profile (marked `—`): `wide_gdn_replay, gdn_fused, gdn_conv1d`

| Bucket | Old ms/step | New ms/step | Delta ms | Delta % |
|---|---:|---:|---:|---:|
| `gdn_step` | 8.683 | 3.354 | -5.329 | -61.37% |
| `mtp_gdn_replay` | — | 0.028 | — | — |
| `wide_gdn_replay` | — | — | — | — |
| `gdn_fused` | — | — | — | — |
| `gdn_qkv_gate` | 2.307 | 2.323 | 0.016 | 0.69% |
| `gdn_out` | 1.395 | 1.116 | -0.279 | -20.00% |
| `gdn_beta_alpha` | 0.371 | 0.369 | -0.002 | -0.54% |
| `gdn_conv1d` | — | — | — | — |
| `qsa_qkv` | 0.594 | 0.593 | -0.001 | -0.17% |
| `qsa_gate_out` | 0.313 | 0.320 | 0.007 | 2.24% |
| `qsa_attn` | 5.688 | 5.683 | -0.005 | -0.09% |
| `qsa_rope_kv` | 0.538 | 0.538 | 0.000 | 0.00% |
| `hc_down_inject` | 1.264 | 1.241 | -0.023 | -1.82% |
| `hc_up` | 0.919 | 0.893 | -0.026 | -2.83% |
| `hc_combine` | 0.673 | 0.622 | -0.051 | -7.58% |
| `hc_norm` | 0.010 | 0.011 | 0.001 | 10.00% |
| `shexp_gate_up` | 0.561 | 0.554 | -0.007 | -1.25% |
| `shexp_down` | 0.364 | 0.366 | 0.002 | 0.55% |
| `moe_router` | 0.467 | 0.457 | -0.010 | -2.14% |
| `moe_gate_up` | 10.435 | 10.313 | -0.122 | -1.17% |
| `moe_down` | 6.222 | 6.213 | -0.009 | -0.14% |
| `lm_head` | 1.118 | 1.119 | 0.001 | 0.09% |
| `argmax` | 0.207 | 0.204 | -0.003 | -1.45% |
| `df2_inject` | 1.195 | 1.209 | 0.014 | 1.17% |
| `df2_lm_head` | 1.823 | 1.822 | -0.001 | -0.05% |
| `df2_select` | 0.097 | 0.095 | -0.002 | -2.06% |
| `df2_topk` | 0.314 | 0.314 | 0.000 | 0.00% |
| `df2_trunk` | 2.586 | 2.618 | 0.032 | 1.24% |
| `embed_init` | 0.019 | 0.019 | 0.000 | 0.00% |
| `ple_conv_add` | 0.127 | 0.128 | 0.001 | 0.79% |
| `ple_gate_norm` | 0.018 | 0.018 | 0.000 | 0.00% |
| `ple_host_gather` | 0.030 | 0.030 | 0.000 | 0.00% |
| `ple_key_val` | 1.044 | 1.046 | 0.002 | 0.19% |

## Stage 3 — Lossless `0-ULP` Parity (`--mode lossless --kv f16`) & Edge-Case Smokes

- Stage `ok=True` | `overall_exact=True` | `new_gpu_faults=0` | KV=`f16` (**bit-exact `0-ULP`**)

| Model | Config | Arm ok | Parity vs W40 exact | Match frac | `B70_WIDE_DCGDN=0` vs W40 exact | Model ok |
|---|---|---|---|---:|---:|---:|
| `XeBit4` | `slots=1` (4 diverse prompts) | `True` | `4/4` exact (`True`) | 1.000000 | — (default flags checked) | `True` |
| `XeBit4` | `slots=8` DBlaze-FT diverse prompts | `True` | `8/8` slots exact (`True`) | 1.000000 | `8/8` exact (`True`) | `True` |
| `XeBit4` | partial-accept evidence (info) | — | tok/slot-step `7.5312` (max 8) | — | non-full acceptance seen: `True` | — |
| `UD-Q4_K_XL` | `slots=1` (4 diverse prompts) | `True` | `4/4` exact (`True`) | 1.000000 | — (default flags checked) | `True` |
| `UD-Q4_K_XL` | `slots=8` DBlaze-FT diverse prompts | `True` | `8/8` slots exact (`True`) | 1.000000 | `8/8` exact (`True`) | `True` |
| `UD-Q4_K_XL` | partial-accept evidence (info) | — | tok/slot-step `7.0094` (max 8) | — | non-full acceptance seen: `True` | — |

### XeBit4 `slots=8` Edge-Case Smokes (on `new`)

- Smoke group `ok=True` | `clean_log=True` | `ready_kv=f16`

| Smoke | Protocol | Observed | ok |
|---|---|---|---:|
| `O mode` round-trip `Lossless(0) → Balanced(1) → Lossless(0)` | `O mode 1` → `@@OK`, `O mode 0` → `@@OK` after `R` (`@@OK`) | `exact_after_switch_back=True`, next_tok `8160` / `8160`, match_frac `1.000000` | `True` |
| `O dflash 0` plain `W` (`M_s=1` in-place wide GDN) | `O dflash 0` → `@@OK`; `W 8 ...` → `@@WTOK <8 toks> <ms>`; re-enable `O dflash 1` → `@@OK` | `128` plain-W tokens, `18.128 ms`/step, `207` `WM` tokens after re-enable | `True` |
| `WR` HostPrefixCache round-trip (`WS` N/A) | `WR` → `@@WROK <restored> <lcp_target> <ms>` + `WC` → `@@WCOK` + `WM` → `@@WMTOK` | `status=active_verified`, `wide_cache_cap=True`, MB=`256`: R1 slot 1 restored=192 0ULP=True; R2 slot 1 restored=320 0ULP=True | `True` |

- `WS` note: b70_engine.cpp has no WS command (sending it would produce @@ERR); wide host snapshot restore is WR.

## Stage 4 — `6×1` HTTP Code-Swarm Showcase (`--mode balanced --kv q8_0 --slots 8`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | Baseline: `W40 baseline (/tmp/w40_b70_engine.bak)` | Clean `drop_caches` before each arm

| Cell | Metric | Ref (v2.5) | Old (W40) | New (W41) | New vs W40 | Old ok / New ok |
|---|---|---:|---:|---:|---:|---|
| `xeb_6x1_s8_df2_indep` | `agg_output tok/s` | 1432.6 | 1675.3 | **1741.8** | +3.97% | `True / True` |
| `xeb_6x1_s8_df2_indep` | `steady_decode tok/s` | — | 2245.6 | **2379.9** | +5.98% | `True / True` |
| `xeb_6x1_s8_df2_indep` | `agg_prefill tok/s` | — | 30776.2 | **29951.9** | -2.68% | `True / True` |
| `xeb_6x1_s8_df2_indep` | `ttft_p50 ms (lower is better)` | — | 2486.2 | **2502.0** | +0.63% | `True / True` |
| `xeb_6x1_s8_df2_indep` | `vram_max GiB/card` | — | 24.560 | **21.809** | -11.20% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `agg_output tok/s` | 1399.8 | 1481.2 | **1608.1** | +8.57% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `steady_decode tok/s` | — | 2157.0 | **2209.4** | +2.43% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `agg_prefill tok/s` | — | 23832.9 | **27958.2** | +17.31% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `ttft_p50 ms (lower is better)` | — | 3252.5 | **2756.0** | -15.26% | `True / True` |
| `q4g_6x1_s8_df2_indep` | `vram_max GiB/card` | — | 28.372 | **25.618** | -9.71% | `True / True` |
