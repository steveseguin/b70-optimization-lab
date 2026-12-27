# Wave-42 — Qwen4-35B-A3B Candidate B (Wide Slot QSA ESIMD, Wide DFlash-2 LM Head & Wide PLE BF16 XMX)

- **Timestamp:** `2026-12-27T05-41-48Z`
- **Rotation stamp:** `models: opus=W42 kimi=W42 astra=W42 carbon=W42`
- **Overall gate:** `ok=True` | `TOTAL_NEW_GPU_FAULTS=0` | `elapsed=1092.7s`
- **Baseline binary (W41):** `/tmp/w41_b70_engine.bak`
- **New binary (W42):** `/home/steve/b70-optimization-lab/arcane/build/b70_engine`

> **Mode honesty:** All Balanced rows use `--mode balanced --kv q8_0` (**lossy KV**; balanced/lossy KV configurations are not claimed bit-exact to FP16 KV). All Lossless rows use `--mode lossless --kv f16` (**bit-exact `0-ULP`** against the unchanged W41 binary).

## Wave-42 Scope & Safety Contract (strictly 1 TU: `qwen4_tu.o`)

- **B1 — Batched multi-row-per-slot split-K QSA (`qwen4_wide_qsa_fast.hpp` + `qwen4_graph.hpp`):** Q8_0 (`Q8_KV=true`) and FP16 (`Q8_KV=false`) templates, `grf_size<128>` (never `grf_size<256>`), row-local causal window (`len = pos + 1`, `end = min(len, begin + step)`, keys `>= end` masked to `-inf`), `smax==0` Q8_0 scale guard, `d_qfull` scratch reuse with `scratch_floats <= scratch_cap` check, `max_span_rows >= 2` (plain single-row-per-slot `W` after `O dflash 0` / `O mtp 0` retains previous path), and `max_pos` bounds check. Guarded on `wide_qsa_splitk && quality_mode != QualityMode::Lossless && q.is_in_order()` plus `B70_QWEN4_WIDE_QSA_SLOT_ESIMD` (default `true`; rollback `qsa_off` = `B70_QWEN4_WIDE_QSA_SLOT_ESIMD=0`).
- **B2 — Wide DFlash-2 LM head `m > 8` (`qwen4_dflash2.hpp` + include reorder in `qwen4_graph.hpp`):** `#include "qwen4_dflash2.hpp"` after `#include "qwen4_wide_verify_xmx.hpp"`; `b70_engine.cpp` includes only `qwen4_dflash2_host.hpp`. When `wide_lm && m > 8` and `B70_QWEN4_DF2_WIDE_LMHEAD` (default `true`; rollback `lmh_off` = `B70_QWEN4_DF2_WIDE_LMHEAD=0`): `GGML_XEBIT4` uses `qwen4_wvxmx::launch_xb_dense_verify` and repacked `GGML_Q6_K` uses `qwen4_wvp::launch_head`. Lossless keeps `wide_dpas=false` (`quality_mode != QualityMode::Lossless`).
- **B3 — Wide `ple_key_val` BF16 XMX (`qwen4_graph.hpp`):** for `wide && quality_mode != QualityMode::Lossless && wide_verify_xmx_base(q, M, wide)` (`M >= 9`, `verify_mode_on() && tp == 1`, `q.is_in_order()`, `B70_QWEN4_WIDE_PLE_XMX` default `true`; rollback `ple_off` = `B70_QWEN4_WIDE_PLE_XMX=0`; `#ifndef B70_XE_LPG`), `lw.ple_key` and `lw.ple_value` run single-launch BF16 XMX (`launch_gemm_xmx_dpas<GGML_BF16, 2, 8>`, `reuse_p=true` on value) with fallback to `launch_gemm`.
- **Rollback flags (all three tested in Stages 1 & 2):** `qsa_off` (`B70_QWEN4_WIDE_QSA_SLOT_ESIMD=0`), `lmh_off` (`B70_QWEN4_DF2_WIDE_LMHEAD=0`), `ple_off` (`B70_QWEN4_WIDE_PLE_XMX=0`).
- **Card-4 standalone harness fault note (honest record):** During Track-A standalone micro-benchmarking at 22:23 EST, one test binary faulted Card 4 (`0000:a3:00.0`) by writing past an undersized scratch buffer (saved in `/tmp/w42a/fault1/`); health probe passed and zero faults occurred in all subsequent standalone runs and the entire Wave-42 live gate (`TOTAL_NEW_GPU_FAULTS=0`, `journal_delta=0`).

## `.ze_info` Summary (W42 vs W41 baseline)

| Metric | W41 | W42 | Delta (W42-W41) |
|---|---:|---:|---:|
| `images` | 64 | 64 | 0 |
| `kernels` | 6011 | 6015 | 4 |
| `spills` | 6 | 6 | 0 |
| `private_kernels` | 19 | 19 | 0 |
| `thread_buffer_kernels` | 31 | 31 | 0 |

- `new_or_changed` count: `0` | preview: `[]`

## `ptmb` (`per_thread_memory_buffers` / spill) Check Summary

- Source: `inline` | format: `text` | `ok=None` | `hits=None` | `bad=None`
- `ptmb_or_spill_line_count=0` | tail: `W42_PTMB_CHECK added=8 removed=4 grf=128 (8/8) spill=0 priv=0 ptmb=False (all 89 qwen4_wide/qwen4_wvxmx matches grf=128 spill=0 priv=0 ptmb=False)`

## Stage 1 — `XeBit4` Card-0 `c=8` + DBlaze-FT DFlash-2 ABBA (`--mode balanced --kv q8_0`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | `kv=q8_0`
- **Aggregate decode:** `1515.93` → **`1881.35 tok/s`** (`1.2411×`, **+24.11%**)
- **Step ms:** `42.09` → `33.86 ms` | **tok/slot-step:** `7.977` → `7.963` | **DF2 mean AL:** `—` → `—` | *(info token match: `0.9984`)*

### VRAM Comparison (Card 0, GiB/card)

- **Peak sampled VRAM (xpu-smi):** `21.567` → **`21.567 GiB/card`** (delta **`0.000 GiB`**, `0.00%`)
- Ready-state VRAM old/new GiB: `21.506` / `21.506`

| Arm | Role | ok | Agg decode tok/s | Step ms | tok/slot-step | VRAM max GiB |
|---|---|---|---:|---:|---:|---:|
| `old_a1` | `old` | `True` | 1512.69 | 42.18 | 7.977 | 21.567 |
| `new_b1` | `new` | `True` | 1875.76 | 33.96 | 7.963 | 21.567 |
| `new_b2` | `new` | `True` | 1886.94 | 33.76 | 7.963 | 21.567 |
| `old_a2` | `old` | `True` | 1519.16 | 42.01 | 7.977 | 21.567 |

### `XeBit4 c=8` Wave-42 Rollback Smoke Arms (`qsa_off`, `lmh_off`, `ple_off`)

| Arm | Env override | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---|---:|---:|---:|
| `qsa_off` | `B70_QWEN4_WIDE_QSA_SLOT_ESIMD=0` | `True` | 1681.03 | 37.92 | 7.969 |
| `lmh_off` | `B70_QWEN4_DF2_WIDE_LMHEAD=0` | `True` | 1758.83 | 36.25 | 7.969 |
| `ple_off` | `B70_QWEN4_WIDE_PLE_XMX=0` | `True` | 1838.40 | 34.68 | 7.969 |

### `B70_MOE_ROUTE_STATS=1` Unique-Expert Diagnostic (`XeBit4`, `new` binary)

- **Diagnostic only (not a speed measurement):** route-stats copies each MoE layer's expert ids to the host (one sync per layer) and counts cumulative distinct experts `distinct` per `layer-steps`. Mean unique experts per MoE layer **`U = distinct / layer-steps`**. Never used for headline tok/s.
- **At `M=64`:** mean unique experts **`U = 84.119` experts/layer** over `2160` layer-steps (mean top-k/row `8.000`); weighted mean over all observed `M` values = `84.119` (observed `M`: `[64]`).

| M (verify rows) | layer-steps | pairs | distinct sum | U unique experts / layer |
|---:|---:|---:|---:|---:|
| `64` | `2160` | `1105920` | `181697` | **`84.119`** |

### `B70_PROF=1` Wide-MTP Delta (`ms/step`) — QSA Attn, DFlash-2 LM Head, PLE Key/Val and All Buckets

- **Profiled wall ms/step:** `41.584` → `33.517 ms` (delta `-8.067 ms`)
- Priority buckets not emitted in profile (marked `—`): `wide_gdn_replay, gdn_fused, gdn_conv1d`

| Bucket | Old ms/step | New ms/step | Delta ms | Delta % |
|---|---:|---:|---:|---:|
| `gdn_step` | 3.349 | 3.350 | 0.001 | 0.03% |
| `mtp_gdn_replay` | 0.033 | 0.053 | 0.020 | 60.61% |
| `wide_gdn_replay` | — | — | — | — |
| `gdn_fused` | — | — | — | — |
| `gdn_qkv_gate` | 1.318 | 1.322 | 0.004 | 0.30% |
| `gdn_out` | 0.733 | 0.728 | -0.005 | -0.68% |
| `gdn_beta_alpha` | 0.341 | 0.342 | 0.001 | 0.29% |
| `gdn_conv1d` | — | — | — | — |
| `qsa_qkv` | 0.383 | 0.384 | 0.001 | 0.26% |
| `qsa_gate_out` | 0.247 | 0.221 | -0.026 | -10.53% |
| `qsa_attn` | 5.662 | 0.817 | -4.845 | -85.57% |
| `qsa_rope_kv` | 0.536 | 0.517 | -0.019 | -3.54% |
| `hc_down_inject` | 1.215 | 1.204 | -0.011 | -0.91% |
| `hc_up` | 0.955 | 0.942 | -0.013 | -1.36% |
| `hc_combine` | 0.598 | 0.599 | 0.001 | 0.17% |
| `hc_norm` | 0.010 | 0.011 | 0.001 | 10.00% |
| `shexp_gate_up` | 0.386 | 0.384 | -0.002 | -0.52% |
| `shexp_down` | 0.444 | 0.440 | -0.004 | -0.90% |
| `ple_key_val` | 1.047 | 0.120 | -0.927 | -88.54% |
| `moe_router` | 0.462 | 0.474 | 0.012 | 2.60% |
| `moe_gate_up` | 10.504 | 10.533 | 0.029 | 0.28% |
| `moe_down` | 4.501 | 4.507 | 0.006 | 0.13% |
| `lm_head` | 1.165 | 1.171 | 0.006 | 0.52% |
| `argmax` | 0.206 | 0.205 | -0.001 | -0.49% |
| `df2_inject` | 1.196 | 1.198 | 0.002 | 0.17% |
| `df2_lm_head` | 2.645 | 0.257 | -2.388 | -90.28% |
| `df2_select` | 0.098 | 0.098 | 0.000 | 0.00% |
| `df2_topk` | 0.314 | 0.310 | -0.004 | -1.27% |
| `df2_trunk` | 2.556 | 2.550 | -0.006 | -0.23% |
| `embed_init` | 0.018 | 0.017 | -0.001 | -5.56% |
| `ple_conv_add` | 0.124 | 0.124 | 0.000 | 0.00% |
| `ple_gate_norm` | 0.017 | 0.015 | -0.002 | -11.76% |
| `ple_host_gather` | 0.030 | 0.030 | 0.000 | 0.00% |

## Stage 2 — `UD-Q4_K_XL (Q4G)` Card-0 `c=8` + DBlaze-FT DFlash-2 ABBA (`--mode balanced --kv q8_0`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | `kv=q8_0`
- **Aggregate decode:** `1435.85` → **`1720.16 tok/s`** (`1.1980×`, **+19.80%**)
- **Step ms:** `44.49` → `37.11 ms` | **tok/slot-step:** `7.984` → `7.979` | **DF2 mean AL:** `—` → `—` | *(info token match: `0.9993`)*

### VRAM Comparison (Card 0, GiB/card)

- **Peak sampled VRAM (xpu-smi):** `25.383` → **`25.383 GiB/card`** (delta **`0.000 GiB`**, `0.00%`)
- Ready-state VRAM old/new GiB: `25.345` / `25.345`

| Arm | Role | ok | Agg decode tok/s | Step ms | tok/slot-step | VRAM max GiB |
|---|---|---|---:|---:|---:|---:|
| `old_a1` | `old` | `True` | 1435.17 | 44.51 | 7.984 | 25.383 |
| `new_b1` | `new` | `True` | 1717.47 | 37.17 | 7.979 | 25.383 |
| `new_b2` | `new` | `True` | 1722.86 | 37.05 | 7.979 | 25.383 |
| `old_a2` | `old` | `True` | 1436.52 | 44.47 | 7.984 | 25.383 |

### `UD-Q4_K_XL (Q4G) c=8` Wave-42 Rollback Smoke Arms (`qsa_off`, `lmh_off`, `ple_off`)

| Arm | Env override | ok | Agg decode tok/s | Step ms | tok/slot-step |
|---|---|---|---:|---:|---:|
| `qsa_off` | `B70_QWEN4_WIDE_QSA_SLOT_ESIMD=0` | `True` | 1552.21 | 41.19 | 7.992 |
| `lmh_off` | `B70_QWEN4_DF2_WIDE_LMHEAD=0` | `True` | 1664.06 | 38.42 | 7.992 |
| `ple_off` | `B70_QWEN4_WIDE_PLE_XMX=0` | `True` | 1689.51 | 37.81 | 7.984 |

### `B70_MOE_ROUTE_STATS=1` Unique-Expert Diagnostic (`UD-Q4_K_XL (Q4G)`, `new` binary)

- **Diagnostic only (not a speed measurement):** route-stats copies each MoE layer's expert ids to the host (one sync per layer) and counts cumulative distinct experts `distinct` per `layer-steps`. Mean unique experts per MoE layer **`U = distinct / layer-steps`**. Never used for headline tok/s.
- **At `M=64`:** mean unique experts **`U = 85.412` experts/layer** over `2160` layer-steps (mean top-k/row `8.000`); weighted mean over all observed `M` values = `85.412` (observed `M`: `[64]`).

| M (verify rows) | layer-steps | pairs | distinct sum | U unique experts / layer |
|---:|---:|---:|---:|---:|
| `64` | `2160` | `1105920` | `184489` | **`85.412`** |

### `B70_PROF=1` Wide-MTP Delta (`ms/step`) — QSA Attn, DFlash-2 LM Head, PLE Key/Val and All Buckets

- **Profiled wall ms/step:** `44.130` → `36.677 ms` (delta `-7.453 ms`)
- Priority buckets not emitted in profile (marked `—`): `wide_gdn_replay, gdn_fused, gdn_conv1d`

| Bucket | Old ms/step | New ms/step | Delta ms | Delta % |
|---|---:|---:|---:|---:|
| `gdn_step` | 3.351 | 3.351 | 0.000 | 0.00% |
| `mtp_gdn_replay` | 0.028 | 0.030 | 0.002 | 7.14% |
| `wide_gdn_replay` | — | — | — | — |
| `gdn_fused` | — | — | — | — |
| `gdn_qkv_gate` | 2.315 | 2.319 | 0.004 | 0.17% |
| `gdn_out` | 1.119 | 1.117 | -0.002 | -0.18% |
| `gdn_beta_alpha` | 0.369 | 0.372 | 0.003 | 0.81% |
| `gdn_conv1d` | — | — | — | — |
| `qsa_qkv` | 0.591 | 0.590 | -0.001 | -0.17% |
| `qsa_gate_out` | 0.323 | 0.305 | -0.018 | -5.57% |
| `qsa_attn` | 5.684 | 0.825 | -4.859 | -85.49% |
| `qsa_rope_kv` | 0.538 | 0.511 | -0.027 | -5.02% |
| `hc_down_inject` | 1.235 | 1.228 | -0.007 | -0.57% |
| `hc_up` | 0.886 | 0.895 | 0.009 | 1.02% |
| `hc_combine` | 0.622 | 0.618 | -0.004 | -0.64% |
| `hc_norm` | 0.009 | 0.010 | 0.001 | 11.11% |
| `shexp_gate_up` | 0.548 | 0.541 | -0.007 | -1.28% |
| `shexp_down` | 0.365 | 0.360 | -0.005 | -1.37% |
| `ple_key_val` | 1.046 | 0.123 | -0.923 | -88.24% |
| `moe_router` | 0.459 | 0.468 | 0.009 | 1.96% |
| `moe_gate_up` | 10.312 | 10.304 | -0.008 | -0.08% |
| `moe_down` | 6.214 | 6.207 | -0.007 | -0.11% |
| `lm_head` | 1.120 | 1.120 | 0.000 | 0.00% |
| `argmax` | 0.204 | 0.204 | 0.000 | 0.00% |
| `df2_inject` | 1.209 | 1.210 | 0.001 | 0.08% |
| `df2_lm_head` | 1.818 | 0.369 | -1.449 | -79.70% |
| `df2_select` | 0.100 | 0.091 | -0.009 | -9.00% |
| `df2_topk` | 0.314 | 0.311 | -0.003 | -0.96% |
| `df2_trunk` | 2.619 | 2.593 | -0.026 | -0.99% |
| `embed_init` | 0.019 | 0.019 | 0.000 | 0.00% |
| `ple_conv_add` | 0.129 | 0.130 | 0.001 | 0.78% |
| `ple_gate_norm` | 0.018 | 0.016 | -0.002 | -11.11% |
| `ple_host_gather` | 0.030 | 0.030 | 0.000 | 0.00% |

## Stage 3 — Lossless `0-ULP` Parity (`--mode lossless --kv f16`) & Edge-Case Smokes

- Stage `ok=True` | `overall_exact=True` | `new_gpu_faults=0` | KV=`f16` (**bit-exact `0-ULP`**)

| Model | Config | Arm ok | Parity vs W41 exact | Match frac | Model ok |
|---|---|---|---|---:|---:|
| `XeBit4` | `slots=1` (4 diverse prompts) | `True` | `4/4` exact (`True`) | 1.000000 | `True` |
| `XeBit4` | `slots=8` DBlaze-FT diverse prompts | `True` | `8/8` slots exact (`True`) | 1.000000 | `True` |
| `XeBit4` | partial-accept evidence (info) | — | tok/slot-step `7.5312` (max 8) | non-full acceptance seen: `True` | — |
| `UD-Q4_K_XL` | `slots=1` (4 diverse prompts) | `True` | `4/4` exact (`True`) | 1.000000 | `True` |
| `UD-Q4_K_XL` | `slots=8` DBlaze-FT diverse prompts | `True` | `8/8` slots exact (`True`) | 1.000000 | `True` |
| `UD-Q4_K_XL` | partial-accept evidence (info) | — | tok/slot-step `7.0094` (max 8) | non-full acceptance seen: `True` | — |

### XeBit4 `slots=8` Edge-Case Smokes (on `new`)

- Smoke group `ok=True` | `clean_log=True` | `ready_kv=f16`

| Smoke | Protocol | Observed | ok |
|---|---|---|---:|
| `O mode` round-trip `Lossless(0) → Balanced(1) → Lossless(0)` | `O mode 1` → `@@OK`, `O mode 0` → `@@OK` after `R` (`@@OK`) | `exact_after_switch_back=True`, next_tok `8160` / `8160`, match_frac `1.000000` | `True` |
| `O dflash 0` plain `W` (`M_s=1` in-place wide GDN) | `O dflash 0` → `@@OK`; `W 8 ...` → `@@WTOK <8 toks> <ms>`; re-enable `O dflash 1` → `@@OK` | `128` plain-W tokens, `18.679 ms`/step, `207` `WM` tokens after re-enable | `True` |
| `WR` HostPrefixCache round-trip (`WS` N/A) | `WR` → `@@WROK <restored> <lcp_target> <ms>` + `WC` → `@@WCOK` + `WM` → `@@WMTOK` | `status=active_verified`, `wide_cache_cap=True`, MB=`256`: R1 slot 1 restored=192 0ULP=True; R2 slot 1 restored=320 0ULP=True | `True` |

- `WS` note: b70_engine.cpp has no WS command (sending it would produce @@ERR); wide host snapshot restore is WR.

## Stage 4 — `6×1` HTTP Code-Swarm Showcase (`--mode balanced --kv q8_0 --slots 8`, lossy KV)

- `ok=True` | `new_gpu_faults=0` | Baseline: `W41 baseline (/tmp/w41_b70_engine.bak)` | Clean `drop_caches` before each arm | Independent workload (no prompt priming / non-cached)

- Preset check: MODEL_PRESETS has qwen4-xebit4 and qwen4-q4kxl (no xeb_6x1_shared preset; shared_prefix is a workload kind). Added xeb_6x1_ctx16k_indep using preset qwen4-xebit4 at ctx=16384, prompt=6144, independent workload (no priming) where B1 qsa_attn scales with context.
- Only same-scenario Old-vs-New comparisons are made; v2.5 reference applies only to the `ctx=12288` / `prompt=2048` cells.

| Cell (ctx / prompt) | Metric | Ref (v2.5) | Old (W41) | New (W42) | New vs W41 | Old ok / New ok |
|---|---|---:|---:|---:|---:|---|
| `xeb_6x1_s8_df2_indep (ctx=12288, p=2048)` | `agg_output tok/s` | 1432.6 | 1729.0 | **1879.6** | +8.71% | `True / True` |
| `xeb_6x1_s8_df2_indep (ctx=12288, p=2048)` | `steady_decode tok/s` | — | 2230.5 | **2660.2** | +19.26% | `True / True` |
| `xeb_6x1_s8_df2_indep (ctx=12288, p=2048)` | `agg_prefill tok/s` | — | 28642.0 | **29127.3** | +1.69% | `True / True` |
| `xeb_6x1_s8_df2_indep (ctx=12288, p=2048)` | `ttft_p50 ms (lower is better)` | — | 2583.2 | **2577.4** | -0.22% | `True / True` |
| `xeb_6x1_s8_df2_indep (ctx=12288, p=2048)` | `vram_max GiB/card` | — | 21.817 | **21.811** | -0.03% | `True / True` |
| `q4g_6x1_s8_df2_indep (ctx=12288, p=2048)` | `agg_output tok/s` | 1399.8 | 1663.3 | **1752.7** | +5.37% | `True / True` |
| `q4g_6x1_s8_df2_indep (ctx=12288, p=2048)` | `steady_decode tok/s` | — | 2290.6 | **2483.1** | +8.40% | `True / True` |
| `q4g_6x1_s8_df2_indep (ctx=12288, p=2048)` | `agg_prefill tok/s` | — | 28573.8 | **27921.3** | -2.28% | `True / True` |
| `q4g_6x1_s8_df2_indep (ctx=12288, p=2048)` | `ttft_p50 ms (lower is better)` | — | 2667.4 | **2783.0** | +4.33% | `True / True` |
| `q4g_6x1_s8_df2_indep (ctx=12288, p=2048)` | `vram_max GiB/card` | — | 25.618 | **25.618** | +0.00% | `True / True` |
| `xeb_6x1_ctx16k_indep (ctx=16384, p=6144)` | `agg_output tok/s` | — | 931.4 | **1072.7** | +15.17% | `True / True` |
| `xeb_6x1_ctx16k_indep (ctx=16384, p=6144)` | `steady_decode tok/s` | — | 1565.3 | **2029.1** | +29.63% | `True / True` |
| `xeb_6x1_ctx16k_indep (ctx=16384, p=6144)` | `agg_prefill tok/s` | — | 33811.0 | **34586.3** | +2.29% | `True / True` |
| `xeb_6x1_ctx16k_indep (ctx=16384, p=6144)` | `ttft_p50 ms (lower is better)` | — | 6827.2 | **6967.2** | +2.05% | `True / True` |
| `xeb_6x1_ctx16k_indep (ctx=16384, p=6144)` | `vram_max GiB/card` | — | 22.143 | **22.151** | +0.04% | `True / True` |
