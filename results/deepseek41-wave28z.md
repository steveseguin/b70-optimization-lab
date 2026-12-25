# Wave-28Z — DeepSeek-V4.1-Flash-1214 `0-ULP` Owner-Side INT8 Pre-Export + `Q6/Q5::unit` `TeamKernel::stage`

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `795f91874595fb0f0ca2c3b9ab365fb8ee050f685045b6f00632eb63720f5224` (`228 MiB`, baseline W28Y `f24f06ef2ac9`)
- **Build:** 1-TU (`mla_moe_tu.o` only, `7/8` reused), `images=62`, `kernels=5333 (+23)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 77s`, `XELPG rc=0 57s` (`0` warnings each)
- **Flags:** `B70_DSV41_EP_PREEXPORT_I8=1` (`0-ULP`, `0` new `HostCacheKey` bits), `B70_DSV41_Q6K5K_UNIT_STAGE=1` (`0-ULP`, `0` new `HostCacheKey` bits).
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot Lossless / `166.21 GiB` single-slot Balanced / `27.544 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity (`4/4` Lossless + `6/6` Balanced)**, `0` WARN across all runs, `C=20` coherence `20/20 OK`, `TOTAL_NEW_GPU_FAULTS=0`.

## Levers

1. **Owner-side INT8 pre-export (`B70_DSV41_EP_PREEXPORT_I8=1`):** Owner `ExportKernel` writes `6,400 B/row` (`20 × [int8[256] + scale[8] + sum[16]]`) plus `x_hf` at `M × 6,400` inside existing `off_norm_x_[ph]` (`16,640 <= 20,480 B/row`), cutting peer P2P pull `-37.5%` and skipping peer `QuantKernel` submits.
2. **Half-unit / shape-tuned `TeamKernel::stage` (`B70_DSV41_Q6K5K_UNIT_STAGE=1`):** Adds `64 K` half-unit and shape-tuned `32/64/128 K` staging for `Q6_K`/`Q5_K` INT8 dense projections (`wo_b`, `engram_kv`, `shexp`, `wqb_rope`, `dual_qkv`, `wo_a`).

## Audits & Fixes Folded

- **Carbon Pro `187f1c44`:** `GO` (`0/0/5 P2`).
- **Codex Astra 6.3 `high` (`task-112701`):** `FIX-FIRST` (`0/1/4 P2`, `15,888` staging destinations across `1,488` steps verified). Folded:
  - **P1:** `deepseek41_moe_int8_fast.hpp:1282-1286` — check `legacy_x_bytes + act_q_bytes > scratch_bytes` so token mode keeps Wave-28Y's exact scratch eligibility under the same `HostCacheKey`.
  - **P2:** `deepseek41_q6k5k_int8_fast.hpp:482-492` — replaced `std::atoi(e)` UB with exact `"0"` string check and clarified `unit_stage()` = `64`/`128` in-code override.
  - **P2:** `deepseek41_graph.hpp:4266` — startup log now reports `int(ep_comm && ep_comm->preexport_i8_enabled() && ep_fp16_pull_ && ...)`.
  - **P2:** `test_w28z_dsv41_ep_tokrows_gpu.cpp` — added `_WIN32` `_putenv_s` guard and fixed `compared += (M > 1 ? 6 : 5)` (`696` exchanges).

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W28Z=0 | W28Z=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | `4/4` exact | `0-ULP` |
| Balanced parity (`code/math/prose/P2048/P4096/P8192`) | — | `6/6` exact | `0-ULP` |
| `canon_mean` (Balanced ABBA) | `92.38` | `92.18` | `-0.22%` |
| `P2048` (Balanced ABBA) | `1,766.51` | `1,754.64` | `-0.67%` (`b1=1,763.53`, `b2=1,745.75`) |
| `P4096` (Balanced ABBA) | `1,906.57` | **`1,910.14`** | **`+0.19%` (peak `1,915.63` ATH)** |
| `P8192` (Balanced ABBA) | `2,203.90` | **`2,207.65`** | **`+0.17%` (peak `2,208.32` ATH)** |
| `ep_prof_P4096` (Balanced) | `1,774.79` | **`1,802.61`** | **`+1.57%` (`dispatch_enq 0.705→0.660 s [-45 ms]`, `experts_wait 0.836→0.827 s [-9 ms]`)** |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w28z_s32_off` vs `w28z_s32_on`)

| Workload | C | Off Toks / Wall (s) | On Toks / Wall (s) | Off / On Out | Off / On Steady | Off / On PF | Off / On RPM | Off / On ITL p50/p95 (ms) | Off / On TTFT p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `4096 / 30.039` | **`4096 / 29.993`** | `136.4 / `**`136.6`** | `210.9 / 208.2` | `1563.0 / `**`1570.0 (ATH)** | `32.0 / `**`32.0`** | `46.9/48.6 / 47.1/48.4` | `16844 / `**`16797`** |
| `independent` | 32 | `8192 / 49.759` | **`8192 / 49.737`** | `164.6 / `**`164.7`** | `266.8 / `**`267.1`** | `1559.2 / 1557.0` | `38.6 / 38.6` | `50.3/200.5 / `**`49.9**`/205.8` | `34421 / `**`33936 (-485)** |
| `shared_prefix` | 16 | `4096 / 15.566` | `4096 / 15.578` | `263.1 / 262.9` | `279.9 / 279.6` | `6657.4 / `**`6721.1 (ATH)** | `61.7 / 61.6` | `46.6/47.8 / 46.8/48.3` | `2332 / `**`2305`** |
| `shared_prefix` | 32 | `7988 / 19.271` | **`8004 / 19.156`** | `414.5 / `**`417.8 (+0.80%)`** | `433.9 / `**`437.7 (+0.89% ATH)** | `6705.3 / `**`6743.7 (+0.57% ATH)** | `99.6 / `**`100.2 (+0.60%)`** | `49.7/186.6 / `**`49.4/185.0`** | `3784 / 3784` |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W28Y (`16,986` tok) | W28Z (`17,025` tok, `+39`) | Delta |
|---|---:|---:|---:|
| **`ep_moe_s`** | `10.257748 s` | **`10.104970 s`** | **`-152.8 ms (-1.49%)`** |
| **`wo_ab_s`** | `2.515372 s` | **`2.493981 s`** | **`-21.4 ms (-0.85%)`** |
| **`qkv_proj_s`** | `2.030023 s` | **`2.020892 s`** | **`-9.1 ms (-0.45%)`** |
| `head_s` | `0.442571 s` | **`0.438293 s`** | `-4.3 ms` |
| `handoff_engram_s` | `0.813846 s` | `0.908418 s` | `+94.6 ms` (NVMe/overlap band; W28X `0.927 s`) |
| `Out / Steady / RPM / ITL p50` | `384.5 / 401.4 / 92.8 / 54.7 ms` | **`387.4 / 404.4 / 93.1 / 54.2 ms`** | `+0.75%` / `+0.75%` / `+0.3` / `-0.5 ms` |
