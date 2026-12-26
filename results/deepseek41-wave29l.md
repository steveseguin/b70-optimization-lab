# Wave-29L — DeepSeek-V4.1-Flash-1214 `0-ULP` Paired `DualSh` Fusion + Vectorized `SwiGluF16Kernel` (`B70_DSV41_DUAL_SH_FUSE=1`, `0` New `HostCacheKey` Bits)

- **Date (UTC):** 2026-12-25 / 2026-12-26
- **Binary SHA-256:** `d2e9db9e87787080b9eedf5c1aca864883c2b40ceaa1885067b73289ab052165` (`241 MiB`, baseline W29K `9f871daee86e6d498bdec8ed5f5c56132d2905625085710aacd1b7f3ed50ba4f`, backup `/tmp/w29k_b70_engine.bak`)
- **Build:** `mla_moe_tu.o` + `muse_tu.o` rebuilt (`muse_tu.o` had no stamp; `6/8` reused), `images=63`, `kernels=5712 (+13)`, `spills=6`, `priv=21`, `tb=33`, **`new_or_changed=[]`**
- **Syntax:** `BMG rc=0` (`80s`, `0` warnings), `XELPG rc=0` (`56s`, `0` warnings)
- **Flag:** `B70_DSV41_DUAL_SH_FUSE=1` (Balanced/Speed only, `0` in Lossless, exact-`"0"` disables, **`0` new `HostCacheKey` bits** [next free: **`24`**], `0 B` extra VRAM)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity** (`4/4` Lossless + `6/6` Balanced across ALL 4 arms), `ll_banner_dual_sh_zero=True`, `bal_banner_ok=True`, **`0` WARN** across all 13 runs, **`C=20` coherence `20/20 OK`**, **`165.98 GiB` LL / `166.21 GiB` Bal / `161.66 GiB` s32 `spec=none` (`0 B` extra)**, **`TOTAL_NEW_GPU_FAULTS=0`**.
- **Decision:** **KEEP `B70_DSV41_DUAL_SH_FUSE=1` default-ON** (`0-ULP`, `0 B` VRAM, `0` new cache-key bits, clean new `slots=1` ATHs across `P2048`/`P4096`/`P8192`/`canon_mean`). **Key architectural lesson:** `s32` runs predominantly `M=32` decode + `M=512` prefill, and `ep_early_shexp=1` already hides `M <= 127` `shexp` behind `experts_wait` / `router_d2h` — pivot **Wave-29M** strictly onto non-overlapped critical-path buckets (`ep_moe_s=9.45s`, `wo_ab_s=2.45s`, `qkv_proj_s=2.00s`, `mla_attn_s=1.98s`, `hc_norm_s=1.42s`) at `M=32`, `M=512`, and `M=6`.

## Shipped Design (`deepseek41_q8p_int8_fast.hpp`, `deepseek41_graph.hpp`)

- Fuses `Q8_0_P` `sh_gate + sh_up + clamped SwiGLU -> FP16` in one launch (`DualShTeamKernel`), preserving exact K order, `exp_spmd`, IEEE div, clamp, and FP16 RTE:
  - `DualShTeamKernel<Q8Tiles, 4, 1, 128>` (`M=33..128`): `grf=128 slm=32768 spill=0 priv=0 scratch=0`
  - `DualShTeamKernel<Q8Tiles, 8, 2, 128>` (`M=129..256`): `grf=128 slm=32768 spill=0 priv=0 scratch=0`
  - `SwiGluF16Kernel` (vectorized 256-elem/thread FP16 SwiGLU + optional `block_sum`, `Q8_0_P M>256` & `Q5_K M>=96`): `grf=128 slm=0 spill=0 priv=0 scratch=0`
- **Zero-VRAM aliasing swap:** quantized input rows `r` move into `rk.sh_g` (`9216*M B`, worst-case `5248 <= 9216` even at `M=1`) and FP16 SwiGLU writes directly to `rk.sh_a`.
- Card-4 cold-DRAM ABBA (quantization included):
  - `Q8_0_P M=33..128`: **`1.081–1.108×`** (`66.8→60.2 µs @33`, `65.3→60.0 @64`, `72.9→67.3 @128`)
  - `Q8_0_P M=129..256`: **`1.042–1.081×`** (`93.4→86.4 µs @129`, `104.1→99.8 @256`)
  - `SwiGluF16Kernel` (`Q8_0_P M>256`, `Q5_K M>=96`): **`1.022–1.056×`** (`227.0→215.0 µs @512`)
  - Rejected: `Q5_K` fusion (`0.49–1.01×`), `Q8_0_P M=17..32` (`1.00–1.01×`, `WK=8` `0.92–0.93×`), 2-way K split (changes bits for only `2–3 µs`/layer).

## Dual Audits

- **Codex Astra 6.3 `high` (`task-115276`):** **`GO`** (`0 P0 / 0 P1 / 4 P2`). Verified bit `24` free, banner `163/163` exact, bounds/aliasing/barriers/arithmetic clean, and confirmed `private_kernels=2`/`thread_buffer_kernels=2` in standalone `live_t2` belonged exclusively to the test's FP64 `exact()` lambda.
- **Gemini 4 Carbon Pro (`e10ed86a`):** **`GO`** (`0 P0 / 0 P1 / 5 P2`). Independently confirmed all checks clean and full-engine `.ze_info` verified below.
- Non-blocking P2 follow-ups noted: `DualShTeamKernel` `static_assert` adding `F::UK % 32 == 0 && KC % F::UK == 0`, strict NaN-payload test equality, guarded aliased scratch test, and documenting `try_swiglu_f16_fast` eligibility across FP32 inputs.
- Card-4 gate: **`OK w29l dual_sh: 848 cases, 0 failed`** (`relL2` vs FP64 `~1.02e-2`, `0` faults).

## Live `6× B70 EP=6` `slots=1` ABBA (`10/10` Exact `0-ULP`)

| Metric | `off (dual_sh=0)` ABBA | `on (dual_sh=1)` ABBA | Delta (`on` vs `off`) |
|---|---:|---:|---:|
| Lossless `P2048` | `338.55` (`6049.3 ms`) | `338.84` (`6044.1 ms`) | `+0.09%` (`dual_sh_fuse=0`) |
| **Balanced `canon_mean`** | `100.50` | **`100.57`** | **`+0.07%`** |
| **Balanced `P2048`** | `1,883.97` (`1087.1 ms`) | **`1,886.71` (`1085.5 ms`, ATH!)** | **`+0.15%` (`-1.58 ms`)** |
| **Balanced `P4096`** | `2,038.33` (`2009.5 ms`) | **`2,041.07` (`2006.8 ms`, ATH!)** | **`+0.13%` (`-2.69 ms`)** |
| **Balanced `P8192`** | `2,336.10` (`3506.7 ms`) | **`2,338.51` (`3503.1 ms`, ATH!)** | **`+0.10%` (`-3.61 ms`)** |
| `ep_prof_P4096` | `1,907.15` (`d2h 1.262s`, `enq 0.663s`, `wait 0.786s`) | `1,882.53` (`d2h 1.255s`, `enq 0.662s`, `wait 0.788s`) | noisy under `EP_PROFILE=1` |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm ABBA (`C=32`)

| Workload | Arm | Wall (s) | Out | Steady | PF | RPM | TTFT p50/p95 (ms) | ITL p50/p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `shared_prefix` | `off` avg (`a,a2`) | `17.874` | `450.3` | `471.6` | `7,157.2` | `107.42` | `3518/6065` | `45.6/174.2` |
| `shared_prefix` | `on` avg (`b1,b2`) | `17.903 (+28.5 ms)` | `450.1` | `471.9` | `7,135.8` | `107.25` | `3538/6090` | `45.6/174.3` |
| `independent` | `off` | `46.558` | `176.0` | `285.2` | `1,656.0` | `41.24` | `32029/34678` | `46.1/187.0` |
| `independent` | `on` | `46.563 (+5.0 ms)` | `175.9` | `285.1` | `1,655.9` | `41.23` | `32027/34678` | `46.0/186.6` |

*(The `+28.5 ms` `shared_prefix` delta is within run-to-run variance: `off` spread `37.4 ms`, `on` spread `78.0 ms`. Because `s32` runs predominantly `M=32` decode and `M=512` prefill, and `ep_early_shexp=1` overlaps `M<=127` `shexp` behind `experts_wait` / `router_d2h`, `DualShTeamKernel` rarely lies on the live `s32` critical path.)*

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29K (`16,867` tok) | W29L (`17,222` tok) | Notes |
|---|---:|---:|---|
| `ep_moe_s` | `9.385014 s` | `9.452865 s` | **48.3% — primary W29M target** |
| `wo_ab_s` | `2.458140 s` | `2.454603 s` | **12.5%** |
| `shexp_s` | `2.042918 s` (`121.12 µs/tok`) | `2.059256 s` (`119.57 µs/tok`) | **`-1.28%/tok`** (overlapped `M<=127`) |
| `qkv_proj_s` | `1.998765 s` | `2.003300 s` | **10.2%** |
| `mla_attn_s` | `1.979460 s` | `1.979870 s` | **10.1%** |
| `hc_norm_s` | `1.431813 s` | `1.415080 s` | **7.2%** |
| `handoff_engram_s` | `0.922043 s` | `0.915200 s` | `4.7%` |
| `router_top6_s` | `0.470838 s` | `0.470533 s` | `2.4%` |
| `head_s` | `0.436155 s` | `0.438228 s` | `2.2%` |
| `select_topk_s` | `0.420776 s` | `0.422463 s` | `2.2%` |
| `commit_src_s` | `0.111639 s` | `0.111554 s` | `0.6%` |
