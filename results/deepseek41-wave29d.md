# Wave-29D — DeepSeek-V4.1-Flash-1214 `0-ULP` `WideTileKernel` (`B70_DSV41_TEAM_PIPE_FAST=1`)

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `7a6db87695b6272d1954584192b73e10779ceb1e779fc9baf2479bef1e28b424` (`233 MiB`, baseline W29C `542d4633d7e8`)
- **Build:** `6/8` `.o` reused (`mla_moe_tu.o` + `muse_tu.o` rebuilt once from rebased `bae8adccfe`), `images=62`, `kernels=5492 (+146)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 78s`, `XELPG rc=0 57s` (`0` warnings each)
- **Flag:** `B70_DSV41_TEAM_PIPE_FAST=1` (`0-ULP` bit-exact vs `TeamKernel`, Balanced/Speed-only, **`0` new `HostCacheKey` bits**, exact-`"0"` disables)
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot Lossless / `166.21 GiB` single-slot Balanced / `27.544 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity (`4/4` Lossless + `6/6` Balanced)**, `0` WARN across all runs, `C=20` coherence `20/20 OK`, `TOTAL_NEW_GPU_FAULTS=0`.

## Lever: `WideTileKernel` (`32 × 32` Output Tile/Thread, `0-ULP`)

Replaces `TeamKernel` (`32 × 16` tile/thread) with `WideTileKernel` (`32 × 32` tile/thread, `256 B` loads per DPAS instead of `384 B`, `2` DPAS in flight, exact same K-order / `dsum` / `fma` / scale / `to_half` / `store_tile`) where measured faster on Card 4 cold DRAM:
- `Q8_0_P` `wo_b` (`M=129..256`), `Q8_0_P` `shexp_gu` (`M=129..256`), `Q8_0_P` `wo_a` (`M=33..192, >256`).
- `Q6_K` `wo_b` (`M=129..256`), `Q6_K` `wo_a` (`M=129..224, >256`), `Q5_K` `shexp_gu` (`M=129..256`).

### Card-4 Cold-DRAM ABBA (`/mnt/fast-ai/tmp/w29d/tp_abba.txt`, GEMM + Quant)

| Shape | Highlights (`old → new`, speedup) |
|---|---|
| `Q8 wo_b` | `M=160: 150.4 → 132.9 µs (1.132×)`, `M=194: 172.2 → 151.3 (1.138×)`, `M=256: 185.4 → 163.5 (1.134×)` |
| `Q8 shexp` | `M=160: 95.4 → 83.9 µs (1.137×)`, `M=194: 108.0 → 95.7 (1.128×)`, `M=256: 113.6 → 100.1 (1.134×)` |
| `Q8 wo_a` | `M=40: 92.2 → 83.7 (1.102×)`, `M=128: 113.4 → 106.5 (1.064×)`, `M=160: 136.4 → 124.9 (1.093×)`, `M=384: 263.8 → 226.3 (1.166×)`, `M=487: 322.1 → 301.9 (1.067×)`, `M=512: 336.4 → 311.9 (1.079×)` |
| `Q6 wo_b` | `M=160: 161.9 → 149.2 (1.085×)`, `M=194: 188.3 → 167.1 (1.126×)`, `M=256: 209.1 → 176.7 (1.183×)` |
| `Q6 wo_a` | `M=128: 120.5 → 114.2 (1.055×)`, `M=160: 134.5 → 128.0 (1.051×)`, `M=194: 156.7 → 147.0 (1.066×)`, `M=384: 255.3 → 235.2 (1.085×)`, `M=487: 326.1 → 295.6 (1.103×)`, `M=512: 331.2 → 302.6 (1.094×)` |
| `Q5 shexp` | `M=160: 100.2 → 85.2 (1.176×)`, `M=194: 115.7 → 99.5 (1.162×)`, `M=256: 118.1 → 102.5 (1.152×)` |

## Dual Read-Only Audits & Card-4 Re-Verification

- **Carbon Pro `91ddf683`:** **`GO`** (`0 P0 / 0 P1 / 4 P2`)
- **Codex Astra 6.3 `high` (`ASTRA_W29D_RC=0`, `228s`):** **`GO`** (`0 P0 / 0 P1 / 5 P2`)
- Folded all clean P2s (`static_assert` hardening & comment in `deepseek41_q8p_int8_fast.hpp`, `M <= 224` clarity in `deepseek41_q6k5k_int8_fast.hpp`, and explicit headers, `W=552`, exact env assertion, `192/193/224/225`, full zeroed `xh` rows, and mode/filter checks in `test_w29d_dsv41_team_pipe_gpu.cpp`).
- **Card-4 / Host Checks:** `15/15` `WideTileKernel` `.ze_info` `grf=128 spill=0 priv=0 tb=0`; `tp_skip` (`B70_SHARED_HOST_ONLY -Werror`) `SKIPPED`; `tp_v2 gate` default `1`: **`OK team pipe: 194 cases, 0 failed`**; `=0`: **`OK team pipe: 194 cases, 0 failed`**; `TOTAL_NEW_GPU_FAULTS=0`.

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W29D=0 | W29D=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | **`4/4` exact** | `0-ULP` (`team_pipe_fast=0`, `VRAM=165.98 GiB`) |
| Balanced parity (`code/math/prose/P2048/P4096/P8192`) | — | **`6/6` exact** | `0-ULP` (`team_pipe_fast=1`, `VRAM=166.21 GiB`) |
| `canon_mean` (Balanced ABBA) | `99.90` | **`99.94`** | `+0.04%` |
| `P2048` (Balanced ABBA) | `1,761.07` | **`1,765.98`** | **`+0.28%`** (`-3.23 ms`) |
| `P4096` (Balanced ABBA) | `1,915.33` | **`1,924.03`** | **`+0.45%`** (`-9.65 ms`, peak **`1,924.97` ATH**) |
| `P8192` (Balanced ABBA) | `2,209.52` | **`2,220.98`** | **`+0.52%`** (`-19.14 ms`, peak **`2,221.56` ATH**) |
| `ep_prof_P4096` | `1,799.04` | **`1,802.04`** | `+0.17%` |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w29d_s32_off` vs `w29d_s32_on`)

| Workload | C | Off Toks / Wall (s) | On Toks / Wall (s) | Off / On Out | Off / On Steady | Off / On PF | Off / On RPM | Off / On ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `4096 / 29.772` | `4096 / 29.816` | `137.58 / 137.38` | `210.24 / 209.87` | `1565.55 / 1563.26` | `32.24 / 32.20` | `45.86/47.63 / 45.94/`**`47.45`** |
| `independent` | 32 | `8192 / 49.040` | **`8192 / 48.864`** | `167.05 / `**`167.65 (+0.36% ATH)** | `275.93 / `**`277.22 (ATH)** | `1562.33 / `**`1569.48 (ATH)** | `39.15 / `**`39.29 (ATH)** | `47.65/197.56 / `**`47.62/196.53`** |
| `shared_prefix` | 16 | `4096 / 15.331` | **`4096 / 15.306`** | `267.18 / `**`267.60 (ATH)** | `284.51 / `**`284.98 (ATH)** | `6711.54 / `**`6745.58 (ATH)** | `62.62 / `**`62.72 (ATH)** | `45.79/47.08 / `**`45.76/47.07 (ATH)** |
| `shared_prefix` | 32 | `7769 / 18.505` | **`7888 / 18.505`** | `419.83 / `**`426.27 (+1.53%)** | `440.27 / `**`446.92 (+1.51%)** | `6805.48 / `**`6844.29 (ATH)** | `103.76 / 103.76` | `46.95/183.36 / 47.01/`**`181.39`** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29C (`16,923` tok) | W29D (`17,117` tok) | Delta |
|---|---:|---:|---:|
| **`wo_ab_s`** | `2.495353 s` | **`2.456320 s`** | **`-39.0 ms (-1.56%)`** |
| `hc_norm_s` | `1.448348 s` | **`1.425420 s`** | `-22.9 ms` |
| `commit_src_s` | `0.110635 s` | `0.111468 s` | `+0.8 ms` |
| `mla_attn_s` | `2.205748 s` | `2.216716 s` | `+11.0 ms` |
| `qkv_proj_s` | `1.989744 s` | `1.999526 s` | `+9.8 ms` |
| `ep_moe_s` | `10.019991 s` | `10.133403 s` | `+113.4 ms` (+194 tok) |
| `bprof Out / Steady` | `394.52 / 412.37` | **`403.16 / 421.70`** | **`+2.19% / +2.26%`** |
