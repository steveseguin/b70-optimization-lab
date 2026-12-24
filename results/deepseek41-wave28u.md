# Wave-28U — DeepSeek-V4.1-Flash-1214 `0-ULP` `route_topk` + `try_router` + `WideDirectH64Kernel`

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `4c9d28ceec6bc8e9ddf4e7afe38cd094adbdafe2300eafc39f35d9a0eaef4937` (baseline W28T `dff3ada70ad0...`, `226 MiB`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5301 (+2 vs W28T)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Changes (all `0-ULP` bit-exact, `0 B` extra VRAM, no `HostCacheKey` bit needed):**
  - `B70_DSV41_ROUTE_TOPK_FAST=1` (`deepseek41_f32_fast.hpp`): 1 SG16 subgroup/token, zero WG barriers/SLM, native-math candidate filter with exact `log1p/sqrt` only on top-6 candidates (exact fallback on NaN/`|x|>1024`/`>16` candidates). Card-4: `1.27–1.32×` (`M<=64`), `3.37×` (`M=128`), `5.29×` (`M=256`), **`8.65×` (`M=512`, warm `10.1×`)**.
  - `try_router` (`deepseek41_f32_fast.hpp`, same `S`/`Two` sum order): tuned configs for `M=13..32` (`<1,1,2,2,32,3,true,2,1,true>`, `1.03–1.17×`) and `M=65..256` (`1.03–1.22×`).
  - `B70_DSV41_MLA_WIDE_H64=1` (`deepseek41_mla_int8_fast.hpp`): 1× 64-thread WG/token wide MLA (`M=17..32`, INT8 `wo_a` rows) with next-step prefetch. Card-4: `1.00–1.03×` (`M=17..21`), `1.08–1.12×` (`M=22..31`), **`1.18–1.19×` (`M=32`, `-18.5 µs/block`)**.
- **Files:** `arcane/src/models/deepseek41_{f32_fast,mla_int8_fast,graph}.hpp` (zero edits to `arcane/include/**` or `model_factories.hpp`).

## Audits & Pre-Build Qualification
- **Carbon Pro (`596169b1`):** `GO` (`0 P0, 0 P1, 3 minor P2`).
- **Codex Astra 6.3 `high` (`task-111881`):** `0 P0, 1 P1, 3 P2` (`Router` PASS, `WideDirectH64Kernel` PASS across 65,664 combinations; `Top-6` proof verified, P1 requested production-matched `SIMD16 + per_source` qualification).
- **Closed pre-build:**
  - Ran `SIMD16 + per_source` exhaustive **`2^32` FP32 `x<=1024`** sweep on Card 4 (`/mnt/fast-ai/tmp/w28u/tf_sg16`): **`max=2.441406250e-04 (0x1p-12)`**, `x>-4_max=1.907348633e-06 (0x1p-19)`, `gt_4e4=0`, `gt_1e3=0`, `grf=128 spill=0 priv=0 tb=0`, `BAD []`, `try_router overflow_accepted=0`.
  - Folded overflow-safe `disjoint` check in `launch()`, `uint32_t chosen[K]{}`, and guarded `route_topk_fast_` startup log under `B70_XE_LPG`/`B70_SHARED_HOST_ONLY`.
- **Syntax:** `BMG rc=0 (76s, 0w)`, `Xe-LPG rc=0 (56s, 0w)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` errors)
- **`10/10` exact `0-ULP` parity:** Lossless `4/4 True`, Balanced `6/6 True`.
- **`C=20` wide coherence:** `20/20 OK (bad=[])`.
- **Balanced ABBA (`W28U=0 → 1`; note `try_router` is active in both):**
  - `canon_mean`: `93.03 → 93.22 tok/s` (`+0.20%`, vs W28T `93.05`)
  - `P2048`: `1,707.15 → 1,724.07 tok/s` (**`+0.99%`**, `1199.66 → 1187.89 ms`)
  - `P4096`: `1,848.15 → 1,862.66 tok/s` (**`+0.78%`**, `2216.26 → 2199.01 ms`)
  - `P8192`: `2,138.02 → 2,153.52 tok/s` (**`+0.72%`, peak `2,154.42 tok/s` ATH!**)

### Live `1×6 s32` Code-Swarm (Peak `27.543 GiB`/card)
| Workload | C | W28T `on` | W28U `off` (`try_router`) | **W28U `on`** | vs W28T |
|---|---:|---:|---:|---:|---:|
| `independent` | 16 | 133.2 / 1,522.1 PF | 133.5 / 1,524.7 PF | **134.2 / 1,537.4 PF** | **+0.75% / +1.01%** |
| `independent` | 32 | 159.6 / 1,518.3 PF | 159.8 / 1,520.2 PF | **161.1 / 1,530.3 PF** (`260.2` steady) | **+0.94% / +0.79%** |
| `shared_prefix` | 16 | 259.0 / 6,540.4 PF | 259.0 / 6,553.8 PF | **259.3 / 6,566.4 PF** (`60.8` rpm) | **+0.12% / +0.40%** |
| `shared_prefix` | 32 | 402.6 / 6,543.9 PF | 405.5 / 6,544.0 PF | **413.3 / 6,589.9 PF** (`432.3` steady, `96.9` rpm) | **+2.66% / +0.70%** |

## Updated `s32` `shared_prefix C=32` `BLOCK_PROFILE` (`23.848 s`, `355` chunks, `17,100` tok)
- `ep_moe_s=10.347s (43.4%)`, `wo_ab_s=2.504s (10.5%)`, `mla_attn_s=2.167s (9.1%)`, `qkv_proj_s=2.151s (9.0%)`, `shexp_s=2.073s (8.7%)`, `hc_norm_s=1.463s (6.1%)`, `handoff_engram_s=0.933s (3.9%)`, `select_topk_s=0.816s (3.4%)`, `router_top6_s=0.478s (2.0%)`, `commit_src_s=0.471s (2.0%)`, `head_s=0.440s (1.8%)`, `Engram wait 221.370 / 0.218 ms`.
