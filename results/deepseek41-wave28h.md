# Wave-28H — DeepSeek-V4.1-Flash-1214 `hc_norm_s` Single-Pass Fusion (`M = 13..159`)

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `77bc10e940a9da52a7cb90a7fad589d453ae9c3a3fa6866da036bee9cf150c56` (baseline `ee7f079881f8...`, `221 MiB`, `850 s`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5242 (+2)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_HC_FAST=1` (stacked with `Q8P=1`, `MOE=1`, `Q6K5K=1`, `IQ2S=1`, `MLA_FAST=1`; `=0` restores exact Wave-28G behavior; `0 B` extra VRAM, reuses `rk.q`)
- **Files:** `arcane/src/models/deepseek41_hc_fast.hpp` (new), `arcane/src/models/deepseek41_graph.hpp` (`+55/-10`, zero edits to `arcane/include/**` or `model_factories.hpp`)

## Design & Card-4 Results
- Fuses `PostCombineCollapseRmsNorm` + `Mix` (`24` dots) into 2 launches (`SliceKernel` ESIMD + `SliceNormMix` SPMD) instead of 4 for `M = 13..159`, both `attn → ffn` and `ffn → next_attn` (`attn_mixed` skips next block's mix when fused), and steps aside from `try_ep_hc` at `M = 32` (`1.21–1.23×` on Card 4).
- Card-4 `0/1/1/0` ABBA (`grf=128`, `0` spill/priv/tb, `streams`/`cur` **memcmp-equal**, `pre`/`post`/`comb` `relL2 <= 2.4e-7`): `M=13` `1.34×`, `M=17` `1.42×`, `M=21` `1.32×`, `M=24` `1.38×`, `M=28` **`1.52×`**, `M=32` **`1.47×`**, `M=64` `1.30×`, `M=128` `1.12×`.
- `M >= 160` honestly kept the shipped `MixSinglePass` pair (3 prototypes measured `0.76–1.05×`).

## Dual First-Pass `GO` Audits
- **Codex Astra 6.3 `high`:** `GO` (`0 P0, 0 P1, 1 P2` — moved `#include "xe2_dsv41_hc.hpp"` inside platform guard pre-build).
- **Carbon Pro `25e50e6d`:** `GO` (`0 P0, 0 P1, 3 minor P2 notes`).
- Sequential `-fsyntax-only`: `BMG rc=0 (74s, 0 warnings)`, `XELPG rc=0 (56s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`)

### Lossless `0-ULP` Parity (`HC_FAST=0` vs `=1`)
- `code`: **EXACT** (`63.26 / 63.30`), `math`: **EXACT** (`85.67 / 85.57`), `prose`: **EXACT** (`52.98 / 52.99`), `P2048`: **EXACT** (`330.72 / 329.22`).

### Stacked Balanced `0/1/1/0` ABBA (`slots=1`)
- `canon_mean`: `89.85 → 94.23` (`1.0488×`; coherent outputs — `code out=36` ended cleanly after spec, `math` cleaner than baseline)
- `P2112` (`M=64` tail): `1,291.90 →` **`1,288.13 ms` (`1,634.8 → 1,639.6 tok/s`, `+0.29%`)**
- `P2048 / P4096 / P8192`: `1,646.5 / 1,762.3 / 2,041.6 tok/s` (flat as expected; all chunks `M=512`).

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.487 GiB`/card, `err=0`, `faults=0`)
| Workload | C | `HC_FAST=0` Out / Steady / PF | `HC_FAST=1` Out / Steady / PF | Out Δ | ITL p50/p95 |
|---|---:|---:|---:|---:|---:|
| `independent` | 16 | `124.5 / 186.5 / 1,458.3` | **`124.9 / 187.6 / 1,456.4`** | **`+0.3%`** | `53.3/54.8 → 52.8/54.0` |
| `independent` | 32 | `143.7 / 224.4 / 1,449.6` | **`144.4 / 224.2 / 1,452.1`** | **`+0.5%`** | `69.0/231.7 → 68.2/230.1` |
| `shared_prefix` | 16 | `233.2 / 247.5 / 5,966.3` | **`235.1 / 249.5 / 5,965.9`** | **`+0.8%`** | `53.0/54.3 → 52.4/53.6` |
| `shared_prefix` | 32 | `331.4 / 344.2 / 5,856.2` | **`334.6 / 347.8 / 5,871.3`** | **`+1.0%`** | `68.4/215.6 → 67.5/215.2` |

### `s32` `BLOCK_PROFILE` (`HC_FAST=1`, `464` chunks / `66,288` tok / `59.946 s` forward vs W28G `463` / `66,288` / `60.134 s`)
- **`hc_norm_s`: `4.241682 → 3.991345 s` (`-250.3 ms`, `-5.90%`)**; `ep_moe_s`: `25.0445 → 25.0602 s` (`+15.7 ms`); **`hc_norm_s + ep_moe_s` net `-234.7 ms`**.
- Remaining buckets: `ep_moe_s=25.060`, `mla_attn_s=8.805`, `wo_ab_s=5.265`, `hc_norm_s=3.991`, `qkv_proj_s=3.914`, `shexp_s=3.687`, `handoff_engram_s=3.479`, `router_top6_s=2.116`, `select_topk_s=1.861`, `head_s=1.163`, `commit_src_s=0.600`.

## Cumulative Gain (W28B + C + E + F + G + H vs Wave-28A Baseline)
- `shared_prefix C=32`: `259.7 →` **`334.6 tok/s` (`+28.8%`, `347.8` steady ATH)**, PF `4,279.4 →` **`5,871.3 tok/s` (`+37.2%`)**
- `independent C=32`: `116.3 →` **`144.4 tok/s` (`+24.2%`, `224.2` steady)**, PF `1,167.8 →` **`1,452.1 tok/s` (`+24.3%`)**
- `P8192` prefill: `1,666.2 →` **`2,041.6 tok/s` (`+22.5%`)**
