# Wave-28M — DeepSeek-V4.1-Flash-1214 Wide Fused MLA→INT8 `wo_a` + `Q6_K` Ragged Unlock + Dense Wave-Fill

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `6ed80787affd70b464bfee4c9e8b1c5a44ea128151d9f6351587417a82172fc6` (baseline `eb3e9db70a8e...`, `223 MiB`, `7/8` reused, `mla_moe_tu.o` only)
- **`.ze_info`:** `images=62`, `kernels=5279 (+10)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]` (covers `ROPE=true` `wqb_rope` kernels as well)
- **Flags:** `B70_DSV41_WOA_FUSE=1`, `B70_DSV41_DENSE_V2=1` (both default ON; `=0` restores exact pre-28M routes; `0 B` extra permanent VRAM; both mixed into `HostCacheKey`)
- **Files:** `arcane/src/models/deepseek41_{graph,mla_int8_fast,q6k5k_int8_fast,q8p_int8_fast}.hpp` — zero edits to `arcane/include/**` or `model_factories.hpp`

## Design & Card-4 ABBA (`/mnt/fast-ai/tmp/w28m/`)
- **Shipped:**
  1. Wide `M=17..32` fused `MLA → INT8 wo_a` rows (`25%` of `rk.attn`, no separate quant pass) + `Split<4,2>` across all 40 layers: **`1.137–1.154×` Q8_0_P** (`MLA 1.174–1.219×`), **`1.481–1.733×` Q6_K** (`MLA 1.610–1.912×`).
  2. Ragged prefill `Q6_K` (`13/40` layers) FP16 one-wave MLA unlock for all `M >= 17`: **`1.152–1.349×`** (`M=274`: `1,450.8 → 1,075.3 µs`).
  3. Dense `Q6_K`/`Q5_K` wave-fill (`M=17..64`, `wo_a` to `128`): `Q6 dual_qkv 1.035–1.143×`, `Q6 wo_b 1.037–1.168×`, `Q6 wqb_rope 1.038–1.102×`, `Q5 shexp_gu 1.077–1.234×`, `Q6 wo_a 1.067–1.366×`.
- **Honestly dropped:** ragged prefill INT8 fusion (`0.93–1.00×`), `Q8_0_P` dense wave-fill (bandwidth-bound), and `Team<4,2>` on `Q8_0_P wo_a` (`0.55–0.83×`).
- **Edge & accuracy:** `31/31` edge `fails=0`, `err fails=0`, `denseerr fails=0`, **`0` Card-4 faults**.

## Dual Audits, Fixes & Syntax
- **Codex Astra 6.3 `high` (`-s read-only`) & Carbon Pro (`a17c71ab`):** both `FIX-FIRST` on the exact same `0` P0 / `1` P1 bug (`WideWholeWoaInt8Kernel` `k.topk` null-ptr arithmetic when `sel == 0`, fixed to `sel ? k.topk + size_t(m) * at::kTopK : nullptr`). Also fixed wrap check order in `try_attend_wide_woa_int8`, `M <= (1 << 20)` in `can_pack_woa_q6k_int8`, and direct `#include`s (`<bit>`, `<cstddef>`, `<cstdint>`, `<limits>`, `<type_traits>`). Logged Astra's pre-existing Speed-mode `HostCacheKey` delta P2 (`deepseek41_graph.hpp:8615–8617`) for follow-up.
- Sequential `-fsyntax-only`: `BMG rc=0 (75 s, 0 warnings)`, `Xe-LPG rc=0 (55 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`)
- **`LOSSLESS_PARITY` (`WOA_FUSE/DENSE_V2 = 0` vs `= 1`):** `code`, `math`, `prose`, `P2048` all **EXACT** (`0-ULP`, `0` WARN).
- **Wide `C=20` `Q8_0_P wo_a` coherence check (`slots=32`):** **`20/20` OK**, `bad=[]` (verified prime function, `17 × 23 = 391`, HTTP/2 multiplexing explanation).
- **`slots=1` Balanced `0/1/1/0` ABBA:** `canon_mean 82.71→86.13 (+4.14%)`, `P2048/P4096/P8192 = 1,681.2 / 1,813.9 / 2,095.9` (`1.0002/1.0009/1.0009×`).

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.542 GiB`/card, `err=0`, `faults=0`)
| Workload | C | `OFF` Out / Steady / PF | `ON` Out / Steady / PF | Out Δ | ITL p50/p95 | Req/min |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `129.7 / 199.3 / 1,500.6` | `129.6 / 195.8 / 1,500.1` | `-0.1%` | `50.1/51.5 → 50.2/51.7` | `30.4 → 30.4` |
| `independent` | 32 | `154.1 / 247.9 / 1,495.1` | **`156.6 / 251.8 / 1,499.4`** | **`+1.6%` (`+1.6%` steady ATH!)** | **`57.9/211.4 → 54.8/206.4`** | **`36.1 → 36.7`** |
| `shared_prefix` | 16 | `247.1 / 262.6 / 6,273.7` | **`247.9 / 263.4 / 6,372.2`** | `+0.3%` (`+1.6%` PF) | `49.8/51.0 → 49.8/51.3` | `57.9 → 58.1` |
| `shared_prefix` | 32 | `375.4 / 391.9 / 6,287.6` | **`394.2 / 411.8 / 6,411.1`** | **`+5.0%` (`+5.1%` steady ATH, broke 400+!)** | **`57.1/198.8 → 54.2/195.8`** | **`89.4 → 92.9`** |

### `s32` `BLOCK_PROFILE` + `EP_PROFILE` (`464` chunks / `66,288` tok / `55.508 s` forward vs W28L `56.447 s`)
- **`mla_attn_s + wo_ab_s`: `14.075171 → 13.205912 s` (`-869.3 ms`, `-6.18%`!)** (`mla_attn_s -727.5 ms`, `wo_ab_s -141.8 ms`); `qkv_proj_s -21.5 ms`, `shexp_s -9.4 ms`.
- Remaining: `ep_moe_s=24.212 (43.6%)`, `mla_attn_s=8.083 (14.6%)`, `wo_ab_s=5.123 (9.2%)`, `hc_norm_s=3.992 (7.2%)`, `qkv_proj_s=3.915 (7.1%)`, `shexp_s=3.685 (6.6%)`, `handoff_engram_s=2.735 (4.9%)`, `select_topk_s=1.425 (2.6%)`, `router_top6_s=1.319 (2.4%)`, `commit_src_s=0.607 (1.1%)`, `head_s=0.459 (0.8%)`.
- **`EP_PROFILE`:**
  - `s32` (`calls=18560`): `router_d2h=1.511s`, `pre_wait=0.271s`, `dispatch_enq=5.592s` (includes `shexp_s` when `BLOCK_PROFILE=1`), **`experts_wait=16.152s` (`68.5%`)**, `combine=0.074s`.
  - `P4096` (`calls=663`): `router_d2h=0.117s`, `pre_wait=0.013s`, `dispatch_enq=0.838s`, `experts_wait=0.748s`, `combine=0.004s`.

## Cumulative Gain (W28B–M vs Wave-28A Baseline)
- `shared_prefix C=32`: `259.7 →` **`394.2 tok/s` (`+51.8%`, `411.8` steady ATH!)**, PF `4,279.4 →` **`6,411.1 tok/s` (`+49.8%`)**
- `independent C=32`: `116.3 →` **`156.6 tok/s` (`+34.7%`, `251.8` steady ATH!)**, PF `1,167.8 →` **`1,499.4 tok/s` (`+28.4%`)**
- `P8192` prefill: `1,666.2 →` **`2,095.9 tok/s` (`+25.8%`)**
