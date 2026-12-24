# Wave-28I — DeepSeek-V4.1-Flash-1214 `router_top6_s` + `select_topk_s` Single-Plane BF16 VNNI XMX

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `6dc77e942e8bb569e187d1450d5808b94864891da0dc93df501ff93019ac1ed9` (baseline `77bc10e940a9...`, `222 MiB`, `849 s`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5255 (+13)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_F32_FAST=1` (stacked with W28B–H flags; `=0` allocates `0 B` and restores exact Wave-28H behavior)
- **Files:** `arcane/src/models/deepseek41_f32_fast.hpp` (new), `arcane/src/models/deepseek41_graph.hpp` (zero edits to `arcane/include/**` or `model_factories.hpp`)

## Discovery & Design
- **Key finding:** All 40 `ffn_gate_inp` (`router`) tensors in `UD-IQ2_XXS` are **100% exact BF16** (`0 / 78.6M` low bits), halving shadow VRAM to **`232.50 MiB` total** (`<= 50.6 MiB`/card in Balanced, built in `0.02 s`, **`0 B` in Lossless** via `DenseBuffer` alloc/free in `set_quality_mode()`).
- **3-part activation split (`x = p0 + p1 + p2`):** `router`, `idx_proj`, and `idx_q_b` (`M <= 128`) achieve **`relL2 6.7e-8 to 1.8e-7`** vs FP64 (better than shipped FP32's `3.3–4.1e-7`, **0 top-6 flips**!). `idx_q_b` `M > 128` uses 2-part (2 DPAS, `relL2 2.4–2.8e-6`, top-512 overlap `1.00000`).
- **Card-4 `0/1/1/0` ABBA (`11/11` kernels `grf=128`, `0` spill/priv/tb):**
  - `router`: `M=17` `4.87×`, `M=21` `4.56×`, `M=32` **`4.84×`** (`83.4→17.2 µs`), `M=64` `3.15×`, `M=128` `2.25×`, `M=256` `1.98×`, `M=512` `1.29×`.
  - `idx_q_b`: `M=13` `4.17×`, `M=17..32` `1.61–1.86×`, `M=128` `2.07×`, `M=256` `2.56×`, `M=512` **`3.57×`** (`308.1→86.2 µs`).
  - `idx_proj`: `M=16..32` `3.65–3.89×`, `M=64` **`13.78×`**, `M=128` **`11.95×`**, `M=256` **`7.18×`**, `M=512` **`4.81×`**.

## Dual Audits & Pre-Build Fixes
- **Codex Astra 6.3 `high`:** initial `NO-GO` (`0 P0, 1 P1, 3 P2`) — wrapped entire `build_f32_shadows()` preflight & post-commit `log_rank_vram()` in `try/catch`, moved `free_f32_shadows()` after `sync_dense_xmx_layout(false)`, rejected non-finite (`±Inf`/`NaN`) weights in `launch_build_shadow`.
- **Carbon Pro `42f05841`:** `GO` (`0 P0, 0 P1, 5 minor P2`) — added `N % C::cols` guard in `launch<C>`.
- Sequential `-fsyntax-only`: `BMG rc=0 (74s, 0 warnings)`, `XELPG rc=0 (56s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`)

### Lossless `0-ULP` Parity & Round-Trip (`F32_FAST=0` vs `=1`)
- **`LOSSLESS_PARITY`:** `code`, `math`, `prose`, `P2048` all **EXACT** (`0 B` shadow VRAM).
- **`O mode` `balanced → lossless → balanced`:** **`bal_eq=True`**, `diff_vs_ll=True`, `0` warnings, shadows rebuilt cleanly in `0.01 s` (`bal1/ll/bal2` all `64` tok).

### Stacked Balanced `0/1/1/0` ABBA (`slots=1`)
| Workload | `F32_FAST=0` | `F32_FAST=1` | Delta |
|---|---:|---:|---:|
| `P2048` | `1,646.18 tok/s` (`1,244.10 ms`) | **`1,662.74 tok/s`** (`1,231.70 ms`) | **`+1.01%`** |
| `P4096` | `1,762.37 tok/s` (`2,324.14 ms`) | **`1,798.01 tok/s`** (`2,278.08 ms`) | **`+2.02%` (`-46.1 ms`)** |
| `P8192` | `2,040.45 tok/s` (`4,014.80 ms`) | **`2,073.08 tok/s`** (`3,951.61 ms`) | **`+1.60%` (`-63.2 ms`)** |
| `P4096` `router_top6_s` | `0.073665 s` | **`0.054337 s`** | **`-26.2%` (`-19.3 ms`)** |
| `P4096` `select_topk_s` | `0.078340 s` | **`0.054574 s`** | **`-30.3%` (`-23.8 ms`)** |

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.541 GiB`/card, `err=0`, `faults=0`, `0` WARN)
| Workload | C | `F32_FAST=0` Out / Steady / PF | `F32_FAST=1` Out / Steady / PF | Out Δ / PF Δ | ITL p50/p95 |
|---|---:|---:|---:|---:|---:|
| `independent` | 16 | `125.2 / 188.0 / 1,461.4` | **`127.7 / 192.5 / 1,483.7`** | **`+2.0% / +1.5%`** | `52.7/54.0 → 51.2/52.7` |
| `independent` | 32 | `144.2 / 223.8 / 1,449.7` | **`147.3 / 229.9 / 1,467.3`** | **`+2.1% / +1.2%`** | `68.1/231.0 → 65.2/232.8` |
| `shared_prefix` | 16 | `235.1 / 249.5 / 5,969.7` | **`241.3 / 256.4 / 6,073.4`** | **`+2.6% / +1.7%`** | `52.4/53.6 → 50.8/52.2` |
| `shared_prefix` | 32 | `335.0 / 348.0 / 5,883.4` | **`345.4 / 359.1 / 6,016.8`** | **`+3.1% / +2.3%`** | `67.4/215.5 → 64.5/207.9` |

### `s32` `BLOCK_PROFILE` (`F32_FAST=1`, `464` chunks / `66,288` tok / `58.669 s` forward vs W28H `464` / `66,288` / `59.946 s`)
- **`router_top6_s`: `2.115697 → 1.317590 s` (`-798.1 ms`, `-37.72%`, `1.606×`!)**
- **`select_topk_s`: `1.861128 → 1.421761 s` (`-439.4 ms`, `-23.61%`, `1.309×`!)**
- **Forward total: `-1.277 s` (`-2.13%`)**; remaining: `ep_moe_s=25.020`, `mla_attn_s=8.817`, `wo_ab_s=5.268`, `hc_norm_s=3.988`, `qkv_proj_s=3.900`, `shexp_s=3.676`, `handoff_engram_s=3.498`, `select_topk_s=1.422`, `router_top6_s=1.318`, `head_s=1.157`, `commit_src_s=0.601`.

## Cumulative Gain (W28B–I vs Wave-28A Baseline)
- `shared_prefix C=32`: `259.7 →` **`345.4 tok/s` (`+33.0%`, `359.1` steady ATH)**, PF `4,279.4 →` **`6,016.8 tok/s` (`+40.6%`)**
- `independent C=32`: `116.3 →` **`147.3 tok/s` (`+26.7%`, `229.9` steady)**, PF `1,167.8 →` **`1,467.3 tok/s` (`+25.6%`)**
- `P8192` prefill: `1,666.2 →` **`2,073.1 tok/s` (`+24.4%`)**
