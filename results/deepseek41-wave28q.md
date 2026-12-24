# Wave-28Q — DeepSeek-V4.1-Flash-1214 Ragged Prefill `RaggedH64Kernel` (`0-ULP`)

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `82b379c9ded66dbbe9549fe995935c69210c8588ea91691db7f1a766bdda9162` (baseline W28P `563cb8fd0db5...`, `225 MiB`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5292 (+1 vs W28P)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_MLA_RAGGED_H64=1` (default ON; `=0` restores exact Wave-28P `RaggedPrefillKernel`; **`0 B` extra VRAM**, **no `HostCacheKey` bit needed** — strictly `0-ULP`!)
- **Files:** `arcane/src/models/deepseek41_{mla_int8_fast,graph}.hpp` — zero edits to `arcane/include/**` or `model_factories.hpp`.

## What Shipped (`0-ULP` Bit-Exact)
- **`RaggedH64Kernel` (`use_h64(M, selected)`):** handles all 64 heads of a query in a single 64-thread work-group (`128 KiB` SLM) processing two 16-key tiles/step with sequential softmax and `P×V` order identical to `H32_SPLIT_SLM` (`0-ULP`). Eliminates `2×` K/V global reloads, transpose, and packing per query while halving barriers per key.
- **`fetch()` `tb=0` + Astra P1/P2 fix:** precomputes `es::simd<uint64_t, 16> offs` (exact 64-bit byte offsets, zero `uint32_t * 5u` wrap) and folds `col_hf` into `base` before a single 16-iteration `block_load` loop, casting to `const uint32_t*` only after full byte offset addition. Restored `tb=0` and recovered full speed (`1.073×` at `M=512`, vs `1.012×` with split `if/else` and `1.033×` with per-iter shift-add).

## Card-4 Cold-DRAM ABBA & Audits
- `M=32`: `132 → 126 µs` (**`1.051×`**), `M=274`: `806 → 760 µs` (**`1.061×`**), `M=512`: `1,467 → 1,367 µs` (**`1.073×`**).
- `memcmp`: **`103/103`** (`relL2 0.00e+00`, `cos 1.00000000`), `misaligned` refusal `8/8`, `0` Card-4 faults.
- **`RaggedH64Kernel` `.ze_info`:** `grf=128, spill=0, priv=0, tb=0, slm=131072`.
- **Dual audits:** **Codex Astra 6.3 `high`** (`0 P0`, fixed P1 offset-before-cast + P2 `uint64_t` offsets + P2 `bool h64` after `int blocks`) & **Carbon Pro `7064d484`** (`GO`, `0/0/3`). Also logged periodic **Astra 6.3 `xhigh` cumulative sweep** (`348598c280..8799135895`, W28N–28P): **`GO` (`0 P0, 0 P1, 0 P2`)**.
- Sequential `-fsyntax-only`: `BMG rc=0 (76 s, 0 warnings)`, `Xe-LPG rc=0 (57 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` WARN, `0` errors)
- **`10/10` exact `0-ULP` parity:** Lossless `4/4` (`code`, `math`, `prose`, `P2048`) + Balanced `6/6` (`code`, `math`, `prose`, `P2048`, `P4096`, `P8192`).
- **Balanced `slots=1` Prefill ABBA (`0/1/1/0`):**
  - `P2048`: `1,215.22 → 1,205.51 ms` (`1,685.30 → 1,698.86 tok/s`, **`+0.80%`**)
  - `P4096`: `2,245.68 → 2,228.69 ms` (`1,823.95 → 1,837.85 tok/s`, **`+0.76%`**; `prof_P4096` `1,694.81 → 1,718.02`, **`mla_attn_s 0.3956 → 0.3783 s [-17.3 ms, -4.37%]`**)
  - `P8192`: `3,891.45 → 3,858.49 ms` (`2,105.12 → 2,123.11 tok/s`, **`+0.85%`**, peak **`2,123.5` NEW ATH!**)
  - `canon_mean`: `94.89 → 94.75` (`0.9985×`, flat as expected for `M<32`).

### Live `1×6 s32` Code-Swarm A/B (`OFF` vs `ON`, Peak `27.542 GiB`/card)
| Workload | C | `OFF` Out / Steady | `ON` Out / Steady | `OFF → ON` PF | `OFF → ON` Req/min | `OFF → ON` TTFT p50 (ms) | `OFF → ON` ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | 132.19 / 201.46 | **132.53 / 201.85** | 1,508.3 → **1,516.3 (+0.53%)** | 30.98 → **31.06** | 17,458.5 → **17,369.4** | 48.05 → **48.03** |
| `independent` | 32 | 158.25 / 255.55 | **158.68 / 258.62 ATH** | 1,506.2 → **1,512.5 (+0.42%)** | 37.09 → **37.19** | 35,412.3 → **35,273.7** | 53.26 → **53.24** |
| `shared_prefix` | 16 | 256.61 / 272.92 | **257.17 / 273.51 ATH** | 6,458.1 → **6,517.9 (+0.93% ATH!)** | 60.14 → **60.27** | 2,409.8 → **2,376.9** | 47.73 → **47.70** |
| `shared_prefix` | 32 | 401.46 / 419.87 | 396.46 / 414.70* | 6,502.2 → **6,510.6 (+0.13% ATH!)** | 95.23 → **95.68 ATH** | 3,914.3 → **3,914.0** | 52.51 → **52.17** |

*\*`shared_prefix C=32` `ON` had one request hit `finish_reason=stop` at 158 tokens (`comp_tok=7956` vs `8094`), raising `req/min` (`95.23 → 95.68`) and cutting `ITL p50` (`52.51 → 52.17 ms`)!*

- **`s32 BLOCK_PROFILE` (`464` chunks, `66,288` tok):** `mla_attn_s` **`7.805 → 7.569 s` (`-236.2 ms`, `-3.03%`)**, total forward **`55.076 → 54.780 s` (`-296 ms`)**. `ep_profile`: `calls=18560, router_d2h=1.510s, pre_wait=0.257s, dispatch_enq=5.537s, experts_wait=16.037s, combine=0.071s`.

## Next
- **Wave-28R (`B70_DSV41_MOE_V4`, `/tmp/w28r_opus_prompt.md`):** `ep_moe_s` (`24.061 s / 43.9%`) cleanup bundle — fused `SwiGLU+quant_act` on `GateUpSplitKernel` (`-18,560` launches), `IQ2_XS` down `kMaxRows=128→300`, `IQ1_S/IQ2_XXS` wide recovery + `DownWideKernel<IQ2_XS>` + `BAR=false`, `IQ2_S` `ONE_W=true` & `RC=1/2/12`.
