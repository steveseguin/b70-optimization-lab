# Wave-28R — DeepSeek-V4.1-Flash-1214 `ep_moe_s` v4 (All-40-Layer Fused `SwiGLU+quant_act` + `IQ2_XS` Down `128→300`)

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `29edc7fe50774924992f12d4ff24b6f98f5972bfcc2ebbd76d118ccf1bae05e0` (baseline W28Q `82b379c9ded6...`, `225 MiB`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5295 (+3 vs W28Q)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_MOE_V4=1` (default ON; `=0` restores exact Wave-28N/Q; **`HostCacheKey` bit `13`**, **`0 B` extra VRAM**!)
- **Files:** `arcane/src/models/deepseek41_{moe_int8_fast,graph}.hpp` — zero edits to `arcane/include/**` or `model_factories.hpp`.

## What Shipped & Audit Fixes
- **A — Fused `SwiGLU+quant_act` across ALL 40 layers (`IQ1_S`, `IQ2_XXS`, `IQ2_S`, `M=17..128`):** eliminates **all `18,560` `QuantKernel<hf, false>` launches** at `1×6 s32`, `0-ULP` vs Wave-28N for finite rows (`dn8` guard guarantees FP16 down is never paired with fused gate/up).
  - **Dual audit P0 fix (`Astra 6.3 high` + `Carbon Pro 4681dd8d`):** factored `quant_act` into `quant_act_stage` / **single unconditional `es::barrier()`** / `quant_act_emit` so all 16 threads reach the exact same textual barrier site (zero SPIR-V/ESIMD UB).
- **B — `IQ2_XS` down (`6/40` layers) `kMaxRowsIq2xsDown = 128 → 300`** (`p.n_tiles_9to16 == 0` guard preserved): `1.020–1.027×` on Card 4 (`0.901%` relL2 vs FP16 down — exact same accuracy band as Wave-28N's default-on `M=17..128`, clearly flagged for owner visibility; `B70_DSV41_MOE_V4=0` disables both A and B).
- **Dropped honestly (Card 4):** wide `IQ1_S/IQ2_XXS` (`1.005×` at 512), `DownWideKernel<IQ2_XS>` (`0.984×` at 512), `BAR=false` (`0.993–1.003×`), `ONE_W` / `RC=1,2,12` (`0.956–1.002×`).
- **NEO 26.44 harness discovery:** `10/10` runs **with** `q.wait()` before `q.memcpy` passed (`117,760` blocks, `0` bad, `0` changed), while `5/10` runs **without** `q.wait()` hit stale `0x55` bytes on tiny single-WG `QK` (`split=0` every time) even with `COPY_OFFLOAD=1` disabled — always call `q.wait()` before D2H reads after tiny single-WG ESIMD kernels on NEO 26.44.

## Card-4 Cold-DRAM ABBA vs Wave-28N (`0/1/1/0`, `0` faults)
- `GateUpSplitKernel<16/19/22, false/true>` `.ze_info`: ALL 6 are `grf=128, spill=0, priv=0, tb=0, BAD []`.
- `IQ2_XXS/IQ2_S` `M=17..128`: `1.008–1.011×`; `IQ2_S/IQ3_XXS`: `1.007–1.010×`; `IQ2_XXS/IQ3_XXS`: `1.008–1.010×`; `IQ2_S/IQ2_S`: `1.006–1.012×`; `IQ1_S/IQ2_XXS`: `1.006–1.014×`; `IQ1_S/IQ2_XS`: `1.005–1.013×` (`M=160..300`: `1.020–1.027×`).
- Sequential `-fsyntax-only`: `BMG rc=0 (76 s, 0 warnings)`, `Xe-LPG rc=0 (56 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` WARN, `0` errors)
- **`10/10` exact match:** Lossless `4/4` (`0-ULP`) + Balanced `6/6` (`code`, `math`, `prose`, `P2048`, `P4096`, `P8192`).
- **`C=20` wide coherence:** **`20/20` OK (`bad=[]`)**.
- **`slots=1` Balanced:** `canon_mean 94.46 → 94.66 (+0.21%)`, `P2048/P4096/P8192` flat (`1,700.4 / 1,838.3 / 2,125.8`, `0.9991–1.0001×`), `prof_P4096 1,706.9 → 1,722.5 (+0.91%)`.

### Live `1×6 s32` Code-Swarm A/B (`OFF` vs `ON`, Peak `27.543 GiB`/card)
| Workload | C | `OFF` Out / Steady | `ON` Out / Steady | `OFF → ON` PF | `OFF → ON` Req/min | `OFF → ON` TTFT p50 (ms) | `OFF → ON` ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | 132.44 / 201.71 | 132.18 / 198.13 | 1,513.8 → 1,510.4 | 31.04 → 30.98 | 17,394.8 → 17,433.6 | 48.12 → 48.13 |
| `independent` | 32 | 159.16 / 259.74 | 158.82 / 258.95 | 1,518.2 → 1,512.0 | 37.30 → 37.22 | 35,140.1 → 35,278.5 | 53.25 → **53.05** |
| `shared_prefix` | 16 | 257.14 / 273.51 | 256.79 / 273.11 | 6,503.0 → **6,511.1** | 60.27 → 60.18 | 2,379.7 → **2,379.1** | 47.67 → 47.83 |
| `shared_prefix` | 32 | 405.01 / 423.51 | 399.54 / 417.95* | 6,512.7 → **6,527.0 ATH** | 95.07 → **95.78 ATH** | 3,902.1 → **3,890.5** | 52.71 → **52.06** |

*\*`shared_prefix C=32` `ON` had `comp_tok=8,009` vs `8,179` (early stop), lifting `req/min` (`95.07→95.78`) and cutting `ITL p50` (`52.71→52.06 ms`, `-0.65 ms`).*

- **`s32 BLOCK_PROFILE` (`464` chunks, `66,288` tok):** **`ep_moe_s` `24.061 → 23.987 s` (`-73.7 ms`, broke `< 24.0 s`!)**, **`dispatch_enq_s` `5.537 → 5.429 s` (`-108.0 ms`, `-1.95%`!)**, total forward **`54.780 → 54.679 s` (`-101 ms`)**.

## Next
- **Wave-28S (`B70_DSV41_WOAB_V2`, `/tmp/w28s_opus_prompt.md`):** fused `wo_a → per-32-K INT8 wo_b` + `SplitKernel` `WK` wave-fill (`wo_ab_s + qkv_proj_s = 8.968 s`, est. `0.40–0.85 s` saved, `HostCacheKey` bit `14`).
