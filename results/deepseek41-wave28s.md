# Wave-28S — DeepSeek-V4.1-Flash-1214 Fused `wo_a → per-32-K INT8 wo_b` + `Q6_K wo_b WK=6` (`M=17..32`)

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `bfb4fe2a9c8a09fc779af52cc50caa8462b657e7a25090b6261fe252676deb20` (baseline W28R `29edc7fe5077...`, `226 MiB`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5299 (+4 vs W28R)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_WOAB_V2=1` (default ON; `=0` restores exact Wave-28M/Q/R; **`HostCacheKey` bit `14`**, **`0 B` extra VRAM**!)
- **Files:** `arcane/src/models/deepseek41_{q8p_int8_fast,q6k5k_int8_fast,graph}.hpp` — zero edits to `arcane/include/**` or `model_factories.hpp`.

## What Shipped & Audit Hardening
- **Fused `wo_a → per-32-K tiled INT8 wo_b` (`M=17..32`, `Q8_0_P` & `Q6_K`):** quantizes in the `wo_a` epilogue into `1,152 B` cache-line tiles (`int8[32][32] + 32 FP32 scales`) inside existing `rk.cat` (`0 B` extra VRAM, zero added barriers; odd-K negation omitted since each block removes its own `s * -kBias`).
- **`Q6_K wo_b WK=6` (`1.17–1.20×` over `WK=4` on the new kernel).**
- **More accurate than Wave-28M:** `relL2 vs FP64` improved **`Q8: 1.14% → 0.88%`**, **`Q6: 1.24% → 0.99%`**.
- **Dropped honestly (Card 4):** fusion above `M=32` (`0.61–0.80×` in team kernels) and other `WK` wave-fill shapes.
- **Double first-pass `GO` audits (`Astra 6.3 high` + `Carbon Pro cc3cb6e5`):** `0 P0, 0 P1`. Folded all 3 shared P2 hardenings (`esx::fma` in `mac_cat`, explicit `x` zeroing under `none` in `round_cat`, `static_assert(sizeof(P) == 1)` in `cat_tile`).

## Card-4 Cold-DRAM ABBA (Post-Hardening, `fails=0`, `0` faults, `BAD []`)
- `Q8_ab`: `M=17..32` **`1.027–1.029×`**; `Q8_pre`: **`1.029–1.031×`**.
- `Q6_ab`: `M=17..32` **`1.034–1.036×`**; `Q6_pre`: **`1.036–1.056×`** (`M=24: 134.9 → 127.8 µs`).
- Sequential `-fsyntax-only`: `BMG rc=0 (76 s, 0 warnings)`, `Xe-LPG rc=0 (56 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` WARN, `0` errors)
- **Lossless `0-ULP` parity:** **`4/4 True`** (`code`, `math`, `prose`, `P2048`).
- **Balanced:** `code`, `math`, `P2048`, `P4096`, `P8192` exact match `True`; `prose` produced an equally fluent alternative sentence (`out=162→165`, `gen=70.05→63.92` on acceptance variance); `C=20` wide coherence **`20/20` OK (`bad=[]`)**.
- **`slots=1` Balanced:** `P2048/P4096/P8192` flat (`1,700.4 / 1,839.9 / 2,127.8`, `0.9998–1.0004×`), `prof_P4096 1,714.1 → 1,722.5`.

### Live `1×6 s32` Code-Swarm A/B (`OFF` vs `ON`, Peak `27.543 GiB`/card)
| Workload | C | `OFF` Out / Steady | `ON` Out / Steady | `OFF → ON` PF | `OFF → ON` Req/min | `OFF → ON` TTFT p50 (ms) | `OFF → ON` ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | 132.29 / 198.31 | **132.50 / 201.74** | 1,511.5 → **1,515.8** | 31.01 → **31.05** | 17,417.4 → **17,370.1** | 48.08 → 48.11 |
| `independent` | 32 | 158.93 / 256.52 | **158.94 / 259.39** | 1,513.3 → 1,512.8 | 37.25 → **37.28** | 35,192.0 → 35,261.2 | 53.01 → **52.79** |
| `shared_prefix` | 16 | 256.96 / 273.33 | **257.26 / 273.66 ATH** | 6,500.0 → **6,538.6 ATH (+0.59%)** | 60.23 → **60.30 ATH** | 2,387.7 → **2,352.2** | 47.71 → 47.77 |
| `shared_prefix` | 32 | 406.45 / 425.19 | 405.48 / 424.04 | 6,518.4 → **6,521.3** | 95.41 → **95.70** | 3,898.6 → 3,906.3 | 52.41 → **52.20** |

- **`s32 BLOCK_PROFILE` (`464` chunks, `66,288` tok):** **`wo_ab_s` `5.060 → 5.009 s` (`-50.4 ms`, `-1.00%`)**, **`dispatch_enq_s` `5.429 → 5.402 s` (`-27 ms`)**, total forward **`54.679 → 54.611 s` (`-68 ms`)**.

## Next
- Periodic **Codex Astra 6.3 `xhigh` cumulative sweep** (`8799135895..HEAD`, W28Q–28S) → **Wave-28T** (`0-ULP` non-blocking router D2H + `dsv41_ep.hpp` hit-count-descending dispatch + single-hop `handoff_owner_state`, `/tmp/w28t_opus_prompt.md`).
