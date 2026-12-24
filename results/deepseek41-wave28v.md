# Wave-28V — DeepSeek-V4.1-Flash-1214 Raw MXFP8 `engram_in` H2D (`3.88×` Smaller) + GPU `FromMxfp8 → INT8/FP32`

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `cf75f1126d35807bd04657f02843a5b1e4ee42dba6fe881d16878a0249c25f31` (baseline W28U `4c9d28ceec6b...`, `226 MiB`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5304 (+3 vs W28U)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_ENGRAM_RAW_MXFP8=1` (default ON for `MXFP8` `--ple` on BMG; `=0` exact FP32 fallback; non-MXFP8 sidecars stay on CPU FP32 unchanged; **`0-ULP` bit-exact**, no `HostCacheKey` bit needed, **`0 B` extra VRAM**, **`~53 MiB` lower host RAM** at `M=512` [pinned `24→6.19 MiB` + reader `48→12.38 MiB`])
- **Files:** `arcane/src/models/deepseek41_{engram,q8p_int8_fast,q6k5k_int8_fast,graph}.hpp`, `arcane/tests/test_dsv41_w28v_engram_raw_cpu.{cpp,py}` (zero edits to `arcane/include/**` or `model_factories.hpp`).

## What Shipped & Audits
- Ships raw `6,336 B/tok` MXFP8 Engram rows (`24 × 264 B`) instead of `24,576 B/tok` CPU-dequanted FP32 (`3.88×` smaller gather/H2D/RAM), decoded on GPU via FTZ/DAZ-proof integer exponent arithmetic (`min` Inf workaround for IGC 2.43.9 crash). INT8 route uploads directly to `rk.engram_in` (`try_engram_kv_mxfp8`); all other routes upload to `rk.q` and decode into `rk.engram_in`.
- **Card-4 cold-DRAM end-to-end (gather + pinned H2D + quant + `engram_kv`):** `M=16: 26.6→14.4 µs (1.84×)`, `M=17: 271.5→255.3 (1.06×)`, `M=32: 299.0→267.6 (1.12×)`, `M=128: 594.9→464.8 (1.28×)`, **`M=512: 1,914.2→1,354.8 µs (1.41×, -559.4 µs/module)`**.
- **Exactness:** `0` differing words across all `4 × 65,536` `(e8m0, e4m3)` shifts + `24/24` INT8 `rows+scales+engram_kv` (`M=17..512`, `real`/`edge`/`random`).
- **Audits:** Carbon Pro (`d76080d8`) **`GO`** (`0/0/4 P2`); Codex Astra 6.3 `high` (`task-112019`) **`0/1/5 P2`**. Folded P1 + quick P2s pre-build: full validation in `launch_mxfp8_to_f32` (`W28V_VAL refused=10/10 nz=0`), `i8::al64(rk.q)` in `can_engram_kv_mxfp8`, `engram_raw_mxfp8=%d` on `ready in` line, and keeping temp file path until `~Fixture()` for `O_DIRECT` (`3/3` CPU tests `539,304 × 3` rows PASS + all 6 existing Engram CPU suites PASS).
- **Syntax:** `BMG rc=0 (77s, 0w)`, `Xe-LPG rc=0 (57s, 0w)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` errors)
- **`10/10` exact `0-ULP` parity:** Lossless `4/4 True`, Balanced `6/6 True`.
- **`C=20` wide coherence:** `20/20 OK (bad=[])`.
- **Lossless (`0 → 1`):** `P2048 6,184.4 → 6,136.4 ms` (**`331.15 → 333.75 tok/s`, `-48 ms`**); decode flat within 0.1% (`code 63.75→63.71`, `math 86.34→86.22`, `prose 53.44→53.45` — no live `M=1..2` regression).
- **Balanced ABBA (`0 → 1`):**
  - `canon_mean`: `93.29 → 93.34 tok/s` (`+0.05%`)
  - `P2048`: `1,723.72 → 1,731.76 tok/s` (`+0.47%`, `1188.13 → 1182.62 ms`)
  - `P4096`: `1,862.90 → 1,869.58 tok/s` (`+0.36%`, `2198.72 → 2190.88 ms`)
  - `P8192`: `2,154.55 → 2,165.90 tok/s` (**`+0.53%`, peak `2,166.45 tok/s` ATH!**)
  - `ep_prof_P4096`: `1,747.73 → 1,758.41 tok/s` (`+0.61%`)

### Live `1×6 s32` Code-Swarm A/B (`OFF` vs `ON`, Peak `27.543 GiB`/card)
| Workload | C | `OFF` Out / Steady | `ON` Out / Steady | `OFF → ON` PF | `OFF → ON` Req/min | `OFF → ON` TTFT p50 (ms) | `OFF → ON` ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | 134.1 / 204.1 | **134.6** / 204.4 | 1,535.8 → **1,544.7 ATH** | 31.4 → **31.6 ATH** | 17,138 → **17,038** | 47.6 → **47.5** |
| `independent` | 32 | 161.3 / 260.9 | **162.1 / 264.1 ATH** | 1,533.0 → **1,543.2 ATH** | 37.8 → **38.0 ATH** | 34,800 → **34,565** | 52.0 → **51.9** |
| `shared_prefix` | 16 | 259.6 / 275.9 | **259.9 / 276.3 ATH** | 6,578.3 → **6,594.3 ATH** | 60.8 → **60.9 ATH** | 2,337 → 2,344 | 47.3 → **47.2** |
| `shared_prefix` | 32 | 405.1 / 423.8 | **406.9 / 425.6** | **6,611.2 / 6,607.1 ATH** | **97.4 ATH** | 3,830 → 3,846 | **51.1 ATH** |

- **`s32 BLOCK_PROFILE` (`shared_prefix C=32`, `355` chunks, `17,067` tok):** `handoff_engram_s` `0.933 → 0.921 s`, `forward` `23.848 → 23.737 s` (`-111 ms`), `engram_raw_mxfp8=1` confirmed in logs.
