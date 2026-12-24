# Wave-28B: DeepSeek-V4.1-Flash-1214 `Q8_0_P` Dense INT8 XMX DPAS (`M >= 17`) & Stale CLI Test Fixes

- **Binary:** `arcane/build/b70_engine` & `~/.local/bin/b70_engine` SHA-256 `4f2c31990310c0a149135c123a8614a2bc7bda5c7fce6fbe2e04777489803cd2` (`835 s`, **strictly 1-TU rebuild: `mla_moe_tu.o` only**, `7/8` TUs reused, `219 MiB`, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-28A (`030b8306...`):** `images=62`, **`kernels=5209 (+16)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Hygiene:** `model_factories.hpp` & `arcane/include/**` untouched, `COLON_PATHS_COUNT=0`, `cli/test_b70.py` **`144/144 OK`** (`skipped=1`), **`TOTAL_NEW_GPU_FAULTS=0`** across every run.

---

## 1. Track A — `Q8_0_P` Dense INT8 XMX DPAS (`B70_DSV41_Q8P_INT8_XMX=1`)
- **Author:** Claude Opus 5.6 `high` (**42-for-42**, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`c05432fc`) — **`GO`** (`0` P0, `0` P1; 5 minor P2 notes).
- **Files:** `arcane/src/models/deepseek41_q8p_int8_fast.hpp` (new, `#ifndef B70_XE_LPG`, included only by `deepseek41_graph.hpp`), `arcane/src/models/deepseek41_graph.hpp` (`+107`). **`0 B` extra permanent VRAM**, **`0` weight repacking**, strictly excluded from `--mode lossless`, `VerifyScope`, target/DDTree verify, `M < 17`, and `B70_XE_LPG`. `ffn_down_shexp` intentionally kept FP16 for accuracy; `wo_a` gated off for `M=17..32` & `64..95`.
- **Card-4 cold-DRAM `0/1/1/0` ABBA (`18/18` harness kernels `grf=128/spill=0/priv=0/tb=0`, `0` faults):** `wo_b` **`2.82×`** @ `M=512`, `wq_a+wkv` **`2.74×`/`2.00×`**, `wq_b+RoPE` **`1.86×`**, `shexp` **`2.21×`/`1.73×`**, `wo_a` **`1.44×`**; layer sum `M=512: 2.89→1.51 ms (1.91×)`, `M=32: 430→375 µs (1.15×)`.

## 2. Track B — Stale Wave-8V CLI Test Fixes (`cli/test_b70.py`)
- **Author:** Kimi K3.2 Flash `high` (`1m12s`) + Gemini 4 Carbon Pro (`473e207d`) — **`GO`** (`0` P0, `0` P1).
- Updated 5 pre-existing stale Wave-8V assertions in `TestWave8vServeRecoveryAndDispatch` to match shipped `b70_engine.cpp` (`CliInklingEngine`, `lossless+q8_0` refusal, `balanced slots=4`, `--wide --mode speed`, `muse-glimmer` `--vision` error message). Verified **`144/144 OK`** (`skipped=1`).

## 3. Live `6× B70 EP=6` Verification (`UD-IQ2_XXS` + `--ple MXFP8` + `dspark-Q8_0`, `ctx=16384`, `kv=f16`)

### 3.1 Lossless `0-ULP` Parity (`B70_DSV41_Q8P_INT8_XMX=0` vs `=1`)
- **`4/4` EXACT:** `code=True`, `math=True`, `prose=True`, `P2048=True` (`q8p_int8_xmx=0` enforced under Lossless; `63.33 / 85.67 / 53.05`, `P2048 328.7 tok/s`).

### 3.2 `slots=1` Balanced Clean `PROF=0` `0→1→1→0` ABBA (`B70_HOST_CACHE_MB=0`)
| Metric | `OFF` (`=0`) | **`ON` (`=1`)** | Speedup / Delta |
| --- | ---: | ---: | ---: |
| **`P2048`** | `1,508.28 ms` (`1,357.8 tok/s`) | **`1,356.09 ms` (`1,510.2 tok/s`)** | **`1.1122×` (`+11.2%`)** |
| **`P4096`** | `2,842.72 ms` (`1,440.9 tok/s`) | **`2,539.63 ms` (`1,612.8 tok/s`)** | **`1.1193×` (`+11.9%`)** |
| **`P8192`** | `4,918.70 ms` (`1,665.5 tok/s`) | **`4,338.37 ms` (`1,888.3 tok/s`)** | **`1.1338×` (`+13.4%`)** |
| `code` / `prose` decode | `86.16` / `72.25` | **`86.96`** / `72.24` | `+0.9%` / `0.0%` |
| `math` decode | `131.49` | `112.88` | phrasing shift lowered DSpark acceptance |

- **Coherence check (first 64 decoded tokens, `OFF` vs `ON`):** `prose` **`SAME=True`** (100% identical); `code` and `math` both fluent, clean, and coherent (minor wording shift on `Note:` caused `math` decode phrasing divergence).

### 3.3 `P4096` Balanced `B70_DSV41_BLOCK_PROFILE=1` (`14` chunks, `4,099` tok)
| Bucket | `OFF` | **`ON`** | Speedup | Saved |
| --- | ---: | ---: | ---: | ---: |
| **`wo_ab_s`** | `0.3521 s` | **`0.1986 s`** | **`1.773×`** | **`-153.5 ms` (`-43.6%`)** |
| **`qkv_proj_s`** | `0.2387 s` | **`0.1512 s`** | **`1.578×`** | **`-87.4 ms` (`-36.6%`)** |
| **`shexp_s`** | `0.1986 s` | **`0.1347 s`** | **`1.475×`** | **`-63.9 ms` (`-32.2%`)** |
| **Combined** | `0.7894 s` | **`0.4846 s`** | **`1.629×`** | **`-304.8 ms`** (matches `PROF=0` `-303.1 ms` within `1.7 ms`!) |

### 3.4 Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.486 GiB`/card, `0` errors, `0` faults)
| Workload | `C` | `OFF` Out / PF | **`ON` Out / PF** | Out Delta | PF Delta | `ON` Steady / TTFT p50 / ITL p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | `16` | `108.8` / `1,186.6` | **`115.2` / `1,298.9`** | **`+5.9%`** | **`+9.5%`** | `173.7` / `19,783 ms` / `55.9 ms` |
| `independent` | `32` | `116.3` / `1,167.3` | **`124.1` / `1,276.3`** | **`+6.7%`** | **`+9.3%`** | `185.9` / `41,004 ms` / `295.3 ms` |
| `shared_prefix` | `16` | `211.3` / `4,336.5` | **`216.1` / `4,693.4`** | **`+2.3%`** | **`+8.2%`** | `231.2` / `3,299 ms` / `55.4 ms` |
| `shared_prefix` | `32` | `260.1` / `4,265.9` | **`266.3` / `4,585.9`** | **`+2.4%`** | **`+7.5%`** | **`276.1`** / `5,359 ms` / **`276.9 ms`** |

## 4. Next Wave (Wave-28C)
- **Track A (`mla_moe_tu.o` ONLY):** 32-K-scale **routed I-quant MoE INT8 XMX DPAS** (`M >= 17`, `cnt >= 9` RC=16 SLM-A tiles, `per-32-K` dynamic INT8 activation scales, zero weight repacking, tiny `1–2 KiB` SLM LUTs) covering real `UD-IQ2_XXS` layers: **Gate/Up `IQ2_XXS` (15) + `IQ1_S` (10) = `25/40`** and **Down `IQ3_XXS` (15) + `IQ2_XXS` (3) = `18/40`**.
- **Wave-28D queued:** remaining `13/40` `Q6_K`/`Q5_K` dense layers + `mla_attn_s` (`13.8%`–`14.6%`).
