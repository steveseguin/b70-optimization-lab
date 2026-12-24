# Wave-28C: DeepSeek-V4.1-Flash-1214 Routed I-Quant MoE INT8 XMX DPAS (`M >= 17`)

- **Binary:** `arcane/build/b70_engine` & `~/.local/bin/b70_engine` SHA-256 `f330aaa7314b4f7f81d1ad99cae680e9f44789eca14ecddebd30c3cea916f7d4` (`847 s`, **strictly 1-TU rebuild: `mla_moe_tu.o` only**, `7/8` TUs reused, `220 MiB`, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-28B (`4f2c3199...`):** `images=62`, **`kernels=5219 (+10)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Hygiene:** `model_factories.hpp` & `arcane/include/**` untouched, `COLON_PATHS_COUNT=0`, **`TOTAL_NEW_GPU_FAULTS=0`** across every run.

---

## 1. Implementation & Dual Audits
- **Author:** Claude Opus 5.6 `high` (Card `4`, `10/10` harness kernels `grf=128/spill=0/priv=0/tb=0`, BMG + Xe-LPG sequential `-fsyntax-only` RC=0, `0` faults).
- **Files:** `arcane/src/models/deepseek41_moe_int8_fast.hpp` (new, `#ifndef B70_XE_LPG`, `B70_DSV41_MOE_INT8_XMX=1`, zero weight repacking, **`+0.000 GiB` VRAM** reusing idle `rk.ex_a_batch`), `arcane/src/models/deepseek41_graph.hpp`.
- **Coverage on real `UD-IQ2_XXS` (40 layers):**
  - Gate/Up: `IQ1_S` (`10/40`) from `M >= 17` (`1.16–1.43×`), `IQ2_XXS` (`15/40`) from `M >= 48` (`1.01–1.17×`; gated off `M=17..40`).
  - Down: `IQ3_XXS` (`15/40`) from `M >= 17` (`1.08–1.24×`), `IQ2_XXS` (`3/40`) from `M >= 48` (`1.02–1.11×`; gated off `M=17..40`).
  - Inline plans (`<= 12` tiles), `--mode lossless`, `VerifyScope`, `DDTree`, `B70_XE_LPG`, and offloading ranks stay on the shipped FP16 path.
- **Dual Read-Only Audits & Fixes Applied Pre-Build:**
  - **Codex Astra 6.3 (`high`, `-s read-only`, `/tmp/w28c_astra_audit.md`):** `GO` resident / `NO-GO` offload (`0` P0, `1` P1, `2` P2). Fixed **P1** by adding `offload_any()` and excluding offloading ranks from `use_moe_int8(M)` and `HostCacheKey.has_mtp` so probation promotions cannot merge inline FP16 subplans into one uploaded INT8 plan under the same cache key.
  - **Gemini 4 Carbon Pro (`66d671ff`):** `GO` (`0` P0, `0` P1, `4` P2). Wrapped `HostCacheKey.has_mtp` under `#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)` and added `disjoint` range + plan-invariant validation at the top of `try_launch`.
  - **Non-blocking P2 notes retained:** synthetic `IQ1_S` FP16 shift overflow (`|d| > 1091.73`, benign for real GGUF `|d| << 1`), `rk.ex_a_batch` `64 B/row` short at full `6×M` hits (safely declines to FP16; `EP=6` hits `≈ M`), synthetic `+-Inf` input yields `116–166` vs FP16 `65504` (`zero`/`subnormal`/`NaN` match cleanly).

## 2. Card-4 Cold-DRAM `0/1/1/0` ABBA (µs/layer, gated build)
| Gate/Up / Down | `M=17` | `M=32` | `M=48` | `M=64` | `M=128` | `M=256` | `M=512` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IQ2_XXS / IQ3_XXS` | `1.07×` | `1.14×` | `1.38×` | `1.36×` | `1.23×` | `1.19×` | `1.33×` |
| `IQ2_XXS / IQ2_XXS` | gated | gated | `1.25×` | `1.26×` | `1.09×` | `1.07×` | `1.20×` |
| `IQ1_S / IQ2_XXS` | `1.25×` | `1.31×` | `1.52×` | `1.58×` | `1.40×` | `1.36×` | `1.48×` |
| `IQ1_S / IQ3_XXS` | `1.34×` | `1.44×` | `1.63×` | `1.66×` | `1.53×` | `1.46×` | `1.58×` |

- Accuracy vs FP64 host reference: normal both-INT8 rel-L2 `1.13–1.23%`, one-pass `0.74–0.93%`, outlier `1.48–1.81%` (FP16 `0.029–0.030%`), repeat-deterministic, FP16 partner `0-ULP`.

## 3. Live `6× B70 EP=6` Verification (Stacked w/ Wave-28B `Q8P_INT8_XMX=1`)

### 3.1 Lossless `0-ULP` Parity (`MOE_INT8_XMX=0` vs `=1`)
- **`4/4` EXACT:** `code=True`, `math=True`, `prose=True`, `P2048=True` (`63.25 / 85.45 / 52.92`, `P2048 330.24 tok/s`).

### 3.2 `slots=1` Balanced Clean `PROF=0` `0→1→1→0` ABBA
| Metric | `OFF` (`=0`) | **`ON` (`=1`)** | Speedup / Delta |
| --- | ---: | ---: | ---: |
| **`P2048`** | `1,362.46 ms` (`1,503.16 tok/s`) | **`1,310.80 ms` (`1,562.42 tok/s`)** | **`1.0394×` (`+3.94%`)** |
| **`P4096`** | `2,541.01 ms` (`1,611.96 tok/s`) | **`2,426.05 ms` (`1,688.35 tok/s`)** | **`1.0474×` (`+4.74%`)** |
| **`P8192`** | `4,350.15 ms` (`1,883.16 tok/s`) | **`4,159.26 ms` (`1,969.59 tok/s`)** | **`1.0459×` (`+4.59%`)** |
| `canon_mean` | `89.59 tok/s` | **`90.87 tok/s`** | **`1.0143×` (`+1.43%`)** |

- **Decoded text check:** `on_b1` and `on_b2` are bit-identical and coherent on all 3 prompts (`code out=37` and `prose out=76` ended cleanly on complete sentences from raw un-templated prompts; `math` repeated the raw prompt in both OFF and ON).
- **`P4096` `block_profile`:** **`ep_moe_s 1.249052 → 1.126780 s (-122.3 ms, -9.79%, 1.1085×)`** (matches `PROF=0` `-115.0 ms`; all other buckets unchanged `< 0.5 ms`).

### 3.3 Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.487 GiB`/card, `0` errors, `0` faults)
| Workload | `C` | `OFF` Out / PF | **`ON` Out / PF** | Out Delta | PF Delta | `ON` Steady / TTFT p50 / ITL p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | `16` | `115.2` / `1,298.9` | **`117.4` / `1,341.5`** | **`+1.9%`** | **`+3.3%`** | `175.6` / `19,355 ms` / `56.1 ms` |
| `independent` | `32` | `124.2` / `1,278.5` | **`127.7` / `1,317.5`** | **`+2.8%`** | **`+3.1%`** | `192.4` / `39,710 ms` / `287.8 ms` |
| `shared_prefix` | `16` | `216.2` / `4,700.0` | **`217.9` / `4,836.7`** | **`+0.8%`** | **`+2.9%`** | `232.5` / `3,164 ms` / `55.6 ms` |
| `shared_prefix` | `32` | `266.0` / `4,586.4` | **`274.9` / `4,709.5`** | **`+3.3%`** | **`+2.7%`** | **`284.8` ATH** / `5,172 ms` / **`268.3 ms`** |

- **Combined Wave-28B + Wave-28C vs Wave-28A:** `P8192` `1,666.2 → 1,969.6 (+18.2%)`, `P4096` `1,441.0 → 1,688.4 (+17.2%)`, `P2048` `1,363.6 → 1,562.4 (+14.6%)`, wide `s32` `indep C=32` `116.3 → 127.7 out (+9.8%) / 1,167.8 → 1,317.5 PF (+12.8%)`, `shared C=32` `259.7 → 274.9 out (+5.9%, 284.8 steady ATH!) / 4,279.4 → 4,709.5 PF (+10.1%)`.
