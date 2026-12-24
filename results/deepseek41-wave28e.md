# Wave-28E: DeepSeek-V4.1-Flash-1214 `13/40` `Q6_K` Attn + `Q5_K` Shexp INT8 XMX DPAS (`305.0 out / 316.3 steady` Wide `s32` ATH!)

- **Binary:** `arcane/build/b70_engine` & `~/.local/bin/b70_engine` SHA-256 `e3c1ae0092e0b1f03fff1db20e8aff8d8d053650975af441ab9b028d0de1eb0c` (`845 s`, **strictly 1-TU rebuild: `mla_moe_tu.o` only**, `7/8` TUs reused, `221 MiB`, NEO `26.44.40734.8` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-28D (`5ed2b6f9...`):** `images=62`, **`kernels=5235 (+16)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Hygiene:** `arcane/include/**` & `model_factories.hpp` untouched, `COLON_PATHS_COUNT=0`, **`TOTAL_NEW_GPU_FAULTS=0`** across every run.

---

## 1. Implementation, Slice 1 P2 Fixes & Dual Audits
- **Author:** Claude Opus 5.6 `high` (Card `4`, `32/32` harness kernels `grf=128/spill=0/priv=0/tb=0`, `0` faults).
- **Files:** `arcane/src/models/deepseek41_q6k5k_int8_fast.hpp` (new, `#ifndef B70_XE_LPG`, `B70_DSV41_Q6K5K_INT8_XMX=1`, zero weight repacking, **`+0.000 GiB` VRAM**, `ffn_down_shexp` kept FP16), `arcane/src/models/deepseek41_q8p_int8_fast.hpp` (Slice 1 P2 #1 + alignment fix), `arcane/src/models/deepseek41_graph.hpp` (wiring + Slice 1 P2 #2/#3 + audit fixes).
- **Card-4 cold-DRAM `0/1/1/0` ABBA (µs/layer):** `wo_a` **`1.20–3.65×`**, `wo_b` **`1.18–5.33×`**, `wq_a+wkv` **`1.66–4.80×`**, `wq_b+RoPE` **`1.31–6.62×`**, `shexp` **`1.42–3.71×`**; sum **`M=512: 2,068→1,276 µs (1.62×)`**, **`M=256: 1,214→869 µs (1.40×)`**, **`M=32: 903→319 µs (2.83×)`**.
- **Pre-build dual audit fixes applied:**
  - **Codex Astra 6.3 (`high`, `-s read-only`, `1m45s`)** + **Gemini 4 Carbon Pro (`c3569b34`)**: both caught **`hc_width_` wiped by `finish_reset()` inside `dsv41_restore_snapshot(*hit)`** (fixed by reassigning `hc_width_ = int(width);` after restore and moving update past `serial_trace_` throw). Also fixed `es::alignment<4>` on `deepseek41_q8p_int8_fast.hpp:101`, replaced `i8::plane()` call in `deepseek41_q6k5k_int8_fast.hpp` with direct `Plane<T>` init (`p.d = nullptr`, zero pointer UB), declined unreachable `kMixedWidth` snapshot saves, moved `k.q8_kv` inside `#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)`, and added `!b.ptr` check in `try_wo_q6k_int8()`.
  - **Sequential `-fsyntax-only`:** `BMG_RC=0` (0 warnings), `XELPG_RC=0`.

## 2. Live `6× B70 EP=6` Verification (Stacked w/ `Q8P=1` + `MOE=1`)

### 2.1 Lossless `0-ULP` Parity (`Q6K5K_INT8_XMX=0` vs `=1`)
- **`4/4` EXACT:** `code=True`, `math=True`, `prose=True`, `P2048=True` (`63.20 / 85.52 / 52.92`, `P2048 329.23 tok/s`).

### 2.2 `slots=1` Balanced Clean `PROF=0` `0→1→1→0` ABBA
| Metric | `OFF` (`=0`) | **`ON` (`=1`)** | Speedup / Delta |
| --- | ---: | ---: | ---: |
| `canon_mean` | `90.62 tok/s` | **`96.27 tok/s`** | **`1.0622×` (`+6.22%`)** |
| `P2048` | `1,308.28 ms` (`1,565.41 tok/s`) | **`1,291.39 ms` (`1,585.89 tok/s`)** | **`1.0131×` (`+1.31%`)** |
| `P4096` | `2,421.24 ms` (`1,691.70 tok/s`) | **`2,404.36 ms` (`1,703.57 tok/s`)** | **`1.0070×` (`+0.70%`)** |
| `P8192` | `4,152.56 ms` (`1,972.76 tok/s`) | **`4,139.51 ms` (`1,978.97 tok/s`)** | **`1.0032×` (`+0.32%`)** |

- **Decoded text check:** `math` and `prose` 100% identical across `off_a == on_b1 == on_b2`; `code` produced a clean 192-tok response (`on_b1 == on_b2`, zero outlier artifacts from `Q5_K` shexp).
- **`P4096` `block_profile`:** `qkv_proj_s 0.1517→0.1353 s (-10.8%)`, `wo_ab_s 0.1986→0.1916 s (-3.5%)`, `shexp_s 0.1342→0.1300 s (-3.1%)` (`-27.5 ms` combined; total dense slashed **`0.789→0.457 s` [-42.1%]** since Wave-28A!).

### 2.3 Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.487 GiB`/card, `0` errors, `0` faults)
| Workload | `C` | `OFF` Out / PF | **`ON` Out / PF** | Out Delta | PF Delta | `ON` Steady / TTFT p50 / ITL p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | `16` | `117.5` / `1,341.4` | **`120.6` / `1,401.0`** | **`+2.6%`** | **`+4.4%`** | `180.8` / `18,696 ms` / `55.9 ms` |
| `independent` | `32` | `128.5` / `1,321.5` | **`136.2` / `1,390.0`** | **`+6.0%`** | **`+5.2%`** | **`210.5`** / `37,831 ms` / **`244.9 ms (-41.1)`** |
| `shared_prefix` | `16` | `218.3` / `4,846.3` | **`227.1` / `5,618.4`** | **`+4.0%`** | **`+15.9%`** | `241.4` / `2,715 ms (-450)` / `55.3 ms` |
| `shared_prefix` | `32` | `278.5` / `4,725.5` | **`305.0` / `5,501.5`** | **`+9.5%`** | **`+16.4%`** | **`316.3` ATH** / `4,461 ms (-763)` / **`229.0 ms (-37.4)`** |

- **Cumulative Wave-28B+28C+28E vs Wave-28A:** `shared_prefix C=32` **`259.7→305.0 out (+17.4%, 316.3 steady ATH!)`** / **`PF 4,279.4→5,501.5 (+28.6%!)`**, `independent C=32` **`116.3→136.2 out (+17.1%)`** / **`PF 1,167.8→1,390.0 (+19.0%)`**, `P8192` **`1,666.2→1,979.0 (+18.8%)`**.
