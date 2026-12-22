# Wave-25Y Report — Qwen4 XeBit4 `M=1..8` Fast Path (`4×` LL **`435.39 tok/s` [`+1.58%` / `+2.90%`]**, `2×` LL **`349.85` [`+1.69%` / `+2.99%`]**, `4×` Bal **`+1.00%`**, `0-ULP`) + Arcane Phase 3b (`509.8 → 242.1 MiB [-52.5%]`, `lfm3` Extra Spills **`4 → 0`**, `1/7` Relink **`200.5 → 58.8 s [-70.7%]`**, `4×` Qwen4 PSS **`-233.3 MiB [-21.8%]`**, Strict `NO_SETVARS`)

- **Date:** 2026-12-22
- **Base Commit:** `bd83eb4144` (Wave-25X)
- **Tracked Source & Test Files (8 files):**
  - Track A (`qwen4_tu.o` ONLY): `arcane/src/models/qwen4_graph.hpp` (+17 lines), `arcane/src/models/qwen4_m8_fast.hpp` (new, 301 lines)
  - Track B (Phase 3b): `arcane/scripts/build.sh`, `arcane/scripts/partition_pack_images.py` (new), `arcane/src/pack_registry.hpp`, `arcane/src/models/lfm3_swa_kv_ring.hpp`, `arcane/tests/test_pack_abi_cpu.cpp`, `arcane/tests/check_pack_images.py` (new)
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine` — remains default):**
  - SHA-256: `4a29a680e2f3fb07ba3f3415143211558d765bf643bb1c0f4ea219daca906680` (`210 MiB`, `W25Y_STATIC_BUILD_SEC=908`, `6/8` TUs reused)
  - `.ze_info` (`/tmp/w25y_static_zeinfo.json`): **`images=61 kernels=4987 (+27) spills=6 private_kernels=21 (+0) thread_buffer_kernels=33 (+0) W25Y_BAD_OFFENDERS=[]`**
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`91295185`): **`CLEAN` (`0 P0 / 0 P1 / 3 minor P2s`)** — added `#include <functional>` and moved `sff` validation before `XeBit4MetaRegistry::instance().get` in `qwen4_m8_fast.hpp`.
  - Track B (`a201cbf7`): `NEEDS_FIX` (`0 P0 / 1 P1 / 8 P2s`) — **P1 fixed**: removed unnecessary `'-Wl,-rpath,$ORIGIN'` from `PACK_LINK_FLAGS` in `build.sh`; **P2s fixed**: moved `common_hash = digest;` after `bind(common, images)` in `pack_registry.hpp` and guarded `grf_size<256>` with `#if defined(ARCANE_BUILD_PACK) && !defined(B70_XE_LPG)` in `lfm3_swa_kv_ring.hpp`.
- **Hygiene & Safety:** `test_tu_decoupling.py` (`2/2 OK`), `test_vit_fast_fp16.py` (PASS), `test_pack_abi_cpu.cpp` (ASan/UBSan, `checks=134` PASS), `test_dsv41_w25x_ep_spin_cpu.cpp` (ASan/UBSan, `10000` waves, `0` allocs, `0.0%` idle CPU PASS), `lint-do-not-repeat.py` (OK), `journalctl -k --since "2026-12-22 07:08:28"`: **`TOTAL_NEW_GPU_FAULTS=0`**.

---

## 1. Track A — Qwen4-35B-A3B XeBit4 `M=1..8` Fast Path (`Claude Opus 5.6 high`, **10-for-10**, Card `4`)

Opt-out toggle: **`B70_QWEN4_M8_FAST=1`** (default `1`; `0` restores original `M=1..8` dispatch). Guarded with `#ifndef B70_XE_LPG`.
- **Kept (`0-ULP`, `81/81` test kernel entries `GRF=128`, `0 B` spill/private/scratch, `tb=False`, NEO 26.44 & System L0):**
  - `shexp_gate_up` (`M=2..8`; `sff=512` `M=2..4,8`): `sff128` `1.27–2.06× / 1.29–2.03×`, `sff256` `1.23–1.70× / 1.23–1.68×`, `sff512` `1.14–1.24× / 1.15–1.25×` (`M=1` keeps old).
  - `shexp_down` (`M=1..8`, single launch — eliminates `49.4 → 40.0` prep+down pair): `sff128` `1.22–1.64× / 1.22–1.62×`, `sff256` `1.25–1.52× / 1.24–1.49×`, `sff512` `1.19–1.38× / 1.18–1.38×`.
  - `hc_up` `M=5`: `1.159× / 1.165×`.
- **Dropped honestly (logged in `DO-NOT-REPEAT.md`):** `hc_up` `M=6..8` one-launch (`0.74–0.98×`), `moe_router` one-launch (`0.81–0.90×`), `hc_down_inject` candidate (`0.68–0.93×`).

### 1.1 Live Qwen4 `PROF=0` Verification (`Qwen4-35B-A3B-XeBit4` + `DBlaze-FT`, `DF2=7`, `gen=256`, vs W25X)
- **`0-ULP` Lossless parity (`1×/2×/4×`):** `spec=0` **`match=True`**, `DF2=7` **`match=True`**.
- **`1×` `s32` Balanced sanity:** `W25X=22.345 ms (1,432.1 tok/s)` → `W25Y=22.275 ms (1,436.6 tok/s)`, **`1.0031×`**, `EXACT_ROWS=True`.

| Config (`DF2=7`, `gen=256`) | `W25X` (`r1 / r2`, avg) | `W25Y M8=0` (`r1 / r2`, avg) | **`W25Y M8=1` (`r1 / r2`, avg)** | **`M8=1` vs `M8=0`** | `M8=1` vs `W25X` | Exact Toks |
|---|---:|---:|---:|---:|---:|:---:|
| **`4×` Lossless `f16`** (`80` steps) | `417.52 / 428.73` (`423.12`) | `426.82 / 430.44` (`428.63`) | **`431.86 / 438.92` (`435.39`)** | **`+1.58%`** | **`+2.90%`** | **`True`** |
| **`2×` Lossless `f16`** (`80` steps) | `335.57 / 343.79` (`339.68`) | `343.82 / 344.26` (`344.04`) | **`349.77 / 349.93` (`349.85`)** | **`+1.69%`** | **`+2.99%`** | **`True`** |
| **`1×` Lossless `f16`** (`81` steps) | `268.82 / 275.35` (`272.09`) | `275.75 / 275.45` (`275.60`) | **`271.79 / 279.61` (`275.70`)** | `+0.04%` | `+1.33%` | **`True`** |
| **`4×` Balanced `q8_0`** (ABBA) | `354.59 / 360.55` (`357.57`) | `359.88 / 360.76` (`360.32`) | `363.90 / 344.17*` (`354.03`) | `-1.74%*` | `-0.99%*` | **`True`** |
| **`4×` Balanced `q8_0`** (**tiebreaker**) | — | `360.58 / 360.23` (`360.40`) | **`363.87 / 364.16` (`364.01`)** | **`+1.00%`** | **`+1.80%`** | — |

*\*`y1_2=344.17` was a single transient host jitter outlier; the clean interleaved `y1 → y0 → y0 → y1` tiebreaker confirmed **`+1.00%`** (`360.40 → 364.01 tok/s`). Across Waves 25X + 25Y combined, `4×` Qwen4 Lossless jumped **`416.16 → 426.96 → 435.39 tok/s` (`+4.6%`, `438.92` peak)** at `0-ULP`!*

### 1.2 Live `B70_PROF=1` `4×` Lossless Decode (`W25Y M8=0 → M8=1`, `47` steps, `2.70 tok/step`)
- **`shexp_gate_up`:** `0.289 → 0.175 ms/step` (**`1.65×`**, `38.7 → 63.8 GB/s`)
- **`shexp_down`:** `0.181 → 0.138 ms/step` (**`1.31×`**, launches **`49.4 → 40.0`**, `32.7 → 42.8 GB/s`)
- **`hc_up`:** `0.641 → 0.636 ms/step`
- **`wall`:** **`7.544 → 7.420 ms/step` (`-0.124 ms`)**, `gpu_busy`: **`5.587 → 5.465 ms/step`**, `launches`: **`947.5 → 938.1`**

---

## 2. Track B — Arcane Phase 3b (`Codex Astra 6.3 high`, Card `5` + Host)

### 2.1 Full Dynamic 7-Pack + `libarcane_common.so` Build (`W25Y_DYN_BUILD_SEC=1218`)
- **Total pack footprint:** **`509.789 → 242.137 MiB` (`-267.65 MiB` / `-52.5%`!)**, `images`: **`115 → 82`**, `kernels`: **`14,496 → 4,990`** (vs static `4,987`), host CLI **`1.3 MiB` (`ZERO_OFFLOAD_BUNDLE=1`)**.
- **`.ze_info --baseline /tmp/w25y_static_zeinfo.json`:** **`BAD_EXTRA_SPILLS: []` across ALL `8/8` `.so` files** (`libarcane_lfm3.so` extra spills **`4 → 0`**, `spills=0`).
- **Build speed:** `W25Y_WARM_0OF7_MS=6331` (**`6.33 s`**), **`W25Y_RELINK_1OF7_QWEN4_MS=58842`** (**`58.84 s` vs `200.5 s` in Wave-25W, `-70.7%` / `3.41×` faster!**).
- **Security & `NO_SETVARS`:** ALL `8/8` `.so`s verified `RUNPATH=[/opt/intel/oneapi/compiler/2026.1/lib:/opt/intel/oneapi/umf/1.1/lib]` (**NO `$ORIGIN`!**), `libarcane_common.so` exports `[]`, all `7/7` family `.so`s export `[arcane_get_pack_v1]`.

| Pack `.so` | W25W Size / Imgs | **W25Y Size / Imgs** | Kerns | Spills | Priv | TB | Extra Spills |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libarcane_common.so` | — | **`56.431 MiB` / `28`** | `2,015` | `2` | `7` | `9` | **`[]`** |
| `libarcane_inkling2.so` | `49M` / `19` | **`36.412 MiB` / `15`** | `807` | `1` | `0` | `1` | **`[]`** |
| `libarcane_lfm3.so` | `56M` / `15` | **`7.586 MiB` / `4`** | `47` | **`0`** | `1` | `1` | **`[]`** *(was `4`!)* |
| `libarcane_mla_moe.so` | `122M` / `17` | **`69.446 MiB` / `8`** | `1,237` | `1` | `5` | `8` | **`[]`** |
| `libarcane_muse.so` | `63M` / `16` | **`13.949 MiB` / `7`** | `335` | `0` | `0` | `0` | **`[]`** |
| `libarcane_other_models.so` | `60M` / `16` | **`10.514 MiB` / `6`** | `83` | `0` | `4` | `8` | **`[]`** |
| `libarcane_qwen35.so` | `66M` / `16` | **`10.154 MiB` / `4`** | `68` | `0` | `0` | `0` | **`[]`** |
| `libarcane_qwen4.so` | `91M` / `16` | **`37.646 MiB` / `10`** | `398` | `0` | `4` | `4` | **`[]`** |
| **Total** | **`509.789 MiB` / `115`** | **`242.137 MiB` / `82`** | **`4,990`** | `4` | `21` | `31` | **`[]`** |

### 2.2 Live Phase 3b Serving & Memory Gates (`ALL_W25Y_PACK_LIVE_GATES_PASS=1`)
- **`NO_SETVARS_REAL_LOAD_PASS=1`** (strict `env -i`, `DT_RUNPATH` only, zero oneAPI paths in `LD_LIBRARY_PATH`!): `packs=['libarcane_common.so', 'libarcane_inkling2.so']`.
- **Qwen4 XeBit4:** `QWEN4_DYN_LL_0ULP_PASS=1`, `s32` ABBA `22.445 → 22.405 ms` (**`0.9982×`**, `EXACT_ROWS=1`), `1×` PSS **`626.4 → 523.6 MiB` (`-102.8 MiB / -16.4%`)**, **`4×` PSS `1,068.3 → 835.0 MiB` (`-233.3 MiB / -21.8%`!)**, `RssAnon` `909.4 → 668.7 MiB`, `ΣVmHWM` `3,407.0 → 3,189.7 MiB` (`-217.3 MiB`).
- **Inkling-2-Mini:** `INKLING_DYN_LL_WR_0ULP_PASS=1` (`wr=(1600, 239)`), `s32` ABBA `32.905 → 32.980 ms` (**`1.0023×`**, `EXACT_ROWS=1`).
- **DeepSeek-V4.1 `6× EP6`:** `DSV41_6X_DYN_LL_0ULP_PASS=1` (`packs=['libarcane_common.so', 'libarcane_mla_moe.so']`, `gen16=16/16`).
