# Wave-25W Report — Inkling-2-Mini Wide `WinXmxK` + `PrepK4` + `GateUp<8,9,2>` (`4×1` **`1,018.5 tok/s`**, `+10.0%`!) & Arcane Phase 3 Production 7-Pack `dlopen()` `.so` Architecture (`-207 MiB` `4×` Qwen4 PSS, `3m 21s` 1-Pack Relink!)

- **Date:** 2026-12-22
- **Base Commit:** `203a92d336` (Wave-25V)
- **Installed Static Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine` — remains default):**
  - SHA-256: `26013c09e69a47589b7547fe343b6d644ed519637676ac8fd172865e03b898af`
  - Size: `208 MiB` (`STATIC_BUILD_SEC=1677`, `-j1` full rebuild after `model_factories.hpp`/`engine.hpp`/all 7 `*_tu.cpp`)
  - Repo `arcane_zeinfo.py`: **`images=61 kernels=4948 spills=6 private_kernels=21 (+0) thread_buffer_kernels=33 (+0) bad_trackA=[]`**
- **Opt-In Dynamic 7-Pack Build (`B70_DYNAMIC_PACKS=1`, `/tmp/b70-engine-packs/`):**
  - Host CLI: **`1.3 MiB`**, **`ZERO_OFFLOAD_BUNDLE=1`**, `NEEDED: libsycl.so.9`, `RUNPATH: /opt/intel/oneapi/compiler/2026.1/lib`
  - Packs (`510 MiB` total, `packs.manifest` `671 B`, `abi_id=ed1719c90b4e5cf73651550621c16ffbf4a7d1c4d5588c130f0fc864d466b6b1`):
    - `libarcane_inkling2.so` (`50M`, `extra_spills_vs_static=0`)
    - `libarcane_lfm3.so` (`57M`, **`extra_spills_vs_static=4`** — Phase 3b follow-up)
    - `libarcane_other_models.so` (`61M`, `extra_spills_vs_static=0`)
    - `libarcane_muse.so` (`64M`, `extra_spills_vs_static=0`)
    - `libarcane_qwen35.so` (`67M`, `extra_spills_vs_static=0`)
    - `libarcane_qwen4.so` (`92M`, `extra_spills_vs_static=0`)
    - `libarcane_mla_moe.so` (`123M`, `extra_spills_vs_static=0`)
  - Every pack exports **ONLY `arcane_get_pack_v1`** (`nm -D --defined-only`) and has `RUNPATH_OK`.
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`73ef2967`): **`CLEAN`** (`0 P0 / 0 P1 / 5 P2`) — applied `max_pos >= a.win - 1` overflow guard in `xe2_swa_relpe_q8_xmx.hpp:369`.
  - Track B (`4b5a8fc0`): `NEEDS_FIX` (`0` runtime/security blockers; 2 existing repo test assertions broken by `CliInklingEngine` / `ARCANE_ENGINE_OP` refactor + P2 hardenings) — fixed `test_w25f_inkling_wide_cache_cpu.cpp`, `test_vit_fast_fp16.py`, `pack_registry.hpp` (reject intra-dir symlinks + `test_pack_abi_cpu.cpp` check), `build.sh` (`-Wl,-rpath,$ONEAPI_LIB` on pack `.so` links), and `other_models_tu.cpp` (throw on `lfm*` under `ARCANE_DYNAMIC_PACKS`).
- **Hygiene & Safety:** `test_tu_decoupling.py` (`2/2 OK`), `test_vit_fast_fp16.py` (PASS), `PACK_ABI_CPU_PASS bytes=256 checks=125` (ASan/UBSan), `W25F_INKLING_WIDE_CACHE_CPU_PASS checks=14642298`, `lint-do-not-repeat.py` (`OK`), `bash -n build.sh` (`OK`), `TOTAL_NEW_GPU_FAULTS=0`.

## 1. Track A — Inkling-2-Mini Wide `nvfp4 experts` + Q8 `attention` (`Claude Opus 5.6 high`, **8-for-8**, Card 4)

Honest physical-floor diagnosis: both remaining buckets are **DRAM-bandwidth bound** (`GateUp`/`Down` at `560–640 GB/s` nominal bytes, `window` `464 GB/s`, `full` `517–533 GB/s`). Also confirmed `WideFlashPartQ8K` already shares K/V across all 3 GQA query heads, and caught a writing-flush L2 write-back bench trap (`f += 1` adds `50–70 µs`).

Shipped 3 clean, verified wins (`0 B` extra VRAM, Lossless `!nvfp4_dpas_on` untouched, `grf=128 spill=0 priv=0 scr=0 tb=0`):
- `arcane/include/kernels/attention/xe2_swa_relpe_q8_xmx.hpp` (new, opt-out `B70_INK_WIDE_FAST_ATTN=0`): `WinXmxK` (FP16-DPAS Ring9 window, `4..32` rows, `max_pos >= 1023`, `cos=1.0000000000`) + `PrepK4` (ESIMD prep, full layers only, `9..32` rows).
- `arcane/include/kernels/moe/xe2_nvfp4_moe_dpas_wide.hpp` (opt-out `B70_INK_WIDE_FAST_NVF4=0`): `GateUp<8,9,2>` (9 K-segment threads, `MINR=2`, `9..32` rows, `cos >= 0.9999999995`).

### 1.1 Standalone Card-4 Cold-DRAM ABBA (Read-Only Flush, NEO 26.44 / System L0)
- `WinXmxK`: `M=4` `1.107–1.120×` / `1.105–1.122×`, `M=8` `1.256–1.266×` / `1.263–1.267×`, `M=12` `1.273–1.313×` / `1.276–1.293×`, `M=16` `82.1 → 78.5 µs` (`1.047×` / `1.025×`), `M=32` `147.9 → 141.0 µs` (`1.048×` / `1.046×`).
- `PrepK4` (full layers): `M=16` `1.054–1.055×` / `1.045–1.055×`, `M=32` `1.108–1.142×` / `1.076–1.120×`.
- `GateUp<8,9,2>` (`4` launches): `M=9` `1.0216×` / `1.0196×`, `M=16` `1.0184×` / `1.0149×`, `M=32` `1.0115×` / `1.0085×` (Zipf).
- Dropped NO-GOs: `WideFlashPartQ8K` XMX (`0.94–0.99×`), K/V L2 prefetch (`-6%` to `-51%`), exact `R=1/2` (`0.98–1.00×`), `GateUp WG_TH=1` (`0.93–0.94×`), `N_TILES=2` (`0.94–0.96×`), `Down WG_TH=1/3` / `N_TILES=4` (`0.88–0.99×`).

### 1.2 Live Card-0 Verification (Unprofiled ABBA, Static W25V → Static W25W, NEO 26.44)
- **Lossless `0-ULP`:** `INK_W25W_LL_S16_0ULP_PASS=1` (`ctx=16384`, `restored=1600 next=296 gen32=32/32`), `INK_W25W_LL_S32_0ULP_PASS=1` (`ctx=8192`, `restored=1600 next=296 gen32=32/32`).
- **`s16` Balanced `q8_0` (`pos=2048`):** `25.320 / 24.930 / 24.940 / 25.310 ms` → `25.315 → 24.935 ms` (`632.0 → 641.7 tok/s`, **`1.0152×` / `+1.52%`**, `match=243/256` = `94.9%`).
- **`s32` Balanced `q8_0` (`pos=2048`):** `35.230 / 34.690 / 34.740 / 35.230 ms` → **`35.230 → 34.715 ms` (`908.3 → 921.8 tok/s`, `1.0148×` / `+1.48%`, `-0.515 ms/step`, `match=495/512` = `96.7%`)**.
- **`B70_PROF:inkling-wide` `s32` Balanced:** `wall` `33.063 → 32.679 ms` (`99.5%` GPU-busy, `0.152 ms` idle gaps, `891.0` lnch/step); **`attention` `10.685 → 10.287 ms` (`-0.398 ms`, `-3.7%`)**; `nvfp4 experts` `13.892 → 13.881 ms`.

### 1.3 Live `4×1` Inkling HTTP Showcase (`0;1;2;3`, `slots=32`, `balanced`, `q8_0`, `B70_HOST_CACHE_MB=256`, `err=0`, `faults=0`, Peak VRAM `29.394 GiB`)
| Workload | C | N | W25V Out tok/s | **W25W Out tok/s** | Steady | Prefill | Hit % | ITL p50/p95 ms (vs W25V) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `independent` | 64 | 64/64 | `510.8` | **`519.3`** (`+1.7%`) | `1,055.7` | `6,170.2` | `0.0%` | **`35.3 / 38.7`** (`35.8 / 38.3`) |
| `shared_prefix` | 64 | 64/64 | `925.9` | **`1,018.5`** (`+10.0%`) | **`1,311.8`** | **`18,057.7`** | `78.9%` | **`33.4 / 36.2`** (`33.7 / 37.0`) |

## 2. Track B — Arcane Phase 3 Production 7-Pack `dlopen()` `.so` Architecture (`Codex Astra 6.3 high`)

- **New/Edited:** `arcane/include/runtime/pack_abi.hpp`, `arcane/src/pack_registry.hpp`, `arcane/src/models/pack_adapter.hpp`, `arcane/tests/test_pack_abi_cpu.cpp`, `model_factories.hpp`, `engine.hpp`, `b70_engine.cpp`, all 7 `*_tu.cpp`, `build.sh` (`B70_DYNAMIC_PACKS=1` opt-in; static remains default).
- **Security & Build Checks:**
  - `NEG_TESTS_PASS=1` (real `--tokens 1`): traversal (`B70_PACK_DIR` with `..`), tampered manifest SHA-256, and missing `libarcane_inkling2.so` all failed closed cleanly.
  - **`0/7` warm no-op rebuild:** **`6.04 s`** (`WARM_0OF7_MS=6038`, incl. SHA-256 verification of all 7 `.so`s + host CLI + tokenizer).
  - **`1/7` `libarcane_qwen4.so` incremental relink:** **`200.5 s` (`3m 21s`)** vs `~8–9m` monolithic static full link.
  - **No-`setvars.sh` real load:** `NO_SETVARS_REAL_LOAD_PASS=1` (`packs=['libarcane_inkling2.so']`, `PATH=/usr/bin:/bin`, `LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.1/lib:/opt/intel/oneapi/umf/1.1/lib` — `libur_adapter_level_zero.so` requires `libumf.so.1`, same as static).
- **Live Real-Model Gates (Dynamic `/tmp/b70-engine-packs/b70_engine` vs Static `arcane/build/b70_engine`, NEO 26.44, solo GPU):**
  - **Qwen4-35B-A3B XeBit4 (`1×` B70):** `QWEN4_DYN_LL_0ULP_PASS=1` (`packs=['libarcane_qwen4.so']`), **`s32` Bal ABBA `22.395 → 22.330 ms` (`dyn/static=0.9971×`, `EXACT_ROWS=1`)**.
  - **Inkling-2-Mini (`1×` B70):** `INKLING_DYN_LL_WR_0ULP_PASS=1` (`packs=['libarcane_inkling2.so']`, `wr=(1600, 239)`), **`s32` Bal ABBA `32.900 → 32.870 ms` (`dyn/static=0.9991×`, `EXACT_ROWS=1`)**.
  - **DeepSeek-V4.1-Flash-1214 (`6× EP6`, `UD-IQ2_XXS` + `engram-MXFP8`):** `DSV41_6X_EP6_DYN_LL_0ULP_PASS=1` (`packs=['libarcane_mla_moe.so']`, `next=201`, `gen16_exact=16/16`).
- **Real `4×` Idle-After-Load Host Memory (`Cards 0..3`, `--serve`, `slots=16`, `ctx=4096`, `balanced`, `q8_0`):**

| Model (`4×` procs) | Build | VmRSS (MiB) | **Pss (MiB)** | RssAnon (MiB) | RssFile (MiB) | **ΣVmHWM (MiB)** |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 XeBit4 | Static | `1,548.5` | `1,067.1` | `909.3` | `639.2` | `3,423.5` |
| Qwen4 XeBit4 | **Dynamic** | **`1,304.9` (`-243.6`)** | **`860.1` (`-207.0 / -19.4%`)** | **`714.4` (`-194.9`)** | `590.6` (`-48.6`) | **`3,151.2` (`-272.3`)** |
| Inkling-2-Mini | Static | `3,546.3` | `3,070.2` | `2,914.3` | `632.0` | `3,571.7` |
| Inkling-2-Mini | **Dynamic** | `3,548.8` | **`3,062.1` (`-8.1`)** | `2,902.6` (`-11.7`) | `646.2` | `3,574.4` |

### Phase 3b Follow-Ups Before Flipping Default to Dynamic
1. **Shared-header image duplication:** `-fsycl-device-code-split=per_source` duplicates ~9 shared header images in each `.so` (`115` total images / `510 MiB` across 7 packs vs `61` / `208 MiB` static). Extracting a shared `libarcane_common.so` will shrink packs and drop 1-pack relink well below `200.5 s`.
2. **`libarcane_lfm3.so` standalone-link spills:** `6/7` packs had `0` extra spills vs static; only `libarcane_lfm3.so` emitted 4 extra entries (`Lfm3SwaRing512GqaAttnKernel` `2048/5376 B`, `Lfm3RopeQkRegKernel` `1344/8320 B`, `tb=true`). Fix before promoting dynamic to default.
3. **Full `6×1` Qwen4 / Inkling memory benefit:** Extrapolating `4×` Qwen4 (`-207 MiB` PSS / `-272 MiB` `ΣVmHWM`) suggests **`~310–408 MiB`** saved on `6×1` Qwen4 on 15 GiB hosts.
