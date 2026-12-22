# Wave-25Z Report — Qwen4 `DFlash-2` Fast Path (`4×` LL **`442.17 tok/s` [`445.41` peak, `+8.3%` over W25W!]**, `4×` Bal **`+1.09%` / `369.21`**, `2×` LL **`+0.75%` / `353.53`**, `0-ULP` incl. multi-slot `WM`) & Inkling-2-Mini Wide Asymmetric `Q4` KV (`s32`: **`+4.78%` / `980.4 tok/s`** at `2K`, **`+4.76%`** at `4K`, `attention` **`-19.2%` to `-21.6%`**, `VRAM -3.04 GiB`, `4×1 shared C=64: 1,049.4 tok/s`, opt-in default `0`)

- **Date:** 2026-12-22
- **Base Commit:** `0e6ef447d4` (Wave-25Y)
- **Tracked Source & Test Files (5 files, strict 2-TU isolation: `qwen4_tu.o` + `inkling2_tu.o` ONLY):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_dflash2.hpp` (+161/-6), `arcane/src/models/qwen4_df2_fast.hpp` (new, 588 lines)
  - Track B (`inkling2_tu.o`): `arcane/include/kernels/attention/xe2_swa_relpe_q4.hpp` (new, 477 lines), `arcane/src/models/inkling2_wide.hpp` (+91/-18), `arcane/tests/test_w25z_inkling_q4_kv_cpu.cpp` (new, 100 lines)
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `ded3997df9590ac8677ae9ef0eaa2bf5cf561ee82c5659a78c83cd719ac55657` (`211 MiB`, `W25Z_BUILD_SEC=863` [`14m23s`], `6/8` TUs reused)
  - `.ze_info` (`/tmp/w25z_zeinfo.json`): **`images=61 kernels=5010 (+23 vs W25Y 4987) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) W25Z_BAD_OFFENDERS=[]`**
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`fbd635e5`): **`CLEAN` (`0 P0 / 0 P1 / 5 minor P2s`)** — added `q.is_in_order()` check in `try_context_kv_fused` (`qwen4_dflash2.hpp:3095`).
  - Track B (`cc422c7b`): **`CLEAN` (`0 P0 / 0 P1 / 4 minor P2s`)** — added `#include <algorithm>` in `xe2_swa_relpe_q4.hpp:54`.
- **Hygiene & Safety:**
  - `test_tu_decoupling.py`: `2/2 OK` (`3.420s`)
  - `test_vit_fast_fp16.py`: PASS (`16` env cases, live `O mode 0->1->2->0`, `3` encoder identities)
  - `lint-do-not-repeat.py`: OK
  - ASan/UBSan `test_pack_abi_cpu.cpp`: PASS (`bytes=256 checks=134`)
  - ASan/UBSan `test_w25f_inkling_wide_cache_cpu.cpp`: PASS (`checks=14642298`)
  - ASan/UBSan `test_w25z_inkling_q4_kv_cpu.cpp`: PASS (`W25Z_INKLING_Q4_WR_OK`)
  - **Kernel Fault Audit (`journalctl -k --since "2026-12-22 08:38:59"`):** **`0` faults across all completed Qwen4 and Inkling runs** (incl. `run_gpu_fault_lines: []` on the `4×1` HTTP showcase). One single `Engine reset` line was logged at `09:10:43` (`xe 0000:03:00.0: Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=18, state=0x289`), matching the exact second `timeout 1200` SIGTERM'd `task-101180` mid-`abba_s16_p8192_q8_2` (`Q8_0` baseline arm, 9 s after `abba_s16_p8192_q4_2.log` finished at `09:10:34.212`).

---

## 1. Track A — Qwen4-35B-A3B `DFlash-2` Fast Path (`Claude Opus 5.6 high`, **11-for-11**, Card `4`)

Toggle: **`B70_QWEN4_DF2_FAST=1`** (default `1`; `0` restores exact previous dispatch).
- Live drafters convert `BF16` → `Q4_0_P` + `Q8_0_P` (`weights=q4_0_p`, `k|v`/`conv`/`fc` `Q8_0_P`).
- **Kept (`0-ULP`, `GRF=128`, `0 B` spill/private/scratch, `tb=False`):**
  - `GateUp + SiLU` fused (6–8 rows, L1-skipping weight loads): `1.15–1.17×` NEO / `1.16–1.17×` System L0.
  - `q + k|v` fused (6–8 rows): `1.24×` / `1.23×`.
  - ESIMD block attention (2–8 rows, `<= 2,048` keys): `1.2–2.5×` on both drivers (`0/3,014,656` words differ).
  - `df2_inject` (1–7 rows, **`12 → 4` launches**): `1.25–1.84×` on both drivers (`109.4 → 61.9 µs` at 1 row).
  - `fc` (1 / 3 / 4 / 5 rows): `1.17–1.78×` NEO (`2 / 6 / 7` rows dropped).
- **Dropped honestly (logged in `DO-NOT-REPEAT.md`):** `fc` at 2/6/7 rows (`1.06–1.15×`), ESIMD conv-kernel projection (`0.78×`), two-tile down/o (`0.93–0.94×`), gate/up weight prefetch (`0.85×`).

### 1.1 Live Qwen4 `0-ULP` Parity & Multi-Slot `WM` Check
- **DBlaze-FT `1× / 2× / 4×` Lossless `f16`:** `match=True` (`acc=80/197, 80/197, 80/211, 80/211`).
- **RadixArk `1×` Lossless `f16`:** `match=True` (`acc=79/189, 79/189`).
- **Multi-slot `WM` (`slots=4`, prompt lens `[96, 160, 280, 520]`, DBlaze-FT `spec=7`, lossless `f16`):** `w25y=33.80 ms` → `z(0)=33.67 ms` → **`z(1)=33.54 ms`**, **`MULTISLOT_DF2_0ULP_MATCH: z0=True z1=True | slot_lens=[99, 19, 63, 16]`** (`QWEN4_MULTISLOT_DF2_PASS=1`).

### 1.2 Live `PROF=0` ABBA (`Qwen4-35B-A3B-XeBit4` + `DBlaze-FT`, `DF2=7`, `gen=256`, vs W25Y)
| Config | `W25Y` (`r1 / r2`, avg) | `Z(0)` (`r1 / r2`, avg) | **`Z(1)` (`r1 / r2`, avg)** | **`Z(1)` vs `Z(0)`** | `Z(1)` vs `W25Y` | Exact Toks |
|---|---:|---:|---:|---:|---:|:---:|
| **`4×` Lossless `f16`** (`80` steps) | `420.30 / 439.72` (`430.01`) | `439.80 / 439.68` (`439.74`) | **`438.93 / 445.41` (`442.17`)** | **`+0.55%`** | **`+2.83%`** | **`True`** |
| **`4×` Balanced `q8_0`** (`99` steps) | `355.60 / 365.27` (`360.44`) | `366.90 / 363.55` (`365.23`) | **`367.18 / 371.24` (`369.21`)** | **`+1.09%`** | **`+2.43%`** | **`True`** |
| **`2×` Lossless `f16`** (`80` steps) | `345.22 / 349.25` (`347.24`) | `350.59 / 351.23` (`350.91`) | **`353.27 / 353.79` (`353.53`)** | **`+0.75%`** | **`+1.81%`** | **`True`** |
| `1×` Lossless `f16` (ABBA) | `269.99* / 280.95` (`275.47`) | `280.86 / 279.52` (`280.19`) | `282.83 / 271.48*` (`277.15`) | `-1.08%*` | `+0.61%` | **`True`** |
| `1×` Lossless `f16` (tiebreaker) | — | `278.20 / 278.21` (`278.20`) | `270.13* / 279.95` (`275.04`) | `-1.14%*` | — | **`True`** |

*\*Bimodal Card-0 jitter clustered at `~270–271 tok/s` affected both `W25Y` (`269.99`) and `W25Z` (`271.48`, `270.13`); on non-jitter runs `Z(1)` beat `Z(0)` both times (`282.83 vs 280.19` and `279.95 vs 278.20`), and `1× B70_PROF=1` confirmed clean GPU speedups below. Across Waves 25X + 25Y + 25Z combined, `4×` Qwen4 Lossless jumped **`408.32 → 426.96 → 435.39 → 442.17 tok/s` (`+8.3%`, `445.41` peak)** at `0-ULP`!*

### 1.3 `B70_PROF=1` GPU Breakdown (`DF2_FAST=0 → 1`, DBlaze-FT `DF2=7`, `gen=128`)
- **`4×` Lossless `f16`:** `df2_trunk` **`0.491 → 0.437 ms/step`** (`-54 µs`, **`1.124×`**, `61.8 → 57.8` launches), `df2_inject` **`0.116 → 0.094 ms/step`** (`-22 µs`, **`1.234×`**, **`12.0 → 4.0`** launches), `wall` **`7.383 → 7.299 ms/step`** (`-84 µs`, `+1.15%`), `gpu_busy` `5.434 → 5.365 ms/step`, `host_outside_gpu` `0.106 → 0.098 ms/step`, `launches` **`938.1 → 926.1`** (`-12.0/step`), profiled decode `207.20 → 209.81 tok/s`.
- **`1×` Lossless `f16`:** `df2_trunk` **`0.512 → 0.458 ms/step`** (`-54 µs`, **`1.118×`**, `60.6 → 58.2` launches), `df2_inject` **`0.124 → 0.104 ms/step`** (`-20 µs`, **`1.192×`**, **`12.0 → 4.0`** launches), `wall` **`11.101 → 11.031 ms/step`** (`-70 µs`), `gpu_busy` `10.818 → 10.746 ms/step`, `launches` **`838.0 → 827.7`** (`-10.3/step`), profiled decode `166.13 → 167.44 tok/s` (`+0.79%`).

---

## 2. Track B — Inkling-2-Mini Wide Asymmetric `Q4` KV Cache (`Codex Astra 6.3 high`, Card `5`)

Opt-in toggle: **`B70_INK_WIDE_KV_Q4`** (**default `0`**; non-Lossless wide only; Lossless/`f16` strictly ignores it; Xe-LPG rejects active request; `kv_format = 2` & `q4_tag = 4` in `WR` host prefix cache).
- **Footprint:** `1,216 B/tok/layer` vs `Q8_0` `2,112` / `FP16` `4,096` (`s32 ctx=8192` history `13.625 → 7.025 → 4.045 GiB`, **`-42.42%`** vs `Q8_0`, **`-70.31%`** vs `FP16`).
- **Safety Gates (ALL PASS):**
  - Lossless `f16` default-off `0-ULP` (with `B70_INK_WIDE_KV_Q4=1` set!): `INK_W25Z_LL_S16_0ULP_PASS=1 wr=(1600, 239)`, `INK_W25Z_LL_S32_0ULP_PASS=1 wr=(1600, 239)`.
  - Default `Q8_0` `s32` non-regression (`W25Y` vs `W25Z Q4=0`): `34.225 ms (935.0)` → **`34.155 ms (936.9)`**, **`match=512/512 (100.0%)`**.
  - `Q4` `WR` host prefix cache parity (`kv_format=2`): `INK_W25Z_Q4_WR_PASS=1 wr=(1600, 239) gen16_head=[157, 241, 248, 157, 241, 248]`.
  - Coherence (Python binary search, 96 tok): both `Q8_0` and `Q4` returned `rc=0` with clean, equivalent output.

### 2.1 Card 0 Live `Q8_0` vs `Q4` ABBA & `B70_PROF:inkling-wide` (NEO 26.44, Balanced)
| Config | `Q8_0` ms (`tok/s`) | **`Q4` ms (`tok/s`)** | Speedup | `attention` ms (`Q8 → Q4`) | VRAM (`Q8 → Q4`) | `tok_agree` |
|---|---:|---:|---:|---|---|---|
| **`s32_p2048`** (`ctx=8192`) | `34.200` (`935.7`) | **`32.640` (`980.4`)** | **`1.0478× (+4.78%)`** | **`10.442 → 8.436`** (**`-19.2%`, `1.238×`**) | **`24.93 → 21.89 GiB` (`-3.04`)** | `314/512` (`61.3%`) |
| **`s32_p4096`** (`ctx=8192`) | `37.060` (`863.5`) | **`35.375` (`904.6`)** | **`1.0476× (+4.76%)`** | **`12.495 → 9.790`** (**`-21.6%`, `1.276×`**) | `24.93 → 21.89 GiB` (`-3.04`) | `410/512` (`80.1%`) |
| `s16_p4096` (`ctx=8192`) | `26.152` (`611.8`) | `26.578` (`602.0`) | `0.9840× (-1.60%)`† | **`6.292 → 5.829`** (**`-7.4%`, `1.079×`**) | **`21.28 → 19.73 GiB` (`-1.55`)** | `209/256` (`81.6%`) |
| `s16_p8192` (`ctx=12288`) | *(timeout arm 4/4)* | — | — | — | **`22.31 → 20.33 GiB` (`-1.98`)** | — |

*†`s16_p4096` `B70_PROF` confirmed `attention` improved (`-0.463 ms`, `-7.4%`) and `wall` improved (`26.443 → 26.318 ms`, `-0.125 ms`), while `nvfp4 experts` shifted `+0.353 ms` (`11.369 → 11.722 ms`) due to different active experts under lossy `Q4` routing (`s32_p2048`/`s32_p4096` saw similar `+0.487/+0.468 ms` routing shift, overwhelmed by `-2.006/-2.705 ms` attention savings).*

### 2.2 Live `4×1` Inkling HTTP `s32` `Q4` Showcase (`0;1;2;3`, `slots=32`, `ctx=8192`, `balanced`, `B70_INK_WIDE_KV_Q4=1`, `B70_HOST_CACHE_MB=256`, `err=0`, `faults=0`, Peak VRAM **`22.185 GiB/card`**)
| Workload | Prompt | C | N | W25W `Q8_0` Out | **W25Z `Q4` Out** | Steady | Prefill | Hit % | Tasks/min | ITL p50/p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`shared_prefix`** | `2267` | 64 | 64/64 | `1,018.5` | **`1,049.4` (`+3.0%`)** | **`1,347.6` (`+2.7%`)** | **`20,018.5` (`+10.9%`)** | `80.4%` | **`245.9`** | `33.6 / 36.8` |
| `independent` | `2244` | 64 | 64/64 | `519.3` | `466.9` (`-10.1%`) | `997.0` | `5,443.9` | `0.0%` | `109.4` | `35.3 / 37.8` |

*Honest note:* `Q4` stays **opt-in (`default 0`)** because at `0%` prefix-cache hit (`independent C=64`) online `Q4` KV write/pack overhead trims uncached prefill (`6,170.2 → 5,443.9 tok/s`, TTFT `23.5 s`), whereas on shared-prefix / deep-context `s32` swarms and VRAM-constrained cards it delivers **`+3.0%` HTTP out (`1,049.4 tok/s`), `+10.9%` prefill (`20,018.5 tok/s`), `+4.76–4.78%` pure decode (`980.4 tok/s` `1×`!), and `-3.04 GiB/card` (`24.93 → 21.89 GiB`)**. Per-card loaded VRAM was `22.102 / 22.031 / 22.031 / 22.038 GiB` (peak `22.185 GiB`).
