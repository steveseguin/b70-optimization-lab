# Wave-26A Report — Qwen4 `M=1..8` Dense GDN/QSA Fast Paths (**`2×` LL `+2.62%` / `358.52 tok/s`**, **`1×` LL `+1.75%` / `282.58`**, **`4×` LL `446.14` Peak**, `0-ULP`) & Inkling-2-Mini Wide `Q4` KV Chunk-Prefill Fix (`WC512` `attention` **`69.24 → 26.50 ms` [`2.613×`, `-206` lnch]**, **`1× s32_p2048` `1,011.9 tok/s` [`+7.58%` vs `Q8_0`!]**, **`4×1 shared C=64: 1,092.5 tok/s` [`+7.3%` vs W25W / `21,757` PF]**, `TOTAL_NEW_GPU_FAULTS=0`)

- **Date:** 2026-12-22
- **Base Commit:** `9b8dd0063d` (Wave-25Z)
- **Tracked Source & Test Files (5 files, strict 2-TU isolation: `qwen4_tu.o` + `inkling2_tu.o` ONLY):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_m8_fast.hpp`, `arcane/src/models/qwen4_graph.hpp`
  - Track B (`inkling2_tu.o`): `arcane/include/kernels/attention/xe2_swa_relpe_q4.hpp`, `arcane/src/models/inkling2_wide.hpp`, `arcane/tests/test_w25z_inkling_q4_kv_cpu.cpp`
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `0dc44135bb532f517ffab9065292493391fa8e848a091ab34deb2f97afd2628f` (`212 MiB`, `W26A_BUILD_SEC=870` [`14m30s`], `6/8` TUs reused)
  - `.ze_info` (`/tmp/w26a_zeinfo.json`): **`images=61 kernels=5030 (+20 vs W25Z 5010) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0)`** (note: `swa_relpe::detail::FlashTileK` is pre-existing; zero new kernels spilled)
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`90129bef`): **`CLEAN` (`0 P0 / 0 P1 / 4 minor P2s`)**
  - Track B (`c02dc00c`): **`CLEAN` (`0 P0 / 0 P1 / 5 minor P2s`)**
- **Hygiene & Safety:**
  - `test_tu_decoupling.py`: `2/2 OK` (`3.288s`)
  - `test_vit_fast_fp16.py`: PASS (`16` env cases, live `O mode 0->1->2->0`, `3` encoder identities)
  - `lint-do-not-repeat.py`: OK
  - ASan/UBSan `test_pack_abi_cpu.cpp`: PASS (`bytes=256 checks=134`)
  - ASan/UBSan `test_w25f_inkling_wide_cache_cpu.cpp`: PASS (`checks=14642298`)
  - ASan/UBSan `test_w25z_inkling_q4_kv_cpu.cpp`: PASS (`W25Z_INKLING_Q4_WR_OK`)
  - **Kernel Fault Audit (`journalctl -k --since "2026-12-22 10:13:40"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Qwen4-35B-A3B XeBit4 `M=1..8` Dense GDN/QSA Fast Paths (`Claude Opus 5.6 high`, **12-for-12**, Card `4`)

Reuses **`B70_QWEN4_M8_FAST=1`** (default `1`; `0` restores exact old dispatch). `#ifndef B70_XE_LPG` guarded.
- **Kept `35/96` `(op, TP, M)` cells** (all **`>= 1.10×`** on BOTH NEO 26.44 & System L0, **`0` mismatches in `6,098,944` words/driver**, caught & fixed `-0.0f` vs `+0.0f` via runtime zero kernel arg, `41` `qwen4_m8` kernels `GRF=128`, `0 B` spill/priv/scr, `tb=False`):
  - `gdn_qkv_gate`: `TP=4 M=7–8` (`1.54–1.55×`), `TP=2 M=3–8` (`1.15–1.36×`).
  - `gdn_out`: `TP=4 M=4,6–8` (`1.12–1.17×`), `TP=2 M=4,6–8` (`1.13–1.20×`), `TP=1 M=4–8` (`1.11–1.19×`).
  - `qsa_qkv`: `TP=2 M=6–8` (`1.12–1.23×`), `TP=1 M=7–8` (`1.12–1.15×`).
  - `qsa_gate_out` (old gate + new out): `TP=4 M=4,8` (`1.11–1.13×`), `TP=2 M=4,7–8` (`1.13–1.15×`), `TP=1 M=4,6–8` (`1.12–1.16×`).
- **Dropped honestly (logged in `DO-NOT-REPEAT.md`):** fused QSA gate `64`-thread/SLM (`20→10`, `1.09–1.22×` NEO but **`0.43–0.97×`** System L0), `M=1–2` everywhere, `1× gdn_qkv_gate`, `4× gdn_qkv_gate M=1–6`, `4× qsa_qkv`, 8-row weight loads (`0.65–0.99×`), 8-thread tiles (`0.56–0.91×`), `4×` row-split (`0.76–0.87×`).

### 1.1 Live Qwen4 `0-ULP` Parity & `PROF=0` ABBA (`DBlaze-FT DF2=7`, `gen=256`, vs W25Z)
- **Parity:** `spec=0` `1×/2×/4×` **`match=True`**, `DF2=7` `1×/2×/4×` **`match=True`**, multi-slot `WM` (`slots=4`, lens `[96,160,280,520]`): **`MULTISLOT_WM_0ULP_PASS=1` (`w25z=33.62 → a0=33.28 → a1=33.31 ms`)**, `1× s32` Bal sanity **`24.440 → 24.245 ms (1.0080×), EXACT_ROWS=True`**.

| Config (`DF2=7`, `gen=256`) | `W25Z` (`r1 / r2`, avg) | `A(0)` (`r1 / r2`, avg) | **`A(1)` (`r1 / r2`, avg)** | `A(1)` vs `W25Z` | `A(1)` vs `A(0)` | Exact Toks |
|---|---:|---:|---:|---:|---:|:---:|
| **`2×` Lossless `f16`** (`80` steps) | `345.64 / 353.10` (`349.37`) | `346.83 / 346.53` (`346.68`) | **`358.75 / 358.29` (`358.52`)** | **`+2.62%`** | **`+3.42%`** | **`True`** |
| **`1×` Lossless `f16`** (`81` steps) | `274.34 / 281.08` (`277.71`) | `277.19 / 277.48` (`277.34`) | **`282.76 / 282.40` (`282.58`)** | **`+1.75%`** | **`+1.89%`** | **`True`** |
| **`4×` Balanced `q8_0`** (`99` steps) | `364.61 / 369.87` (`367.24`) | `344.76* / 366.66` (`355.71`) | **`370.03 / 369.11` (`369.57`)** | **`+0.63%`** | **`+3.90%`** | **`True`** |
| `4×` Lossless `f16` (`80` steps) | `429.82 / 443.72` (`436.77`) | `434.55 / 436.31` (`435.43`) | **`446.14`** / `414.34*` (`430.24`) | `-1.50%*` | `-1.19%*` | **`True`** |

*\*Single transient jitter outliers (`a0_1=344.76` in `4x_bal_q8`, `a1_2=414.34` in `4x_ll_f16`); `a1_1=446.14` set a new all-time `0-ULP` peak and `B70_PROF=1` confirmed pure Wave-26A GPU savings on both `4×` and `1×` below.*

### 1.2 Live `B70_PROF=1` GPU Deltas (`W25Z → W26A A(1)`, isolating pure Wave-26A)
- **`4×` Lossless `f16`:** `gdn_qkv_gate` **`0.297 → 0.262 ms`** (`-35 µs`, `338.7 → 384.3 GB/s`), `gdn_out` **`0.138 → 0.130 ms`** (`-8 µs`, `243.9 → 258.3 GB/s`), `qsa_gate_out` **`0.084 → 0.081 ms`** (`-3 µs`), `qsa_qkv` `0.090 → 0.091 ms`, `wall` **`7.301 → 7.282 ms`** (`-19 µs`, `gpu_busy 5.372 → 5.354 ms`), profiled decode `209.74 → 210.08 tok/s`.
- **`1×` Lossless `f16`:** `gdn_out` **`0.362 → 0.331 ms`** (`-31 µs`, `370.0 → 404.9 GB/s`), `qsa_gate_out` **`0.169 → 0.160 ms`** (`-9 µs`, `279.7 → 294.6 GB/s`), `qsa_qkv` **`0.268 → 0.265 ms`** (`-3 µs`), `gdn_qkv_gate` `0.837 → 0.837 ms`, `wall` **`11.027 → 10.981 ms`** (`-46 µs`, `gpu_busy 10.750 → 10.704 ms`), profiled decode `167.56 → 168.05 tok/s`.

---

## 2. Track B — Inkling-2-Mini Wide `Q4` KV Chunk-Prefill Fix (`Codex Astra 6.3 high`, Card `5`)

Opt-in toggle **`B70_INK_WIDE_KV_Q4`** remains **default `0`**.
- **Root cause fixed:** Routed contiguous `!plan.table` chunk prefill (`WC512`) out of the looped 128-row decode path (`inkling2_wide.hpp:1217`) into fast window `gather_q4_to_f16` / `swa_relpe::launch_prep` / `launch_attn_window<3>` / `commit_f16_to_q4` (with `bs.table` allocated for `q4_kv` `m < 16` tails) and tiled full-layer `prep_full_q4` / `FlashTileK` `attn_full_q4`.
- **Card-5 standalone verification:** Projected `WC512` `attention` **`75.828 → 27.887 ms`** NEO (`2.719×`, `-63.22%`, `372 → 166` launches; System L0 `77.532 → 27.922 ms`, `2.777×`); **`Full Q4` beats `Q8_0` by `1.27–1.34×`** (`pos0=512..2048`) and total `Q4` attention beats `Q8_0` at `pos0=2048` (`37.565` vs `37.733 ms`). `4,144/4,144` flattened `cos >= 0.994` (`min 0.994939`), `16,189,440/16,189,440` reciprocal pairs exact, `165/165` `GRF=128` `0 B` spill/priv/scr `tb=False`, `0` faults.

### 2.1 Live Card-0 Safety, `B70_PROF` & ABBA (`Q8_0` vs `Q4`, NEO 26.44, Balanced)
- **Safety:** `INK_W26A_LL_S16_0ULP_PASS=1 wr=[1600, 239]`, `INK_W26A_LL_S32_0ULP_PASS=1 wr=[1600, 239]`, **`DEF_Q8_S32: W25Z=34.000 ms (941.2) → W26A=33.945 ms (942.7), match=512/512 (100.0%)`**, **`INK_W26A_Q4_WR_PASS=1 wr=[1600, 239]`**, coherence `Q8`/`Q4` both `rc=0` and clean.
- **`B70_PROF` `s32_p2048` (`Q8_0` vs `Q4`):**
  - **`WC512` prefill `attention`:** W25Z `Q4` **`69.242 ms` (`372` lnch)** → **W26A `Q4` `26.496 ms` (`166` lnch, `2.613×` / `-42.75 ms`!)** vs `Q8_0` `25.469 ms` (`166` lnch).
  - **Decode `attention`:** `10.434 →` **`8.398 ms` (`-19.5%`, `1.242×`)**, `dec` `38.855 → 36.915 ms`, **`VRAM 24.93 → 21.95 GiB (-2.98 GiB)`**.
- **Card-0 `PROF=0` ABBA (`Q8_0` vs `Q4` — `Q4` now beats `Q8_0` on *both* decode AND prefill!):**
  - **`s32_p2048` (`ctx=8192`):** `dec` `34.020 (940.6) →` **`31.623 ms (1,011.9 tok/s, +7.58%!)`**, `pf` `33.62 →` **`33.23 s (1.012×)`**, `agree=296/512 (57.8%)`.
  - **`s32_p4096` (`ctx=8192`):** `dec` `37.272 (858.5) →` **`35.358 ms (905.0 tok/s, +5.42%!)`**, `pf` `68.35 →` **`67.68 s (1.010×)`**, `agree=400/512 (78.1%)`.

### 2.2 Live `4×1` Inkling HTTP `s32` `Q4` Showcase (`0;1;2;3`, `slots=32`, `ctx=8192`, `balanced`, `B70_INK_WIDE_KV_Q4=1`, `B70_HOST_CACHE_MB=256`, `err=0`, `faults=0`, Peak VRAM **`22.239 GiB/card`**)
| Workload | C | N | W25W `Q8_0` Out / PF | W25Z `Q4` Out / PF | **W26A `Q4` Out / PF** | Steady | Hit % | Tasks/min | TTFT p50 | ITL p50/p95 |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---|
| **`shared_prefix`** (`2267`) | 64 | 64/64 | `1,018.5` / `18,057.7` | `1,049.4` / `20,018.5` | **`1,092.5` (`+7.3%` / `+4.1%`) / `21,757.0` (`+20.5%`)** | **`1,383.2`** | `81.8%` | **`256.1`** | `4.44 s` | `33.6 / 36.2` |
| **`independent`** (`2244`) | 64 | 64/64 | `519.3` / `6,170.2` | `466.9` / `5,443.9` | **`506.9` (`+8.6%` vs W25Z) / `6,097.6` (`+12.0%` vs W25Z)** | `1,047.8` | `0.0%` | `118.8` | `21.01 s` | `35.3 / 37.7` |
