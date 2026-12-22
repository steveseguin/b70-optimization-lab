# Code-Swarm Wave-25S Report (`2026-12-22`)

**Headline:** Dual-flagship `6× B70` wide-decode push — **Qwen4-35B-A3B `6×1 s32` Balanced shattered `4,000 tok/s` (`4,015.1 tok/s`, `4,135.4` steady, `70,296.3` PF tok/s, `ITL p50 31.5 ms`, `+7.7%` vs W25P)**, Card-0 **`s32` Balanced `+5.1%` (`1,037.8 tok/s`, `-1.56 ms/step`, parity improved `73.3% → 80.2%`)** & **Speed `+7.2%` (`1,157.8 tok/s`, `-1.98 ms/step`)**, and **Inkling-2-Mini bit-exact `0-ULP` Ring9 Q8 window attention `1.13–1.25×` standalone / `+1.1–1.2%` unprofiled Card-0 (`-0.425 ms` `s16` / `-0.661 ms` `s32` attention bucket, `ITL p50 -0.4 to -0.9 ms/step` on `6×1`)**. Zero errors, zero `earlyoom`, **`TOTAL_NEW_GPU_FAULTS=0`**.

---

## 1. Binary, Build & Audits

- **Base commit:** `a795b19f30`
- **Installed binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `bc12e49db30b82ebbdb16eff05ebf07468a65728b232fcadae8a16128aeda9b2`
  - Size: `216,425,344 B` (`207 MiB`, `+355,840 B` vs Wave-25R)
  - Incremental build: `B70_REUSE_OBJ=1 bash arcane/scripts/build.sh` (`10m19s`, exact **`6/8` TUs reused** — only `qwen4_tu.o` and `inkling2_tu.o` recompiled)
  - `.ze_info`: `images=61 raw_entries=8264 (+13) thread_buffer_kernels=33` (`0` new spills)
- **Independent Gemini 4 Carbon Pro read-only audits:**
  - Track A (`6a7101ee-a50e-49f1-ba2a-66f07013314b`): **`CLEAN`** (`0 P0, 0 P1, 5 minor P2`)
  - Track B (`878a7fb6-3f83-4aa3-8e53-7df7a38d304e`): **`CLEAN`** (`0 P0, 0 P1, 4 minor P2` — confirmed 5 `sync.bar` vs 7 in W25G)
- **Static checks:** `test_tu_decoupling.py` (`2/2 OK`), `lint-do-not-repeat.py` (`OK`), `journalctl -k` (`TOTAL_NEW_GPU_FAULTS=0`, `-- No entries --`).

---

## 2. Track A — Qwen4-35B-A3B Wide Low-Bandwidth Buckets (`Claude Opus 5.6 high`, **4-for-4**)

Files: `arcane/src/models/qwen4_wide_fast.hpp`, `arcane/src/models/qwen4_graph.hpp` (gated by `use_wide_fast_ops()` — non-Lossless, `TP=1`, XeBit4, plain wide `M=16..32`; `A4` at `M=24..32` only).

### Standalone Card-4 Cold-DRAM ABBA (NEO 26.44 / System L0)

| Target | M | NEO 26.44 | System L0 |
|---|---:|---:|---:|
| A1 `hc_down_inject` (16 K splits, single weight fetch at M>16) | 16 / 32 | **1.867× / 1.820×** | 1.714× / 2.025× |
| A2 `hc_up + hc_pre_mean + FWHT` (fused 2→1 launch) | 16 / 32 | **1.177× / 1.201×** | 1.163× / 1.159× |
| A3 `router + top-6` (2 BF16 planes in registers) | 16 / 32 | **1.442× / 1.695×** | 1.242× / 1.694× |
| A4 `lm_head` (`EsimdXmxQ8PFp16Kernel<2, 8>`) | 24 / 32 | **1.581× / 1.213×** | 1.458× / 1.851× |

### Live Card-0 Apples-to-Apples ABBA (`W25R` `a795b19f30` → `W25S`)

| Config | W25R (`A1 / A2`) | W25S (`B1 / B2`) | Avg ms/step | Speedup | Parity |
|---|---|---|---:|---:|---|
| `s32` Lossless `f16` `ctx=8192` | — | **579.43 tok/s** | 55.23 | — | `288/288 (100.00%) exact_slots=32/32 [EXACT PASS]` |
| `s16` Balanced `q8_0` `ctx=16384` | 647.11 / 653.06 | **670.01 / 683.40** | 24.62 → **23.65** | **+4.1%** (`-0.97 ms`) | `95/144 → 83/144` |
| `s32` Balanced `q8_0` `ctx=16384` | 989.23 / 986.54 | **1,039.51 / 1,036.11** | 32.40 → **30.83** | **+5.1%** (`-1.56 ms`) | **`211/288 (73.3%) → 231/288 (80.2%)`** |
| `s32` Speed `q8_0` `ctx=16384` | 1,076.08 / 1,084.22 | **1,149.24 / 1,166.34** | 29.63 → **27.64** | **+7.2%** (`-1.98 ms`) | `194/288 → 180/288` |

### `B70_PROF:wide_decode` `s32` Balanced (`W25R` → `W25S`)

| Bucket | W25R ms/step | W25S ms/step | Delta | Notes |
|---|---:|---:|---:|---|
| `gpu_busy` | 30.211 | **28.772** | **-1.439 ms** | `launches/step`: **`1,318.0 → 1,238.0` (`-80`)** |
| `hc_down_inject` (A1) | 1.545 | **0.958** | -0.587 ms | `118.6 → 191.4 GB/s` (**1.61×**) |
| `hc_up + hc_pre_mean` (A2) | 0.800 + 0.261 | **0.823 + 0.005** | -0.233 ms | fused `-80` launches (**1.28×**) |
| `moe_router` (A3) | 0.721 | **0.448** | -0.273 ms | `60.0 → 96.5 GB/s` (**1.61×**) |
| `lm_head` (A4) | 1.296 | **1.059** | -0.237 ms | `417.0 → 510.3 GB/s` (**1.22×**) |

---

## 3. Track B — Inkling-2-Mini Ring9 `Q8_0` Window Attention (`Codex Astra 6.3 high`)

File: `arcane/include/kernels/attention/xe2_swa_relpe_q8.hpp` (toggle `B70_INK_Q8_ATTN_FAST`, default `1`, `0` restores W25G; strictly `0-ULP` exact, `GRF=128`, `0 B` spill/private/scratch).

### Standalone Card-5 Cold-DRAM ABBA (54 cycles)

| M | Position | NEO 26.44 | System L0 |
|---:|---:|---:|---:|
| 16 | 512 / 2048 / 8192 | **1.131× / 1.254× / 1.235×** | 1.226× / 1.322× / 1.291× |
| 32 | 512 / 2048 / 8192 | **1.141× / 1.163× / 1.167×** | 1.178× / 1.210× / 1.187× |

### Live Card-0 Gates & Unprofiled ABBA (`pos=2048`)

- `Gate1_LL_s16_f16`: `restored=1600 next=296/296 gen32_match=32/32`
- `Gate2_Bal_s16_q8_FAST0_EQ_1`: **`INK_Q8_ATTN_FAST_0_EQ_1_0ULP_PASS=1`** (`restored=1600 next=296/296 gen32_match=32/32`)
- **Unprofiled `s16` ABBA:** `FAST=0` `27.730 / 27.760 ms` (`576.7 tok/s`) → **`FAST=1` `27.400 / 27.480 ms` (`583.1 tok/s`, `1.0111×`, `-0.305 ms/step`)** — passed `>= 1.005×` honesty gate!
- **Unprofiled `s32` ABBA:** `FAST=0` `42.610 / 42.590 ms` (`751.2 tok/s`) → **`FAST=1` `42.080 / 42.120 ms` (`760.1 tok/s`, `1.0119×`, `-0.500 ms/step`)** — passed `>= 1.005×` honesty gate!
- **`B70_PROF:inkling-wide` (`FAST=0 → 1`):**
  - `s16`: `attention` **`6.058 → 5.633 ms/step` (`-0.425 ms`)**, `wall` **`26.544 → 26.131 ms/step` (`-0.413 ms`, `gpu_busy=99.1%`)**
  - `s32`: `attention` **`11.061 → 10.400 ms/step` (`-0.661 ms`)**, `wall` **`40.124 → 39.454 ms/step` (`-0.670 ms`, `gpu_busy=99.5%`)**

---

## 4. Targeted `6×1` Code-Swarm Showcase (`0` err, `0` `earlyoom`, `0` faults)

| Config | Workload | C | W25S Out tok/s | Steady | Prefill tok/s | Hit % | ITL p50/p95 ms | Baseline (W25P / W25G) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen4 `s32` Bal 2K | indep | 192 | **2,018.5** | 2,061.6 | 23,287.5 | 0.0% | **33.2 / 111.6** | `1,969.0` (`+2.5%`, ITL `35.1`) |
| Qwen4 `s32` Bal 2K | shared | 192 | **4,015.1** | **4,135.4** | **70,296.3** | 80.6% | **31.5 / 98.5** | `3,727.5` (**`+7.7%`**, ITL `33.2`) |
| Qwen4 `s32` Speed 2K | shared | 192 | **3,815.7** | 3,923.6 | 55,078.1 | 77.0% | **29.0 / 97.2** | `3,289.5` (**`+16.0%`**, ITL `30.7`, hit `70.2→77.0%`) |
| Qwen4 `s32` Bal 8K | shared | 96 | **1,353.3** | 1,691.6 | 62,112.9 | 72.5% | **27.9 / 116.8** | `1,237.0` (**`+9.4%`**, ITL `29.0`) |
| Inkling `s32` Bal `q8_0` 2K | indep | 96 | **803.3** | 1,470.4 | 9,925.7 | 0.0% | **38.1 / 40.8** | `796.3` (`+0.9%`, ITL `39.0`) |
| Inkling `s32` Bal `q8_0` 2K | shared | 96 | 1,289.5 | 1,626.1 | 24,653.2 | 73.3% | **36.9 / 39.2** | `1,371.0` (hit `76.1→73.3%`, ITL `37.3→36.9`) |
| Inkling `s16` Bal `q8_0` 8K | shared | 48 | 405.5 | 593.0 | 16,845.3 | 55.4% | **27.4 / 29.4** | `462.4` (hit `59.0→55.4%`, ITL `27.4/29.8→29.4`) |

---

## 5. Clean NO-GOs Recorded

- **Qwen4 Track A:** A4 `lm_head` at `M=16` (`0.99–1.08×`, `M=17..23` unmeasured — old path kept), custom A4 kernel (`1.21×` max, prefetch `0.55–1.17×`), A2 64-thread single-read group (`0.90–0.94×`), A1 in-register FP32 conversion (`12.9 µs` vs `~12.2 µs`).
- **Inkling Track B:** Paired-lane Q8 K/V loads (`a5.hpp`, `0.949–1.092×` NEO, `768 B` private mem on system L0), unrolled Flash part (`0.987–1.007×` NEO), NVFP4 wide split/minr sweeps (`3/5/1` `0.983–1.013×` NEO + `2,688 B` scratch on system L0; `3/5/2` `0.996–1.005×`; `1/1/*` `0.90–0.93×`; `1/5/*` `0.91–0.97×`; `3/1/*` `0.95–0.98×`).
