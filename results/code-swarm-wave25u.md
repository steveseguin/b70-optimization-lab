# Code-Swarm Wave-25U Report (`2026-12-22`)

**Headline:** Qwen4-35B-A3B wide decode Round 2 (`7/8` TUs reused — `qwen4_tu.o` only) cut **`310` launches/step (`1,238 → 928`, `-25.0%`)** and **`-1.498 ms/step` `gpu_busy`**, lifting Card-0 **`s16` Balanced `+10.9%` (`741.3 tok/s`, parity `57.6% → 79.2%`!)**, **`s32` Balanced `+5.5%` (`1,089.4 tok/s`, `-1.61 ms/step`)**, **`s32` Speed `+3.3%` (`1,184.8 tok/s`, `-0.89 ms/step`)**, and slashing **`ITL p50` across every `6×1` cell (`-0.8 to -2.1 ms/step`, `8K` `1,381.0 tok/s` / `ITL 25.8 ms`, `2K indep` `2,469.2` steady!)**. Paired with **`Arcane L0 Runtime` Phase 3 `dlopen()` `.so` pack proof (`GO` for pilot)** and **multi-card 1C (`mc1c`: `2.72M–2.89M launches/s` across 4 cards, `1.58×` vs `queue::submit`!)**. Zero errors, zero `earlyoom`, **`TOTAL_NEW_GPU_FAULTS=0`**.

---

## 1. Binary, Build & Audits

- **Base commit:** `9ee7291267`
- **Installed binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `e2f814fa9e3fee028411a7bd209679ccaa4d95d27762881d4aad9fd9e91598e2`
  - Size: `216,672,224 B` (`207 MiB`, `+246,880 B` vs Wave-25S)
  - Incremental build: `B70_REUSE_OBJ=1 bash arcane/scripts/build.sh` (exact **`7/8` TUs reused** — `qwen4_tu.o` only)
  - `.ze_info`: `images=61 raw_entries=8272 (+8) thread_buffer_kernels=33` (`0` new spills)
- **Carbon Pro Audit (Track A, `fade5f5c-569c-4c5f-983c-87eb9a199fa4`):** **`CLEAN`** (`0 P0, 0 P1, 3 minor P2`; folded short-circuit `XeBit4MetaRegistry::get` guard in `qwen4_graph.hpp:8741-8749`).
- **Static checks:** `test_tu_decoupling.py` (`2/2 OK`), `lint-do-not-repeat.py` (`OK`), `journalctl -k` (`TOTAL_NEW_GPU_FAULTS=0`).

---

## 2. Track A — Qwen4 Wide Low-BW Round 2 (`Claude Opus 5.6 high`, **6-for-6**)

Files: `arcane/src/models/qwen4_wide_fast.hpp`, `arcane/src/models/qwen4_graph.hpp` (gated by `use_wide_fast_ops()` — non-Lossless, `TP=1`, XeBit4, plain wide `M=16..32`, `#ifndef B70_XE_LPG`).

### Standalone Card-4 Cold-DRAM ABBA (NEO 26.44 / System L0)

| Bucket | Launches/layer | NEO `M=16` | NEO `M=32` | System `M=16` | System `M=32` |
|---|---|---:|---:|---:|---:|
| U1 `gdn_qkv_gate` | 2 → 1 | **1.914×** | **1.522×** | 2.038× | 1.489× |
| U2 `gdn_out` | 3 → 2 | **2.355×** | **1.818×** | 2.461× | 1.794× |
| U3 `shexp_gate_up` | 3 → 1 | **3.040×** | **1.511×** | 3.072× | 1.431× |
| U4 `shexp_down` (absorbs `gate_add`) | 3 → 1 | **3.295×** (`3.635×` incl.) | **1.424×** (`1.863×` incl.) | 2.596× | 1.395× |
| U5 `qsa_qkv` | 7 → 2 | **3.667×** | **1.834×** | 3.878× | 1.855× |

### Live Card-0 Apples-to-Apples ABBA (`W25S` → `W25U`)

| Config | W25S (`A1 / A2`) | W25U (`B1 / B2`) | Avg ms/step | Speedup | Parity |
|---|---|---|---:|---:|---|
| `s32` Lossless `f16` `ctx=8192` | — | **579.33 tok/s** | 55.24 | — | `288/288 (100.00%) exact_slots=32/32 [EXACT PASS]` |
| `s16` Balanced `q8_0` `ctx=16384` | 667.95 / 668.72 | **737.03 / 745.62** | 23.94 → **21.59** | **+10.9%** (`-2.36 ms`) | **`83/144 (57.6%) → 114/144 (79.2%)`** |
| `s32` Balanced `q8_0` `ctx=16384` | 1,032.61 / 1,032.71 | **1,089.97 / 1,088.74** | 30.99 → **29.38** | **+5.5%** (`-1.61 ms`) | `231/288 → 220/288` (`exact_slots=19/32`) |
| `s32` Speed `q8_0` `ctx=16384` | 1,148.00 / 1,145.98 | **1,183.98 / 1,185.55** | 27.90 → **27.01** | **+3.3%** (`-0.89 ms`) | `180/288 → 176/288` (`exact_slots=13/32`) |

### `B70_PROF:wide_decode` `s32` Balanced (`W25S` → `W25U`)

| Bucket | W25S ms/step | W25U ms/step | Launches | Notes |
|---|---:|---:|---|---|
| `gpu_busy` | 28.753 | **27.255** | **1,238 → 928** | **`-1.498 ms/step`, `-310` launches!** |
| `gdn_qkv_gate` (U1) | 1.271 | **0.939** | 60 → 30 | `316.7 → 428.7 GB/s` |
| `gdn_out` (U2) | 0.803 | **0.731** | 90 → 60 | `166.8 → 183.3 GB/s` |
| `qsa_qkv` (U5) | 0.459 | **0.267** | 70 → 20 | `265.1 → 455.0 GB/s` |
| `shexp_gate_up` (U3) | 0.384 | **0.326** | 120 → 40 | fused sigmoid gate |
| `shexp_down` (U4) | 0.337 | **0.307** | 120 → 40 | absorbs `shexp_gate_add` |
| `shexp_gate_add` | 0.091 | **0.000** | 40 → 0 | eliminated! |
| *(bonus cascade)* `moe_gate_up` / `moe_down` / `gdn_fused` | `11.814 / 4.896 / 3.908` | **`11.448 / 4.770 / 3.691`** | — | `1,000 / 1,213 / 614 GB/s` |

### Targeted Qwen4 `6×1` Showcase (`0` err, `0` `earlyoom`, `0` faults)

| Config | Workload | C | W25U Out tok/s | Steady | Prefill tok/s | Hit % | ITL p50/p95 ms | vs W25S |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `s32` Bal 2K | indep | 192 | **2,045.7** | **2,469.2** | 23,289.0 | 0.0% | **32.0 / 112.6** | `2,018.5` (`+1.3%`, steady `+19.8%`, ITL `33.2→32.0`) |
| `s32` Bal 2K | shared | 192 | 3,468.5 | 3,561.5 | 48,996.4 | 75.6% | **30.7 / 104.0** | hit `80.6→75.6%`, prompt `1602→1661`, **ITL `31.5→30.7`** |
| `s32` Speed 2K | shared | 192 | 3,588.3 | 3,682.7 | 47,479.3 | 73.4% | **28.2 / 100.4** | hit `77.0→73.4%`, prompt `1602→1661`, **ITL `29.0→28.2`** |
| `s32` Bal 8K | shared | 96 | **1,381.0** | **1,735.4** | **62,322.8** | 72.5% | **25.8 / 112.3** | `1,353.3` (**`+2.0%`, ITL `27.9→25.8 ms`!**) |

---

## 3. Track B — Phase 3 `dlopen()` `.so` Pack Proof (`Codex Astra 6.3 high`, Card 5)

- **Verdict:** **`GO` for 7-pack lossless pilot** (`libarcane_{mla_moe,qwen4,qwen35,muse,other_models,lfm3,inkling2}.so` + `B70_STATIC_PACKS=1` fallback). `NO-GO` for claiming big startup/PSS wins on small synthetic packs.
- `0-ULP` across `2,228,224` FP32 outputs/family; **clean `dlclose()` teardown** on both NEO 26.44 and System L0.
- Incremental relink: **`2.09 s → 0.88 s` (`-58%`)** (`libpack_a.so` `8.54 MiB` vs `host_static` `17.04 MiB`).
- Steady ABBA `dlopen/static` wall ratio: **`0.9964×` NEO / `1.0013×` System L0** (zero overhead).
- Cold startup `+0.6 ms`; 6-process PSS saved `0.82 MiB` NEO / `0.67 MiB` System L0 (real `b70_engine` scale needed to measure `171 MiB` bundle savings).

---

## 4. Multi-Card 1C (`mc1c`, 1 Card/Thread, Cards 0..5, `0-ULP`)

| Driver | Cards | `queue::submit` ms | `nd_launch` ms | `L0Kernel::launch` ms | L0 launches/s | L0 vs submit |
|---|---:|---:|---:|---:|---:|---:|
| NEO 26.44 | 1 | 0.899 | 0.806 | **0.621** | 805k | 1.45× |
| NEO 26.44 | 2 | 1.126 | 1.040 | **0.758** | 1,319k | 1.48× |
| NEO 26.44 | 4 | 1.158 | 1.031 | **0.735** | **2,722k** | **1.58×** |
| NEO 26.44 | 6 | 1.299 | 1.267 | `1.322` (`0.775` submit only) | 2,269k | `0.98×` wall |
| System L0 | 4 | 1.086 | 0.904 | **0.692** | **2,889k** | **1.57×** |
| System L0 | 6 | 1.949 | 1.286 | **1.246** | **2,407k** | **1.56×** |

*Separate physical cards relieve the single-card contention seen in Wave-25T through four cards. At six cards, aggregate L0 launch rate falls by 16.6% (NEO) / 16.7% (System L0) relative to four cards. NEO's six-card submit-only time is not comparable to the queue wall time; the matched wall ratio is 1.299 / 1.322 = 0.98×. System L0 retains its 1.56× six-card wall-time improvement over `queue::submit`. This is a microbenchmark, not model-serving throughput or proof of the sole cause of contention. Recheck six-card wall time and per-card completion spread before assuming the four-card gain carries over to EP6.*
