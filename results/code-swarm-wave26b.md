# Wave-26B Report — Qwen4 `UD-Q4_K_XL` Wide `M=16..32` Overhaul (**`+32.32%` `s32` Bal [`1,141.7 tok/s`]**, **`+33.83%` `s32` Speed [`1,243.8 tok/s`]**, **`+30.23%` `s16` Bal**, **`+29.23%` `s16` Speed**, **`-8.875 ms` / `-560` lnch/step**, **`4×1` HTTP `C=64` `shared: 1,502.7 tok/s`**, `ITL p50 -19.3%`) & Inkling-2-Mini `DFlash-2` `0-ULP` Fast Path (**`drafter context 0.171 → 0.118 ms [-31.0%]`**, `draft launches 81 → 71`, **`4×` LL `+0.46% / +0.64%`**, **`1×` Bal `+0.59% / +0.51%`**, `TOTAL_NEW_GPU_FAULTS=0`)

- **Date:** 2026-12-22
- **Base Commit:** `49b0d9c8f8` (Wave-26A)
- **Tracked Source Files (4 files, strict 2-TU isolation: `qwen4_tu.o` + `inkling2_tu.o` ONLY):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_wide_fast.hpp`, `arcane/src/models/qwen4_graph.hpp`
  - Track B (`inkling2_tu.o`): `arcane/src/models/inkling2_dflash2.hpp`, `arcane/src/models/inkling2_df2_fast.hpp` (new)
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `dd1f340e377e8247db34111394fec390a82f8a4ff23ceb43ad9112154958ad26` (`212 MiB`, `W26B_BUILD_SEC=868` [`14m28s`], `6/8` TUs reused)
  - `.ze_info` (`/tmp/w26b_zeinfo.json`): **`images=61 kernels=5055 (+25 vs W26A 5030) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) new_or_changed=0`**
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`71e6ff31`): **`NEEDS_FIX` (`0 P0 / 2 P1 / 6 minor P2s`)** — P1 #1: `B70_QWEN4_WIDE_FAST` defaults to `1` (explicitly requested; `--mode lossless` strictly excluded; `=0` restores exact old dispatch). P1 #2: latent FP16 overflow in `HeadQ6K` (`qwen4_wide_fast.hpp:956,968,972,984`) when `|sb * d| > 7.996` (verified `nonfinite=0` across all 248,320 rows of `Qwen4 UD-Q4_K_XL` `output.weight`, plus live coherence `rc=0` zero `NaN`/`Inf`; logged for a clean `v - 32` follow-up fix).
  - Track B (`3d6cc3bc`): **`CLEAN` (`0 P0 / 0 P1 / 5 minor P2s`)**
- **Hygiene & Safety:**
  - `test_tu_decoupling.py`: `2/2 OK` (`3.257s`)
  - `test_vit_fast_fp16.py`: PASS (`16` env cases, live `O mode 0->1->2->0`, `3` encoder identities)
  - `lint-do-not-repeat.py`: OK
  - ASan/UBSan `test_pack_abi_cpu.cpp`: `PACK_ABI_CPU_PASS bytes=256 checks=134`
  - ASan/UBSan `test_w25f_inkling_wide_cache_cpu.cpp`: `W25F_INKLING_WIDE_CACHE_CPU_PASS checks=14642298`
  - ASan/UBSan `test_w25z_inkling_q4_kv_cpu.cpp`: `W25Z_INKLING_Q4_WR_OK`
  - **Kernel Fault Audit (`journalctl -k --since "2026-12-22 11:36:37"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Qwen4-35B-A3B `UD-Q4_K_XL` Wide `M=16..32` Balanced/Speed Overhaul (`Claude Opus 5.6 high`, **13-for-13**, Card `4`)

Toggle: **`B70_QWEN4_WIDE_FAST=1`** (default `1`; `0` restores exact old dispatch). `--mode lossless` and `XeBit4` are strictly excluded (`HcUpMean` templated with byte-identical XeBit4 machine code). Guarded with `#ifndef B70_XE_LPG`, `q.is_in_order()`, type/shape/alignment checks.
- **Card-4 standalone cold-DRAM ABBA (NEO / System L0):** `lm_head` `Q6_K` **`3.59× / 3.65×`** (`M=32`), `hc_down_inject` **`2.83× / 2.02×`**, `hc_up+pre_mean` **`2.70× / 2.45×`**, `moe_router` **`2.08× / 2.11×`**, `gdn_qkv_gate` **`1.44× / 1.39×`**, `gdn_out` **`2.27× / 2.35×`**, `qsa_qkv` **`2.34× / 2.34×`**, `qsa_gate_out` **`2.30× / 2.37×`**, `shexp_gate_up` **`2.39× / 2.26×`**, `shexp_down+gate_add` **`3.67× / 3.07×`**, `gdn_beta_alpha` **`2.87× / 2.92×`**. `29/29` `GRF=128` `0 B` spill/priv/scr, `cos >= 0.99999987`, `top-1`/`top-8` 100% match.
- **Precision note:** Balanced/Speed Q8_0 wide uses 1 FP16 activation plane (`rel_l2 ~3e-4`, matching XeBit4 wide) vs 2 BF16 planes (`~2.5e-6`). `--mode lossless` untouched (`0-ULP`).
- **Audit P1 #2 note:** Latent FP16 overflow in `HeadQ6K` when `|sb * d| > 7.996` (`bias = s2 * hf(-32)` -> `±inf`/`NaN` on `q >= 32`); verified `nonfinite=0` across all 248,320 rows of Qwen4 `UD-Q4_K_XL` `output.weight` and clean live coherence (`rc=0`, zero `NaN`/`Inf`). Queued for a tiny `v - 32` follow-up fix.

### 1.1 Live Parity (`W26A` vs `W26B`, NEO 26.44)
- `UD-Q4_K_XL` `1× spec=0` Lossless `f16`: **`EXACT_MATCH=True`**
- `UD-Q4_K_XL` `1× DF2=7` Lossless `f16`: **`EXACT_MATCH=True`** (`193.34` vs `193.29 tok/s`)
- `UD-Q4_K_XL` `1× s32` Lossless `f16`: **`EXACT_ROWS=True`** (`49.03` / `48.78` / `48.73 ms`)
- `XeBit4` `1× DF2=7` Lossless `f16`: **`EXACT_MATCH=True`** (`240.08` vs `241.19 tok/s`)
- `XeBit4` `1× s32` Balanced `q8_0`: **`EXACT_ROWS=True`** (`22.80` vs `22.71 ms`)
- Coherence (`coh_q4g_s32_balanced`): `rc=0`, clean LRU cache generation, zero `NaN`/`Inf`.

### 1.2 Live Card-0 `PROF=0` ABBA (`Qwen4 UD-Q4_K_XL`, `q8_0`, `pos=512`, `ctx=4096`)
| Config | `W26A` (ms / tok/s) | `B(0)` (ms / tok/s) | `B(0)` Exact | **`B(1)` (ms / tok/s)** | Speedup vs `W26A` | vs `B(0)` | Token Agree |
|---|---:|---:|:---:|---:|---:|---:|---:|
| **`s32` Balanced** | `37.09` / `862.9` | `36.99` / `865.1` | `True` | **`28.03` / `1,141.7`** | **`1.323× (+32.32%)`** | `1.320×` | `373/512 (72.9%)` |
| **`s16` Balanced** | `26.22` / `610.1` | `26.05` / `614.1` | `True` | **`20.14` / `794.5`** | **`1.302× (+30.23%)`** | `1.294×` | `189/256 (73.8%)` |
| **`s32` Speed** | `34.43` / `929.4` | `34.41` / `929.9` | `True` | **`25.73` / `1,243.8`** | **`1.338× (+33.83%)`** | `1.338×` | `433/512 (84.6%)` |
| **`s16` Speed** | `24.09` / `664.1` | `24.09` / `664.0` | `True` | **`18.64` / `858.3`** | **`1.292× (+29.23%)`** | `1.292×` | `211/256 (82.4%)` |

### 1.3 Live `B70_PROF:wide_decode` (`Q4G s32 Balanced`, `W26A → W26B B(1)`)
- **Overall:** `wall` **`36.928 → 28.053 ms/step (-8.875 ms!)`**, `gpu_span` `36.256 → 27.366 ms`, `gpu_busy` `35.265 → 26.773 ms` (`97.3% → 97.8%`), **`launches 1,449.0 → 889.0 (-560.0/step)`**.
- **Per-bucket drops:** `lm_head` **`3.058 → 0.848 ms` (`3.606×`, `4→2` lnch, `492 GB/s`)**, `hc_down_inject` **`2.302 → 0.918 ms` (`2.508×`, `243→85`)**, `hc_up+hc_pre_mean` **`1.745 → 0.839 ms` (`2.080×`, `243→83`)**, `gdn_qkv_gate` **`2.848 → 2.150 ms` (`1.325×`, `60→30`)**, `gdn_out` **`1.829 → 1.220 ms` (`1.499×`, `90→60`)**, `qsa_qkv` **`1.109 → 0.540 ms` (`2.054×`, `60→20`)**, `shexp_gate_up` **`0.752 → 0.469 ms` (`1.603×`, `120→40`)**, `shexp_down+gate_add` **`0.771 → 0.234 ms` (`3.295×`, `80→40`)**, `moe_router` **`0.782 → 0.422 ms` (`1.853×`)**, `qsa_gate_out` **`0.500 → 0.260 ms` (`1.923×`, `40→20`)**, `gdn_beta_alpha` **`0.583 → 0.199 ms` (`2.930×`)**.
- **Next prime Wave-26C target:** `gdn_fused` is now **`5.502 ms` (`19.61%` of wall!)**, behind `moe_gate_up` (`7.586 ms`) + `moe_down` (`4.033 ms`).

### 1.4 Live `4×1` HTTP Showcase (`Qwen4 UD-Q4_K_XL`, `0;1;2;3`, `slots=32`, `ctx=8192`, `balanced`, `kv=q8_0`, `drafter=none`, `B70_HOST_CACHE_MB=256`, `err=0`, `faults=0`, Peak VRAM **`26.49 GiB/card`**)
| Workload | C | N | `B(0)` Out / Steady / ITL p50 | **`B(1)` Out / Steady / ITL p50/p95** | Gain vs `B(0)` | PF tok/s | Hit % | Tasks/min |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **`shared_prefix`** (`2046`) | 64 | 64/64 | `1,436.2` / `1,553.9` / `31.1 ms` | **`1,502.7` / `1,644.9` / `25.1 / 29.4 ms`** | **`+4.6%` (`+5.9%` steady, `-19.3%` ITL)** | `28,734.0` | `72.7%` | **`352.2`** |
| **`independent`** (`1952`) | 64 | 64/64 | `915.6` / `1,343.2` / `31.6 ms` | **`994.2` / `1,560.4` / `25.9 / 31.2 ms`** | **`+8.6%` (`+16.2%` steady, `-18.0%` ITL)** | `12,689.5` | `0.0%` | **`233.0`** |

---

## 2. Track B — Inkling-2-Mini `DFlash-2` `0-ULP` Fast Path (`Codex Astra 6.3 high`, Card `5`)

Toggle: **`B70_INK_DF2_FAST=1`** (default `1`; `0` restores exact old packing and dispatch). `#ifndef B70_XE_LPG`, `q.is_in_order()`, alignment/shape/`M <= 8` guards.
- **Card-5 cold-DRAM ABBA (`0` mismatched words across all real-weight, scale-stress, ring, attention, and integrated drafter checks on both drivers; `66/66` `GRF=128` `0 B` spill/priv/scr, `tb=False`):**
  - `Gate/up + SiLU`: **`1.184×`** NEO / **`1.189×`** System L0 (`26.5M` FP16 words/driver)
  - `QKV` (2-tile planar Q4): **`1.322× / 1.322×`** (`23.6M` FP32)
  - `wo + Q4InputK`: **`1.185× / 1.202×`** (`8.8M` FP32)
  - `Attn/FFN conv proj`: **`1.204–1.212× / 1.204–1.225×`**
  - `Context inject` (`12 → 4/6` lnch, `18 → 6` at `M=8`): **`1.164–2.394×`** NEO / **`1.166–2.437×`** System L0 (`3.67B` ring FP16 words)
  - `Attention merge` (`7..32` spans): **`1.200–1.301× / 1.200–1.312×`** (`467.7M` FP32)
  - Integrated drafter capture SHA-256: `8c665b6e...` (`209.6 MB`, `81 → 71` launches, identical off vs on).

### 2.1 Live Parity & `PROF=0` ABBA (`Inkling-2-Mini-UD-IQ4_XS` + `dflash2-Inkling-2-Mini-Q8_0.gguf`, `--spec 7`, `gen=256`, NEO 26.44)
- **Parity (`gen=128`):** `1× LL` **`EXACT_MATCH=True`** (`172.78 / 173.00 / 172.74`); `4× LL` **`EXACT_MATCH=True`** (`276.10 / 275.60 / 277.56`).

| Config (`PROF=0`, `gen=256`) | `W26A` (`r1 / r2`, avg) | `B(0)` (`r1 / r2`, avg) | **`B(1)` (`r1 / r2`, avg)** | vs `W26A` | vs `B(0)` | Exact Toks |
|---|---:|---:|---:|---:|---:|:---:|
| **`1×` Lossless `f16`** (`acc=165/290`) | `156.92 / 156.91` (`156.91`) | `156.58 / 156.75` (`156.67`) | **`157.36 / 157.24` (`157.30`)** | **`+0.25%`** | **`+0.41%`** | **`True`** |
| **`4×` Lossless `f16`** (`acc=165/290`) | `248.60 / 248.35` (`248.47`) | `248.06 / 247.97` (`248.01`) | **`249.52 / 249.70` (`249.61`)** | **`+0.46%`** | **`+0.64%`** | **`True`** |
| **`1×` Balanced `f16`** (`acc=167/298`) | `170.58 / 171.10` (`170.84`) | `170.99 / 170.98` (`170.99`) | **`171.67 / 172.03` (`171.85`)** | **`+0.59%`** | **`+0.51%`** | **`True`** |

### 2.2 Live `B70_PROF=1` (`1×` Lossless) & `s32` Wide `Q8_0` Non-Regression
- **`inkling-draft` (`85` steps, `W26A → B(0) → B(1)`):** `gpu_busy` `0.949 / 0.950 →` **`0.899 ms/step (-50 µs, 1.056×)`**, **`launches 81.0 → 71.0 (-10)`** (`gate/up 0.201→0.179 [10→5]`, `norm+conv 0.154→0.143`, `qkv 0.094→0.083`, `wo 0.068→0.058 [10→5]`; `wall 0.996/0.987 → 0.980 ms` under profiling event overhead).
- **`inkling-accept` (`76` steps, `W26A → B(0) → B(1)`):** `wall` `0.196 / 0.194 →` **`0.142 ms/step (-54 µs / -27.6%!)`**, **`drafter context 0.171 / 0.172 → 0.118 ms (-31.0%!, 12.2 → 5.5 launches!)`**.
- **Combined `gpu_busy`:** `1.120 / 1.122 →` **`1.017 ms/step (-103 µs / -9.2%, 93.2 → 76.5 launches)`**.
- **`WIDE_S32_Q8` non-regression:** `W26A=32.34 ms (989.6 tok/s) → W26B=32.45 ms (986.3 tok/s) | match=512/512 (100.0%)`.
