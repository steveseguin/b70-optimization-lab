# Wave-26E Report — Qwen4 `Q8_0` Sparse Prefill Attention XMX Kernel (**`P4096` `1.579×` / `6,422.7 tok/s`**, **`P8192` `1.850×` / `6,249.0 tok/s`**, **`qsa_attn` `9.40–9.75×` / `1,526–1,641 GB/s`**, **Opt-In `F16` `1.340×` / `6,489.2 tok/s`**, **`6×1` `8K` `shared` `1,417.7 tok/s` / `steady 1,827.7`**, **`indep` `24,014 tok/s` PF**), Inkling CI Gates (`#570`/`#563`), & Kimi K3.2 Flash Trial (`TOTAL_NEW_GPU_FAULTS=0`)

- **Date:** 2026-12-22
- **Base Commit:** `3ff20da684` (Wave-26D)
- **Tracked Source, Test & CI Files (4 files, strict 1-TU `qwen4_tu.o` rebuild: `7/8` TUs reused!):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_qsa_sparse_q8.hpp` (new), `arcane/src/models/qwen4_graph.hpp` (`+11`)
  - Track B (CI/tests only; zero `inkling2_*` changes): `arcane/tests/test_w25c_inkling_wide_chunk_cpu.cpp` (`#570`, tightened with Carbon Pro P3s), `.github/workflows/repository-hygiene.yml` (`#563`)
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `bc5e0629584fdb38203ab614d7e0d70079e265dbcb50abcc10a4f6f5c2ff2b34` (`213 MiB`, `W26E_BUILD_SEC=802`, **`7/8` TUs reused**)
  - `.ze_info` vs W26D: **`images=61 kernels=5065 (+2 vs W26D 5063) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) new_or_changed=[]`**
  - `CLEAN_LPG_SYNTAX_RC=0`: `intel_gpu_lnl_m -DB70_XE_LPG` `-fsyntax-only` `rc=0` (with `-Wno-unused-command-line-argument -Wno-unused-parameter` for pre-existing `xe2_ops.hpp:2682`; zero warnings/errors in `qwen4_qsa_sparse_q8.hpp`).
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`f8973f7d`): **`GO-WITH-FIXES`** — caught `[P1]` fixed `kVScale=64` FP16 overflow when Q8 `v_sc >= 1024.0h` (`|V| >= ~130,016`), `[P2]` unguarded `1/total` + `-1e38f` sentinel collision + tiny `V` underflow + malformed `-1`/future blocks scored as `0`, `[P3]` stale SLM load on partial chunks + `static_assert(TILES>0)` + comment. All applied and verified on Card 4 (`0000:a3:00.0`) before building.
  - Track B (`5be9be9a`): **`GO`** (`0 P0 / 0 P1`; off-repo `SUMMARY.md` count typo `23/32` vs `24/32` `NC PARITY FAIL` lines). Applied `[P3]` tightening to `test_w25c_inkling_wide_chunk_cpu.cpp` (full Q8 gather continuation line + `lo_decl < q4_commit` and `lo_decl < q8_commit`).
- **Host Hygiene & Safety:**
  - `tools/analyze_arcane_tu_coupling.py --check`: `0` violations, `0` unresolved; `test_analyze_arcane_tu_coupling.py`: `21/21 OK`; `test_tu_decoupling.py`: `2/2 OK`
  - `arcane/benchmarks/test_qualify_wide_tasks.py`: `16/16 OK`
  - `lint-do-not-repeat.py`: OK
  - ASan/UBSan: `test_pack_abi_cpu.cpp` `PASS (bytes=256 checks=134)`, `test_w25c_inkling_wide_chunk_cpu.cpp` `PASS (25401 checks, 0 failures)`, `test_w25z_inkling_q4_kv_cpu.cpp` `PASS` (`bmg` & `xe_lpg`)
  - **Live Kernel Fault Audit (`journalctl -k --since "2026-12-22 15:54:55"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Qwen4 `Q8_0` Sparse Prefill Attention ESIMD/XMX Kernel (`Claude Opus 5.6 high`, **16-for-16**, Card `4` `0000:a3:00.0`)

Replaces the 16-SG scalar SIMT fallback (`launch_qsa_sparse_attn_256<true>`, which re-read each K/V block `8×` per KV head with zero XMX DPAS) with a 1-WG-per-`(row, KV head)` 4-thread × 64-dim XMX DPAS kernel serving all 8 query heads from one K/V read (`L1=uncached, L2=cached`), keeping int8 codes exact in FP16, applying K scales outside DPAS, and packing query FP16 rounding residuals into the 8 idle DPAS lanes.

- **Toggles:** `B70_QSA_SPARSE_Q8_FAST=1` (default ON outside Lossless, `tree`, `wide`, `B70_XE_LPG`); bonus `B70_QSA_SPARSE_F16_FAST=0` (default OFF in Wave-26E; prime Wave-26F flip).
- **Card-4 Standalone (`0000:a3:00.0`, `0` faults, `GRF=128`, `0 B` spill/priv/scr/tb):**
  - Pre-fix (`top=512`, `M=1024..3884, pos0=0..8192`): `Q8_0` **`8.05–10.77×` (Sys L0) / `9.50–13.59×` (NEO 26.44)**; opt-in `F16` **`7.28–10.57×` / `8.47–11.30×`** vs shipped `f16-XMX`.
  - Post-audit-fix (`edge_p1` + `tfix`, `top=512`, `M=2048..3884`):
    - **`P1`/`P2` stress (`v_sc=16000 |V|~2e6`, mixed `1e-6/8192/0.25`, tiny `2e-6`, subnorm `1.2e-7`, malformed `-1`/future):** **5/5 `cos=1.00000000, bad=0`** (improved tiny `V` from `0.9999857` to `1.00000000`).
    - **Speed:** **NEO 26.44 `9.94–11.73×`** (`M=2048: 1.83–3.51 ms`, `M=3884: 5.04–7.11 ms`, `1,219–1,321 GB/s`); **System L0 `8.28–9.17×`** (`M=2048: 2.20–4.82 ms`, `M=3884: 6.15–8.50 ms`, `948–1,046 GB/s`).

### 1.1 Live Card-0 Parity, Coherence & `PROF=0` ABBA (`restored=0`, NEO 26.44)
- **`0-ULP` Lossless Parity (`3/3 EXACT=True`):** `q4g_spec0_ll` (`48` tok, `next=471`), `q4g_p4096_ll` (`32` tok, `next=12391`), `xeb_df2_ll` (`48` tok, `next=471`).
- **`q8_0` Balanced Coherence:** `xeb_p4096_bal_q8` & `q4g_p4096_bal_q8` both **`bad=False`, `n=64`, `uniq=47`** (identical clean code continuation).

| Model & Prompt (`--mode balanced --kv q8_0`) | W26D ms (`tok/s`) | W26E `FAST=0` ms (`tok/s`) | **W26E `FAST=1` ms (`tok/s`)** | Speedup vs `F0` / `W26D` |
|---|---:|---:|---:|---:|
| **`XeBit4 P4096`** | `1,007.0` (`4,067.7`) | `1,006.7` (`4,068.7`) | **`637.7` (`6,422.7`)** | **`1.579×` / `1.579×`** |
| **`XeBit4 P8192`** | `2,425.2` (`3,377.9`) | `2,423.6` (`3,380.1`) | **`1,310.9` (`6,249.0`)** | **`1.849×` / `1.850×`** |
| **`UD-Q4_K_XL P4096`** | `1,033.9` (`3,961.8`) | `1,034.9` (`3,958.0`) | **`657.2` (`6,232.9`)** | **`1.575×` / `1.573×`** |
| **`UD-Q4_K_XL P8192`** | `2,482.8` (`3,299.5`) | `2,483.3` (`3,298.8`) | **`1,355.2` (`6,044.9`)** | **`1.832×` / `1.832×`** |

- **Opt-in `B70_QSA_SPARSE_F16_FAST=1` (`XeBit4 P4096 --mode balanced --kv f16`):** `846.0 ms` (`4,841.6 tok/s`) → **`631.2 ms` (`6,489.2 tok/s`, `1.340×` / `+34.0%`!)** (kept default OFF in W26E; queued for Wave-26F flip).
- **Wide `s32` Decode Non-Regression (`512`-tok seed → `12` `W` steps):**
  - `q4g_s32_bal_q8`: `17.81 → 17.77 ms` (`1,796.7 → 1,800.3 tok/s`), **`EXACT_ROWS=True`**
  - `xeb_s32_bal_q8`: `16.56 → 16.54 ms` (`1,932.4 → 1,934.7 tok/s`), **`EXACT_ROWS=True`**

### 1.2 Live `[B70_PROF:prefill]` (`P4096`, `2,048` tok/step, Balanced `q8_0`)
- **`XeBit4`:** `wall` **`504.959 → 321.176 ms/step` (`-183.78 ms`, `1.572×`)**; **`qsa_attn` `203.670 ms (40.33%, 168.3 GB/s) → 20.888 ms (6.50%, 1,640.9 GB/s, `9.75×`!)**.
  - Next Wave-26F targets: `moe_gate_up` `72.42 ms` (`22.55%`) + `moe_down` `41.69 ms` (`12.98%`) = **`114.11 ms` (`35.5%`)**; `hc_combine/down_inject/up` = **`79.91 ms` (`24.9%`)**.
- **`UD-Q4_K_XL`:** `wall` **`518.528 → 330.015 ms/step` (`-188.51 ms`, `1.571×`)**; **`qsa_attn` `211.241 ms (40.74%, 162.3 GB/s) → 22.465 ms (6.81%, 1,525.7 GB/s, `9.40×`!)**.
  - Next Wave-26F targets: `hc_*` = **`84.25 ms` (`25.5%`)**; `moe_*` = **`73.22 ms` (`22.2%`)**; `gdn_qkv_gate` = **`40.92 ms` (`12.4%`)**.

### 1.3 Live `8K` HTTP Code-Swarm Showcase (NEO 26.44, `slots=32`, `balanced`, `kv=q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0`, `faults=0`**)
| Model / Topology | Workload (`ctx`) | Prompt | C | N | Out tok/s | Steady tok/s | Prefill tok/s | Hit % | ITL p50/p95 ms | Tasks/min | Peak VRAM/card |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`XeBit4` `6×1`** | `shared_prefix` (`10240`) | `7300` | 96 | 96/96 | **`1,417.7`** (`+2.7%` vs W25U `1,381.0`) | **`1,827.7`** (`+5.3%`) | **`63,443.0`** | `72.7%` | **`25.6 / 119.7`** | **`332.3`** | `23.311 GiB` |
| **`XeBit4` `6×1`** | `independent` (`12288`) | `7624` | 48 | 48/48 | **`594.2`** | **`1,113.6`** | **`24,014.0`** (`4,002/card`!) | `0.0%` | **`22.2 / 24.7`** | **`139.3`** | `22.324 GiB` |
| **`UD-Q4_K_XL` `4×1`** | `shared_prefix` (`12288`) | `6244` | 64 | 64/64 | **`962.7`** | **`1,242.5`** | **`38,302.1`** | `65.5%` | **`26.3 / 86.0`** | **`225.6`** | `26.688 GiB` |
| **`UD-Q4_K_XL` `4×1`** | `independent` (`12288`) | `7587` | 32 | 32/32 | **`390.6`** | **`756.2`** | **`16,012.0`** (`4,003/card`!) | `0.0%` | **`22.7 / 25.9`** | **`91.5`** | `26.102 GiB` |

---

## 2. Track B — Kimi K3.2 Flash Trial (`kimi-code/k3.2-flash`, `omp/19.8.10`, `--thinking high`, `18m47s`, Card `5` `0000:e3:00.0`)

- **Part B1 (PASS):** Updated `arcane/tests/test_w25c_inkling_wide_chunk_cpu.cpp` (`#570`, later tightened per Carbon Pro P3s to **`25,401 checks, 0 failures`**) and registered `arcane/tests/test_w25z_inkling_q4_kv_cpu.cpp` in `.github/workflows/repository-hygiene.yml` (`#563`, `bmg` & `xe_lpg` `W25Z_INKLING_Q4_WR_OK`, `YAML OK`).
- **Part B2 (Cleanly Dropped — `0`-line diff on `inkling2_df2_fast.hpp` & `inkling2_dflash2.hpp`):**
  - `Conv0E<64>` failed `0-ULP` parity on **`24/32`** input combinations (`buf=parts`) on both drivers and was cleanly dropped before timing.
  - Standalone full-TU reference binaries hit Level Zero `Internal linker error` (mixed `spir64`/`genx64` module triples from `Q4GemmK`'s `SYCL_EXTERNAL` DPAS), causing 3 transient `bcs` resets on Card 5 at `15:25:57`, `15:28:31`, `15:30:23` (driver recovered cleanly; standalone `small_aot` ran end-to-end afterward with 0 new faults).
- **Ledger Assessment:** Fast, disciplined, strictly obeyed scope & timebox, honest zero-sunk-cost drop on failing `0-ULP` gates. Suitable at `--thinking high` (standard) / `--thinking max` (hardest kernel math); keep an eye on standalone mixed-triple linker friction and double-check summary counts (`23/32` typo vs `24/32` actual log lines).
