# Wave-26J Code-Swarm & Wide QSA Decode Attention Report

- **Base commit:** `d5c6bd0ec9` (`Wave-26I`)
- **Unified binary:** `arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`
  - **SHA-256:** `cfaa435535ed8421c824f9f143f75a6e32bee307b29b6d35ff0e60ed23477080` (`215 MiB`)
  - **Incremental build:** `808 s`, **`7/8` TUs reused (`qwen4_tu.o` ONLY)**, `CLEAN_LPG_SYNTAX_RC=0`, `0` edits to `arcane/include/` or `qwen4_graph.hpp`
  - **ELF `.ze_info` vs W26I:** `images=61 (+0)`, **`kernels=5108 (+5 exact)`**, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, **`new_or_changed=[]`**
- **Kernel faults (`journalctl -k --since "2026-12-22 22:01:40"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — ESIMD/XMX Split-K Wide QSA Decode Attention (`Claude Opus 5.6 high`, **21-for-21**)

- **Files:** NEW `arcane/src/models/qwen4_wide_qsa_fast.hpp` (422 lines), EDIT `arcane/src/models/qwen4_wide_qsa.hpp` (+19/-1 lines)
- **Independent Audit (`Carbon Pro 759e23a9`):** **`GO` (`0 P0`, `0 P1`, `4` minor P2 notes)**
- **Design:** 1 WG per `(row, kv_head, split)` with 8 ESIMD threads × 32 dims, direct 2D block K/V loads into GRFs (2 barriers per 32 keys vs 2 per 8 keys in SIMT), hi/lo FP16 split of `Q` and softmax weights `P` for FP32-level precision, fast 4-thread-per-head ESIMD merge kernel, short-prompt routing via `split_count()` (beats legacy generic kernel by `1.4–10.3×`), strictly Balanced/Speed only (`Lossless` `0-ULP` unreachable), `#ifndef B70_XE_LPG`, kill-switch `B70_QWEN4_WIDE_QSA_ESIMD=0`.
- **Card-4 (`0000:a3:00.0`) standalone:** `Q8_0 s16@8K` `477.8 → 259.0 us` (**`1.85×`, `551 GB/s`**), `Q8_0 s32@8K` `1.95×` (`569 GB/s`), `Q8_0 s16@16K` **`2.03×` (`573 GB/s`)**, short `Q8_0 s16@200` vs generic `145.5 → 14.1 us` (**`10.3×`**), `FP16 s16@8K` `521.6 → 468.1 us` (`1.11×`, `574 GB/s`), `NSG=4 Q8_0 s16@8K` `1.53×` (`566 GB/s`). `414` accuracy rows with `0` failures (`rel <= 2.6e-6` random / `<= 1.5e-5` outlier), `15,408` empty dirty tiles clean, `4.52 GB` far-slot offset clean, `5/5` kernels `grf=128 spill=0 priv=0 tb=0`.

### 1.1 Live Card-0 Verification (`run_neo2644.sh`, `B70_QWEN4_WIDE_QSA_ESIMD=0` vs `1`)
- **Lossless `0-ULP` `f16` wide parity:** `XeBit4 EXACT=True`, `UD-Q4_K_XL EXACT=True`.
- **Paired chat-templated wide `4K`/`8K` quality (`needle_4k_mid`, `needle_8k_late`, `json_4k`, `code_4k` × `q8_0`/`f16`):** **`16/16 PASS` (`0 new_only_fail`, `0 coherence_bad`, `14/16 same=True`)**.
- **Ragged mixed per-slot positions (`slots=[6,1,5,2], lens=[17,513,2049,8191]`):** **`4/4 exact=True` (`step0_match=4/4` across all 4 model×KV combos)**.

### 1.2 Live Card-0 Unprofiled (`B70_PROF=0`) ABBA (`0 → 1 → 1 → 0`, **7-for-7 Wins**)

| Config | ESIMD=0 (ms / tok/s) | ESIMD=1 (ms / tok/s) | Full-Step Speedup |
|---|---:|---:|---:|
| **`xeb_s16_8k_q8`** | `17.07 ms` (`937.3`) | **`14.34 ms` (`1,115.5`)** | **`1.190×`** |
| **`xeb_s16_8k_f16`** | `25.70 ms` (`622.6`) | **`24.60 ms` (`650.4`)** | **`1.045×`** |
| **`xeb_s16_16k_q8`** | `22.41 ms` (`713.9`) | **`16.97 ms` (`942.7`)** | **`1.320×`** |
| **`xeb_s32_64_q8`** | `16.93 ms` (`1,890.0`) | **`16.45 ms` (`1,945.3`)** | **`1.029×`** |
| **`q4g_s16_8k_q8`** | `18.01 ms` (`888.5`) | **`15.61 ms` (`1,025.1`)** | **`1.154×`** |
| **`q4g_s16_8k_f16`** | `18.13 ms` (`882.5`) | **`17.25 ms` (`927.8`)** | **`1.051×`** |
| **`q4g_s16_16k_q8`** | `23.29 ms` (`687.0`) | **`17.87 ms` (`895.4`)** | **`1.303×`** |

*(Wave-26K lead: `xeb_s16_8k_f16` is `24.60 ms` vs `q4g_s16_8k_f16` `17.25 ms` — a `7.35 ms` gap worth profiling!)*

### 1.3 Live `B70_PROF=1` Bucket Proof (`s16 @ 8K Bal q8_0`)
- **`XeBit4`:** `qsa_attn` **`4.749 → 2.693 ms/step` (`1.763×`, `300.8 → 530.5 GB/s`)**; `wall` **`17.929 → 15.022 ms/step` (`1.194×`, `gpu_busy 90.5% → 93.1%`)**.
- **`UD-Q4_K_XL`:** `qsa_attn` **`4.810 → 2.640 ms/step` (`1.822×`, `297.0 → 541.0 GB/s`)**; `wall` **`18.772 → 16.080 ms/step` (`1.167×`, `gpu_busy 92.6% → 94.0%`)**.

---

## 2. Live `8K` HTTP `6×1` Code-Swarm Showcase (`run_neo2644.sh`, `slots=32`, `bal`, `q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0, faults=0`**)

| Cell | Workload (`ctx`) | Prompt | C | N | Out tok/s | Steady tok/s | Prefill tok/s | Hit % | Req/min | TTFT p50/p95 ms | ITL p50/p95 ms | Peak VRAM/card |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xeb_6x1_shared_esimd0` | `shared_prefix` (`10240`) | `7301` | 96 | 96/96 | `1,629.5` | `2,049.5` | `78,517.1` | `72.7%` | `381.9` | `5,591 / 7,417` | `25.7 / 110.0` | `23.299 GiB` |
| **`xeb_6x1_shared_esimd1`** | `shared_prefix` (`10240`) | `7301` | 96 | 96/96 | **`1,648.6`** (`+12.8%` vs W26I!) | **`2,058.1`** | `77,855.0` | `72.7%` | **`386.4`** | **`5,276`** / `7,942` | **`23.2 / 101.6`** | `23.297 GiB` |
| **`xeb_6x1_indep_esimd1`** | `independent` (`12288`) | `7616` | 48 | 48/48 | **`696.9`** | `1,217.0` | `29,224.1` | `0.0%` | **`163.3`** | `10,411 / 11,819` | **`20.9 / 22.1`** (`-14.0%` p95 vs W26I) | `22.359 GiB` |
| `q4g_6x1_shared_esimd1` | `shared_prefix` (`10240`) | `7301` | 96 | 96/96 | `1,382.4` | `1,691.2` | `60,745.6` | `72.7%` | `324.0` | `5,866 / 9,827` | `25.1 / 110.6` | `27.046 GiB` |
| `q4g_6x1_indep_esimd1` | `independent` (`12288`) | `7616` | 48 | 48/48 | `610.6` | `1,098.8` | `24,740.6` | `0.0%` | `143.1` | `12,148 / 13,860` | `21.4 / 23.9` | `26.106 GiB` |

### 2.1 First Live `#602` `replica_timing` Discovery (Huge Wave-26K Optimization Lead!)
All 6 replicas started within `0–3 ms` (`first_start_offset_ms`) and received identical request counts (`16` on `shared_prefix`, `8` on `independent`), yet **replica 0 finished first in 5-for-5 runs** with a massive **3.3–6.0 s straggler spread**:

| Cell | Fastest Replica (`last_ok` / `ttft p50`) | Slowest Replica (`last_ok` / `ttft p50`) | Spread |
|---|---|---|---|
| `xeb_6x1_shared_esimd0` | **R0:** `11,678 ms` (`4,435 ms`) | R3: `15,078 ms` (`6,887 ms`) | `+3.40 s` (`+29%`) |
| `xeb_6x1_shared_esimd1` | **R0:** **`10,757 ms`** (`4,006 ms`, `-921 ms` vs ESIMD=0!) | R5: `14,904 ms` (`7,501 ms`) | **`+4.15 s` (`+39%`)** |
| `xeb_6x1_indep_esimd1` | **R0:** `15,637 ms` (`9,528 ms`) | R2: `17,631 ms` (`11,628 ms`) | `+1.99 s` (`+13%`) |
| `q4g_6x1_shared_esimd1` | **R0:** `11,815 ms` (`4,526 ms`) | R4: `17,774 ms` (`9,593 ms`) | **`+5.96 s` (`+50%`)** |
| `q4g_6x1_indep_esimd1` | **R0:** `16,857 ms` (`10,103 ms`) | R5: `20,121 ms` (`13,344 ms`) | `+3.26 s` (`+19%`) |

*(Root-cause targets for Wave-26K: diagnose why R0 is 13–50% faster than R1–R5 — likely NUMA/socket locality, PCIe root, CPU affinity, or host-cache/prime routing — and evaluate least-loaded routing / NUMA-pinned workers in `universal_server.py`. Bringing R1–R5 up to R0 alone projects `XeBit4 6×1 shared C=96` past **2,200+ out tok/s**!)*

---

## 3. Track B — Open Draft PRs `#601`, `#602`, `#603` (`Kimi K3.2 Flash high`, `39 s`, Host Python/Tests ONLY)

- **Files:** `arcane/benchmarks/{qualify_wide_tasks,test_qualify_wide_tasks,bench_code_swarm,test_bench_code_swarm}.py` (`+228/-12`)
- **Independent Audit (`Carbon Pro 23f43827`):** **`GO` (`0 P0`, `0 P1`, `6` minor P2 notes)**
- **Applied:**
  - `#601`: strict native receipt join & announced worker card ordering in `qualify_wide_tasks.py` (`38/38 OK`)
  - `#602`: `replica_timing` JSON-only completion-tail diagnostic in `bench_code_swarm.py` (immediately found the R0-vs-R1..R5 50% straggler spread above!)
  - `#603`: strict SSE token usage validation rejecting bools/floats/negatives/mismatched totals (`6/6 OK`)
- **Tests:** `38/38` `test_qualify_wide_tasks`, `6/6` `test_bench_code_swarm`, `178/178` `test_universal_server`, `lint-do-not-repeat.py` exit `0`.
