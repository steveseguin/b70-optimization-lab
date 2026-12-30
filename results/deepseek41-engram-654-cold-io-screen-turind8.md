# DeepSeek-V4.1-Flash `#654` — MXFP8 Engram Cold Small-Row I/O Stage 1 Admission Screen (`6× B70 EP6`)

- **Verdict:** **`DECISIVE_STOP_NO_64_WORKER_POOL`**
- **Admission Gate (`>= 5.0%` cold exposed Engram wait):** **`0.0021%`** (**~2,380× below threshold** — STOP triggered)
- **Build 64-worker pool / Stage 2 CPU microbench?** **No** (stopping criterion cleanly honored; keep production `32`-worker default untouched)
- **Host:** `turind8` (`6× Intel Arc Pro B70 32 GiB BMG-G31`, EP6, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Storage:** `Samsung SSD 9100 PRO 1TB` (`nvme0n1`)
- **Engram Defaults:** `fast=1 workers=32 threads=32 lookahead=1 engram_raw_mxfp8=1 uring_direct=1 qd=8 cache_mb=64 staging_mib=2`, `B70_HOST_CACHE_MB=0`
- **Fault Gate:** **`TOTAL_NEW_GPU_FAULTS=0`** (`journal_fault_count=0`, `stderr_fault_count=0`, `dmesg_fault_delta=None` — kernel buffer restricted)
- **Date (UTC):** `2026-12-30T10:30:11Z`
- **Machine-Readable Receipt:** [`deepseek41-engram-654-cold-io-screen-turind8.json`](deepseek41-engram-654-cold-io-screen-turind8.json)

## Executive Summary

Under prebuilt `b70_engine` (`d73b71dcce9e`) with **production default** `32`-worker `io_uring` `O_DIRECT` + `lookahead=1` + `raw_mxfp8=1` and prefix cache disabled (`B70_HOST_CACHE_MB=0`), **99.998% of cold Engram NVMe I/O is completely hidden behind GPU prefill**:

- **`32K` (`32,768` unseen tokens, `1.11M` real `O_DIRECT` reads, `4.61 GiB` read):** exposed Engram wait = **`0.184 ms`** out of `9,872.74 ms` (**`0.0019%`**); NVMe utilization only **`18.88%`**.
- **`126K` (`126,000` unseen tokens, `4.23M` real `O_DIRECT` reads, `17.60 GiB` read):** exposed Engram wait = **`0.767 ms`** out of `36,424.97 ms` (**`0.0021%`**); NVMe utilization only **`17.76%`**.
- **Cold−warm delta is NOT Engram:** `run_32k` cold−warm was `964.88 ms`, of which chunk `pos=0 M=512` alone accounted for **`885.70 ms`** (`1012.4` vs `126.7 ms`; `pos=0` Engram wait `0.011 ms`). `run_128k` cold−warm was `620.42 ms`, of which `pos=0 M=512` alone was **`608.00 ms`** (`737.1` vs `129.1 ms`; `pos=0` Engram wait `0.005 ms`).
- **Action:** **Stop `#654` at Stage 1.** Do not add a 64-worker pool or run Stage 2 CPU microbenchmarks against this already-hidden I/O path.

## Artifact Digests

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `b70_engine` (full) | — | `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` |
| `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (full) | — | `adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887` |
| `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (1 MiB prefix) | 5,782,365 | `9200f0abe68dcf16222842c00d8a2b663f523801eb27f3abf2a2cb051212788d` |
| `DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` (1 MiB prefix) | 202,758,032,592 | `f6f573a53d29344808e226f89ed14dcca3fc1f7bd34f3b74fe4255ab63c0fd9b` |

## Stage 1 Screen Measurements (`restored=0` on all passes)

| Run | Pass | `configured_ctx` | `actual_prompt_tokens` | Feed / TTFT (ms) | Prefill (tok/s) | Wait e0 / e1 (ms) | Total Wait (% of Prefill) | NVMe Reads (MiB) | IOPS | Avg Lat (ms) | NVMe Util | Avg QD | CPU Cores | VmRSS (MiB) |
|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| `run_32k` | `cold_unseen` | 65,536 | 32,768 | 9,872.74 | 3,319.04 | 0.086 / 0.098 | **0.184 (0.0019%)** | 1,110,100 (4,609.5 MiB) | 112,388 | 0.208 | 18.88% | 219.18 | 2.74 | 2,523 |
| `run_32k` | `warm_repeat` | 65,536 | 32,768 | 8,907.86 | 3,678.55 | 0.080 / 0.089 | **0.169 (0.0019%)** | 1,092,714 (4,537.3 MiB) | 122,621 | 0.197 | 17.29% | 24.15 | 2.76 | 2,523 |
| `run_128k` | `cold_unseen` | 131,072 | 126,000 | 36,424.97 | 3,459.17 | 0.354 / 0.413 | **0.767 (0.0021%)** | 4,233,903 (17,603.7 MiB) | 116,183 | 0.196 | 17.76% | 42.33 | 2.66 | 2,506 |
| `run_128k` | `warm_repeat` | 131,072 | 126,000 | 35,804.55 | 3,519.11 | 0.310 / 0.373 | **0.683 (0.0019%)** | 4,203,420 (17,454.4 MiB) | 117,340 | 0.200 | 16.95% | 23.53 | 2.66 | 2,417 |

### RowCache & Prompt Diversity Summary (combined cold + warm per process)

- **`run_32k`:** `bytes=35,921,984`, `hits=694,638`, `misses=2,203,168` (`76.0%` miss), `evictions=2,072,096`; prompt `uniq_tok=1,687` (`5.15%`), `uniq_bi=0.2911`, `uniq_tri=0.5358`.
- **`run_128k`:** `bytes=35,921,984`, `hits=2,710,129`, `misses=8,424,401` (`75.7%` miss), `evictions=8,293,329`; prompt `uniq_tok=2,271` (`1.80%`), `uniq_bi=0.1659`, `uniq_tri=0.3875`.

## Honest Caveats

- No system-wide OS page cache flush (`drop_caches`) was performed; `io_uring` `O_DIRECT` bypasses the OS page cache directly, so even `warm_repeat` issued `4.54 / 17.45 GiB` of real NVMe reads (matching the `~76%` `RowCache` miss rate).
- The synthetic varied-prose generator produced moderate n-gram diversity rather than web-scraped text, yet still forced `~76%` `RowCache` misses and `4.23M` real `O_DIRECT` reads at `126K` with only `0.767 ms` (`0.0021%`) exposed wait and `17.8%` NVMe utilization.
- `engram_wait_ns` in `DeepSeek41EngramReader::consume()` measures the full blocking wait until the `io_uring` batch completes before gathering the already-loaded `264 B` raw MXFP8 rows; `lookahead=1` overlaps the entire read inside the preceding chunk's GPU execution.
