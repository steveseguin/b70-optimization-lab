# Issue #644 — Live 6x B70 Wave-28B Dense INT8 Dispatch Proof & P2K/P4K/P8K DSpark Yield (TurinD8)

- **Verdict:** **`PASS`** (final `#644` auditor gap closed!)
- **Lane:** `b70-644-p2k4k8k-dspark-yield-turind8`
- **Host / GPUs:** `steve-TURIND8-2L2T`, `6x Intel Arc Pro B70 32 GiB BMG-G31` (`EP6`, `0000:03:00.0..0000:e3:00.0`)
- **Binary:** `b70_engine` (post-W75M5F `dfe0b2a829`, SHA-256 `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, zero edits, zero compiles)
- **DSpark Drafter (`--spec 5`):** `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (SHA-256 `d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c`)
- **Protocol:** `EP6 --kv f16 --spec 5 --slots 1 --ctx 10240`, unprofiled (`B70_PROF=0`, `B70_DSV41_BLOCK_PROFILE=0`, `B70_HOST_CACHE_MB=0`), ABBA `A1 -> B1 -> C1 -> B2 -> A2` (15 fresh isolated `--serve` processes, frozen identical prompt token IDs per length, `thinking=False`, compact raw JSON tasks).
- **Results JSON:** `results/deepseek41-644-dspark-yield-turind8.json` (contains full raw generated token-ID arrays + SHA-256 for all 15 runs, full startup banners, full DSpark stats lines, and decoded outputs).

## 1. Runtime Dispatch Proof (`B70_DSV41_Q8P_INT8_XMX` Startup Banner)

All **15/15** runs passed strict startup banner verification:
- **Arm A** (Balanced default, `B70_DSV41_Q8P_INT8_XMX=1`): `q8p_int8_xmx=1 moe_int8_xmx=1` (5/5)
- **Arm B** (Balanced rollback, `B70_DSV41_Q8P_INT8_XMX=0`): `q8p_int8_xmx=0 moe_int8_xmx=1` (5/5)
- **Arm C** (Lossless oracle): `q8p_int8_xmx=0 moe_int8_xmx=0` (3/3)

Sample captured startup banner excerpts (`P8192`):
- `P8192_A1`: `...x=1 tier2_slice_par=1 q8p_int8_xmx=1 moe_int8_xmx=1 moe_iq2s_int8_xmx=1 q6k5k_int8_xmx=1 mla_fast=1 hc_f...`
- `P8192_B1`: `...x=1 tier2_slice_par=1 q8p_int8_xmx=0 moe_int8_xmx=1 moe_iq2s_int8_xmx=1 q6k5k_int8_xmx=1 mla_fast=1 hc_f...`
- `P8192_C1`: `...x=1 tier2_slice_par=1 q8p_int8_xmx=0 moe_int8_xmx=0 moe_iq2s_int8_xmx=0 q6k5k_int8_xmx=0 mla_fast=0 hc_f...`

## 2. ABBA Summary (`P2048` / `P4096` / `P8192`, Unprofiled `--spec 5`)

| Prompt (`actual`, task) | A Pass | B Pass | C Pass | A PF ms | B PF ms | C PF ms | A/B PF | A/C PF | A/B E2E | A Accept (t/step) | B Accept (t/step) | C Accept (t/step) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2048` (`2048`, `math_engineering_2k`) | 2/2 | 2/2 | 1/1 | 1561.1 | 1477.8 | 4943.9 | **0.947x** | **3.17x** | 0.953x | 88.9% (5.57) | 92.8% (5.57) | 91.3% (5.20) |
| `P4096` (`4032`, `code_trace_4k`) | 0/2 | 0/2 | 0/1 | 1916.0 | 2133.4 | 7824.3 | **1.113x** | **4.08x** | 1.078x | 93.5% (5.64) | 92.8% (5.64) | 95.9% (5.64) |
| `P8192` (`8192`, `structured_audit_8k`) | 2/2 | 2/2 | 1/1 | 2966.8 | 3351.9 | 13345.7 | **1.130x** | **4.50x** | 1.091x | 94.2% (5.74) | 93.6% (5.74) | 96.4% (5.74) |

*(Notes: On `P2048`, `A1` had cold first-process warmup `1711.8 ms`, while warm `A2=1410.4 ms` beat `B2=1440.0 ms` (`1.021x`). On `P4096`, `actual=4032` tokens; all 3 arms including Lossless `C1` exhibited the identical model-intrinsic non-thinking arithmetic slip at step 3 (`b=52` vs `51`), with zero degradation from `q8p_int8_xmx=1` — in fact `A1` stayed exact with Lossless `C1` through token `idx=113` while `B1` diverged earlier at `idx=101`.)*

## 3. Pairwise Token-ID Parity & First Divergence

| Prompt | `A1 vs A2` | `B1 vs B2` | `A1 vs B1` | `A1 vs C1` | `B1 vs C1` |
|---|---|---|---|---|---|
| `P2048` | `EXACT` | `EXACT` | `EXACT` | `EXACT` | `EXACT` |
| `P4096` | `EXACT` | `EXACT` | `idx=101 (1302 vs 1173)` | `idx=113 (1484 vs 3286)` | `idx=101 (1173 vs 1302)` |
| `P8192` | `EXACT` | `EXACT` | `EXACT` | `EXACT` | `EXACT` |

## 4. Full 15-Run Matrix

| Tag | Dispatch | Task | Prefill ms (t/s) | TTFT ms | Decode ms (t/s, n) | E2E ms | DSpark acc/draft (%, t/step) | Token SHA |
|---|---|---|---|---:|---|---:|---|---|
| `P2048_A1` | `q8p=1 moe=1` | PASS (`ok`) | 1711.8 (1196 t/s) | 1712.3 | 540.0 (144.4 t/s, n=78) | 2253.2 | 64/72 (88.9%, 5.57 t/step) | `5d63b170f57d` |
| `P2048_B1` | `q8p=0 moe=1` | PASS (`ok`) | 1515.5 (1351 t/s) | 1515.8 | 523.4 (149.0 t/s, n=78) | 2039.2 | 64/69 (92.8%, 5.57 t/step) | `5d63b170f57d` |
| `P2048_C1` | `q8p=0 moe=0` | PASS (`ok`) | 4943.9 (414 t/s) | 4944.2 | 1288.7 (60.5 t/s, n=78) | 6232.9 | 63/69 (91.3%, 5.20 t/step) | `5d63b170f57d` |
| `P2048_B2` | `q8p=0 moe=1` | PASS (`ok`) | 1440.0 (1422 t/s) | 1440.3 | 523.5 (149.0 t/s, n=78) | 1963.8 | 64/69 (92.8%, 5.57 t/step) | `5d63b170f57d` |
| `P2048_A2` | `q8p=1 moe=1` | PASS (`ok`) | 1410.4 (1452 t/s) | 1419.3 | 529.1 (147.4 t/s, n=78) | 1948.5 | 64/72 (88.9%, 5.57 t/step) | `5d63b170f57d` |
| `P4096_A1` | `q8p=1 moe=1` | FAIL (`trace_mismatch_3:got={'ste`) | 1932.7 (2086 t/s) | 1933.1 | 935.3 (150.8 t/s, n=141) | 2868.4 | 116/124 (93.5%, 5.64 t/step) | `1307a8166b23` |
| `P4096_B1` | `q8p=0 moe=1` | FAIL (`trace_mismatch_3:got={'ste`) | 2163.4 (1864 t/s) | 2163.8 | 947.8 (148.8 t/s, n=141) | 3111.7 | 116/125 (92.8%, 5.64 t/step) | `e6cbb5220b8a` |
| `P4096_C1` | `q8p=0 moe=0` | FAIL (`trace_mismatch_3:got={'ste`) | 7824.3 (515 t/s) | 7824.8 | 1947.3 (72.4 t/s, n=141) | 9772.1 | 116/121 (95.9%, 5.64 t/step) | `f04d9cfb47f9` |
| `P4096_B2` | `q8p=0 moe=1` | FAIL (`trace_mismatch_3:got={'ste`) | 2103.4 (1917 t/s) | 2103.9 | 943.0 (149.5 t/s, n=141) | 3046.9 | 116/125 (92.8%, 5.64 t/step) | `e6cbb5220b8a` |
| `P4096_A2` | `q8p=1 moe=1` | FAIL (`trace_mismatch_3:got={'ste`) | 1899.3 (2123 t/s) | 1908.4 | 937.5 (150.4 t/s, n=141) | 2845.9 | 116/124 (93.5%, 5.64 t/step) | `1307a8166b23` |
| `P8192_A1` | `q8p=1 moe=1` | PASS (`ok`) | 2964.9 (2763 t/s) | 2965.5 | 1289.5 (151.2 t/s, n=195) | 4255.1 | 161/171 (94.2%, 5.74 t/step) | `0131a2a2335c` |
| `P8192_B1` | `q8p=0 moe=1` | PASS (`ok`) | 3356.8 (2440 t/s) | 3357.6 | 1290.5 (151.1 t/s, n=195) | 4648.1 | 161/172 (93.6%, 5.74 t/step) | `0131a2a2335c` |
| `P8192_C1` | `q8p=0 moe=0` | PASS (`ok`) | 13345.7 (614 t/s) | 13346.6 | 2786.2 (70.0 t/s, n=195) | 16132.8 | 161/167 (96.4%, 5.74 t/step) | `0131a2a2335c` |
| `P8192_B2` | `q8p=0 moe=1` | PASS (`ok`) | 3346.9 (2448 t/s) | 3347.6 | 1288.0 (151.4 t/s, n=195) | 4635.6 | 161/172 (93.6%, 5.74 t/step) | `0131a2a2335c` |
| `P8192_A2` | `q8p=1 moe=1` | PASS (`ok`) | 2968.6 (2760 t/s) | 2969.2 | 1284.7 (151.8 t/s, n=195) | 4254.0 | 161/171 (94.2%, 5.74 t/step) | `0131a2a2335c` |

## 5. Hygiene

- **Kernel fault check (`journalctl -k --after-cursor`, broad regex):** pre=`14`, post=`14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (`dmesg` restricted: Operation not permitted).
- **Engine stderr faults:** `0/15`; **orphans after exit:** `0/15`; **local repo untouched:** `True`; **strict JSON (`allow_nan=False`):** `True`; **forbidden host path leaks:** `0`.
