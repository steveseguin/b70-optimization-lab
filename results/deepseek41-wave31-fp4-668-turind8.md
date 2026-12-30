# DeepSeek-V4.1-Flash `#668` — Wave-31 `--kv fp4` Populated Long-Context Qualification (`6× B70 EP6`)

- **Verdict:** **`QUALIFIED_OPT_IN_KEEP_F16_DEFAULT`**
- **Keep `--kv f16` default?** **Yes** (`--kv f16` stays default and mandatory in `--mode lossless`).
- **Host:** `turind8` (`6× Intel Arc Pro B70 32 GiB BMG-G31`, EP6, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Live GPU Loads:** **`10/10` clean** (`TOTAL_NEW_GPU_FAULTS=0`, `journal_fault_count=0`, `stderr_fault_count=0`, `dmesg_fault_delta=None` — kernel buffer restricted)
- **Date (UTC):** `2026-12-30T10:02:38Z`
- **Machine-Readable Receipt:** [`deepseek41-wave31-fp4-668-turind8.json`](deepseek41-wave31-fp4-668-turind8.json)

## Executive Summary

Wave-31 `--kv fp4` (`compressed_kv=890 B/token`, E2M1 slabs, raw attention windows kept FP16, opt-in lossy Balanced/Speed format) **passes every functional, populated long-context retrieval, strict completed-task, host-cache isolation, and Lossless-refusal gate through `252,000` actual populated tokens** on `6× B70 EP6`:

1. **Populated Long-Context Retrieval (`64K` / `126K` / `252K`):** **`3/3 PASS`** multi-needle w/ 2 decoys at every depth (`0.15 / 0.50 / 0.85`) and **`PASS`** chat-templated `absent_key` (`NOT_FOUND`, zero decoy leaks) at `126K` and `252K` on **both** `f16` and `fp4`.
2. **VRAM Headroom Ladder (`1` slot):** `--kv fp4` saves **`0.07 GiB`** (`16K`), **`0.25 GiB`** (`65K`, both `spec=5` & `spec=0`), **`0.51 GiB`** (`128K`), and **`1.01 GiB`** (`256K`) total (`~4.0 KiB/token` across `6` ranks). However, **`--kv f16` already admits and populates `252,000` actual tokens with `2.899 GiB` free on the tightest rank (`r5`)**, and dropping DSpark (`--spec 0`) saves **`7.93 GiB`** total (`~1.84 GiB` on `r5`) — far larger than FP4 KV savings at `slots=1`.
3. **Prefill Throughput Cost:** `--kv fp4` is **`-3.52%` to `-3.86%`** slower on prefill across `64K`–`252K` (`spec=5` and `spec=0`).
4. **Completed-Task Quality:** With official DeepSeek-V4.1 non-thinking chat framing (`<｜begin▁of▁sentence｜><｜User｜>…<｜Assistant｜></think>`), **both `f16` and `fp4` score `5/5 PASS`** (`math_exact`, `code_exact`, `long_reason=12K`, `json_exact=8K`, `absent_key=12K`, all clean `eos`). FP4 shifts greedy reasoning path length slightly (`math_exact` `96→68` tok, `long_reason` `76→64` tok). Raw `E0` non-chat `65K` tasks show exact `spec=5` vs `spec=0` parity within each format (`f16` `1/4`, `fp4` `2/4`).
5. **Host-Cache Save/Restore & Bit-24 Isolation:** Raw FP16 and FP4 `HostPrefixCache` (`512 MiB`) both achieve **bit-exact `1024`-token replay** (`sha256=9102d51506ceb298...`, `eval=0`), with FP4 restoring **`3.37×` faster** (`1.26 ms` vs `4.24 ms`). `test_dsv41_w31_kv_fp4_cpu.py` PASS (`3/3`, bit-24 cross-format isolation).
6. **Lossless Refusal Gates:** CLI `--mode lossless --kv fp4` exits `2` (`cannot run --mode lossless`); interactive `O mode 0` returns `@@ERR bad_option` on `fp4` (`ctx=65536` and `ctx=16384`), while `f16` admits `O mode 0` (`@@OK`) and cleanly bypasses the Balanced cache (`restored=0`, `eval=1024`).

**Recommendation:** Keep **`--kv f16` as the default** (and mandatory in Lossless) because `f16` already fits `256K` populated tokens with `2.90 GiB` min free at `slots=1` and runs `+3.6%` faster prefill without lossy KV quantization. Keep `--kv fp4` **qualified as an opt-in Balanced/Speed choice** for multi-slot or tight-VRAM deployments and fast host-cache restore.

## Artifact Digests

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `b70_engine` (full) | — | `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` |
| `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (full) | — | `adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887` |
| `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (1 MiB prefix) | 5,782,365 | `9200f0abe68dcf16222842c00d8a2b663f523801eb27f3abf2a2cb051212788d` |
| `DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` (1 MiB prefix) | 202,758,032,592 | `f6f573a53d29344808e226f89ed14dcca3fc1f7bd34f3b74fe4255ab63c0fd9b` |

## VRAM & Capacity Ladder (`B70_DSV41_VRAM_LOG=1`, `slots=1`, `mode=balanced`)

| Rung | `configured_ctx` | `--spec` | `f16` Total (GiB) | `fp4` Total (GiB) | Delta (GiB) | `f16` `min_free` (GiB) | `fp4` `min_free` (GiB) | `min_free` Delta (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctx16k_spec5` | 16,384 | 5 | 166.69 | 166.62 | **-0.07** | 3.192 | 3.206 | +0.014 |
| `ctx65k_spec5` | 65,536 | 5 | 166.95 | 166.70 | **-0.25** | 3.134 | 3.190 | +0.056 |
| `ctx65k_spec0` | 65,536 | 0 | 159.02 | 158.77 | **-0.25** | 4.981 | 5.016 | +0.035 |
| `ctx128k_spec5` | 131,072 | 5 | 167.30 | 166.79 | **-0.51** | 3.055 | 3.168 | +0.113 |
| `ctx256k_spec5` | 262,144 | 5 | 168.00 | 166.99 | **-1.01** | 2.899 | 3.125 | +0.226 |

Per-rank `phase=ready` free VRAM at `ctx=262144` (`spec=5`):
- **`f16` (`168.00 GiB`):** r0=3.613, r1=4.199, r2=4.070, r3=3.758, r4=3.959, r5=2.899
- **`fp4` (`166.99 GiB`):** r0=3.726, r1=4.312, r2=4.183, r3=3.984, r4=4.185, r5=3.125

## Populated Retrieval & DSpark Summary (`configured_ctx` vs `actual_prompt_tokens`)

Every `needle` prompt uses 3 unique random keys at depths `0.15 / 0.50 / 0.85` (1 depth `0.50` for `spec=0`) with 2 distractor decoys. `committed_tokens = actual_prompt_tokens + generated_tokens` is recorded per-prompt in the JSON receipt.

| Arm | KV | `configured_ctx` | `actual_prompt_tokens` | Needles | Mean Prefill (tok/s) | Absent-Key Check | DSpark Stats |
|---|---|---:|---:|---:|---:|---|---|
| `f16_spec5` | `f16` | 65,536 | 64,000 | 3/3 | 3,901.47 | FAIL (raw_e0, 64,000) | 88.8% (897/1010, 5.46 tok/step, 0 rej) |
| `fp4_spec5` | `fp4` | 65,536 | 64,000 | 3/3 | 3,750.79 | FAIL (raw_e0, 64,000) | 72.7% (508/699, 4.68 tok/step, 0 rej) |
| `f16_spec0` | `f16` | 65,536 | 64,000 | 1/1 | 3,944.51 | n/a | none (`--spec 0`) |
| `fp4_spec0` | `fp4` | 65,536 | 64,000 | 1/1 | 3,799.82 | n/a | none (`--spec 0`) |
| `ctx128k_f16` | `f16` | 131,072 | 126,000 | 3/3 | 3,786.55 | PASS (chat_ds41, 126,000) | 80.6% (116/144, 4.74 tok/step, 0 rej) |
| `ctx128k_fp4` | `fp4` | 131,072 | 126,000 | 3/3 | 3,653.31 | PASS (chat_ds41, 126,000) | 81.7% (116/142, 4.87 tok/step, 0 rej) |
| `ctx256k_f16` | `f16` | 262,144 | 252,000 | 3/3 | 3,505.36 | PASS (chat_ds41, 252,000) | 84.1% (116/138, 4.87 tok/step, 0 rej) |
| `ctx256k_fp4` | `fp4` | 262,144 | 252,000 | 3/3 | 3,380.22 | PASS (chat_ds41, 252,000) | 79.9% (115/144, 4.83 tok/step, 0 rej) |

### Prefill Throughput Delta (`fp4` vs `f16`)

| Rung | `actual_prompt_tokens` | `f16` (tok/s) | `fp4` (tok/s) | Delta |
|---|---:|---:|---:|---:|
| `64K_spec5` | 64,000 | 3,901.47 | 3,750.79 | **-3.86%** |
| `64K_spec0` | 64,000 | 3,944.51 | 3,799.82 | **-3.67%** |
| `126K_spec5` | 126,000 | 3,786.55 | 3,653.31 | **-3.52%** |
| `252K_spec5` | 252,000 | 3,505.36 | 3,380.22 | **-3.57%** |

## Independently Scored Completed-Task Quality

### A. Official DeepSeek-V4.1 Chat-Templated Suite (`ctx=16384`, `spec=5`, Phase D)

Framed with `<｜begin▁of▁sentence｜><｜User｜>…<｜Assistant｜></think>` (matching `universal_server.py`). Strict completion scoring rejects truncated, empty, unclosed-`<think>`, or wrong-type outputs; every task ran with `restored=0`.

| Task | `actual_prompt_tokens` | `f16` Result | `fp4` Result | Output SHA-256 (`f16` / `fp4`, prefix) |
|---|---:|---|---|---|
| `math_exact` | 44 | PASS (96 tok, `eos`, 130.3 tok/s) | PASS (68 tok, `eos`, 121.9 tok/s) | `3819eb4eae5e` / `51232dfabd51` |
| `code_exact` | 91 | PASS (255 tok, `eos`, 153.4 tok/s) | PASS (255 tok, `eos`, 153.3 tok/s) | `d38a81aeafc4` / `d38a81aeafc4` |
| `long_reason` | 12,000 | PASS (76 tok, `eos`, 120.0 tok/s) | PASS (64 tok, `eos`, 115.2 tok/s) | `1e7770e42916` / `7d4124ccc1f4` |
| `json_exact` | 8,000 | PASS (16 tok, `eos`, 137.5 tok/s) | PASS (16 tok, `eos`, 98.1 tok/s) | `6945fcf1403d` / `6945fcf1403d` |
| `absent_key` | 12,000 | PASS (3 tok, `eos`, 75.6 tok/s) | PASS (3 tok, `eos`, 68.8 tok/s) | `f4f80876c41f` / `f4f80876c41f` |

- **Score:** `f16` **`5/5 PASS`** vs `fp4` **`5/5 PASS`**.
- **Phase D DSpark:** `f16` `80.9%` (`411/508`, `5.33` tok/step, `0` reject) vs `fp4` `78.2%` (`377/482`, `5.14` tok/step, `0` reject).

### B. Raw `E0` Non-Chat Suite (`ctx=65536`, Phase B & B2 — `spec=5` vs `spec=0` Parity)

Without DeepSeek-V4.1 chat tags, `code_exact` emitted immediate EOS (`0` tok) and `json_exact`/`absent_key` continued haystack filler on **both** formats. `spec=5` and `spec=0` matched identically inside each KV format:

| Task | `f16_spec5` | `fp4_spec5` | `f16_spec0` | `fp4_spec0` |
|---|---|---|---|---|
| `math_exact` | PASS (142 tok, `eos`) | PASS (55 tok, `eos`) | PASS (142 tok, `eos`) | PASS (55 tok, `eos`) |
| `code_exact` | FAIL(empty_output) (0 tok, `eos`) | FAIL(empty_output) (0 tok, `eos`) | FAIL(empty_output) (0 tok, `eos`) | FAIL(empty_output) (0 tok, `eos`) |
| `long_reason` | FAIL(truncated_no_final) (384 tok, `length`) | PASS (87 tok, `eos`) | FAIL(truncated_no_final) (384 tok, `length`) | PASS (87 tok, `eos`) |
| `json_exact` | FAIL(invalid_json) (384 tok, `length`) | FAIL(invalid_json) (384 tok, `length`) | FAIL(invalid_json) (384 tok, `length`) | FAIL(invalid_json) (384 tok, `length`) |

## Raw FP16 & FP4 Host-Cache Save/Restore Evidence (`B70_HOST_CACHE=1 B70_HOST_CACHE_MB=512`, `ctx=16384`)

| KV | Cold `ms` (`restored`) | Replay `ms` (`restore_ms`) | Replay `restored` / `eval` | Cold / Replay SHA-256 | Exact? | Interactive `O mode 0` |
|---|---:|---:|---:|---|---|---|
| `f16` | 1411.56 (`0`) | 4.53 (`4.24`) | `1024` / `0` | `9102d51506ceb298` / `9102d51506ceb298` | **`True`** | `@@OK` (`restored=0`, `eval=1024`) |
| `fp4` | 1232.09 (`0`) | **1.27 (`1.26`)** | `1024` / `0` | `9102d51506ceb298` / `9102d51506ceb298` | **`True`** | **`@@ERR bad_option`** |

- **FP4 vs FP16 host-cache restore speedup:** **`3.37×`** (`4.24 ms → 1.26 ms`).
- **Cross-format key bit-24 isolation CPU test (`test_dsv41_w31_kv_fp4_cpu.py`):** **`PASS`** (`rc=0`, `3/3` tests).

## Lossless Refusal & Fail-Closed Fault Gate

- **CLI `--mode lossless --kv fp4`:** `rc=2` — `ERROR: deepseek41 --kv fp4 is lossy and cannot run --mode lossless; use --mode balanced or speed`
- **CLI `--help` advertises `fp4`:** `True` (`rc=0`)
- **Interactive `O mode 0` on `fp4` (`ctx=65536`):** `@@ERR bad_option` (`refused=True`)
- **Interactive `O mode 0` on `fp4` (`ctx=16384`):** `@@ERR bad_option` (`refused=True`)
- **Aggregate Fault Gate (4 live phases, 10 fresh `6× B70 EP6` loads):** `clean=True`, `total_new_gpu_faults=0`, `journal_fault_count=0`, `stderr_fault_count=0`, `dmesg_fault_delta=None` (`dmesg: read kernel buffer failed: Operation not permitted`).
