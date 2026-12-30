# Issue #644 — DeepSeek-V4.1 EP6 Strict Completed-Answer Task Oracle (TurinD8)

- **Wave:** `b70-644-588-turind8` | **Status:** `PASS` (no `B70_DSV41_Q8P_INT8_XMX=1` task regression vs `=0` or `lossless`)
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, EP6, PCI `03/23/43/83/a3/e3`)
- **Engine binary SHA-256:** `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero rebuild)
- **Model:** `DeepSeek-V4.1-Flash-1214` `UD-IQ2_XXS` + `engram-MXFP8` (`ctx=4096`, `kv=f16`, `slots=1`, `B70_HOST_CACHE_MB=0`, `tok=native`)
- **Strictness:** exact full-response validation (no substring extraction, no `exec`/`eval`, `finish_reason == "stop"` required, markdown fences and plaintext tool-call markers rejected). `--self-test` passed `5/5`, including mandatory adversarial negative controls `neg_reasoning_only_truncated` (`FAIL` as expected) and `neg_plaintext_tool_call` (`FAIL` as expected).

## Arm Summary & Engine-Confirmed Flags

| Arm | Mode | `q8p_int8_xmx` | `moe_int8_xmx` | `q6k5k_int8_xmx` | `thinking_on` | `thinking_off` | Total | VRAM (GiB) | Min Free (GiB) | Mem Min (MiB) | Resets | Orphans | Faults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `balanced_xmx1` | `balanced` | `1` | `1` | `1` | 4/4 | 3/4 | 7/8 | 158.69 | 5.024 | 1171.5 | 0 | 0 | 0 |
| `balanced_xmx0` | `balanced` | `0` | `1` | `1` | 4/4 | 3/4 | 7/8 | 158.69 | 5.024 | 2940.7 | 0 | 0 | 0 |
| `lossless_ctrl` | `lossless` | `0` | `0` | `0` | 4/4 | 3/4 | 7/8 | 158.46 | 5.069 | 1274.7 | 0 | 0 | 0 |

## Per-Task Matrix (Full Wire Token-ID Arrays Stored in Companion JSON)

| Thinking | Task | Arm | Pass | `finish_reason` | `prompt_tok` | `comp_tok` | `rchars` | `vchars` | `pf_tps` | `dec_tps` | `token_ids_sha256[:12]` | Visible Output / Fail Reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `thinking_on` | `pell_math` | `balanced_xmx1` | `True` | `stop` | 93 | 186 | 435 | 30 | 78.56 | 37.20 | `fd446d9acdae` | `PAIRS: (3,2), (17,12), (99,70)` |
| `thinking_on` | `pell_math` | `balanced_xmx0` | `True` | `stop` | 93 | 172 | 435 | 30 | 89.15 | 37.75 | `f79d2d815953` | `PAIRS: (3,2), (17,12), (99,70)` |
| `thinking_on` | `pell_math` | `lossless_ctrl` | `True` | `stop` | 93 | 207 | 511 | 30 | 72.25 | 30.76 | `05a7a8c7b88f` | `PAIRS: (3,2), (17,12), (99,70)` |
| `thinking_on` | `arithmetic` | `balanced_xmx1` | `True` | `stop` | 107 | 207 | 406 | 39 | 1285.29 | 38.51 | `836d078759c5` | `ANSWERS: A=3488875, B=174325, C=1530864` |
| `thinking_on` | `arithmetic` | `balanced_xmx0` | `True` | `stop` | 107 | 207 | 406 | 39 | 1216.60 | 38.49 | `836d078759c5` | `ANSWERS: A=3488875, B=174325, C=1530864` |
| `thinking_on` | `arithmetic` | `lossless_ctrl` | `True` | `stop` | 107 | 207 | 406 | 39 | 384.82 | 30.99 | `836d078759c5` | `ANSWERS: A=3488875, B=174325, C=1530864` |
| `thinking_on` | `strict_json` | `balanced_xmx1` | `True` | `stop` | 99 | 75 | 140 | 66 | 1221.17 | 38.52 | `792e311d703a` | `{"engine":"arcane","gpus":6,"primes":[2,3,5,7,11],"sum_primes":28}` |
| `thinking_on` | `strict_json` | `balanced_xmx0` | `True` | `stop` | 99 | 75 | 140 | 66 | 1118.14 | 38.50 | `792e311d703a` | `{"engine":"arcane","gpus":6,"primes":[2,3,5,7,11],"sum_primes":28}` |
| `thinking_on` | `strict_json` | `lossless_ctrl` | `True` | `stop` | 99 | 75 | 140 | 66 | 367.57 | 32.04 | `792e311d703a` | `{"engine":"arcane","gpus":6,"primes":[2,3,5,7,11],"sum_primes":28}` |
| `thinking_on` | `code_algo` | `balanced_xmx1` | `True` | `stop` | 122 | 224 | 391 | 30 | 1288.96 | 38.51 | `d12f6f917968` | `OUTPUT: [2, 5, 11, 26, 59, 40]` |
| `thinking_on` | `code_algo` | `balanced_xmx0` | `True` | `stop` | 122 | 224 | 391 | 30 | 1228.23 | 38.49 | `d12f6f917968` | `OUTPUT: [2, 5, 11, 26, 59, 40]` |
| `thinking_on` | `code_algo` | `lossless_ctrl` | `True` | `stop` | 122 | 224 | 391 | 30 | 397.67 | 31.00 | `d12f6f917968` | `OUTPUT: [2, 5, 11, 26, 59, 40]` |
| `thinking_off` | `pell_math` | `balanced_xmx1` | `True` | `stop` | 67 | 18 | 0 | 30 | 1027.29 | 38.30 | `c8cf62e62782` | `PAIRS: (3,2), (17,12), (99,70)` |
| `thinking_off` | `pell_math` | `balanced_xmx0` | `True` | `stop` | 67 | 18 | 0 | 30 | 997.77 | 38.06 | `c8cf62e62782` | `PAIRS: (3,2), (17,12), (99,70)` |
| `thinking_off` | `pell_math` | `lossless_ctrl` | `True` | `stop` | 67 | 18 | 0 | 30 | 343.13 | 33.16 | `c8cf62e62782` | `PAIRS: (3,2), (17,12), (99,70)` |
| `thinking_off` | `arithmetic` | `balanced_xmx1` | `True` | `stop` | 81 | 19 | 0 | 39 | 1161.46 | 38.79 | `ebbd7f874fbc` | `ANSWERS: A=3488875, B=174325, C=1530864` |
| `thinking_off` | `arithmetic` | `balanced_xmx0` | `True` | `stop` | 81 | 19 | 0 | 39 | 1133.82 | 38.11 | `ebbd7f874fbc` | `ANSWERS: A=3488875, B=174325, C=1530864` |
| `thinking_off` | `arithmetic` | `lossless_ctrl` | `True` | `stop` | 81 | 19 | 0 | 39 | 337.57 | 32.65 | `ebbd7f874fbc` | `ANSWERS: A=3488875, B=174325, C=1530864` |
| `thinking_off` | `strict_json` | `balanced_xmx1` | `True` | `stop` | 73 | 29 | 0 | 66 | 1081.80 | 38.79 | `6d5a4cbb9551` | `{"engine":"arcane","gpus":6,"primes":[2,3,5,7,11],"sum_primes":28}` |
| `thinking_off` | `strict_json` | `balanced_xmx0` | `True` | `stop` | 73 | 29 | 0 | 66 | 1047.65 | 38.72 | `6d5a4cbb9551` | `{"engine":"arcane","gpus":6,"primes":[2,3,5,7,11],"sum_primes":28}` |
| `thinking_off` | `strict_json` | `lossless_ctrl` | `True` | `stop` | 73 | 29 | 0 | 66 | 352.30 | 33.09 | `6d5a4cbb9551` | `{"engine":"arcane","gpus":6,"primes":[2,3,5,7,11],"sum_primes":28}` |
| `thinking_off` | `code_algo` | `balanced_xmx1` | `False` | `stop` | 96 | 21 | 0 | 30 | 1284.62 | 38.47 | `8ebdcbe59779` | `exact_mismatch:OUTPUT: [2, 5, 17, 56, 89, 76]` |
| `thinking_off` | `code_algo` | `balanced_xmx0` | `False` | `stop` | 96 | 21 | 0 | 30 | 1231.08 | 38.54 | `8ebdcbe59779` | `exact_mismatch:OUTPUT: [2, 5, 17, 56, 89, 76]` |
| `thinking_off` | `code_algo` | `lossless_ctrl` | `False` | `stop` | 96 | 21 | 0 | 30 | 395.16 | 32.46 | `8ebdcbe59779` | `exact_mismatch:OUTPUT: [2, 5, 17, 56, 89, 76]` |

## Cross-Arm Token Parity

| Thinking | Task | `xmx1 == xmx0` | `xmx1 == lossless` | `xmx0 == lossless` | `xmx1` SHA | `xmx0` SHA | `lossless` SHA |
|---|---|---|---|---|---|---|---|
| `thinking_on` | `pell_math` | `False` | `False` | `False` | `fd446d9acdae` | `f79d2d815953` | `05a7a8c7b88f` |
| `thinking_on` | `arithmetic` | `True` | `True` | `True` | `836d078759c5` | `836d078759c5` | `836d078759c5` |
| `thinking_on` | `strict_json` | `True` | `True` | `True` | `792e311d703a` | `792e311d703a` | `792e311d703a` |
| `thinking_on` | `code_algo` | `True` | `True` | `True` | `d12f6f917968` | `d12f6f917968` | `d12f6f917968` |
| `thinking_off` | `pell_math` | `True` | `True` | `True` | `c8cf62e62782` | `c8cf62e62782` | `c8cf62e62782` |
| `thinking_off` | `arithmetic` | `True` | `True` | `True` | `ebbd7f874fbc` | `ebbd7f874fbc` | `ebbd7f874fbc` |
| `thinking_off` | `strict_json` | `True` | `True` | `True` | `6d5a4cbb9551` | `6d5a4cbb9551` | `6d5a4cbb9551` |
| `thinking_off` | `code_algo` | `True` | `True` | `True` | `8ebdcbe59779` | `8ebdcbe59779` | `8ebdcbe59779` |

## Honest Findings & Caveats

- **No `Q8P_INT8_XMX` task regression:** `balanced_xmx1`, `balanced_xmx0`, and `lossless_ctrl` all scored **`7/8`** (`thinking_on`: `4/4`, `thinking_off`: `3/4`).
- **`code_algo` `thinking_off` failure is model-level (not INT8 XMX):** all three arms — including `lossless_ctrl` — emitted the exact same token-ID sequence (`8ebdcbe5977916d1`, `OUTPUT: [2, 5, 17, 56, 89, 76]`). With `thinking_on`, all three arms matched identically (`d12f6f917968b43a`, `OUTPUT: [2, 5, 11, 26, 59, 40]`).
- **Real numerical perturbation confirmed on `pell_math` (`thinking_on`):** all 3 arms passed strictly with `PAIRS: (3,2), (17,12), (99,70)`, yet emitted distinct reasoning token traces (`xmx1`: 186 tok `fd446d9acdae`, `xmx0`: 172 tok `f79d2d815953`, `lossless`: 207 tok `05a7a8c7b88f`). The other 7/8 cells were bit-identical across all 3 arms.
- **`reasoning_tokens` field:** `universal_server.py` does not emit `usage.completion_tokens_details.reasoning_tokens`, so JSON records `reasoning_tokens: null` and `visible_tokens: null` alongside exact `completion_tokens`, `reasoning_chars`, `visible_chars`, and wire `@@TOK` counts (`wire_token_count == completion_tokens` on all 24 requests).
- **Host RAM transient dip:** `MemAvailable` dipped transiently to `1171.5 MiB` (`balanced_xmx1`) and `1274.7 MiB` (`lossless_ctrl`) during cold load alongside background host memory usage, recovering to `6358–8212 MiB` after exit (`0` OOM/earlyoom events).
- **Fault hygiene:** `dmesg_fault_delta: null` (`dmesg` restricted); `total_new_gpu_faults: 0`, `stderr_fault_count: 0`, `worker_resets: 0`, `orphans: 0`. 0 new GPU faults/hangs/resets/CAT errors/coredump creations after wave start cursor. One unrelated cleanup info line matched the broad regex: 'kernel: xe 0000:a3:00.0: [drm] Xe device coredump has been deleted.' at 08:57:31 (auto-expiry of an older prior-wave Card 4 dump).
