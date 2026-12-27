# Wave-2AN — Muse Glimmer 1.5 Multi-Slot Continuous Batching (`--slots 2..8`, Phase A)

- **Date (UTC):** 2026-12-27T21:42:36.403991+00:00
- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, BMG-G31, `0000:43:00.0`, 32 GiB GDDR6)
- **models:** `opus=claude-opus-5-6(2an-impl) kimi=k3.2-flash(2an-bench,2an-cpu-test) astra=gpt-6.3-astra(high-audit,high-reaudit) carbon=pro(2an-scout,2an-audit)`
- **playbook:** `updated(playbook/PATTERNS.md)`
- **Binary SHA-256:** `538685a65949246b3da44c89e4a4da6437dd9b3cedc28de927c8bdcdef244b7a` (baseline `8f6b473bc39cd7b01f8c03af2ebbbbf96e0975bc04aacc32606620f4eeae5798`)
- **`.ze_info`:** `images=64 kernels=6167 (+5) spills=19 priv=17 tb=42 new_or_changed=[]`
- **`TOTAL_NEW_GPU_FAULTS` (final suite):** `0`

## Scope & Isolation
- Strictly disjoint from `deepseek41_*.hpp` and `mla_moe_tu.o`.
- Files: `muse_glimmer_multislot.hpp` (new), `muse_glimmer_graph.hpp`, `b70_engine.cpp` (isolated Muse guard), `universal_server.py` (4-line `validate_muse_args` + strict `type(slots) is not int`), `test_muse_multislot_cpu.cpp`, `test_muse_multislot_attn_gpu.cpp`, `bench_muse_multislot.py`.
- Phase A: plain batched decode + per-slot chunk prefill (`--slots 1` untouched, `0 B` extra VRAM; `--draft`, `--lookup`, `--vision`, host prefix cache, and non-greedy sampling disabled on `--slots 2..8`).

## Unit, GPU & Audit Gates
- `test_muse_multislot_cpu`: `checks=303827 fails=0`
- `test_muse_multislot_attn_gpu`: `cases=18 diffs=0 PASS` (all 5 new wide kernels: `grf=128 simd=16 spill=0 priv=0 ptmb=False`)
- Python unit tests: `18/18 OK` + `VALIDATE_MUSE_ARGS_OK`
- Negative CLI checks: `4/4 PASS` (`rc=2`: `--slots 1 --wide-bench 8`, `--slots 9`, `--slots 2 --draft <df2>`, `--cards 0,1 --slots 2`)
- Dual audits: Carbon Pro `419febc0` (`PASS 0/0/6`); Codex Astra 6.3 `high` initial (`BLOCK 0/3/5` folded) + targeted re-audit (runtime `PASS_WITH_FIXES 0/0/2`, 3 harness P1s folded).

## `S=1` Golden Regression Gate (`--kv f16`)
| Quant | Pass | `df2_parity` | VRAM | Load | SHAs |
|---|---|---|---:|---:|---|
| `GSQ-RCO-IQ3_XXS` | `True` | `True` | `12.29 GiB` | `5.652s` | `ok=True df2_parity=True shas={'code': 'a2e320edcb1c', 'math': '81831be76784', 'prose': 'c393a6c2e504', 'P2048_prose': '3ea5268c8b1f', 'P4096_prose': 'e3e04cea2f5e'}` |
| `UD-Q4_K_XL` | `True` | `True` | `14.37 GiB` | `9.723s` | `ok=True df2_parity=True shas={'code': '6c48b26035f1', 'math': '99a6573e921d', 'prose': '8696824e2324', 'P2048_prose': '0f095ae84a0d', 'P4096_prose': 'e3e04cea2f5e'}` |
| `UD-Q5_K_XL` | `True` | `True` | `20.81 GiB` | `7.066s` | `ok=True df2_parity=True shas={'code': 'dfddca5525e4', 'math': '6b8fa94bc693', 'prose': '2876ef1b54c0', 'P2048_prose': '72bbf20b2ce6', 'P4096_prose': 'e3e04cea2f5e'}` |

## Wide Lossless (`--kv f16`, `64/64` Steps Exact Parity, `full_coverage=True`)
| Quant | `S` | Agg `tok/s` | `ms/step` | VRAM | Parity | Faults |
|---|---:|---:|---:|---:|---|---:|
| `GSQ-RCO-IQ3_XXS` | 2 | **56.61** | 35.33 | 12.70 GiB | `130/130 (100.0%) EXACT PASS full=True` | 0 |
| `GSQ-RCO-IQ3_XXS` | 4 | **106.78** | 37.46 | 13.51 GiB | `260/260 (100.0%) EXACT PASS full=True` | 0 |
| `GSQ-RCO-IQ3_XXS` | 8 | **161.18** | 49.63 | 15.14 GiB | `520/520 (100.0%) EXACT PASS full=True` | 0 |
| `UD-Q4_K_XL` | 2 | **70.85** | 28.23 | 14.78 GiB | `130/130 (100.0%) EXACT PASS full=True` | 0 |
| `UD-Q4_K_XL` | 4 | **97.97** | 40.83 | 15.59 GiB | `260/260 (100.0%) EXACT PASS full=True` | 0 |
| `UD-Q4_K_XL` | 8 | **107.85** | 74.18 | 17.21 GiB | `520/520 (100.0%) EXACT PASS full=True` | 0 |
| `UD-Q5_K_XL` | 2 | **49.44** | 40.45 | 21.22 GiB | `130/130 (100.0%) EXACT PASS full=True` | 0 |
| `UD-Q5_K_XL` | 4 | **86.23** | 46.39 | 22.03 GiB | `260/260 (100.0%) EXACT PASS full=True` | 0 |
| `UD-Q5_K_XL` | 8 | **112.93** | 70.84 | 23.66 GiB | `520/520 (100.0%) EXACT PASS full=True` | 0 |

## Wide Balanced (`--kv f16`, Throughput vs `S=1`)
| Quant | `S` | Agg `tok/s` | Speedup vs `S=1` | `ms/step` | VRAM | Faults |
|---|---:|---:|---:|---:|---:|---:|
| `GSQ-RCO-IQ3_XXS` | 1 | **35.88** | **1.00×** | 27.87 | 12.29 GiB | 0 |
| `GSQ-RCO-IQ3_XXS` | 4 | **153.47** | **4.28×** | 26.06 | 13.51 GiB | 0 |
| `GSQ-RCO-IQ3_XXS` | 5 | **179.94** | **5.01×** | 27.79 | 13.92 GiB | 0 |
| `GSQ-RCO-IQ3_XXS` | 8 | **277.91** | **7.75×** | 28.79 | 15.14 GiB | 0 |
| `UD-Q4_K_XL` | 1 | **37.48** | **1.00×** | 26.68 | 14.37 GiB | 0 |
| `UD-Q4_K_XL` | 4 | **140.18** | **3.74×** | 28.54 | 15.59 GiB | 0 |
| `UD-Q4_K_XL` | 5 | **173.66** | **4.63×** | 28.79 | 15.99 GiB | 0 |
| `UD-Q4_K_XL` | 8 | **273.59** | **7.30×** | 29.24 | 17.21 GiB | 0 |
| `UD-Q5_K_XL` | 1 | **25.83** | **1.00×** | 38.71 | 20.81 GiB | 0 |
| `UD-Q5_K_XL` | 4 | **86.09** | **3.33×** | 46.46 | 22.03 GiB | 0 |
| `UD-Q5_K_XL` | 5 | **122.85** | **4.76×** | 40.70 | 22.44 GiB | 0 |
| `UD-Q5_K_XL` | 8 | **195.20** | **7.56×** | 40.98 | 23.66 GiB | 0 |

- **Key kernel-bucket finding (`UD-Q5_K_XL`):** `S=4` Balanced (`46.46 ms/step`, `86.09 tok/s`) is **5.76 ms slower** per step than `S=5` (`40.70 ms/step`, `122.85 tok/s`), exposing an `M=4→5` `KQ`/`Q8_0_P` threshold cliff for future tuning.
- **Balanced parity probe (`GSQ-RCO-IQ3_XXS`, expected non-0-ULP):** `S=4` `3/4` slots exact (`76.15%`, `64/64`), `S=5` `4/5` (`86.67%`, `8/64`), `S=8` `7/8` (`91.67%`, `8/64`); `b70_engine --wide-bench` returns exit code `1` on `DIFF`, so `bench_muse_multislot.py` now defaults `B70_WIDE_PARITY_STEPS=0` for non-lossless throughput arms while pinning Lossless `S=2,4,8` to full `gen_tokens`.

## `universal_server.py` Concurrent HTTP SSE Smoke (`GSQ-RCO-IQ3_XXS`, `f16`, `gen=384`, `reasoning_effort=low`)
| `S` | Agg `tok/s` | Wall | Mean TTFT | Content OK | `finish_reason` | Faults | Pass |
|---:|---:|---:|---:|---|---|---:|---|
| 4 | **100.491** | 10.50s | 1.90s | `4/4` | `['stop']` | 0 | `True` |
| 8 | **143.558** | 14.64s | 4.28s | `8/8` | `['stop']` | 0 | `True` |

## `S=8 × 128K` Hybrid KV Smoke (`39× f16 SWA + 13× q8_0 global`, Balanced)
| Quant | Agg `tok/s` | `ms/step` | VRAM | OOM | Faults | Pass |
|---|---:|---:|---:|---|---:|---|
| `UD-Q4_K_XL` | **275.78** | 29.01 | 22.60 GiB | `False` | 0 | `True` |
| `UD-Q5_K_XL` | **196.19** | 40.78 | 28.42 GiB | `False` | 0 | `True` |

## Teardown Fault Discovery & Fix
- The first `GSQ S=4` HTTP smoke emitted 1 teardown-timed GPU fault (`ASID 5779`, `-ENOENT`, `Engine reset: engine_class=ccs`, 2 journal lines) right as requests completed, while a standalone `--serve` repro (`4× WC` + `256× WN` + `WN 2` + clean `Q`) ran with `rc=0` and `0` faults.
- Root cause: `bench_muse_multislot.py::_terminate_proc_group()` called `os.killpg(SIGTERM)`, terminating `b70_engine` simultaneously with `universal_server.py` before graceful `"Q\n"` queue drain.
- Fix: signal leader-only (`proc.terminate()`) first with `grace_s` wait before any process-group fallback. Re-run `S=4` and `S=8` SSE smokes both passed with `0` GPU faults.
