# DeepSeek-V4.1-Flash-1214 — Wave-47 Receipt

- **Date:** 2026-12-27 (UTC)
- **Models:** `models: opus=W47 kimi=W47 astra=W47 carbon=W47`
- **Playbook:** `playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`
- **Binary SHA-256:** `af3383cbba11ee09b9ac4279fc9a67f36c44abd3cb00c71ef98232c32db2014f` (vs Wave-46 `1bec7542530111d0c210160745abff564c15289087825d651faf225e70fc8829`)
- **Tokenizer SHA-256:** `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24`
- **Scope:** `mla_moe_tu.o` (`arcane/src/models/deepseek41_lossless_moe_pf_fast.hpp`, `arcane/src/models/deepseek41_moe_int8_fast.hpp`, `arcane/src/models/deepseek41_graph.hpp`) + `arcane/tests/test_dsv41_w47_cpu.py` + `.github/workflows/repository-hygiene.yml`. Hash-pinned `xe2_dsv41_lossless_mla_fast.hpp` and `dsv41_ep.hpp` untouched.

## Summary
Shipped two `0-ULP` (Lossless) / bit-identical (Balanced) wins with `0 B` extra VRAM, `0` new `HostCacheKey` bits, and `0` new spills/priv/tb:

1. **Track A (`B70_DSV41_LL_MOE_PF_V2`, default ON, exact `"0"` rollback to V1):** `LlMoePfFastV2Kernel` replaces V1's strided `d32x4` L1 gathers with **split-barrier (`es::fence` + `split_barrier::signal/wait` overlapping weight load & decode) stride-16 SLM `x`**, branchless sign trim (`neg_scale`/`merge`, `+8%` on `IQ2_XXS` gu; `IQ3_XXS` keeps XOR at `C=12`), `IQ1_S` 3-product select, and **unified `CAP = 12`** across all 5 formats (eliminating all 50 redundant CPU `build_plan` sorts + H2D uploads on `IQ3_XXS` down chunks). Empirically `d32x8` gather lost (`0.82×–0.96×` on 4/5 formats, spilled on `IQ3_XXS`).
2. **Track B (`B70_DSV41_IQ2XXS_TOK512`, default ON, exact `"0"` rollback):** Unlocks `IQ2_XXS` `Ep6TokenRows` (`6,400 B/row` vs `10,240 B/row`) at `M=512` (`60/136 = 44.1%` of `P2048` chunks), saving `589.8 MB` peer pull across 5 remote ranks. Tall `(IQ2_XXS, IQ2_XS)` excluded per Astra P1 audit so rollback (`GateUpKernel`, clamps) and candidate (`GateUpWideKernel`, `CLAMP=false`) stay strictly identical.

## Card-4 Microbenchmarks & Bit-Exactness
### Track A — `LlMoePfFastV2Kernel` vs V1 (`M=512`, 512 skewed hits, cold DRAM ABBA)
| Format | Pass | `d32x8` gather | Stride-17 SLM (full barrier) | **Shipped V2** | SLM (B) |
| --- | --- | ---: | ---: | ---: | ---: |
| `IQ1_S` | gate/up / down | `0.82×` / – | `1.09×` / – | **`1.44×` / `1.43×`** | `28,672` |
| `IQ2_XXS` | gate/up / down | `0.91×` / `0.96×` | `1.14×` / `1.31×` | **`1.49×` / `1.47×`** | `26,624` |
| `IQ2_XS` | gate/up / down | – / `0.95×` | – / `1.36×` | **`1.62×` / `1.62×`** | `28,672` |
| `IQ2_S` | gate/up / down | `0.94×` / `0.94×` | `1.35×` / `1.36×` | **`1.62×` / `1.64×`** | `32,768` |
| `IQ3_XXS` | gate/up / down | – / `1.25×` (spills) | – / `1.43×` | **`1.70×` / `1.70×`** | `25,600` |

- `0` differing bits vs V1 AND vs `dsv41_lossless_hits_mr` on all `10/10` kernels (`503/503` checks).
- Plan reuse verified: `IQ2_XXS gu → IQ3_XXS down`: `v2=1 uploads=1 reuses=1 last_cap=12` (`=0` reverts to 2 uploads).

### Track B — `GateUpWideKernel<GGML_IQ2_XXS, true, true>` (`M=512`, Card-4)
- `W47B_IQ2XXS_GATE_OK`: `12/12` cases (`special=0` Gaussian + `special=1` NaN/`±Inf`/`±65504`/`±0.0`/subnormals, `M=512 tall=43` and `M=384 tall=0`, `IQ2_S`/`IQ3_XXS`/`IQ2_XXS` down) — `differing_bits=0 guard_bits=0 rollback=OK`.
- Cold-DRAM ABBA (before `589.8 MB` EP6 peer-pull saving): `IQ2_S 1.0203×` (`1065.6 → 1044.4 us`), `IQ3_XXS 1.0068×` (`1075.2 → 1067.9 us`), `IQ2_XXS 1.0071×` (`961.4 → 954.5 us`).

## Live 6× B70 EP=6 Gate (`TOTAL_NEW_GPU_FAULTS=0`, `journal_k_b_delta=0`, `elapsed=4161.8s`)
Model: `DeepSeek-V4.1-Flash-1214` (`UD-IQ2_XXS` + `engram-MXFP8` + `DSpark-Q8_0`, `--kv f16 --spec 5 --slots 1 --ctx 16384`).

### Stage 1 — Lossless `0-ULP` Prefill ABBA (`ok=True`, `new_gpu_faults=0`)
| Prompt | W46 (`a1/a2` mean) | W47 V2 (`b1/b2` mean) | Delta | Speedup | `ll_rb_v2` (`=0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P2048` | `4,735.915 ms` (`432.4 tok/s`) | **`4,322.445 ms` (`473.8 tok/s`)** | **`-413.470 ms`** | **`+9.57%` (`1.09566×`)** | `4,727.14 ms` |
| `P4096` | `7,664.520 ms` (`534.4 tok/s`) | **`7,035.090 ms` (`582.2 tok/s`)** | **`-629.430 ms`** | **`+8.95%` (`1.08947×`)** | `7,696.81 ms` |
| `P8192` | `13,858.310 ms` (`591.1 tok/s`) | **`12,692.475 ms` (`645.4 tok/s`)** | **`-1,165.835 ms`** | **`+9.19%` (`1.09185×`)** | `13,927.58 ms` |

- Identical golden 64-token SHAs across all 5 arms: `9fae1f63581f`, `447a25d6b990`, `6178bd65d940`. `VRAM 166.46 GiB` (0 B extra).

### Stage 2 — Balanced Prefill ABBA + Decode Sanity (`ok=True`, `new_gpu_faults=0`)
| Prompt | W46 (`a1/a2` mean) | W47 (`b1/b2` mean) | Delta | Speedup | `bal_rb_iq2xxs` (`=0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P2048` | `863.505 ms` (`2,371.7 tok/s`) | **`847.515 ms` (`2,416.5 tok/s`)** | **`-15.990 ms`** | **`+1.89%` (`1.01887×`)** | `863.01 ms` |
| `P4096` | `1,431.315 ms` (`2,861.7 tok/s`) | **`1,412.505 ms` (`2,899.8 tok/s`)** | **`-18.810 ms`** | **`+1.33%` (`1.01332×`)** | `1,431.42 ms` |
| `P8192` | `2,560.960 ms` (`3,198.8 tok/s`) | **`2,512.365 ms` (`3,260.7 tok/s`)** | **`-48.595 ms`** | **`+1.93%` (`1.01934×`)** | `2,552.10 ms` |

- Banners: `iq2xxs_tok512=1` on `b1/b2`, `0` on `bal_rb_iq2xxs`, `ep_mxfp8_comb=1` on all 5 arms.
- Domain decode (`2K` context, identical SHAs): `code 160.300 → 160.452`, `math 160.308 → 160.385`, `prose 157.649 → 157.724 tok/s`.

### Stage 3 — `O mode 0 → R → 1 → R → 0` Roundtrip (`ok=True`, `new_gpu_faults=0`)
- `LL0=5,053.74 ms`, `BAL=1,001.67 ms`, `LL_RT=4,298.83 ms`, `rt_exact=True`, `sha_match=True`.

## Build, `.ze_info`, Audits & Tests
- **Build:** `8/8` cached TUs on link (rebuilt `mla_moe_tu.o` + rebase-restamped `muse_tu.o`); added 24 GiB swapfile `/swapfile-b70-2` to give `earlyoom` headroom under host `language_server` RSS.
- **`.ze_info` vs W46:** `images=64`, `kernels=6140 (+84)`, `spills=6 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=31 (+0)`, `new_or_changed=[]`. All `10/10` `LlMoePfFastV2Kernel` and `7/7` `GateUpWideKernel` entries `grf=128 spill=0 priv=0 ptmb=False`, `BAD=[]`.
- **Dual Read-Only Audits:**
  - **Gemini 4 Carbon Pro (`db7f6407`):** `0 P0, 0 P1, 6 P2` (1 comment nit in `deepseek41_graph.hpp:1809` fixed; 5 test-precision notes in `test_dsv41_w47_cpu.py` logged).
  - **Codex Astra 6.3 (`high`, 209,641 tok):** `0 P0, 1 P1, 3 P2` (`14.68M` IEEE-754 sign/`IQ1_S` checks, `0` host failures) — P1 fixed by excluding tall `(IQ2_XXS, IQ2_XS)` from `tok_wins()` and `iq2xxs_tok512_effective()`. P2s noted: theoretical sNaN payload/sign propagation across moved `-scale` in Track A, `supports_m16()` banner refinement for `max_chunk<=300`, CPU mutation-test gaps, stale `test_w29k_dsv41_tok512_gpu.cpp`.
- **CPU & Syntax Gates:** `15/15` DeepSeek CPU suites PASS (`w30c..w44`), `test_dsv41_w46_cpu.py --require-track-a --require-track-b` (`10/10 PASS`), `test_dsv41_w47_cpu.py --require-track-a --require-track-b` (`7/7 PASS`), `syn.sh default rc=0 (108.75s)`, `syn.sh lpg rc=0 (57.55s)`.
- **Stale test caveat:** `test_w33a_dsv41_ll_moe_pf_fast_gpu.cpp` guard check still expects `IQ2_XS` declined (faulted Card 4 once at `12:18:38` before recovery; 1-hour TTL coredump auto-delete at `13:20:50` aborted initial `task-123631` `ll_old_a1`, then fresh re-run `task-123650` completed with `TOTAL_NEW_GPU_FAULTS=0`).
- **Reminder:** `claude` CLI auth token expires between `2027-01-02` and `2027-01-05`.
