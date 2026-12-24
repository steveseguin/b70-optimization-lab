# Wave-28F — DeepSeek-V4.1-Flash-1214 `IQ2_S` Routed MoE INT8 XMX DPAS

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `4b3e6a10b55c75848e6ab67f9aa5e95244da0c4932dab05f160a2256950d2184` (baseline `e3c1ae0092e0...`, `221 MiB`, `854 s`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5238 (+3)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_MOE_IQ2S_INT8_XMX=1` (stacked with `Q8P=1`, `MOE=1`, `Q6K5K=1`; `=0` restores Wave-28C)
- **Files:** `arcane/src/models/deepseek41_moe_int8_fast.hpp`, `arcane/src/models/deepseek41_graph.hpp` (`+103/-19` lines)

## Design & Coverage
- Tested Kimi's `k=2` fold first (`0.84–1.18×`, decode-bound); shipped exact **two 16-K `s8` DPAS halves** (zero weight rounding, 8 KiB SLM, `grf=128`, `0` spills/priv/tb).
- Coverage in `UD-IQ2_XXS`:
  - Gate/Up INT8: `24/40 → 39/40` layers (added 15 `IQ2_S` layers, `M >= 17`).
  - Down INT8: `18/40 → 33/40` layers (added 15 `IQ2_S` layers, `M >= 20`).
  - `IQ2_XS` Down (`6/40`) measured `0.96–1.03×` standalone — kept FP16. `Q2_K` Down (`1/40`) non-DPAS.
- `HostCacheKey.esimd_hc_up` set under `#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)`.
- Dual read-only audits: **Codex Astra 6.3 `high` (`GO`, 0 P0/P1)** — 1 optional P2 noted (`ws.d_meta`/`ws.d_luts` disjointness check in `deepseek41_moe_int8_fast.hpp:695-716`, inherited from W28C, no reachable overlap); **Carbon Pro `173c0aa6` (`GO`, 0 P0/P1, 2 minor P2 notes)**. Sequential `-fsyntax-only`: `BMG RC=0`, `Xe-LPG RC=0`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`)

### Lossless `0-ULP` Parity (`IQ2S=0` vs `=1`)
- `code`: **EXACT** (`63.21 / 63.24 tok/s`), `math`: **EXACT** (`85.60 / 85.57`), `prose`: **EXACT** (`53.02 / 53.00`), `P2048`: **EXACT** (`328.95 / 329.94`).

### Stacked Balanced `0/1/1/0` ABBA (`slots=1`, `Q8P=1, MOE=1, Q6K5K=1`)
| Workload | `IQ2S=0` | `IQ2S=1` | Delta |
|---|---:|---:|---:|
| `P2048` | `1,584.25 tok/s` (`1,292.73 ms`) | **`1,621.82 tok/s`** (`1,262.88 ms`) | **`+2.36%`** |
| `P4096` | `1,702.74 tok/s` (`2,405.54 ms`) | **`1,749.90 tok/s`** (`2,340.70 ms`) | **`+2.77%`** |
| `P8192` | `1,981.23 tok/s` (`4,134.80 ms`) | **`2,018.47 tok/s`** (`4,058.51 ms`) | **`+1.88%`** (`>2,000 tok/s`) |
| `P4096` `ep_moe_s` | `1.129349 s` | **`1.067356 s`** | **`-5.49%` (`-62.0 ms`)** |
| `canon_mean` | `96.22` | `89.83` | `0.9335×` (`code 83.4→85.3`, `prose 73.0→70.8` `out=118 vs 76`, `math 132.2→113.4` raw un-templated prompt phrasing shift) |

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.487 GiB`/card, `err=0`, `faults=0`)
| Workload | C | `IQ2S=0` Out / Steady / PF | `IQ2S=1` Out / Steady / PF | Out Δ / PF Δ | TTFT p50 | ITL p50/p95 |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `120.6 / 177.9 / 1,402.5` | **`122.8 / 182.9 / 1,443.0`** | **`+1.8% / +2.9%`** | `18,295 → 18,157 ms` | `54.4/56.1 → 54.2/55.8` |
| `independent` | 32 | `136.3 / 208.2 / 1,391.8` | **`140.7 / 217.4 / 1,433.8`** | **`+3.2% / +3.0%`** | `37,944 → 36,865 ms` | `75.1/247.9 → 72.1/238.1` |
| `shared_prefix` | 16 | `226.6 / 240.8 / 5,629.2` | **`228.4 / 242.2 / 5,819.0`** | **`+0.8% / +3.4%`** | `2,729 → 2,635 ms` | `54.0/55.5 → 54.0/55.3` |
| `shared_prefix` | 32 | `303.5 / 314.7 / 5,509.1` | **`318.3 / 330.1 / 5,692.2`** | **`+4.9% / +3.3%`** | `4,476 → 4,334 ms` | `74.0/230.9 → 71.4/221.4` |

## Cumulative Gain (W28B + W28C + W28E + W28F vs Wave-28A Baseline)
- `shared_prefix C=32`: `259.7 →` **`318.3 tok/s` (`+22.6%`, `330.1` steady ATH)**, PF `4,279.4 →` **`5,692.2 tok/s` (`+33.0%`)**
- `independent C=32`: `116.3 →` **`140.7 tok/s` (`+21.0%`, `217.4` steady)**, PF `1,167.8 →` **`1,433.8 tok/s` (`+22.8%`)**
- `P8192` prefill: `1,666.2 →` **`2,018.5 tok/s` (`+21.1%`)**
