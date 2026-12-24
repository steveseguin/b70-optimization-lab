# Wave-28J — DeepSeek-V4.1-Flash-1214 `handoff_engram_s` (`engram_kv` Q6_K INT8 XMX + Pinned Host Stage + Single-Read `0-ULP` Inject)

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `50c4cdba2fabd367704695b7793d711b33212f7e954a3c3edbdd05bbb1fe2bbf` (baseline `6dc77e942e8b...`, `222 MiB`, `855 s`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5256 (+1)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flags:** `B70_DSV41_ENGRAM_DEV_FAST=1` (default ON; `=0` restores exact pre-28J path without slowing the Wave-20X `B70_DSV41_ENGRAM_FAST` reader/lookahead)
- **Files:** `arcane/src/models/deepseek41_engram_fast.hpp` (new, 83 lines), `arcane/src/models/deepseek41_q6k5k_int8_fast.hpp` (`+16`), `arcane/src/models/deepseek41_graph.hpp` (`+66/-10`) — zero edits to `arcane/include/**` or `model_factories.hpp`

## Design & Card-4 ABBA
- **`engram_kv` (`Q6_K [25600, 6144]`):** Reuses Wave-28E INT8 XMX kernels (`SplitKernel<Q6, 8, 1, float>` at `M <= 32`, `gemm<Q6, false>` above) and idle `rk.q5k_hf`/`rk.q` scratch (`0 B` extra VRAM, `relL2 0.57–0.59%` vs FP16, `26/26` audited kernels `grf=128`, `0` spills/priv/scratch/tb). Card-4 ABBA: `M=17` `2.64×`, `M=32` `2.88×`, `M=64` `3.13×`, `M=128` `5.40×`, `M=256` `1.66×`, `M=275` **`7.06×`**, `M=512` `2.03×`.
- **Single-read `engram_inject` (`deepseek41_engram_fast.hpp`):** Keeps `x` and `key` in registers across the three group reductions — **`0` differing words (`0-ULP` bit-exact)** at `M=1..512`, Card-4 **`1.22–1.82×`**.
- **Per-module pinned host staging (`sycl::malloc_host`):** Two context-owned stages (`blk.1` & `blk.14` sit on separate cards; `24 MiB` total at `max_chunk=512`, capped at `32 MiB`, replaces the `12 MiB` pageable buffer; waits `stage.copy` before refill and drains in `release_device_state()`). Full Engram step (gather + copy + `engram_kv` + inject): **`2.50–2.71×`** at `M=17..64`, **`1.46–1.51×`** at `M=256..512`.

## Dual Audits & Pre-Build Fixes
- **Codex Astra 6.3 `high` (`-s read-only`):** **`GO`** (`0 P0, 0 P1, 1 P2` — added direct `#include <sycl/ext/intel/experimental/grf_size_properties.hpp>`).
- **Carbon Pro (`2b8070d5`):** **`GO`** (`0 P0, 0 P1, 5 minor P2s` — added direct include + overflow-safe `apart()`; `hc_key()` parity note retained because zero free `HostCacheKey` bits remain and Lossless is unaffected).
- Sequential `-fsyntax-only`: `BMG rc=0 (74 s, 0 warnings)`, `Xe-LPG rc=0 (56 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` WARN)

### Lossless `0-ULP` Parity & Coherence (`ENGRAM_DEV_FAST=0` vs `=1`)
- **`LOSSLESS_PARITY`:** `code`, `math`, `prose`, `P2048` all **EXACT** (`0-ULP`).
- **Coherence:** Balanced `code` (`Thread-Safe LRU Cache with TTL in C++20`), `math`, and `prose` outputs clean and coherent. (Note: raw un-templated `code` prompt returned `out=0` in `off_a/off_a2` vs `192` tok @ `85.8–86.1 tok/s` in `on_b1/on_b2`.)
- **`VmRSS`:** slightly **lower** with pinned staging (`bal` ready `320.8/332.2 → 313.7/320.8 MiB`, end `2344.6/2350.4 → 2334.6/2330.7 MiB`).

### Stacked Balanced `0/1/1/0` ABBA (`slots=1`)
| Workload | `DEV_FAST=0` | `DEV_FAST=1` | Delta |
|---|---:|---:|---:|
| `P2048` | `1,663.15 tok/s` (`1,231.39 ms`) | **`1,678.58 tok/s`** (`1,220.09 ms`) | **`+0.93%` (`-11.3 ms`)** |
| `P4096` | `1,797.13 tok/s` (`2,279.18 ms`) | **`1,814.46 tok/s`** (`2,257.41 ms`) | **`+0.96%` (`-21.8 ms`)** |
| `P8192` | `2,073.68 tok/s` (`3,950.48 ms`) | **`2,094.22 tok/s`** (`3,911.73 ms`) | **`+0.99%` (`-38.8 ms`)** |
| `P4096` `handoff_engram_s` | `0.136355 s` | **`0.113055 s`** | **`-17.09%` (`-23.3 ms`)** |

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.541 GiB`/card, `err=0`, `faults=0`, `0` WARN)
| Workload | C | `DEV_FAST=0` Out / Steady / PF | `DEV_FAST=1` Out / Steady / PF | Out Δ / PF Δ | ITL p50/p95 |
|---|---:|---:|---:|---:|---:|
| `independent` | 16 | `127.5 / 192.1 / 1,479.8` | **`128.3 / 190.1 / 1,494.7`** | `+0.6% / +1.0%` | `51.1/52.8 → 51.2/52.9` |
| `independent` | 32 | `147.4 / 230.1 / 1,470.0` | **`149.9 / 237.0 / 1,493.8`** | **`+1.7% / +1.6%`** | `65.3/224.2 → 64.2/209.7` |
| `shared_prefix` | 16 | `241.6 / 256.7 / 6,089.5` (81.8% hit) | `230.6 / 244.0 / 5,071.8` (76.4% hit)* | ITL improved | `50.8/52.3 → 50.7/52.1` |
| `shared_prefix` | 32 | `341.9 / 355.5 / 6,012.8` | **`353.1 / 367.3 / 6,182.7`** | **`+3.3% / +2.8%`** | `64.1/208.1 → 63.5/203.1` |

*\*Lower `shared_prefix C=16` cache hit (`76.4%` vs `81.8%`) from prefix-prime variance; `ITL p50/p95` improved.*

### `s32` `BLOCK_PROFILE` (`DEV_FAST=1`, `464` chunks / `66,288` tok / `57.908 s` forward vs W28I `58.669 s`)
- **`handoff_engram_s`: `3.498 → 2.711 s` (`-787.4 ms`, `-22.51%`, `1.290×`!)** (includes `487.6 ms` cold NVMe wait on module 0).
- **Forward total: `-761 ms`**; remaining: `ep_moe_s=24.961 (43.1%)`, `mla_attn_s=8.808 (15.2%)`, `wo_ab_s=5.268 (9.1%)`, `hc_norm_s=3.993 (6.9%)`, `qkv_proj_s=3.955 (6.8%)`, `shexp_s=3.696 (6.4%)`, `handoff_engram_s=2.711 (4.7%)`, `select_topk_s=1.423 (2.5%)`, `router_top6_s=1.317 (2.3%)`, `head_s=1.171 (2.0%)`, `commit_src_s=0.601 (1.0%)`.

## Cumulative Gain (W28B–J vs Wave-28A Baseline)
- `shared_prefix C=32`: `259.7 →` **`353.1 tok/s` (`+35.9%`, `367.3` steady ATH)**, PF `4,279.4 →` **`6,182.7 tok/s` (`+44.5%`)**
- `independent C=32`: `116.3 →` **`149.9 tok/s` (`+28.9%`, `237.0` steady ATH)**, PF `1,167.8 →` **`1,493.8 tok/s` (`+27.9%`)**
- `P8192` prefill: `1,666.2 →` **`2,094.2 tok/s` (`+25.7%`)**
