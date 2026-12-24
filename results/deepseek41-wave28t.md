# Wave-28T — DeepSeek-V4.1-Flash-1214 `0-ULP` EP/Host Pipeline

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `dff3ada70ad075918eb5c5b41e3b62f33eb1f8afdeec91152d4ae1c605d8cd35` (baseline W28S `bfb4fe2a9c8a...`, `226 MiB`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5299 (+0 vs W28S)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flags (all default `1`, `=0` exact fallback, `0-ULP`, `0 B` extra VRAM, no `HostCacheKey` bit needed):**
  - `B70_DSV41_ROUTER_OVERLAP` — splits `PinnedHostStoreWordsKernel` router readback across `Dsv41EpPackXHalfKernel`.
  - `B70_DSV41_EP_SORT_DISPATCH` — stable descending sort of peer dispatches by `plan.rank_hits[r].size()`.
  - `B70_DSV41_SINGLE_HOP_HANDOFF` — `PostCombine` writes directly to `own(src) + off_streams_[ph]`, dropping destination wait except before Engram uploads or pageable D2H.
- **Files:** `arcane/include/runtime/dsv41_ep.hpp`, `arcane/src/models/deepseek41_graph.hpp`, `arcane/tests/test_w28t_dsv41_ep_pipeline_{cpu,gpu}.cpp`.

## Audits & Pre-Build Fixes
- **Codex Astra 6.3 `high`:** `GO` (`0 P0, 0 P1, 4 minor P2`).
- **Carbon Pro (`77f5e4a6`):** `FIX-FIRST` (`P1`: pageable D2H behind deferred handoff `wait_dst=false` when `pinned_readback_=0` or `packed_router_readback=0`, and staged block-20 mirror D2H at `dsv41_ep.hpp:2964,4311`; `2 minor P2`).
- **Fixed before build:** guarded `wait_dst` with `b.engram >= 0 || !pinned_readback_ || !packed_router_readback`, drained `q(s).wait_and_throw()` before staged `stage(s)` D2H copies at both block-20 mirror sites, cleared `handoff_read_pending_`/`handoff_read_ev_` in `reset_gpu_route_state()`, and added `slots` bounds check in `finish_ep6_router_packet_pinned()`.
- **Syntax:** `BMG rc=0 (76s, 0w)`, `Xe-LPG rc=0 (57s, 0w)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` WARN, `0` errors)
- **`10/10` exact `0-ULP` parity:** Lossless `4/4 True`, Balanced `6/6 True`.
- **`C=20` wide coherence:** `20/20 OK (bad=[])`.
- **Lossless (`0 → 1`):** `code 63.37 → 63.53`, `math 85.84 → 85.99`, `prose 53.15 → 53.38`, `canon_mean 67.45 → 67.63`, `P2048 329.71 → 331.08 tok/s` (`6211.5 → 6185.8 ms`).
- **Balanced ABBA (`0 → 1`):**
  - `canon_mean`: `92.64 → 93.05 tok/s` (`+0.44%`, arms `92.52 / 93.06 / 93.03 / 92.76`)
  - `P2048`: `1,699.01 → 1,709.18 tok/s` (`+0.60%`, `1205.41 → 1198.23 ms`)
  - `P4096`: `1,837.35 → 1,846.39 tok/s` (`+0.49%`, `2229.31 → 2218.38 ms`)
  - `P8192`: `2,125.30 → 2,135.88 tok/s` (`+0.50%`, peak **`2,136.14 tok/s` ATH**)
  - `ep_prof_P4096`: `1,745.65 → 1,751.81 tok/s`

### Live `1×6 s32` Code-Swarm A/B (`OFF` vs `ON`, Peak `27.543 GiB`/card)
| Workload | C | `OFF` Out / Steady | `ON` Out / Steady | `OFF → ON` PF | `OFF → ON` Req/min | `OFF → ON` TTFT p50 (ms) | `OFF → ON` ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | 132.7 / 205.5 | **133.2** / 203.1 | 1,519.1 → **1,522.1** | 31.1 → **31.2** | 17,330 → **17,299** | 48.1 → **47.8** |
| `independent` | 32 | 158.9 / 259.1 | **159.6** / 257.7 | 1,515.0 → **1,518.3** | 37.3 → **37.4** | 35,400 → **34,974** | 52.7 → 52.8 |
| `shared_prefix` | 16 | 256.8 / 273.2 | **259.0 / 275.5 ATH** | 6,506.2 → **6,540.4 ATH** | 60.2 → **60.7 ATH** | 2,379 → 2,381 | 47.8 → **47.3** |
| `shared_prefix` | 32 | 399.1 / 417.4 | **402.6 / 421.0** | 6,543.8 → **6,543.9 ATH** | 96.1 → 96.0 | 3,906 → **3,896** | 51.9 → 52.0 |

## Wave-28U+ `s32` Diagnostics
- **Un-nested `EP_PROFILE=1` (`shared_prefix C=32`):** `calls=14200 router_d2h=9.984s pre_wait=0.155s dispatch_enq=1.634s experts_wait=7.940s combine=0.045s` (`22.514 s` forward; `Engram wait 234.658 / 0.180 ms` — only ~235 ms of `handoff_engram_s` is NVMe wait!).
- **`ROUTE_TRACE` (`14,200` records, `683,200` tokens):**
  - `M` buckets: `1..16`: 2,520 calls (12,320 tok), **`17..32`: 10,120 calls (309,600 tok)**, `65..95`: 0 calls, `96..255`: 1,360 calls (263,880 tok), `256..512`: 200 calls (97,400 tok).
  - **Default EP6 rank skew:** **`1.5153×`** (`M=17..32: 1.5135×`, `M=256..512: 1.5091×`, train `1.5212×`, held-out test `1.5013×`).
  - **Greedy LPT-by-frequency placement (fit on 1st half only):** train `1.3012×` (**`-14.46%`**), held-out test `1.3658×` (**`-9.02%`**). Probing live `B70_DSV41_EP_PLACE_FILE` + `EP6_PARALLEL_DISPATCH=1` + `EP_SLOTMAP192=1` before Wave-28U!
