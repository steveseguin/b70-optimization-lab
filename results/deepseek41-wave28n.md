# Wave-28N — DeepSeek-V4.1-Flash-1214 `ep_moe_s` v3 (`IQ2_XS` Down Unlock + Wide `M=384..512` Fused `SwiGLU+quant_act`) + Astra `xhigh` Hardening

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `0a567542caf487d7272251c4adb3e7ab9c71877c6bdf4403031515e361c8c735` (baseline `6ed80787affd...`, `225 MiB`, `7/8` reused, `mla_moe_tu.o` only)
- **`.ze_info`:** `images=62`, `kernels=5286 (+7)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_MOE_V3=1` (default ON; `=0` restores exact Wave-28L `MOE_V2` path; `0 B` extra VRAM; `k.quality_mode` bit `12`)
- **Files:** `arcane/src/models/deepseek41_{graph,moe_int8_fast}.hpp` — zero edits to `arcane/include/**` or `model_factories.hpp`

## All 6 Cumulative Astra 6.3 `xhigh` Findings Closed (`94ac72db23..348598c280`)
- **P1 #1:** `slot_hc_width_`/`slot_hc_short_` wide-slot chunk-width tracking (`forward_wide_batch_masked()` marks committed slots `kMixedWidth`; `!= cap` mismatch guard; normal `512,512,399` & LCP saves preserved — live verified **`81.8% / 83.7%`** exact cache hit rates!).
- **P1 #2:** `free_f32_shadows()` returns `bool` + `f32_shadows_valid_` latches failure across `build_f32_shadows()` (pre-alloc check), `set_quality_mode()` (both `!want_bal` & `want_bal`), `reset()`, and `dsv41_prefill()` restore guard.
- **P2 #3:** Replaced overlapping `k.decode_wire_req` XORs (`0x2810e200 ^ 0x28d0a100 == 0x00c04300`) with dedicated non-overlapping `k.quality_mode` bits `8..12` (Lossless stays `0`).
- **P2 #5:** `al64(ws.d_packed2b)` checked for `IQ1_S`.
- **P2 #6:** Non-negative tile counts checked before `n - p.n_tiles_9to16` + widened `size_t` `split_units_count`.
- **P2 #7:** Named `Options` struct replacing positional `v2` booleans + `mo.total > ws.meta_bytes` defense check.

## Design & Card-4 Verification (`/mnt/fast-ai/tmp/w28n/`)
- **`IQ2_XS` down unlocked (`6/40` layers):** `1.330–1.555×` vs FP16 (`1.031–1.089×` vs W28L) across `M=17..200`, `1.408× / 1.022×` at `M=274`.
- **Wide `M=384..512` `SplitKernel` + fused `SwiGLU+quant_act`:** `IQ2_XXS/IQ2_S M=384/512` **`1.060× / 1.041×`**, `IQ2_XXS/IQ3_XXS M=384/512` **`1.066× / 1.030×`**, `IQ2_XXS/IQ2_XXS M=384..512` **`1.038–1.070×`**, `IQ1_S/IQ2_XXS M=384..512` **`1.030–1.034×`** vs W28L.
- `quant_act blocks 7168, bad 0`, `refusals: 37 of 37`, `edge RESULT PASS`, `err RESULT PASS`, **`0` Card-4 faults**.

## Dual Audits & Syntax
- **Carbon Pro (`a27adacf`):** **`Verdict: GO` (`0 P0, 0 P1, 4 minor P2` — all 4 folded)**.
- **Codex Astra 6.3 `high` (`task-110512`):** `0 P0`, `0` kernel defects (`quant_act`, `IQ2_XS`, P2 #3/#5/#6/#7, Lossless, `=0` fallbacks ALL `PASS`); 2 remaining graph lines on P1 #1/#2 fixed before build.
- Sequential `-fsyntax-only`: `BMG rc=0 (76 s, 0 warnings)`, `Xe-LPG rc=0 (56 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`)
- **`LOSSLESS_PARITY` (`MOE_V3=0` vs `=1`):** `code`, `math`, `prose`, `P2048` all **EXACT** (`0-ULP`, `0` WARN).
- **`slots=1` Balanced `0/1/1/0` ABBA:** `canon_mean 86.28→94.50 (+9.53%!)` (`code 82.3→103.3`, `math 99.8→110.2`); `P2048/P4096/P8192 = 1,684.8 / 1,822.5 / 2,104.9 (+0.22/+0.39/+0.31%)` (NEW `P8192` ATH, broke `2,105+`!; `P4096 ep_moe_s 1.0701→1.0598 s [-10.3 ms]`).

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.542 GiB`/card, `err=0`, `faults=0`)
| Workload | C | `MOE_V3=0` Out / Steady / PF | `MOE_V3=1` Out / Steady / PF | Hit % | ITL p50/p95 | Req/min |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `129.7 / 193.2 / 1,500.3` | **`130.2 / 197.0 / 1,509.2`** | `0.0%` | `50.0/51.7 → 50.0/51.7` | `30.4 → 30.5` |
| `independent` | 32 | `156.7 / 254.4 / 1,501.1` | **`156.8 / 251.9 / 1,501.2`** | `0.0%` | `54.9/207.8 → 54.8/206.5` | `36.7 → 36.7` |
| `shared_prefix` | 16 | `249.4 / 264.8 / 6,510.2` | `249.1 / 264.6 / 6,450.9` | **`81.8%`** | `49.7/51.1 → 49.7/51.1` | `58.5 → 58.4` |
| `shared_prefix` | 32 | `392.5 / 410.2 / 6,478.4` | **`393.3 / 411.0 / 6,475.9`** | **`83.7%`** | **`53.7/191.7 → 53.5/193.5`** | **`93.7 → 93.9`** |

### `s32` `BLOCK_PROFILE` + `EP_PROFILE` (`55.436 s` forward vs W28M `55.508 s`)
- **`ep_moe_s`: `24.211731 → 24.136231 s` (`-75.5 ms`)**, **`experts_wait`: `16.152 → 16.049 s` (`-103.0 ms`)**.
- **`EP_PROFILE`:** `calls=18560 router_d2h=1.511s pre_wait=0.272s dispatch_enq=5.608s experts_wait=16.049s combine=0.072s`.
