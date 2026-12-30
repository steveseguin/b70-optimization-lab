# Wave-75M5B2 — MiniCPM-o 5.5 Token2Mel (`1.30×` Standalone Speedup; Estimated Serial Standalone Sum `7.14×` / `RTF 0.080`)

models: opus=W75M5B2 kimi=W75M5B2 astra=W75M5B2 carbon=W75M5B2
playbook: docs/intel-xe-kernel-blueprint.md, playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md

## Summary
Promoted the winning **`3pass_8x4`** kernel design in `arcane/src/models/minicpmo_token2mel.hpp` (zero `getenv()`/`env_*()`, zero SLM, zero explicit `group_barrier`, zero banned shuffles/broadcasts, `grf_size<128>`, `sub_group_size<16>`):
- **Barrier-free `load64` `8×4` register-tiled `Gemm<GemmEpi>`** (`local={1, 4*SG}`, fused `Silu`/`GeluTanh`/`LeakyRelu`/`Add`/`AddGated` epilogues, `sycl::min` tail clamping, guarded stores).
- **`FusedQkvGemm`** fusing Q/K/V projections across distinct `qb_`/`kb_`/`vb_` targets.
- **3-pass attention retained intentionally** (`Scores`/`Softmax`/`Context` with `scores_`, `SplitHeads` using `sg.get_local_linear_id()`).
- **`ConvGatherTail<K, SaveTail>`** keeping old-cache read and replacement write on the same work-item (`group == 0`), matching DiT `2*DIM` tail stride.
- **Single-pass `WG=128` `float4` `LayerNorm`/`AdaNorm`** preserving exact epsilons (`1.0e-12f`, `1.0e-5f`, `1.0e-6f`).
- **Single-wait `process_window()`** with in-order execution, safe host lifetimes, and disjoint `crop_caches(T1)`.

## Clean Solo Card-4 (`0000:a3:00.0`) ABBA (`Base → Opt → Opt → Base`, `DIFF=0` Faults)
| Metric | `HEAD` Baseline | Wave-75M5B2 (`3pass_8x4`) | Speedup / Delta |
|---|---:|---:|---:|
| Median 3.16 s turn (`a1/a2` vs `b1/b2`) | `80.508 ms` (`RTF 0.0255`) | **`61.741 ms` (`RTF 0.0195`)** | **`1.3040×`** |
| Mean 3.16 s turn | `80.509 ms` | **`61.745 ms`** | **`1.3039×`** |
| Window 0 / 1 / 2 (mean) | `25.74 / 26.90 / 27.86 ms` | **`19.53 / 20.69 / 21.52 ms`** | **`1.32× / 1.30× / 1.29×`** |
| Arms (`a1 / b1 / b2 / a2` median) | `80.57 / — / — / 80.45 ms` | `— / 61.68 / 61.80 / — ms` | `< 0.13 ms` spread |
| Token2Mel VRAM | `957.337 MiB` | **`957.337 MiB`** | **`+0 B`** |
| Standalone `.ze_info` | `27` kernels `0/0/0` | **`30` kernels `0/0/0`** | **`+3` kernels** |

## Design Sweep & BMG-G31 Lessons (Prior Card-4 Sweep, All `0/0/0` Spills)
| Variant | Median Turn (ms) | vs `HEAD` | Kernels | Key Finding |
|---|---:|---:|---:|---|
| `HEAD` base | `80.33` | `1.00×` | `27` | Baseline |
| `v1` SLM K-loop + Flash | `261.04` | `0.31×` | — | **Lesson 1:** SLM `BM=32, BN=64, BK=16` K-loop `group_barrier`s (up to 319/launch) cost **`+171.6 ms/turn`** even with `+1` bank-conflict padding |
| `v2` `flash_4x4` | `89.42` | `0.90×` | `28` | **Lesson 2:** Low-occupancy `FlashAttention` (1 SG/query, ~200–900 of ~2,048 HW threads) cost **`+20.0 ms/turn`** vs 3-pass |
| `v2` `flash_4x8` | `83.78` | `0.96×` | `28` | Still bottlenecked by `FlashAttention` occupancy |
| `v2` `flash_8x4` | `81.88` | `0.98×` | `28` | Still bottlenecked by `FlashAttention` occupancy |
| `v2` `3pass_4x4` | `69.48` | `1.16×` | `30` | Dropping `FlashAttention` recovers `-20 ms/turn` immediately |
| `v2` `3pass_4x8` | `62.82` | `1.28×` | `30` | Strong register reuse with zero barriers |
| **`v2` `3pass_8x4` (Winner)** | **`61.44`** | **`1.31×`** | **`30`** | Promoted (`61.74 ms` median in clean post-strip solo ABBA) |

## Estimated Serial Standalone Sum — Stage 5 Speech Stack (`3.16 s` Turn = `3 × 25`-Code Units)
> [!NOTE]
> The combined figures below (`7.14×` / `RTF 0.080`) are an **estimated serial standalone sum** of the three separately measured standalone component ABBA medians (`3 × Talker + Vocoder + Token2Mel`), **not** an observed integrated end-to-end speedup (integrated runtime includes orchestration, synchronization, and shared-card contention).

- **`HEAD` baseline (estimated serial standalone sum):** `3 × 534.03 + 122.11 + 80.51 = 1,804.706 ms` (`RTF 0.571`)
- **After `5A + 5B1 + 5B2` (estimated serial standalone sum):** `3 × 41.474 + 66.760 + 61.741 = 252.923 ms` (`RTF 0.080`, **`7.135×` / `~7.14×` estimated serial standalone sum**)

## Parity, Gates & Audits
- **Oracle parity (Card 4 vs `llama.cpp-omni`):**
  - `win0`: `cos=1.000000000000`, `rmse=9.90e-7` (vs `HEAD` `1.00e-6`), `max_abs=4.77e-6`
  - `stream`: `cos=1.000000000000`, `rmse=9.48e-7` (vs `HEAD` `1.01e-6`), `max_abs=4.77e-6` (vs `HEAD` `7.15e-6`)
  - `final`: `cos=1.000000000000`, `rmse=1.22e-6` (vs `HEAD` `1.28e-6`), `max_abs=5.25e-6` (vs `HEAD` `5.48e-6`)
  - `begin_turn(42)` bit-exact `0.0`; all 5 edge cases passed (`final_only_1_T2`, `nonfinal_5_T4`, `final_4_T8`, `nonfinal_28_T50`, `final_1_T2`).
- **Whole-binary `.ze_info` (`b56a8655fb9a…`):** `73` images, `6,503` kernels (`+3` vs `6,500`), **`6/19/31 (+0/+0/+0)`**, `RESOURCE_SET_EQUAL=True`, `MCO_RESOURCE_KERNELS=[]`.
- **`env-check --no-allowlist`:** `ok: true`, `66/0/0/0/0/0`.
- **Live Card-4 full-omni E2E (`passed: true`, `DIFF=0` faults):** startup `11.84 s` (engine load `11.48 s`), VRAM `23.84 GiB` (`vision 1160 / audio 687 / tts 987 / token2wav 1056 MiB`), `@@CAP` 5/5 `=1`:
  - `token2wav_ref` (`75,840` samples): **`cos_vs_oracle_wav = 0.999999945`** — **numerical parity against fixed reference codes & oracle waveform** (separate from live-generated `tts_unit_live` codes). The 3 individual `token2wav_ref_call_ms` timings (`0.46 + 38.89 + 103.98`) sum to **`143.33 ms`** vs the reported `154.12 ms` `token2wav_ref_total_ms` (**`10.79 ms` unassigned overhead** outside the 3 timed calls; keep this integrated clock/scope distinct from standalone component ABBA sums).
  - `tts_unit_live` (4 runs: `55.96 / 51.89 / 51.93 / 51.90 ms`): exact 4-run median **`51.915 ms` (`~51.92 ms`)**, with **`24/25` exact code match against reference output** (numerical parity against reference output, separate from live-generated code identity across prompts).
  - `duplex_snap_rewind`: exact top-1 match.
- **Audits:** Carbon Pro **`PASS`** (`0 P0 / 0 P1 / 3` non-blocking `P2`, line-22 truncated comment fixed); Codex Astra 6.3 **`PASS`** (`0 P0 / 0 P1 / 0 P2`, verified 486 GEMM, 140 conv, and 1,462,272 window/history configs).
- **CPU tests:** `27/27 OK` (`stage5b2 4/4`, `stage5b1 5/5`, `stage5a 5/5`, `stage4b 13/13`).
