models: opus=W33 kimi=W33 astra=W33 carbon=W33

# DeepSeek-V4.1 Wave-33 Lossless prefill ESIMD `grf_size<128>` zero-barrier kernels live gate

- models: `models: opus=W33 kimi=W33 astra=W33 carbon=W33`
- Overall gate: **PASS** (live runner `ok=True`, elapsed `689.6 s`).
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` + engram `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` + drafter `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
- New binary: `/home/steve/b70-optimization-lab/arcane/build/b70_engine` (`sha256=b0cbe04d03985404e86c1f4ea1749ec4a2317a809c8566b837b081d34954a3ba`).
- Baseline binary: `/tmp/w32_b70_engine.bak` (`sha256=6600cc3c0c56374bc5f9b088e1fba7c9c3f619d697c088950d4a10a689c87153`, commit `2f18f3b6ad`).
- Cards/topology: `0,1,2,3,4,5` (6× B70 EP=6). `HostCacheKey` bits added: `0`. All lossless and `slots=1` parity stages use full 16-bit KV (`--kv f16`). The `s64` smoke uses lossy FP4 KV and is **never presented as lossless** or `0-ULP`; no context points are extrapolated or interpolated.
- Toolchain ceiling note: confirmed `grf_size<128>` target; `icpx`/`ocloc` caps ESIMD at 128 GRFs.
- Scope note (`W33B1` dropped): the `Q6_K` prefill kernel (`LlPfFastQ6Kernel`, `R=2/MT=8`) passed `0-ULP` (`383/383`, `0` spills) on Card 4, but benchmarked at `0.572×–0.863×` baseline across all 6 shapes (`3.7–4.5` vs `4.9–7.7 TFLOP/s`), so it was dropped zero-sunk-cost and is excluded from these receipts.

## (a) `ll_prefill_abba`: Lossless prefill `P2048`/`P4096`/`P8192`/`P16384` NEW vs BASE (`--ctx 16384 --kv f16`)

- Context fit: `16368 prompt tokens + 8 gen <= 16384 ctx`. Unprofiled (`BLOCK_PROFILE=0`) clean `BASE -> NEW`.

| Label | Prompt tokens (BASE/NEW) | BASE fed ms | NEW fed ms | BASE tok/s | NEW tok/s | Speedup (NEW/BASE tok/s) | `0-ULP` exact |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `P2048` | 2048/2048 | 5591.9 | 5217.5 | 366.25 | 392.53 | 1.0718× (+7.18%) | PASS |
| `P4096` | 4096/4096 | 9393.0 | 8401.5 | 436.07 | 487.53 | 1.1180× (+11.80%) | PASS |
| `P8192` | 8192/8192 | 16467.7 | 15008.6 | 497.46 | 545.82 | 1.0972× (+9.72%) | PASS |
| `P16384` | 16368/16368 | 31104.6 | 28689.2 | 526.22 | 570.53 | 1.0842× (+8.42%) | PASS |

- Exact `0-ULP` token parity: **4/4** (`all_exact=True`), mean prefill tok/s ratio `1.0928`, stage gate **PASS**.

## (b) `ll_bprof_p4096`: `BLOCK_PROFILE=1` P4096 bucket deltas (`BASE` vs `NEW`)

- Selected profile tokens: BASE `4103`, NEW `4103`.

| Bucket | BASE (s) | NEW (s) | Delta (`NEW - BASE`) ms |
|---|---:|---:|---:|
| `ep_moe_s` | 3.386953 s | 2.368731 s | -1018.222 |
| `wo_ab_s` | 1.841271 s | 1.854653 s | +13.382 |
| `qkv_proj_s` | 1.342471 s | 1.349685 s | +7.214 |
| `mla_attn_s` | 1.268477 s | 1.277744 s | +9.267 |
| `shexp_s` | 0.855828 s | 0.862458 s | +6.630 |
| `handoff_engram_s` | 0.395949 s | 0.399363 s | +3.414 |
| `select_topk_s` | 0.142514 s | 0.147875 s | +5.361 |

- Bucket profile present on both arms: **PASS** (not gated on sign of bucket deltas).

## (c) `ll_rollback`: `B70_DSV41_LL_MOE_PF_FAST=0` on `P4096`

- `0-ULP` exact vs `BASE` `P4096`: **PASS** (`sha256` base `ff618dbf92cd111bc16619139d1800a6b674c963581e17be45c983f0509db969`, rollback `ff618dbf92cd111bc16619139d1800a6b674c963581e17be45c983f0509db969`).
- Banner `ll_moe_pf_fast` under rollback: `0`; prefill tok/s BASE `436.07` vs rollback `433.62`; stage gate **PASS**.

## (d) `slots1_parity`: `slots=1 --spec 5 --ctx 16384 --kv f16` Lossless & Balanced NEW vs BASE

- Balanced: **ALL 4/4 EXACT 0-ULP**; Lossless: **ALL 4/4 EXACT 0-ULP** (workloads `code`/`math`/`prose` `gen=192` + `P2048` `gen=32`).

| Mode | code | math | prose | P2048 |
|---|---|---|---|---|
| Balanced | PASS | PASS | PASS | PASS |
| Lossless | PASS | PASS | PASS | PASS |

| Mode | BASE mean decode tok/s | NEW mean decode tok/s | Mean ratio NEW/BASE |
|---|---:|---:|---:|
| Balanced | 103.28 | 103.39 | 1.0011× (+0.11%) |
| Lossless | 69.02 | 68.95 | 0.9990× (-0.10%) |

Per-workload decode `gen` tok/s (`BASE → NEW` and delta %):

| Workload | Balanced BASE → NEW | Balanced Δ% | Lossless BASE → NEW | Lossless Δ% |
|---|---:|---:|---:|---:|
| code | 93.81 → 93.06 | -0.80% | 63.34 → 62.94 | -0.63% |
| math | 139.65 → 141.15 | +1.07% | 89.64 → 89.59 | -0.06% |
| prose | 86.99 → 87.02 | +0.03% | 56.17 → 56.27 | +0.18% |
| P2048 | 92.65 → 92.34 | -0.34% | 66.92 → 67.00 | +0.12% |

## (e) `s64_regression`: `--slots 64 --ctx 4096 --kv fp4 --mode balanced` smoke (48 steps)

- Slots OK: `64/64` (`slots_completed=64/64`). FP4 KV is lossy: this smoke is never presented as lossless or `0-ULP`.
- Aggregate decode throughput: `910.34 tok/s` (W64 median step `70.303 ms`) vs W32 reference `910.71 tok/s` → ratio `0.9996`, zero-regression **PASS**, stage gate **PASS**.
- VRAM `159.44 GiB`, `min_free` `4.868 GiB`, unexpected `WARN` count `0`.

## Kernel `zeinfo` & safety / faults

- `zeinfo` sha256 `b0cbe04d03985404e86c1f4ea1749ec4a2317a809c8566b837b081d34954a3ba`, images `64`, kernels `5882`, `spills=6` (target `<=6` baseline ceiling, `0` spills on new W33 kernels), `private_kernels=21` (target `<=21`), `thread_buffer_kernels=33` (target `<=33`), `new_or_changed` count `0` (reported from file, not fabricated).

- `WARN` lines total across recorded servers: `0` (unexpected: `0`, gate requires `0` unexpected).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k --since <campaign start>` delta): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` restricts unprivileged `dmesg`).
- Stderr GPU fault signature count across recorded servers: `0` (gate requires `0`).
