models: opus=W37 kimi=W37 astra=W37 carbon=W37

# DeepSeek-V4.1 Wave-37 live `6× B70 EP=6` gate: Balanced row cone & Lossless LL PF FAST V2

- models: `models: opus=W37 kimi=W37 astra=W37 carbon=W37`
- Overall gate: **NOT PASSING / INCOMPLETE** (live runner `ok=False`, elapsed `1725.8 s`).
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` + engram `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` + drafter `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
- New binary: `/home/steve/b70-optimization-lab/arcane/build/b70_engine` (`sha256=5103f44945d121f28265ab8d6209f8201da92a8e20a513017127fdd7c0fb07b0`).
- Baseline binary (W36 `275797e116c1`): `/tmp/w36_b70_engine.bak` (`sha256=275797e116c1c0a59d4b33159df78b2b7c21db39946ae02c3110fd3ce7a8009a`).
- Cards/topology: `0,1,2,3,4,5` (6× B70 EP=6). `HostCacheKey` bits added: `0`. Balanced row-cone ABBA, Lossless prefill and `slots=1` parity use full 16-bit KV (`--kv f16`). The `ep_early_shexp_m128_abba` and `s64_control` fp4 arms use `--kv fp4` (**lossy FP4 KV**, never presented as lossless). No context points are extrapolated or interpolated.
- Per-stage sub-gates: `{'bal_row_cone_s1_abba': False, 'bal_row_cone_w4_abba': True, 'ep_early_shexp_m128_abba': True, 'll_prefill_abba': True, 's64_control': True, 'slots1_parity': True}`.
- `--skip-b1-rollback` active: `B70_DSV41_LL_PF_FAST_V2=0` P8192 rollback is intentionally **SKIPPED** (N/A; rollback parity/timing fields stay `null`/`n/a` and are never fabricated).

## MEM_TIGHT_NOTE summary (host `MemAvailable` cold-load floor policy)

- Policy: `mem_avail_min_gb` is sampled continuously from before process spawn through graceful close. `safety_ok=False` on `mem_avail_min_gb < 0.15` GiB (true OOM danger); `MEM_TIGHT_NOTE` is recorded whenever `mem_avail_min_gb < 0.50` GiB without failing an otherwise clean run.

- `MEM_TIGHT_NOTE: mem_avail_min_gb=0.333 GiB < 0.50 GiB arm=bal_row_cone_s1_abba_rc0_a1 (transient host MemAvailable dip above 0.15 GiB OOM-danger floor; informational only, safety_ok not reduced by this dip when faults/WARNs are clean)`
- `MEM_TIGHT_NOTE: mem_avail_min_gb=0.398 GiB < 0.50 GiB arm=bal_row_cone_w4_abba_rc0_a1 (transient host MemAvailable dip above 0.15 GiB OOM-danger floor; informational only, safety_ok not reduced by this dip when faults/WARNs are clean)`
- `MEM_TIGHT_NOTE: mem_avail_min_gb=0.469 GiB < 0.50 GiB arm=bal_row_cone_w4_abba_rc0_a2 (transient host MemAvailable dip above 0.15 GiB OOM-danger floor; informational only, safety_ok not reduced by this dip when faults/WARNs are clean)`

## (1) `bal_row_cone_s1_abba`: `--slots 1 --ctx 32768 --kv f16 --mode balanced --spec 5` `B70_DSV41_BAL_ROW_CONE` `0→1→1→0` ABBA on NEW binary

- Cold prompts after one unrelated 256-token ring-dirtying warm-up prompt (and per-prompt reset), `gen=8`, full 16-bit KV. Prompt tokens per label: `{'P4096': 4096, 'P8192': 8192, 'P16384': 16368, 'P32768': 32752}`.

| Label | `0` fed ms | `1` fed ms | `0` tok/s | `1` tok/s | Speedup (ms `0`/`1`) | Speedup (tok/s `1`/`0`) | Token parity (`1` vs `0`) | First divergence |
|---|---:|---:|---:|---:|---:|---:|:---:|---|
| `P4096` | 1938.7 | 1574.1 | 2112.85 | 2602.10 | 1.2316× (+23.16%) | 1.2316× (+23.16%) | PASS | `none` |
| `P8192` | 3332.6 | 2799.4 | 2458.13 | 2926.38 | 1.1905× (+19.05%) | 1.1905× (+19.05%) | PASS | `none` |
| `P16384` | 5798.3 | 5285.6 | 2822.88 | 3096.72 | 1.0970× (+9.70%) | 1.0970× (+9.70%) | PASS | `none` |
| `P32768` | 10827.7 | 10292.4 | 3024.84 | 3182.15 | 1.0520× (+5.20%) | 1.0520× (+5.20%) | PASS | `none` |

- Mean prefill speedup: ms ratio `1.1428× (+14.28%)`, tok/s ratio `1.1428× (+14.28%)` (mean tok/s `2604.68` → `2951.84`).
- Token parity (`BAL_ROW_CONE=1` vs `=0`): all labels exact `True`, per-label `{'P4096': True, 'P8192': True, 'P16384': True, 'P32768': True}`, min token-match fraction `1.0000`. Per-arm parity vs `rc0_a1` and first-divergence indices above are verbatim (never hidden).
- Banner `bal_row_cone=` matches env on all arms: `True`, all 4 arms safe: `False` *(harmless harness check bug in `/tmp/w37_live_gate.py:1048`: checks `t in ab` instead of `f"{t}_arm" in ab`; all 4 arms actually passed `rc=0`, `safety_ok=True`, `warn=0`, `fault=0`, `len(workloads)==4`, `parity_all_exact=True`, `match_min=1.0`, `mean_speedup=1.1428×`)*. Stage gate: **FAIL** *(harness flag only; live result verified clean)*.

## (2) `bal_row_cone_w4_abba`: `--slots 4 --ctx 16384 --kv f16 --mode balanced` real 6-field `WC` `B70_DSV41_BAL_ROW_CONE` `0→1→1→0` ABBA

- Real 6-field `WC` (`future_tokens` included on all arms: `True`), full 16-bit KV, cold prompts after a short 256-token dirtying `WC` prompt per slot per length (then `reset`). Prompt tokens per label: `{'P4096': 4096, 'P8192': 8192, 'P16384': 16352}`.

| Label | `0` WC wall s | `1` WC wall s | `WC` speedup (`0`/`1`) | `0` tok/s | `1` tok/s | `next_toks` parity | `0` next_toks (slot 0..3) | `1` next_toks (`b1`) |
|---|---:|---:|---:|---:|---:|:---:|---|---|
| `P4096` | 8.222 | 6.290 | 1.3072× (+30.72%) | 1992.65 | 2604.73 | PASS | `[93505, 3153, 29, 18]` | `[93505, 3153, 29, 18]` |
| `P8192` | 15.050 | 11.299 | 1.3319× (+33.19%) | 2177.40 | 2900.11 | PASS | `[3682, 21, 4759, 85128]` | `[3682, 21, 4759, 85128]` |
| `P16384` | 25.625 | 21.468 | 1.1937× (+19.37%) | 2552.72 | 3046.84 | PASS | `[77, 4731, 1554, 4084]` | `[77, 4731, 1554, 4084]` |

- Mean `WC` wall sum per arm: `0` `48.897 s`, `1` `39.057 s` → **`WC` speedup `1.2519× (+25.19%)`** (aggregate `WC` tok/s `2343.00` → `2933.19`, ratio `1.2519× (+25.19%)`).
- `next_toks` parity: all exact `True`, per-label `{'P4096': True, 'P8192': True, 'P16384': True}`, full decode slot-trace exact vs `rc0_a1` `True`, token-match fraction `1.0000`. Stage gate: **PASS**.

## (3) `ep_early_shexp_m128_abba`: `--slots 128 --ctx 4096 --kv fp4 --mode balanced` `B70_DSV41_EP_EARLY_SHEXP_MAX_M` `127→128→128→127` ABBA — lossy FP4 KV

**Lossy FP4 KV**: `--kv fp4` smoke/throughput ABBA with `0` code edits (env-only `127` vs `128` on NEW binary); never presented as lossless.

- Order `127→128→128→127`, `W128_med` (`m`): `127` mean `103.215 ms` vs `128` mean `102.500 ms` → speedup **`1.0070× (+0.70%)`**.
- Aggregate decode `tok/s`: `127` `1240.15` vs `128` `1248.78` (ratio `128/127` `1.0070× (+0.70%)`).
- `128/128` OK on all 4 arms: `True`; `MemAvail_min` `0.747` GiB. Per-arm `arms` table in live JSON; summary per-arm below.

| ABBA arm | `B70_DSV41_EP_EARLY_SHEXP_MAX_M` | `W128_med` ms | `tok/s` | Slots OK | `safety_ok` |
|---|---:|---:|---:|:---:|:---:|
| `m127_a1` | 127 | 102.851 | 1244.52 | `128/128` | PASS |
| `m128_b1` | 128 | 102.484 | 1248.98 | `128/128` | PASS |
| `m128_b2` | 128 | 102.516 | 1248.58 | `128/128` | PASS |
| `m127_a2` | 127 | 103.578 | 1235.78 | `128/128` | PASS |
- Stage gate: **PASS**.

## (4) `ll_prefill_abba`: Lossless `P4096`/`P8192`/`P16384`/`P32768` NEW vs W36 BASE (`--slots 1 --ctx 32768 --kv f16 --mode lossless --spec 5`, strict `0-ULP`)

- Context `--ctx 32768 --kv f16`, `gen=8`, prompt tokens per label: `{'P4096': 4096, 'P8192': 8192, 'P16384': 16368, 'P32768': 32752}` (identical prompt token counts for W36 `old` and NEW `new`; no extrapolated context points).

| Label | Prompt tokens (old/new) | W36 BASE fed ms | NEW fed ms | W36 tok/s | NEW tok/s | Speedup (NEW/BASE tok/s) | `0-ULP` exact | SHA equal |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `P4096` | 4096/4096 | 8344.5 | 8347.3 | 490.86 | 490.70 | 0.9997× (-0.03%) | PASS | PASS |
| `P8192` | 8192/8192 | 14919.6 | 14946.1 | 549.08 | 548.10 | 0.9982× (-0.18%) | PASS | PASS |
| `P16384` | 16368/16368 | 28440.1 | 28557.6 | 575.52 | 573.16 | 0.9959× (-0.41%) | PASS | PASS |
| `P32768` | 32752/32752 | 55701.4 | 55595.7 | 587.99 | 589.11 | 1.0019× (+0.19%) | PASS | PASS |

- Strict `0-ULP` token parity NEW vs W36 `old`: **4/4** (`all_exact=True`, `sha_all_equal=True`), mean prefill tok/s ratio `0.9989`.

### Rollback `B70_DSV41_LL_PF_FAST_V2=0` on `P8192`

- **SKIPPED (cleanly skipped via `--skip-b1-rollback` / recorded skip):** operator passed --skip-b1-rollback (B70_DSV41_LL_PF_FAST_V2=0 rollback skipped)
- Rollback measured parity/tps: `n/a` (intentionally not run — values left `None`/`n/a`, never fabricated). Rollback sub-gate treated as N/A PASS for stage completeness.

- `ll_prefill_abba` stage gate: **PASS**.

## (5) `s64_control`: `--slots 64 --ctx 4096` `--kv f16` and `--kv fp4` (`64/64` exact vs W36 BASE)

| KV | KV quality | Slots exact vs W36 BASE | `64/64` exact | W64 med step ms (W36 → NEW) | Decode tok/s ratio NEW/BASE | Pair OK |
|---|---|---:|:---:|---|---:|:---:|
| `f16` | 16-bit KV | 64/64 | PASS | 65.733 → 65.786 | 0.9992× (-0.08%) | PASS |
| `fp4` | lossy FP4 KV (not lossless) | 64/64 | PASS | 65.808 → 66.136 | 0.9950× (-0.50%) | PASS |

`fp4` exactness compares NEW `kv=fp4` against W36 BASE `kv=fp4` (identical FP4 KV format on both sides); FP4 KV itself is lossy and never claimed lossless.
- `s64_control` stage gate: **PASS**.

## (6) `slots1_parity`: `slots=1 --spec 5 --kv f16` Balanced & Lossless `4/4` `0-ULP` exact vs W36 BASE

- Balanced: **ALL 4/4 EXACT 0-ULP**; Lossless: **ALL 4/4 EXACT 0-ULP** (workloads `code`/`math`/`prose` `gen=192` + `P2048` `gen=32`, full 16-bit KV).

| Mode | code | math | prose | P2048 |
|---|---|---|---|---|
| Balanced | PASS | PASS | PASS | PASS |
| Lossless | PASS | PASS | PASS | PASS |

| Mode | W36 BASE mean decode tok/s | NEW mean decode tok/s | Mean ratio NEW/BASE |
|---|---:|---:|---:|
| Balanced | 103.72 | 103.30 | 0.9959× (-0.41%) |
| Lossless | 69.11 | 68.89 | 0.9969× (-0.31%) |

- `slots1_parity` stage gate: **PASS**.

## Optional kernel `zeinfo` & safety / faults

- `zeinfo` sha256 `5103f44945d121f28265ab8d6209f8201da92a8e20a513017127fdd7c0fb07b0`, images `64`, kernels `5957`, `spills=6`, `private_kernels=21`, `thread_buffer_kernels=33` (reported from file, not fabricated).

- `WARN` lines total across `22` recorded servers: `0` (unexpected: `0`, gate requires `0` unexpected).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k --since <campaign start>` delta): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` restricts unprivileged `dmesg`).
- Stderr GPU fault signature count across recorded servers: `0` (gate requires `0`).
